"""
Cascade Stage 2 — Context Window Construction  (v2: unflattened, multi-channel)
─────────────────────────────────────────────────────────────────
Builds the masked-context windows the Stage-2 predictor (src/models/
cascade_stage2.py) trains on and confirms candidates with. v2 windows are
(seq_len, n_channels) — one timestep per 5-minute bin, n_channels features
per bin (typically `[EoE, physics-discrepancy]`) — not flattened, since the
model's GRU consumes one bin per timestep now (see cascade_stage2.py v2
docstring for why v1's sub-bin-pooled design was replaced).

Two use cases, two entry points:
  - Training (bulk, clean data only): build_masked_context_windows() enumerates
    every valid center position in every session.
  - Eval (targeted lookup): build_session_pool_lookup() + get_context_window()
    do on-demand lookup instead of building all N windows.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def build_masked_context_windows(
    feat_seq: np.ndarray,
    session_ids: np.ndarray,
    window_radius: int = 2,
    max_sessions: int = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Enumerate every valid center position (needs `window_radius` bins of
    context on both sides, within the same session) and return the full
    (unmasked) context window plus the true center-bin target.

    feat_seq    : (N, n_channels) per-row features, NOT yet windowed by session.
    session_ids : (N,) aligned to feat_seq.

    Returns
    -------
    contexts : (M, seq_len, n_channels) float32, seq_len = 2*window_radius+1.
               Masking is the model's job at train/consume time
               (model.mask_center()), not this function's.
    targets  : (M, n_channels) float32 — the true center bin's values.
    session_ids_w : (M,) object
    t_w      : (M,) int64 — position within its session (for traceability).
    """
    n_channels = feat_seq.shape[1]
    seq_len = 2 * window_radius + 1
    min_len = seq_len

    sort_idx = np.argsort(session_ids, kind="stable")
    s_sorted = session_ids[sort_idx]
    f_sorted = feat_seq[sort_idx]

    _, first_occ, counts = np.unique(s_sorted, return_index=True, return_counts=True)

    if max_sessions is not None and max_sessions < len(first_occ):
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(first_occ), size=max_sessions, replace=False)
        chosen.sort()
        first_occ = first_occ[chosen]
        counts = counts[chosen]

    contexts, targets, sid_out, t_out = [], [], [], []

    for start, cnt in zip(first_occ, counts):
        if cnt < min_len:
            continue
        f_s = f_sorted[start:start + cnt]
        sid = s_sorted[start]

        for t in range(window_radius, cnt - window_radius):
            window = f_s[t - window_radius: t + window_radius + 1]  # (seq_len, n_channels)
            contexts.append(window)
            targets.append(f_s[t])
            sid_out.append(sid)
            t_out.append(t)

    if not contexts:
        return (np.zeros((0, seq_len, n_channels), dtype=np.float32), np.zeros((0, n_channels), dtype=np.float32),
                np.zeros((0,), dtype=object), np.zeros((0,), dtype=np.int64))

    return (np.array(contexts, dtype=np.float32), np.array(targets, dtype=np.float32),
            np.array(sid_out, dtype=object), np.array(t_out, dtype=np.int64))


def build_session_pool_lookup(feat_seq: np.ndarray, session_ids: np.ndarray) -> dict:
    """
    Group feat_seq into a {session_id: (T_session, n_channels) ordered array}
    dict for O(1) on-demand window lookup at eval time.
    """
    sort_idx = np.argsort(session_ids, kind="stable")
    s_sorted = session_ids[sort_idx]
    f_sorted = feat_seq[sort_idx]
    _, first_occ, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    return {
        s_sorted[start]: f_sorted[start:start + cnt]
        for start, cnt in zip(first_occ, counts)
    }


def get_context_window(
    session_pool: dict, session_id, t: int, window_radius: int = 2,
) -> np.ndarray | None:
    """
    On-demand context window for one row (session_id, t): (seq_len, n_channels).
    Returns None if the session is unknown or t is too close to a session
    boundary to have full context on both sides (dropped, same convention
    NARX/BiLSTM already use for short sessions).
    """
    seq = session_pool.get(session_id)
    if seq is None:
        return None
    if t - window_radius < 0 or t + window_radius + 1 > len(seq):
        return None
    return seq[t - window_radius: t + window_radius + 1].astype(np.float32)


class MaskedContextDataset(Dataset):
    """Wraps (context, target) pairs from build_masked_context_windows for training."""

    def __init__(self, contexts: np.ndarray, targets: np.ndarray):
        self.X = torch.tensor(contexts, dtype=torch.float32)  # (N, seq_len, n_channels)
        self.y = torch.tensor(targets, dtype=torch.float32)   # (N, n_channels)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
