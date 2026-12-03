"""
Dataset Builder
Creates time-delayed input windows for NARX and Attention-BiLSTM training.

NARX (flat vectors):
  x(t) = [u(t), u(t-1), ..., u(t-mx+1),   <- exogenous inputs
           y(t-1), y(t-2), ..., y(t-my)]    <- past target values

Attention-BiLSTM (3-D sequences):
  x(t) = (seq_len, n_features) window of past exogenous rows

MUST prevent cross-session leakage by building windows per session.
"""

import hashlib
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

TARGET_COL = "kWhDeliveredPerTimeStamp"


def _stable_hash(s: str) -> int:
    """Deterministic string->int hash (findings.md Section 14). Python's
    built-in hash() is randomized per-process by design (PYTHONHASHSEED),
    so encoding siteID/stationID/userID via .apply(hash) silently assigned
    a DIFFERENT number to the same real site on every separate script
    invocation — meaning a trained model's frozen weights were evaluated
    against a scrambled version of that feature any time evaluation ran in
    a different process than training. This is portable and constant across
    runs, machines, and Python versions."""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)

EXOG_COLS = [
    "siteID",
    "connectionTime_unix",
    "timestamps",                 # The 5-minute timestep offset
    "Charging Current (A)",
    "Voltage (V)",
    "Energy Delivered (kWh)",
    "Power (kW)",
]

# Raw-telemetry-derived detection features (see preprocess_static.py, findings.md
# Sections 10-11). Computed from the ~4-second raw current samples within each
# 5-min bin, independent of the reported/aggregated target — an FDI attack that
# only manipulates the reported aggregate leaves these unaffected, so the
# discrepancy between them and the (possibly attacked) target is a detection-side
# signal. Not fed to the estimators (NARX/FNN/BiLSTM) — only to the detector.
#
# First 4 columns: scalar summary stats, used by the Stage-1 Isolation Forest
# (findings.md Section 10) via build_raw_telemetry_features().
# Last POOL_K columns: a fixed-length pooled raw-current SEQUENCE per bin (not
# just a scalar summary) — preserves within-bin shape so a <5-minute attack
# that only corrupts part of a bin shows up as a discontinuity instead of being
# averaged away. Used by the cascade Stage-2 masked-context predictor
# (findings.md Section 11), via RAW_POOL_SLICE.
RAW_DETECT_SUMMARY_COLS = [
    "rawPhysicsEstimate",
    "rawCurrentStd",
    "rawSpectralHighFreqRatio",
    "rawSpectralEntropy",
]
POOL_K = 8
RAW_POOL_COLS = [f"rawPool{k}" for k in range(POOL_K)]
RAW_DETECT_COLS = RAW_DETECT_SUMMARY_COLS + RAW_POOL_COLS
RAW_DETECT_DIM = len(RAW_DETECT_COLS)
RAW_POOL_SLICE = slice(len(RAW_DETECT_SUMMARY_COLS), RAW_DETECT_DIM)

def _to_unix(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype(np.int64) / 1e9
    try:
        parsed = pd.to_datetime(series, utc=True)
        return parsed.astype(np.int64) / 1e9
    except Exception:
        return series.astype(float)


def prepare_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract features, targets, session IDs, and raw-telemetry detection features.
    Returns: X_raw, y_raw, session_ids, raw_detect

    raw_detect defaults to all-zero columns if the CSV predates
    preprocess_static.py's raw-telemetry feature extraction (Section 10 of
    findings.md) — old processed CSVs still load, the new detection signal is
    just inert until preprocessing is re-run.
    """
    work = df.copy()

    dt_map = {
        "connectionTime":     "connectionTime_unix",
        "doneChargingTime":   "doneChargingTime_unix",
        "modifiedAt":         "modifiedAt_unix",
        "requestedDeparture": "requestedDeparture_unix",
    }
    for src, dst in dt_map.items():
        if src in work.columns:
            work[dst] = _to_unix(work[src])

    # Hash string categorical features for the neural net (simple numerical encoding)
    for col in ["stationID", "siteID", "userID"]:
        if col in work.columns:
            work[col] = work[col].astype(str).apply(_stable_hash) % 10000

    present_exog = [c for c in EXOG_COLS if c in work.columns]
    missing = set(EXOG_COLS) - set(present_exog)
    if missing:
        for c in missing:
            work[c] = 0.0

    present_raw = [c for c in RAW_DETECT_COLS if c in work.columns]
    if len(present_raw) == len(RAW_DETECT_COLS):
        raw_detect = work[RAW_DETECT_COLS].values.astype(np.float32)
    else:
        raw_detect = np.zeros((len(work), RAW_DETECT_DIM), dtype=np.float32)

    X_raw = work[EXOG_COLS].values.astype(np.float32)
    y_raw = work[TARGET_COL].values.astype(np.float32)
    session_ids = work["sessionID"].values
    return X_raw, y_raw, session_ids, raw_detect


def build_narx_windows_per_session(
    X_sc: np.ndarray,
    y_sc: np.ndarray,
    session_ids: np.ndarray,
    mx: int = 2,
    my: int = 2,
    max_sessions: int = None,
    raw_detect: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct NARX input/output pairs grouped by sessionID to avoid leakage.
    If a session is shorter than max(mx, my), it's skipped.

    Matches the base paper's Eq. (8): the exogenous window uses only
    x(t-1*dt) ... x(t-mx*dt) — i.e. STRICTLY PAST timesteps, never x(t)
    itself. x(t) would include this row's own `Energy Delivered (kWh)`
    (and Current/Power derived from the same physical reading), whose
    delta from x(t-1) is exactly how the target `kWhDeliveredPerTimeStamp`
    is computed in preprocess_static.py — including it would let the
    estimator read the answer off an input feature instead of forecasting
    it, independent of whether the model has any temporal memory.

    Uses sort-based grouping (O(n log n)) instead of per-session boolean masking
    (O(n_sessions × n_total)) for efficiency with large datasets.

    max_sessions: if set, randomly subsample to this many sessions (for speed).
    raw_detect: optional (N, RAW_DETECT_DIM) array aligned to X_sc/y_sc. Unlike
        the exogenous window, this is read AT the target's own timestep t (not
        shifted back) — it's a same-bin cross-check against the target, not a
        forecasting input. Returned windowed/aligned as a third array; zeros if
        not provided.

    Returns: inputs, targets, raw_detect_w, session_ids_w
        session_ids_w lets downstream code (e.g. the cascade Stage-2 window
        builder) recover which session/position each output row came from, to
        safely gather same-session neighbor context without crossing sessions.
    """
    n_delay  = max(mx, my)
    n_feat   = X_sc.shape[1]
    inp_size = n_feat * mx + my
    n_raw    = raw_detect.shape[1] if raw_detect is not None else RAW_DETECT_DIM

    # Sort by session ID for O(1) group slicing
    sort_idx = np.argsort(session_ids, kind="stable")
    s_sorted = session_ids[sort_idx]
    X_sorted = X_sc[sort_idx]
    y_sorted = y_sc[sort_idx]
    r_sorted = raw_detect[sort_idx] if raw_detect is not None else None

    _, first_occ, counts = np.unique(s_sorted, return_index=True, return_counts=True)

    if max_sessions is not None and max_sessions < len(first_occ):
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(first_occ), size=max_sessions, replace=False)
        chosen.sort()
        first_occ = first_occ[chosen]
        counts    = counts[chosen]

    inputs, targets, raw_out, sid_out, t_out = [], [], [], [], []

    for start, cnt in zip(first_occ, counts):
        if cnt <= n_delay:
            continue
        X_s = X_sorted[start : start + cnt]
        y_s = y_sorted[start : start + cnt]
        r_s = r_sorted[start : start + cnt] if r_sorted is not None else None
        sid = s_sorted[start]

        for t in range(n_delay, cnt):
            exog_window = X_s[t - mx : t][::-1].flatten()
            past_y      = y_s[t - my : t][::-1]
            inputs.append(np.concatenate([exog_window, past_y]))
            targets.append(y_s[t])
            raw_out.append(r_s[t] if r_s is not None else np.zeros(n_raw, dtype=np.float32))
            sid_out.append(sid)
            t_out.append(t)

    if len(inputs) == 0:
        return (np.zeros((0, inp_size), dtype=np.float32), np.zeros((0,), dtype=np.float32),
                np.zeros((0, n_raw), dtype=np.float32), np.zeros((0,), dtype=object),
                np.zeros((0,), dtype=np.int64))

    return (np.array(inputs, dtype=np.float32), np.array(targets, dtype=np.float32),
            np.array(raw_out, dtype=np.float32), np.array(sid_out, dtype=object),
            np.array(t_out, dtype=np.int64))


def build_fusion_windows_per_session(
    X_sc: np.ndarray,
    y_sc: np.ndarray,
    session_ids: np.ndarray,
    raw_summary: np.ndarray,
    mx: int = 2,
    my: int = 2,
    mx_raw: int = 2,
    max_sessions: int = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Two-modality windowing for the Fusion-NARX estimator (findings.md
    Section 13): modality A is IDENTICAL to build_narx_windows_per_session's
    input (exogenous window + past-y feedback) — this function does not
    change the estimator's existing information, it adds to it.

    Modality B is a SEPARATE array: the past `mx_raw` bins' raw-telemetry
    SUMMARY features (rawPhysicsEstimate, rawCurrentStd, hf_ratio, entropy —
    NOT the pooled sub-bin sequence, kept out deliberately: findings.md
    Section 11.7/11.13 already showed the pooled sequence carries no
    reconstructable attack signal, so including it here would only add
    parameters with no expected benefit).

    CRITICAL: modality B uses ONLY `raw_summary[t - mx_raw : t]` — strictly
    PAST bins, never `raw_summary[t]` itself. `raw_summary[t]` is derived
    from genuine physics and is nearly identical to the true (unattacked)
    target value — feeding it in as an input would let the model read the
    answer off an input feature (the exact shape of the original NARX
    leakage bug this project already found and fixed once; see
    build_narx_windows_per_session's docstring). Past bins carry no such
    shortcut: they can only help by making the *regression itself* more
    accurate on clean data, not by encoding the current attack outcome.

    Returns
    -------
    inputs_a : (N, n_feat*mx + my) float32 — identical shape/content to
               build_narx_windows_per_session's `inputs`.
    inputs_b : (N, n_raw_summary*mx_raw) float32 — past-window raw-telemetry
               summary features, most-recent-first (same convention as
               modality A's exog_window).
    targets  : (N,) float32
    session_ids_w : (N,) object
    t_w      : (N,) int64
    """
    n_delay = max(mx, my, mx_raw)
    n_feat = X_sc.shape[1]
    n_raw_summary = raw_summary.shape[1]
    inp_size_a = n_feat * mx + my
    inp_size_b = n_raw_summary * mx_raw

    sort_idx = np.argsort(session_ids, kind="stable")
    s_sorted = session_ids[sort_idx]
    X_sorted = X_sc[sort_idx]
    y_sorted = y_sc[sort_idx]
    r_sorted = raw_summary[sort_idx]

    _, first_occ, counts = np.unique(s_sorted, return_index=True, return_counts=True)

    if max_sessions is not None and max_sessions < len(first_occ):
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(first_occ), size=max_sessions, replace=False)
        chosen.sort()
        first_occ = first_occ[chosen]
        counts = counts[chosen]

    inputs_a, inputs_b, targets, sid_out, t_out = [], [], [], [], []

    for start, cnt in zip(first_occ, counts):
        if cnt <= n_delay:
            continue
        X_s = X_sorted[start : start + cnt]
        y_s = y_sorted[start : start + cnt]
        r_s = r_sorted[start : start + cnt]
        sid = s_sorted[start]

        for t in range(n_delay, cnt):
            exog_window = X_s[t - mx : t][::-1].flatten()
            past_y = y_s[t - my : t][::-1]
            raw_window = r_s[t - mx_raw : t][::-1].flatten()
            inputs_a.append(np.concatenate([exog_window, past_y]))
            inputs_b.append(raw_window)
            targets.append(y_s[t])
            sid_out.append(sid)
            t_out.append(t)

    if len(inputs_a) == 0:
        return (np.zeros((0, inp_size_a), dtype=np.float32), np.zeros((0, inp_size_b), dtype=np.float32),
                np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=object), np.zeros((0,), dtype=np.int64))

    return (np.array(inputs_a, dtype=np.float32), np.array(inputs_b, dtype=np.float32),
            np.array(targets, dtype=np.float32), np.array(sid_out, dtype=object),
            np.array(t_out, dtype=np.int64))


def build_sequence_windows(
    X_sc: np.ndarray,
    y_sc: np.ndarray,
    session_ids: np.ndarray,
    seq_len: int = 4,
    max_sessions: int = None,
    raw_detect: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build (seq_len, n_features) 3-D windows for Attention-BiLSTM.

    Each sample is a rolling window of `seq_len` past exogenous rows
    within the same charging session (no cross-session leakage). Already
    correctly excludes the current timestep `t` (see
    build_narx_windows_per_session's docstring for why that matters).

    Uses sort-based grouping for efficiency with large datasets.
    max_sessions: if set, randomly subsample to this many sessions.
    raw_detect: optional (N, RAW_DETECT_DIM) array, read at the target's own
        timestep t (same-bin cross-check, not part of the input window).

    Returns
    -------
    inputs      : (N, seq_len, n_features)  float32
    targets     : (N,)                      float32
    raw_detect_w: (N, RAW_DETECT_DIM)       float32 (zeros if not provided)
    session_ids_w: (N,)                     object (session id per row)
    """
    n_feat = X_sc.shape[1]
    n_raw  = raw_detect.shape[1] if raw_detect is not None else RAW_DETECT_DIM

    sort_idx = np.argsort(session_ids, kind="stable")
    s_sorted = session_ids[sort_idx]
    X_sorted = X_sc[sort_idx]
    y_sorted = y_sc[sort_idx]
    r_sorted = raw_detect[sort_idx] if raw_detect is not None else None

    _, first_occ, counts = np.unique(s_sorted, return_index=True, return_counts=True)

    if max_sessions is not None and max_sessions < len(first_occ):
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(first_occ), size=max_sessions, replace=False)
        chosen.sort()
        first_occ = first_occ[chosen]
        counts    = counts[chosen]

    inputs, targets, raw_out, sid_out, t_out = [], [], [], [], []

    for start, cnt in zip(first_occ, counts):
        if cnt <= seq_len:
            continue
        X_s = X_sorted[start : start + cnt]
        y_s = y_sorted[start : start + cnt]
        r_s = r_sorted[start : start + cnt] if r_sorted is not None else None
        sid = s_sorted[start]

        for t in range(seq_len, cnt):
            inputs.append(X_s[t - seq_len : t])
            targets.append(y_s[t])
            raw_out.append(r_s[t] if r_s is not None else np.zeros(n_raw, dtype=np.float32))
            sid_out.append(sid)
            t_out.append(t)

    if len(inputs) == 0:
        return (np.zeros((0, seq_len, n_feat), dtype=np.float32), np.zeros((0,), dtype=np.float32),
                np.zeros((0, n_raw), dtype=np.float32), np.zeros((0,), dtype=object),
                np.zeros((0,), dtype=np.int64))

    return (np.array(inputs, dtype=np.float32), np.array(targets, dtype=np.float32),
            np.array(raw_out, dtype=np.float32), np.array(sid_out, dtype=object),
            np.array(t_out, dtype=np.int64))


class NARXDataset(Dataset):
    def __init__(self, inputs: np.ndarray, targets: np.ndarray):
        self.X = torch.tensor(inputs,  dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SequenceDataset(Dataset):
    """Dataset for Attention-BiLSTM: inputs are (seq_len, n_features) tensors."""
    def __init__(self, inputs: np.ndarray, targets: np.ndarray):
        # inputs: (N, seq_len, n_features)
        self.X = torch.tensor(inputs,  dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_datasets(
    df_train: pd.DataFrame,
    df_estim: pd.DataFrame,
    mx: int = 2,
    my: int = 2,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    batch_size: int = 64,
    model_type: str = "narx",    # "narx" | "bilstm" | "fnn"
    seq_len: int = 4,            # only used when model_type="bilstm"
    max_train_sessions: int = 10000,   # cap training sessions for tractability
    max_estim_sessions: int = 5000,    # cap estimation sessions for tractability
) -> dict:

    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)

    # Clip outlier targets: max L2 charger output is ~0.64 kWh/5min (32A×240V×5/60/1000).
    # Values up to 1.0 kWh add a safety margin. Without clipping, outliers (up to 39 kWh)
    # compress all normal values into a tiny [0, 0.016] region of scaled space.
    Y_CLIP = 1.0
    y_tr_raw = np.clip(y_tr_raw, 0.0, Y_CLIP)
    y_es_raw = np.clip(y_es_raw, 0.0, Y_CLIP)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_tr_sc = scaler_X.fit_transform(X_tr_raw).astype(np.float32)
    y_tr_sc = scaler_y.fit_transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)

    X_es_sc = scaler_X.transform(X_es_raw).astype(np.float32)
    y_es_sc = scaler_y.transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)

    if model_type == "bilstm":
        X_tr_w, y_tr_w, r_tr_w, sid_tr_w, t_tr_w = build_sequence_windows(
            X_tr_sc, y_tr_sc, s_tr, seq_len=seq_len,
            max_sessions=max_train_sessions, raw_detect=r_tr_raw)
        X_es_w, y_es_w, r_es_w, sid_es_w, t_es_w = build_sequence_windows(
            X_es_sc, y_es_sc, s_es, seq_len=seq_len,
            max_sessions=max_estim_sessions, raw_detect=r_es_raw)
        DatasetCls = SequenceDataset
    elif model_type == "fnn":
        # Traditional feedforward baseline: same exogenous window depth (mx)
        # as NARX, but my=0 — no autoregressive/endogenous feedback at all.
        X_tr_w, y_tr_w, r_tr_w, sid_tr_w, t_tr_w = build_narx_windows_per_session(
            X_tr_sc, y_tr_sc, s_tr, mx=mx, my=0,
            max_sessions=max_train_sessions, raw_detect=r_tr_raw)
        X_es_w, y_es_w, r_es_w, sid_es_w, t_es_w = build_narx_windows_per_session(
            X_es_sc, y_es_sc, s_es, mx=mx, my=0,
            max_sessions=max_estim_sessions, raw_detect=r_es_raw)
        DatasetCls = NARXDataset
    else:
        X_tr_w, y_tr_w, r_tr_w, sid_tr_w, t_tr_w = build_narx_windows_per_session(
            X_tr_sc, y_tr_sc, s_tr, mx=mx, my=my,
            max_sessions=max_train_sessions, raw_detect=r_tr_raw)
        X_es_w, y_es_w, r_es_w, sid_es_w, t_es_w = build_narx_windows_per_session(
            X_es_sc, y_es_sc, s_es, mx=mx, my=my,
            max_sessions=max_estim_sessions, raw_detect=r_es_raw)
        DatasetCls = NARXDataset

    # 4. Temporal split on the training windows
    n = len(y_tr_w)
    
    # Paper uses physical sample sizes: if enough data, take them directly
    # 32966 + 14129 = 47095. Total 47k.
    n_train = int(n * (1 - val_ratio - test_ratio))
    n_val   = int(n * val_ratio)

    X_train, y_train = X_tr_w[:n_train],            y_tr_w[:n_train]
    X_val,   y_val   = X_tr_w[n_train:n_train+n_val], y_tr_w[n_train:n_train+n_val]
    X_test,  y_test  = X_tr_w[n_train+n_val:],       y_tr_w[n_train+n_val:]

    # On a CUDA box, overlap host->device transfer with compute via pinned
    # memory + worker processes; on CPU-only dev machines this would just
    # add overhead, so keep it opt-in and off by default there.
    _cuda = torch.cuda.is_available()
    _num_workers = int(os.environ.get("DATALOADER_WORKERS", 4 if _cuda else 0))

    def loader(x, y, shuffle=False):
        return DataLoader(
            DatasetCls(x, y), batch_size=batch_size, shuffle=shuffle,
            num_workers=_num_workers, pin_memory=_cuda,
            persistent_workers=_num_workers > 0,
        )

    if model_type == "bilstm":
        shape_info = {"seq_len": X_tr_w.shape[1] if len(X_tr_w) else 0,
                      "n_features": X_tr_w.shape[2] if len(X_tr_w) else 0}
        print(f"[INFO] BiLSTM window: seq_len={shape_info['seq_len']}  n_features={shape_info['n_features']}")
    else:
        shape_info = {"input_size": X_tr_w.shape[1] if len(X_tr_w) else 0}
        print(f"[INFO] NARX input size: {shape_info['input_size']}")
    print(f"[INFO] Split sizes — train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}")
    print(f"       estim: {len(y_es_w)}")

    return {
        "loaders": {
            "train": loader(X_train, y_train, shuffle=False),
            "val":   loader(X_val,   y_val),
            "test":  loader(X_test,  y_test),
            "estim": loader(X_es_w,  y_es_w),
        },
        "scalers": {"X": scaler_X, "y": scaler_y},
        "shapes":  shape_info,
        "raw": {
            "X_train_w": X_tr_w, "y_train_w": y_tr_w,
            "X_estim_w": X_es_w, "y_estim_w": y_es_w,
            # Raw-telemetry detection features, aligned 1:1 with y_train_w/y_estim_w
            # (zeros if the processed CSV predates preprocess_static.py's raw
            # feature extraction — see RAW_DETECT_COLS docstring above).
            "raw_detect_train_w": r_tr_w, "raw_detect_estim_w": r_es_w,
            # Session ID per windowed row (unlike site_ids_train/estim below,
            # these ARE aligned 1:1 with X_train_w/X_estim_w) — lets the
            # cascade Stage-2 window builder recover (session, position) for
            # each row without crossing session boundaries when gathering
            # neighbor context.
            "session_ids_train_w": sid_tr_w, "session_ids_estim_w": sid_es_w,
            # Within-session position (0-indexed from that session's first raw
            # bin) for each windowed row — used together with session_ids_*_w
            # to look up the raw pooled-sequence context for the cascade
            # Stage-2 predictor via cascade_windows.get_context_window().
            "t_train_w": t_tr_w, "t_estim_w": t_es_w,
            # Pass through site IDs for per-site evaluation
            "site_ids_train": df_train["siteID"].values if "siteID" in df_train.columns else None,
            "site_ids_estim": df_estim["siteID"].values if "siteID" in df_estim.columns else None,
        },
    }
