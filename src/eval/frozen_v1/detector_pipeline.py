"""
Shared IF+CUSUM Detection Pipeline
─────────────────────────────────────────────────────────────────
Factored out of compr2.py so every comparison/eval script (NARX,
Attention-BiLSTM, FNN, future estimators) uses the exact same
detector implementation instead of copy-pasted variants that can
drift out of sync.
"""

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score,
)


def get_eoe(model, X, y_w, sy, device=None, batch_size=2048):
    """Run inference in batches and return (y_true, y_pred, EoE) in original scale."""
    model.eval()
    device = device or next(model.parameters()).device
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            preds.append(model(xb).cpu().numpy().flatten())
    p = np.concatenate(preds) if preds else np.zeros((0,), dtype=np.float32)
    yt = sy.inverse_transform(y_w.reshape(-1, 1)).flatten()
    yp = sy.inverse_transform(p.reshape(-1, 1)).flatten()
    return yt, yp, np.abs(yt - yp)


def single_step(eoe, k, h):
    return (np.maximum(0.0, np.abs(eoe) - k) >= h).astype(int)


def _local_zscore(x: np.ndarray, w: int = 20) -> np.ndarray:
    """Rolling |x - local_mean| / local_std over a window of w samples."""
    roll_mean = np.convolve(x, np.ones(w) / w, mode="same")
    roll_mean2 = np.convolve(x ** 2, np.ones(w) / w, mode="same")
    roll_std = np.sqrt(np.maximum(0.0, roll_mean2 - roll_mean ** 2)) + 1e-8
    return np.abs(x - roll_mean) / roll_std


def build_if_features(eoe, raw_telemetry=None, add_discrepancy_zscore=False):
    """
    4-D feature vector: [EoE, EoE^2, |ΔEoE|, local z-score].

    raw_telemetry: optional (N, k) array of raw-~4s-telemetry-derived detection
    features (see findings.md Section 10 / dataset.py RAW_DETECT_COLS) to append
    as extra dimensions. None (default) reproduces the original 4-D behaviour
    exactly, so every existing caller of this function is unaffected unless it
    explicitly opts in.

    add_discrepancy_zscore: opt-in (default False, so every existing caller —
    two_stage(), if_candidates(), if_scores() — is byte-for-byte unaffected
    unless it explicitly passes True). When True and raw_telemetry is given,
    appends a rolling local z-score of raw_telemetry's first column
    (discrepancy, by the build_raw_telemetry_features convention) — mirroring
    the z_loc treatment EoE already gets. Tests the hypothesis (findings.md
    Section 11.14) that discrepancy was only ever visible to IF as a raw
    magnitude, never as "surprising relative to this session's recent trend,"
    the way EoE already is.
    """
    d_eoe = np.concatenate([[0.0], np.abs(np.diff(eoe))])
    rz = _local_zscore(eoe)
    feats = np.column_stack([eoe, eoe ** 2, d_eoe, rz])
    if raw_telemetry is not None:
        feats = np.column_stack([feats, raw_telemetry])
        if add_discrepancy_zscore:
            feats = np.column_stack([feats, _local_zscore(raw_telemetry[:, 0])])
    return feats.astype(np.float32)


def build_raw_telemetry_features(y_observed: np.ndarray, raw_detect: np.ndarray) -> np.ndarray:
    """
    Detection features derived from raw ~4-second telemetry (findings.md
    Section 10), independent of the EoE signal:

      physics_discrepancy — |y_observed - rawPhysicsEstimate|. rawPhysicsEstimate
        is computed during preprocessing from raw current samples, a channel an
        FDI attack that only manipulates the *reported* aggregate never touches.
        Near-zero under normal operation, large under attack, regardless of
        whether the estimator's own prediction happens to be wrong that step.
      rawSpectralHighFreqRatio / rawSpectralEntropy — passed through as-is;
        genuine electrical noise has real high-frequency spectral content a
        network-layer-fabricated value would not reproduce.

    raw_detect columns (dataset.py RAW_DETECT_COLS):
      [rawPhysicsEstimate, rawCurrentStd, rawSpectralHighFreqRatio, rawSpectralEntropy]
    """
    phys_est = raw_detect[:, 0]
    hf_ratio = raw_detect[:, 2]
    entropy = raw_detect[:, 3]
    discrepancy = np.abs(y_observed - phys_est)
    return np.column_stack([discrepancy, hf_ratio, entropy]).astype(np.float32)


MIN_PREVALENCE_FOR_SEARCH = 5e-2  # 5%


def tune_h(eoe_clean, eoe_val_att, gt_v, min_prec=0.90):
    """Recall-priority CUSUM threshold selection with a distribution-shift cap.

    Extreme-rarity fallback (findings.md Section 15.10-15.12): if the
    VALIDATION SLICE's attack PREVALENCE (positives / total — the
    population this function is actually evaluated against; see 15.12's
    note that this is meaningfully smaller than the full test/estim set,
    so an earlier 0.1% cutoff calibrated against the WRONG population size
    never triggered) falls below MIN_PREVALENCE_FOR_SEARCH, the precision/
    recall search below is structurally unable to satisfy any reasonable
    precision floor: at prevalence this low, even near-perfect recall
    requires an almost impossibly tight decision boundary (a handful of
    false positives already swamps precision), so the search's "optimal"
    threshold ends up tuned to ONE random validation attack instance's
    specific magnitude, which does not transfer to a DIFFERENT random
    instance at test time (verified empirically: on a genuinely
    single-event scenario — 201 fixed-duration attacked samples, ~0.02%
    prevalence at full-estim-set scale, ~0.2% at the smaller validation-
    slice scale actually checked here — this search collapsed to a
    threshold catching 0/201 real attacks, while the base paper's own
    static Q1/Q3-spread IQR rule — calibrated purely from the CLEAN
    distribution, never touching the sparse attacked examples at all —
    caught 52/201 on the identical scenario). Falls back to that same
    static, distribution-only rule (k=5 IQR spread) instead of searching,
    for exactly this regime. 5% gives a wide margin above single-event
    scenarios at any realistic validation-slice size in this project
    (observed ~0.2%) while staying safely below burst attacks' ~10%
    density, so every existing burst-attack caller is unaffected.
    """
    k = np.mean(eoe_clean) * 0.5

    n_pos = int(np.sum(gt_v))
    prevalence = n_pos / len(gt_v) if len(gt_v) > 0 else 0.0
    if prevalence < MIN_PREVALENCE_FOR_SEARCH:
        q1, q3 = np.percentile(eoe_clean, 25), np.percentile(eoe_clean, 75)
        iqr = q3 - q1
        h_static = q3 + 5.0 * iqr
        return 0.0, h_static

    h_cap = np.percentile(eoe_clean, 99) * 3.5
    low = np.percentile(eoe_clean, 75)
    high = np.percentile(eoe_clean, 99.9) * 4.0

    cands = np.sort(np.unique(np.concatenate([
        np.linspace(low, high, 200),
        np.percentile(eoe_val_att, np.linspace(0.5, 99.5, 100)),
    ])))

    best_h = None
    for floor in [min_prec, 0.85, 0.80, 0.75, 0.70]:
        best_h_pass, best_rec_pass = None, 0.0
        for h in cands:
            if h > h_cap:
                continue
            pred = single_step(eoe_val_att, k, h)
            p = precision_score(gt_v, pred, zero_division=0)
            r = recall_score(gt_v, pred, zero_division=0)
            if r > 0 and p >= floor and r > best_rec_pass:
                best_rec_pass = r
                best_h_pass = h
        if best_h_pass is not None:
            best_h = best_h_pass
            break

    if best_h is None:
        best_h, best_f1 = cands[0], -1.0
        for h in cands:
            f1_v = f1_score(gt_v, single_step(eoe_val_att, k, h), zero_division=0)
            if f1_v > best_f1:
                best_f1, best_h = f1_v, h

    return k, best_h


def if_candidates(eoe_fit, eoe_test, raw_fit=None, raw_test=None, seed=42,
                   n_estimators=200, contamination=0.12, subsample=15_000,
                   add_discrepancy_zscore=False):
    """
    Fit a 4-D (or N-D, with raw_fit/raw_test) Isolation Forest on clean
    features and score the test set. Extracted from two_stage() so it can be
    reused standalone as a high-recall CANDIDATE generator — e.g. the cascade
    detector's Stage 1 (findings.md Section 11), which replaces two_stage()'s
    CUSUM stage with a learned Stage-2 confirmation step instead.

    add_discrepancy_zscore: see build_if_features. Default False, so this
    function's existing behaviour for every existing caller is unaffected.
    """
    rng = np.random.default_rng(seed)
    feats_fit = build_if_features(eoe_fit, raw_fit, add_discrepancy_zscore)
    feats_test = build_if_features(eoe_test, raw_test, add_discrepancy_zscore)
    idx = rng.choice(len(feats_fit), min(subsample, len(feats_fit)), replace=False)
    ifo = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed)
    ifo.fit(feats_fit[idx])
    return (ifo.decision_function(feats_test) < 0).astype(int)


def if_scores(eoe_fit, eoe_test, raw_fit=None, raw_test=None, seed=42,
              n_estimators=200, contamination=0.12, subsample=15_000,
              add_discrepancy_zscore=False):
    """
    Same IF fit as if_candidates(), but returns the CONTINUOUS anomaly score
    (higher = more anomalous — negated from sklearn's convention, where more
    negative is more anomalous) instead of a binary label. Used as an input
    feature to the cascade's learned combiner (findings.md Section 11.8)
    rather than being hard-thresholded into a candidate/not-candidate split.

    add_discrepancy_zscore: see build_if_features. Default False, so this
    function's existing behaviour for every existing caller is unaffected.
    """
    rng = np.random.default_rng(seed)
    feats_fit = build_if_features(eoe_fit, raw_fit, add_discrepancy_zscore)
    feats_test = build_if_features(eoe_test, raw_test, add_discrepancy_zscore)
    idx = rng.choice(len(feats_fit), min(subsample, len(feats_fit)), replace=False)
    ifo = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed)
    ifo.fit(feats_fit[idx])
    return -ifo.decision_function(feats_test)


def two_stage(eoe_fit, eoe_test, eoe_val, gt_v, seed=42, raw_fit=None, raw_test=None):
    """
    Two-stage detector: 4-D (or N-D, if raw_fit/raw_test given) Isolation Forest
    (Stage 1) AND recall-priority CUSUM with distribution-shift cap (Stage 2).
    Returns (if_labels, cusum_labels, combined_labels, k, h).

    raw_fit/raw_test: optional raw-telemetry feature blocks (see
    build_raw_telemetry_features) aligned to eoe_fit/eoe_test respectively,
    appended to the IF's feature vector. None (default) is the original 4-D
    behaviour.
    """
    if_lbl = if_candidates(eoe_fit, eoe_test, raw_fit, raw_test, seed=seed)

    k, h = tune_h(eoe_fit, eoe_val, gt_v)
    cs_lbl = single_step(eoe_test, k, h)

    if k == 0.0:
        # tune_h's extreme-rarity fallback (findings.md Section 15.10) was
        # used — k==0.0 is an exact, reliable marker: the normal search
        # path computes k=mean(eoe_clean)*0.5, which is only ever exactly
        # 0.0 if eoe_clean's mean is exactly 0 (never happens with real
        # continuous error data). That fallback borrows IQR's THRESHOLD
        # (Q3+5*IQR) but single_step's point-wise decision has no
        # persistence requirement, unlike IQR's own q=5-consecutive-spike
        # smoothing (evaluate.py's sliding_window_declare) — borrowing
        # only the threshold value left CUSUM ~10x noisier than IQR on an
        # almost-identical threshold (findings.md Section 15.14: real run
        # showed FP=23,516 for CUSUM vs FP=2,559 for IQR at similar h).
        # Apply the SAME persistence rule IQR uses in this regime so the
        # comparison isn't just threshold-vs-threshold but detector-
        # design-vs-detector-design, matching what actually made IQR more
        # robust here.
        from src.eval.frozen_v1.evaluate import sliding_window_declare
        cs_lbl = sliding_window_declare(cs_lbl.astype(bool), q=5)

    comb = ((if_lbl == 1) & (cs_lbl == 1)).astype(int)
    return if_lbl, cs_lbl, comb, k, h


def metrics(gt, pred):
    cm = confusion_matrix(gt, pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0, 0], 0, 0, 0)
    return dict(acc=accuracy_score(gt, pred),
                prec=precision_score(gt, pred, zero_division=0),
                rec=recall_score(gt, pred, zero_division=0),
                f1=f1_score(gt, pred, zero_division=0),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
