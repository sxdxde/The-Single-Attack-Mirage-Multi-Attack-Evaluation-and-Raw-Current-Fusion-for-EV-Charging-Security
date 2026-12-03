"""
Two-Stage Cascade Detector — Evaluation (v2, with learned combiner)
─────────────────────────────────────────────────────────────────
Three signals computed per estimation timestep:
  1. Stage-1 IF continuous anomaly score, over EoE + raw-telemetry summary
     features (existing detector, unchanged, run as a scorer not a hard gate).
  2. Stage-2 EoE-channel reconstruction error: MaskedContextGRU's error
     reconstructing the masked bin's EoE from bidirectional neighbor context.
  3. Stage-2 discrepancy-channel reconstruction error: same, for the
     physics-discrepancy channel.

v1 used a rigid cascade (Stage 1 hard-filters candidates, Stage 2 confirms
via a hand-tuned threshold) and, separately, reconstructed the wrong target
(raw current, which the attack never touches — findings.md Section 11.7). v2
fixes both: Stage 2 now reconstructs attack-sensitive channels, AND instead
of another hand-tuned threshold, a small LEARNED logistic-regression
combiner is fit on a labeled validation slice to weigh the three signals
together — directly answering the "learnable parameter for identifying
TP/FP combinations" request (findings.md Section 11.8).

Everything upstream of the combiner stays self-supervised / label-free
(Stage 1's IF fits on clean-data statistics only; Stage 2 trains on clean
data only). Only the small combiner (3 features, ~4 parameters) touches
labels, using the same validation slice tune_h already used elsewhere in
this codebase — not a new dependency.

Usage:
    python -m src.eval.cascade_eval

Requires:
    checkpoints/narx_best.pt, scalers.pkl
    checkpoints/cascade_stage2_best.pt, cascade_stage2_scaler.pkl
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.dataset import build_datasets
from src.data.cascade_windows import build_session_pool_lookup, get_context_window
from src.models.narx import NARXNet
from src.models.cascade_stage2 import MaskedContextGRU
from src.eval.evaluate import inject_fdi_attacks
from src.eval.detector_pipeline import (
    get_eoe, if_scores, build_raw_telemetry_features, metrics,
)

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

ATTACK_FRACTION = 0.10
SCALE_RANGE = (1.0, 2.0)
SEED = 42


def _require(path, hint):
    if not os.path.exists(path):
        print(f"[ERROR] Missing {path}\n        {hint}")
        sys.exit(1)


def _stage2_errors(feat2: np.ndarray, sid_w: np.ndarray, t_w: np.ndarray,
                    lookup: dict, model: MaskedContextGRU, window_radius: int) -> np.ndarray:
    """
    Per-row Stage-2 reconstruction squared error, one column per channel
    (e.g. [eoe_err, discrepancy_err]). NaN where no context is available
    (too close to a session boundary) — caller imputes.
    """
    n = len(sid_w)
    err = np.full((n, model.n_channels), np.nan, dtype=np.float32)
    contexts, valid_pos = [], []
    for i in range(n):
        ctx = get_context_window(lookup, sid_w[i], int(t_w[i]), window_radius)
        if ctx is not None:
            contexts.append(ctx)
            valid_pos.append(i)
    if not contexts:
        return err

    model.eval()
    ctx_arr = np.array(contexts)
    with torch.no_grad():
        X = torch.tensor(ctx_arr, dtype=torch.float32)
        X_masked = model.mask_center(X)
        pred = model(X_masked).numpy()
    true_center = ctx_arr[:, model.center, :]
    sq_err = (pred - true_center) ** 2
    for pos, e in zip(valid_pos, sq_err):
        err[pos] = e
    return err


def _impute_missing(err_val: np.ndarray, err_test: np.ndarray) -> None:
    """Fill NaN (no-context) rows with the validation set's own per-column
    median — a neutral fallback, computed only from validation to avoid any
    test-set leakage. In-place on both arrays."""
    n_missing_val = int(np.any(np.isnan(err_val), axis=1).sum())
    n_missing_test = int(np.any(np.isnan(err_test), axis=1).sum())
    print(f"[INFO] Stage 2 no-context rows (session too short for the window): "
          f"val {n_missing_val}/{len(err_val)} ({100*n_missing_val/max(1,len(err_val)):.1f}%), "
          f"test {n_missing_test}/{len(err_test)} ({100*n_missing_test/max(1,len(err_test)):.1f}%) "
          f"— these fall back to the validation-median imputed value.")
    for col in range(err_val.shape[1]):
        col_vals = err_val[:, col]
        med = float(np.nanmedian(col_vals)) if not np.all(np.isnan(col_vals)) else 0.0
        err_val[np.isnan(err_val[:, col]), col] = med
        err_test[np.isnan(err_test[:, col]), col] = med


def evaluate_cascade(estimator, raw, scaler_y, stage2, feat2_scaler, window_radius,
                      lookup_train, lookup_estim, seed=SEED):
    X_tr, y_tr_w = raw["X_train_w"], raw["y_train_w"]
    X_es, y_es_w = raw["X_estim_w"], raw["y_estim_w"]
    sid_tr_w, t_tr_w = raw["session_ids_train_w"], raw["t_train_w"]
    sid_es_w, t_es_w = raw["session_ids_estim_w"], raw["t_estim_w"]

    y_tr_true, y_tr_pred, eoe_tr = get_eoe(estimator, X_tr, y_tr_w, scaler_y)
    y_es_true, y_es_pred, _ = get_eoe(estimator, X_es, y_es_w, scaler_y)

    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=seed)
    eoe_att = np.abs(y_att - y_es_pred)

    n_tr = len(eoe_tr)
    n_val = int(n_tr * 0.15)
    eoe_fit = eoe_tr[: n_tr - n_val]

    y_val_true = y_tr_true[n_tr - n_val:]
    y_val_pred = y_tr_pred[n_tr - n_val:]
    y_val_att, gt_val = inject_fdi_attacks(y_val_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=7)
    eoe_val_att = np.abs(y_val_att - y_val_pred)

    sid_val_w, t_val_w = sid_tr_w[n_tr - n_val:], t_tr_w[n_tr - n_val:]

    # ── Stage 1: continuous anomaly scores (not hard-thresholded) ──────────
    raw_fit = build_raw_telemetry_features(y_tr_true[: n_tr - n_val], raw["raw_detect_train_w"][: n_tr - n_val])
    raw_val = build_raw_telemetry_features(y_val_att, raw["raw_detect_train_w"][n_tr - n_val:])
    raw_test = build_raw_telemetry_features(y_att, raw["raw_detect_estim_w"])

    s1_val = if_scores(eoe_fit, eoe_val_att, raw_fit, raw_val, seed=seed)
    s1_test = if_scores(eoe_fit, eoe_att, raw_fit, raw_test, seed=seed)

    # Same IF, but with a rolling local z-score of discrepancy added as a 5th
    # dimension (findings.md Section 11.14) — tests whether "surprising
    # relative to this session's recent trend" (the thing Stage 2's masked-
    # context reconstruction was trying, and twice failing, to add) helps
    # when given to Stage 1 directly instead, via the cheapest possible
    # mechanism.
    s1_val_zloc = if_scores(eoe_fit, eoe_val_att, raw_fit, raw_val, seed=seed,
                             add_discrepancy_zscore=True)
    s1_test_zloc = if_scores(eoe_fit, eoe_att, raw_fit, raw_test, seed=seed,
                              add_discrepancy_zscore=True)

    # ── Stage 2: [EoE, discrepancy] reconstruction error ────────────────────
    disc_val = raw_val[:, 0]
    disc_test = raw_test[:, 0]
    feat2_val = feat2_scaler.transform(np.column_stack([eoe_val_att, disc_val])).astype(np.float32)
    feat2_test = feat2_scaler.transform(np.column_stack([eoe_att, disc_test])).astype(np.float32)

    err_val = _stage2_errors(feat2_val, sid_val_w, t_val_w, lookup_train, stage2, window_radius)
    err_test = _stage2_errors(feat2_test, sid_es_w, t_es_w, lookup_estim, stage2, window_radius)
    _impute_missing(err_val, err_test)

    # ── Standardize combiner inputs (fit on validation only) so coefficient
    # magnitudes are actually comparable across features, and run a 3-way
    # ablation (stage1-only / stage2-only / combined) to see how much each
    # stage genuinely contributes rather than reading tea leaves from one
    # jointly-fit model under possible multicollinearity ──────────────────
    X_val_full = np.column_stack([s1_val, err_val[:, 0], err_val[:, 1], s1_val_zloc])
    X_test_full = np.column_stack([s1_test, err_test[:, 0], err_test[:, 1], s1_test_zloc])

    feat_scaler = StandardScaler()
    X_val_std = feat_scaler.fit_transform(X_val_full)
    X_test_std = feat_scaler.transform(X_test_full)

    variants = {
        "stage1_only":       [0],
        "stage2_only":       [1, 2],
        "combined":          [0, 1, 2],
        "stage1_disc_zloc":  [3],
    }
    names_full = ["stage1_if_score", "stage2_eoe_recon_err", "stage2_discrepancy_recon_err",
                  "stage1_if_score_with_disc_zloc"]

    results = {}
    for name, cols in variants.items():
        clf = LogisticRegression(class_weight="balanced", max_iter=2000)
        clf.fit(X_val_std[:, cols], gt_val)
        pred = clf.predict(X_test_std[:, cols])
        coefs = dict(zip([names_full[c] for c in cols], clf.coef_[0].tolist()))
        results[name] = {
            "metrics": metrics(gt, pred),
            "pred": pred,
            "coefs": coefs,
            "intercept": float(clf.intercept_[0]),
        }

    return results, gt


def main():
    train_csv = os.path.join(PROC_DIR, "acn_train_clean.csv")
    estim_csv = os.path.join(PROC_DIR, "acn_estim_clean.csv")
    _require(train_csv, "Run src/data/preprocess_static.py first.")
    _require(os.path.join(CKPT_DIR, "narx_best.pt"), "Run `python -m src.train.train` first.")
    _require(os.path.join(CKPT_DIR, "cascade_stage2_best.pt"),
              "Run `python -m src.train.train_cascade_stage2` first.")

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    with open(os.path.join(CKPT_DIR, "scalers.pkl"), "rb") as f:
        sn = pickle.load(f)["y"]
    dn = build_datasets(df_train, df_estim, mx=2, my=2, val_ratio=0.15, test_ratio=0.15,
                        batch_size=256, model_type="narx",
                        max_train_sessions=10000, max_estim_sessions=5000)
    narx = NARXNet(dn["raw"]["X_train_w"].shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, "narx_best.pt"), map_location="cpu"))

    with open(os.path.join(CKPT_DIR, "cascade_stage2_scaler.pkl"), "rb") as f:
        s2meta = pickle.load(f)
    feat2_scaler = s2meta["feat2_scaler"]
    window_radius = s2meta["window_radius"]
    n_channels = s2meta["n_channels"]
    stage2 = MaskedContextGRU(window_radius=window_radius, n_channels=n_channels, hidden_size=4)
    stage2.load_state_dict(torch.load(os.path.join(CKPT_DIR, "cascade_stage2_best.pt"), map_location="cpu"))

    if not np.any(dn["raw"]["raw_detect_estim_w"]):
        print("[ERROR] Raw-telemetry columns are all zero — re-run preprocess_static.py first.")
        sys.exit(1)

    # Stage-2 lookup needs [EoE, discrepancy] per (session, t), which depends
    # on the estimator's own predictions — not a static per-row CSV column —
    # so it's built by running NARX once over the full per-session stream for
    # train and estim (same helper train_cascade_stage2.py uses to build its
    # own training targets). max_sessions=None here (unlike training's own
    # subsample) so the lookup covers EVERY session the separately-subsampled
    # windowed estimator arrays might reference — otherwise a candidate whose
    # session fell outside a smaller lookup subsample would silently lose its
    # context and fall back to "unconfirmable", undercounting real detections
    # for no principled reason.
    print("[INFO] Building [EoE, discrepancy] lookup tables (train + estim, full session coverage)...")
    from src.train.train_cascade_stage2 import _build_eoe_discrepancy_stream

    feat2_train_full, sid_train_stream, t_train_stream = _build_eoe_discrepancy_stream(df_train, max_sessions=None)
    feat2_train_full_sc = feat2_scaler.transform(feat2_train_full).astype(np.float32)
    lookup_train = build_session_pool_lookup(feat2_train_full_sc, sid_train_stream)

    feat2_estim_full, sid_estim_stream, t_estim_stream = _build_eoe_discrepancy_stream(df_estim, max_sessions=None)
    feat2_estim_full_sc = feat2_scaler.transform(feat2_estim_full).astype(np.float32)
    lookup_estim = build_session_pool_lookup(feat2_estim_full_sc, sid_estim_stream)

    print("[INFO] Running cascade evaluation (NARX estimator)...")
    results, gt = evaluate_cascade(
        narx, dn["raw"], sn, stage2, feat2_scaler, window_radius,
        lookup_train, lookup_estim, seed=SEED,
    )

    lines = [
        "=" * 78,
        "  Two-Stage Cascade Detector v2 — 4-way combiner ablation",
        "  (stage1_if_score standardized; stage2 = [eoe_recon_err, discrepancy_recon_err];",
        "   stage1_disc_zloc = plain IF score + rolling local z-score of discrepancy)",
        "=" * 78,
        "",
        f"{'Variant':<18}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}",
        "-" * 78,
    ]
    order = ["stage1_only", "stage2_only", "combined", "stage1_disc_zloc"]
    for name in order:
        m = results[name]["metrics"]
        lines.append(
            f"{name:<18}{m['acc']*100:>9.2f}%{m['prec']*100:>10.2f}%"
            f"{m['rec']*100:>8.2f}%{m['f1']*100:>7.2f}%"
        )
    lines += ["", "Confusion matrices (TP/FP/FN/TN):", "-" * 78]
    for name in order:
        m = results[name]["metrics"]
        lines.append(f"{name:<18} TP={m['tp']:<7} FP={m['fp']:<7} FN={m['fn']:<7} TN={m['tn']}")
    lines += ["", "Learned coefficients (standardized input scale):", "-" * 78]
    for name in order:
        r = results[name]
        coef_str = "  ".join(f"{k}={v:+.4f}" for k, v in r["coefs"].items())
        lines.append(f"{name:<18} {coef_str}  intercept={r['intercept']:+.4f}")
    lines += ["", "=" * 78]

    print("\n".join(lines))
    report_path = os.path.join(OUT_DIR, "cascade_eval_metrics.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n[DONE] Report -> {report_path}")


if __name__ == "__main__":
    main()
