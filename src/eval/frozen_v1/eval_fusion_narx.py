"""
Fusion-NARX Evaluation — head-to-head against plain NARX (findings.md Section 13)
─────────────────────────────────────────────────────────────────
Tests the actual hypothesis behind Fusion-NARX: does seeing past-window
raw-telemetry summary features (modality B) alongside the existing
exogenous+endogenous window (modality A) make the CLEAN-DATA regression more
accurate, tightening the EoE noise floor and — through the exact same
IF+CUSUM detector pipeline every other estimator in this project uses —
reducing false positives without needing a new detector at all.

Reuses the SAME two_stage()/tune_h()/metrics() detector machinery as
compare_all_models.py, same attack fraction/seed, so the reported numbers
are directly comparable to the existing NARX+IF-CUSUM baseline (~97.20% F1).

Usage:
    python -m src.eval.eval_fusion_narx

Requires:
    checkpoints/narx_best.pt, scalers.pkl
    checkpoints/fusion_narx_best.pt, fusion_narx_scalers.pkl
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # frozen copy sits one level deeper
sys.path.insert(0, ROOT)

from src.data.dataset import (
    prepare_features, build_narx_windows_per_session, build_fusion_windows_per_session,
    RAW_DETECT_SUMMARY_COLS,
)
from src.models.narx import NARXNet
from src.models.fusion_narx import FusionNARXNet
from src.eval.frozen_v1.evaluate import inject_fdi_attacks, inject_single_halt_attack, inject_single_halt_attack_proportional
from src.eval.frozen_v1.detector_pipeline import get_eoe, build_raw_telemetry_features, two_stage, metrics, single_step

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

ATTACK_FRACTION = 0.10
SCALE_RANGE = (1.0, 2.0)
SEED = 42
MX, MY, MX_RAW = 2, 2, 2
MAX_TRAIN_SESSIONS = 10000
MAX_ESTIM_SESSIONS = 5000
Y_CLIP = 1.0


def _require(path, hint):
    if not os.path.exists(path):
        print(f"[ERROR] Missing {path}\n        {hint}")
        sys.exit(1)


def get_eoe_fusion(model, Xa, Xb, y_w, sy, device=None, batch_size=2048):
    model.eval()
    device = device or next(model.parameters()).device
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xa), batch_size):
            xa = torch.tensor(Xa[i:i + batch_size], dtype=torch.float32, device=device)
            xb = torch.tensor(Xb[i:i + batch_size], dtype=torch.float32, device=device)
            preds.append(model(xa, xb).cpu().numpy().flatten())
    p = np.concatenate(preds) if preds else np.zeros((0,), dtype=np.float32)
    yt = sy.inverse_transform(y_w.reshape(-1, 1)).flatten()
    yp = sy.inverse_transform(p.reshape(-1, 1)).flatten()
    return yt, yp, np.abs(yt - yp)


def _default_attack_fn(y, seed):
    return inject_fdi_attacks(y, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=seed)


def _single_halt_attack_fn(y, seed):
    return inject_single_halt_attack(y, halt_len=201, seed=seed)


def _proportional_single_halt_attack_fn(y, seed):
    """Findings.md Section 15.17 — use with PREPROCESS_MAX_SESSIONS-scale
    (paper-scale) data, not full-archive data. See
    inject_single_halt_attack_proportional's docstring for why."""
    return inject_single_halt_attack_proportional(y, seed=seed)


def eval_pipeline(y_tr_true, y_tr_pred, eoe_tr, y_es_true, y_es_pred,
                   raw_detect_train_w, raw_detect_estim_w, seed=SEED, use_raw_telemetry=False,
                   attack_fn=None):
    """Identical logic to compare_all_models.py's eval_estimator_pipeline(),
    factored to accept (y_true, y_pred, eoe) directly so it works for both
    the single-input NARX model and the two-input FusionNARXNet model.

    Returns a diagnostic dict (findings.md Section 13.5) breaking the
    combined AND-gated result down into its two components — IF-only and
    CUSUM-only — plus the calibrated (k, h) and clean/attacked EoE summary
    stats, to see which stage is the bottleneck and whether tune_h actually
    adapted its threshold to a tighter estimator noise floor.

    attack_fn: (y_true, seed) -> (y_attacked, gt_labels). Defaults to
    _default_attack_fn (this project's own 10%-density burst attacks,
    unchanged existing behavior). Pass _single_halt_attack_fn instead to
    swap in the base paper's own single-halt attack scenario — isolates
    the DETECTOR as the only varying factor in a paper comparison
    (findings.md Section 15.9): same site, same estimators, same attack,
    only IF+CUSUM vs their global IQR differs.
    """
    if attack_fn is None:
        attack_fn = _default_attack_fn

    y_att, gt = attack_fn(y_es_true, seed)
    eoe_att = np.abs(y_att - y_es_pred)

    n_tr = len(eoe_tr)
    n_val = int(n_tr * 0.15)
    eoe_fit = eoe_tr[: n_tr - n_val]

    y_val_true = y_tr_true[n_tr - n_val:]
    y_val_pred = y_tr_pred[n_tr - n_val:]
    y_val_att, gt_val = attack_fn(y_val_true, 7)
    eoe_val_att = np.abs(y_val_att - y_val_pred)

    raw_fit = raw_test = None
    if use_raw_telemetry:
        raw_fit = build_raw_telemetry_features(y_tr_true[: n_tr - n_val], raw_detect_train_w[: n_tr - n_val])
        raw_test = build_raw_telemetry_features(y_att, raw_detect_estim_w)

    if_lbl, cs_lbl, comb, k, h = two_stage(eoe_fit, eoe_att, eoe_val_att, gt_val, seed=seed,
                                            raw_fit=raw_fit, raw_test=raw_test)

    # Validation-set self-check (findings.md Section 15.13): tune_h calibrates
    # k/h FROM eoe_val_att/gt_val but two_stage() never scores the detector
    # AGAINST that same slice — only the test/estim set. Running the
    # calibrated (k, h) back against the validation slice it came from
    # answers a different question than the test-set result: does the rule
    # even catch the ONE instance it was calibrated on, separately from
    # whether it generalizes to a DIFFERENT random instance at test time.
    # Useful specifically for diagnosing the extreme-rarity single-halt
    # scenario (Section 15.9-15.12), where "fits its own calibration
    # example but doesn't generalize" vs. "doesn't even fit its own
    # calibration example" are two different failure modes worth telling
    # apart.
    val_pred = single_step(eoe_val_att, k, h)

    eoe_att_clean = eoe_att[gt == 0]
    eoe_att_attacked = eoe_att[gt == 1]

    return {
        "combined": metrics(gt, comb),
        "if_only": metrics(gt, if_lbl),
        "cusum_only": metrics(gt, cs_lbl),
        "validation_self_check": metrics(gt_val, val_pred),
        "k": float(k),
        "h": float(h),
        "eoe_fit_mean": float(np.mean(eoe_fit)),
        "eoe_fit_p99": float(np.percentile(eoe_fit, 99)),
        "eoe_test_clean_mean": float(np.mean(eoe_att_clean)),
        "eoe_test_attacked_mean": float(np.mean(eoe_att_attacked)),
    }


def main(data_suffix: str = "", attack: str = "burst"):
    """data_suffix (default "", unchanged behavior): reads
    acn_train_clean<suffix>.csv/acn_estim_clean<suffix>.csv and
    <model>_best<suffix>.pt/<scalers><suffix>.pkl instead of the main files
    — e.g. "_paperwindow" to run this project's OWN detector pipeline
    (IF+CUSUM, inject_fdi_attacks bursts — the "whatever worked for us on
    all the sites" detector) on the caltech-only subset, giving NARX and
    Fusion-NARX identical input while keeping the downstream pipeline this
    project's own, rather than the base paper's IQR (findings.md Section
    15.7 — the user's explicit framing: same input to both models, model-
    specific/this-project's-own detector after that).

    attack: "burst" (default, unchanged) = this project's own 10%-density
    burst attacks. "single_halt" = the base paper's own attack scenario
    (findings.md Section 15.9) — the ONE setting to flip when the goal is
    isolating detector-vs-detector: same site, same estimators, same
    attack, only IF+CUSUM vs the paper's global IQR differs, so the
    resulting F1/precision/recall is directly comparable to their Table
    VII numbers (99.4%/74.5%/97.5%/84.4%)."""
    attack_fn = _single_halt_attack_fn if attack == "single_halt" else _default_attack_fn

    train_csv = os.path.join(PROC_DIR, f"acn_train_clean{data_suffix}.csv")
    estim_csv = os.path.join(PROC_DIR, f"acn_estim_clean{data_suffix}.csv")
    _require(train_csv, "Run src/data/preprocess_static.py first.")
    _require(os.path.join(CKPT_DIR, f"narx_best{data_suffix}.pt"),
              f"Run `python -m src.train.train --data-suffix {data_suffix}` first.")
    _require(os.path.join(CKPT_DIR, f"fusion_narx_best{data_suffix}.pt"),
              f"Run `python -m src.train.train_fusion_narx --data-suffix {data_suffix}` first.")

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)
    y_tr_raw = np.clip(y_tr_raw, 0.0, Y_CLIP)
    y_es_raw = np.clip(y_es_raw, 0.0, Y_CLIP)

    # ── Plain NARX (reproduces the existing ~97.20% F1 baseline) ───────────
    with open(os.path.join(CKPT_DIR, f"scalers{data_suffix}.pkl"), "rb") as f:
        narx_scalers = pickle.load(f)
    X_tr_sc_n = narx_scalers["X"].transform(X_tr_raw).astype(np.float32)
    y_tr_sc_n = narx_scalers["y"].transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    X_es_sc_n = narx_scalers["X"].transform(X_es_raw).astype(np.float32)
    y_es_sc_n = narx_scalers["y"].transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)

    Xa_tr_n, y_tr_w_n, r_tr_w_n, sid_tr_n, t_tr_n = build_narx_windows_per_session(
        X_tr_sc_n, y_tr_sc_n, s_tr, mx=MX, my=MY, max_sessions=MAX_TRAIN_SESSIONS, raw_detect=r_tr_raw)
    Xa_es_n, y_es_w_n, r_es_w_n, sid_es_n, t_es_n = build_narx_windows_per_session(
        X_es_sc_n, y_es_sc_n, s_es, mx=MX, my=MY, max_sessions=MAX_ESTIM_SESSIONS, raw_detect=r_es_raw)

    narx = NARXNet(Xa_tr_n.shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"narx_best{data_suffix}.pt"), map_location="cpu"))

    y_tr_true_n, y_tr_pred_n, eoe_tr_n = get_eoe(narx, Xa_tr_n, y_tr_w_n, narx_scalers["y"])
    y_es_true_n, y_es_pred_n, _ = get_eoe(narx, Xa_es_n, y_es_w_n, narx_scalers["y"])

    # ── Fusion-NARX ──────────────────────────────────────────────────────
    with open(os.path.join(CKPT_DIR, f"fusion_narx_scalers{data_suffix}.pkl"), "rb") as f:
        fusion_scalers = pickle.load(f)
    r_tr_summary = r_tr_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    r_es_summary = r_es_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]

    X_tr_sc_f = fusion_scalers["X"].transform(X_tr_raw).astype(np.float32)
    y_tr_sc_f = fusion_scalers["y"].transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_tr_sc_f = fusion_scalers["raw_summary"].transform(r_tr_summary).astype(np.float32)
    X_es_sc_f = fusion_scalers["X"].transform(X_es_raw).astype(np.float32)
    y_es_sc_f = fusion_scalers["y"].transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_es_sc_f = fusion_scalers["raw_summary"].transform(r_es_summary).astype(np.float32)

    Xa_tr_f, Xb_tr_f, y_tr_w_f, sid_tr_f, t_tr_f = build_fusion_windows_per_session(
        X_tr_sc_f, y_tr_sc_f, s_tr, r_tr_sc_f, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=MAX_TRAIN_SESSIONS)
    Xa_es_f, Xb_es_f, y_es_w_f, sid_es_f, t_es_f = build_fusion_windows_per_session(
        X_es_sc_f, y_es_sc_f, s_es, r_es_sc_f, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=MAX_ESTIM_SESSIONS)

    fusion = FusionNARXNet(Xa_tr_f.shape[1], Xb_tr_f.shape[1], 10, 4)
    fusion.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fusion_narx_best{data_suffix}.pt"), map_location="cpu"))

    y_tr_true_f, y_tr_pred_f, eoe_tr_f = get_eoe_fusion(fusion, Xa_tr_f, Xb_tr_f, y_tr_w_f, fusion_scalers["y"])
    y_es_true_f, y_es_pred_f, _ = get_eoe_fusion(fusion, Xa_es_f, Xb_es_f, y_es_w_f, fusion_scalers["y"])

    # Fusion windowing uses the same (mx, my, mx_raw) => same n_delay as NARX,
    # so raw_detect for the DETECTOR side (current-bin telemetry, unrelated to
    # the estimator's own modality-B input) can be rebuilt the same way NARX's
    # was, just re-run through build_narx_windows_per_session with the fusion
    # scaler's own X to get row-aligned raw_detect_w for this split.
    _, _, r_tr_w_f, _, _ = build_narx_windows_per_session(
        X_tr_sc_f, y_tr_sc_f, s_tr, mx=MX, my=MY, max_sessions=MAX_TRAIN_SESSIONS, raw_detect=r_tr_raw)
    _, _, r_es_w_f, _, _ = build_narx_windows_per_session(
        X_es_sc_f, y_es_sc_f, s_es, mx=MX, my=MY, max_sessions=MAX_ESTIM_SESSIONS, raw_detect=r_es_raw)

    # ── Clean-data noise-floor comparison (the actual hypothesis) ──────────
    print("=" * 78)
    print("  Clean-data EoE noise floor (train slice, no attacks) — lower is better")
    print("=" * 78)
    print(f"  NARX        : mean={eoe_tr_n.mean():.6e}  std={eoe_tr_n.std():.6e}")
    print(f"  Fusion-NARX : mean={eoe_tr_f.mean():.6e}  std={eoe_tr_f.std():.6e}")
    print()

    # ── Full detection pipeline, both with and without raw-telemetry bolt-on ──
    results = {}
    results["NARX+IF-CUSUM"] = eval_pipeline(
        y_tr_true_n, y_tr_pred_n, eoe_tr_n, y_es_true_n, y_es_pred_n, r_tr_w_n, r_es_w_n,
        attack_fn=attack_fn)
    results["Fusion-NARX+IF-CUSUM"] = eval_pipeline(
        y_tr_true_f, y_tr_pred_f, eoe_tr_f, y_es_true_f, y_es_pred_f, r_tr_w_f, r_es_w_f,
        attack_fn=attack_fn)

    if attack == "single_halt":
        print("=" * 78)
        print("  Paper reference (Basumatary et al., Table VII, NARX+IQR):")
        print("    Accuracy=99.4%  Precision=74.5%  Recall=97.5%  F1=84.4%")
        print("=" * 78)

    lines = [
        "=" * 78,
        f"  Fusion-NARX vs plain NARX — full detection pipeline (IF+CUSUM, seed=42, attack={attack})",
        "=" * 78,
        "",
        f"{'Model':<24}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}",
        "-" * 78,
    ]
    for name, r in results.items():
        m = r["combined"]
        lines.append(f"{name:<24}{m['acc']*100:>9.2f}%{m['prec']*100:>10.2f}%"
                      f"{m['rec']*100:>8.2f}%{m['f1']*100:>7.2f}%")
    lines += ["", "Confusion matrices (TP/FP/FN/TN):", "-" * 78]
    for name, r in results.items():
        m = r["combined"]
        lines.append(f"{name:<24} TP={m['tp']:<7} FP={m['fp']:<7} FN={m['fn']:<7} TN={m['tn']}")

    lines += ["", "=" * 78, "  Diagnostic: IF-only vs CUSUM-only vs Combined (Section 13.5)", "=" * 78]
    for name, r in results.items():
        lines.append(f"\n{name}:")
        lines.append(f"  calibrated k={r['k']:.6e}  h={r['h']:.6e}")
        lines.append(f"  eoe_fit (clean, train)   : mean={r['eoe_fit_mean']:.6e}  p99={r['eoe_fit_p99']:.6e}")
        lines.append(f"  eoe_test clean subset    : mean={r['eoe_test_clean_mean']:.6e}")
        lines.append(f"  eoe_test attacked subset : mean={r['eoe_test_attacked_mean']:.6e}")
        for stage in ["if_only", "cusum_only", "combined"]:
            m = r[stage]
            lines.append(f"  {stage:<12} Acc={m['acc']*100:>6.2f}%  Prec={m['prec']*100:>6.2f}%  Rec={m['rec']*100:>6.2f}%  "
                          f"F1={m['f1']*100:>6.2f}%  TP={m['tp']:<6} FP={m['fp']:<6} FN={m['fn']:<6} TN={m['tn']}")
        vm = r["validation_self_check"]
        lines.append(f"  {'val_self_check':<12} Acc={vm['acc']*100:>6.2f}%  Prec={vm['prec']*100:>6.2f}%  Rec={vm['rec']*100:>6.2f}%  "
                      f"F1={vm['f1']*100:>6.2f}%  TP={vm['tp']:<6} FP={vm['fp']:<6} FN={vm['fn']:<6} TN={vm['tn']}"
                      f"  (calibrated k/h scored against the SAME validation slice used to find them)")
    lines += ["", "=" * 78]

    attack_tag = "" if attack == "burst" else f"_{attack}"
    print("\n".join(lines))
    report_path = os.path.join(OUT_DIR, f"fusion_narx_eval_metrics{data_suffix}{attack_tag}.txt")
    with open(report_path, "w") as f:
        f.write(f"Clean-data EoE noise floor:\n"
                 f"  NARX        : mean={eoe_tr_n.mean():.6e}  std={eoe_tr_n.std():.6e}\n"
                 f"  Fusion-NARX : mean={eoe_tr_f.mean():.6e}  std={eoe_tr_f.std():.6e}\n\n")
        f.write("\n".join(lines))
    print(f"\n[DONE] Report -> {report_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-suffix", type=str, default="",
                        help="Read acn_train_clean<suffix>.csv/acn_estim_clean<suffix>.csv and "
                             "<model>_best<suffix>.pt/<scalers><suffix>.pkl instead of the main "
                             "files (e.g. '_paperwindow', findings.md Section 15.7).")
    parser.add_argument("--attack", type=str, default="burst", choices=["burst", "single_halt"],
                        help="'burst' (default, unchanged) = this project's own 10%%-density "
                             "burst attacks. 'single_halt' = base paper's own attack scenario "
                             "(findings.md Section 15.9), for a direct detector-vs-detector "
                             "comparison against their Table VII numbers.")
    args = parser.parse_args()
    main(data_suffix=args.data_suffix, attack=args.attack)
