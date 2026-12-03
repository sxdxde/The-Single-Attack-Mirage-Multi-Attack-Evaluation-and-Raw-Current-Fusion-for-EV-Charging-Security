"""
Paper-Replication Evaluation — NARX vs Fusion-NARX, base-paper methodology
─────────────────────────────────────────────────────────────────
Reproduces Basumatary et al.'s evaluation methodology (findings.md Section
15) as closely as this project's data source allows, on the SAME
dataset window (caltech site, Dec 2020 - Jan 2021, via
preprocess_static.py's PREPROCESS_SITE/PREPROCESS_DATE_START/END filter),
rather than this project's usual full-archive dataset:

  - Attack model : inject_single_halt_attack() (evaluate.py) — ONE isolated
    contiguous window forced to 0, matching the paper's stated attack
    EFFECT ("actual energy delivered is 0 due to FDI"). NOT their exact
    causal mechanism (a `minutesAvailable` field our data source doesn't
    carry) — a disclosed proxy, not a literal reimplementation.
  - Detector     : global IQR (k=5 multiplier, q=5 consecutive-spike
    sliding window) via evaluate.py's compute_iqr_bounds/flag_spikes/
    sliding_window_declare — the same primitives already in this repo,
    written to match the paper's Section IV-F/V-D exactly. NOT this
    project's usual IF+CUSUM two-stage detector.

Usage:
    python -m src.eval.eval_paper_replication

Requires (paper-window subset, NOT the main dataset/checkpoints):
    data/processed/acn_train_clean_paperwindow.csv
    data/processed/acn_estim_clean_paperwindow.csv
    checkpoints/narx_best_paperwindow.pt, scalers_paperwindow.pkl
    checkpoints/fusion_narx_best_paperwindow.pt, fusion_narx_scalers_paperwindow.pkl
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # frozen copy sits one level deeper
sys.path.insert(0, ROOT)

from src.data.dataset import (
    prepare_features, build_narx_windows_per_session, build_fusion_windows_per_session,
    RAW_DETECT_SUMMARY_COLS,
)
from src.models.narx import NARXNet
from src.models.fusion_narx import FusionNARXNet
from src.eval.frozen_v1.evaluate import inject_single_halt_attack, compute_iqr_bounds, flag_spikes, sliding_window_declare
from src.eval.frozen_v1.detector_pipeline import get_eoe

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

MX, MY, MX_RAW = 2, 2, 2
Y_CLIP = 1.0
IQR_K = 5.0
IQR_Q = 5
ATTACK_SEED = 42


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


def iqr_evaluate(y_true, y_pred, k=IQR_K, q=IQR_Q, seed=ATTACK_SEED, attack_fn=None):
    """Paper-style global IQR detection: calibrate bounds on the CLEAN EoE
    (matches evaluate.py's existing evaluate() convention), inject the
    single-halt attack, flag spikes, apply the q-consecutive sliding window,
    and return the same metric set the paper reports (Table VII).

    attack_fn: (y_true, seed) -> (y_attacked, gt_labels). Defaults to the
    fixed halt_len=201 attack (unchanged existing behavior — correct at
    full-archive scale). Pass inject_single_halt_attack_proportional
    instead when testing at a dataset scale close to the paper's own
    (findings.md Section 15.17), so the injected attack preserves the
    paper's actual ~1.42% ratio rather than becoming a disproportionately
    large fraction of a much smaller dataset."""
    if attack_fn is None:
        attack_fn = lambda y, s: inject_single_halt_attack(y, halt_len=201, seed=s)
    y_att, gt = attack_fn(y_true, seed)
    eoe_clean = np.abs(y_true - y_pred)
    eoe_att = np.abs(y_att - y_pred)

    lb, ub = compute_iqr_bounds(eoe_clean, k=k)
    spikes = flag_spikes(eoe_att, lb, ub)
    detected = sliding_window_declare(spikes, q=q)

    cm = confusion_matrix(gt, detected)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0, 0], 0, 0, 0)
    return {
        "acc": accuracy_score(gt, detected),
        "prec": precision_score(gt, detected, zero_division=0),
        "rec": recall_score(gt, detected, zero_division=0),
        "f1": f1_score(gt, detected, zero_division=0),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "lb": lb, "ub": ub, "n_attacked": int(gt.sum()),
    }


def main():
    train_csv = os.path.join(PROC_DIR, "acn_train_clean_paperwindow.csv")
    estim_csv = os.path.join(PROC_DIR, "acn_estim_clean_paperwindow.csv")
    _require(train_csv, "Run preprocess_static.py with PREPROCESS_SITE/PREPROCESS_DATE_START/END set first.")
    _require(os.path.join(CKPT_DIR, "narx_best_paperwindow.pt"),
              "Run `python -m src.train.train --data-suffix _paperwindow` first.")
    _require(os.path.join(CKPT_DIR, "fusion_narx_best_paperwindow.pt"),
              "Run `python -m src.train.train_fusion_narx --data-suffix _paperwindow` first.")

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    print(f"[INFO] Paper-window dataset: train={len(df_train):,} rows "
          f"({df_train['sessionID'].nunique():,} sessions), "
          f"estim={len(df_estim):,} rows ({df_estim['sessionID'].nunique():,} sessions)")
    print(f"[INFO] Paper reports: 32,966 train / 14,129 estim samples, 169 sessions total")

    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)
    y_tr_raw = np.clip(y_tr_raw, 0.0, Y_CLIP)
    y_es_raw = np.clip(y_es_raw, 0.0, Y_CLIP)

    results = {}

    # ── NARX ─────────────────────────────────────────────────────────────
    with open(os.path.join(CKPT_DIR, "scalers_paperwindow.pkl"), "rb") as f:
        narx_scalers = pickle.load(f)
    X_tr_sc_n = narx_scalers["X"].transform(X_tr_raw).astype(np.float32)
    y_tr_sc_n = narx_scalers["y"].transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    X_es_sc_n = narx_scalers["X"].transform(X_es_raw).astype(np.float32)
    y_es_sc_n = narx_scalers["y"].transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)

    Xa_es_n, y_es_w_n, _, _, _ = build_narx_windows_per_session(
        X_es_sc_n, y_es_sc_n, s_es, mx=MX, my=MY, max_sessions=None, raw_detect=r_es_raw)

    narx = NARXNet(Xa_es_n.shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, "narx_best_paperwindow.pt"), map_location="cpu"))
    y_true_n, y_pred_n, _ = get_eoe(narx, Xa_es_n, y_es_w_n, narx_scalers["y"])
    results["NARX+IQR (this project, paper-window)"] = iqr_evaluate(y_true_n, y_pred_n)

    # ── Fusion-NARX ──────────────────────────────────────────────────────
    with open(os.path.join(CKPT_DIR, "fusion_narx_scalers_paperwindow.pkl"), "rb") as f:
        fusion_scalers = pickle.load(f)
    r_tr_summary = r_tr_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    r_es_summary = r_es_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]

    X_tr_sc_f = fusion_scalers["X"].transform(X_tr_raw).astype(np.float32)
    y_tr_sc_f = fusion_scalers["y"].transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    X_es_sc_f = fusion_scalers["X"].transform(X_es_raw).astype(np.float32)
    y_es_sc_f = fusion_scalers["y"].transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_es_sc_f = fusion_scalers["raw_summary"].transform(r_es_summary).astype(np.float32)

    Xa_es_f, Xb_es_f, y_es_w_f, _, _ = build_fusion_windows_per_session(
        X_es_sc_f, y_es_sc_f, s_es, r_es_sc_f, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=None)

    fusion = FusionNARXNet(Xa_es_f.shape[1], Xb_es_f.shape[1], 10, 4)
    fusion.load_state_dict(torch.load(os.path.join(CKPT_DIR, "fusion_narx_best_paperwindow.pt"), map_location="cpu"))
    y_true_f, y_pred_f, _ = get_eoe_fusion(fusion, Xa_es_f, Xb_es_f, y_es_w_f, fusion_scalers["y"])
    results["Fusion-NARX+IQR (this project, paper-window)"] = iqr_evaluate(y_true_f, y_pred_f)

    # ── Report, styled like the paper's Table VII ───────────────────────
    lines = [
        "=" * 86,
        "  Paper-Replication Comparison (Basumatary et al., IEEE T-TE 2025 methodology)",
        "=" * 86,
        "",
        "  Reference (paper, Table VII):",
        f"    {'NARX NN':<40}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}",
        f"    {'':<40}{'99.4%':>8}{'74.5%':>8}{'97.5%':>8}{'84.4%':>8}",
        "",
        f"  {'Model':<42}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}",
        "-" * 86,
    ]
    for name, m in results.items():
        lines.append(f"  {name:<42}{m['acc']*100:>9.2f}%{m['prec']*100:>10.2f}%"
                      f"{m['rec']*100:>8.2f}%{m['f1']*100:>7.2f}%")
    lines += ["", "  Confusion matrices (TP/FP/FN/TN) + IQR bounds:", "-" * 86]
    for name, m in results.items():
        lines.append(f"  {name:<42} TP={m['tp']:<6} FP={m['fp']:<6} FN={m['fn']:<6} TN={m['tn']:<6} "
                      f"n_attacked={m['n_attacked']}  LB={m['lb']:.4e}  UB={m['ub']:.4e}")
    lines += ["", "=" * 86]

    print("\n".join(lines))
    report_path = os.path.join(OUT_DIR, "paper_replication_metrics.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n[DONE] Report -> {report_path}")


if __name__ == "__main__":
    main()
