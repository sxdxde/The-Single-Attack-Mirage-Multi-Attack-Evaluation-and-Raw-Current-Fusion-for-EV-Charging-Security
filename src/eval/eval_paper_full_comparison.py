"""
Full Paper Comparison — Paper's IQR vs Our IF+CUSUM, both estimators, one table
─────────────────────────────────────────────────────────────────
Merges eval_paper_replication.py's detector (the base paper's own global
IQR, computed HERE on our estimators — not just quoted as a historical
number from a different dataset) with eval_fusion_narx.py's detector
(this project's own IF+CUSUM, with the extreme-rarity `tune_h` fix,
findings.md Section 15.10) into ONE table.

Same site (caltech-only), same estimators (NARX, Fusion-NARX), same
attack scenario (single-halt, proportional to dataset scale — findings.md
Section 15.17) — only the DETECTOR varies. The paper's own historical
published number (their 14,129-sample dataset) is printed separately for
reference, and clearly labeled as NOT computed on this data.

Multi-seed sweep (findings.md Section 15.18): a single random attack
instance is a statistically noisy test at small (paper-matched) scale — a
single seed run showed only 40 attacked samples total, with detection
success dominated by WHERE that one random window happened to land, not
by detector quality. Runs the full comparison across N_SEEDS different
random attack positions and reports mean +/- std, rather than trusting
one draw.

Usage:
    python -m src.eval.eval_paper_full_comparison
    python -m src.eval.eval_paper_full_comparison --n-seeds 20

Requires (paper-window / caltech-only subset):
    checkpoints/narx_best_paperwindow.pt, scalers_paperwindow.pkl
    checkpoints/fusion_narx_best_paperwindow.pt, fusion_narx_scalers_paperwindow.pkl
    data/processed/acn_train_clean_paperwindow.csv
    data/processed/acn_estim_clean_paperwindow.csv
"""

import argparse
import os
import sys
import pickle

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.dataset import (
    prepare_features, build_narx_windows_per_session, build_fusion_windows_per_session,
    RAW_DETECT_SUMMARY_COLS,
)
from src.models.narx import NARXNet
from src.models.fusion_narx import FusionNARXNet
from src.eval.eval_fusion_narx import get_eoe_fusion, eval_pipeline
from src.eval.eval_paper_replication import iqr_evaluate
from src.eval.detector_pipeline import get_eoe
from src.eval.evaluate import inject_single_halt_attack_proportional

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

MX, MY, MX_RAW = 2, 2, 2
MAX_TRAIN_SESSIONS = 10000
MAX_ESTIM_SESSIONS = 5000
Y_CLIP = 1.0
N_SEEDS_DEFAULT = 10
BASE_SEED = 42


def _require(path, hint):
    if not os.path.exists(path):
        print(f"[ERROR] Missing {path}\n        {hint}")
        sys.exit(1)


def _proportional_attack_fn(y, seed):
    return inject_single_halt_attack_proportional(y, seed=seed)


def _load_estimators():
    """One-time load of both estimators + their EoE arrays on train/estim
    splits — expensive (checkpoint load, windowing, inference) but SEED-
    INDEPENDENT, so this runs once regardless of how many attack seeds are
    swept afterward."""
    train_csv = os.path.join(PROC_DIR, "acn_train_clean_paperwindow.csv")
    estim_csv = os.path.join(PROC_DIR, "acn_estim_clean_paperwindow.csv")
    _require(train_csv, "Run preprocess_static.py with PREPROCESS_SITE=caltech first.")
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

    print(f"[INFO] Paper-window (caltech-only) dataset: train={len(df_train):,} rows "
          f"({df_train['sessionID'].nunique():,} sessions), "
          f"estim={len(df_estim):,} rows ({df_estim['sessionID'].nunique():,} sessions)")

    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)
    y_tr_raw = np.clip(y_tr_raw, 0.0, Y_CLIP)
    y_es_raw = np.clip(y_es_raw, 0.0, Y_CLIP)

    # ── NARX ─────────────────────────────────────────────────────────────
    with open(os.path.join(CKPT_DIR, "scalers_paperwindow.pkl"), "rb") as f:
        narx_scalers = pickle.load(f)
    X_tr_sc_n = narx_scalers["X"].transform(X_tr_raw).astype(np.float32)
    y_tr_sc_n = narx_scalers["y"].transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    X_es_sc_n = narx_scalers["X"].transform(X_es_raw).astype(np.float32)
    y_es_sc_n = narx_scalers["y"].transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)

    Xa_tr_n, y_tr_w_n, r_tr_w_n, _, _ = build_narx_windows_per_session(
        X_tr_sc_n, y_tr_sc_n, s_tr, mx=MX, my=MY, max_sessions=MAX_TRAIN_SESSIONS, raw_detect=r_tr_raw)
    Xa_es_n, y_es_w_n, r_es_w_n, _, _ = build_narx_windows_per_session(
        X_es_sc_n, y_es_sc_n, s_es, mx=MX, my=MY, max_sessions=MAX_ESTIM_SESSIONS, raw_detect=r_es_raw)

    narx = NARXNet(Xa_tr_n.shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, "narx_best_paperwindow.pt"), map_location="cpu"))
    y_tr_true_n, y_tr_pred_n, eoe_tr_n = get_eoe(narx, Xa_tr_n, y_tr_w_n, narx_scalers["y"])
    y_es_true_n, y_es_pred_n, _ = get_eoe(narx, Xa_es_n, y_es_w_n, narx_scalers["y"])

    # ── Fusion-NARX ──────────────────────────────────────────────────────
    with open(os.path.join(CKPT_DIR, "fusion_narx_scalers_paperwindow.pkl"), "rb") as f:
        fusion_scalers = pickle.load(f)
    r_tr_summary = r_tr_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    r_es_summary = r_es_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    X_tr_sc_f = fusion_scalers["X"].transform(X_tr_raw).astype(np.float32)
    y_tr_sc_f = fusion_scalers["y"].transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_tr_sc_f = fusion_scalers["raw_summary"].transform(r_tr_summary).astype(np.float32)
    X_es_sc_f = fusion_scalers["X"].transform(X_es_raw).astype(np.float32)
    y_es_sc_f = fusion_scalers["y"].transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_es_sc_f = fusion_scalers["raw_summary"].transform(r_es_summary).astype(np.float32)

    Xa_tr_f, Xb_tr_f, y_tr_w_f, _, _ = build_fusion_windows_per_session(
        X_tr_sc_f, y_tr_sc_f, s_tr, r_tr_sc_f, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=MAX_TRAIN_SESSIONS)
    Xa_es_f, Xb_es_f, y_es_w_f, _, _ = build_fusion_windows_per_session(
        X_es_sc_f, y_es_sc_f, s_es, r_es_sc_f, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=MAX_ESTIM_SESSIONS)

    fusion = FusionNARXNet(Xa_tr_f.shape[1], Xb_tr_f.shape[1], 10, 4)
    fusion.load_state_dict(torch.load(os.path.join(CKPT_DIR, "fusion_narx_best_paperwindow.pt"), map_location="cpu"))
    y_tr_true_f, y_tr_pred_f, eoe_tr_f = get_eoe_fusion(fusion, Xa_tr_f, Xb_tr_f, y_tr_w_f, fusion_scalers["y"])
    y_es_true_f, y_es_pred_f, _ = get_eoe_fusion(fusion, Xa_es_f, Xb_es_f, y_es_w_f, fusion_scalers["y"])

    # Fusion windowing uses the same (mx, my, mx_raw) => same n_delay as NARX,
    # so raw_detect for the DETECTOR side (unused here since use_raw_telemetry
    # defaults to False in eval_pipeline, but required positionally) is
    # rebuilt the same way eval_fusion_narx.py's main() does.
    _, _, r_tr_w_f, _, _ = build_narx_windows_per_session(
        X_tr_sc_f, y_tr_sc_f, s_tr, mx=MX, my=MY, max_sessions=MAX_TRAIN_SESSIONS, raw_detect=r_tr_raw)
    _, _, r_es_w_f, _, _ = build_narx_windows_per_session(
        X_es_sc_f, y_es_sc_f, s_es, mx=MX, my=MY, max_sessions=MAX_ESTIM_SESSIONS, raw_detect=r_es_raw)

    return {
        "n": dict(y_tr_true=y_tr_true_n, y_tr_pred=y_tr_pred_n, eoe_tr=eoe_tr_n,
                  y_es_true=y_es_true_n, y_es_pred=y_es_pred_n,
                  r_tr_w=r_tr_w_n, r_es_w=r_es_w_n),
        "f": dict(y_tr_true=y_tr_true_f, y_tr_pred=y_tr_pred_f, eoe_tr=eoe_tr_f,
                  y_es_true=y_es_true_f, y_es_pred=y_es_pred_f,
                  r_tr_w=r_tr_w_f, r_es_w=r_es_w_f),
    }


def _run_single_seed(est, seed):
    """One seed's worth of the 4-way comparison. Proportional attack
    (findings.md Section 15.17): this script is used BOTH at full-archive
    scale (Sections 15.11-15.15) AND at PREPROCESS_MAX_SESSIONS paper-scale
    (Section 15.16 onward) — a fixed halt_len=201 becomes wildly wrong-sized
    in one regime or the other, so both detectors here use the PROPORTIONAL
    attack (preserves the paper's own ~1.42% ratio at whatever scale this
    script is actually run against)."""
    n, f = est["n"], est["f"]
    results = {}
    results["NARX + Paper's IQR"] = iqr_evaluate(
        n["y_es_true"], n["y_es_pred"], seed=seed, attack_fn=_proportional_attack_fn)

    r_ifcusum_n = eval_pipeline(n["y_tr_true"], n["y_tr_pred"], n["eoe_tr"], n["y_es_true"], n["y_es_pred"],
                                 n["r_tr_w"], n["r_es_w"], seed=seed, attack_fn=_proportional_attack_fn)
    results["NARX + Our IF-CUSUM"] = r_ifcusum_n["combined"]

    results["Fusion-NARX + Paper's IQR"] = iqr_evaluate(
        f["y_es_true"], f["y_es_pred"], seed=seed, attack_fn=_proportional_attack_fn)

    r_ifcusum_f = eval_pipeline(f["y_tr_true"], f["y_tr_pred"], f["eoe_tr"], f["y_es_true"], f["y_es_pred"],
                                 f["r_tr_w"], f["r_es_w"], seed=seed, attack_fn=_proportional_attack_fn)
    results["Fusion-NARX + Our IF-CUSUM"] = r_ifcusum_f["combined"]

    return results


def main(n_seeds: int = N_SEEDS_DEFAULT):
    est = _load_estimators()

    seeds = [BASE_SEED + i for i in range(n_seeds)]
    print(f"[INFO] Sweeping {n_seeds} random attack-position seeds: {seeds}")

    per_seed = {seed: _run_single_seed(est, seed) for seed in seeds}
    model_names = list(next(iter(per_seed.values())).keys())

    # ── Aggregate mean +/- std per model across seeds ───────────────────
    agg = {}
    for name in model_names:
        accs = [per_seed[s][name]["acc"] for s in seeds]
        precs = [per_seed[s][name]["prec"] for s in seeds]
        recs = [per_seed[s][name]["rec"] for s in seeds]
        f1s = [per_seed[s][name]["f1"] for s in seeds]
        agg[name] = {
            "acc_mean": np.mean(accs), "acc_std": np.std(accs),
            "prec_mean": np.mean(precs), "prec_std": np.std(precs),
            "rec_mean": np.mean(recs), "rec_std": np.std(recs),
            "f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
        }

    # ── Report ───────────────────────────────────────────────────────────
    lines = [
        "=" * 96,
        f"  Full Paper Comparison — caltech-only, single-halt attack, {n_seeds}-seed sweep "
        "(findings.md Section 15.18)",
        "=" * 96,
        "",
        "  Paper's OWN published number (Table VII, their 14,129-sample dataset — NOT computed here):",
        "    NARX+IQR      Acc=99.40%  Prec=74.50%  Rec=97.50%  F1=84.40%",
        "",
        f"  {'Model':<32}{'Accuracy':>16}{'Precision':>16}{'Recall':>16}{'F1':>16}",
        "  " + " " * 32 + f"{'(mean +/- std)':>16}" * 4,
        "-" * 96,
    ]
    for name in model_names:
        a = agg[name]
        lines.append(
            f"  {name:<32}"
            f"{a['acc_mean']*100:>7.2f}+/-{a['acc_std']*100:<5.2f}%"
            f"{a['prec_mean']*100:>7.2f}+/-{a['prec_std']*100:<5.2f}%"
            f"{a['rec_mean']*100:>7.2f}+/-{a['rec_std']*100:<5.2f}%"
            f"{a['f1_mean']*100:>7.2f}+/-{a['f1_std']*100:<5.2f}%"
        )

    lines += ["", "  Per-seed F1 breakdown (%):", "-" * 96]
    header = f"  {'Model':<32}" + "".join(f"{'seed'+str(s):>9}" for s in seeds)
    lines.append(header)
    for name in model_names:
        row = f"  {name:<32}" + "".join(f"{per_seed[s][name]['f1']*100:>8.2f}%" for s in seeds)
        lines.append(row)

    lines += ["", "=" * 96]

    print("\n".join(lines))
    report_path = os.path.join(OUT_DIR, "paper_full_comparison_multiseed_metrics.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n[DONE] Report -> {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS_DEFAULT,
                        help=f"Number of random attack-position seeds to sweep (default {N_SEEDS_DEFAULT}).")
    args = parser.parse_args()
    main(n_seeds=args.n_seeds)
