"""
Paper/Slide Figure Generator
─────────────────────────────────────────────────────────────────
Produces a full set of publication-quality figures from this project's
REAL trained checkpoints on the REAL (main, full 3-site) dataset —
analogous to the base paper's Figs. 3-10 (energy-delivered signal,
actual-vs-estimated, EoE, detection-threshold plots) PLUS figures specific
to this project's own contributions (extended 6-model comparison
including Fusion-NARX, NARX-vs-Fusion-NARX noise-floor comparison,
confusion-matrix grid).

Every number/curve here comes from this project's already-tested
pipeline functions (get_eoe, eval_estimator_pipeline, eval_pipeline,
two_stage, tune_h, single_step, inject_fdi_attacks) — this script adds
ONLY the plotting layer, no new detection/estimation logic.

Usage:
    python -m src.eval.generate_paper_figures
    python -m src.eval.generate_paper_figures --ckpt-suffix _seed42

--ckpt-suffix (default "", unchanged legacy behaviour) selects the seeded
NARX / Fusion-NARX / FNN checkpoints and scalers written by
`train*.py --seed N --ckpt-suffix _seedN`. The paper's Table IV row and Figs.
3-6 use `_seed42`, i.e. the same checkpoints that
`python -m src.eval.eval_multiseed_fullscale --seeds 42` scores. Attention-
BiLSTM and the LSTM classifier have no seeded checkpoints and are always
loaded unsuffixed. The checkpoint files actually used are written to
results/figures/figure_data_summary.txt.

Requires (main dataset, NOT the paper-window subset):
    data/processed/acn_train_clean.csv, acn_estim_clean.csv
    checkpoints/narx_best.pt, scalers.pkl
    checkpoints/fusion_narx_best.pt, fusion_narx_scalers.pkl
    checkpoints/bilstm_best.pt, bilstm_scalers.pkl
    checkpoints/fnn_best.pt, fnn_scalers.pkl
    checkpoints/lstm_classifier_best.pt, lstm_classifier_scalers.pkl

Output:
    results/figures/fig01_*.png ... fig12_*.png  (300 DPI, print-ready)
    results/figures/figure_data_summary.txt      (exact numbers used, for citing in text)
"""

import argparse
import os
import sys
import pickle

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.dataset import build_datasets, RAW_DETECT_SUMMARY_COLS, prepare_features
from src.models.narx import NARXNet
from src.models.fusion_narx import FusionNARXNet
from src.models.attention_bilstm import AttentionBiLSTM
from src.models.fnn import FNNNet
from src.eval.evaluate import inject_fdi_attacks
from src.eval.detector_pipeline import get_eoe, two_stage, metrics, tune_h, single_step
from src.eval.compare_all_models import eval_estimator_pipeline, eval_lstm_classifier, COLORS as BASE_COLORS
from src.eval.eval_fusion_narx import get_eoe_fusion, eval_pipeline

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

ATTACK_FRACTION = 0.10
SCALE_RANGE = (1.0, 2.0)
SEED = 42
MX, MY, MX_RAW = 2, 2, 2
EXCERPT_LEN = 3000  # readable time-series excerpt length (full arrays are 100K+ rows)
DPI = 300

COLORS = dict(BASE_COLORS)
# one color per model, shared with every other figure script (scripts/figure_style.py)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from figure_style import MODEL_COLORS as _MC
COLORS.update({"NARX+IF-CUSUM": _MC["NARX"], "Fusion-NARX+IF-CUSUM": _MC["Fusion-NARX"], "FNN+IF-CUSUM": _MC["FNN"],
               "BiLSTM+IF-CUSUM": _MC["Attention-BiLSTM"], "LSTM-Classifier": _MC["LSTM classifier"]})

summary_lines = []


def _log(line=""):
    print(line)
    summary_lines.append(line)


def _require(path, hint):
    if not os.path.exists(path):
        print(f"[ERROR] Missing {path}\n        {hint}")
        sys.exit(1)


def _save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    _log(f"[DONE] {name}")


def _attacked_excerpt(y_true, y_pred, gt, length=EXCERPT_LEN):
    """Pick a window of `length` samples centered on an attacked region,
    so attack-scenario figures actually show an attack rather than a
    random clean slice."""
    attacked_idx = np.where(gt == 1)[0]
    if len(attacked_idx) == 0:
        start = 0
    else:
        center = attacked_idx[len(attacked_idx) // 2]
        start = max(0, center - length // 2)
    end = min(len(y_true), start + length)
    start = max(0, end - length)
    return y_true[start:end], y_pred[start:end], gt[start:end], start


def fig_energy_delivered(y_true, out_name="fig01_energy_delivered.png"):
    excerpt = y_true[:EXCERPT_LEN]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(excerpt, color="#1565C0", linewidth=0.6)
    ax.set_xlabel("Sample index (5-min timesteps)")
    ax.set_ylabel("Energy Delivered (kWh)")
    ax.set_title(f"Reported Energy Delivered per Timestamp — Excerpt ({EXCERPT_LEN:,} of "
                 f"{len(y_true):,} estimation-set samples)")
    ax.grid(alpha=0.25)
    _save(fig, out_name)


def fig_actual_vs_estimated(y_true, y_pred, title, out_name, excerpt=True):
    yt = y_true[:EXCERPT_LEN] if excerpt else y_true
    yp = y_pred[:EXCERPT_LEN] if excerpt else y_pred
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(yt, label="Actual (y)", color="#1565C0", linewidth=0.7)
    ax.plot(yp, label="Estimated (ŷ)", color="#EF6C00", linewidth=0.7, alpha=0.85)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Energy Delivered (kWh)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    _save(fig, out_name)


def fig_eoe(eoe, title, out_name, excerpt=True, attack_mask=None):
    e = eoe[:EXCERPT_LEN] if excerpt else eoe
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(e, color="#455A64", linewidth=0.6)
    if attack_mask is not None:
        am = attack_mask[:EXCERPT_LEN] if excerpt else attack_mask
        ax.fill_between(np.arange(len(e)), 0, e.max() * 1.05, where=am.astype(bool),
                         color="#C62828", alpha=0.15, label="Attacked region")
        ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Error of Estimation |y - ŷ|")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    _save(fig, out_name)


def fig_detection_threshold(eoe_test, gt, k, h, comb_pred, title, out_name, excerpt=True):
    if excerpt:
        yt, yp, gtm, start = _attacked_excerpt(eoe_test, eoe_test, gt, EXCERPT_LEN)
        e = eoe_test[start:start + EXCERPT_LEN]
        g = gt[start:start + EXCERPT_LEN]
        pred = comb_pred[start:start + EXCERPT_LEN]
    else:
        e, g, pred = eoe_test, gt, comb_pred

    x = np.arange(len(e))
    tp = (g == 1) & (pred == 1)
    fp = (g == 0) & (pred == 1)
    fn = (g == 1) & (pred == 0)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(x, e, color="#455A64", linewidth=0.5, label="EoE", zorder=1)
    ax.axhline(h + k, color="#C62828", linestyle="--", linewidth=1.2,
               label=f"CUSUM threshold (h+k={h+k:.4f})", zorder=2)
    ax.scatter(x[tp], e[tp], color="#2E7D32", s=14, label="True Positive", zorder=3)
    ax.scatter(x[fp], e[fp], color="#F9A825", s=14, label="False Positive", zorder=3)
    ax.scatter(x[fn], e[fn], color="#C62828", marker="x", s=20, label="False Negative", zorder=3)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Error of Estimation |y - ŷ|")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(alpha=0.25)
    _save(fig, out_name)


def fig_noise_floor_comparison(eoe_narx_clean, eoe_fusion_clean, out_name="fig09_noise_floor_comparison.png"):
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, np.percentile(np.concatenate([eoe_narx_clean, eoe_fusion_clean]), 99), 80)
    ax.hist(eoe_narx_clean, bins=bins, alpha=0.55, color=COLORS["NARX+IF-CUSUM"],
            label=f"NARX (mean={eoe_narx_clean.mean():.4e})", density=True)
    ax.hist(eoe_fusion_clean, bins=bins, alpha=0.55, color=COLORS["Fusion-NARX+IF-CUSUM"],
            label=f"Fusion-NARX (mean={eoe_fusion_clean.mean():.4e})", density=True)
    ax.set_xlabel("Clean-data Error of Estimation |y - ŷ|")
    ax.set_ylabel("Density")
    ax.set_title("Clean-Data EoE Noise Floor — NARX vs. Fusion-NARX (training slice, no attacks)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    _save(fig, out_name)


def fig_model_comparison_extended(results, order, out_name="fig10_model_comparison_extended.png"):
    fig, ax = plt.subplots(figsize=(14, 6))
    metric_keys = ["acc", "prec", "rec", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(metric_keys))
    bw = min(0.13, 0.85 / len(order))
    center = (len(order) - 1) / 2
    for i, name in enumerate(order):
        m = results[name]
        vals = [m[k] for k in metric_keys]
        bars = ax.bar(x + (i - center) * bw, vals, bw, label=name,
                      color=COLORS.get(name, f"C{i}"), alpha=0.88, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title("Extended Model Comparison — Including Fusion-NARX")
    ax.legend(fontsize=8, ncol=2, loc="upper center")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, out_name)


def fig_confusion_matrix_grid(results, order, out_name="fig11_confusion_matrices_grid.png"):
    n = len(order)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows))
    axes = np.array(axes).reshape(-1)
    for i, name in enumerate(order):
        m = results[name]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax = axes[i]
        im = ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center",
                        color="white" if cm[r, c] > cm.max() / 2 else "black", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred: Normal", "Pred: Attack"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True: Normal", "True: Attack"], fontsize=8)
        ax.set_title(f"{name}\nF1={m['f1']*100:.2f}%", fontsize=9)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Confusion Matrices — All Models", fontsize=13)
    fig.tight_layout()
    _save(fig, out_name)


def main(ckpt_suffix: str = ""):
    sfx = ckpt_suffix
    train_csv = os.path.join(PROC_DIR, "acn_train_clean.csv")
    estim_csv = os.path.join(PROC_DIR, "acn_estim_clean.csv")
    _require(train_csv, "Run src/data/preprocess_static.py first.")
    for name, ckpt in [
        (f"narx_best{sfx}.pt", "python -m src.train.train"),
        (f"fusion_narx_best{sfx}.pt", "python -m src.train.train_fusion_narx"),
        ("bilstm_best.pt", "python -m src.train.train_bilstm"),
        (f"fnn_best{sfx}.pt", "python -m src.train.train_fnn"),
        ("lstm_classifier_best.pt", "python -m src.train.train_lstm_classifier"),
    ]:
        _require(os.path.join(CKPT_DIR, name), f"Run `{ckpt}` first.")

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    _log("=" * 78)
    _log("  Paper Figure Generation — data provenance")
    _log("=" * 78)
    _log(f"  train rows: {len(df_train):,}   estim rows: {len(df_estim):,}")
    _log(f"  excerpt length used for time-series figures: {EXCERPT_LEN:,}")
    _log(f"  checkpoint suffix: {sfx!r}")
    _log(f"  NARX        -> checkpoints/narx_best{sfx}.pt, scalers{sfx}.pkl  "
         "(Figs. 3, 4, 5 and the NARX panel of Fig. 6)")
    _log(f"  Fusion-NARX -> checkpoints/fusion_narx_best{sfx}.pt, fusion_narx_scalers{sfx}.pkl  (Fig. 6)")
    _log(f"  FNN         -> checkpoints/fnn_best{sfx}.pt, fnn_scalers{sfx}.pkl  (Fig. 6)")
    _log("  Attention-BiLSTM -> checkpoints/bilstm_best.pt; LSTM classifier -> lstm_classifier_best.pt "
         "(no seeded checkpoints exist)")
    _log("")

    # ── NARX ─────────────────────────────────────────────────────────────
    with open(os.path.join(CKPT_DIR, f"scalers{sfx}.pkl"), "rb") as f:
        sn = pickle.load(f)["y"]
    dn = build_datasets(df_train, df_estim, mx=2, my=2, val_ratio=0.15, test_ratio=0.15,
                        batch_size=256, model_type="narx",
                        max_train_sessions=10000, max_estim_sessions=5000)
    narx = NARXNet(dn["raw"]["X_train_w"].shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"narx_best{sfx}.pt"), map_location="cpu"))

    y_tr_true_n, y_tr_pred_n, eoe_tr_n = get_eoe(narx, dn["raw"]["X_train_w"], dn["raw"]["y_train_w"], sn)
    y_es_true_n, y_es_pred_n, eoe_es_n = get_eoe(narx, dn["raw"]["X_estim_w"], dn["raw"]["y_estim_w"], sn)

    # ── Base-paper-style figures (NARX) ─────────────────────────────────
    fig_energy_delivered(y_es_true_n)
    fig_actual_vs_estimated(y_tr_true_n, y_tr_pred_n,
                             "NARX — Actual vs. Estimated (Training, open-loop)",
                             "fig02_narx_train_actual_vs_estimated.png")
    fig_eoe(eoe_tr_n, "NARX — Error of Estimation (Training)", "fig03_narx_train_eoe.png")
    fig_actual_vs_estimated(y_es_true_n, y_es_pred_n,
                             "NARX — Actual vs. Estimated (Estimation set, clean)",
                             "fig04_narx_estim_clean_actual_vs_estimated.png")
    fig_eoe(eoe_es_n, "NARX — Error of Estimation (Estimation set, clean)", "fig05_narx_estim_clean_eoe.png")

    # ── Under attack (this project's real burst-attack methodology) ─────
    y_att_n, gt_n = inject_fdi_attacks(y_es_true_n, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=SEED)
    eoe_att_n = np.abs(y_att_n - y_es_pred_n)
    y_att_ex, y_pred_ex, gt_ex, start = _attacked_excerpt(y_att_n, y_es_pred_n, gt_n)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_att_ex, label="Actual (attacked, y)", color="#1565C0", linewidth=0.7)
    ax.plot(y_pred_ex, label="Estimated (ŷ)", color="#EF6C00", linewidth=0.7, alpha=0.85)
    ax.fill_between(np.arange(len(gt_ex)), 0, max(y_att_ex.max(), y_pred_ex.max()) * 1.05,
                     where=gt_ex.astype(bool), color="#C62828", alpha=0.12, label="Attacked region")
    ax.set_xlabel("Sample index"); ax.set_ylabel("Energy Delivered (kWh)")
    ax.set_title("NARX — Actual vs. Estimated Under FDI Attack (burst injection)")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    _save(fig, "fig06_narx_estim_attacked_actual_vs_estimated.png")
    fig_eoe(eoe_att_n, "NARX — Error of Estimation Under FDI Attack", "fig07_narx_estim_attacked_eoe.png",
            attack_mask=gt_n)

    # ── Detection-threshold visualization (analogous to base paper Fig. 10) ──
    n_tr = len(eoe_tr_n)
    n_val = int(n_tr * 0.15)
    eoe_fit_n = eoe_tr_n[: n_tr - n_val]
    y_val_true_n = y_tr_true_n[n_tr - n_val:]
    y_val_pred_n = y_tr_pred_n[n_tr - n_val:]
    y_val_att_n, gt_val_n = inject_fdi_attacks(y_val_true_n, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=7)
    eoe_val_att_n = np.abs(y_val_att_n - y_val_pred_n)
    if_lbl_n, cs_lbl_n, comb_n, k_n, h_n = two_stage(eoe_fit_n, eoe_att_n, eoe_val_att_n, gt_val_n, seed=SEED)
    fig_detection_threshold(eoe_att_n, gt_n, k_n, h_n, comb_n,
                             f"NARX — IF+CUSUM Detection (k={k_n:.4e}, h={h_n:.4e})",
                             "fig08_narx_detection_threshold.png")

    # ── Fusion-NARX ──────────────────────────────────────────────────────
    with open(os.path.join(CKPT_DIR, f"fusion_narx_scalers{sfx}.pkl"), "rb") as f:
        fusion_scalers = pickle.load(f)
    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)
    y_tr_raw = np.clip(y_tr_raw, 0.0, 1.0)
    y_es_raw = np.clip(y_es_raw, 0.0, 1.0)
    from src.data.dataset import build_fusion_windows_per_session, build_narx_windows_per_session
    r_tr_summary = r_tr_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    r_es_summary = r_es_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    X_tr_sc_f = fusion_scalers["X"].transform(X_tr_raw).astype(np.float32)
    y_tr_sc_f = fusion_scalers["y"].transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_tr_sc_f = fusion_scalers["raw_summary"].transform(r_tr_summary).astype(np.float32)
    X_es_sc_f = fusion_scalers["X"].transform(X_es_raw).astype(np.float32)
    y_es_sc_f = fusion_scalers["y"].transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_es_sc_f = fusion_scalers["raw_summary"].transform(r_es_summary).astype(np.float32)

    Xa_tr_f, Xb_tr_f, y_tr_w_f, _, _ = build_fusion_windows_per_session(
        X_tr_sc_f, y_tr_sc_f, s_tr, r_tr_sc_f, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=10000)
    Xa_es_f, Xb_es_f, y_es_w_f, _, _ = build_fusion_windows_per_session(
        X_es_sc_f, y_es_sc_f, s_es, r_es_sc_f, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=5000)
    _, _, r_tr_w_f, _, _ = build_narx_windows_per_session(
        X_tr_sc_f, y_tr_sc_f, s_tr, mx=MX, my=MY, max_sessions=10000, raw_detect=r_tr_raw)
    _, _, r_es_w_f, _, _ = build_narx_windows_per_session(
        X_es_sc_f, y_es_sc_f, s_es, mx=MX, my=MY, max_sessions=5000, raw_detect=r_es_raw)

    fusion = FusionNARXNet(Xa_tr_f.shape[1], Xb_tr_f.shape[1], 10, 4)
    fusion.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fusion_narx_best{sfx}.pt"), map_location="cpu"))
    y_tr_true_f, y_tr_pred_f, eoe_tr_f = get_eoe_fusion(fusion, Xa_tr_f, Xb_tr_f, y_tr_w_f, fusion_scalers["y"])
    y_es_true_f, y_es_pred_f, eoe_es_f = get_eoe_fusion(fusion, Xa_es_f, Xb_es_f, y_es_w_f, fusion_scalers["y"])

    fig_noise_floor_comparison(eoe_tr_n, eoe_tr_f)

    r_ifcusum_f = eval_pipeline(y_tr_true_f, y_tr_pred_f, eoe_tr_f, y_es_true_f, y_es_pred_f,
                                 r_tr_w_f, r_es_w_f, seed=SEED)

    # ── BiLSTM, FNN, LSTM-Classifier, Naive (for the extended comparison) ──
    with open(os.path.join(CKPT_DIR, "bilstm_scalers.pkl"), "rb") as f:
        sb = pickle.load(f)["y"]
    db = build_datasets(df_train, df_estim, val_ratio=0.15, test_ratio=0.15,
                        batch_size=256, model_type="bilstm", seq_len=4,
                        max_train_sessions=10000, max_estim_sessions=5000)
    bilstm = AttentionBiLSTM(n_features=7, seq_len=4, hidden_size=128, num_layers=2, dropout=0.3)
    bilstm.load_state_dict(torch.load(os.path.join(CKPT_DIR, "bilstm_best.pt"), map_location="cpu"))
    m_bilstm, _, _ = eval_estimator_pipeline(bilstm, db["raw"], sb)

    with open(os.path.join(CKPT_DIR, f"fnn_scalers{sfx}.pkl"), "rb") as f:
        sf = pickle.load(f)["y"]
    dfn = build_datasets(df_train, df_estim, mx=2, my=0, val_ratio=0.15, test_ratio=0.15,
                         batch_size=256, model_type="fnn",
                         max_train_sessions=10000, max_estim_sessions=5000)
    fnn = FNNNet(input_size=dfn["raw"]["X_train_w"].shape[1], hidden_size=10)
    fnn.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fnn_best{sfx}.pt"), map_location="cpu"))
    m_fnn, _, _ = eval_estimator_pipeline(fnn, dfn["raw"], sf)

    m_lstm, _, _ = eval_lstm_classifier(df_train, df_estim)

    m_narx = metrics(gt_n, comb_n)

    results = {
        "NARX+IF-CUSUM": m_narx,
        "Fusion-NARX+IF-CUSUM": r_ifcusum_f["combined"],
        "BiLSTM+IF-CUSUM": m_bilstm,
        "FNN+IF-CUSUM": m_fnn,
        "LSTM-Classifier": m_lstm,
    }
    order = ["NARX+IF-CUSUM", "Fusion-NARX+IF-CUSUM", "BiLSTM+IF-CUSUM", "FNN+IF-CUSUM", "LSTM-Classifier"]

    fig_model_comparison_extended(results, order)
    fig_confusion_matrix_grid(results, order)

    _log("")
    _log("=" * 78)
    _log("  Final metrics used in figures (cite these exact numbers in text)")
    _log("=" * 78)
    for name in order:
        m = results[name]
        _log(f"  {name:<24} Acc={m['acc']*100:.2f}%  Prec={m['prec']*100:.2f}%  "
             f"Rec={m['rec']*100:.2f}%  F1={m['f1']*100:.2f}%  "
             f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")
    _log(f"\n  NARX clean EoE noise floor : mean={eoe_tr_n.mean():.6e}  std={eoe_tr_n.std():.6e}")
    _log(f"  Fusion-NARX clean EoE noise floor : mean={eoe_tr_f.mean():.6e}  std={eoe_tr_f.std():.6e}")
    _log(f"  NARX calibrated CUSUM: k={k_n:.6e}  h={h_n:.6e}")

    summary_path = os.path.join(OUT_DIR, "figure_data_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))
    print(f"\n[DONE] All figures -> {OUT_DIR}")
    print(f"[DONE] Data summary -> {summary_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-suffix", type=str, default="",
                    help='Checkpoint suffix for NARX/Fusion-NARX/FNN, e.g. "_seed42" (default: legacy unsuffixed).')
    main(ckpt_suffix=ap.parse_args().ckpt_suffix)
