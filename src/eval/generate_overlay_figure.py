"""
Attack-window EoE overlay: NARX vs Fusion-FNN (and Fusion-NARX), seed-42 checkpoints
─────────────────────────────────────────────────────────────────
Uses the SAME excerpt as manuscript Fig. 5 (generate_paper_figures.py:
_attacked_excerpt, EXCERPT_LEN=3000, centred on the median attacked sample of
the seed-42 10%-density burst attack), so the window is fixed by the existing
pipeline rather than chosen for this comparison. Also reports whole-estimation-
set statistics so the excerpt can be judged against the full data.

Usage:
    python -m src.eval.generate_overlay_figure
Output:
    results/figures/fig17_eoe_overlay_attack_window.png
    results/overlay_attack_window_stats.txt
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.models.narx import NARXNet
from src.models.fusion_narx import FusionNARXNet
from src.models.fusion_fnn import FusionFNNNet
from src.eval.detector_pipeline import get_eoe
from src.eval.eval_fusion_narx import get_eoe_fusion
from src.eval.evaluate import inject_fdi_attacks
from src.eval.generate_paper_figures import _attacked_excerpt, EXCERPT_LEN, ATTACK_FRACTION, SCALE_RANGE
from src.eval.eval_multiseed_fullscale import _load_narx_raw, _load_fusion_raw, _load_fusion_fnn_raw, EVAL_SEED
from sklearn.metrics import roc_auc_score

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
SFX = "_seed42"


def main():
    df_train = pd.read_csv(os.path.join(PROC_DIR, "acn_train_clean.csv"))
    df_estim = pd.read_csv(os.path.join(PROC_DIR, "acn_estim_clean.csv"))
    for d in (df_train, df_estim):
        d["connectionTime"] = pd.to_datetime(d["connectionTime"], utc=True)

    narx_raw, narx_sy = _load_narx_raw(df_train, df_estim)
    narx = NARXNet(narx_raw["X_train_w"].shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"narx_best{SFX}.pt"), map_location="cpu"))
    y_true_n, y_pred_n, _ = get_eoe(narx, narx_raw["X_estim_w"], narx_raw["y_estim_w"], narx_sy)

    fd = _load_fusion_raw(df_train, df_estim)
    fnx = FusionNARXNet(fd["Xa_tr"].shape[1], fd["Xb_tr"].shape[1], 10, 4)
    fnx.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fusion_narx_best{SFX}.pt"), map_location="cpu"))
    y_true_fx, y_pred_fx, _ = get_eoe_fusion(fnx, fd["Xa_es"], fd["Xb_es"], fd["y_es_w"], fd["scaler_y"])

    fdf = _load_fusion_fnn_raw(df_train, df_estim)
    ffn = FusionFNNNet(fdf["Xa_tr"].shape[1], fdf["Xb_tr"].shape[1], 10, 4)
    ffn.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fusion_fnn_best{SFX}.pt"), map_location="cpu"))
    y_true_ff, y_pred_ff, _ = get_eoe_fusion(ffn, fdf["Xa_es"], fdf["Xb_es"], fdf["y_es_w"], fdf["scaler_y"])

    # Alignment: all three must score the identical target sequence.
    assert len(y_true_n) == len(y_true_fx) == len(y_true_ff), (len(y_true_n), len(y_true_fx), len(y_true_ff))
    assert np.allclose(y_true_n, y_true_fx, atol=1e-6) and np.allclose(y_true_n, y_true_ff, atol=1e-6), \
        "target sequences differ across models: windows are not aligned"

    y_att, gt = inject_fdi_attacks(y_true_n, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=EVAL_SEED)
    eoe = {"NARX": np.abs(y_att - y_pred_n),
           "Fusion-NARX": np.abs(y_att - y_pred_fx),
           "Fusion-FNN": np.abs(y_att - y_pred_ff)}

    lines = ["Attack-window EoE comparison, seed-42 checkpoints, seed-42 10%-density burst attack",
             f"N={len(gt):,} estimation samples, attacked={int(gt.sum()):,}", ""]
    lines.append(f"{'model':<12}{'mean EoE clean':>16}{'mean EoE attacked':>19}{'ratio':>8}{'AUC(|EoE|)':>12}"
                 f"{'excerpt: mean EoE attacked':>28}{'excerpt: mean EoE clean':>25}")
    _, _, gt_ex, start = _attacked_excerpt(y_att, y_pred_n, gt)
    sl = slice(start, start + EXCERPT_LEN)
    for n, e in eoe.items():
        ex, gx = e[sl], gt[sl]
        lines.append(f"{n:<12}{e[gt == 0].mean():>16.5f}{e[gt == 1].mean():>19.5f}"
                     f"{e[gt == 1].mean() / e[gt == 0].mean():>8.2f}{roc_auc_score(gt, e):>12.5f}"
                     f"{ex[gx == 1].mean():>28.5f}{ex[gx == 0].mean():>25.5f}")
    lines.append(f"\nexcerpt = samples [{start}, {start + EXCERPT_LEN}) ; attacked samples inside excerpt = "
                 f"{int(gt[sl].sum())}")
    open(os.path.join(ROOT, "results", "overlay_attack_window_stats.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))

    x = np.arange(EXCERPT_LEN)
    fig, ax = plt.subplots(figsize=(12, 4))
    g = gt[sl].astype(bool)
    ax.fill_between(x, 0, max(e[sl].max() for e in eoe.values()) * 1.05, where=g,
                    color="#C62828", alpha=0.10, label="Attacked region")
    ax.plot(x, eoe["NARX"][sl], color="#0072B2", linewidth=0.7, label="NARX")
    ax.plot(x, eoe["Fusion-FNN"][sl], color="#CC79A7", linewidth=0.7, label="Fusion-FNN")
    ax.set_xlabel("Sample index within excerpt")
    ax.set_ylabel("Error of Estimation |y - ŷ|")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(ROOT, "results", "figures", "fig17_eoe_overlay_attack_window.png"),
                dpi=300, bbox_inches="tight")
    print("[DONE] fig17")


if __name__ == "__main__":
    main()
