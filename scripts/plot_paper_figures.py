"""
Paper figures sized for legibility at 100% zoom (IEEE two-column: 7.1 in text width, fonts >= 7 pt).

  confusion  : 1x5 confusion matrices from the logged integer counts in results/figures/figure_data_summary.txt
  normal     : 3-panel normal-operation figure (reported energy / actual vs estimated / EoE)   [needs the npz]
  threshold  : NARX EoE with the calibrated IF-CUSUM threshold under the seed-42 burst attack  [needs the npz]

The npz comes from `python -m src.eval.export_figure_data` (seed-42 NARX, same pipeline as Table IV).

    python scripts/plot_paper_figures.py
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_style import MODEL_COLORS, NEUTRAL_DARK, OUTCOME, TEXT_WIDTH_IN, apply_style, save_figure
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "results", "figures")
apply_style()
W = TEXT_WIDTH_IN
FINAL = os.path.join(FIG, "final")
# Fig. 2 height (in). 4.3 was the original; 3.2 is the 25% reduction used to fit the 8 page limit.
FIG2_HEIGHT = float(os.environ.get("FIG2_HEIGHT", "3.2"))


def clean(ax):
    ax.grid(alpha=0.25, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def confusion():
    txt = open(os.path.join(FIG, "figure_data_summary.txt")).read()
    order = [("NARX+IF-CUSUM", "NARX"), ("Fusion-NARX+IF-CUSUM", "Fusion-NARX"), ("FNN+IF-CUSUM", "FNN"),
             ("BiLSTM+IF-CUSUM", "Attention-BiLSTM"), ("LSTM-Classifier", "LSTM classifier")]
    fig, axes = plt.subplots(1, 5, figsize=(W, 2.1))
    for ax, (key, lab) in zip(axes, order):
        m = re.search(re.escape(key) + r"\s+Acc=[\d.]+%\s+Prec=[\d.]+%\s+Rec=[\d.]+%\s+F1=([\d.]+)%\s+TP=(\d+) FP=(\d+) FN=(\d+) TN=(\d+)", txt)
        f1, tp, fp, fn, tn = float(m.group(1)), *(int(m.group(i)) for i in range(2, 6))
        cm = np.array([[tn, fp], [fn, tp]])
        ax.imshow(cm, cmap="Blues", vmax=cm.max() * 1.6)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", fontsize=8,
                        color="white" if cm[r, c] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Attack"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Attack"] if ax is axes[0] else ["", ""], fontsize=8, rotation=90, va="center")
        ax.set_title(f"{lab}\nF1 = {f1:.2f}%", fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
    axes[0].set_ylabel("True", fontsize=8)
    fig.tight_layout(w_pad=0.6)
    save_figure(fig, os.path.join(FIG, "fig4_confusion.pdf"), os.path.join(FINAL, "fig4.tif"))
    plt.close(fig)


def load_npz():
    p = os.path.join(FIG, "figure_data_seed42.npz")
    return np.load(p) if os.path.exists(p) else None


def normal(d):
    n = len(d["y_true"]); c = MODEL_COLORS["NARX"]
    fig, ax = plt.subplots(3, 1, figsize=(W, FIG2_HEIGHT), sharex=True)
    ax[0].plot(d["y_true"], color=NEUTRAL_DARK, lw=0.7); ax[0].set_ylabel("Reported\nenergy (kWh)"); ax[0].set_title("(a) Reported energy per 5 min step", loc="left")
    ax[1].plot(d["y_true"], color=NEUTRAL_DARK, lw=0.7, label="Actual $y(t)$"); ax[1].plot(d["y_pred"], color=c, lw=0.8, alpha=0.9, label="Estimate $\\hat{y}(t)$")
    ax[1].set_ylabel("Energy (kWh)"); ax[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, borderaxespad=0.2); ax[1].set_title("(b) Actual versus estimated", loc="left")
    ax[2].plot(d["eoe_clean"], color=c, lw=0.7); ax[2].set_ylabel("EoE (kWh)"); ax[2].set_title("(c) Error of estimation", loc="left")
    ax[2].set_xlabel("Sample index (5-min steps)"); ax[2].set_xlim(0, n)
    for a_ in ax:
        clean(a_)
    fig.tight_layout(h_pad=0.6)
    save_figure(fig, os.path.join(FIG, "fig2_normal.pdf"), os.path.join(FINAL, "fig2.tif"))
    plt.close(fig)


def threshold(d):
    e, g, p = d["thr_eoe"], d["thr_gt"].astype(bool), d["thr_pred"].astype(bool)
    x = np.arange(len(e)); thr = float(d["h"] + d["k"])
    tp, fp, fn = g & p, ~g & p, g & ~p
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.plot(x, e, color=MODEL_COLORS["NARX"], lw=0.6, label="NARX EoE")
    ax.axhline(thr, color=NEUTRAL_DARK, ls="--", lw=1.1, label=f"Threshold ({thr:.3f})")      # dark gray: red is reserved for misses
    ax.scatter(x[tp], e[tp], s=10, marker="o", color=OUTCOME["TP"], label="True positive", zorder=3)
    ax.scatter(x[fp], e[fp], s=14, marker="o", color=OUTCOME["FP"], label="False positive", zorder=3)
    ax.scatter(x[fn], e[fn], s=22, marker="x", linewidths=1.2, color=OUTCOME["FN"], label="False negative", zorder=3)
    ax.set_xlabel("Sample index within excerpt"); ax.set_ylabel("EoE (kWh)"); ax.set_xlim(0, len(e))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False, columnspacing=1.0, handletextpad=0.3)
    clean(ax)
    fig.tight_layout()
    save_figure(fig, os.path.join(FIG, "fig3_threshold.pdf"), os.path.join(FINAL, "fig3.tif"))
    plt.close(fig)


if __name__ == "__main__":
    confusion(); print("[DONE] fig4_confusion.pdf / final/fig4.tif")
    d = load_npz()
    if d is None:
        print("[SKIP] figure_data_seed42.npz not found: run `python -m src.eval.export_figure_data` on the compute machine")
    else:
        normal(d); threshold(d); print("[DONE] fig2_normal, fig3_threshold (pdf + final/*.tif)")
