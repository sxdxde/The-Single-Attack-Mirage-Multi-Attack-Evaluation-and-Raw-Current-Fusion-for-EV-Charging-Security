"""
Architecture Bracket Figures (Fig. 12-14)
─────────────────────────────────────────────────────────────────
Adds three figures supporting the Bracket M (memoryless) vs. Bracket T
(temporal/endogenous) taxonomy discussed in the revised Comparative Study
section: a grouped bar chart of bucket (ii)'s single reference run split by
bracket, a parameter-efficiency comparison inside Bracket T, and the n=30
per-seed F1 distribution from the single-site full-history (_caltechfull)
sweep. All numbers here are copied from already-committed sources:
  - Single-run bucket (ii) figures: Table tab:comparison in paper_tvt.tex
    (also src/eval/generate_paper_figures.py's own computed metrics).
  - n=30 sweep per-seed F1: results/multiseed_fullscale_metrics_caltechfull.txt,
    produced by src/eval/eval_multiseed_fullscale.py --data-suffix _caltechfull.
This script draws no new numbers from checkpoints; it only re-plots figures
already reported elsewhere in the paper, grouped by architecture bracket.

Usage:
    python -m src.eval.generate_bracket_figures

Output:
    results/figures/fig12_bracket_comparison.png
    results/figures/fig13_bracket_t_parameter_efficiency.png
    results/figures/fig14_multiseed_caltechfull_distribution.png
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
DPI = 300

BRACKET_T_COLOR = "#1565C0"      # NARX
BRACKET_T_ALT_COLOR = "#5E92F3"  # Attention-BiLSTM (lighter, single-run flag)
FUSION_COLOR = "#0D47A1"         # Fusion-NARX
BRACKET_M_COLOR = "#2E7D32"      # FNN


def _save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {path}")


# ─────────────────────────────────────────────────────────────────
# Fig. 12 — Bracket comparison, single reference run, bucket (ii)
# ─────────────────────────────────────────────────────────────────
def fig_bracket_comparison():
    models = ["NARX", "Attention-BiLSTM*", "Fusion-NARX", "FNN"]
    f1 = [96.14, 96.63, 96.92, 97.02]
    colors = [BRACKET_T_COLOR, BRACKET_T_ALT_COLOR, FUSION_COLOR, BRACKET_M_COLOR]
    brackets = ["Bracket T (temporal)", "Bracket T (temporal)",
                "Bracket T (temporal)", "Bracket M (memoryless)"]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(models))
    bars = ax.bar(x, f1, color=colors, edgecolor="white", linewidth=0.8, width=0.6)
    for bar, v in zip(bars, f1):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}%",
                ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Detection F1 (%)")
    ax.set_ylim(95.5, 97.6)
    ax.set_title("Bucket (ii) Estimators Grouped by Architecture Bracket\n"
                  "(single reference run, full-archive scale)")

    # Bracket separator and shaded regions
    ax.axvspan(-0.5, 2.5, color=BRACKET_T_COLOR, alpha=0.06)
    ax.axvspan(2.5, 3.5, color=BRACKET_M_COLOR, alpha=0.06)
    ax.text(1.0, 97.5, "Bracket T — has access to the signal's own history",
            ha="center", fontsize=8.5, color=BRACKET_T_COLOR)
    ax.text(3.0, 97.5, "Bracket M", ha="center", fontsize=8.5, color=BRACKET_M_COLOR)

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.text(0.5, -0.02,
              "*Attention-BiLSTM is reported as a single training run only; it has "
              "not been evaluated under the n=30 seed sweep used for NARX, "
              "Fusion-NARX, and FNN elsewhere in this paper.",
              ha="center", fontsize=7.5, style="italic")
    fig.tight_layout()
    _save(fig, "fig12_bracket_comparison.png")


# ─────────────────────────────────────────────────────────────────
# Fig. 13 — Parameter efficiency inside Bracket T
# ─────────────────────────────────────────────────────────────────
def fig_bracket_t_efficiency():
    names = ["Attention-BiLSTM*", "Fusion-NARX"]
    params = [538000, 221]
    delta_f1 = [96.63 - 96.14, 96.92 - 96.14]  # gain over plain NARX (171 params)
    colors = [BRACKET_T_ALT_COLOR, FUSION_COLOR]

    fig, ax1 = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(names))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, delta_f1, width, color=colors,
                     edgecolor="white", linewidth=0.8, label="F1 gain over NARX (pp)")
    ax1.set_ylabel("F1 gain over plain NARX (percentage points)")
    ax1.set_ylim(0, 0.9)
    for bar, v in zip(bars1, delta_f1):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"+{v:.2f} pp",
                  ha="center", va="bottom", fontsize=9)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, params, width, color=colors, alpha=0.35,
                     edgecolor="white", linewidth=0.8, hatch="//",
                     label="Added parameters (log scale)")
    ax2.set_yscale("log")
    ax2.set_ylabel("Parameter count added over plain NARX (log scale)")
    for bar, v in zip(bars2, params):
        ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:,}",
                  ha="center", va="bottom", fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_title("Parameter Cost per Point of F1 Gain Within Bracket T\n"
                   "(both compared against plain NARX, 171 parameters)")
    ax1.grid(axis="y", alpha=0.2)
    ax1.set_axisbelow(True)

    lines = [bars1, bars2]
    labels = ["F1 gain over NARX (left axis)", "Added parameters, log scale (right axis)"]
    ax1.legend(lines, labels, fontsize=8, loc="upper left")

    fig.text(0.5, -0.03,
              "*Attention-BiLSTM figures are from a single training run. Fusion-NARX "
              "adds one new information channel (raw sub-4 s current telemetry); "
              "Attention-BiLSTM adds encoder capacity over the same information NARX "
              "already sees.",
              ha="center", fontsize=7.5, style="italic")
    fig.tight_layout()
    _save(fig, "fig13_bracket_t_parameter_efficiency.png")


# ─────────────────────────────────────────────────────────────────
# Fig. 14 — n=30 per-seed F1 distribution, single-site full-history scale
# ─────────────────────────────────────────────────────────────────
NARX_F1 = [77.01,77.42,78.78,79.10,76.47,79.16,78.26,78.43,79.12,78.70,80.86,78.76,79.33,79.02,76.53,76.47,77.00,76.98,79.11,78.63,79.51,79.00,76.50,78.26,76.15,76.66,76.63,78.75,76.64,78.98]
FUSION_F1 = [80.71,78.37,80.63,80.68,80.23,79.54,80.93,79.91,82.81,81.07,82.19,79.85,79.08,83.66,80.93,79.52,80.61,80.51,79.90,80.01,80.07,81.80,83.19,80.31,80.89,80.03,80.30,82.89,82.82,80.53]
FNN_F1 = [81.29,82.16,82.26,81.97,82.21,81.93,82.04,80.17,81.79,82.12,80.34,82.05,81.95,81.74,82.14,82.07,81.69,82.10,82.22,77.89,81.77,82.07,82.07,81.91,82.21,81.92,82.02,82.02,77.75,82.01]


def fig_multiseed_distribution():
    data = [NARX_F1, FUSION_F1, FNN_F1]
    labels = ["NARX\n(Bracket T)", "Fusion-NARX\n(Bracket T)", "FNN\n(Bracket M)"]
    colors = [BRACKET_T_COLOR, FUSION_COLOR, BRACKET_M_COLOR]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showmeans=True,
                     meanprops=dict(marker="D", markerfacecolor="white",
                                     markeredgecolor="black", markersize=6))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(color)
    for median in bp["medians"]:
        median.set_color("black")

    rng = np.random.default_rng(0)
    for i, series in enumerate(data, start=1):
        jitter = rng.uniform(-0.09, 0.09, size=len(series))
        ax.scatter(np.full(len(series), i) + jitter, series, s=14,
                    color=colors[i - 1], alpha=0.7, zorder=3)

    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Detection F1 (%)")
    ax.set_title("30 Weight-Initialization Seeds per Estimator\n"
                  "(single-site, full-history scale)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    data_max = max(max(s) for s in data)
    data_min = min(min(s) for s in data)
    span = data_max - data_min
    ax.set_ylim(data_min - 0.06 * span, data_max + 0.22 * span)

    bar1_y = data_max + 0.07 * span
    bar2_y = data_max + 0.14 * span
    ax.plot([1, 1, 2, 2], [bar1_y - 0.015 * span, bar1_y, bar1_y, bar1_y - 0.015 * span],
            color="black", linewidth=1)
    ax.text(1.5, bar1_y + 0.01 * span, "p<0.0001 (paired t, Wilcoxon)",
            ha="center", va="bottom", fontsize=8)
    ax.plot([2, 2, 3, 3], [bar2_y - 0.015 * span, bar2_y, bar2_y, bar2_y - 0.015 * span],
            color="black", linewidth=1)
    ax.text(2.5, bar2_y + 0.01 * span, "p=0.011 (Wilcoxon)",
            ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    _save(fig, "fig14_multiseed_caltechfull_distribution.png")


if __name__ == "__main__":
    fig_bracket_comparison()
    fig_bracket_t_efficiency()
    fig_multiseed_distribution()
