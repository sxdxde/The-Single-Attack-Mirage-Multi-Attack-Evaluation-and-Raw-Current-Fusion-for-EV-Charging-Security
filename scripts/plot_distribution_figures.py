"""
Distribution figures for the TTE paper (Fig. 7 and Fig. 8 in the manuscript).

Both figures plot the RAW per-seed F1 values written by the evaluation scripts
(the "Per-seed F1 breakdown" block of each log), not re-plotted summary
statistics:

  Fig. 7  results/multiseed_fullscale_metrics.txt            (full-archive, n=30)
          results/multiseed_fullscale_metrics_caltechfull.txt (single-site,  n=30)
  Fig. 8  results/paper_full_comparison_multiseed_metrics.txt (Table VI, original unseeded NARX, n=30 attack seeds)
          results/matched_scale_matched_seed42.json          (Table VI extension, seed-42 NARX / Fusion-NARX / Fusion-FNN)

Usage:
    python scripts/plot_distribution_figures.py [--results-dir results] [--out-dir results/figures]
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_style import MODEL_COLORS, MODEL_MARKERS, MODEL_ORDER, NEUTRAL_DARK, TEXT_WIDTH_IN, apply_style, save_figure
# one color (and marker) per model, shared by every figure script; markers keep identity from being color-only
COL = {m: MODEL_COLORS[m] for m in MODEL_ORDER}
MARK = {m: MODEL_MARKERS[m] for m in MODEL_ORDER}
BASE_PAPER_F1 = 84.4
apply_style()


def parse_per_seed(path, names):
    """Return {name: np.array of per-seed F1 (%)} from the 'Per-seed F1 breakdown' block."""
    out, active = {}, False
    for line in open(path):
        if "Per-seed F1 breakdown" in line:
            active = True
            continue
        if not active:
            continue
        if line.strip().startswith("---") and out and len(out) == len(names):
            break
        for n in names:
            m = re.match(rf"\s{{2}}{re.escape(n)}\s+(\d.*%)\s*$", line)
            if m and n not in out:
                out[n] = np.array([float(x) for x in re.findall(r"([\d.]+)%", m.group(1))])
    missing = [n for n in names if n not in out]
    if missing:
        raise RuntimeError(f"{path}: no per-seed row for {missing}")
    return out


def style(ax):
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_table5(full, single, out, tif_out):
    names = list(COL)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.5))
    rng = np.random.default_rng(0)  # jitter only; does not alter any plotted value
    for ax, data, title in ((axes[0], full, "Full archive (1.64M samples)"),
                            (axes[1], single, "Single site (caltech, full history)")):
        vals = [data[n] for n in names]
        parts = ax.violinplot(vals, showextrema=False, widths=0.8)
        for body, n in zip(parts["bodies"], names):
            body.set_facecolor(COL[n]); body.set_alpha(0.35); body.set_edgecolor("none")
        bp = ax.boxplot(vals, widths=0.22, showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.2),
                        whiskerprops=dict(linewidth=0.8), capprops=dict(linewidth=0.8),
                        boxprops=dict(linewidth=0.8))
        for patch, n in zip(bp["boxes"], names):
            patch.set_facecolor("white"); patch.set_edgecolor(COL[n])
        for i, n in enumerate(names, start=1):
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(data[n])), data[n], s=9, color=COL[n],
                       marker=MARK[n], alpha=0.9, edgecolors="#333333", linewidths=0.3, zorder=3)
            ax.scatter([i], [data[n].mean()], marker="_", s=180, color="black", zorder=4)
        ax.set_xticks(range(1, 5)); ax.set_xticklabels(names, fontsize=8)
        ax.set_title(title, fontsize=8)
        style(ax)
    axes[0].set_ylabel("F1 (%)", fontsize=8)
    fig.tight_layout()
    save_figure(fig, out + ".pdf", tif_out)
    plt.close(fig)


def fig_table6(rep, matched, out, tif_out):
    """Fig. 6: histogram of F1 over the 30 attack-position seeds, 2 x 5 grid. Rows: detector. Columns follow the
    Table I-III order (NARX, Fusion-NARX, FNN, Fusion-FNN): the original unseeded NARX first, then the four
    seed-42 models. One color per model (shared palette); mean and published-F1 lines are neutral so they stay
    readable on every bar color."""
    cols = [("NARX", "(orig.)", rep["NARX + Paper's IQR"], rep["NARX + Our IF-CUSUM"])]
    for m, key in (("NARX", "narx"), ("Fusion-NARX", "fusion_narx"), ("FNN", "fnn"), ("Fusion-FNN", "fusion_fnn")):
        cols.append((m, "(s42)", matched[key]["iqr"], matched[key]["ifcusum"]))
    bins = np.linspace(0, 100, 21)
    fig, axes = plt.subplots(2, 5, figsize=(TEXT_WIDTH_IN, 3.2), sharex=True, sharey="row")
    for j, (name, tag, v_iqr, v_if) in enumerate(cols):
        for i, (v, det) in enumerate(((v_iqr, "Base IQR"), (v_if, "IF\u2013CUSUM"))):
            ax = axes[i, j]
            ax.hist(v, bins=bins, color=COL[name], alpha=0.9, edgecolor="#444444", linewidth=0.35)
            ax.axvline(BASE_PAPER_F1, color=NEUTRAL_DARK, linestyle="--", linewidth=1.0)
            ax.axvline(v.mean(), color=NEUTRAL_DARK, linestyle="-", linewidth=1.3)
            ax.yaxis.get_major_locator().set_params(integer=True)
            ax.tick_params(labelsize=8); ax.set_xticks([0, 50, 100])
            # mean values live in the titles (not inside the panel) so they never collide with the reference lines
            ax.set_title(f"{name}\n{tag}\nmean {v.mean():.1f}%" if i == 0 else f"mean {v.mean():.1f}%", fontsize=8)
            style(ax)
        axes[1, j].set_xlabel("F1 (%)", fontsize=8)
    axes[0, 0].set_ylabel("Base IQR\npositions", fontsize=8)
    axes[1, 0].set_ylabel("IF\u2013CUSUM\npositions", fontsize=8)
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    save_figure(fig, out + ".pdf", tif_out)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    names = list(COL)
    full = parse_per_seed(os.path.join(a.results_dir, "multiseed_fullscale_metrics.txt"), names)
    single = parse_per_seed(os.path.join(a.results_dir, "multiseed_fullscale_metrics_caltechfull.txt"), names)
    rep = parse_per_seed(os.path.join(a.results_dir, "paper_full_comparison_multiseed_metrics.txt"),
                         ["NARX + Paper's IQR", "NARX + Our IF-CUSUM"])
    import json
    mj = json.load(open(os.path.join(a.results_dir, "matched_scale_matched_seed42.json")))
    fj = json.load(open(os.path.join(a.results_dir, "matched_scale_matched_seed42_fnn.json")))
    assert mj["seeds"] == fj["seeds"]
    matched = {k: {d: np.array([mj["f1"][k][str(sd)][d] for sd in mj["seeds"]]) * 100 for d in ("iqr", "ifcusum")}
               for k in ("narx", "fusion_narx", "fusion_fnn")}
    matched["fnn"] = {d: np.array([fj["f1"]["fnn"][str(sd)][d] for sd in fj["seeds"]]) * 100 for d in ("iqr", "ifcusum")}
    for d in (full, single, rep):
        for k, v in d.items():
            assert len(v) == 30, (k, len(v))
    for tag, d in (("full-archive", full), ("single-site", single), ("replication", rep)):
        for k, v in d.items():
            print(f"{tag:13s} {k:24s} n={len(v)} mean={v.mean():.2f} median={np.median(v):.2f} std={v.std():.2f}")
    final = os.path.join(a.out_dir, "final")
    fig_table5(full, single, os.path.join(a.out_dir, "fig5_distributions"), os.path.join(final, "fig5.tif"))
    fig_table6(rep, matched, os.path.join(a.out_dir, "fig6_replication"), os.path.join(final, "fig6.tif"))
    print("[DONE] fig5_distributions, fig6_replication (pdf + final/*.tif)")
