"""
make_pi_figures.py -- Phase 4 figures and table for the Pi edge deployment study.

  python3 scripts/pi/make_pi_figures.py

Outputs (results/pi/figures/):
  fig_pi_delay.pdf/.png          detection delay in steps for the 30 positions (Test C)
  fig_pi_testD_timeline.pdf/.png three rows (sent, tampered, flagged) for the three Test D positions
  fig_pi_health.pdf/.png         Pi health during the Test D runs, from the dashboard CSV
and results/pi/table_pi_tests.tex (one row per test, A to D).
Paper style: serif, >= 8 pt, colors from scripts/figure_style.py.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_style, MODEL_COLORS, NEUTRAL_DARK, NEUTRAL_MID, OUTCOME

R = os.path.join(ROOT, "results", "pi")
FIG = os.path.join(R, "figures")
os.makedirs(FIG, exist_ok=True)
apply_style()
GREEN = MODEL_COLORS["FNN"]          # the detector under test
TAMPER = "#D55E00"
MISS = OUTCOME["FN"]                 # red is reserved for missed detections
COL_W = 3.5


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_delay():
    c = pd.read_csv(f"{R}/testC_summary.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    det = c[c.category == "detected"]
    ymax = det.delay_steps.max()
    ytop = ymax * 1.14
    ax.bar(det.seed, det.delay_steps, width=0.78, color=GREEN, zorder=2, label=f"Detected ({len(det)})")
    ax.axhline(4, color=NEUTRAL_DARK, ls="--", lw=0.9, zorder=3, label="Predicted from q=5: 4 steps")
    idle, below = c[c.category == "idle"], c[c.category == "changed_below_bound"]
    ax.scatter(idle.seed, np.full(len(idle), ytop * 0.955), marker="s", s=22, facecolor="white", edgecolor=NEUTRAL_MID,
               lw=1.1, zorder=4, label=f"No value changed, idle ({len(idle)})")
    ax.scatter(below.seed, np.full(len(below), ytop * 0.955), marker="x", s=26, color=MISS, lw=1.4, zorder=4,
               label=f"Changed, below bound ({len(below)})")
    ax.set_ylim(0, ytop)
    ax.set_xlim(41, 72)
    ax.set_xticks([42, 47, 52, 57, 62, 67, 71])
    ax.set_xlabel("Attack position (seed)")
    ax.set_ylabel("Detection delay (steps)")
    ax.grid(axis="y", lw=0.4, alpha=0.5, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in sorted(l, key=lambda t: (not t.startswith("Detected"), t.startswith("Predicted")))]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False,
              ncol=1, handlelength=1.6, borderaxespad=0)
    save(fig, "fig_pi_delay")


def fig_timeline():
    runs = [x for x in json.load(open(f"{R}/testD/testD_runs.json")) if x["valid"]]
    order = {"detected": 0, "idle": 1, "changed_below_bound": 2}
    summ = pd.read_csv(f"{R}/testD_summary.csv").set_index("k")
    runs.sort(key=lambda x: order[summ.loc[x["k"], "category"]])
    titles = {"detected": "Detected", "idle": "Idle (no value changed)", "changed_below_bound": "Changed, below bound"}
    fig, axes = plt.subplots(3, len(runs), figsize=(7.16, 2.6), sharey="row", sharex=False)
    rowlab = ["Sent", "Tampered", "Flagged"]
    for j, x in enumerate(runs):
        k = x["k"]
        s = pd.read_csv(f"{R}/testD/run{k:02d}_sender.csv")
        t = pd.read_csv(f"{R}/testD/run{k:02d}_truth.csv")
        cat = summ.loc[k, "category"]
        on = int(summ.loc[k, "onset_rel"])
        t0 = s.send_mono_ns[on]
        ts = (s.send_mono_ns - t0) / 1e9                       # send time relative to the onset message (Mac clock)
        tr = (s.recv_mono_ns - t0) / 1e9                       # echo arrival time on the Mac
        a0, a1, a2 = axes[0, j], axes[1, j], axes[2, j]
        a0.vlines(ts, 0, 1, color=NEUTRAL_MID, lw=0.8)
        alt = t.altered_in_window.values.astype(bool)
        chg = t.value_changed.values.astype(bool)
        a1.vlines(ts[alt & chg], 0, 1, color=TAMPER, lw=1.0)
        # altered but y was already 0: the proxy wrote 0 over 0, no value changed (drawn thin and light)
        a1.vlines(ts[alt & ~chg], 0, 0.5, color=TAMPER, lw=0.8, alpha=0.45)
        fl = s.flag.values == 1
        a2.vlines(tr[fl], 0, 1, color=GREEN, lw=1.0)
        for a in (a0, a1, a2):
            a.set_ylim(0, 1)
            a.set_yticks([])
            a.set_xlim(-0.55, 2.55)
            a.axvspan(0, (t.altered_in_window.sum()) / 20.0, color=TAMPER, alpha=0.07, lw=0)
            for sp in ("top", "right", "left"):
                a.spines[sp].set_visible(False)
        a0.set_title(f"Seed {42 + k}: {titles[cat]}", fontsize=8)
        a0.tick_params(labelbottom=False); a1.tick_params(labelbottom=False)
        a2.set_xlabel("Time from onset (s)")
        if cat == "detected":
            fi = int(summ.loc[k, "first_flag_rel"])
            a2.annotate(f"first flag\n+{(tr[fi]):.2f} s", xy=(tr[fi], 0.62), xytext=(tr[fi] + 0.55, 0.30), fontsize=8,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=NEUTRAL_DARK), va="center")
        elif j > 0:
            a2.text(1.0, 0.5, "no flag", ha="center", va="center", fontsize=8, color=MISS)
        if j == 0:
            for a, lab in zip((a0, a1, a2), rowlab):
                a.set_ylabel(lab, rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(hspace=0.25, wspace=0.12)
    save(fig, "fig_pi_testD_timeline")


def fig_health():
    f = sorted(glob.glob(f"{R}/health/pi_health_*.csv"))[-1]
    h = pd.read_csv(f)
    runs = [x for x in json.load(open(f"{R}/testD/testD_runs.json")) if x["valid"]]
    spans = []
    for x in runs:
        s = pd.read_csv(f"{R}/testD/run{x['k']:02d}_sender.csv")
        spans.append((s.send_wall_ns.min() / 1e9, s.send_wall_ns.max() / 1e9))
    t0 = min(a for a, _ in spans) - 30
    t1 = max(b for _, b in spans) + 15
    h = h[(h.mac_wall >= t0) & (h.mac_wall <= t1)]
    x = h.mac_wall - t0
    fig, ax = plt.subplots(2, 2, figsize=(COL_W * 2 + 0.2, 3.2), sharex=True)
    ax = ax.ravel()
    ax[0].plot(x, h.temp_c, color=GREEN); ax[0].axhline(70, color=MISS, ls="--", lw=0.9)
    ax[0].set_ylabel("CPU temp. (°C)"); ax[0].set_ylim(40, 75)
    ax[1].plot(x, h.arm_mhz, color=GREEN); ax[1].set_ylabel("CPU freq. (MHz)"); ax[1].set_ylim(0, 2000)
    for i, c in enumerate(["#0072B2", "#D55E00", "#2EB88A", "#E69F00"]):
        ax[2].plot(x, h[f"load_cpu{i}"], color=c, lw=0.9, label=f"core {i}")
    ax[2].set_ylabel("CPU load (%)"); ax[2].set_ylim(0, 100); ax[2].legend(ncol=4, frameon=False, loc="upper left", handlelength=1.0, columnspacing=0.8)
    ax[3].plot(x, h.ram_used_mb, color=GREEN); ax[3].set_ylabel("RAM used (MB)")
    for a in ax:
        for (b0, b1) in spans:
            a.axvspan(b0 - t0, b1 - t0, color=TAMPER, alpha=0.15, lw=0)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y", lw=0.4, alpha=0.5)
    ax[2].set_xlabel("Time (s)"); ax[3].set_xlabel("Time (s)")
    thr = sorted(h.throttled.unique())
    fig.text(0.99, 0.995, f"get_throttled: {', '.join(thr)}", ha="right", va="top", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_pi_health")
    return f, thr


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def table():
    A = json.load(open(f"{R}/testA_equivalence.json"))
    B = json.load(open(f"{R}/testB_latency.json"))
    C = json.load(open(f"{R}/testC_summary.json"))
    D = json.load(open(f"{R}/testD_summary.json"))
    E = json.load(open(f"{R}/testE_fusion_cost.json"))
    p = B["pooled"]
    rows = [
        ("A", "Equivalence",
         f"{A['n_streams']} streams, {A['n_steps']:,} steps, Pi float64 against laptop PyTorch float32",
         f"max $|\\Delta$EoE$|$ {sci(A['max_abs_eoe_diff'])}; {A['steps_with_flag_difference']} flag differences"),
        ("B", "Latency",
         f"{B['repeats']}$\\times${B['n_per_repeat']:,} single sample passes after {B['warmup']:,} warm up",
         f"median {p['median_ms']:.3f} ms, p99 {p['p99_ms']:.3f} ms, max {p['max_ms']:.3f} ms; "
         f"{sci(B['ratio_to_5min_interval_median'])} of the 5 min interval; no throttling"),
        ("C", "Detection delay",
         f"30 windows of 60 steps at 20 steps/s ({C['compression']:,.0f}$\\times$)",
         f"{C['n_detected']} detected, {C['n_idle']} idle, {C['n_changed_below_bound']} below bound; "
         f"delay 4 steps (0.20 s) at {C['n_detected_agreeing_with_prediction']} of {C['n_detected']}, "
         f"mean {C['mean_delay_steps']:.1f}, range {C['min_delay_steps']} to {C['max_delay_steps']} steps"),
        ("D", "Live link",
         "3 positions, 60 steps each, over WiFi, round trip time",
         f"RTT median {D['rtt_median_ms']:.1f} ms, p99 {D['rtt_p99_ms']:.0f} ms; {D['lost_at_pi'] + D['lost_echoes']} lost, "
         f"{D['reordered_at_pi'] + D['reordered_echoes']} reordered; flags identical to C"),
        ("E", "Raw current cost",
         "Fusion-FNN against plain FNN, 200 samples of stored raw current (3 sessions)",
         f"max $|\\Delta$EoE$|$ {sci(E['equivalence']['max_abs_eoe_diff'])}; model {E['ratio_fusion_to_fnn']['model_only_median']:.1f}$\\times$ FNN; "
         f"full step {E['summary']['step_fusion']['median_ms']['mean']:.3f} against {E['summary']['step_fnn']['median_ms']['mean']:.4f} ms "
         f"({E['ratio_fusion_to_fnn']['full_step_median']:.1f}$\\times$); features {100 * E['ratio_fusion_to_fnn']['features_share_of_fusion_step']:.0f}\\% of the step"),
    ]
    tex = ["\\begin{table}[!t]", "  \\centering", "  \\footnotesize", "  \\setlength{\\tabcolsep}{3pt}",
           "  \\caption{Edge deployment on a Raspberry Pi 4 (replay of recorded data).}", "  \\label{tab:edge}",
           "  \\begin{tabular}{@{}p{0.17\\columnwidth}p{0.31\\columnwidth}p{0.45\\columnwidth}@{}}", "    \\toprule",
           "    Test & Setup & Result \\\\", "    \\midrule"]
    for r in rows:
        tex.append(f"    {r[0]}, {r[1].lower()} & {r[2]} & {r[3]} \\\\")
    tex += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    open(f"{R}/table_pi_tests.tex", "w").write("\n".join(tex))
    return rows


if __name__ == "__main__":
    fig_delay()
    fig_timeline()
    f, thr = fig_health()
    table()
    print("health csv:", f, "throttle values:", thr)
    print(open(f"{R}/table_pi_tests.tex").read())
