"""
Descriptive statistics and paired tests for the seed-42 matched-scale triplet (paper Table VI extension).

Reads results/matched_scale_matched_seed42.json (30 attack seeds, 42..71, identical draws for every
estimator, so paired tests are valid) and the original Table VI log for the unseeded cross-check.

Family of tests corrected with Holm-Bonferroni: {NARX vs Fusion-NARX, NARX vs Fusion-FNN} x
{Base IQR, IF-CUSUM} x {paired t-test, Wilcoxon signed-rank} = 8 tests. Effect size: Cohen's d_z
(mean paired difference / SD of paired differences).

    python -m src.eval.stats_matched_scale
"""
import json
import os
import re

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
DET = {"iqr": "Base IQR", "ifcusum": "IF-CUSUM"}
KIND = {"narx": "NARX", "fusion_narx": "Fusion-NARX", "fusion_fnn": "Fusion-FNN"}


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def describe(v):
    v = np.asarray(v) * 100
    q1, q3 = np.percentile(v, [25, 75])
    return dict(mean=v.mean(), median=float(np.median(v)), q1=q1, q3=q3,
                gt50=100 * float((v > 50).mean()), zero=int((v == 0).sum()), std=v.std())


def orig_log():
    t = open(os.path.join(RES, "paper_full_comparison_multiseed_metrics.txt")).read().split("Per-seed F1 breakdown")[1]
    hdr = re.search(r"Model\s+(seed.*)", t).group(1).split()
    out = {}
    for name in ("NARX + Paper's IQR", "NARX + Our IF-CUSUM", "Fusion-NARX + Paper's IQR", "Fusion-NARX + Our IF-CUSUM"):
        m = re.search(r"^\s+" + re.escape(name) + r"\s+(\d.*%)\s*$", t, re.M)
        out[name] = np.array([float(x) / 100 for x in re.findall(r"([\d.]+)%", m.group(1))])
    return out


def main():
    d = json.load(open(os.path.join(RES, "matched_scale_matched_seed42.json")))
    seeds = [str(s) for s in d["seeds"]]
    F1 = {k: {det: np.array([d["f1"][k][s][det] for s in seeds]) for det in DET} for k in KIND}
    L = ["Matched-scale replication (caltech, 169 sessions, single halt, 30 attack seeds 42..71), seed-42 models", ""]
    L.append(f"{'Estimator + detector':<28}{'Mean F1':>9}{'Median':>9}{'IQR':>16}{'>50% F1':>9}{'F1=0':>6}")
    for det in DET:
        for k in KIND:
            s = describe(F1[k][det])
            L.append(f"{KIND[k] + ' + ' + DET[det]:<28}{s['mean']:>8.1f}%{s['median']:>8.1f}%"
                     f"{'[%.1f, %.1f]' % (s['q1'], s['q3']):>16}{s['gt50']:>8.1f}%{s['zero']:>6d}")
    L.append("")
    L.append("Seeds with F1 = 0 (identical across estimators?):")
    for det in DET:
        sets = {k: tuple(int(s) for s, v in zip(seeds, F1[k][det]) if v == 0) for k in KIND}
        same = len(set(sets.values())) == 1
        L.append(f"  {DET[det]}: " + "; ".join(f"{KIND[k]}={list(v)}" for k, v in sets.items()) + f"  -> identical sets: {same}")
    # mean TP / FP (diagnostic)
    L.append("")
    L.append("Mean TP / FP per run (over 30 seeds):")
    for det in DET:
        for k in KIND:
            tp = np.mean([d["full"][k][s][det]["tp"] for s in seeds]); fp = np.mean([d["full"][k][s][det]["fp"] for s in seeds])
            L.append(f"  {KIND[k] + ' + ' + DET[det]:<28} TP={tp:5.1f}  FP={fp:6.1f}")
    # paired tests
    rows = []
    for det in DET:
        for k in ("fusion_narx", "fusion_fnn"):
            a, b = F1["narx"][det] * 100, F1[k][det] * 100
            diff = b - a
            t, pt = stats.ttest_rel(b, a)
            try:
                w, pw = stats.wilcoxon(b, a)
            except ValueError:
                w, pw = float("nan"), 1.0
            dz = diff.mean() / diff.std(ddof=1)
            rows.append(dict(det=det, k=k, mean=diff.mean(), sd=diff.std(ddof=1), dz=dz, t=t, pt=pt, w=w, pw=pw,
                             nb=int((diff > 0).sum()), nw=int((diff < 0).sum()), ne=int((diff == 0).sum()),
                             ci=stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))))
    allp = [r["pt"] for r in rows] + [r["pw"] for r in rows]
    adj = holm(np.array(allp))
    for i, r in enumerate(rows):
        r["pt_adj"], r["pw_adj"] = adj[i], adj[len(rows) + i]
    L.append("")
    L.append("Paired comparisons vs seed-42 NARX (difference = estimator minus NARX, F1 in pp), n=30; Holm over 8 tests")
    for r in rows:
        L.append(f"  {KIND[r['k']]} vs NARX, {DET[r['det']]}: mean diff {r['mean']:+.2f}pp (95% CI [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]), "
                 f"d_z={r['dz']:+.2f}; t-test p={r['pt']:.4f} (Holm {r['pt_adj']:.4f}); Wilcoxon p={r['pw']:.4f} (Holm {r['pw_adj']:.4f}); "
                 f"seeds better/worse/equal: {r['nb']}/{r['nw']}/{r['ne']}")
    # cross-checks
    og = orig_log()
    L.append("")
    L.append("Cross-check against the original (unseeded) Table VI log, same 30 attack draws:")
    for name, key in (("NARX + Base IQR (published row)", "NARX + Paper's IQR"), ("NARX + IF-CUSUM (published row)", "NARX + Our IF-CUSUM"),
                      ("Fusion-NARX + Base IQR (unseeded)", "Fusion-NARX + Paper's IQR"), ("Fusion-NARX + IF-CUSUM (unseeded)", "Fusion-NARX + Our IF-CUSUM")):
        s = describe(og[key]); L.append(f"  {name:<36} mean {s['mean']:.2f}%  median {s['median']:.1f}%  IQR [{s['q1']:.1f}, {s['q3']:.1f}]  F1=0 seeds {s['zero']}")
    for det, key in (("iqr", "NARX + Paper's IQR"), ("ifcusum", "NARX + Our IF-CUSUM")):
        a, b = og[key] * 100, F1["narx"][det] * 100
        r_, p_ = stats.pearsonr(a, b)
        L.append(f"  seed-42 NARX vs published NARX, {DET[det]}: mean {b.mean():.2f}% vs {a.mean():.2f}% (diff {b.mean() - a.mean():+.2f}pp); "
                 f"per-seed Pearson r={r_:.3f}; max |per-seed diff|={np.abs(a - b).max():.2f}pp")
    txt = "\n".join(L)
    open(os.path.join(RES, "matched_scale_stats.txt"), "w").write(txt)
    json.dump({"tests": rows}, open(os.path.join(RES, "matched_scale_stats.json"), "w"), indent=1, default=float)
    print(txt)


if __name__ == "__main__":
    main()
