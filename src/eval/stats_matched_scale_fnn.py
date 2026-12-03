"""
Matched-scale (169-session) plain-FNN rows and paired tests (additional analysis; kept SEPARATE from the
8-test NARX-vs-fusion family in stats_matched_scale.py).

Reads results/matched_scale_matched_seed42_fnn.json (FNN, 30 attack seeds 42..71) and
results/matched_scale_matched_seed42.json (NARX / Fusion-NARX / Fusion-FNN). Same 30 attack draws for
every estimator, so tests are paired. Comparisons: FNN vs NARX, FNN vs Fusion-FNN, each under Base IQR
and IF-CUSUM = 4 comparisons. Holm-Bonferroni is applied within this 4-comparison family, separately for the
paired t-test p-values and for the Wilcoxon p-values; a stricter joint Holm over all 8 p-values is also
reported. Effect size: Cohen's d_z.

    python -m src.eval.stats_matched_scale_fnn
"""
import json
import os

import numpy as np
from scipy import stats

from src.eval.stats_matched_scale import holm, describe, RES, DET


def main():
    a = json.load(open(os.path.join(RES, "matched_scale_matched_seed42.json")))
    f = json.load(open(os.path.join(RES, "matched_scale_matched_seed42_fnn.json")))
    seeds = [str(s) for s in a["seeds"]]
    assert seeds == [str(s) for s in f["seeds"]]
    F1 = {k: {d: np.array([a["f1"][k][s][d] for s in seeds]) for d in DET} for k in a["f1"]}
    F1["fnn"] = {d: np.array([f["f1"]["fnn"][s][d] for s in seeds]) for d in DET}
    L = ["Matched-scale plain FNN (seed 42), 30 attack seeds 42..71", ""]
    L.append(f"{'Estimator + detector':<28}{'Mean F1':>9}{'Median':>9}{'IQR':>16}{'>50% F1':>9}{'F1=0':>6}")
    names = {"narx": "NARX", "fnn": "FNN", "fusion_narx": "Fusion-NARX", "fusion_fnn": "Fusion-FNN"}
    for d in DET:
        for k in ("narx", "fnn", "fusion_narx", "fusion_fnn"):
            s = describe(F1[k][d])
            L.append(f"{names[k] + ' + ' + DET[d]:<28}{s['mean']:>8.1f}%{s['median']:>8.1f}%{'[%.1f, %.1f]' % (s['q1'], s['q3']):>16}"
                     f"{s['gt50']:>8.1f}%{s['zero']:>6d}")
    L.append("")
    for d in DET:
        z = {k: tuple(int(s) for s, v in zip(seeds, F1[k][d]) if v == 0) for k in F1}
        L.append(f"F1=0 seeds ({DET[d]}): FNN={list(z['fnn'])}; same as NARX: {z['fnn'] == z['narx']}")
    L.append("")
    L.append("Mean TP / FP per run:")
    for d in DET:
        tp = np.mean([f["full"]["fnn"][s][d]["tp"] for s in seeds]); fp = np.mean([f["full"]["fnn"][s][d]["fp"] for s in seeds])
        L.append(f"  FNN + {DET[d]:<9} TP={tp:5.1f}  FP={fp:6.1f}")
    rows = []
    for d in DET:
        for other in ("narx", "fusion_fnn"):
            x, y = F1["fnn"][d] * 100, F1[other][d] * 100
            diff = x - y  # FNN minus other
            t, pt = stats.ttest_rel(x, y)
            try:
                w, pw = stats.wilcoxon(x, y)
            except ValueError:
                pw = 1.0
            rows.append(dict(det=d, other=other, mean=diff.mean(), dz=diff.mean() / diff.std(ddof=1), pt=pt, pw=pw,
                             ci=stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff)),
                             nb=int((diff > 0).sum()), nw=int((diff < 0).sum()), ne=int((diff == 0).sum())))
    pt_adj = holm(np.array([r["pt"] for r in rows])); pw_adj = holm(np.array([r["pw"] for r in rows]))
    joint = holm(np.array([r["pt"] for r in rows] + [r["pw"] for r in rows]))
    for i, r in enumerate(rows):
        r["pt_adj"], r["pw_adj"], r["pt_joint"], r["pw_joint"] = pt_adj[i], pw_adj[i], joint[i], joint[len(rows) + i]
    L += ["", "Paired comparisons (difference = FNN minus other, F1 in pp), n=30. Holm within the 4-comparison family, per test type;",
          "'joint' = Holm over all 8 p-values (stricter)."]
    for r in rows:
        L.append(f"  FNN vs {names[r['other']]}, {DET[r['det']]}: mean diff {r['mean']:+.2f}pp (95% CI [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]), d_z={r['dz']:+.2f}; "
                 f"t-test p={r['pt']:.4g} (Holm {r['pt_adj']:.4g}, joint {r['pt_joint']:.4g}); Wilcoxon p={r['pw']:.4g} (Holm {r['pw_adj']:.4g}, joint {r['pw_joint']:.4g}); "
                 f"better/worse/equal {r['nb']}/{r['nw']}/{r['ne']}")
    txt = "\n".join(L)
    open(os.path.join(RES, "matched_scale_fnn_stats.txt"), "w").write(txt)
    json.dump({"tests": rows}, open(os.path.join(RES, "matched_scale_fnn_stats.json"), "w"), indent=1, default=float)
    print(txt)


if __name__ == "__main__":
    main()
