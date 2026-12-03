"""Summary + paired statistics for PA-IF-CUSUM (results/pa_detector_matched_scale.json)."""
import json
import os

import numpy as np
from scipy import stats

from src.eval.stats_matched_scale import holm, describe

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
VARS = [("base_iqr", "Base IQR (published rule)"), ("base_iqr_bf", "Base IQR + run labeling"),
        ("pub_ifcusum", "IF-CUSUM (current fallback)"), ("hc_only", "held-out threshold only"),
        ("bf_only", "run labeling only"), ("pa", "PA-IF-CUSUM (proposed)")]
NAMES = {"narx": "NARX", "fusion_narx": "Fusion-NARX", "fnn": "FNN", "fusion_fnn": "Fusion-FNN"}


def main():
    d = json.load(open(os.path.join(RES, "pa_detector_matched_scale.json")))
    ref = json.load(open(os.path.join(RES, "matched_scale_matched_seed42.json")))["f1"]
    reff = json.load(open(os.path.join(RES, "matched_scale_matched_seed42_fnn.json")))["f1"]
    L = []
    # harness check: unchanged detectors must reproduce Table III per-seed values exactly
    bad = 0
    for k in d:
        src = reff["fnn"] if k == "fnn" else ref[k]
        for s, v in d[k]["primary"].items():
            bad += abs(v["base_iqr"]["f1"] - src[s]["iqr"]) > 1e-9 or abs(v["pub_ifcusum"]["f1"] - src[s]["ifcusum"]) > 1e-9
    L.append(f"Reproduction check: per-seed Base-IQR and IF-CUSUM F1 differing from Table III logs: {bad} of {sum(len(d[k]['primary']) for k in d)*1}")
    for setname, label in (("primary", "PRIMARY positions (seeds 42-71, the Table III positions)"), ("confirm", "CONFIRMATION positions (seeds 100-129, unused during design)")):
        L += ["", "=" * 110, label, "=" * 110,
              f"{'model / variant':<44}{'mean F1':>9}{'median':>9}{'IQR':>16}{'>50%':>8}{'F1=0':>6}{'TP':>7}{'FP':>8}"]
        for k in d:
            for v, vn in VARS:
                f = np.array([d[k][setname][s][v]["f1"] for s in d[k][setname]])
                tp = np.mean([d[k][setname][s][v]["tp"] for s in d[k][setname]]); fp = np.mean([d[k][setname][s][v]["fp"] for s in d[k][setname]])
                x = describe(f)
                L.append(f"{NAMES[k] + ' / ' + vn:<44}{x['mean']:>8.1f}%{x['median']:>8.1f}%{'[%.1f, %.1f]' % (x['q1'], x['q3']):>16}{x['gt50']:>7.1f}%{x['zero']:>6d}{tp:>7.1f}{fp:>8.1f}")
            L.append("")
        # paired tests: PA vs base_iqr per model
        rows = []
        for k in d:
            a = np.array([d[k][setname][s]["pa"]["f1"] for s in d[k][setname]]) * 100
            b = np.array([d[k][setname][s]["base_iqr"]["f1"] for s in d[k][setname]]) * 100
            diff = a - b
            t, pt = stats.ttest_rel(a, b)
            try:
                pw = stats.wilcoxon(a, b).pvalue
            except ValueError:
                pw = 1.0
            rows.append((k, diff.mean(), diff.mean() / diff.std(ddof=1), pt, pw, int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum()),
                         stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))))
        adj = holm(np.array([r[3] for r in rows] + [r[4] for r in rows]))
        L.append("Paired: PA-IF-CUSUM minus published Base IQR (F1 pp), Holm over 8 tests in this set")
        for i, r in enumerate(rows):
            L.append(f"  {NAMES[r[0]]:<12} diff {r[1]:+6.2f}pp (95% CI [{r[8][0]:+.2f}, {r[8][1]:+.2f}]) d_z={r[2]:+.2f}  t p={r[3]:.2e} (Holm {adj[i]:.2e})  "
                     f"Wilcoxon p={r[4]:.2e} (Holm {adj[len(rows)+i]:.2e})  better/worse/equal {r[5]}/{r[6]}/{r[7]}")
        # paired: PA vs current IF-CUSUM
        L.append("Paired: PA-IF-CUSUM minus current IF-CUSUM (F1 pp)")
        for k in d:
            a = np.array([d[k][setname][s]["pa"]["f1"] for s in d[k][setname]]) * 100
            b = np.array([d[k][setname][s]["pub_ifcusum"]["f1"] for s in d[k][setname]]) * 100
            L.append(f"  {NAMES[k]:<12} diff {np.mean(a-b):+6.2f}pp  better/worse/equal {int((a>b).sum())}/{int((a<b).sum())}/{int((a==b).sum())}")
        # undetectable positions
        L.append("Positions where the halt changed no reported value (undetectable by any value-based detector):")
        for k in d:
            ch = [d[k][setname][s]["diag"]["changed"] for s in d[k][setname]]; w = [d[k][setname][s]["diag"]["window"] for s in d[k][setname]]
            f = [d[k][setname][s]["pa"]["f1"] for s in d[k][setname]]
            und = [i for i, c in enumerate(ch) if c == 0]
            L.append(f"  {NAMES[k]:<12} zero-effect positions: {len(und)} of {len(ch)}; PA F1 at those positions: {[round(f[i]*100,1) for i in und][:4]}...; "
                     f"mean fraction of window changed = {np.mean(np.array(ch)/np.array(w)):.2f}")
            break
    txt = "\n".join(L)
    open(os.path.join(RES, "pa_detector_stats.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
