"""
Re-run the matched-scale evaluation from the FROZEN detector chain (src/eval/frozen_v1) and compare every per-seed F1
with the logs behind paper Table III. Pass = all per-seed values reproduce.

  seed-42 models (NARX, FNN, Fusion-NARX, Fusion-FNN): exact match to results/matched_scale_matched_seed42{,_fnn}.json
  original unseeded NARX / Fusion-NARX rows          : match to 2 decimals the Table VI log (paper_full_comparison_multiseed_metrics.txt)

    python -m src.eval.frozen_v1.verify_published
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from src.eval.frozen_v1.eval_matched_scale import load_data, load_estimator, run_seed

SEEDS = list(range(42, 72))


def main():
    D = load_data()
    res = {}
    for suffix, kinds in (("_matched_seed42", ("narx", "fusion_narx", "fnn", "fusion_fnn")), ("_paperwindow", ("narx", "fusion_narx"))):
        for k in kinds:
            e = load_estimator(k, suffix, D)
            res[f"{k}{suffix}"] = {s: run_seed(e, s) for s in SEEDS}
            print(f"[frozen] {k}{suffix} done", flush=True)
    R = os.path.join(ROOT, "results")
    a = json.load(open(os.path.join(R, "matched_scale_matched_seed42.json")))["f1"]
    b = json.load(open(os.path.join(R, "matched_scale_matched_seed42_fnn.json")))["f1"]
    log = open(os.path.join(R, "paper_full_comparison_multiseed_metrics.txt")).read().split("Per-seed F1 breakdown")[1]
    hdr = re.search(r"Model\s+(seed.*)", log).group(1).split()
    orig = {}
    for key, name in (("narx_paperwindow", "NARX"), ("fusion_narx_paperwindow", "Fusion-NARX")):
        for det, lab in (("iqr", "Paper's IQR"), ("ifcusum", "Our IF-CUSUM")):
            m = re.search(r"^\s+" + re.escape(f"{name} + {lab}") + r"\s+(\d.*%)\s*$", log, re.M)
            orig[(key, det)] = [float(x) for x in re.findall(r"([\d.]+)%", m.group(1))]
    bad, total = [], 0
    for key, runs in res.items():
        for s, r in runs.items():
            for det in ("iqr", "ifcusum"):
                new = r[det]["f1"]
                if key.endswith("_matched_seed42"):
                    k = key.replace("_matched_seed42", "")
                    ref = (b["fnn"] if k == "fnn" else a[k])[str(s)][det]
                    ok = abs(new - ref) < 1e-9
                else:
                    ref = orig[(key, det)][hdr.index(f"seed{s}")] / 100
                    ok = abs(new * 100 - ref * 100) < 0.0051
                total += 1
                if not ok:
                    bad.append((key, s, det, new, ref))
    print(f"\nPER-SEED COMPARISONS: {total}   MISMATCHES: {len(bad)}   ->  {'PASS' if not bad else 'FAIL'}")
    for x in bad[:10]:
        print("  mismatch", x)
    print("\nMean F1 / TP / FP per run from the FROZEN code:")
    for key, runs in res.items():
        for det in ("iqr", "ifcusum"):
            f = np.mean([runs[s][det]["f1"] for s in SEEDS]) * 100
            tp = np.mean([runs[s][det]["tp"] for s in SEEDS]); fp = np.mean([runs[s][det]["fp"] for s in SEEDS])
            h = np.mean([runs[s]["h"] for s in SEEDS])
            print(f"  {key:28s} {det:8s} meanF1={f:6.2f}%  TP={tp:5.1f}  FP={fp:6.1f}   fallback h (train slice)={h:.4f}")
    out = {key: {str(s): {"iqr": {m: float(v) for m, v in r["iqr"].items() if not isinstance(v, str)},
                          "ifcusum": {m: float(v) for m, v in r["ifcusum"].items()}, "k": r["k"], "h": r["h"]} for s, r in runs.items()}
           for key, runs in res.items()}
    json.dump(out, open(os.path.join(R, "frozen_v1_reproduction.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
