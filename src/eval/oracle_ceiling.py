"""
Ceiling for ANY value-based detector on the matched-scale single-halt attack, computed three ways.

A halt forces the reported value to 0 over a 40-step window, so it only CHANGES the signal where the true energy was
nonzero. Steps where nothing changed cannot be separated from clean data by any method that looks only at the reported
value. An oracle detector that flags exactly the changed steps and nothing else has precision 1.

  (a) per-step oracle        flags every changed step directly (no persistence rule)         <- the brief's 52.7% / 56.6%
  (b) oracle + q=5 sliding   changed steps must also satisfy the q=5 consecutive-spike rule (step t flagged only if
                             t-4..t are all changed) = the rule every real detector in the comparison obeys
  (c) oracle + run labeling  runs of >= 5 changed steps are labeled in full (the retroactive variant)

F1 per position = 2*TP/(window + TP) because precision = 1. Mean over positions (positions with no changed step score 0).

    python -m src.eval.oracle_ceiling
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.eval.eval_matched_scale import load_data, load_estimator, _attack
from src.eval.pa_detector import persistence, runs_backfill

Q = 5


def f1_from(tp, window):
    return 2.0 * tp / (window + tp) if tp > 0 else 0.0


def main():
    D = load_data()
    y = load_estimator("narx", "_matched_seed42", D)["y_es_true"]     # model-independent: the clean estimation targets
    out, lines = {}, []
    for tol in (1e-3, 1e-2):
        for name, seeds in (("primary (42-71)", range(42, 72)), ("confirm (100-129)", range(100, 130))):
            A, B, C, eff, win = [], [], [], 0, []
            for s in seeds:
                y_att, gt = _attack(y, s)
                changed = (np.abs(y_att - y) > tol) & (gt == 1)
                w = int(gt.sum()); win.append(w)
                tpA = int(changed.sum())
                tpB = int((persistence(changed, Q).astype(bool) & (gt == 1)).sum())
                tpC = int((runs_backfill(changed, Q).astype(bool) & (gt == 1)).sum())
                A.append(f1_from(tpA, w)); B.append(f1_from(tpB, w)); C.append(f1_from(tpC, w)); eff += tpA > 0
            lines.append(f"change tol {tol:g}  {name:18s} positions with any changed step: {eff:2d}/30 | "
                         f"(a) per-step oracle {100*np.mean(A):5.1f}% | (b) oracle + q=5 sliding {100*np.mean(B):5.1f}% | "
                         f"(c) oracle + run labeling {100*np.mean(C):5.1f}%   (mean F1 over all 30 positions)")
            out[f"{tol:g}|{name}"] = dict(a=A, b=B, c=C)
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(ROOT, "results", "oracle_ceiling.txt"), "w").write(txt)
    json.dump(out, open(os.path.join(ROOT, "results", "oracle_ceiling.json"), "w"))


if __name__ == "__main__":
    main()
