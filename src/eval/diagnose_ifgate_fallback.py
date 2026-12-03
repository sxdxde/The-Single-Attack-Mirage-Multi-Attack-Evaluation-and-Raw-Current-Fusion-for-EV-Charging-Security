"""
IF-gate ablation in the tune_h fallback regime (paper Section IV-F / Table VI)
─────────────────────────────────────────────────────────────────
Table VI reports NARX + Base-IQR at 37.3% mean F1 against NARX + IF-CUSUM at
14.1%, on the matched small-scale (caltech, 169-session) single-halt
replication. Both detectors use the q=5 persistence rule, so persistence alone
cannot explain the gap between them.

In this regime tune_h() returns its static fallback (k=0, h=Q3+5*IQR of the
clean fit-slice EoE) because the validation slice's attack prevalence is below
5%. two_stage() then ANDs the Isolation Forest candidate labels with the
persistence-filtered threshold labels. This script sweeps the same 30
attack-position seeds as eval_paper_full_comparison.py and reports, for NARX
and Fusion-NARX, the F1 of:

    combined    IF AND static-threshold-with-persistence   (Table VI, IF-CUSUM)
    cusum_only  static-threshold-with-persistence, IF gate disabled
    if_only     Isolation Forest candidates alone
    base_iqr    the base paper's IQR rule (Table VI, Base-IQR)

Usage:
    python -m src.eval.diagnose_ifgate_fallback --n-seeds 30
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.eval.eval_paper_full_comparison import (
    _load_estimators, _proportional_attack_fn, BASE_SEED,
)
from src.eval.eval_fusion_narx import eval_pipeline
from src.eval.eval_paper_replication import iqr_evaluate

OUT_DIR = os.path.join(ROOT, "results")


def main(n_seeds: int):
    est = _load_estimators()
    seeds = [BASE_SEED + i for i in range(n_seeds)]
    rows = {"NARX": {}, "Fusion-NARX": {}}
    extra = {"NARX": {}, "Fusion-NARX": {}}
    for seed in seeds:
        for label, key in (("NARX", "n"), ("Fusion-NARX", "f")):
            e = est[key]
            r = eval_pipeline(e["y_tr_true"], e["y_tr_pred"], e["eoe_tr"],
                              e["y_es_true"], e["y_es_pred"],
                              e["r_tr_w"], e["r_es_w"], seed=seed,
                              attack_fn=_proportional_attack_fn)
            b = iqr_evaluate(e["y_es_true"], e["y_es_pred"], seed=seed,
                             attack_fn=_proportional_attack_fn)
            rows[label][seed] = {
                "base_iqr": b["f1"], "combined": r["combined"]["f1"],
                "cusum_only": r["cusum_only"]["f1"], "if_only": r["if_only"]["f1"],
            }
            extra[label][seed] = {
                "k": r["k"], "h": r["h"], "ub_estim_clean": b["ub"],
                "iqr_tp": b["tp"], "iqr_fp": b["fp"],
                "cusum_tp": r["cusum_only"]["tp"], "cusum_fp": r["cusum_only"]["fp"],
                "if_only_recall": r["if_only"]["rec"],
                "if_flag_rate": (r["if_only"]["tp"] + r["if_only"]["fp"]) /
                                max(1, sum(r["if_only"][x] for x in ("tp", "fp", "fn", "tn"))),
                "n_attacked": b["n_attacked"],
            }

    lines = ["=" * 100,
             f"  IF-gate ablation in tune_h fallback regime, {n_seeds}-seed sweep (caltech paper-window, proportional single-halt)",
             "=" * 100,
             f"  {'Model / detector':<38}{'mean F1':>9}{'median':>9}{'std':>8}{'F1=0 seeds':>12}{'F1>50%':>9}"]
    for label in rows:
        for det, name in (("base_iqr", "Base IQR"), ("cusum_only", "Threshold+persistence, IF gate OFF"),
                          ("combined", "IF-CUSUM (IF gate ON)"), ("if_only", "Isolation Forest alone")):
            v = np.array([rows[label][s][det] for s in seeds]) * 100
            lines.append(f"  {label + ' + ' + name:<38}{v.mean():>8.2f}%{np.median(v):>8.2f}%{v.std():>7.2f}%"
                         f"{int((v == 0).sum()):>12}{100 * (v > 50).mean():>8.1f}%")
    lines += ["", "  Per-seed F1 (%), NARX:", "-" * 100,
              f"  {'detector':<14}" + "".join(f"{'s' + str(s):>7}" for s in seeds)]
    for det in ("base_iqr", "cusum_only", "combined", "if_only"):
        lines.append(f"  {det:<14}" + "".join(f"{rows['NARX'][s][det] * 100:>6.1f}%" for s in seeds))
    lines += ["", "  IF-only flag rate / recall, NARX (fraction of ALL test samples IF marks anomalous):"]
    fr = np.array([extra["NARX"][s]["if_flag_rate"] for s in seeds])
    rc = np.array([extra["NARX"][s]["if_only_recall"] for s in seeds])
    lines.append(f"    flag rate mean={fr.mean():.3f} (min {fr.min():.3f}, max {fr.max():.3f}); "
                 f"IF-only recall mean={rc.mean():.3f}")
    lines += ["", "  Threshold source, NARX (h = Q3+5*IQR of clean TRAIN fit-slice EoE, used by the fallback;",
              "  ub = Q3+5*IQR of clean ESTIMATION-set EoE, used by Base IQR), mean over seeds:"]
    for label in rows:
        h = np.mean([extra[label][s]["h"] for s in seeds])
        ub = np.mean([extra[label][s]["ub_estim_clean"] for s in seeds])
        tp_i = np.mean([extra[label][s]["iqr_tp"] for s in seeds]); fp_i = np.mean([extra[label][s]["iqr_fp"] for s in seeds])
        tp_c = np.mean([extra[label][s]["cusum_tp"] for s in seeds]); fp_c = np.mean([extra[label][s]["cusum_fp"] for s in seeds])
        lines.append(f"    {label:<12} h_fit={h:.4f}  ub_estim={ub:.4f}  ratio h/ub={h / ub:.3f}   "
                     f"Base-IQR TP={tp_i:.1f} FP={fp_i:.1f} | fallback TP={tp_c:.1f} FP={fp_c:.1f}")
    lines.append("=" * 100)
    print("\n".join(lines))
    with open(os.path.join(OUT_DIR, "diagnose_ifgate_fallback.txt"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(OUT_DIR, "diagnose_ifgate_fallback.json"), "w") as f:
        json.dump({"f1": rows, "extra": extra}, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=30)
    main(ap.parse_args().n_seeds)
