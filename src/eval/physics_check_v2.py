"""
Physics cross-check, follow-up diagnostics (v2). Diagnostic only; nothing is tuned on attacks.

Attack seeds used: 42-71 (the Table III positions, already consumed). Seeds 200-229 are NOT used anywhere here.

  Phase 2  scale correction: one multiplicative factor a fitted on CLEAN TRAINING windows only (least-squares slope of
           y on E_raw through the origin, a = sum(y*E)/sum(E^2)); gap recomputed as |y - a*E_raw| and compared with
           the uncorrected |y - E_raw|: clean-gap distribution, halt-changed-step distribution, ROC-AUC.
  Phase 3  run labeling on top of the physics-threshold detector (threshold = clean-training percentile of the gap),
           with and without scale correction, p99 and p99.9, sliding q=5 persistence vs run labeling.

    python -m src.eval.physics_check_v2
"""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.eval.eval_matched_scale import load_data, load_estimator, _attack
from src.eval.pa_detector import persistence, runs_backfill

SEEDS = list(range(42, 72))
PCTS = (50, 90, 95, 99, 99.9)


def desc(x):
    return f"n={len(x):6d} mean={x.mean():.4f} median={np.median(x):.4f} std={x.std():.4f} " + " ".join(f"p{p:g}={np.percentile(x, p):.4f}" for p in PCTS) + f" max={x.max():.4f}"


def analyse(tag, a, ytr, Etr, yes, Ees, L):
    """Everything for one version of the gap (a = scale factor applied to E_raw; a=1 is the uncorrected gap)."""
    dtr, des = np.abs(ytr - a * Etr), np.abs(yes - a * Ees)
    allc = np.concatenate([dtr, des])
    y_all, E_all = np.concatenate([ytr, yes]), a * np.concatenate([Etr, Ees])
    act = (y_all > 0.01) | (E_all > 0.01)
    L += ["", "-" * 118, f"{tag}   (scale factor a = {a:.4f})", "-" * 118,
          "clean gap d = |y - a*E_raw|, kWh per 5-min step",
          "  training windows   " + desc(dtr), "  estimation windows " + desc(des), "  pooled all         " + desc(allc),
          f"  pooled ACTIVE ({int(act.sum())} of {len(act)} steps)  " + desc(allc[act]),
          f"  pooled IDLE   ({int((~act).sum())} steps)         " + desc(allc[~act])]
    thr = {p: float(np.percentile(dtr, p)) for p in (99, 99.9)}      # thresholds: clean TRAINING gap only
    eff, rows = [], {}
    for s in SEEDS:
        y_att, gt = _attack(yes, s)
        d = np.abs(y_att - a * Ees)
        changed = (np.abs(y_att - yes) > 1e-3) & (gt == 1)
        eff.append(d[changed])
        for p, T in thr.items():
            for rule, fn in (("sliding", persistence), ("run-labeling", runs_backfill)):
                lab = fn(d > T, 5).astype(bool)
                tp = int((lab & (gt == 1)).sum()); fp = int((lab & (gt == 0)).sum()); fn_ = int((gt == 1).sum()) - tp
                rows.setdefault((p, rule), []).append((0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn_), tp / max(1, int(gt.sum())), fp))
    eff = np.concatenate(eff)
    act_es = (yes > 0.01) | (a * Ees > 0.01)
    L += ["halt-changed steps (seeds 42-71): " + desc(eff),
          "  fraction above clean-training percentile: " + ", ".join(f"p{p:g} ({T:.4f}): {100*np.mean(eff > T):.1f}%" for p, T in thr.items()),
          f"  ROC-AUC vs all clean estimation steps: {roc_auc_score(np.r_[np.zeros(len(des)), np.ones(len(eff))], np.r_[des, eff]):.4f}",
          f"  ROC-AUC vs ACTIVE clean estimation steps only: {roc_auc_score(np.r_[np.zeros(int(act_es.sum())), np.ones(len(eff))], np.r_[des[act_es], eff]):.4f}",
          "diagnostic detector (threshold = clean-training percentile of the gap), 30 positions:",
          f"  {'threshold':<22}{'persistence rule':<18}{'mean F1':>9}{'mean recall':>13}{'mean FP/run':>13}{'F1=0 positions':>16}"]
    for (p, rule), v in rows.items():
        v = np.array(v)
        L.append(f"  p{p:<5g} ({thr[p]:.4f})   {rule:<18}{100*v[:,0].mean():>8.1f}%{100*v[:,1].mean():>12.1f}%{v[:,2].mean():>13.1f}{int((v[:,0] == 0).sum()):>16d}")
    return rows


def main():
    D = load_data()
    e = load_estimator("narx", "_matched_seed42", D)
    ytr, Etr, yes, Ees = e["y_tr_true"], e["r_tr_w"][:, 0], e["y_es_true"], e["r_es_w"][:, 0]
    a_ls = float((ytr * Etr).sum() / (Etr ** 2).sum())                       # least-squares slope through the origin
    act_tr = (ytr > 0.01) | (Etr > 0.01)
    a_ratio = float(ytr[act_tr].sum() / Etr[act_tr].sum())                     # ratio of means on active training steps
    L = ["PHYSICS CROSS-CHECK v2 (diagnostic; attack seeds 42-71 only; seeds 200-229 untouched)", "",
         "PHASE 1  The Phase-5 diagnostic detector in results/physics_check.txt used seeds range(42, 72) = 42..71 (hard-coded in",
         "         src/eval/physics_check.py). It did NOT use 200-229.",
         "",
         f"PHASE 2  scale correction fitted on the {len(ytr)} CLEAN TRAINING windows only: least-squares slope a = {a_ls:.4f}"
         f" (ratio of means on active training steps would give {a_ratio:.4f}); a single factor, nothing else fitted."]
    r0 = analyse("A. UNCORRECTED gap |y - E_raw|", 1.0, ytr, Etr, yes, Ees, L)
    r1 = analyse(f"B. SCALE-CORRECTED gap |y - a*E_raw|", a_ls, ytr, Etr, yes, Ees, L)
    L += ["", "=" * 118, "PHASE 3/4 SUMMARY: mean F1 (F1=0 positions) of the physics-threshold diagnostic detector", "=" * 118,
          f"{'':<14}{'p99 sliding':>16}{'p99 run-label':>16}{'p99.9 sliding':>16}{'p99.9 run-label':>17}"]
    for tag, r in (("uncorrected", r0), ("scale-corrected", r1)):
        cells = [f"{100*np.mean([x[0] for x in r[(p, rule)]]):5.1f}% ({sum(x[0]==0 for x in r[(p, rule)]):2d})" for p in (99, 99.9) for rule in ("sliding", "run-labeling")]
        L.append(f"{tag:<14}" + "".join(f"{c:>16}" for c in cells))
    L += ["", "reference points (same 30 positions, seeds 42-71): published Base IQR on the seed-42 NARX = 37.3%;",
          "persistence-constrained oracle ceiling = 42.2%; oracle with run labeling = 51.5%; per-step oracle = 52.7%."]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ROOT, "results", "physics_check_v2.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
