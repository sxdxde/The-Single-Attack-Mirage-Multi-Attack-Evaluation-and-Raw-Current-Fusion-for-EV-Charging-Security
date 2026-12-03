"""
Gate for the 'physics cross-check' idea: how far apart are the reported energy y(t) and the raw-current energy estimate
E_raw(t) = clip(mean(I) * 240 V * (5/60 h) / 1000, 0, 1) on CLEAN data, and is that gap clearly smaller than the gap a
halt creates (a halt forces y -> 0 while E_raw does not move)?

Uses the matched-scale (169-session caltech) windows: clean training windows and clean estimation windows, then the 30
halt windows of attack seeds 42-71. Diagnostic only (those seeds are already consumed); no detector is tuned here.

    python -m src.eval.physics_check
"""
import json
import os
import sys

import numpy as np
from scipy import stats as st
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.eval.eval_matched_scale import load_data, load_estimator, _attack
from src.eval.pa_detector import persistence

PCTS = (50, 90, 95, 99, 99.9)


def describe(x):
    return f"n={len(x):6d} mean={x.mean():.4f} median={np.median(x):.4f} std={x.std():.4f} " + " ".join(f"p{p:g}={np.percentile(x, p):.4f}" for p in PCTS) + f" max={x.max():.4f}"


def main():
    D = load_data()
    e = load_estimator("narx", "_matched_seed42", D)
    # windowed arrays: target y at step t and the raw-telemetry energy estimate of the SAME bin t (column 0 of raw_detect)
    ytr, Etr = e["y_tr_true"], e["r_tr_w"][:, 0]
    yes, Ees = e["y_es_true"], e["r_es_w"][:, 0]
    L = ["clean-data gap d(t) = |y(t) - E_raw(t)|  (kWh per 5-min step)", ""]
    dtr, des = np.abs(ytr - Etr), np.abs(yes - Ees)
    allc = np.concatenate([dtr, des])
    act = lambda y, E: (y > 0.01) | (E > 0.01)
    L.append("ALL clean steps")
    L.append("  training windows  " + describe(dtr)); L.append("  estimation windows " + describe(des)); L.append("  pooled            " + describe(allc))
    ma = np.concatenate([act(ytr, Etr), act(yes, Ees)])
    L.append(f"ACTIVE clean steps (y>0.01 or E_raw>0.01): {ma.sum()} of {len(ma)} ({100*ma.mean():.1f}%)")
    L.append("  pooled active     " + describe(allc[ma]))
    ybar = np.concatenate([ytr, yes]); Ebar = np.concatenate([Etr, Ees])
    L.append(f"relation on active steps: corr(y, E_raw)={np.corrcoef(ybar[ma], Ebar[ma])[0,1]:.3f}; mean(E_raw)/mean(y)={Ebar[ma].mean()/ybar[ma].mean():.3f}")
    # halt windows
    thr = {p: float(np.percentile(dtr, p)) for p in (99, 99.9, 100)}      # thresholds from CLEAN TRAINING windows only
    L += ["", "HALT windows, seeds 42-71 (estimation windows). d_att(t) = |y_att(t) - E_raw(t)|, y_att = 0 inside the window"]
    eff_d, F1 = [], {99: [], 99.9: [], 100: []}
    rec = {99: [], 99.9: [], 100: []}
    clean_mask_all, att_d_all, att_lab_all = [], [], []
    for s in range(42, 72):
        y_att, gt = _attack(yes, s)
        d = np.abs(y_att - Ees)
        changed = (np.abs(y_att - yes) > 1e-3) & (gt == 1)
        eff_d.append(d[changed])
        att_d_all.append(d); att_lab_all.append(changed.astype(int))
        for p, T in thr.items():
            lab = persistence(d > T, 5)
            tp = int((lab.astype(bool) & (gt == 1)).sum()); fp = int((lab.astype(bool) & (gt == 0)).sum()); fn = int((gt == 1).sum()) - tp
            F1[p].append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
            rec[p].append(tp / max(1, int((gt == 1).sum())))
    eff = np.concatenate(eff_d)
    L.append("  d_att on the CHANGED halt steps: " + describe(eff))
    L.append(f"  fraction of changed halt steps with d_att above clean-training percentile: " + ", ".join(f"p{p}: {100*np.mean(eff > T):.1f}%" for p, T in thr.items()))
    # separability: clean estimation steps (no attack) vs changed halt steps
    X = np.concatenate([des, eff]); Y = np.concatenate([np.zeros(len(des)), np.ones(len(eff))])
    L.append(f"  ROC-AUC (clean estimation steps vs changed halt steps): {roc_auc_score(Y, X):.4f}")
    Ya = np.concatenate([des[act(yes, Ees)], eff]); Ya_lab = np.concatenate([np.zeros(int(act(yes, Ees).sum())), np.ones(len(eff))])
    L.append(f"  ROC-AUC against ACTIVE clean steps only (the harder comparison): {roc_auc_score(Ya_lab, Ya):.4f}")
    L += ["", "Diagnostic detector: flag step if d > T (T = percentile of CLEAN TRAINING d), q=5 sliding persistence, 30 positions (NOT tuned on attacks)"]
    for p, T in thr.items():
        L.append(f"  T = clean-training p{p:g} ({T:.4f}): mean F1 {100*np.mean(F1[p]):5.1f}%  | mean recall {100*np.mean(rec[p]):5.1f}%  | positions with F1=0: {sum(f == 0 for f in F1[p])}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ROOT, "results", "physics_check.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
