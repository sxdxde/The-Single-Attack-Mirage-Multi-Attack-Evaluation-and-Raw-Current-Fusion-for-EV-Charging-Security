"""
pi_replay_fusion.py -- replay one attack through the Fusion-FNN edge detector (numpy only) and show it on pi_dashboard.py.

  python3 pi_replay_fusion.py --seed 49 --rate 2 --status

Demo of the raw current branch: at every step the Pi computes the four Modality B features of the bin that just
ended from stored raw current, runs Fusion-FNN, and applies the Base IQR bound with q=5 persistence.
The bound is the Table III rule for this model (Q1/Q3 of the clean EoE of the 2,822 sample estimation set, k=5):
UB = 0.12476 (the plain FNN uses 0.14210). It reproduces the Table III Fus.-FNN Base IQR mean F1 of 35.60%.

Only attack seeds whose 60 step window [onset-10, onset+50) lies inside the 200 samples that have raw current can be
shown (seed 49 here). This is a replay of recorded data, not hardware in the loop. Not a timing test (never run it
as part of Test B or E).
"""
import argparse
import time

import numpy as np

from pi_fusion import FusionEdge
from pi_status import Publisher

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=49)
ap.add_argument("--rate", type=float, default=2.0, help="steps per second")
ap.add_argument("--status", action="store_true", help="publish to pi_dashboard.py")
ap.add_argument("--mac", default=None, help="also publish to the Mac dashboard at this IP (needs --status)")
ap.add_argument("--first", type=int, default=0, help="replay the first N steps (N=200 shows the whole run) instead of the 60 step window")
ap.add_argument("--out", default=None)
a = ap.parse_args()

fe = FusionEdge("model_fusion_fnn_s42.npz")
bd = np.load("fusion_bound.npz")
ub, lb, q = float(bd["iqr_ub"]), float(bd["iqr_lb"]), int(bd["q"])
e, t = np.load("test_data_e.npz"), np.load("test_data.npz")
k = a.seed - 42
a0 = 0 if a.first else int(t["attack_start"][k]) - 10
a1 = a.first if a.first else a0 + 60
end_rel = int(t["attack_end"][k]) - a0
onset_rel = int(t["attack_start"][k]) - a0
assert a0 >= 0 and a1 <= len(e["y_true"]), "this attack window is outside the 200 samples with raw current"
assert np.allclose(e["y_true"], t["y_true"][:200]), "sample order mismatch"
y = t["y_attacked"][k][a0:a1]
xa = e["x_a"].astype(np.float64)
seg = lambda b: e["seg_flat"][e["seg_start"][b]:e["seg_start"][b] + e["seg_len"][b]]
i1, i2 = e["idx1"], e["idx2"]
pub = Publisher(a.status, mac=a.mac, model="Fusion-FNN")
label = f"Fusion-FNN (201 parameters, raw current branch), seed {a.seed}, " + (f"first {a1} steps of the stream" if a.first else f"window [{a0},{a1})")

rows, run, prev_f1 = [], 0, None
t0 = time.perf_counter()
for j in range(a1 - a0):
    i = a0 + j
    if a.rate > 0:
        slack = t0 + j / a.rate - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
    f1 = fe.features(seg(i1[i]))                                           # bin t-1 just ended
    f2 = prev_f1 if (j > 0 and i2[i] == i1[i - 1]) else fe.features(seg(i2[i]))
    yhat = fe.forward(xa[i], np.concatenate([f1, f2]))
    eoe = abs(y[j] - yhat)
    spike = eoe > ub or eoe < lb
    run = run + 1 if spike else 0
    flag = run >= q
    prev_f1 = f1
    pub.send(step=j, eoe=float(eoe), flag=int(flag), ub=ub, onset=onset_rel, end=end_rel, rate=a.rate, n=a1 - a0, label=label,
             y=float(y[j]), y_orig=float(t["y_true"][i]), yhat=float(yhat), seed=a.seed)
    rows.append((i, float(y[j]), float(yhat), float(eoe), int(spike), int(flag)))
pub.send(done=True)

fl = [r[0] for r in rows if r[5]]
on = int(t["attack_start"][k])
print(f"Fusion-FNN seed {a.seed}: UB={ub:.5f}, window [{a0},{a1}), onset {on}; first flag at stream step "
      f"{fl[0] if fl else None} (delay {fl[0] - on if fl else None} steps, {(fl[0] - on) / a.rate if fl else float('nan'):.2f} s at {a.rate} steps/s); "
      f"flags in window: {len(fl)}")
if a.out:
    with open(a.out, "w") as f:
        f.write("step,y_reported,yhat,eoe,spike,flag\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
