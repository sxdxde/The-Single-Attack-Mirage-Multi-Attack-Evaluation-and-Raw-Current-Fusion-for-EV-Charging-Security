"""Unit test (run on the Pi): the first 100 clean rows must match reference_outputs.npz."""
import sys

import numpy as np

from pi_detector import EdgeDetector

det = EdgeDetector("model_fnn_s42.npz")
d, r = np.load("test_data.npz"), np.load("reference_outputs.npz")
X, y = d["X"].astype(np.float64), d["y_true"]
yhat = np.zeros(100); eoe = np.zeros(100); flag = np.zeros(100, dtype=int)
for i in range(100):
    yhat[i], eoe[i], _, f = det.step(X[i], y[i])
    flag[i] = f
dy = np.abs(yhat - r["yhat_clean"][:100]).max()
de = np.abs(eoe - r["eoe_clean"][:100]).max()
nf = int((flag != r["flags_clean"][:100]).sum())
print(f"first 100 rows: max|dyhat|={dy:.3e}  max|dEoE|={de:.3e}  flag mismatches={nf}")
print(f"constants: UB={det.ub!r} LB={det.lb!r} q={det.q}")
print(f"bound source: {det.bound_source}")
ok = de < 1e-5 and nf == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
