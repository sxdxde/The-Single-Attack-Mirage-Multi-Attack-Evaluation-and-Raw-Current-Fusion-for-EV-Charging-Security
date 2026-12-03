"""
pi_detector.py -- numpy-only edge detector for the Raspberry Pi 4 (no PyTorch).

FNN (14 -> 10 sigmoid -> 1 linear), float64, EoE = |y_reported - yhat|, Base IQR bound
(Table III rule; the bound was computed on held-out clean data, the clean EoE of the
2,822-sample estimation set, k=5) and the q=5 persistence rule.

Persistence convention (identical to sliding_window_declare in src/eval/evaluate.py):
  flag(t) = 1 iff spike(t-q+1 .. t) are all True. The first possible flag is at index q-1.
  Online form: run = run+1 if spike else 0;  flag = run >= q.
The stream is global (the run counter is NOT reset at session boundaries), as in Table III.
A spike is EoE > UB or EoE < LB (LB is negative, so only UB can trigger).
"""
import numpy as np


class EdgeDetector:
    def __init__(self, model_path="model_fnn_s42.npz"):
        m = np.load(model_path)
        self.W1 = np.ascontiguousarray(m["W1"], dtype=np.float64)          # (10, 14)
        self.b1 = np.ascontiguousarray(m["b1"], dtype=np.float64)          # (10,)
        self.w2 = np.ascontiguousarray(m["W2"].reshape(-1), dtype=np.float64)   # (10,)
        self.b2 = float(m["b2"].reshape(-1)[0])
        # target scaler (MinMax): y = (out - min_) / scale_  (identity here: min 0, scale 1)
        self.y_min = float(m["y_min_"].reshape(-1)[0])
        self.y_scale = float(m["y_scale_"].reshape(-1)[0])
        self.ub = float(m["iqr_ub"])
        self.lb = float(m["iqr_lb"])
        self.q = int(m["q"])
        self.bound_source = str(m["bound_source"])
        self.run = 0

    def reset(self):
        self.run = 0

    def forward(self, x):
        """x: scaled, windowed input row (14,) -> yhat in original units."""
        h = 1.0 / (1.0 + np.exp(-(self.W1 @ x + self.b1)))
        out = float(h @ self.w2) + self.b2
        return (out - self.y_min) / self.y_scale

    def step(self, x, y_reported):
        """One detector update. Returns (yhat, eoe, spike, flag)."""
        yhat = self.forward(x)
        eoe = abs(y_reported - yhat)
        spike = (eoe > self.ub) or (eoe < self.lb)
        self.run = self.run + 1 if spike else 0
        return yhat, eoe, spike, self.run >= self.q
