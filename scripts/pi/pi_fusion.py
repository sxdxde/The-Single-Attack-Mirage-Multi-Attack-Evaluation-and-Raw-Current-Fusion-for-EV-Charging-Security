"""
pi_fusion.py -- numpy-only Fusion-FNN with the Modality B feature step, for the Raspberry Pi (Test E).

Feature step (one 5 minute bin of raw ~4 s current samples `seg`), identical to src/data/preprocess_static.py:
  energy estimate  = clip(mean(seg) * V * dt_hours / 1000, 0, y_clip)      V = 240 V, dt = 5 min
  within bin std   = seg.std()                                            (population std, ddof=0)
  upper half power = sum(spec[half:]) / sum(spec),  spec = |rfft(seg - mean)|^2,  half = len(spec)//2
  spectral entropy = -sum(p log p) / log(len(spec)),  p = spec[spec>0] / sum(spec)
  (a bin with fewer than 4 samples gives 0 for the last two; an empty bin gives zeros)
then MinMax scaling with the training-set scaler. Modality B at step t is [f(t-1), f(t-2)]; f(t-2) is the
previous step's f(t-1), so each step computes ONE bin's features.

Model: branch A 14 -> 10 sigmoid, branch B 8 -> 4 sigmoid, head 14 -> 1 linear (201 parameters), float64.
"""
import numpy as np


class FusionEdge:
    def __init__(self, path="model_fusion_fnn_s42.npz"):
        m = np.load(path)
        f = lambda k: np.ascontiguousarray(m[k], dtype=np.float64)
        self.Wa, self.ba, self.Wb, self.bb = f("Wa"), f("ba"), f("Wb"), f("bb")
        self.wh, self.bh = f("Wh").reshape(-1), float(m["bh"].reshape(-1)[0])
        self.raw_min, self.raw_scale = f("raw_min_"), f("raw_scale_")
        self.y_min, self.y_scale = float(m["y_min_"].reshape(-1)[0]), float(m["y_scale_"].reshape(-1)[0])
        self.k_energy = float(m["voltage_v"]) * (float(m["timestep_min"]) / 60.0) / 1000.0
        self.y_clip = float(m["y_clip"])
        self._h = np.empty(14)

    # ---- feature step: raw samples of one bin -> 4 scaled features ----
    def features(self, seg):
        n = len(seg)
        out = np.zeros(4)
        if n == 0:
            return out * self.raw_scale + self.raw_min
        mean = seg.mean()
        out[0] = min(max(mean * self.k_energy, 0.0), self.y_clip)
        out[1] = seg.std()
        if n >= 4:
            spec = np.abs(np.fft.rfft(seg - mean)) ** 2
            total = spec.sum()
            if total > 1e-12 and len(spec) >= 2:
                half = len(spec) // 2
                out[2] = spec[half:].sum() / total
                p = spec[spec > 0] / total
                out[3] = -(p * np.log(p)).sum() / np.log(len(spec))
        return out * self.raw_scale + self.raw_min

    # ---- model ----
    def forward(self, xa, xb):
        h = self._h
        h[:10] = 1.0 / (1.0 + np.exp(-(self.Wa @ xa + self.ba)))
        h[10:] = 1.0 / (1.0 + np.exp(-(self.Wb @ xb + self.bb)))
        return (float(self.wh @ h) + self.bh - self.y_min) / self.y_scale
