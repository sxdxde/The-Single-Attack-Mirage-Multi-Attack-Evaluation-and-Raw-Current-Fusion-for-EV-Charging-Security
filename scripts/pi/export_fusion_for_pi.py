"""
Test E export: edge cost of the raw current branch (Fusion-FNN, matched scale, seed 42, 201 parameters).

Writes to results/pi/export_e/:
  model_fusion_fnn_s42.npz   weights, raw-summary scaler, feature constants
  test_data_e.npz            first 200 windowed estimation samples: x_a rows, true y, and the raw ~4 s current
                             samples of the two bins Modality B needs per sample (bins t-1 and t-2)
  reference_e.npz            laptop (PyTorch float32) outputs: yhat, EoE, scaled x_b, and the unscaled
                             features from the processed CSV

Sample choice (fixed rule, no tuning): the first 200 samples of the 2,822 windowed estimation samples,
in the order build_fusion_windows_per_session returns them (3 sessions).

Modality B at step t = [f(t-1), f(t-2)], f = (energy estimate, within bin std, upper half power fraction,
normalized spectral entropy) of the raw current samples of one 5 minute bin, MinMax scaled.
The raw segments are rebuilt with the same binning code as src/data/preprocess_static.py (process_session) and
checked against the features stored in data/processed/acn_estim_clean_paperwindow.csv before export.

Run from the project root (raw session files in data/raw_subset/):  python scripts/pi/export_fusion_for_pi.py
"""
import hashlib
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.eval.eval_matched_scale import load_data, MX, MX_RAW, MAX_ESTIM_SESSIONS, CKPT_DIR
from src.data.dataset import build_fusion_windows_per_session
from src.data.preprocess_static import (read_session_gz, _spectral_features, TIMESTEP_MINS, VOLTAGE_V, Y_CLIP)
from src.models.fusion_fnn import FusionFNNNet

SUFFIX = "_matched_seed42"
N = 200
RAW_DIR = os.path.join(ROOT, "data", "raw_subset")
OUT = os.path.join(ROOT, "results", "pi", "export_e")
os.makedirs(OUT, exist_ok=True)


def bin_segments(filepath):
    """Per-bin raw current segments, exactly as process_session bins them."""
    df = read_session_gz(filepath)
    df = df.dropna(subset=["Charging Current (A)"])
    df.index = pd.to_datetime(df.index, format="ISO8601", utc=True)
    rule = f"{TIMESTEP_MINS}min"
    agg = {"Charging Current (A)": "mean"}
    if "Energy Delivered (kWh)" in df.columns and df["Energy Delivered (kWh)"].notna().any():
        agg["Energy Delivered (kWh)"] = "last"
    resampled = df.resample(rule).agg(agg).dropna(subset=["Charging Current (A)"])
    raw = df["Charging Current (A)"].values.astype(np.float64)
    edges = pd.date_range(resampled.index[0], periods=len(resampled) + 1, freq=rule)
    idx = np.clip(np.searchsorted(edges.values, df.index.values, side="right") - 1, 0, len(resampled) - 1)
    bnd = np.searchsorted(idx, np.arange(len(resampled) + 1))
    return [raw[bnd[t]:bnd[t + 1]] for t in range(len(resampled))]


def features_ref(seg):
    """The four features exactly as _raw_bin_features computes them (unscaled)."""
    if len(seg) == 0:
        return np.zeros(4)
    est = np.clip(seg.mean() * VOLTAGE_V * (TIMESTEP_MINS / 60.0) / 1000.0, 0.0, Y_CLIP)
    hf, ent = _spectral_features(seg)
    return np.array([est, seg.std(), hf, ent])


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    D = load_data()
    with open(os.path.join(CKPT_DIR, f"fusion_fnn_scalers{SUFFIX}.pkl"), "rb") as f:
        sc = pickle.load(f)
    Xes = sc["X"].transform(D["X_es"]).astype(np.float32)
    yes = sc["y"].transform(D["y_es"].reshape(-1, 1)).flatten().astype(np.float32)
    res = sc["raw_summary"].transform(D["r_es"][:, :4]).astype(np.float32)
    Xa, Xb, yw, sid, t = build_fusion_windows_per_session(Xes, yes, D["s_es"], res, mx=MX, my=0, mx_raw=MX_RAW,
                                                          max_sessions=MAX_ESTIM_SESSIONS)
    Xa, Xb, yw, sid, t = Xa[:N], Xb[:N], yw[:N], sid[:N], t[:N]

    m = FusionFNNNet(14, 8, 10, 4)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fusion_fnn_best{SUFFIX}.pt"), map_location="cpu"))
    m.eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 201, n_params
    with torch.no_grad():
        p = m(torch.tensor(Xa), torch.tensor(Xb)).numpy().flatten()
    y_true = sc["y"].inverse_transform(yw.reshape(-1, 1)).flatten()
    yhat = sc["y"].inverse_transform(p.reshape(-1, 1)).flatten()
    eoe = np.abs(y_true - yhat)

    # ---- raw segments for the bins Modality B needs, verified against the processed CSV ----
    sessions = list(dict.fromkeys(sid))
    segs = {s: bin_segments(os.path.join(RAW_DIR, f"{s}.csv.gz")) for s in sessions}
    csv_feat = {s: D["r_es"][D["s_es"] == s][:, :4].astype(np.float64) for s in sessions}   # CSV order = bin order
    flat, start, length, key = [], [], [], {}
    idx1, idx2, max_feat_diff = np.zeros(N, int), np.zeros(N, int), 0.0
    for i in range(N):
        for slot, tb in ((idx1, t[i] - 1), (idx2, t[i] - 2)):
            k = (sid[i], int(tb))
            if k not in key:
                seg = segs[sid[i]][tb]
                f_new, f_csv = features_ref(seg), csv_feat[sid[i]][tb]
                max_feat_diff = max(max_feat_diff, float(np.abs(f_new - f_csv).max()))
                key[k] = len(start)
                start.append(sum(length)); length.append(len(seg)); flat.append(seg)
            slot[i] = key[k]
    flat = np.concatenate(flat)
    # the model's x_b must equal [scaled f(t-1), scaled f(t-2)] from these segments
    xb_chk = np.zeros((N, 8))
    for i in range(N):
        for j, slot in enumerate((idx1, idx2)):
            seg = flat[start[slot[i]]:start[slot[i]] + length[slot[i]]]
            xb_chk[i, 4 * j:4 * j + 4] = features_ref(seg) * sc["raw_summary"].scale_ + sc["raw_summary"].min_
    xb_diff = float(np.abs(xb_chk - Xb).max())

    sd = {k: v.numpy().astype(np.float64) for k, v in m.state_dict().items()}
    np.savez(os.path.join(OUT, "model_fusion_fnn_s42.npz"),
             Wa=sd["branch_a.0.weight"], ba=sd["branch_a.0.bias"], Wb=sd["branch_b.0.weight"], bb=sd["branch_b.0.bias"],
             Wh=sd["head.weight"], bh=sd["head.bias"],
             raw_min_=sc["raw_summary"].min_, raw_scale_=sc["raw_summary"].scale_,
             y_min_=sc["y"].min_, y_scale_=sc["y"].scale_,
             voltage_v=np.float64(VOLTAGE_V), timestep_min=np.float64(TIMESTEP_MINS), y_clip=np.float64(Y_CLIP),
             n_params=np.int64(n_params))
    np.savez(os.path.join(OUT, "test_data_e.npz"), x_a=Xa.astype(np.float32), y_true=y_true,
             seg_flat=flat, seg_start=np.array(start), seg_len=np.array(length), idx1=idx1, idx2=idx2,
             session=np.array([list(sessions).index(s) for s in sid]), t=t)
    np.savez(os.path.join(OUT, "reference_e.npz"), yhat=yhat, eoe=eoe, x_b=Xb.astype(np.float32),
             feat_t1_csv=np.array([csv_feat[sid[i]][t[i] - 1] for i in range(N)]))

    lens = np.array(length)
    print(f"samples={N} sessions={len(sessions)} unique bins={len(start)} raw samples per bin: "
          f"min={lens.min()} median={int(np.median(lens))} max={lens.max()}")
    print(f"params={n_params}; features rebuilt from raw vs processed CSV: max|diff|={max_feat_diff:.3e}")
    print(f"scaled x_b rebuilt vs model input x_b (float32): max|diff|={xb_diff:.3e}")
    print(f"laptop yhat range [{yhat.min():.4f}, {yhat.max():.4f}], mean EoE={eoe.mean():.4f}")
    for fn in ("model_fusion_fnn_s42.npz", "test_data_e.npz", "reference_e.npz"):
        pth = os.path.join(OUT, fn)
        print(f"{os.path.getsize(pth):>9d} B  sha256={sha(pth)}  {fn}")


if __name__ == "__main__":
    main()
