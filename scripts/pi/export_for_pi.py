"""
Phase 1 export for the Raspberry Pi 4 edge deployment study (TTE paper).

Writes three files to results/pi/export/:
  model_fnn_s42.npz       FNN weights/biases, scalers, IQR bound (Table III rule), q
  test_data.npz           the 2,822 windowed estimation rows, true y, 30 attacks (seeds 42..71)
  reference_outputs.npz   PyTorch (float32) yhat / EoE / per-step flags, clean + 30 attacks

Ground rules honoured here:
  * Only attack seeds 42..71 (the Table III set). Reserved seeds 200..229 are never touched.
  * The IQR bound is the Table III one: Q1/Q3 of the CLEAN estimation-set EoE, k=5
    (iqr_evaluate in src/eval/eval_paper_replication.py). It does not depend on the attack.
  * Nothing is tuned on attack positions.

Run from the project root:  python scripts/pi/export_for_pi.py
"""
import hashlib
import json
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.eval.eval_matched_scale import load_data, MX, MY, MAX_ESTIM_SESSIONS, CKPT_DIR
from src.data.dataset import build_narx_windows_per_session
from src.models.fnn import FNNNet
from src.eval.evaluate import (
    compute_iqr_bounds, flag_spikes, sliding_window_declare,
    inject_single_halt_attack_proportional,
)
from src.eval.eval_paper_replication import iqr_evaluate

SUFFIX = "_matched_seed42"
SEEDS = list(range(42, 72))          # Table III attack positions; reserved 200..229 untouched
K, Q = 5.0, 5
OUT = os.path.join(ROOT, "results", "pi", "export")
os.makedirs(OUT, exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    D = load_data()
    with open(os.path.join(CKPT_DIR, f"fnn_scalers{SUFFIX}.pkl"), "rb") as f:
        sc = pickle.load(f)
    Xes = sc["X"].transform(D["X_es"]).astype(np.float32)
    yes = sc["y"].transform(D["y_es"].reshape(-1, 1)).flatten().astype(np.float32)
    # FNN is memoryless: my=0 (see load_estimator in eval_matched_scale.py)
    Xa, yw, _, _, _ = build_narx_windows_per_session(
        Xes, yes, D["s_es"], mx=MX, my=0, max_sessions=MAX_ESTIM_SESSIONS, raw_detect=D["r_es"])

    ck = os.path.join(CKPT_DIR, f"fnn_best{SUFFIX}.pt")
    m = FNNNet(Xa.shape[1], 10)
    m.load_state_dict(torch.load(ck, map_location="cpu"))
    m.eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 161, n_params
    assert Xa.shape == (2822, 14), Xa.shape

    # laptop reference forward pass (float32, as in Table III)
    with torch.no_grad():
        p = m(torch.tensor(Xa, dtype=torch.float32)).numpy().flatten()
    y_true = sc["y"].inverse_transform(yw.reshape(-1, 1)).flatten()   # float64
    y_hat = sc["y"].inverse_transform(p.reshape(-1, 1)).flatten()
    eoe_clean = np.abs(y_true - y_hat)

    lb, ub = compute_iqr_bounds(eoe_clean, k=K)
    spikes_c = flag_spikes(eoe_clean, lb, ub)
    flags_c = sliding_window_declare(spikes_c, q=Q)

    # ---- model_fnn_s42.npz ----
    sd = {k: v.numpy().astype(np.float64) for k, v in m.state_dict().items()}
    np.savez(
        os.path.join(OUT, "model_fnn_s42.npz"),
        W1=sd["net.0.weight"], b1=sd["net.0.bias"],     # (10,14), (10,)
        W2=sd["net.2.weight"], b2=sd["net.2.bias"],     # (1,10),  (1,)
        # Scalers are MinMaxScaler (not mean/std). The X scaler is applied upstream of windowing;
        # test_data.npz holds the already scaled+windowed rows. Stored for the record.
        x_min_=sc["X"].min_, x_scale_=sc["X"].scale_,
        y_min_=sc["y"].min_, y_scale_=sc["y"].scale_,
        scaler_kind=np.array("MinMaxScaler"),
        iqr_lb=np.float64(lb), iqr_ub=np.float64(ub), iqr_k=np.float64(K), q=np.int64(Q),
        bound_source=np.array(
            "Q1/Q3 of clean EoE of the 2822-sample estimation set (held-out clean data), "
            "k=5, as in Table III (iqr_evaluate)"),
        n_params=np.int64(n_params),
    )

    # ---- attacks: seeds 42..71 via the same generator as Table III ----
    y_att = np.zeros((len(SEEDS), len(y_true)))
    halt = np.zeros((len(SEEDS), len(y_true)), dtype=np.int8)
    starts, ends = np.zeros(len(SEEDS), int), np.zeros(len(SEEDS), int)
    for i, s in enumerate(SEEDS):
        ya, gt = inject_single_halt_attack_proportional(y_true, seed=s)
        y_att[i], halt[i] = ya, gt
        idx = np.flatnonzero(gt)
        starts[i], ends[i] = idx[0], idx[-1] + 1
        assert gt.sum() == ends[i] - starts[i]          # contiguous window
    pos_idx = starts.copy()

    np.savez(
        os.path.join(OUT, "test_data.npz"),
        X=Xa.astype(np.float32), y_true=y_true, seeds=np.array(SEEDS),
        attack_start=starts, attack_end=ends, attack_pos_idx=pos_idx,
        halt_mask=halt, y_attacked=y_att,
    )

    # ---- reference outputs (PyTorch, float32 forward) ----
    eoe_att = np.abs(y_att - y_hat[None, :])
    spikes_a = np.stack([flag_spikes(e, lb, ub) for e in eoe_att])
    flags_a = np.stack([sliding_window_declare(s, q=Q) for s in spikes_a])
    np.savez(
        os.path.join(OUT, "reference_outputs.npz"),
        yhat_clean=y_hat, eoe_clean=eoe_clean, spikes_clean=spikes_c.astype(np.int8),
        flags_clean=flags_c.astype(np.int8),
        yhat_attack=np.broadcast_to(y_hat, y_att.shape).copy(),   # yhat does not depend on the reported y
        eoe_attack=eoe_att, spikes_attack=spikes_a.astype(np.int8), flags_attack=flags_a.astype(np.int8),
        seeds=np.array(SEEDS), iqr_lb=np.float64(lb), iqr_ub=np.float64(ub),
    )

    # ---- cross-check against the logged Table III FNN Base IQR numbers ----
    logged = json.load(open(os.path.join(ROOT, "results", "matched_scale_matched_seed42_fnn.json")))["full"]["fnn"]
    f1s, max_dev = [], 0.0
    attack_fn = lambda y, s: inject_single_halt_attack_proportional(y, seed=s)
    for s in SEEDS:
        r = iqr_evaluate(y_true, y_hat, seed=s, attack_fn=attack_fn)
        f1s.append(r["f1"])
        max_dev = max(max_dev, abs(r["f1"] - logged[str(s)]["iqr"]["f1"]))
    print(f"UB={ub:.10f} LB={lb:.10f} k={K} q={Q}")
    print(f"Table III cross-check: FNN Base IQR mean F1 = {100*np.mean(f1s):.2f}% (paper: 38.7%), "
          f"max |F1 - logged| over 30 seeds = {max_dev:.2e}")
    print(f"clean flags: {int(flags_c.sum())}; attacked flags per seed (min/max): "
          f"{int(flags_a.sum(1).min())}/{int(flags_a.sum(1).max())}; halt_len={int(halt[0].sum())}")

    for fn in ("model_fnn_s42.npz", "test_data.npz", "reference_outputs.npz"):
        pth = os.path.join(OUT, fn)
        print(f"{os.path.getsize(pth):>9d} B  sha256={sha(pth)}  {fn}")


if __name__ == "__main__":
    main()
