"""
Export the exact seed-42 NARX arrays behind the paper's time-series figures to an .npz, so the figures can be
redrawn (size, fonts) without recomputation. Same pipeline as generate_paper_figures.py (seed-42 NARX checkpoint,
seed-42 10%-density burst attack, same excerpt rule).

    python -m src.eval.export_figure_data
Output: results/figures/figure_data_seed42.npz
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.data.dataset import build_datasets
from src.models.narx import NARXNet
from src.eval.evaluate import inject_fdi_attacks
from src.eval.detector_pipeline import get_eoe, two_stage
from src.eval.generate_paper_figures import _attacked_excerpt, EXCERPT_LEN, ATTACK_FRACTION, SCALE_RANGE, SEED

SFX = "_seed42"
N_NORMAL = 1200


def main():
    P = os.path.join(ROOT, "data", "processed")
    df_tr, df_es = pd.read_csv(os.path.join(P, "acn_train_clean.csv")), pd.read_csv(os.path.join(P, "acn_estim_clean.csv"))
    for d in (df_tr, df_es):
        d["connectionTime"] = pd.to_datetime(d["connectionTime"], utc=True)
    sn = pickle.load(open(os.path.join(ROOT, "checkpoints", f"scalers{SFX}.pkl"), "rb"))["y"]
    dn = build_datasets(df_tr, df_es, mx=2, my=2, val_ratio=0.15, test_ratio=0.15, batch_size=256, model_type="narx",
                        max_train_sessions=10000, max_estim_sessions=5000)
    m = NARXNet(dn["raw"]["X_train_w"].shape[1], 10)
    m.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", f"narx_best{SFX}.pt"), map_location="cpu"))
    y_tr, p_tr, e_tr = get_eoe(m, dn["raw"]["X_train_w"], dn["raw"]["y_train_w"], sn)
    y_es, p_es, e_es = get_eoe(m, dn["raw"]["X_estim_w"], dn["raw"]["y_estim_w"], sn)
    y_att, gt = inject_fdi_attacks(y_es, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=SEED)
    e_att = np.abs(y_att - p_es)
    n_tr = len(e_tr); n_val = int(n_tr * 0.15)
    yv, gv = inject_fdi_attacks(y_tr[n_tr - n_val:], ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=7)
    _, _, comb, k, h = two_stage(e_tr[: n_tr - n_val], e_att, np.abs(yv - p_tr[n_tr - n_val:]), gv, seed=SEED)
    _, _, _, start = _attacked_excerpt(e_att, e_att, gt, EXCERPT_LEN)
    sl = slice(start, start + EXCERPT_LEN)
    out = os.path.join(ROOT, "results", "figures", "figure_data_seed42.npz")
    np.savez(out, y_true=y_es[:N_NORMAL], y_pred=p_es[:N_NORMAL], eoe_clean=e_es[:N_NORMAL],
             thr_eoe=e_att[sl], thr_gt=gt[sl], thr_pred=comb[sl], k=k, h=h, thr_start=start, n_total=len(y_es))
    print(f"[DONE] {out}  (k={k:.4e}, h={h:.4e}, excerpt start={start}, n={len(y_es)})")


if __name__ == "__main__":
    main()
