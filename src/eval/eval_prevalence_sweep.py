"""
Prevalence sensitivity of the two-stage detector's calibration mode
─────────────────────────────────────────────────────────────────
Section IV-F switches tune_h() from its adaptive recall-priority search to a
static Q3+5*IQR threshold (with q=5 persistence) when the validation slice's
attack prevalence is below 5% (detector_pipeline.MIN_PREVALENCE_FOR_SEARCH).
This script tests that switch point: for each burst-attack density it runs the
detector twice on the same estimator EoE, once with the adaptive search forced
on and once with the static fallback forced on, and reports F1/precision/recall
for each. Estimators are the already-trained seed-42 checkpoints (no retraining);
only the attack-injection seed varies.

Usage:
    python -m src.eval.eval_prevalence_sweep --densities 0.01,0.05,0.10,0.20 --attack-seeds 42,43,44
Output: results/prevalence_sweep.txt / .json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.models.narx import NARXNet
from src.models.fusion_fnn import FusionFNNNet
from src.eval import detector_pipeline as dp
from src.eval.detector_pipeline import get_eoe
from src.eval.eval_fusion_narx import get_eoe_fusion, eval_pipeline
from src.eval.evaluate import inject_fdi_attacks
from src.eval.eval_multiseed_fullscale import _load_narx_raw, _load_fusion_fnn_raw

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
SCALE_RANGE = (1.0, 2.0)
SFX = "_seed42"


def main(densities, attack_seeds, limit_pilot=False):
    df_train = pd.read_csv(os.path.join(PROC_DIR, "acn_train_clean.csv"))
    df_estim = pd.read_csv(os.path.join(PROC_DIR, "acn_estim_clean.csv"))
    for d in (df_train, df_estim):
        d["connectionTime"] = pd.to_datetime(d["connectionTime"], utc=True)

    raw, sy = _load_narx_raw(df_train, df_estim)
    narx = NARXNet(raw["X_train_w"].shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"narx_best{SFX}.pt"), map_location="cpu"))
    a = get_eoe(narx, raw["X_train_w"], raw["y_train_w"], sy)
    b = get_eoe(narx, raw["X_estim_w"], raw["y_estim_w"], sy)
    est = {"NARX": (a, b, raw["X_train_w"].shape[0], raw["X_estim_w"].shape[0])}

    fd = _load_fusion_fnn_raw(df_train, df_estim)
    ffn = FusionFNNNet(fd["Xa_tr"].shape[1], fd["Xb_tr"].shape[1], 10, 4)
    ffn.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fusion_fnn_best{SFX}.pt"), map_location="cpu"))
    a = get_eoe_fusion(ffn, fd["Xa_tr"], fd["Xb_tr"], fd["y_tr_w"], fd["scaler_y"])
    b = get_eoe_fusion(ffn, fd["Xa_es"], fd["Xb_es"], fd["y_es_w"], fd["scaler_y"])
    est["Fusion-FNN"] = (a, b, None, None)
    raw_tr, raw_es = fd["r_tr_w"], fd["r_es_w"]

    rows = []
    for dens in densities:
        attack_fn = lambda y, s, dens=dens: inject_fdi_attacks(y, dens, scale_range=SCALE_RANGE, seed=s)
        for mode, thr in (("adaptive", 0.0), ("static-fallback", 1.01)):
            dp.MIN_PREVALENCE_FOR_SEARCH = thr   # 0.0: never fall back; 1.01: always fall back
            for name, (tr, es, _, _) in est.items():
                for s in attack_seeds:
                    t0 = time.time()
                    r = eval_pipeline(tr[0], tr[1], tr[2], es[0], es[1],
                                      raw_tr[:len(tr[0])], raw_es[:len(es[0])], seed=s, attack_fn=attack_fn)
                    m = r["combined"]
                    rows.append(dict(density=dens, mode=mode, model=name, seed=s, f1=m["f1"], prec=m["prec"],
                                     rec=m["rec"], k=r["k"], h=r["h"], secs=time.time() - t0))
                    print(f"[{time.strftime('%H:%M:%S')}] dens={dens:.2f} {mode:<15}{name:<11}seed={s} "
                          f"F1={m['f1']*100:.2f} P={m['prec']*100:.2f} R={m['rec']*100:.2f} ({rows[-1]['secs']:.0f}s)",
                          flush=True)
                    if limit_pilot:
                        return rows
    lines = ["Prevalence sweep, seed-42 estimators; mean over attack seeds "
             f"{attack_seeds}", f"{'density':>8} {'mode':<16}{'model':<12}{'F1':>8}{'Prec':>8}{'Rec':>8}"]
    for dens in densities:
        for mode in ("adaptive", "static-fallback"):
            for name in est:
                sel = [r for r in rows if r["density"] == dens and r["mode"] == mode and r["model"] == name]
                lines.append(f"{dens:>8.2f} {mode:<16}{name:<12}{np.mean([r['f1'] for r in sel])*100:>7.2f}%"
                             f"{np.mean([r['prec'] for r in sel])*100:>7.2f}%{np.mean([r['rec'] for r in sel])*100:>7.2f}%")
    open(os.path.join(ROOT, "results", "prevalence_sweep.txt"), "w").write("\n".join(lines))
    json.dump(rows, open(os.path.join(ROOT, "results", "prevalence_sweep.json"), "w"), indent=1)
    print("\n".join(lines))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--densities", default="0.01,0.05,0.10,0.20")
    ap.add_argument("--attack-seeds", default="42,43,44")
    ap.add_argument("--pilot", action="store_true", help="time one evaluation and exit")
    x = ap.parse_args()
    main([float(v) for v in x.densities.split(",")], [int(v) for v in x.attack_seeds.split(",")], x.pilot)
