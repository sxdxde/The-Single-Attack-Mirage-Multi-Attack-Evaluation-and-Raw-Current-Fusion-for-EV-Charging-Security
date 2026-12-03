"""
Matched-scale replication (paper Table VI) for a seed-pinned NARX / Fusion-NARX / Fusion-FNN triplet
─────────────────────────────────────────────────────────────────
Same protocol as eval_paper_full_comparison.py: caltech, 169-session subset (paperwindow data),
proportional single-halt attack (inject_single_halt_attack_proportional, seed = attack seed),
two detectors (the base paper's IQR rule, reimplemented; and the two-stage IF-CUSUM detector),
one FIXED trained model per row, only the attack position varies. This module only generalises the
loader so the estimator (kind, checkpoint suffix) is a parameter.

Attack seeds are 42..71 (BASE_SEED + i), identical to Table VI, so estimators are paired.

    python -m src.eval.eval_matched_scale --suffix _matched_seed42 --seeds 42,43    # smoke test
    python -m src.eval.eval_matched_scale --suffix _matched_seed42                  # all 30 seeds
    python -m src.eval.eval_matched_scale --suffix _paperwindow --kinds narx,fusion_narx  # original unseeded models
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # frozen copy sits one level deeper
sys.path.insert(0, ROOT)

from src.data.dataset import (
    prepare_features, build_narx_windows_per_session, build_fusion_windows_per_session,
    RAW_DETECT_SUMMARY_COLS,
)
from src.models.narx import NARXNet
from src.models.fnn import FNNNet
from src.models.fusion_narx import FusionNARXNet
from src.models.fusion_fnn import FusionFNNNet
from src.eval.frozen_v1.eval_fusion_narx import get_eoe_fusion, eval_pipeline
from src.eval.frozen_v1.eval_paper_replication import iqr_evaluate
from src.eval.frozen_v1.detector_pipeline import get_eoe
from src.eval.frozen_v1.evaluate import inject_single_halt_attack_proportional

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results")
MX, MY, MX_RAW = 2, 2, 2
MAX_TRAIN_SESSIONS, MAX_ESTIM_SESSIONS, Y_CLIP = 10000, 5000, 1.0
BASE_SEED = 42
EXPECTED_PARAMS = {"narx": 181, "fnn": 161, "fusion_narx": 221, "fusion_fnn": 201}

_attack = lambda y, s: inject_single_halt_attack_proportional(y, seed=s)


def load_data():
    d_tr = pd.read_csv(os.path.join(PROC_DIR, "acn_train_clean_paperwindow.csv"))
    d_es = pd.read_csv(os.path.join(PROC_DIR, "acn_estim_clean_paperwindow.csv"))
    for d in (d_tr, d_es):
        d["connectionTime"] = pd.to_datetime(d["connectionTime"], utc=True)
    X_tr, y_tr, s_tr, r_tr = prepare_features(d_tr)
    X_es, y_es, s_es, r_es = prepare_features(d_es)
    return dict(X_tr=X_tr, y_tr=np.clip(y_tr, 0, Y_CLIP), s_tr=s_tr, r_tr=r_tr,
                X_es=X_es, y_es=np.clip(y_es, 0, Y_CLIP), s_es=s_es, r_es=r_es, n_rows_es=len(d_es))


def load_estimator(kind, suffix, D):
    """Return dict(y_tr_true, y_tr_pred, eoe_tr, y_es_true, y_es_pred, r_tr_w, r_es_w, n_params)."""
    my = 2 if kind in ("narx", "fusion_narx") else 0  # fnn / fusion_fnn: memoryless
    name = {"narx": ("narx", "scalers"), "fnn": ("fnn", "fnn_scalers"), "fusion_narx": ("fusion_narx", "fusion_narx_scalers"),
            "fusion_fnn": ("fusion_fnn", "fusion_fnn_scalers")}[kind]
    with open(os.path.join(CKPT_DIR, f"{name[1]}{suffix}.pkl"), "rb") as f:
        sc = pickle.load(f)
    Xtr = sc["X"].transform(D["X_tr"]).astype(np.float32)
    ytr = sc["y"].transform(D["y_tr"].reshape(-1, 1)).flatten().astype(np.float32)
    Xes = sc["X"].transform(D["X_es"]).astype(np.float32)
    yes = sc["y"].transform(D["y_es"].reshape(-1, 1)).flatten().astype(np.float32)
    ck = os.path.join(CKPT_DIR, f"{name[0]}_best{suffix}.pt")
    # detector-side raw windows (unused because use_raw_telemetry=False, but required positionally)
    _, _, r_tr_w, _, _ = build_narx_windows_per_session(Xtr, ytr, D["s_tr"], mx=MX, my=my,
                                                        max_sessions=MAX_TRAIN_SESSIONS, raw_detect=D["r_tr"])
    _, _, r_es_w, _, _ = build_narx_windows_per_session(Xes, yes, D["s_es"], mx=MX, my=my,
                                                        max_sessions=MAX_ESTIM_SESSIONS, raw_detect=D["r_es"])
    if kind in ("narx", "fnn"):
        Xa_tr, ytw, _, _, _ = build_narx_windows_per_session(Xtr, ytr, D["s_tr"], mx=MX, my=my,
                                                             max_sessions=MAX_TRAIN_SESSIONS, raw_detect=D["r_tr"])
        Xa_es, yew, _, _, _ = build_narx_windows_per_session(Xes, yes, D["s_es"], mx=MX, my=my,
                                                             max_sessions=MAX_ESTIM_SESSIONS, raw_detect=D["r_es"])
        m = (NARXNet if kind == "narx" else FNNNet)(Xa_tr.shape[1], 10)
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        ytt, ytp, etr = get_eoe(m, Xa_tr, ytw, sc["y"])
        yet, yep, _ = get_eoe(m, Xa_es, yew, sc["y"])
    else:
        rtr = sc["raw_summary"].transform(D["r_tr"][:, :len(RAW_DETECT_SUMMARY_COLS)]).astype(np.float32)
        res = sc["raw_summary"].transform(D["r_es"][:, :len(RAW_DETECT_SUMMARY_COLS)]).astype(np.float32)
        Xa_tr, Xb_tr, ytw, _, _ = build_fusion_windows_per_session(Xtr, ytr, D["s_tr"], rtr, mx=MX, my=my, mx_raw=MX_RAW,
                                                                   max_sessions=MAX_TRAIN_SESSIONS)
        Xa_es, Xb_es, yew, _, _ = build_fusion_windows_per_session(Xes, yes, D["s_es"], res, mx=MX, my=my, mx_raw=MX_RAW,
                                                                   max_sessions=MAX_ESTIM_SESSIONS)
        cls = FusionNARXNet if kind == "fusion_narx" else FusionFNNNet
        m = cls(Xa_tr.shape[1], Xb_tr.shape[1], 10, 4)
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        ytt, ytp, etr = get_eoe_fusion(m, Xa_tr, Xb_tr, ytw, sc["y"])
        yet, yep, _ = get_eoe_fusion(m, Xa_es, Xb_es, yew, sc["y"])
    return dict(y_tr_true=ytt, y_tr_pred=ytp, eoe_tr=etr, y_es_true=yet, y_es_pred=yep,
                r_tr_w=r_tr_w, r_es_w=r_es_w, n_params=sum(p.numel() for p in m.parameters()))


def run_seed(e, seed):
    b = iqr_evaluate(e["y_es_true"], e["y_es_pred"], seed=seed, attack_fn=_attack)
    r = eval_pipeline(e["y_tr_true"], e["y_tr_pred"], e["eoe_tr"], e["y_es_true"], e["y_es_pred"],
                      e["r_tr_w"], e["r_es_w"], seed=seed, attack_fn=_attack)
    return {"iqr": b, "ifcusum": r["combined"], "k": r["k"], "h": r["h"]}


def sanity(kind, e, D, res):
    n = len(e["y_es_true"])
    errs = []
    if not (np.isfinite(e["y_es_pred"]).all() and np.isfinite(e["eoe_tr"]).all()):
        errs.append("non-finite EoE")
    if e["n_params"] != EXPECTED_PARAMS[kind]:
        errs.append(f"param count {e['n_params']} != {EXPECTED_PARAMS[kind]}")
    for det in ("iqr", "ifcusum"):
        for m in ("f1", "prec", "rec", "acc"):
            v = 100 * res[det][m]
            if not (0.0 <= v <= 100.0):
                errs.append(f"{det}.{m}={v}")
    return n, errs


def main(suffix, kinds, seeds, tag):
    D = load_data()
    per, meta, ref_y = {}, {}, None
    for kind in kinds:
        e = load_estimator(kind, suffix, D)
        if ref_y is None:
            ref_y = e["y_es_true"]
        assert len(e["y_es_true"]) == len(ref_y) and np.allclose(e["y_es_true"], ref_y, atol=1e-6), \
            f"{kind}: estimation targets not aligned with the other estimators"
        per[kind] = {}
        for s in seeds:
            per[kind][s] = run_seed(e, s)
        n, errs = sanity(kind, e, D, per[kind][seeds[0]])
        meta[kind] = dict(n_eoe=n, params=e["n_params"], sanity_errors=errs,
                          h_train_fit_mean=float(np.mean([per[kind][s]["h"] for s in seeds])))
        print(f"[{kind}{suffix}] EoE length={n} (raw estimation rows={D['n_rows_es']}, after windowing), "
              f"params={e['n_params']}, sanity errors={errs or 'none'}", flush=True)
    out = {"suffix": suffix, "seeds": seeds, "meta": meta,
           "f1": {k: {str(s): {d: per[k][s][d]["f1"] for d in ("iqr", "ifcusum")} for s in seeds} for k in kinds},
           "full": {k: {str(s): {d: {m: float(per[k][s][d][m]) for m in ("acc", "prec", "rec", "f1", "tp", "fp", "fn", "tn")}
                                 for d in ("iqr", "ifcusum")} for s in seeds} for k in kinds}}
    path = os.path.join(OUT_DIR, f"matched_scale_{tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"[DONE] -> {path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_matched_seed42")
    ap.add_argument("--kinds", default="narx,fusion_narx,fusion_fnn")
    ap.add_argument("--seeds", default=",".join(str(BASE_SEED + i) for i in range(30)))
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    main(a.suffix, a.kinds.split(","), seeds, a.tag or (a.suffix.strip("_") + ("_smoke" if len(seeds) < 30 else "")))
