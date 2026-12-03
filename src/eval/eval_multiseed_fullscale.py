"""
Multi-Seed Training-Noise Sweep — NARX vs Fusion-NARX vs FNN, full-archive scale
─────────────────────────────────────────────────────────────────
Addresses reviewer concerns raised on the TVT draft. Round 1 (M1): the
headline Fusion-NARX vs. plain NARX F1 gap (96.14% -> 96.92%, Table II) is
close enough to the run-to-run noise this pipeline exhibits that a SINGLE
training run per model cannot tell "real architecture difference" apart
from ordinary training-seed stochasticity (weight initialization; see
train.py's --seed flag docstring — DataLoader shuffling and the session
subsample are already deterministic, so weight init is the only free
source of run-to-run variance this experiment controls). The n=10 sweep
run in round 1 gave a paired t-test p=0.051 and Wilcoxon p=0.106 — neither
clears alpha=0.05, so the honest reading is a NULL result, not a
"marginal" one. Round 2 extends this:

  1. Bumps the default seed count to N=30 to properly power the test
     (an underpowered n=10 test with effect size smaller than its own std
     cannot distinguish a real small effect from no effect at all).
  2. Adds FNN to the sweep (a reviewer-flagged gap: FNN's single-run F1
     already sits above Fusion-NARX's, and Fusion-NARX vs. NARX itself
     doesn't clear significance at n=10, so FNN needs the same treatment
     before any bucket-(ii) ranking claim is defensible).
  3. Reports the clean-data noise-floor mean (Fig. 5's 32.3% reduction
     claim) per seed for NARX and Fusion-NARX, since that claim was
     previously anchored on a single run despite sitting next to a
     multi-seeded F1 result — an inconsistent evidentiary standard within
     the same paper.

This script holds the data and the attack instance (EVAL_SEED, the same
10%-density burst attack and seed used everywhere else for this project's
headline Table II numbers) exactly fixed, and varies ONLY the training
seed used for each estimator's own weight initialization — one triple
(NARX, Fusion-NARX, FNN) per training seed, all three seeing identical
data/attacks for that seed. Reports mean +/- std, median, and a paired
significance test (paired t-test and Wilcoxon signed-rank) on the
NARX-vs-Fusion-NARX F1 arrays specifically (the comparison Table III in
the paper is built from); FNN's numbers are reported alongside for the
same bucket-(ii) ranking question but are not paired against NARX here
(add a second paired test if FNN's own ranking needs formal significance,
not just descriptive comparison).

Requires the seed checkpoints to already exist — run the training loop
first, e.g. for seeds 42..71 (n=30):
    for s in $(seq 42 71); do
      python -m src.train.train             --seed $s --ckpt-suffix _seed$s
      python -m src.train.train_fusion_narx  --seed $s --ckpt-suffix _seed$s
      python -m src.train.train_fnn          --seed $s --ckpt-suffix _seed$s
    done

Usage:
    python -m src.eval.eval_multiseed_fullscale
    python -m src.eval.eval_multiseed_fullscale --seeds 42,43,...,71

Output:
    results/multiseed_fullscale_metrics.txt
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.dataset import (
    build_datasets, prepare_features, build_fusion_windows_per_session,
    build_narx_windows_per_session, RAW_DETECT_SUMMARY_COLS,
)
from src.models.narx import NARXNet
from src.models.fusion_narx import FusionNARXNet
from src.models.fnn import FNNNet
from src.models.fusion_fnn import FusionFNNNet
from sklearn.metrics import roc_auc_score

from src.eval.compare_all_models import eval_estimator_pipeline, ATTACK_FRACTION, SCALE_RANGE
from src.eval.eval_fusion_narx import get_eoe_fusion, eval_pipeline
from src.eval.detector_pipeline import get_eoe
from src.eval.evaluate import inject_fdi_attacks

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

MX, MY, MX_RAW = 2, 2, 2
EVAL_SEED = 42                      # fixed attack-injection seed (matches Table II)
DEFAULT_SEEDS = list(range(42, 72))  # 30 training seeds by default (power upgrade)


def _require(path, hint):
    if not os.path.exists(path):
        print(f"[ERROR] Missing {path}\n        {hint}")
        sys.exit(1)


def _load_narx_raw(df_train, df_estim):
    """MinMaxScaler + the session subsample are both deterministic given the
    same input data, so this is identical across every training seed —
    loaded ONCE and every seed's NARX checkpoint is scored against it."""
    dn = build_datasets(df_train, df_estim, mx=MX, my=MY, val_ratio=0.15, test_ratio=0.15,
                         batch_size=256, model_type="narx",
                         max_train_sessions=10000, max_estim_sessions=5000)
    return dn["raw"], dn["scalers"]["y"]


def _load_fnn_raw(df_train, df_estim):
    """Same determinism argument as _load_narx_raw. FNN uses my=0 (no
    endogenous feedback), matching train_fnn.py's own build_datasets call."""
    dfn = build_datasets(df_train, df_estim, mx=MX, my=0, val_ratio=0.15, test_ratio=0.15,
                          batch_size=256, model_type="fnn",
                          max_train_sessions=10000, max_estim_sessions=5000)
    return dfn["raw"], dfn["scalers"]["y"]


def _load_fusion_raw(df_train, df_estim):
    """Same determinism argument as _load_narx_raw, replicating
    train_fusion_narx.py's own feature/scaling/windowing pipeline exactly
    so every seed's Fusion-NARX checkpoint sees the same inputs."""
    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)
    y_tr_raw = np.clip(y_tr_raw, 0.0, 1.0)
    y_es_raw = np.clip(y_es_raw, 0.0, 1.0)

    r_tr_summary = r_tr_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    r_es_summary = r_es_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    scaler_X, scaler_y, scaler_raw = MinMaxScaler(), MinMaxScaler(), MinMaxScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr_raw).astype(np.float32)
    y_tr_sc = scaler_y.fit_transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_tr_sc = scaler_raw.fit_transform(r_tr_summary).astype(np.float32)
    X_es_sc = scaler_X.transform(X_es_raw).astype(np.float32)
    y_es_sc = scaler_y.transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_es_sc = scaler_raw.transform(r_es_summary).astype(np.float32)

    Xa_tr, Xb_tr, y_tr_w, _, _ = build_fusion_windows_per_session(
        X_tr_sc, y_tr_sc, s_tr, r_tr_sc, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=10000)
    Xa_es, Xb_es, y_es_w, _, _ = build_fusion_windows_per_session(
        X_es_sc, y_es_sc, s_es, r_es_sc, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=5000)
    _, _, r_tr_w, _, _ = build_narx_windows_per_session(
        X_tr_sc, y_tr_sc, s_tr, mx=MX, my=MY, max_sessions=10000, raw_detect=r_tr_raw)
    _, _, r_es_w, _, _ = build_narx_windows_per_session(
        X_es_sc, y_es_sc, s_es, mx=MX, my=MY, max_sessions=5000, raw_detect=r_es_raw)

    return dict(Xa_tr=Xa_tr, Xb_tr=Xb_tr, y_tr_w=y_tr_w, Xa_es=Xa_es, Xb_es=Xb_es, y_es_w=y_es_w,
                r_tr_w=r_tr_w, r_es_w=r_es_w, scaler_y=scaler_y)


def _load_fusion_fnn_raw(df_train, df_estim):
    """Section V-E.7 follow-up: identical to _load_fusion_raw except
    Modality A uses my=0 (FNN's memoryless window) instead of my=2
    (NARX's window) — build_fusion_windows_per_session already supports
    my=0 generically (see dataset.py), so this is the only change needed."""
    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)
    y_tr_raw = np.clip(y_tr_raw, 0.0, 1.0)
    y_es_raw = np.clip(y_es_raw, 0.0, 1.0)

    r_tr_summary = r_tr_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    r_es_summary = r_es_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    scaler_X, scaler_y, scaler_raw = MinMaxScaler(), MinMaxScaler(), MinMaxScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr_raw).astype(np.float32)
    y_tr_sc = scaler_y.fit_transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_tr_sc = scaler_raw.fit_transform(r_tr_summary).astype(np.float32)
    X_es_sc = scaler_X.transform(X_es_raw).astype(np.float32)
    y_es_sc = scaler_y.transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_es_sc = scaler_raw.transform(r_es_summary).astype(np.float32)

    Xa_tr, Xb_tr, y_tr_w, _, _ = build_fusion_windows_per_session(
        X_tr_sc, y_tr_sc, s_tr, r_tr_sc, mx=MX, my=0, mx_raw=MX_RAW, max_sessions=10000)
    Xa_es, Xb_es, y_es_w, _, _ = build_fusion_windows_per_session(
        X_es_sc, y_es_sc, s_es, r_es_sc, mx=MX, my=0, mx_raw=MX_RAW, max_sessions=5000)
    _, _, r_tr_w, _, _ = build_narx_windows_per_session(
        X_tr_sc, y_tr_sc, s_tr, mx=MX, my=0, max_sessions=10000, raw_detect=r_tr_raw)
    _, _, r_es_w, _, _ = build_narx_windows_per_session(
        X_es_sc, y_es_sc, s_es, mx=MX, my=0, max_sessions=5000, raw_detect=r_es_raw)

    return dict(Xa_tr=Xa_tr, Xb_tr=Xb_tr, y_tr_w=y_tr_w, Xa_es=Xa_es, Xb_es=Xb_es, y_es_w=y_es_w,
                r_tr_w=r_tr_w, r_es_w=r_es_w, scaler_y=scaler_y)


def _raw_separation_auc(model_forward_eoe, raw, scaler_y):
    """Reviewer C6: threshold-independent separability between attacked and
    clean EoE, via ROC-AUC treating |EoE| as a continuous anomaly score and
    the ground-truth attack label as the target. Unlike F1, this number does
    not depend on where the calibrated CUSUM threshold happens to sit, so it
    directly answers whether a significant F1 gap reflects a genuine
    estimation-quality difference or a threshold-placement artifact specific
    to the regime diagnosed in Section V-E-3 (single-site scale's broken
    validation-to-test threshold generalization)."""
    y_es_true, y_es_pred, _ = model_forward_eoe(raw["X_estim_w"], raw["y_estim_w"])
    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=EVAL_SEED)
    eoe_att = np.abs(y_att - y_es_pred)
    return float(roc_auc_score(gt, eoe_att))


def _eval_narx_seed(seed, raw, scaler_y, ckpt_suffix):
    ckpt = os.path.join(CKPT_DIR, f"narx_best{ckpt_suffix}.pt")
    _require(ckpt, f"Run: python -m src.train.train --seed {seed} --ckpt-suffix {ckpt_suffix}")
    model = NARXNet(raw["X_train_w"].shape[1], 10)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m, _, _ = eval_estimator_pipeline(model, raw, scaler_y, seed=EVAL_SEED)
    _, _, eoe_tr = get_eoe(model, raw["X_train_w"], raw["y_train_w"], scaler_y)
    m["noise_floor_mean"] = float(np.mean(eoe_tr))
    m["auc"] = _raw_separation_auc(
        lambda X, y: get_eoe(model, X, y, scaler_y), raw, scaler_y)
    return m


def _eval_fnn_seed(seed, raw, scaler_y, ckpt_suffix):
    ckpt = os.path.join(CKPT_DIR, f"fnn_best{ckpt_suffix}.pt")
    _require(ckpt, f"Run: python -m src.train.train_fnn --seed {seed} --ckpt-suffix {ckpt_suffix}")
    model = FNNNet(raw["X_train_w"].shape[1], 10)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m, _, _ = eval_estimator_pipeline(model, raw, scaler_y, seed=EVAL_SEED)
    m["auc"] = _raw_separation_auc(
        lambda X, y: get_eoe(model, X, y, scaler_y), raw, scaler_y)
    return m


def _eval_fusion_seed(seed, fd, ckpt_suffix):
    ckpt = os.path.join(CKPT_DIR, f"fusion_narx_best{ckpt_suffix}.pt")
    _require(ckpt, f"Run: python -m src.train.train_fusion_narx --seed {seed} --ckpt-suffix {ckpt_suffix}")
    model = FusionNARXNet(fd["Xa_tr"].shape[1], fd["Xb_tr"].shape[1], 10, 4)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    y_tr_true, y_tr_pred, eoe_tr = get_eoe_fusion(model, fd["Xa_tr"], fd["Xb_tr"], fd["y_tr_w"], fd["scaler_y"])
    y_es_true, y_es_pred, _ = get_eoe_fusion(model, fd["Xa_es"], fd["Xb_es"], fd["y_es_w"], fd["scaler_y"])
    r = eval_pipeline(y_tr_true, y_tr_pred, eoe_tr, y_es_true, y_es_pred,
                       fd["r_tr_w"], fd["r_es_w"], seed=EVAL_SEED)
    m = r["combined"]
    m["noise_floor_mean"] = float(np.mean(eoe_tr))
    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=EVAL_SEED)
    eoe_att = np.abs(y_att - y_es_pred)
    m["auc"] = float(roc_auc_score(gt, eoe_att))
    return m


def _eval_fusion_fnn_seed(seed, fd, ckpt_suffix):
    ckpt = os.path.join(CKPT_DIR, f"fusion_fnn_best{ckpt_suffix}.pt")
    _require(ckpt, f"Run: python -m src.train.train_fusion_fnn --seed {seed} --ckpt-suffix {ckpt_suffix}")
    model = FusionFNNNet(fd["Xa_tr"].shape[1], fd["Xb_tr"].shape[1], 10, 4)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    y_tr_true, y_tr_pred, eoe_tr = get_eoe_fusion(model, fd["Xa_tr"], fd["Xb_tr"], fd["y_tr_w"], fd["scaler_y"])
    y_es_true, y_es_pred, _ = get_eoe_fusion(model, fd["Xa_es"], fd["Xb_es"], fd["y_es_w"], fd["scaler_y"])
    r = eval_pipeline(y_tr_true, y_tr_pred, eoe_tr, y_es_true, y_es_pred,
                       fd["r_tr_w"], fd["r_es_w"], seed=EVAL_SEED)
    m = r["combined"]
    m["noise_floor_mean"] = float(np.mean(eoe_tr))
    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=EVAL_SEED)
    eoe_att = np.abs(y_att - y_es_pred)
    m["auc"] = float(roc_auc_score(gt, eoe_att))
    return m


def main(seeds, data_suffix="", include_fusion_fnn=False):
    train_csv = os.path.join(PROC_DIR, f"acn_train_clean{data_suffix}.csv")
    estim_csv = os.path.join(PROC_DIR, f"acn_estim_clean{data_suffix}.csv")
    _require(train_csv, "Run src/data/preprocess_static.py first "
             f"(with PREPROCESS_SITE=caltech set, if data_suffix={data_suffix!r} is expected to exist).")

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    print(f"[INFO] Sweeping {len(seeds)} training seeds: {seeds}")
    print(f"[INFO] Data suffix: {data_suffix!r} ({'main 3-site archive' if not data_suffix else 'subset'})")
    print(f"[INFO] Attack-injection seed held fixed at {EVAL_SEED} across all training seeds "
          f"(paired comparison: identical attacked samples for every model).")

    narx_raw, narx_sy = _load_narx_raw(df_train, df_estim)
    fnn_raw, fnn_sy = _load_fnn_raw(df_train, df_estim)
    fusion_data = _load_fusion_raw(df_train, df_estim)
    fusion_fnn_data = _load_fusion_fnn_raw(df_train, df_estim) if include_fusion_fnn else None

    per_seed = {}
    for seed in seeds:
        print(f"[INFO] Evaluating seed {seed}...")
        ckpt_suffix = f"{data_suffix}_seed{seed}"
        per_seed[seed] = {
            "NARX": _eval_narx_seed(seed, narx_raw, narx_sy, ckpt_suffix),
            "Fusion-NARX": _eval_fusion_seed(seed, fusion_data, ckpt_suffix),
            "FNN": _eval_fnn_seed(seed, fnn_raw, fnn_sy, ckpt_suffix),
        }
        if include_fusion_fnn:
            per_seed[seed]["Fusion-FNN"] = _eval_fusion_fnn_seed(seed, fusion_fnn_data, ckpt_suffix)

    model_names = ["NARX", "Fusion-NARX", "FNN"] + (["Fusion-FNN"] if include_fusion_fnn else [])
    agg = {}
    per_model_f1 = {}
    per_model_noise = {}
    per_model_auc = {}
    for name in model_names:
        accs = [per_seed[s][name]["acc"] for s in seeds]
        precs = [per_seed[s][name]["prec"] for s in seeds]
        recs = [per_seed[s][name]["rec"] for s in seeds]
        f1s = [per_seed[s][name]["f1"] for s in seeds]
        per_model_f1[name] = f1s
        agg[name] = {
            "acc_mean": np.mean(accs), "acc_std": np.std(accs),
            "prec_mean": np.mean(precs), "prec_std": np.std(precs),
            "rec_mean": np.mean(recs), "rec_std": np.std(recs),
            "f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
            "f1_median": np.median(f1s),
        }
        if "noise_floor_mean" in per_seed[seeds[0]][name]:
            nf = [per_seed[s][name]["noise_floor_mean"] for s in seeds]
            per_model_noise[name] = nf
            agg[name]["noise_mean"] = np.mean(nf)
            agg[name]["noise_std"] = np.std(nf)
        if "auc" in per_seed[seeds[0]][name]:
            aucs = [per_seed[s][name]["auc"] for s in seeds]
            per_model_auc[name] = aucs
            agg[name]["auc_mean"] = np.mean(aucs)
            agg[name]["auc_std"] = np.std(aucs)

    f1_narx = np.array(per_model_f1["NARX"])
    f1_fusion = np.array(per_model_f1["Fusion-NARX"])
    f1_fnn = np.array(per_model_f1["FNN"])
    diff = f1_fusion - f1_narx
    t_stat, t_p = stats.ttest_rel(f1_fusion, f1_narx)
    try:
        w_stat, w_p = stats.wilcoxon(f1_fusion, f1_narx)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")  # all-zero-diff edge case

    def _paired(a, b):
        d = a - b
        t_, pt_ = stats.ttest_rel(a, b)
        try:
            w_, pw_ = stats.wilcoxon(a, b)
        except ValueError:
            w_, pw_ = float("nan"), float("nan")
        return dict(diff=d, t=t_, p_t=pt_, w=w_, p_w=pw_)

    fn_vs_fusion = _paired(f1_fnn, f1_fusion)
    fn_vs_narx = _paired(f1_fnn, f1_narx)

    # Fusion-FNN (Section V-E.7 follow-up): does the same raw-telemetry
    # channel that helps NARX also help FNN, i.e. does the mechanism
    # transfer across the bracket boundary? Primary test is Fusion-FNN vs.
    # FNN; Fusion-FNN vs. Fusion-NARX asks whether bracket-M fusion beats
    # bracket-T fusion outright.
    fusion_fnn_result = None
    if "Fusion-FNN" in per_model_f1:
        f1_fusion_fnn = np.array(per_model_f1["Fusion-FNN"])
        fusion_fnn_vs_fnn = _paired(f1_fusion_fnn, f1_fnn)
        fusion_fnn_vs_fusion_narx = _paired(f1_fusion_fnn, f1_fusion)
        fusion_fnn_vs_narx = _paired(f1_fusion_fnn, f1_narx)
        fnn_worst = f1_fnn.min()
        frac_fusion_fnn_below_fnn_worst = float((f1_fusion_fnn < fnn_worst).mean())
        std_ratio_fusion_fnn_over_fnn = f1_fusion_fnn.std(ddof=1) / f1_fnn.std(ddof=1)
        auc_fusion_fnn_vs_fnn = None
        if "Fusion-FNN" in per_model_auc and "FNN" in per_model_auc:
            auc_fusion_fnn_vs_fnn = _paired(np.array(per_model_auc["Fusion-FNN"]), np.array(per_model_auc["FNN"]))
        fusion_fnn_result = dict(
            f1_fusion_fnn=f1_fusion_fnn, vs_fnn=fusion_fnn_vs_fnn, vs_fusion_narx=fusion_fnn_vs_fusion_narx,
            vs_narx=fusion_fnn_vs_narx, fnn_worst=fnn_worst,
            frac_below_fnn_worst=frac_fusion_fnn_below_fnn_worst,
            std_ratio_over_fnn=std_ratio_fusion_fnn_over_fnn, auc_vs_fnn=auc_fusion_fnn_vs_fnn)

        # Holm-Bonferroni across this scale's own Fusion-FNN test family
        # (kept separate from the six-test family above so the already-
        # reported Tables III/IV numbers never change when this flag is on).
        ff_family = {
            "Fusion-FNN vs FNN, t-test": fusion_fnn_vs_fnn["p_t"],
            "Fusion-FNN vs FNN, Wilcoxon": fusion_fnn_vs_fnn["p_w"],
            "Fusion-FNN vs Fusion-NARX, t-test": fusion_fnn_vs_fusion_narx["p_t"],
            "Fusion-FNN vs Fusion-NARX, Wilcoxon": fusion_fnn_vs_fusion_narx["p_w"],
            "Fusion-FNN vs NARX, t-test": fusion_fnn_vs_narx["p_t"],
            "Fusion-FNN vs NARX, Wilcoxon": fusion_fnn_vs_narx["p_w"],
        }
        if auc_fusion_fnn_vs_fnn is not None:
            ff_family["Fusion-FNN vs FNN, AUC t-test"] = auc_fusion_fnn_vs_fnn["p_t"]
            ff_family["Fusion-FNN vs FNN, AUC Wilcoxon"] = auc_fusion_fnn_vs_fnn["p_w"]
        ff_holm_items = sorted(ff_family.items(), key=lambda kv: kv[1])
        ff_m = len(ff_holm_items)
        ff_holm_adj = {}
        prev = 0.0
        for i, (name, p) in enumerate(ff_holm_items):
            adj = min(1.0, max(prev, p * (ff_m - i)))
            ff_holm_adj[name] = adj
            prev = adj
        fusion_fnn_result["holm_items"] = ff_holm_items
        fusion_fnn_result["holm_adj"] = ff_holm_adj

    # Reviewer C6: is Fusion-NARX's F1 gain over NARX a genuine estimation-
    # quality difference, or a threshold-placement artifact of the specific
    # regime where the calibrated CUSUM threshold is diagnosed (Section
    # V-E-3) as generalizing poorly? ROC-AUC on |EoE| as a continuous score
    # is threshold-independent by construction, so a significant AUC gap in
    # the same direction as the F1 gap rules the artifact explanation out.
    auc_result = None
    if "NARX" in per_model_auc and "Fusion-NARX" in per_model_auc:
        auc_narx = np.array(per_model_auc["NARX"])
        auc_fusion = np.array(per_model_auc["Fusion-NARX"])
        auc_result = _paired(auc_fusion, auc_narx)

    # Reviewer C1: family-wise correction across the six pairwise tests this
    # scale contributes to the paper's full test family (three model pairs x
    # two tests each). Combine with the OTHER scale's six p-values by hand
    # (or via a follow-up script) to run the correction across all twelve.
    family = {
        "Fusion-NARX vs NARX, t-test": t_p,
        "Fusion-NARX vs NARX, Wilcoxon": w_p,
        "FNN vs Fusion-NARX, t-test": fn_vs_fusion["p_t"],
        "FNN vs Fusion-NARX, Wilcoxon": fn_vs_fusion["p_w"],
        "FNN vs NARX, t-test": fn_vs_narx["p_t"],
        "FNN vs NARX, Wilcoxon": fn_vs_narx["p_w"],
    }
    holm_items = sorted(family.items(), key=lambda kv: kv[1])
    m_tests = len(holm_items)
    holm_adj = {}
    prev_adj = 0.0
    for i, (name, p) in enumerate(holm_items):
        adj = min(1.0, max(prev_adj, p * (m_tests - i)))
        holm_adj[name] = adj
        prev_adj = adj

    # Reviewer C4: tail risk. What fraction of Fusion-NARX/FNN seeds land
    # below the WORST seed the more stable baseline (NARX) ever produced --
    # the operational question a practitioner training one instance faces.
    narx_worst = f1_narx.min()
    frac_fusion_below_narx_worst = float((f1_fusion < narx_worst).mean())
    frac_fnn_below_narx_worst = float((f1_fnn < narx_worst).mean())
    std_ratio_fusion_over_narx = f1_fusion.std(ddof=1) / f1_narx.std(ddof=1)

    if "NARX" in per_model_noise and "Fusion-NARX" in per_model_noise:
        noise_narx = np.array(per_model_noise["NARX"])
        noise_fusion = np.array(per_model_noise["Fusion-NARX"])
        noise_diff_pct = 100.0 * (noise_narx - noise_fusion) / noise_narx
        nt_stat, nt_p = stats.ttest_rel(noise_fusion, noise_narx)
        try:
            nw_stat, nw_p = stats.wilcoxon(noise_fusion, noise_narx)
        except ValueError:
            nw_stat, nw_p = float("nan"), float("nan")
    else:
        noise_diff_pct, nt_stat, nt_p, nw_stat, nw_p = None, None, None, None, None

    scale_label = "full-archive (3-site) scale" if not data_suffix else f"single-site subset ({data_suffix})"
    title_models = " vs ".join(model_names)
    lines = [
        "=" * 100,
        f"  Multi-Seed Training-Noise Sweep -- {title_models}, {scale_label}, "
        f"{len(seeds)} training seeds",
        "=" * 100,
        "",
        f"  {'Model':<20}{'Accuracy':>16}{'Precision':>16}{'Recall':>16}{'F1 (mean+/-std)':>18}{'F1 (median)':>14}",
        "-" * 100,
    ]
    for name in model_names:
        a = agg[name]
        lines.append(
            f"  {name:<20}"
            f"{a['acc_mean']*100:>7.2f}+/-{a['acc_std']*100:<5.2f}%"
            f"{a['prec_mean']*100:>7.2f}+/-{a['prec_std']*100:<5.2f}%"
            f"{a['rec_mean']*100:>7.2f}+/-{a['rec_std']*100:<5.2f}%"
            f"{a['f1_mean']*100:>8.2f}+/-{a['f1_std']*100:<5.2f}%"
            f"{a['f1_median']*100:>12.2f}%"
        )

    lines += ["", "  Per-seed F1 breakdown (%):", "-" * 100]
    header = f"  {'Model':<20}" + "".join(f"{'seed'+str(s):>9}" for s in seeds)
    lines.append(header)
    for name in model_names:
        row = f"  {name:<20}" + "".join(f"{per_seed[s][name]['f1']*100:>8.2f}%" for s in seeds)
        lines.append(row)

    lines += [
        "",
        "  --- NARX vs Fusion-NARX: paired significance test (Table III of the paper) ---",
        "  Per-seed (Fusion-NARX - NARX) F1 difference (pp): "
        + ", ".join(f"{d*100:+.2f}" for d in diff),
        f"  Mean paired F1 difference: {np.mean(diff)*100:+.3f} pp  (std {np.std(diff)*100:.3f} pp)",
        f"  Paired t-test:        t={t_stat:.3f}  p={t_p:.4f}"
        + ("  (not significant)" if t_p >= 0.05 else "  (significant at alpha=0.05)"),
        f"  Wilcoxon signed-rank: W={w_stat:.3f}  p={w_p:.4f}"
        + ("  (not significant)" if w_p >= 0.05 else "  (significant at alpha=0.05)"),
        "",
        "  --- FNN vs Fusion-NARX: paired significance test ---",
        f"  Mean paired F1 difference: {np.mean(fn_vs_fusion['diff'])*100:+.3f} pp"
        f"  (std {np.std(fn_vs_fusion['diff'])*100:.3f} pp)",
        f"  Paired t-test:        t={fn_vs_fusion['t']:.3f}  p={fn_vs_fusion['p_t']:.4f}"
        + ("  (not significant)" if fn_vs_fusion["p_t"] >= 0.05 else "  (significant at alpha=0.05)"),
        f"  Wilcoxon signed-rank: W={fn_vs_fusion['w']:.3f}  p={fn_vs_fusion['p_w']:.4f}"
        + ("  (not significant)" if fn_vs_fusion["p_w"] >= 0.05 else "  (significant at alpha=0.05)"),
        "",
        "  --- FNN vs NARX: paired significance test (reviewer C5: closes the windowing",
        "      section's own opening claim with the same rigor applied to Fusion-NARX) ---",
        f"  Mean paired F1 difference: {np.mean(fn_vs_narx['diff'])*100:+.3f} pp"
        f"  (std {np.std(fn_vs_narx['diff'])*100:.3f} pp)",
        f"  Paired t-test:        t={fn_vs_narx['t']:.3f}  p={fn_vs_narx['p_t']:.4f}"
        + ("  (not significant)" if fn_vs_narx["p_t"] >= 0.05 else "  (significant at alpha=0.05)"),
        f"  Wilcoxon signed-rank: W={fn_vs_narx['w']:.3f}  p={fn_vs_narx['p_w']:.4f}"
        + ("  (not significant)" if fn_vs_narx["p_w"] >= 0.05 else "  (significant at alpha=0.05)"),
        "",
        "  --- Reviewer C1: Holm-Bonferroni correction across this scale's 6 pairwise tests ---",
        "  (Combine with the other scale's 6 raw p-values above for the full 12-test",
        "   family reported in the paper; this block corrects only within this run.)",
    ]
    for name, p in holm_items:
        sig = "significant" if holm_adj[name] < 0.05 else "not significant"
        lines.append(f"    {name:<32} raw p={p:.5f}  holm-adjusted p={holm_adj[name]:.5f}  ({sig})")

    lines += [
        "",
        "  --- Reviewer C4: tail risk (operational deployment framing) ---",
        f"  NARX's worst observed seed: {narx_worst*100:.2f}% F1",
        f"  Fraction of Fusion-NARX seeds below NARX's worst seed: "
        f"{frac_fusion_below_narx_worst*100:.1f}% ({int(frac_fusion_below_narx_worst*len(seeds))}/{len(seeds)})",
        f"  Fraction of FNN seeds below NARX's worst seed: "
        f"{frac_fnn_below_narx_worst*100:.1f}% ({int(frac_fnn_below_narx_worst*len(seeds))}/{len(seeds)})",
        f"  Fusion-NARX / NARX seed-to-seed F1 std ratio: {std_ratio_fusion_over_narx:.3f}x",
    ]

    if auc_result is not None:
        lines += [
            "",
            "  --- Reviewer C6: threshold-independent raw separation (ROC-AUC on |EoE|) ---",
            "  (Answers: is the F1 gap above a genuine estimation-quality difference,",
            "   or a threshold-placement artifact of Section V-E-3's diagnosed regime?)",
            f"  NARX AUC:        {agg['NARX']['auc_mean']:.6f} +/- {agg['NARX']['auc_std']:.6f}",
            f"  Fusion-NARX AUC: {agg['Fusion-NARX']['auc_mean']:.6f} +/- {agg['Fusion-NARX']['auc_std']:.6f}",
            f"  Mean paired AUC difference: {np.mean(auc_result['diff']):+.5f}"
            f"  (std {np.std(auc_result['diff']):.5f})",
            f"  Paired t-test:        t={auc_result['t']:.3f}  p={auc_result['p_t']:.5f}"
            + ("  (not significant)" if auc_result["p_t"] >= 0.05 else "  (significant at alpha=0.05)"),
            f"  Wilcoxon signed-rank: W={auc_result['w']:.3f}  p={auc_result['p_w']:.5f}"
            + ("  (not significant)" if auc_result["p_w"] >= 0.05 else "  (significant at alpha=0.05)"),
        ]

    if noise_diff_pct is not None:
        lines += [
            "",
            "  --- NARX vs Fusion-NARX: clean-data noise-floor mean (Fig. 5 claim, multi-seed check) ---",
            f"  NARX noise-floor mean:        {agg['NARX']['noise_mean']:.6e} +/- {agg['NARX']['noise_std']:.2e}",
            f"  Fusion-NARX noise-floor mean: {agg['Fusion-NARX']['noise_mean']:.6e} +/- {agg['Fusion-NARX']['noise_std']:.2e}",
            "  Per-seed relative noise-floor reduction (%): "
            + ", ".join(f"{d:+.1f}" for d in noise_diff_pct),
            f"  Mean relative reduction: {np.mean(noise_diff_pct):.1f}%  (std {np.std(noise_diff_pct):.1f} pp)",
            f"  Paired t-test:        t={nt_stat:.3f}  p={nt_p:.4f}"
            + ("  (not significant)" if nt_p >= 0.05 else "  (significant at alpha=0.05)"),
            f"  Wilcoxon signed-rank: W={nw_stat:.3f}  p={nw_p:.4f}"
            + ("  (not significant)" if nw_p >= 0.05 else "  (significant at alpha=0.05)"),
        ]

    if fusion_fnn_result is not None:
        r = fusion_fnn_result
        lines += [
            "",
            "  --- Fusion-FNN (Section V-E.7 follow-up): does the raw-telemetry channel",
            "      transfer across the bracket boundary onto FNN? ---",
            "  Per-seed Fusion-FNN F1 (%): "
            + ", ".join(f"{v*100:.2f}" for v in r["f1_fusion_fnn"]),
            "",
            "  Fusion-FNN vs FNN (PRIMARY TEST):",
            f"    Mean paired F1 difference: {np.mean(r['vs_fnn']['diff'])*100:+.3f} pp"
            f"  (std {np.std(r['vs_fnn']['diff'])*100:.3f} pp)",
            f"    Paired t-test:        t={r['vs_fnn']['t']:.3f}  p={r['vs_fnn']['p_t']:.5f}"
            + ("  (not significant)" if r["vs_fnn"]["p_t"] >= 0.05 else "  (significant at alpha=0.05)"),
            f"    Wilcoxon signed-rank: W={r['vs_fnn']['w']:.3f}  p={r['vs_fnn']['p_w']:.5f}"
            + ("  (not significant)" if r["vs_fnn"]["p_w"] >= 0.05 else "  (significant at alpha=0.05)"),
        ]
        if r["auc_vs_fnn"] is not None:
            lines += [
                f"    AUC paired t-test:    t={r['auc_vs_fnn']['t']:.3f}  p={r['auc_vs_fnn']['p_t']:.5f}"
                + ("  (not significant)" if r["auc_vs_fnn"]["p_t"] >= 0.05 else "  (significant)"),
                f"    AUC Wilcoxon:         W={r['auc_vs_fnn']['w']:.3f}  p={r['auc_vs_fnn']['p_w']:.5f}"
                + ("  (not significant)" if r["auc_vs_fnn"]["p_w"] >= 0.05 else "  (significant)"),
            ]
        lines += [
            "",
            "  Fusion-FNN vs Fusion-NARX (does bracket-M fusion beat bracket-T fusion?):",
            f"    Mean paired F1 difference: {np.mean(r['vs_fusion_narx']['diff'])*100:+.3f} pp",
            f"    Paired t-test: t={r['vs_fusion_narx']['t']:.3f}  p={r['vs_fusion_narx']['p_t']:.5f}"
            + ("  (not significant)" if r["vs_fusion_narx"]["p_t"] >= 0.05 else "  (significant)"),
            f"    Wilcoxon:      W={r['vs_fusion_narx']['w']:.3f}  p={r['vs_fusion_narx']['p_w']:.5f}"
            + ("  (not significant)" if r["vs_fusion_narx"]["p_w"] >= 0.05 else "  (significant)"),
            "",
            "  Fusion-FNN vs NARX (cross-bracket, for completeness):",
            f"    Mean paired F1 difference: {np.mean(r['vs_narx']['diff'])*100:+.3f} pp",
            f"    Paired t-test: t={r['vs_narx']['t']:.3f}  p={r['vs_narx']['p_t']:.5f}"
            + ("  (not significant)" if r["vs_narx"]["p_t"] >= 0.05 else "  (significant)"),
            f"    Wilcoxon:      W={r['vs_narx']['w']:.3f}  p={r['vs_narx']['p_w']:.5f}"
            + ("  (not significant)" if r["vs_narx"]["p_w"] >= 0.05 else "  (significant)"),
            "",
            "  Tail risk (vs FNN's own worst seed, the relevant bracket-M baseline):",
            f"    FNN's worst observed seed: {r['fnn_worst']*100:.2f}% F1",
            f"    Fraction of Fusion-FNN seeds below it: {r['frac_below_fnn_worst']*100:.1f}%"
            f" ({int(r['frac_below_fnn_worst']*len(seeds))}/{len(seeds)})",
            f"    Fusion-FNN / FNN seed-to-seed F1 std ratio: {r['std_ratio_over_fnn']:.3f}x",
            "",
            "  Holm-Bonferroni across Fusion-FNN's own test family"
            f" ({'8' if r['auc_vs_fnn'] is not None else '6'} tests, this scale only):",
        ]
        for name, p in r["holm_items"]:
            sig = "significant" if r["holm_adj"][name] < 0.05 else "not significant"
            lines.append(f"    {name:<34} raw p={p:.5f}  holm-adjusted p={r['holm_adj'][name]:.5f}  ({sig})")

    lines += ["", "=" * 100]

    print("\n".join(lines))
    report_path = os.path.join(OUT_DIR, f"multiseed_fullscale_metrics{data_suffix}.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n[DONE] Report -> {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated list of training seeds to evaluate "
                             "(default: 42..71, 30 seeds). Each must already be trained via "
                             "`src.train.train --seed N --ckpt-suffix <data-suffix>_seedN`, "
                             "`src.train.train_fusion_narx --seed N --ckpt-suffix <data-suffix>_seedN`, and "
                             "`src.train.train_fnn --seed N --ckpt-suffix <data-suffix>_seedN`.")
    parser.add_argument("--data-suffix", type=str, default="",
                        help="Read acn_train_clean<suffix>.csv/acn_estim_clean<suffix>.csv instead of "
                             "the main 3-site archive (e.g. '_paperwindow' for the caltech-only single-"
                             "site subset, findings.md Section 15.7-15.8). Checkpoints are looked up as "
                             "<model>_best<suffix>_seed<N>.pt. Report is written to "
                             "results/multiseed_fullscale_metrics<suffix>.txt so it never overwrites the "
                             "main-archive report. Default '' reproduces existing behavior exactly.")
    parser.add_argument("--include-fusion-fnn", action="store_true",
                         help="Also evaluate Fusion-FNN (Section V-E.7 follow-up: the same "
                              "raw-telemetry channel fused onto FNN's memoryless window instead "
                              "of NARX's). Requires fusion_fnn_best<suffix>_seed<N>.pt checkpoints "
                              "trained via `src.train.train_fusion_fnn`. Off by default so the "
                              "existing three-model Tables III/IV numbers are never affected.")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else DEFAULT_SEEDS
    main(seeds, data_suffix=args.data_suffix, include_fusion_fnn=args.include_fusion_fnn)
