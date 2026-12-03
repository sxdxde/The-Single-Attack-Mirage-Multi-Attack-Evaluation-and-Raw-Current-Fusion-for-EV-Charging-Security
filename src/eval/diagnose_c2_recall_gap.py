"""
Diagnose the Full-Archive vs. Single-Site Recall Gap (Reviewer C2)
─────────────────────────────────────────────────────────────────
Round-2 review flagged that detection recall collapses from ~97-99% at
full-archive (3-site) scale to ~66-71% at single-site, full-history
(_caltechfull) scale, in the exact regime that produces this paper's
cleanest significance result (Fusion-NARX vs. NARX, p<0.0001 at
single-site scale). Before that result can be trusted as a real
architecture effect rather than an artifact of a regime where the
whole detector is already struggling, the paper needs to explain what
changed between scales.

Already ruled out by code inspection, not measurement: a generic
small-sample calibration artifact from eval_multiseed_fullscale.py's
session cap (max_train_sessions=10000, max_estim_sessions=5000) — both
scales use the IDENTICAL cap, and the full-archive scale does not show
degraded recall under it, so the cap itself cannot be the sole cause.

This script measures the two next candidate explanations directly,
for one representative seed (42) at each scale, using the EXACT same
attack injection and calibration logic eval_estimator_pipeline() uses
(compare_all_models.py): same ATTACK_FRACTION/SCALE_RANGE, same 15%
train-tail validation slice, same val attack seed (7) and test/estim
attack seed (EVAL_SEED=42).

  1. Attack SNR: is the injected attack's absolute magnitude
     (scale x baseline, where baseline = mean positive-charging value
     OF THAT SPECIFIC DATASET) small relative to the clean-data EoE
     noise floor at single-site scale, even though the noise floor
     itself is not obviously worse there?
  2. Threshold generalization: does tune_h's calibrated (k, h) --
     fit on the validation slice -- produce a similar validation-vs-test
     precision/recall gap at both scales, or does it generalize worse
     at single-site scale specifically?

Usage (run on the machine holding the processed CSVs and the seed-42
checkpoints already trained for both scales):
    python -m src.eval.diagnose_c2_recall_gap

Requires:
    data/processed/acn_train_clean.csv, acn_estim_clean.csv
    data/processed/acn_train_clean_caltechfull.csv, acn_estim_clean_caltechfull.csv
    checkpoints/narx_best_seed42.pt (full-archive)
    checkpoints/narx_best_caltechfull_seed42.pt (single-site full-history)
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.dataset import build_datasets
from src.models.narx import NARXNet
from src.eval.detector_pipeline import get_eoe, tune_h, single_step, metrics
from src.eval.evaluate import inject_fdi_attacks
from src.eval.compare_all_models import ATTACK_FRACTION, SCALE_RANGE, SEED as EVAL_SEED

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
MX, MY = 2, 2
SEED_TO_DIAGNOSE = 42


def _load(data_suffix):
    train_csv = os.path.join(PROC_DIR, f"acn_train_clean{data_suffix}.csv")
    estim_csv = os.path.join(PROC_DIR, f"acn_estim_clean{data_suffix}.csv")
    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)
    d = build_datasets(df_train, df_estim, mx=MX, my=MY, val_ratio=0.15, test_ratio=0.15,
                        batch_size=256, model_type="narx",
                        max_train_sessions=10000, max_estim_sessions=5000)
    return d["raw"], d["scalers"]["y"]


def _diagnose(data_suffix, label):
    print(f"\n{'=' * 78}\n  {label}  (data_suffix={data_suffix!r})\n{'=' * 78}")
    raw, scaler_y = _load(data_suffix)

    ckpt = os.path.join(CKPT_DIR, f"narx_best{data_suffix}_seed{SEED_TO_DIAGNOSE}.pt")
    if not os.path.exists(ckpt):
        print(f"[ERROR] Missing {ckpt} -- train seed {SEED_TO_DIAGNOSE} for this scale first.")
        return None

    model = NARXNet(raw["X_train_w"].shape[1], 10)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))

    X_tr, y_tr_w = raw["X_train_w"], raw["y_train_w"]
    X_es, y_es_w = raw["X_estim_w"], raw["y_estim_w"]
    y_tr_true, y_tr_pred, eoe_tr = get_eoe(model, X_tr, y_tr_w, scaler_y)
    y_es_true, y_es_pred, _ = get_eoe(model, X_es, y_es_w, scaler_y)

    pos_vals = y_es_true[y_es_true > 1e-6]
    baseline = float(np.mean(pos_vals))
    noise_floor_mean = float(np.mean(eoe_tr))
    noise_floor_std = float(np.std(eoe_tr))

    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=EVAL_SEED)
    eoe_att = np.abs(y_att - y_es_pred)
    attack_magnitude_mean = float(np.mean(np.abs(y_att[gt == 1] - y_es_true[gt == 1])))
    snr = attack_magnitude_mean / noise_floor_mean

    n_tr = len(eoe_tr)
    n_val = int(n_tr * 0.15)
    eoe_fit = eoe_tr[: n_tr - n_val]
    y_val_true = y_tr_true[n_tr - n_val:]
    y_val_pred = y_tr_pred[n_tr - n_val:]
    y_val_att, gt_val = inject_fdi_attacks(y_val_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=7)
    eoe_val_att = np.abs(y_val_att - y_val_pred)

    k, h = tune_h(eoe_fit, eoe_val_att, gt_val)
    val_pred = single_step(eoe_val_att, k, h)
    val_metrics = metrics(gt_val, val_pred)
    test_pred = single_step(eoe_att, k, h)
    test_metrics = metrics(gt, test_pred)

    n_val_attacked = int(gt_val.sum())
    n_test_attacked = int(gt.sum())

    print(f"  Estim-set positive-charging baseline (mean, kWh/timestamp): {baseline:.6f}")
    print(f"  Clean-data noise floor (mean |EoE|, train):                 {noise_floor_mean:.6e} "
          f"(std {noise_floor_std:.2e})")
    print(f"  Injected attack magnitude (mean |delta| on attacked samples): {attack_magnitude_mean:.6e}")
    print(f"  Attack SNR (attack magnitude / noise floor):                {snr:.3f}x")
    print()
    print(f"  Validation slice: {n_val:,} samples, {n_val_attacked:,} attacked "
          f"({100 * n_val_attacked / n_val:.2f}% prevalence)")
    print(f"  Test/estim slice: {len(gt):,} samples, {n_test_attacked:,} attacked "
          f"({100 * n_test_attacked / len(gt):.2f}% prevalence)")
    print(f"  Calibrated CUSUM (k, h): ({k:.6e}, {h:.6e})")
    print()
    print(f"  CUSUM-only, VALIDATION slice: prec={val_metrics['prec']:.4f}  rec={val_metrics['rec']:.4f}  "
          f"f1={val_metrics['f1']:.4f}")
    print(f"  CUSUM-only, TEST/ESTIM slice: prec={test_metrics['prec']:.4f}  rec={test_metrics['rec']:.4f}  "
          f"f1={test_metrics['f1']:.4f}")
    print(f"  Validation-to-test recall gap: {(val_metrics['rec'] - test_metrics['rec']) * 100:+.2f} pp"
          "  (large negative = threshold overfit to validation slice, doesn't generalize)")

    return dict(baseline=baseline, noise_floor_mean=noise_floor_mean, snr=snr,
                k=k, h=h, val_rec=val_metrics["rec"], test_rec=test_metrics["rec"])


def main():
    full = _diagnose("", "Full-archive (3-site) scale")
    single = _diagnose("_caltechfull", "Single-site, full-history scale")

    if full and single:
        print(f"\n{'=' * 78}\n  Side-by-side\n{'=' * 78}")
        print(f"  {'Quantity':<45}{'Full-archive':>16}{'Single-site':>16}")
        print(f"  {'Baseline (kWh/timestamp)':<45}{full['baseline']:>16.4f}{single['baseline']:>16.4f}")
        print(f"  {'Noise floor (mean |EoE|)':<45}{full['noise_floor_mean']:>16.2e}{single['noise_floor_mean']:>16.2e}")
        print(f"  {'Attack SNR (attack / noise floor)':<45}{full['snr']:>15.2f}x{single['snr']:>15.2f}x")
        print(f"  {'Calibrated h':<45}{full['h']:>16.4e}{single['h']:>16.4e}")
        print(f"  {'Val-set recall':<45}{full['val_rec']*100:>15.2f}%{single['val_rec']*100:>15.2f}%")
        print(f"  {'Test-set recall':<45}{full['test_rec']*100:>15.2f}%{single['test_rec']*100:>15.2f}%")
        print()
        print("  If single-site SNR << full-archive SNR: site-specific attack-magnitude")
        print("  effect (Caltech's own charging baseline differs from the 3-site mix).")
        print("  If single-site val-to-test recall gap >> full-archive's: threshold")
        print("  miscalibration/overfitting specific to this scale, not a generic")
        print("  small-sample artifact (already ruled out at the session-cap level).")


if __name__ == "__main__":
    main()
