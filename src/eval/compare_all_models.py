"""
Full Baseline Comparison — NARX / BiLSTM / FNN / LSTM-Classifier / Naive
─────────────────────────────────────────────────────────────────
This restores the base paper's comparative structure (a trained
FNN and a supervised LSTM classifier baseline, not just a naive
mean predictor) alongside the two neural estimators this project
contributes on top of it.

  • NARX            + IF-CUSUM   (this project's primary estimator)
  • Attention-BiLSTM + IF-CUSUM  (this project's second estimator)
  • FNN             + IF-CUSUM   (base paper's traditional baseline —
                                   same estimator, no autoregressive memory)
  • LSTM Classifier  (direct)    (base paper's SOTA comparison —
                                   supervised, requires attack labels)
  • Naive mean       + IF-CUSUM  (sanity floor)

Usage:
    python -m src.eval.compare_all_models

Requires all five checkpoints to already exist:
    checkpoints/narx_best.pt, scalers.pkl
    checkpoints/bilstm_best.pt, bilstm_scalers.pkl
    checkpoints/fnn_best.pt, fnn_scalers.pkl
    checkpoints/lstm_classifier_best.pt, lstm_classifier_scalers.pkl

Output:
    results/full_comparison_metrics.txt
    results/full_comparison.png
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.dataset import build_datasets
from src.models.narx import NARXNet
from src.models.attention_bilstm import AttentionBiLSTM
from src.models.fnn import FNNNet
from src.models.lstm_classifier import LSTMClassifier
from src.eval.evaluate import inject_fdi_attacks
from src.eval.detector_pipeline import (
    get_eoe, two_stage, metrics, build_raw_telemetry_features, tune_h, single_step,
)

CKPT_DIR = os.path.join(ROOT, "checkpoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

ATTACK_FRACTION = 0.10
SCALE_RANGE = (1.0, 2.0)
SEED = 42

COLORS = {
    "NARX+IF-CUSUM": "#1565C0",
    "NARX+IF-CUSUM+RawTelemetry(OR)": "#0D47A1",
    "BiLSTM+IF-CUSUM": "#C62828",
    "BiLSTM+IF-CUSUM+RawTelemetry(OR)": "#8E0000",
    "RawTelemetry-Only": "#EF6C00",
    "FNN+IF-CUSUM": "#2E7D32",
    "LSTM-Classifier": "#6A1B9A",
    "Naive+IF-CUSUM": "#546E7A",
}


def _require(path, hint):
    if not os.path.exists(path):
        print(f"[ERROR] Missing {path}\n        {hint}")
        sys.exit(1)


def eval_estimator_pipeline(model, raw, scaler_y, seed=SEED, use_raw_telemetry=False):
    """Run an estimator through the standard two-stage IF+CUSUM pipeline
    and return (metrics_dict, eoe_attacked, gt) for ROC plotting.

    use_raw_telemetry: if True, augment the Isolation Forest's feature vector
    with raw-~4s-telemetry-derived detection features (findings.md Section 10)
    — an independent physics-based cross-check computed from a channel the
    attack never touches, on top of the existing EoE-based features. Requires
    raw["raw_detect_train_w"]/["raw_detect_estim_w"] to be non-zero, i.e. the
    processed CSVs must come from a preprocess_static.py run that includes the
    raw-telemetry columns.
    """
    X_tr, y_tr_w = raw["X_train_w"], raw["y_train_w"]
    X_es, y_es_w = raw["X_estim_w"], raw["y_estim_w"]

    y_tr_true, y_tr_pred, eoe_tr = get_eoe(model, X_tr, y_tr_w, scaler_y)
    y_es_true, y_es_pred, _ = get_eoe(model, X_es, y_es_w, scaler_y)

    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=seed)
    eoe_att = np.abs(y_att - y_es_pred)

    n_tr = len(eoe_tr)
    n_val = int(n_tr * 0.15)
    eoe_fit = eoe_tr[: n_tr - n_val]

    y_val_true = y_tr_true[n_tr - n_val:]
    y_val_pred = y_tr_pred[n_tr - n_val:]
    y_val_att, gt_val = inject_fdi_attacks(y_val_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=7)
    eoe_val_att = np.abs(y_val_att - y_val_pred)

    raw_fit = raw_test = None
    if use_raw_telemetry:
        raw_fit = build_raw_telemetry_features(
            y_tr_true[: n_tr - n_val], raw["raw_detect_train_w"][: n_tr - n_val])
        raw_test = build_raw_telemetry_features(y_att, raw["raw_detect_estim_w"])

    _, _, comb, _, _ = two_stage(eoe_fit, eoe_att, eoe_val_att, gt_val, seed=seed,
                                  raw_fit=raw_fit, raw_test=raw_test)
    return metrics(gt, comb), eoe_att, gt


def eval_raw_telemetry_variants(model, raw, scaler_y, seed=SEED):
    """
    Properly test whether the raw-telemetry physics-discrepancy signal
    (findings.md Section 10) carries real detection information, rather than
    only bolting it onto the IF stage of the existing AND-gated two-stage
    detector — that integration point is structurally capped by CUSUM's
    calibration (tune_h), which is computed purely from EoE and never sees the
    new features, so whenever CUSUM is already near-ceiling accurate (as it is
    here) it is the bottleneck and IF's extra dimensions cannot move the final
    AND-gated result no matter how informative they are.

    Returns three rows instead:
      "OR"          — attack flagged if the existing combined detector says so,
                       OR the discrepancy signal alone (independently
                       calibrated) says so. Tests whether raw telemetry can
                       rescue cases the EoE-based approach misses.
      "standalone"  — the physics-discrepancy signal ALONE, calibrated with the
                       same tune_h/single_step machinery used everywhere else,
                       with no EoE or IF involvement at all. The cleanest read
                       on the signal's own separability.
      "standalone_auc" — raw AUC-ROC of the discrepancy signal by itself
                       (no thresholding), for a threshold-independent view.
    """
    X_tr, y_tr_w = raw["X_train_w"], raw["y_train_w"]
    X_es, y_es_w = raw["X_estim_w"], raw["y_estim_w"]

    y_tr_true, y_tr_pred, eoe_tr = get_eoe(model, X_tr, y_tr_w, scaler_y)
    y_es_true, y_es_pred, _ = get_eoe(model, X_es, y_es_w, scaler_y)

    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=seed)
    eoe_att = np.abs(y_att - y_es_pred)

    n_tr = len(eoe_tr)
    n_val = int(n_tr * 0.15)
    eoe_fit = eoe_tr[: n_tr - n_val]

    y_val_true = y_tr_true[n_tr - n_val:]
    y_val_pred = y_tr_pred[n_tr - n_val:]
    y_val_att, gt_val = inject_fdi_attacks(y_val_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=7)
    eoe_val_att = np.abs(y_val_att - y_val_pred)

    raw_fit = build_raw_telemetry_features(
        y_tr_true[: n_tr - n_val], raw["raw_detect_train_w"][: n_tr - n_val])
    raw_val = build_raw_telemetry_features(
        y_val_att, raw["raw_detect_train_w"][n_tr - n_val:])
    raw_test = build_raw_telemetry_features(y_att, raw["raw_detect_estim_w"])

    disc_fit, disc_val, disc_test = raw_fit[:, 0], raw_val[:, 0], raw_test[:, 0]

    # Existing AND-gated combined detector (unaffected — reused, not recomputed).
    _, _, comb_and, _, _ = two_stage(eoe_fit, eoe_att, eoe_val_att, gt_val, seed=seed,
                                      raw_fit=raw_fit, raw_test=raw_test)

    # Standalone discrepancy-only detector: same calibration machinery, applied
    # to a completely different signal with no EoE/IF involvement.
    k_d, h_d = tune_h(disc_fit, disc_val, gt_val)
    disc_lbl = single_step(disc_test, k_d, h_d)
    fpr, tpr, _ = roc_curve(gt, disc_test)
    standalone_auc = auc(fpr, tpr)

    # Rescue variant: does raw telemetry catch anything the base detector misses?
    comb_or = ((comb_and == 1) | (disc_lbl == 1)).astype(int)

    return {
        "or": (metrics(gt, comb_or), eoe_att, gt),
        "standalone": (metrics(gt, disc_lbl), disc_test, gt),
        "standalone_auc": standalone_auc,
    }


def eval_lstm_classifier(df_train, df_estim):
    from src.data.dataset import SequenceDataset  # noqa: F401 (documents the augmentation shape)

    scl_path = os.path.join(CKPT_DIR, "lstm_classifier_scalers.pkl")
    with open(scl_path, "rb") as f:
        scl = pickle.load(f)
    scaler_y, n_feat, seq_len = scl["y"], scl["n_features"], scl["seq_len"]

    data = build_datasets(
        df_train, df_estim, val_ratio=0.15, test_ratio=0.15,
        batch_size=256, model_type="bilstm", seq_len=seq_len,
        max_train_sessions=10000, max_estim_sessions=5000,
    )
    X_es_w, y_es_w = data["raw"]["X_estim_w"], data["raw"]["y_estim_w"]
    y_es_true = scaler_y.inverse_transform(y_es_w.reshape(-1, 1)).flatten()
    y_att, gt = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=SEED)
    y_att_sc = scaler_y.transform(y_att.reshape(-1, 1)).flatten()

    chan = np.repeat(y_att_sc[:, None, None], seq_len, axis=1)
    X_aug = np.concatenate([X_es_w, chan], axis=2).astype(np.float32)

    model = LSTMClassifier(n_features=n_feat, seq_len=seq_len)
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "lstm_classifier_best.pt"), map_location="cpu"))
    model.eval()

    scores, preds = [], []
    with torch.no_grad():
        for i in range(0, len(X_aug), 2048):
            xb = torch.tensor(X_aug[i:i + 2048], dtype=torch.float32)
            probs = torch.sigmoid(model(xb)).numpy().flatten()
            scores.append(probs)
            preds.append((probs > 0.5).astype(int))
    scores = np.concatenate(scores)
    preds = np.concatenate(preds)
    return metrics(gt, preds), scores, gt


def main():
    train_csv = os.path.join(PROC_DIR, "acn_train_clean.csv")
    estim_csv = os.path.join(PROC_DIR, "acn_estim_clean.csv")
    _require(train_csv, "Run src/data/preprocess_static.py first.")

    for name, ckpt in [
        ("narx_best.pt", "python -m src.train.train"),
        ("bilstm_best.pt", "python -m src.train.train_bilstm"),
        ("fnn_best.pt", "python -m src.train.train_fnn"),
        ("lstm_classifier_best.pt", "python -m src.train.train_lstm_classifier"),
    ]:
        _require(os.path.join(CKPT_DIR, name), f"Run `{ckpt}` first.")

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    results = {}
    roc_data = {}

    # ── NARX ──
    with open(os.path.join(CKPT_DIR, "scalers.pkl"), "rb") as f:
        sn = pickle.load(f)["y"]
    dn = build_datasets(df_train, df_estim, mx=2, my=2, val_ratio=0.15, test_ratio=0.15,
                        batch_size=256, model_type="narx",
                        max_train_sessions=10000, max_estim_sessions=5000)
    narx = NARXNet(dn["raw"]["X_train_w"].shape[1], 10)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, "narx_best.pt"), map_location="cpu"))
    m, eoe, gt = eval_estimator_pipeline(narx, dn["raw"], sn)
    results["NARX+IF-CUSUM"] = m
    roc_data["NARX+IF-CUSUM"] = (eoe, gt)
    print(f"NARX+IF-CUSUM        F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}")

    # ── NARX + raw-telemetry cross-check (findings.md Section 10) ──
    # Properly tested via OR-rescue + standalone, not the AND bolt-on (that
    # integration point is structurally capped by CUSUM's calibration and
    # cannot show any effect regardless of signal quality — see
    # eval_raw_telemetry_variants docstring).
    if np.any(dn["raw"]["raw_detect_estim_w"]):
        variants = eval_raw_telemetry_variants(narx, dn["raw"], sn)
        m, eoe, gt = variants["or"]
        results["NARX+IF-CUSUM+RawTelemetry(OR)"] = m
        roc_data["NARX+IF-CUSUM+RawTelemetry(OR)"] = (eoe, gt)
        print(f"NARX+IF-CUSUM+RawTel(OR) F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}")

        m, disc, gt = variants["standalone"]
        results["RawTelemetry-Only"] = m
        roc_data["RawTelemetry-Only"] = (disc, gt)
        print(f"RawTelemetry-Only     F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}"
              f"  (standalone AUC={variants['standalone_auc']:.4f})")
    else:
        print("[SKIP] RawTelemetry variants — raw-telemetry columns not present "
              "in processed CSVs (re-run preprocess_static.py to enable)")

    # ── BiLSTM ──
    with open(os.path.join(CKPT_DIR, "bilstm_scalers.pkl"), "rb") as f:
        sb = pickle.load(f)["y"]
    db = build_datasets(df_train, df_estim, val_ratio=0.15, test_ratio=0.15,
                        batch_size=256, model_type="bilstm", seq_len=4,
                        max_train_sessions=10000, max_estim_sessions=5000)
    bilstm = AttentionBiLSTM(n_features=7, seq_len=4, hidden_size=128, num_layers=2, dropout=0.3)
    bilstm.load_state_dict(torch.load(os.path.join(CKPT_DIR, "bilstm_best.pt"), map_location="cpu"))
    m, eoe, gt = eval_estimator_pipeline(bilstm, db["raw"], sb)
    results["BiLSTM+IF-CUSUM"] = m
    roc_data["BiLSTM+IF-CUSUM"] = (eoe, gt)
    print(f"BiLSTM+IF-CUSUM       F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}")

    # ── BiLSTM + raw-telemetry cross-check (OR-rescue variant only — the
    # standalone discrepancy signal doesn't depend on which estimator is used,
    # so it's already reported once above via NARX's pipeline) ──
    if np.any(db["raw"]["raw_detect_estim_w"]):
        variants = eval_raw_telemetry_variants(bilstm, db["raw"], sb)
        m, eoe, gt = variants["or"]
        results["BiLSTM+IF-CUSUM+RawTelemetry(OR)"] = m
        roc_data["BiLSTM+IF-CUSUM+RawTelemetry(OR)"] = (eoe, gt)
        print(f"BiLSTM+IF-CUSUM+RawTel(OR) F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}")
    else:
        print("[SKIP] BiLSTM+IF-CUSUM+RawTelemetry — raw-telemetry columns not present")

    # ── FNN (base paper's traditional baseline) ──
    with open(os.path.join(CKPT_DIR, "fnn_scalers.pkl"), "rb") as f:
        sf = pickle.load(f)["y"]
    df_ = build_datasets(df_train, df_estim, mx=2, my=0, val_ratio=0.15, test_ratio=0.15,
                         batch_size=256, model_type="fnn",
                         max_train_sessions=10000, max_estim_sessions=5000)
    fnn = FNNNet(input_size=df_["raw"]["X_train_w"].shape[1], hidden_size=10)
    fnn.load_state_dict(torch.load(os.path.join(CKPT_DIR, "fnn_best.pt"), map_location="cpu"))
    m, eoe, gt = eval_estimator_pipeline(fnn, df_["raw"], sf)
    results["FNN+IF-CUSUM"] = m
    roc_data["FNN+IF-CUSUM"] = (eoe, gt)
    print(f"FNN+IF-CUSUM          F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}")

    # ── LSTM Classifier (base paper's SOTA comparison, supervised) ──
    m, scores, gt = eval_lstm_classifier(df_train, df_estim)
    results["LSTM-Classifier"] = m
    roc_data["LSTM-Classifier"] = (scores, gt)
    print(f"LSTM-Classifier       F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}")

    # ── Naive mean predictor ──
    y_tr_true_naive = sn.inverse_transform(dn["raw"]["y_train_w"].reshape(-1, 1)).flatten()
    mean_tr = float(np.mean(y_tr_true_naive))
    y_es_true_naive = sn.inverse_transform(dn["raw"]["y_estim_w"].reshape(-1, 1)).flatten()
    y_att_nv, gt_nv = inject_fdi_attacks(y_es_true_naive, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=SEED)
    eoe_nv = np.abs(y_att_nv - mean_tr)
    n_tr = len(y_tr_true_naive)
    n_val = int(n_tr * 0.15)
    eoe_fit_nv = np.abs(y_tr_true_naive[: n_tr - n_val] - mean_tr)
    y_val_nv = y_tr_true_naive[n_tr - n_val:]
    y_val_att_nv, gt_val_nv = inject_fdi_attacks(y_val_nv, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=7)
    eoe_val_nv = np.abs(y_val_att_nv - mean_tr)
    _, _, comb_nv, _, _ = two_stage(eoe_fit_nv, eoe_nv, eoe_val_nv, gt_val_nv, seed=SEED)
    m = metrics(gt_nv, comb_nv)
    results["Naive+IF-CUSUM"] = m
    roc_data["Naive+IF-CUSUM"] = (eoe_nv, gt_nv)
    print(f"Naive+IF-CUSUM        F1={m['f1']:.3f} P={m['prec']:.3f} R={m['rec']:.3f}")

    # ── AUC-ROC for every system ──
    aucs = {}
    for name, (score, gt_i) in roc_data.items():
        fpr, tpr, _ = roc_curve(gt_i, score)
        aucs[name] = auc(fpr, tpr)

    # ── Write text report ──
    # Fixed preferred ordering; raw-telemetry rows only appear if they ran
    # (i.e. preprocess_static.py's raw-telemetry columns were present).
    preferred_order = [
        "NARX+IF-CUSUM", "NARX+IF-CUSUM+RawTelemetry(OR)",
        "BiLSTM+IF-CUSUM", "BiLSTM+IF-CUSUM+RawTelemetry(OR)",
        "RawTelemetry-Only",
        "FNN+IF-CUSUM", "LSTM-Classifier", "Naive+IF-CUSUM",
    ]
    order = [name for name in preferred_order if name in results]
    lines = [
        "=" * 78,
        "  Full Comparison — NARX / BiLSTM / FNN / LSTM-Classifier / Naive",
        "=" * 78,
        "",
        f"{'Model':<20}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}{'AUC-ROC':>9}",
        "-" * 78,
    ]
    for name in order:
        m = results[name]
        lines.append(
            f"{name:<20}{m['acc']*100:>9.2f}%{m['prec']*100:>10.2f}%"
            f"{m['rec']*100:>8.2f}%{m['f1']*100:>7.2f}%{aucs[name]:>9.4f}"
        )
    lines += ["", "Confusion matrices (TP/FP/FN/TN):", "-" * 78]
    for name in order:
        m = results[name]
        lines.append(f"{name:<20} TP={m['tp']:<7} FP={m['fp']:<7} FN={m['fn']:<7} TN={m['tn']}")
    lines += ["", "=" * 78]

    report_path = os.path.join(OUT_DIR, "full_comparison_metrics.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n[DONE] Report → {report_path}")

    # ── Grouped bar chart ──
    fig, ax = plt.subplots(figsize=(13, 5.5))
    metric_keys = ["acc", "prec", "rec", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(metric_keys))
    bw = min(0.15, 0.8 / len(order))
    center = (len(order) - 1) / 2
    for i, name in enumerate(order):
        m = results[name]
        vals = [m[k] for k in metric_keys]
        bars = ax.bar(x + (i - center) * bw, vals, bw, label=name,
                      color=COLORS[name], alpha=0.85, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Full Baseline Comparison — NARX / BiLSTM / FNN / LSTM-Classifier / Naive")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "full_comparison.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"[DONE] Figure → {fig_path}")


if __name__ == "__main__":
    main()
