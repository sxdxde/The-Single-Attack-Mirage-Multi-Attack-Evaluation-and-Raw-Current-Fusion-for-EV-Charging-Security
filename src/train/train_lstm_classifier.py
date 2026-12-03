"""
LSTM Binary-Classifier Baseline Training Script
─────────────────────────────────────────────────────────────────
Trains a supervised LSTM classifier to directly predict attack /
not-attack per timestep, mirroring the state-of-the-art baseline
(Basnet & Ali, SPIES 2020) the base paper compares NARX against.

Unlike NARX/BiLSTM/FNN, this model is trained WITH injected FDI
attack labels (attack_fraction=0.10, scale in [1,2]x — the same
low-amplitude regime used everywhere else in this project), since
that is what a supervised classifier requires.

Class imbalance (10% positive) is handled with a pos_weight in
BCEWithLogitsLoss so the baseline gets a fair, non-degenerate
training signal rather than an artificially weak strawman.

Usage:
    python -m src.train.train_lstm_classifier
    python -m src.train.train_lstm_classifier --batch-size 1024

Reads:
    data/processed/acn_train_clean.csv
    data/processed/acn_estim_clean.csv

Saves:
    checkpoints/lstm_classifier_best.pt
    checkpoints/lstm_classifier_scalers.pkl
"""

import argparse
import os
import sys
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
)
from src.data.dataset import build_datasets, SequenceDataset
from src.models.lstm_classifier import LSTMClassifier
from src.eval.evaluate import inject_fdi_attacks

SEQ_LEN = 4
HIDDEN_SIZE = 64
NUM_LAYERS = 1
DROPOUT = 0.2
LEARNING_RATE = 1e-3
EPOCHS = 60
BATCH_SIZE = 256
PATIENCE = 8
ATTACK_FRACTION = 0.10
SCALE_RANGE = (1.0, 2.0)
CKPT_DIR = os.path.join(ROOT, "checkpoints")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _enable_gpu_perf():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _augment_with_observed_energy(X_w: np.ndarray, y_att_sc: np.ndarray) -> np.ndarray:
    """Broadcast the (possibly falsified) scaled energy reading across
    the window as an extra feature channel: (N, seq_len, n_feat+1)."""
    seq_len = X_w.shape[1]
    chan = np.repeat(y_att_sc[:, None, None], seq_len, axis=1)
    return np.concatenate([X_w, chan], axis=2).astype(np.float32)


def _loaders(X, y, batch_size, shuffle):
    cuda = torch.cuda.is_available()
    num_workers = int(os.environ.get("DATALOADER_WORKERS", 4 if cuda else 0))
    return DataLoader(
        SequenceDataset(X, y), batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=cuda,
        persistent_workers=num_workers > 0,
    )


def run_epoch(model, loader, criterion, optimizer=None, amp_scaler=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n = 0.0, 0
    amp_enabled = amp_scaler is not None and amp_scaler.is_enabled()

    with torch.set_grad_enabled(is_train):
        for X_b, y_b in loader:
            X_b = X_b.to(DEVICE, non_blocking=True)
            y_b = y_b.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                logits = model(X_b)
                loss = criterion(logits, y_b)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if amp_enabled:
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * len(y_b)
            n += len(y_b)

    return total_loss / n


@torch.no_grad()
def predict_labels(model, X, batch_size=2048):
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=DEVICE)
        logits = model(xb)
        preds.append((torch.sigmoid(logits) > 0.5).cpu().numpy().flatten().astype(int))
    return np.concatenate(preds) if preds else np.zeros((0,), dtype=int)


def train(df_train: pd.DataFrame, df_estim: pd.DataFrame, batch_size: int = BATCH_SIZE):
    os.makedirs(CKPT_DIR, exist_ok=True)
    _enable_gpu_perf()

    # Reuse the same exogenous windowing BiLSTM uses.
    data = build_datasets(
        df_train, df_estim, val_ratio=0.15, test_ratio=0.15,
        batch_size=batch_size, model_type="bilstm", seq_len=SEQ_LEN,
        max_train_sessions=10000, max_estim_sessions=5000,
    )
    scaler_y = data["scalers"]["y"]
    raw = data["raw"]
    X_tr_w, y_tr_w = raw["X_train_w"], raw["y_train_w"]
    X_es_w, y_es_w = raw["X_estim_w"], raw["y_estim_w"]

    # Inject FDI attacks (same regime as everywhere else) to get labels.
    y_tr_true = scaler_y.inverse_transform(y_tr_w.reshape(-1, 1)).flatten()
    y_es_true = scaler_y.inverse_transform(y_es_w.reshape(-1, 1)).flatten()
    y_tr_att, gt_tr = inject_fdi_attacks(y_tr_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=42)
    y_es_att, gt_es = inject_fdi_attacks(y_es_true, ATTACK_FRACTION, scale_range=SCALE_RANGE, seed=42)

    y_tr_att_sc = scaler_y.transform(y_tr_att.reshape(-1, 1)).flatten()
    y_es_att_sc = scaler_y.transform(y_es_att.reshape(-1, 1)).flatten()

    X_tr_aug = _augment_with_observed_energy(X_tr_w, y_tr_att_sc)
    X_es_aug = _augment_with_observed_energy(X_es_w, y_es_att_sc)

    # Temporal train/val split (same convention as the other train scripts).
    n = len(gt_tr)
    n_val = int(n * 0.15)
    n_train = n - n_val
    X_train, gt_train = X_tr_aug[:n_train], gt_tr[:n_train].astype(np.float32)
    X_val, gt_val = X_tr_aug[n_train:], gt_tr[n_train:].astype(np.float32)

    train_loader = _loaders(X_train, gt_train, batch_size, shuffle=True)
    val_loader = _loaders(X_val, gt_val, batch_size, shuffle=False)

    n_feat = X_tr_aug.shape[2]
    model = LSTMClassifier(
        n_features=n_feat, seq_len=SEQ_LEN, hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS, dropout=DROPOUT,
    ).to(DEVICE)

    pos_rate = gt_train.mean()
    pos_weight = torch.tensor([(1 - pos_rate) / max(pos_rate, 1e-6)], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    amp_scaler = torch.amp.GradScaler(DEVICE.type, enabled=torch.cuda.is_available())

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[INFO] Device      : {DEVICE}")
    print(f"[INFO] Model       : LSTMClassifier  n_features={n_feat}  hidden={HIDDEN_SIZE}")
    print(f"[INFO] Parameters  : {n_params:,}")
    print(f"[INFO] Attack rate : train={pos_rate:.3f}  pos_weight={pos_weight.item():.2f}\n")

    best_val_loss = float("inf")
    patience_ctr = 0

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, amp_scaler)
        val_loss = run_epoch(model, val_loader, criterion)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr = 0
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, "lstm_classifier_best.pt"))
        else:
            patience_ctr += 1

        if epoch % 5 == 0:
            print(f"Epoch {epoch:>4d}/{EPOCHS}  train={train_loss:.4e}  val={val_loss:.4e}  "
                  f"EarlyStop={patience_ctr}/{PATIENCE}")

        if patience_ctr >= PATIENCE:
            print(f"\n[INFO] Early stopping at epoch {epoch}.")
            break

    print(f"\n[INFO] Training finished in {time.time() - t0:.1f}s")

    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "lstm_classifier_best.pt"), map_location=DEVICE))

    # Direct classification metrics on the estimation set (no IF-CUSUM —
    # this baseline IS the detector).
    pred_es = predict_labels(model, X_es_aug)
    cm = confusion_matrix(gt_es, pred_es)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0, 0], 0, 0, 0)

    print("\n══════════════════════════════════════════")
    print("  LSTM Classifier Baseline — Estimation Set")
    print("══════════════════════════════════════════")
    print(f"  Accuracy  : {accuracy_score(gt_es, pred_es):.4f}")
    print(f"  Precision : {precision_score(gt_es, pred_es, zero_division=0):.4f}")
    print(f"  Recall    : {recall_score(gt_es, pred_es, zero_division=0):.4f}")
    print(f"  F1        : {f1_score(gt_es, pred_es, zero_division=0):.4f}")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print("══════════════════════════════════════════\n")

    scalers_path = os.path.join(CKPT_DIR, "lstm_classifier_scalers.pkl")
    with open(scalers_path, "wb") as f:
        pickle.dump({"y": scaler_y, "n_features": n_feat, "seq_len": SEQ_LEN}, f)
    print(f"[DONE] Best model : {os.path.join(CKPT_DIR, 'lstm_classifier_best.pt')}")
    print(f"[DONE] Scalers    : {scalers_path}")

    return model, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    PROC_DIR = os.path.join(ROOT, "data", "processed")
    train_csv = os.path.join(PROC_DIR, "acn_train_clean.csv")
    estim_csv = os.path.join(PROC_DIR, "acn_estim_clean.csv")

    if not os.path.exists(train_csv):
        print(
            "[ERROR] Preprocessed CSVs not found.\n"
            "  Run `python src/data/preprocess_static.py` first."
        )
        sys.exit(1)

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime", "doneChargingTime", "modifiedAt", "requestedDeparture"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    train(df_train, df_estim, batch_size=args.batch_size)
