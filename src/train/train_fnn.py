"""
FNN Baseline Training Script
─────────────────────────────────────────────────────────────────
Trains the traditional feedforward baseline (sigmoid, 1 hidden
layer, 10 neurons, NO autoregressive feedback) that the base paper
compares NARX against. Same exogenous input depth as NARX (mx=2)
but my=0, so any gap between FNN and NARX/BiLSTM isolates the value
of modelling within-session temporal memory.

Usage:
    python -m src.train.train_fnn
    python -m src.train.train_fnn --batch-size 1024   # e.g. on an A100

Reads:
    data/processed/acn_train_clean.csv
    data/processed/acn_estim_clean.csv

Saves:
    checkpoints/fnn_best.pt
    checkpoints/fnn_scalers.pkl
"""

import argparse
import os
import random
import sys
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import pandas as pd
from src.data.dataset import build_datasets
from src.models.fnn import FNNNet

# ─────────────────────────────────────────────────────────────────
# Hyper-parameters (matching the paper's FNN baseline: same
# activation/hidden-size as NARX, just no endogenous feedback)
# ─────────────────────────────────────────────────────────────────
MX = 2
HIDDEN_SIZE = 10
LEARNING_RATE = 1e-3
EPOCHS = 200
BATCH_SIZE = 64
PATIENCE = 20
CKPT_DIR = os.path.join(ROOT, "checkpoints")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _enable_gpu_perf():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def mse_inverse(pred: torch.Tensor, target: torch.Tensor, scaler_y) -> float:
    p = scaler_y.inverse_transform(pred.cpu().numpy())
    t = scaler_y.inverse_transform(target.cpu().numpy())
    return float(np.mean((p - t) ** 2))


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n = 0.0, 0
    amp_enabled = scaler is not None and scaler.is_enabled()

    with torch.set_grad_enabled(is_train):
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE, non_blocking=True)
            y_batch = y_batch.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                pred = model(X_batch)
                loss = criterion(pred, y_batch)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * len(y_batch)
            n += len(y_batch)

    return total_loss / n


def evaluate_mse(model, loader, scaler_y):
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            pred = model(X_b.to(DEVICE))
            all_pred.append(pred.cpu())
            all_true.append(y_b)
    return mse_inverse(torch.cat(all_pred), torch.cat(all_true), scaler_y)


def train(df_train: pd.DataFrame, df_estim: pd.DataFrame, batch_size: int = BATCH_SIZE,
          ckpt_suffix: str = "", seed: int = None):
    """ckpt_suffix (default "", unchanged behavior): appended to checkpoint/
    scaler filenames, e.g. "_seed42" for the multi-seed sweep
    (eval_multiseed_fullscale.py) -- see train.py's train() for the matching
    convention used by the other estimators.

    seed (default None, unchanged nondeterministic behavior): if given, seeds
    torch/numpy/random before model construction so weight initialization is
    reproducible."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    _enable_gpu_perf()
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    data = build_datasets(
        df_train, df_estim,
        mx=MX, my=0,
        val_ratio=0.15, test_ratio=0.15,
        batch_size=batch_size,
        model_type="fnn",
    )
    loaders = data["loaders"]
    scaler_y = data["scalers"]["y"]
    input_dim = data["shapes"]["input_size"]

    model = FNNNet(input_size=input_dim, hidden_size=HIDDEN_SIZE).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    amp_scaler = torch.amp.GradScaler(DEVICE.type, enabled=torch.cuda.is_available())

    print(f"\n[INFO] Device : {DEVICE}")
    print(f"[INFO] Model  : FNNNet  input={input_dim}  hidden={HIDDEN_SIZE}  (no autoregressive feedback)")
    print(f"[INFO] Params : {sum(p.numel() for p in model.parameters())}\n")

    best_val_loss = float("inf")
    patience_ctr = 0

    t0 = time.time()
    _hist_rows = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, loaders["train"], criterion, optimizer, amp_scaler)
        val_loss = run_epoch(model, loaders["val"], criterion)
        _hist_rows.append((epoch, train_loss, val_loss))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr = 0
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"fnn_best{ckpt_suffix}.pt"))
        else:
            patience_ctr += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:>4d}/{EPOCHS}  "
                  f"train_loss={train_loss:.6e}  val_loss={val_loss:.6e}  "
                  f"EarlyStop={patience_ctr}/{PATIENCE}")

        if patience_ctr >= PATIENCE:
            print(f"\n[INFO] Early stopping at epoch {epoch}.")
            break

    print(f"\n[INFO] Training finished in {time.time() - t0:.1f}s")
    from src.train._history import save_history
    save_history(f"fnn_best{ckpt_suffix}", _hist_rows)

    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fnn_best{ckpt_suffix}.pt"), map_location=DEVICE))

    mse_train = evaluate_mse(model, loaders["train"], scaler_y)
    mse_val = evaluate_mse(model, loaders["val"], scaler_y)
    mse_test = evaluate_mse(model, loaders["test"], scaler_y)
    mse_estim = evaluate_mse(model, loaders["estim"], scaler_y)

    print("\n══════════════════════════════════════════")
    print("  FNN Baseline Performance (MSE, original scale, kWh/timestamp)")
    print("══════════════════════════════════════════")
    print(f"  Train  MSE : {mse_train:.6e}")
    print(f"  Val    MSE : {mse_val:.6e}")
    print(f"  Test   MSE : {mse_test:.6e}")
    print(f"  Estim  MSE : {mse_estim:.6e}")
    print("══════════════════════════════════════════\n")

    scalers_path = os.path.join(CKPT_DIR, f"fnn_scalers{ckpt_suffix}.pkl")
    with open(scalers_path, "wb") as f:
        pickle.dump(data["scalers"], f)
    print(f"[DONE] Best model : {os.path.join(CKPT_DIR, f'fnn_best{ckpt_suffix}.pt')}")
    print(f"[DONE] Scalers    : {scalers_path}")

    return model, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Training batch size (paper default: 64; bump this on a GPU box for throughput)")
    parser.add_argument("--data-suffix", type=str, default="",
                        help="Read acn_train_clean<suffix>.csv/acn_estim_clean<suffix>.csv "
                             "instead of the main 3-site archive (e.g. '_paperwindow' for the "
                             "caltech-only single-site subset, findings.md Section 15.7-15.8). "
                             "Default '' reproduces existing behavior exactly.")
    parser.add_argument("--ckpt-suffix", type=str, default=None,
                        help="Appended to checkpoint/scaler filenames, e.g. '_seed42' "
                             "(multi-seed sweep, eval_multiseed_fullscale.py). Defaults to "
                             "--data-suffix if not given, matching train.py/train_fusion_narx.py.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for weight initialization (torch/numpy/random). "
                             "Unset = nondeterministic (default, unchanged behavior).")
    args = parser.parse_args()

    PROC_DIR = os.path.join(ROOT, "data", "processed")
    train_csv = os.path.join(PROC_DIR, f"acn_train_clean{args.data_suffix}.csv")
    estim_csv = os.path.join(PROC_DIR, f"acn_estim_clean{args.data_suffix}.csv")
    ckpt_suffix = args.ckpt_suffix if args.ckpt_suffix is not None else args.data_suffix

    if not os.path.exists(train_csv):
        print(
            "[ERROR] Preprocessed CSVs not found.\n"
            "  Run `python src/data/preprocess_static.py` first "
            f"(with PREPROCESS_SITE=caltech set, if data-suffix={args.data_suffix!r} is expected to exist)."
        )
        sys.exit(1)

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime", "doneChargingTime", "modifiedAt", "requestedDeparture"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    train(df_train, df_estim, batch_size=args.batch_size, ckpt_suffix=ckpt_suffix, seed=args.seed)
