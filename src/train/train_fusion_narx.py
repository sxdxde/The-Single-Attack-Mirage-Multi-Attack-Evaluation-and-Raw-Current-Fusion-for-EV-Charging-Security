"""
Fusion-NARX Training Script (findings.md Section 13)
─────────────────────────────────────────────────────────────────
Self-supervised, clean-data-only, same philosophy as NARX/BiLSTM/FNN — no
attack labels touch training. Modality A (exogenous+endogenous window) and
modality B (past-window raw-telemetry summary) are scaled independently and
fed through FusionNARXNet's two branches.

Usage:
    python -m src.train.train_fusion_narx
    python -m src.train.train_fusion_narx --batch-size 1024

Reads:
    data/processed/acn_train_clean.csv
    data/processed/acn_estim_clean.csv

Saves:
    checkpoints/fusion_narx_best.pt
    checkpoints/fusion_narx_scalers.pkl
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
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import pandas as pd
from src.data.dataset import prepare_features, build_fusion_windows_per_session, RAW_DETECT_SUMMARY_COLS
from src.models.fusion_narx import FusionNARXNet

MX = 2
MY = 2
MX_RAW = 2
HIDDEN_SIZE_A = 10
HIDDEN_SIZE_B = 4
LEARNING_RATE = 1e-3
EPOCHS = 200
BATCH_SIZE = 64
PATIENCE = 20
MAX_TRAIN_SESSIONS = 10000
MAX_ESTIM_SESSIONS = 5000
Y_CLIP = 1.0
CKPT_DIR = os.path.join(ROOT, "checkpoints")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _enable_gpu_perf():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


class FusionDataset(Dataset):
    def __init__(self, Xa, Xb, y):
        self.Xa = torch.tensor(Xa, dtype=torch.float32)
        self.Xb = torch.tensor(Xb, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.Xa[idx], self.Xb[idx], self.y[idx]


def mse_inverse(pred, target, scaler_y):
    p = scaler_y.inverse_transform(pred.cpu().numpy())
    t = scaler_y.inverse_transform(target.cpu().numpy())
    return float(np.mean((p - t) ** 2))


def run_epoch(model, loader, criterion, optimizer=None, amp_scaler=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n = 0.0, 0
    amp_enabled = amp_scaler is not None and amp_scaler.is_enabled()

    with torch.set_grad_enabled(is_train):
        for Xa_b, Xb_b, y_b in loader:
            Xa_b = Xa_b.to(DEVICE, non_blocking=True)
            Xb_b = Xb_b.to(DEVICE, non_blocking=True)
            y_b = y_b.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                pred = model(Xa_b, Xb_b)
                loss = criterion(pred, y_b)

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


def evaluate_mse(model, loader, scaler_y):
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for Xa_b, Xb_b, y_b in loader:
            pred = model(Xa_b.to(DEVICE), Xb_b.to(DEVICE))
            all_pred.append(pred.cpu())
            all_true.append(y_b)
    return mse_inverse(torch.cat(all_pred), torch.cat(all_true), scaler_y)


def train(df_train: pd.DataFrame, df_estim: pd.DataFrame, batch_size: int = BATCH_SIZE,
          ckpt_suffix: str = "", seed: int = None, ablate_modality_b: bool = False):
    """ckpt_suffix (default "", unchanged behavior): appended to checkpoint/
    scaler filenames — e.g. "_paperwindow" (findings.md Section 15) — so it
    never overwrites the main fusion_narx_best.pt/fusion_narx_scalers.pkl.

    seed (default None, unchanged nondeterministic behavior): if given, seeds
    torch/numpy/random before model construction so weight initialization is
    reproducible — see train.py's train() for the matching NARX-side flag,
    used together by the multi-seed training-noise sweep.

    ablate_modality_b (default False): parameter-matched control for
    isolating whether Fusion-NARX's improvement comes from Modality B's
    actual information content or merely from its extra 50 parameters of
    capacity. When True, Modality B's rows are independently shuffled
    (train and estim separately, seeded by `seed` for reproducibility)
    AFTER windowing, breaking the real correspondence between a session's
    raw-telemetry summary and its true target while preserving Modality
    B's marginal feature distribution and the model's exact architecture
    and parameter count. If the ablated model performs as well as the
    real one, the improvement is attributable to capacity, not
    information; if it performs worse, that is direct evidence the
    telemetry content itself matters."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    _enable_gpu_perf()
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    X_tr_raw, y_tr_raw, s_tr, r_tr_raw = prepare_features(df_train)
    X_es_raw, y_es_raw, s_es, r_es_raw = prepare_features(df_estim)

    r_tr_summary = r_tr_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]
    r_es_summary = r_es_raw[:, :len(RAW_DETECT_SUMMARY_COLS)]

    if not np.any(r_tr_summary):
        print("[ERROR] Raw-telemetry summary columns are all zero — "
              "re-run preprocess_static.py first (needs rawPhysicsEstimate etc).")
        sys.exit(1)

    y_tr_raw = np.clip(y_tr_raw, 0.0, Y_CLIP)
    y_es_raw = np.clip(y_es_raw, 0.0, Y_CLIP)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    scaler_raw = MinMaxScaler()

    X_tr_sc = scaler_X.fit_transform(X_tr_raw).astype(np.float32)
    y_tr_sc = scaler_y.fit_transform(y_tr_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_tr_sc = scaler_raw.fit_transform(r_tr_summary).astype(np.float32)

    X_es_sc = scaler_X.transform(X_es_raw).astype(np.float32)
    y_es_sc = scaler_y.transform(y_es_raw.reshape(-1, 1)).flatten().astype(np.float32)
    r_es_sc = scaler_raw.transform(r_es_summary).astype(np.float32)

    Xa_tr, Xb_tr, y_tr_w, sid_tr_w, t_tr_w = build_fusion_windows_per_session(
        X_tr_sc, y_tr_sc, s_tr, r_tr_sc, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=MAX_TRAIN_SESSIONS)
    Xa_es, Xb_es, y_es_w, sid_es_w, t_es_w = build_fusion_windows_per_session(
        X_es_sc, y_es_sc, s_es, r_es_sc, mx=MX, my=MY, mx_raw=MX_RAW, max_sessions=MAX_ESTIM_SESSIONS)

    if ablate_modality_b:
        rng = np.random.default_rng(seed if seed is not None else 0)
        Xb_tr = Xb_tr[rng.permutation(len(Xb_tr))]
        Xb_es = Xb_es[rng.permutation(len(Xb_es))]
        print("[INFO] Modality B ABLATED: rows independently shuffled, "
              "breaking correspondence with the true target while preserving "
              "feature distribution and parameter count.")

    n = len(y_tr_w)
    n_val = int(n * 0.15)
    n_test = int(n * 0.15)
    n_train = n - n_val - n_test

    Xa_train, Xb_train, y_train = Xa_tr[:n_train], Xb_tr[:n_train], y_tr_w[:n_train]
    Xa_val, Xb_val, y_val = Xa_tr[n_train:n_train + n_val], Xb_tr[n_train:n_train + n_val], y_tr_w[n_train:n_train + n_val]
    Xa_test, Xb_test, y_test = Xa_tr[n_train + n_val:], Xb_tr[n_train + n_val:], y_tr_w[n_train + n_val:]

    cuda = torch.cuda.is_available()
    num_workers = int(os.environ.get("DATALOADER_WORKERS", 4 if cuda else 0))

    def loader(xa, xb, y, shuffle=False):
        return DataLoader(FusionDataset(xa, xb, y), batch_size=batch_size, shuffle=shuffle,
                           num_workers=num_workers, pin_memory=cuda, persistent_workers=num_workers > 0)

    loaders = {
        "train": loader(Xa_train, Xb_train, y_train, shuffle=False),
        "val": loader(Xa_val, Xb_val, y_val),
        "test": loader(Xa_test, Xb_test, y_test),
        "estim": loader(Xa_es, Xb_es, y_es_w),
    }

    input_size_a = Xa_tr.shape[1]
    input_size_b = Xb_tr.shape[1]
    print(f"[INFO] Fusion-NARX input sizes: modality_a={input_size_a}  modality_b={input_size_b}")
    print(f"[INFO] Split sizes — train: {n_train}, val: {n_val}, test: {n_test}")
    print(f"       estim: {len(y_es_w)}")

    model = FusionNARXNet(input_size_a, input_size_b, HIDDEN_SIZE_A, HIDDEN_SIZE_B).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    amp_scaler = torch.amp.GradScaler(DEVICE.type, enabled=cuda)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[INFO] Device : {DEVICE}")
    print(f"[INFO] Model  : FusionNARXNet  hidden_a={HIDDEN_SIZE_A}  hidden_b={HIDDEN_SIZE_B}")
    print(f"[INFO] Params : {n_params}\n")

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
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"fusion_narx_best{ckpt_suffix}.pt"))
        else:
            patience_ctr += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:>4d}/{EPOCHS}  train_loss={train_loss:.6e}  "
                  f"val_loss={val_loss:.6e}  EarlyStop={patience_ctr}/{PATIENCE}")

        if patience_ctr >= PATIENCE:
            print(f"\n[INFO] Early stopping at epoch {epoch}.")
            break

    print(f"\n[INFO] Training finished in {time.time() - t0:.1f}s")
    from src.train._history import save_history
    save_history(f"fusion_narx_best{ckpt_suffix}", _hist_rows)

    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"fusion_narx_best{ckpt_suffix}.pt"), map_location=DEVICE))

    mse_train = evaluate_mse(model, loaders["train"], scaler_y)
    mse_val = evaluate_mse(model, loaders["val"], scaler_y)
    mse_test = evaluate_mse(model, loaders["test"], scaler_y)
    mse_estim = evaluate_mse(model, loaders["estim"], scaler_y)

    print("\n══════════════════════════════════════════")
    print("  Fusion-NARX Open-Loop Performance (MSE, original scale, kWh/timestamp)")
    print("══════════════════════════════════════════")
    print(f"  Train  MSE : {mse_train:.6e}")
    print(f"  Val    MSE : {mse_val:.6e}")
    print(f"  Test   MSE : {mse_test:.6e}")
    print(f"  Estim  MSE : {mse_estim:.6e}   <- compare against plain NARX's own Estim MSE")
    print("══════════════════════════════════════════\n")

    scalers_path = os.path.join(CKPT_DIR, f"fusion_narx_scalers{ckpt_suffix}.pkl")
    with open(scalers_path, "wb") as f:
        pickle.dump({"X": scaler_X, "y": scaler_y, "raw_summary": scaler_raw,
                     "mx": MX, "my": MY, "mx_raw": MX_RAW}, f)
    print(f"[DONE] Best model : {os.path.join(CKPT_DIR, f'fusion_narx_best{ckpt_suffix}.pt')}")
    print(f"[DONE] Scalers    : {scalers_path}")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--data-suffix", type=str, default="",
                        help="Read acn_train_clean<suffix>.csv/acn_estim_clean<suffix>.csv "
                             "and save checkpoints as fusion_narx_best<suffix>.pt/"
                             "fusion_narx_scalers<suffix>.pkl instead of the main files "
                             "(e.g. '_paperwindow', findings.md Section 15).")
    parser.add_argument("--ckpt-suffix", type=str, default=None,
                        help="Override the checkpoint/scaler filename suffix independently of "
                             "--data-suffix (e.g. '_seed1' while still reading the main dataset). "
                             "Defaults to --data-suffix if not given.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for weight initialization (torch/numpy/random). "
                             "Unset = nondeterministic (default, unchanged behavior).")
    parser.add_argument("--ablate-modality-b", action="store_true",
                        help="Parameter-matched control: shuffle Modality B's rows "
                             "post-windowing (breaks its correspondence with the true "
                             "target, keeps its distribution and the model's parameter "
                             "count identical). Use to test whether Fusion-NARX's edge "
                             "comes from Modality B's information or just its capacity.")
    args = parser.parse_args()

    PROC_DIR = os.path.join(ROOT, "data", "processed")
    train_csv = os.path.join(PROC_DIR, f"acn_train_clean{args.data_suffix}.csv")
    estim_csv = os.path.join(PROC_DIR, f"acn_estim_clean{args.data_suffix}.csv")

    if not os.path.exists(train_csv):
        print("[ERROR] Preprocessed CSVs not found.\n  Run `python src/data/preprocess_static.py` first.")
        sys.exit(1)

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime", "doneChargingTime", "modifiedAt", "requestedDeparture"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    ckpt_suffix = args.ckpt_suffix if args.ckpt_suffix is not None else args.data_suffix
    train(df_train, df_estim, batch_size=args.batch_size, ckpt_suffix=ckpt_suffix, seed=args.seed,
          ablate_modality_b=args.ablate_modality_b)
