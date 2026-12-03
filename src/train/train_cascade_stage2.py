"""
Cascade Stage 2 Training Script (v2) — Masked [EoE, Discrepancy] Predictor
─────────────────────────────────────────────────────────────────
Self-supervised: trains ONLY on clean data. The "label" for each window is
just the true (held-out) center bin's [EoE, physics-discrepancy] values —
no injected attack label ever touches the model's weights.

v2 fixes a bug in v1 (findings.md Section 11.7): v1 reconstructed the raw
pooled CURRENT sequence, which the attack simulator never touches, so it had
zero relationship to the attack label. v2 reconstructs EoE and physics-
discrepancy instead — both computed from the (possibly attacked, at eval
time) reported value, so both genuinely respond to an attack.

v2's real-data ablation (findings.md Section 11.11) still came back with
zero standalone signal, root-caused to WINDOW_RADIUS=2 being smaller than
inject_fdi_attacks' burst length (5-15 bins) — so the "context" surrounding
almost every attacked bin was itself under attack too, making the
reconstruction task blind to sustained attacks by construction. This
version widens WINDOW_RADIUS to 20 bins so most context around any attack
burst stays clean (findings.md Section 11.12) — same model, same channels,
just a wider window.

Requires a trained NARX checkpoint (EoE needs an estimator to exist first).

Usage:
    python -m src.train.train_cascade_stage2
    python -m src.train.train_cascade_stage2 --batch-size 1024

Reads:
    data/processed/acn_train_clean.csv
    checkpoints/narx_best.pt, checkpoints/scalers.pkl

Saves:
    checkpoints/cascade_stage2_best.pt
    checkpoints/cascade_stage2_scaler.pkl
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
from sklearn.preprocessing import MinMaxScaler
from src.data.dataset import prepare_features, build_narx_windows_per_session
from src.data.cascade_windows import build_masked_context_windows, MaskedContextDataset
from src.models.cascade_stage2 import MaskedContextGRU
from src.models.narx import NARXNet
from src.eval.detector_pipeline import get_eoe, build_raw_telemetry_features

WINDOW_RADIUS = 20  # must exceed inject_fdi_attacks' max burst length (15 bins) -
                     # see findings.md Section 11.12: with radius=2, a burst's
                     # interior context was itself entirely under attack, so the
                     # model correctly (and uselessly) predicted "elevated" from
                     # "elevated neighbors." Widening costs zero extra GRU
                     # parameters (they depend on hidden_size/n_channels, not
                     # sequence length), so this doesn't touch the NARX-sized
                     # parameter-count goal.
N_CHANNELS = 2
HIDDEN_SIZE = 4
NARX_MX = 2
NARX_MY = 2
LEARNING_RATE = 1e-3
EPOCHS = 60
BATCH_SIZE = 256
PATIENCE = 8
MAX_SESSIONS = 10000
CKPT_DIR = os.path.join(ROOT, "checkpoints")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _enable_gpu_perf():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def run_epoch(model, loader, criterion, optimizer=None, amp_scaler=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n = 0.0, 0
    amp_enabled = amp_scaler is not None and amp_scaler.is_enabled()

    with torch.set_grad_enabled(is_train):
        for X_b, y_b in loader:
            X_b = X_b.to(DEVICE, non_blocking=True)
            y_b = y_b.to(DEVICE, non_blocking=True)
            X_b_masked = model.mask_center(X_b)

            with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                pred = model(X_b_masked)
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


def _build_eoe_discrepancy_stream(df: pd.DataFrame, max_sessions: int = MAX_SESSIONS):
    """
    Run the trained NARX over `df` (clean, no attack injection anywhere in
    this function) and return per-row [EoE, discrepancy], aligned
    session_ids and within-session positions.

    max_sessions: subsample for the SELF-SUPERVISED TRAINING windows (keeps
    training tractable, same convention as NARX/BiLSTM/FNN). Pass None when
    building a LOOKUP table for eval (src/eval/cascade_eval.py) instead —
    the lookup must cover every session the (separately, differently
    subsampled) windowed estimator arrays might reference, or candidates
    from a session missing from the lookup silently lose their context.
    """
    with open(os.path.join(CKPT_DIR, "scalers.pkl"), "rb") as f:
        narx_scalers = pickle.load(f)
    scaler_X, scaler_y = narx_scalers["X"], narx_scalers["y"]

    X_raw, y_raw, session_ids, raw_detect = prepare_features(df)
    y_raw = np.clip(y_raw, 0.0, 1.0)
    X_sc = scaler_X.transform(X_raw).astype(np.float32)
    y_sc = scaler_y.transform(y_raw.reshape(-1, 1)).flatten().astype(np.float32)

    X_w, y_w, raw_detect_w, sid_w, t_w = build_narx_windows_per_session(
        X_sc, y_sc, session_ids, mx=NARX_MX, my=NARX_MY,
        max_sessions=max_sessions, raw_detect=raw_detect,
    )

    narx = NARXNet(input_size=X_w.shape[1], hidden_size=10).to(DEVICE)
    narx.load_state_dict(torch.load(os.path.join(CKPT_DIR, "narx_best.pt"), map_location=DEVICE))

    y_true, y_pred, eoe = get_eoe(narx, X_w, y_w, scaler_y, device=DEVICE)
    disc_feats = build_raw_telemetry_features(y_true, raw_detect_w)  # [discrepancy, hf_ratio, entropy]
    discrepancy = disc_feats[:, 0]

    feat2 = np.column_stack([eoe, discrepancy]).astype(np.float32)  # (N, 2)
    return feat2, sid_w, t_w


def train(df_train: pd.DataFrame, batch_size: int = BATCH_SIZE):
    os.makedirs(CKPT_DIR, exist_ok=True)
    _enable_gpu_perf()

    narx_ckpt = os.path.join(CKPT_DIR, "narx_best.pt")
    if not os.path.exists(narx_ckpt):
        print("[ERROR] checkpoints/narx_best.pt not found. Stage 2 v2 needs EoE, "
              "which needs a trained NARX. Run `python -m src.train.train` first.")
        sys.exit(1)

    print("[INFO] Computing [EoE, discrepancy] stream from trained NARX (clean data only)...")
    feat2, session_ids, t_pos = _build_eoe_discrepancy_stream(df_train)

    scaler = MinMaxScaler()
    feat2_sc = scaler.fit_transform(feat2).astype(np.float32)

    contexts, targets, _, _ = build_masked_context_windows(
        feat2_sc, session_ids, window_radius=WINDOW_RADIUS, max_sessions=None,
    )
    print(f"[INFO] Built {len(contexts):,} masked-context windows from clean training data")

    n = len(contexts)
    n_val = int(n * 0.15)
    n_train = n - n_val
    train_ds = MaskedContextDataset(contexts[:n_train], targets[:n_train])
    val_ds = MaskedContextDataset(contexts[n_train:], targets[n_train:])

    cuda = torch.cuda.is_available()
    num_workers = int(os.environ.get("DATALOADER_WORKERS", 4 if cuda else 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=cuda,
                               persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=cuda,
                             persistent_workers=num_workers > 0)

    model = MaskedContextGRU(window_radius=WINDOW_RADIUS, n_channels=N_CHANNELS, hidden_size=HIDDEN_SIZE).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    amp_scaler = torch.amp.GradScaler(DEVICE.type, enabled=cuda)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[INFO] Device     : {DEVICE}")
    print(f"[INFO] Model      : MaskedContextGRU-v2  window_radius={WINDOW_RADIUS}  "
          f"n_channels={N_CHANNELS}  hidden={HIDDEN_SIZE}")
    print(f"[INFO] Parameters : {n_params}\n")

    best_val_loss = float("inf")
    patience_ctr = 0

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, amp_scaler)
        val_loss = run_epoch(model, val_loader, criterion)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr = 0
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, "cascade_stage2_best.pt"))
        else:
            patience_ctr += 1

        if epoch % 5 == 0:
            print(f"Epoch {epoch:>4d}/{EPOCHS}  train={train_loss:.4e}  val={val_loss:.4e}  "
                  f"EarlyStop={patience_ctr}/{PATIENCE}")

        if patience_ctr >= PATIENCE:
            print(f"\n[INFO] Early stopping at epoch {epoch}.")
            break

    print(f"\n[INFO] Training finished in {time.time() - t0:.1f}s")
    print(f"[INFO] Best val MSE (scaled [EoE, discrepancy] units): {best_val_loss:.6e}")

    scaler_path = os.path.join(CKPT_DIR, "cascade_stage2_scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump({"feat2_scaler": scaler, "window_radius": WINDOW_RADIUS, "n_channels": N_CHANNELS}, f)
    print(f"[DONE] Best model : {os.path.join(CKPT_DIR, 'cascade_stage2_best.pt')}")
    print(f"[DONE] Scaler     : {scaler_path}")

    return model, scaler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    PROC_DIR = os.path.join(ROOT, "data", "processed")
    train_csv = os.path.join(PROC_DIR, "acn_train_clean.csv")

    if not os.path.exists(train_csv):
        print(
            "[ERROR] Preprocessed CSV not found.\n"
            "  Run `python src/data/preprocess_static.py` first."
        )
        sys.exit(1)

    df_train = pd.read_csv(train_csv)
    for col in ["connectionTime", "doneChargingTime", "modifiedAt", "requestedDeparture"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)

    train(df_train, batch_size=args.batch_size)
