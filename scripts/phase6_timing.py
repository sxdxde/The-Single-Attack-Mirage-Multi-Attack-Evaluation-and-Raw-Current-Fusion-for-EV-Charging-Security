"""
Phase 6.2 audit: measured wall-clock timing table (training epoch time +
inference latency per sample) for NARX, Fusion-NARX, FNN, Fusion-FNN,
Attention-BiLSTM — to substantiate the "negligible added cost" claim in
Section IV-G with real numbers instead of asymptotic complexity alone.

This does NOT retrain anything. It:
  1. Loads each model's already-existing checkpoint.
  2. Times 1000 forward passes (batch size 1, the realistic per-timestep
     online-detection scenario) on whatever device is available (cuda if
     present, else cpu — reports which).
  3. Separately, greps existing *_train.log files for the "Training
     finished in Xs" line each train_*.py script already prints, so no
     training is re-run to get epoch/total training time.

Run from project root (~/FDI), same conda env used for training:
    python scripts/phase6_timing.py

Checkpoints: every self-supervised estimator is loaded from its seed-42
checkpoint (`*_best_seed42.pt`), the same one Table IV / Figs. 3-6 use. The
earlier version of this script looked for unsuffixed `fusion_fnn_best.pt`,
which never existed (only seeded Fusion-FNN checkpoints do), so the
Fusion-FNN latency row could not be produced.
"""
import os
import time
import torch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

import sys
sys.path.insert(0, ROOT)
from src.models.narx import NARXNet
from src.models.fnn import FNNNet
from src.models.fusion_narx import FusionNARXNet
from src.models.fusion_fnn import FusionFNNNet
from src.models.attention_bilstm import AttentionBiLSTM  # adjust class name if different

N_TRIALS = 1000
N_REPEATS = int(os.environ.get("TIMING_REPEATS", "1"))  # >1: report median/min over repeated 1000-pass blocks (shared GPU is noisy)


def _one_block(model, x, n):
    with torch.no_grad():
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            model(*x) if isinstance(x, tuple) else model(x)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    return (t1 - t0) / n * 1000.0  # ms per sample
def time_forward(model, make_input, n=N_TRIALS):
    model.eval().to(DEVICE)
    x = make_input()
    with torch.no_grad():
        for _ in range(10):  # warmup
            model(*x) if isinstance(x, tuple) else model(x)
    blocks = [_one_block(model, x, n) for _ in range(N_REPEATS)]
    return float(np.median(blocks)), float(np.min(blocks)), float(np.max(blocks))
def try_load(path, model):
    if not os.path.exists(path):
        print(f"[SKIP] {path} not found")
        return None
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model


results = {}

# --- NARX: 16-dim input (14 exogenous + 2 endogenous), 10 hidden ---
m = try_load(os.path.join(CKPT_DIR, "narx_best_seed42.pt"), NARXNet(16, 10))
if m:
    results["NARX"] = time_forward(m, lambda: torch.randn(1, 16, device=DEVICE))

# --- FNN: 14-dim input (no endogenous), 10 hidden ---
m = try_load(os.path.join(CKPT_DIR, "fnn_best_seed42.pt"), FNNNet(14, 10))
if m:
    results["FNN"] = time_forward(m, lambda: torch.randn(1, 14, device=DEVICE))

# --- Fusion-NARX: Modality A 16-dim, Modality B 8-dim ---
m = try_load(os.path.join(CKPT_DIR, "fusion_narx_best_seed42.pt"), FusionNARXNet(16, 8, 10, 4))
if m:
    results["Fusion-NARX"] = time_forward(
        m, lambda: (torch.randn(1, 16, device=DEVICE), torch.randn(1, 8, device=DEVICE)))

# --- Fusion-FNN: Modality A 14-dim, Modality B 8-dim ---
m = try_load(os.path.join(CKPT_DIR, "fusion_fnn_best_seed42.pt"), FusionFNNNet(14, 8, 10, 4))
if m:
    results["Fusion-FNN"] = time_forward(
        m, lambda: (torch.randn(1, 14, device=DEVICE), torch.randn(1, 8, device=DEVICE)))

# --- Attention-BiLSTM: n_features=7 (train_bilstm.py default), seq_len=4 ---
try:
    m = try_load(os.path.join(CKPT_DIR, "bilstm_best.pt"), AttentionBiLSTM(n_features=7))
    if m:
        results["Attention-BiLSTM"] = time_forward(
            m, lambda: torch.randn(1, 4, 7, device=DEVICE))
except Exception as e:
    print(f"[SKIP] Attention-BiLSTM: {e}")

print(f"\nDevice: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == 'cuda' else ''))
print(f"{N_REPEATS} repeat(s) of {N_TRIALS} batch-size-1 forward passes; reporting median [min, max] ms/sample")
print(f"{'Model':<16}{'median':>10}{'min':>10}{'max':>10}")
for name, (med, lo, hi) in results.items():
    print(f"{name:<16}{med:>10.4f}{lo:>10.4f}{hi:>10.4f}")

print("\n--- Training time, extracted from existing logs (no retraining) ---")
os.system(
    "grep -H 'Training finished in' narx_train.log fnn_train.log "
    "fusion_narx_train.log bilstm_train.log 2>/dev/null"
)
print(
    "\nIf fusion_fnn_train*.log lines are needed too, check "
    "logs/fusion_fnn_sweep/train_fusion_fnn_seed*.log (any one seed is "
    "representative -- all 30 use identical architecture/hyperparameters)."
)
