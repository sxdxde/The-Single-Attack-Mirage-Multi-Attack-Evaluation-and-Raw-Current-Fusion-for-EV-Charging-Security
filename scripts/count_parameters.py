"""
Print the trainable-parameter count of every estimator, from the instantiated
models and, when present, from the seed-42 checkpoints. Paper Table IV values:
NARX 181, FNN 161, Fusion-NARX 221, Fusion-FNN 201, Attention-BiLSTM ~538,000.

    python scripts/count_parameters.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.models.narx import NARXNet
from src.models.fnn import FNNNet
from src.models.fusion_narx import FusionNARXNet
from src.models.fusion_fnn import FusionFNNNet
from src.models.attention_bilstm import AttentionBiLSTM

count = lambda m: sum(p.numel() for p in m.parameters())
models = {
    "NARX (16 in, 10 hidden)":        (NARXNet(16, 10), "narx_best_seed42.pt"),
    "FNN (14 in, 10 hidden)":         (FNNNet(14, 10), "fnn_best_seed42.pt"),
    "Fusion-NARX (16 + 8 in)":        (FusionNARXNet(16, 8, 10, 4), "fusion_narx_best_seed42.pt"),
    "Fusion-FNN (14 + 8 in)":         (FusionFNNNet(14, 8, 10, 4), "fusion_fnn_best_seed42.pt"),
    "Attention-BiLSTM (7 feat, 4 steps)": (AttentionBiLSTM(n_features=7, seq_len=4, hidden_size=128, num_layers=2, dropout=0.3), None),
}
print(f"{'model':<38}{'instantiated':>14}{'checkpoint':>12}")
for name, (m, ck) in models.items():
    path = os.path.join(ROOT, "checkpoints", ck) if ck else None
    c = sum(v.numel() for v in torch.load(path, map_location="cpu").values()) if path and os.path.exists(path) else "-"
    print(f"{name:<38}{count(m):>14,}{c:>12}")
