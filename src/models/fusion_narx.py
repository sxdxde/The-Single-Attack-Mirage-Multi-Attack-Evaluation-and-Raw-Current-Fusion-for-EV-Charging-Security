"""
Fusion-NARX — Two-Modality Estimator (findings.md Section 13)
─────────────────────────────────────────────────────────────────
Modality A: the existing NARX exogenous+endogenous window (reported/
aggregated session data) — same information NARX/BiLSTM/FNN already use.

Modality B: past-window raw-~4s-telemetry SUMMARY features (never the
current bin — see dataset.py's build_fusion_windows_per_session docstring
for why that boundary matters). This modality is never touched by the
attack simulator, so it can't tell the model an attack is happening — the
hypothesis being tested is narrower: does seeing it make the underlying
CLEAN-DATA regression more accurate, tightening the noise floor the
downstream detector calibrates against, and so indirectly reducing false
positives (findings.md Section 11's cascade work showed the detector side
is saturated; this tests the estimator side instead).

Small two-branch architecture: each modality gets its own tiny hidden
layer, concatenated before a linear output head — deliberately not a single
larger MLP over the concatenated raw inputs, so branch A's capacity stays
comparable to plain NARX's hidden layer regardless of what's fed to branch B.
"""

import torch
import torch.nn as nn


class FusionNARXNet(nn.Module):
    def __init__(self, input_size_a: int, input_size_b: int,
                 hidden_size_a: int = 10, hidden_size_b: int = 4):
        super().__init__()
        self.input_size_a = input_size_a
        self.input_size_b = input_size_b

        self.branch_a = nn.Sequential(nn.Linear(input_size_a, hidden_size_a), nn.Sigmoid())
        self.branch_b = nn.Sequential(nn.Linear(input_size_b, hidden_size_b), nn.Sigmoid())
        self.head = nn.Linear(hidden_size_a + hidden_size_b, 1)

        self._init_weights()

    def _init_weights(self):
        for m in [self.branch_a[0], self.branch_b[0], self.head]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        h_a = self.branch_a(x_a)
        h_b = self.branch_b(x_b)
        return self.head(torch.cat([h_a, h_b], dim=1))


if __name__ == "__main__":
    model = FusionNARXNet(input_size_a=16, input_size_b=8)
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    xa = torch.randn(8, 16)
    xb = torch.randn(8, 8)
    out = model(xa, xb)
    print(f"Output shape: {out.shape}  (expect (8, 1))")
