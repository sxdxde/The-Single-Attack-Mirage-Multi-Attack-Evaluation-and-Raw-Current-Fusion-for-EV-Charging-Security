"""
Fusion-FNN — Two-Modality Estimator, Bracket M (Section V-E.7 follow-up)
─────────────────────────────────────────────────────────────────
Tests the direct consequence of this paper's own mechanism claim: if
Fusion-NARX's F1 gain over plain NARX comes from Modality B's raw
sub-4-second telemetry channel rather than from endogenous memory
itself (Section V-E.7's "why Fusion-NARX leads Bracket T" argument),
the same channel, fused onto FNN's memoryless window instead of NARX's
memory-carrying one, should plausibly carry a similar benefit across
the bracket boundary.

Modality A: FNN's own exogenous-only window (my=0, no endogenous
feedback) — identical information FNN already uses, unchanged.

Modality B: the same past-window raw-telemetry summary features
Fusion-NARX's Modality B uses (see dataset.py's
build_fusion_windows_per_session; called here with my=0 instead of
my=2, which the function already supports generically).

Same two-branch architecture as FusionNARXNet, kept as a separate
class (rather than reusing FusionNARXNet with a smaller input_size_a)
to match this codebase's existing one-file-per-estimator convention
and keep checkpoint/reporting semantics unambiguous.
"""

import torch
import torch.nn as nn


class FusionFNNNet(nn.Module):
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
    model = FusionFNNNet(input_size_a=14, input_size_b=8)
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    xa = torch.randn(8, 14)
    xb = torch.randn(8, 8)
    out = model(xa, xb)
    print(f"Output shape: {out.shape}  (expect (8, 1))")
