"""
Feedforward Neural Network (FNN) — Traditional Baseline
─────────────────────────────────────────────────────────────────
This is the baseline the base paper (Basumatary et al., IEEE T-TE
2025) compares NARX against: the same sigmoid activation, one
hidden layer, ten neurons — but with NO autoregressive feedback.
It sees only exogenous inputs (built with my=0 in build_datasets),
so any advantage NARX/BiLSTM show over it isolates the value of
modelling within-session temporal memory.
"""

import torch
import torch.nn as nn


class FNNNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Sigmoid(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == "__main__":
    model = FNNNet(input_size=14, hidden_size=10)
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    dummy = torch.randn(8, 14)
    print("Output shape:", model(dummy).shape)
