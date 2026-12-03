"""
LSTM Binary Classifier — Supervised Baseline
─────────────────────────────────────────────────────────────────
Mirrors the state-of-the-art baseline the base paper compares
against (Basnet & Ali, "Deep learning-based intrusion detection
system for electric vehicle charging station," SPIES 2020): an
LSTM trained directly as a binary attack/not-attack classifier,
rather than as an unsupervised energy estimator feeding a
downstream anomaly detector.

Unlike NARX/BiLSTM (trained only on clean data, label-free), this
model REQUIRES labelled attack examples during training — which is
exactly the practical disadvantage the base paper and this project
argue against. Included so the comparison table shows that
disadvantage empirically instead of only asserting it.

Input : (batch, seq_len, n_features + 1)   — exogenous features +
         the (possibly falsified) observed energy reading, broadcast
         across the window.
Output: (batch, 1) raw logits — use BCEWithLogitsLoss / sigmoid.
"""

import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        n_features: int,
        seq_len: int = 4,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len
        self.hidden_size = hidden_size

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)          # (batch, seq_len, hidden_size)
        last = out[:, -1, :]           # final timestep's hidden state
        return self.fc(self.dropout(last))   # (batch, 1) logits


if __name__ == "__main__":
    model = LSTMClassifier(n_features=8, seq_len=4)
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    dummy = torch.randn(8, 4, 8)
    print("Output shape:", model(dummy).shape)
