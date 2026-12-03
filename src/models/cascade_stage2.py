"""
Cascade Stage 2 — Masked Bidirectional Context Predictor  (v2)
─────────────────────────────────────────────────────────────────
v2 fixes a real bug found in v1 on real data (findings.md Section 11.7): v1
reconstructed the raw pooled CURRENT sequence, but `inject_fdi_attacks()`
only perturbs the *reported* target as a post-hoc scalar offset — it never
touches raw telemetry at all. So v1's reconstruction task had zero
relationship to the attack label (confirmed empirically: the calibrated
threshold collapsed to ~1700x smaller than typical clean error, i.e. Stage 2
was confirming almost everything Stage 1 flagged, not actually filtering).

v2 reconstructs `[EoE, physics-discrepancy]` per bin instead — both DO
respond to the attack, since both are computed from the (possibly attacked)
reported value. Window: `2*window_radius+1` consecutive 5-minute bins, one
timestep per bin, `n_channels` features per timestep. The CENTER bin's
values are masked and predicted from bidirectional context on both sides.

Trade-off, stated honestly: this gives up v1's within-bin (sub-5-minute)
resolution — EoE/discrepancy are bin-level scalars, there's nothing to pool
sub-bin anymore. Recovering genuine sub-5-minute attack visibility needs the
attack SIMULATOR itself to corrupt part of a bin, not just this model — a
distinct, bigger piece of future work (findings.md Section 11.7), not
silently dropped, just out of scope for this fix.
"""

import torch
import torch.nn as nn


class MaskedContextGRU(nn.Module):
    def __init__(self, window_radius: int = 2, n_channels: int = 2, hidden_size: int = 4):
        super().__init__()
        self.window_radius = window_radius
        self.n_channels = n_channels
        self.seq_len = 2 * window_radius + 1
        self.center = window_radius

        self.gru = nn.GRU(
            input_size=n_channels, hidden_size=hidden_size, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.head = nn.Linear(hidden_size * 2, n_channels)

    def mask_center(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, n_channels). Zero out the center bin's values."""
        x = x.clone()
        x[:, self.center, :] = 0.0
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, n_channels), center already masked by the caller."""
        out, _ = self.gru(x)                  # (batch, seq_len, 2*hidden)
        center_out = out[:, self.center, :]    # (batch, 2*hidden)
        return self.head(center_out)           # (batch, n_channels)


if __name__ == "__main__":
    model = MaskedContextGRU(window_radius=2, n_channels=2, hidden_size=4)
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    dummy = torch.randn(8, model.seq_len, model.n_channels)
    dummy_masked = model.mask_center(dummy)
    out = model(dummy_masked)
    print(f"Input shape : {dummy_masked.shape}")
    print(f"Output shape: {out.shape}  (expect (8, {model.n_channels}))")
