"""Lightweight PyTorch model for composite health scoring."""

from __future__ import annotations

import torch
from torch import nn


class HealthScoreNet(nn.Module):
    """Small feed-forward network returning normalized health score in [0,1]."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    @torch.no_grad()
    def forward_score(
        self,
        speed: float,
        rpm: float,
        temp: float,
        voltage: float,
        throttle: float,
    ) -> float:
        """Compute health score without training (heuristic random-initialized prior)."""
        # Normalize to rough operating ranges before feeding network.
        x = torch.tensor(
            [[speed / 180.0, rpm / 7000.0, temp / 140.0, voltage / 15.0, throttle / 100.0]],
            dtype=torch.float32,
        )
        return float(self.network(x).item())
