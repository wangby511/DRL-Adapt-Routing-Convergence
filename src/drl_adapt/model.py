"""Dueling Double DQN neural network architecture for DRL-Adapt."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class EventEncoder(nn.Module):
    """1D-CNN encoder over temporal event-stream bins."""

    def __init__(self, event_types: int, bins: int, hidden_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(event_types, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.activation = nn.ReLU()

    def forward(self, event_bins: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.conv1(event_bins))
        x = self.activation(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return x


class DuelingDQN(nn.Module):
    """Dueling Q-network with max-advantage aggregation."""

    def __init__(
        self,
        event_types: int,
        bins: int,
        other_dim: int,
        hidden_dim: int,
        action_dim: int,
    ):
        super().__init__()
        self.event_encoder = EventEncoder(event_types, bins, hidden_dim)
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim + other_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.adv_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, event_bins: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        event_feats = self.event_encoder(event_bins)
        x = torch.cat([event_feats, other], dim=-1)
        x = self.shared(x)
        value = self.value_stream(x)
        adv = self.adv_stream(x)
        q = value + (adv - adv.max(dim=1, keepdim=True).values)
        return q

    def act(self, inputs: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        event_bins, other = inputs
        with torch.no_grad():
            q_values = self.forward(event_bins, other)
            return q_values.argmax(dim=1)
