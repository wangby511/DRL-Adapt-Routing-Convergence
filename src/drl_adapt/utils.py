"""Utility helpers for DRL-Adapt."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class EpisodeStats:
    episode: int
    total_reward: float
    conv_time_s: float
    overhead: float
    flaps: float
    steps: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "episode": self.episode,
            "total_reward": self.total_reward,
            "conv_time_s": self.conv_time_s,
            "overhead": self.overhead,
            "flaps": self.flaps,
            "steps": self.steps,
        }
