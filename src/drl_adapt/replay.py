"""Prioritized experience replay buffer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Transition = Tuple[Dict[str, np.ndarray], int, float, Dict[str, np.ndarray], bool]


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float, seed: int = 0):
        self.capacity = capacity
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.pos = 0
        self.size = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.storage: List[Optional[Transition]] = [None] * capacity

    def add(self, transition: Transition) -> None:
        max_prio = float(self.priorities[: self.size].max()) if self.size > 0 else 1.0
        self.storage[self.pos] = transition
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, beta: float
    ) -> Tuple[List[Any], np.ndarray, np.ndarray]:
        if self.size == 0:
            raise ValueError("Cannot sample from empty buffer.")
        prios = self.priorities[: self.size]
        probs = prios ** self.alpha
        probs = probs / probs.sum()
        indices = self.rng.choice(self.size, batch_size, p=probs)
        samples = [self.storage[idx] for idx in indices]
        weights = (self.size * probs[indices]) ** (-beta)
        weights = weights / weights.max()
        return samples, indices, weights.astype(np.float32)

    def update_priorities(
        self, indices: Sequence[int] | np.ndarray, priorities: Sequence[float] | np.ndarray
    ) -> None:
        for idx, prio in zip(indices, priorities):
            self.priorities[int(idx)] = float(prio)

    def __len__(self) -> int:
        return self.size
