"""Baseline routing policy.

The baseline represents conventional shortest-path reconvergence: after a link
failure or congestion event, recompute paths using a fixed routing policy without
learning from event context.
"""

from __future__ import annotations

from typing import Iterable, List


class OSPFRecomputeBaseline:
    """Always chooses the standard OSPF-like recomputation action."""

    action_name = "ospf_recompute"

    def predict(self, n: int | Iterable[object]) -> List[str]:
        """Return baseline action labels for n samples or an iterable of samples."""

        if isinstance(n, int):
            size = n
        else:
            size = len(list(n))
        return [self.action_name] * size
