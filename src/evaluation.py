"""Evaluation utilities for routing-convergence policies."""

from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from src.data_generator import simulate_action_outcome


def evaluate_policy(df: pd.DataFrame, predicted_actions: Iterable[str], policy_name: str) -> Dict[str, float | str]:
    """Compute routing metrics for a set of predicted actions."""

    outcomes: List[Dict[str, float | str]] = []
    for (_, row), action in zip(df.iterrows(), predicted_actions):
        result = simulate_action_outcome(row, str(action))
        outcomes.append(result)

    out = pd.DataFrame(outcomes)
    return {
        "policy": policy_name,
        "avg_convergence_time": float(out["convergence_time"].mean()),
        "p95_convergence_time": float(out["convergence_time"].quantile(0.95)),
        "avg_packet_loss": float(out["packet_loss"].mean()),
        "sla_violation_rate": float(out["sla_violation"].mean()),
        "avg_reward": float(out["reward"].mean()),
    }


def compare_to_oracle(y_true: pd.Series, y_pred: Iterable[str]) -> Dict[str, object]:
    """Measure how often the learned policy matches the oracle best action."""

    y_pred_list = list(y_pred)
    return {
        "oracle_action_accuracy": float(accuracy_score(y_true, y_pred_list)),
        "classification_report": classification_report(y_true, y_pred_list, zero_division=0),
    }


def improvement_summary(baseline: Dict[str, float], adaptive: Dict[str, float]) -> Dict[str, float]:
    """Calculate percentage improvements over baseline."""

    def pct_drop(base: float, new: float) -> float:
        return 100.0 * (base - new) / base if base else 0.0

    return {
        "convergence_time_reduction_pct": pct_drop(
            float(baseline["avg_convergence_time"]), float(adaptive["avg_convergence_time"])
        ),
        "packet_loss_reduction_pct": pct_drop(
            float(baseline["avg_packet_loss"]), float(adaptive["avg_packet_loss"])
        ),
        "sla_violation_reduction_pct": pct_drop(
            float(baseline["sla_violation_rate"]), float(adaptive["sla_violation_rate"])
        ),
    }
