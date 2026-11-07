"""Lightweight adaptive routing policy model.

This module implements a contextual reinforcement-learning approximation using
scikit-learn. For each candidate routing action, the model learns a reward
estimator from simulated counterfactual outcomes, then selects the action with
the highest predicted reward for a new network event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.data_generator import ACTIONS, simulate_action_outcome
from src.preprocessing import FEATURE_COLUMNS


@dataclass
class AdaptiveRoutingPolicy:
    """Contextual reward model for adaptive routing action selection."""

    random_state: int = 42
    n_estimators: int = 120
    min_samples_leaf: int = 4

    def __post_init__(self) -> None:
        self.models: Dict[str, RandomForestRegressor] = {
            action: RandomForestRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state,
                n_jobs=-1,
            )
            for action in ACTIONS
        }

    def fit(self, X: pd.DataFrame) -> "AdaptiveRoutingPolicy":
        """Train one reward estimator per action using simulator feedback."""

        raw_features = X[FEATURE_COLUMNS].copy()
        for action, model in self.models.items():
            rewards = []
            for _, row in raw_features.iterrows():
                rewards.append(simulate_action_outcome(row, action)["reward"])
            model.fit(raw_features, np.array(rewards))
        return self

    def predict(self, X: pd.DataFrame) -> List[str]:
        """Select the action with highest predicted reward for each event."""

        raw_features = X[FEATURE_COLUMNS].copy()
        reward_matrix = np.column_stack([
            self.models[action].predict(raw_features) for action in ACTIONS
        ])
        best_idx = np.argmax(reward_matrix, axis=1)
        return [ACTIONS[i] for i in best_idx]

    def predict_rewards(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return predicted reward table for interpretability."""

        return pd.DataFrame({
            action: self.models[action].predict(X[FEATURE_COLUMNS]) for action in ACTIONS
        }, index=X.index)
