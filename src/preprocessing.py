"""Preprocessing utilities for routing-convergence experiments."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS: List[str] = [
    "n_nodes",
    "avg_degree",
    "edge_density",
    "traffic_intensity",
    "link_utilization",
    "failure_severity",
    "route_churn",
    "path_redundancy",
    "control_plane_delay_ms",
]


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """Split data and standardize numerical features."""

    X = df[FEATURE_COLUMNS].copy()
    y = df["best_action"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLUMNS, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS, index=X_test.index)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
