"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(results: pd.DataFrame, output_dir: str | Path) -> Path:
    """Create a bar chart comparing policy-level metrics."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metric = "avg_convergence_time"
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(results["policy"], results[metric])
    ax.set_ylabel("Average convergence time (simulated seconds)")
    ax.set_title("Routing convergence by policy")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path = output_dir / "convergence_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_action_distribution(actions: pd.Series, output_dir: str | Path) -> Path:
    """Plot selected adaptive actions."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = actions.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values)
    ax.set_ylabel("Number of events")
    ax.set_title("Adaptive policy action distribution")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = output_dir / "action_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
