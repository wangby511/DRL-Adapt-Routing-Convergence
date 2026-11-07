"""Run the reproducible adaptive routing convergence experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import OSPFRecomputeBaseline
from src.data_generator import GeneratorConfig, generate_dataset
from src.evaluation import compare_to_oracle, evaluate_policy, improvement_summary
from src.model import AdaptiveRoutingPolicy
from src.preprocessing import FEATURE_COLUMNS
from src.visualization import plot_action_distribution, plot_metric_comparison


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_dataset(GeneratorConfig(n_samples=1200, random_state=42))
    df.to_csv(output_dir / "synthetic_routing_events.csv", index=False)

    # Split manually to preserve raw feature scale for the simulator and model.
    train_df = df.sample(frac=0.70, random_state=42)
    test_df = df.drop(train_df.index).copy()
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    baseline = OSPFRecomputeBaseline()
    baseline_actions = baseline.predict(len(test_df))

    adaptive = AdaptiveRoutingPolicy(random_state=42)
    adaptive.fit(train_df[FEATURE_COLUMNS])
    adaptive_actions = adaptive.predict(test_df[FEATURE_COLUMNS])

    baseline_metrics = evaluate_policy(test_df, baseline_actions, "OSPF recompute baseline")
    adaptive_metrics = evaluate_policy(test_df, adaptive_actions, "Adaptive reward policy")
    oracle_metrics = evaluate_policy(test_df, test_df["best_action"], "Oracle best action")

    results = pd.DataFrame([baseline_metrics, adaptive_metrics, oracle_metrics])
    results.to_csv(output_dir / "metrics_summary.csv", index=False)

    action_match = compare_to_oracle(test_df["best_action"], adaptive_actions)
    improvements = improvement_summary(baseline_metrics, adaptive_metrics)

    pd.Series(improvements).to_csv(output_dir / "improvement_summary.csv")
    pd.Series(adaptive_actions, name="adaptive_action").to_csv(output_dir / "adaptive_actions.csv", index=False)

    plot_metric_comparison(results, output_dir)
    plot_action_distribution(pd.Series(adaptive_actions), output_dir)

    print("\n=== Policy metrics ===")
    print(results.round(4).to_string(index=False))
    print("\n=== Improvements over baseline ===")
    for key, value in improvements.items():
        print(f"{key}: {value:.2f}%")
    print("\n=== Oracle-action match ===")
    print(f"accuracy: {action_match['oracle_action_accuracy']:.3f}")
    print("\nDetailed outputs saved to:", output_dir)


if __name__ == "__main__":
    main()
