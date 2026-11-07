"""Synthetic network event generator for adaptive routing convergence research.

The generator creates lightweight but realistic topology-disruption records.
Each row represents one routing disturbance in a backbone-like network: a link
failure, traffic burst, or congestion event. The target outcomes are produced
by a transparent simulator so experiments remain reproducible and do not require
private network telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic routing incidents."""

    n_samples: int = 1200
    random_state: int = 42
    min_nodes: int = 25
    max_nodes: int = 120


ACTIONS: Tuple[str, ...] = (
    "ospf_recompute",          # standard shortest-path reconvergence
    "hold_down_stabilized",    # conservative dampening to avoid oscillation
    "traffic_aware_reroute",   # reroute using congestion-aware penalties
    "adaptive_probe_reroute",  # fast probing with rollback when unstable
)


def _softplus(x: np.ndarray | float) -> np.ndarray | float:
    return np.log1p(np.exp(x))


def simulate_action_outcome(row: pd.Series | Dict[str, float], action: str) -> Dict[str, float]:
    """Return simulated convergence metrics for a candidate routing action.

    The equations encode plausible relationships: larger networks, higher churn,
    heavy traffic, and low redundancy increase convergence time and packet loss.
    Actions trade off speed, stability, and congestion awareness.
    """

    n_nodes = float(row["n_nodes"])
    avg_degree = float(row["avg_degree"])
    traffic_intensity = float(row["traffic_intensity"])
    link_utilization = float(row["link_utilization"])
    failure_severity = float(row["failure_severity"])
    route_churn = float(row["route_churn"])
    redundancy = float(row["path_redundancy"])

    scale = np.log1p(n_nodes) * (1.0 + failure_severity + 0.75 * route_churn)
    congestion = _softplus(3.5 * (link_utilization - 0.65))
    fragility = (1.0 / max(redundancy, 0.15)) + (1.0 / max(avg_degree, 1.0))

    if action == "ospf_recompute":
        convergence = 1.8 * scale + 7.5 * congestion + 2.8 * fragility
        loss = 0.020 + 0.055 * failure_severity + 0.035 * congestion + 0.010 * route_churn
    elif action == "hold_down_stabilized":
        convergence = 2.35 * scale + 4.1 * congestion + 1.6 * fragility
        loss = 0.015 + 0.040 * failure_severity + 0.018 * congestion + 0.004 * route_churn
    elif action == "traffic_aware_reroute":
        convergence = 1.45 * scale + 3.0 * congestion + 2.2 * fragility + 2.0 * traffic_intensity
        loss = 0.012 + 0.030 * failure_severity + 0.012 * congestion + 0.008 * route_churn
    elif action == "adaptive_probe_reroute":
        instability_penalty = 10.0 * max(0.0, route_churn - 0.55) ** 2
        convergence = 1.20 * scale + 2.8 * congestion + 2.0 * fragility + instability_penalty
        loss = 0.010 + 0.028 * failure_severity + 0.014 * congestion + 0.020 * max(0.0, route_churn - 0.55)
    else:
        raise ValueError(f"Unknown action: {action}")

    sla_violation = float(convergence > 18.0 or loss > 0.075)
    reward = -(convergence + 65.0 * loss + 8.0 * sla_violation)
    return {
        "action": action,
        "convergence_time": float(convergence),
        "packet_loss": float(min(max(loss, 0.0), 0.35)),
        "sla_violation": sla_violation,
        "reward": float(reward),
    }


def generate_dataset(config: GeneratorConfig = GeneratorConfig()) -> pd.DataFrame:
    """Generate synthetic routing disturbance records with oracle best actions."""

    rng = np.random.default_rng(config.random_state)
    records: List[Dict[str, float | str]] = []

    for event_id in range(config.n_samples):
        n_nodes = int(rng.integers(config.min_nodes, config.max_nodes + 1))
        avg_degree = float(rng.uniform(2.2, 6.5))
        edge_density = avg_degree / max(n_nodes - 1, 1)
        traffic_intensity = float(rng.beta(2.0, 2.8))
        link_utilization = float(np.clip(rng.normal(0.42 + 0.45 * traffic_intensity, 0.12), 0.05, 0.98))
        failure_severity = float(rng.beta(1.4, 5.0))
        route_churn = float(np.clip(rng.normal(0.20 + 0.65 * failure_severity + 0.15 * traffic_intensity, 0.14), 0.0, 1.0))
        path_redundancy = float(np.clip((avg_degree - 1.6) / 5.2 + rng.normal(0, 0.08), 0.15, 1.25))
        control_plane_delay = float(np.clip(rng.normal(18 + 65 * route_churn + 20 * failure_severity, 8), 3, 140))

        base = {
            "event_id": event_id,
            "n_nodes": n_nodes,
            "avg_degree": avg_degree,
            "edge_density": edge_density,
            "traffic_intensity": traffic_intensity,
            "link_utilization": link_utilization,
            "failure_severity": failure_severity,
            "route_churn": route_churn,
            "path_redundancy": path_redundancy,
            "control_plane_delay_ms": control_plane_delay,
        }

        outcomes = [simulate_action_outcome(base, action) for action in ACTIONS]
        best = max(outcomes, key=lambda x: x["reward"])
        baseline = simulate_action_outcome(base, "ospf_recompute")
        records.append({
            **base,
            "best_action": best["action"],
            "oracle_convergence_time": best["convergence_time"],
            "oracle_packet_loss": best["packet_loss"],
            "baseline_convergence_time": baseline["convergence_time"],
            "baseline_packet_loss": baseline["packet_loss"],
        })

    return pd.DataFrame.from_records(records)


def save_dataset(output_path: str | Path, config: GeneratorConfig = GeneratorConfig()) -> Path:
    """Generate and save a CSV dataset."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(config)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_dataset(Path("outputs") / "synthetic_routing_events.csv")
