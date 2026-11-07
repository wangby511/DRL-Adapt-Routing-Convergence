# Methodology

## Objective

The objective is to evaluate whether a lightweight adaptive policy can select better routing responses after network disturbances than a fixed shortest-path recomputation baseline.

## Synthetic event design

Each event represents a network disturbance such as a link failure, traffic burst, or route instability episode. The generator creates the following features:

- `n_nodes`: network size.
- `avg_degree`: average topology connectivity.
- `edge_density`: normalized connectivity.
- `traffic_intensity`: demand pressure.
- `link_utilization`: congestion level.
- `failure_severity`: disruption magnitude.
- `route_churn`: instability in route advertisements or path changes.
- `path_redundancy`: availability of alternate paths.
- `control_plane_delay_ms`: simulated control-plane delay.

The synthetic design avoids private network data while preserving plausible relationships between congestion, topology redundancy, failure severity, and reconvergence behavior.

## Candidate actions

The experiment evaluates four routing actions:

1. `ospf_recompute`: fixed shortest-path-style reconvergence.
2. `hold_down_stabilized`: conservative dampening to reduce oscillation.
3. `traffic_aware_reroute`: congestion-aware rerouting.
4. `adaptive_probe_reroute`: fast probing with rollback under unstable conditions.

## Baseline method

The baseline always chooses `ospf_recompute`. This represents a conventional static response that does not condition its behavior on event-level network context.

## Improved method

The improved method is a contextual reward policy. It trains one lightweight reward estimator per action using `RandomForestRegressor`. For a new event, the policy predicts the reward of each candidate action and selects the highest-reward action.

This design is inspired by reinforcement learning because it uses state, action, reward, and policy-selection concepts. It remains lightweight and reproducible because the reward model is trained with scikit-learn instead of heavy deep-learning frameworks.

## Reward function

The reward penalizes:

- convergence time,
- packet loss,
- SLA violation.

The simplified reward is:

```text
reward = -(convergence_time + 65 * packet_loss + 8 * sla_violation)
```

This encourages the policy to reduce both delay and service-impact risk.

## Evaluation metrics

The experiment reports:

- average convergence time,
- 95th-percentile convergence time,
- average packet loss,
- SLA-violation rate,
- average reward,
- percentage improvement over baseline,
- oracle-action match accuracy.

## Reproducibility

The default experiment uses a fixed random seed and generates all required data locally. Running `python experiments/run_experiment.py` should complete within a few minutes on a normal laptop.
