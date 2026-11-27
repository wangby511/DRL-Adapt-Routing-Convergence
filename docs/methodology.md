# Methodology

## Overview

This repository provides two levels of modeling for adaptive routing-convergence optimization after network disturbances:

1. **Full Sequential MDP Architecture (`src/drl_adapt/`)** — PyTorch **Dueling Double DQN (`D3QN`)** with 1D-CNN event-stream encoding, graph-theoretic topology features, safety-constrained timer/weight control, and prioritized experience replay (`PER`).
2. **Lightweight Contextual Reward Policy (`src/*.py`)** — `scikit-learn` **Random Forest** counterfactual reward estimation over high-level routing response strategies.

---

## Approach 1: Full DRL-Adapt MDP Framework (`src/drl_adapt/`)

### MDP Formulation
- **State Space**: Concatenates three feature groups:
  1. **Event-stream encoding**: Temporal window partitioned into `k = 10` bins across `4` event types, processed by a two-layer `Conv1d` + global adaptive pooling module (`EventEncoder`), alongside aggregate window count, update rate, and variance.
  2. **Topological features**: Computed on dense `NetworkX` graphs (`50–200` nodes), capturing average shortest-path length, diameter, average clustering coefficient, and proximity-weighted betweenness vulnerability around failed nodes.
  3. **Protocol state & momentum features**: Normalized `hello` interval, `dead` interval, routing `weight`, and recent parameter deltas (`delta_hello`, `delta_dead`).
- **Action Space & Safety Constraints**:
  - Multiplicative adjustments to `hello` and `dead` timers (`{0.5, 0.75, 1.0, 1.25, 1.5}`) combined with additive routing weight adjustments (`{-0.1, 0.0, 0.1}`), yielding `75` discrete actions.
  - Hard safety guards enforce timer bounds, `dead >= 3 * hello`, and a minimum stabilization cooldown (`min_stable_steps`) between consecutive parameter updates.
- **Multi-Objective Reward**:
  At convergence completion (or timeout), the terminal reward penalizes normalized convergence time, control-plane CPU/bandwidth overhead, and route flaps / excessive instability across four failure categories (`link`, `node`, `multi`, `cascade`).
- **D3QN with Max-Advantage Aggregation & PER**:
  - Uses Double Q-learning targets to mitigate Q-value overestimation.
  - Decomposes $Q(s, a)$ into state value $V(s)$ and action advantage $A(s, a)$ with max-based normalization:
    $$Q(s, a) = V(s) + \left(A(s, a) - \max_{a'} A(s, a')\right)$$
  - Samples transitions proportionally to TD-error priorities with annealed importance-sampling weights.

---

## Approach 2: Lightweight Contextual Reward Policy (`src/*.py`)

### Synthetic Event Design
Each event represents a single network disturbance with nine features (`n_nodes`, `avg_degree`, `edge_density`, `traffic_intensity`, `link_utilization`, `failure_severity`, `route_churn`, `path_redundancy`, `control_plane_delay_ms`).

### Candidate Actions & Baseline
Evaluates four abstract routing actions:
1. `ospf_recompute`: fixed shortest-path-style reconvergence (static baseline).
2. `hold_down_stabilized`: conservative dampening to reduce oscillation.
3. `traffic_aware_reroute`: congestion-aware rerouting.
4. `adaptive_probe_reroute`: fast probing with rollback under unstable conditions.

### Contextual Forest Policy & Reward
Trains one `RandomForestRegressor` per candidate action on counterfactual simulator rewards:
$$\text{reward} = -\left(\text{convergence\_time} + 65 \cdot \text{packet\_loss} + 8 \cdot \text{sla\_violation}\right)$$
At inference time, selects the action with highest predicted reward and evaluates convergence time, 95th-percentile convergence time, packet loss, SLA-violation rate, and oracle-action accuracy.
