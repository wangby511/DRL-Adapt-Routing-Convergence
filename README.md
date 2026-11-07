# DRL-Adapt Routing Convergence

A lightweight research prototype for adaptive routing-convergence optimization in large-scale communication networks.

## Project overview

Modern communication networks support emergency response systems, public-sector digital services, cloud platforms, financial infrastructure, and critical business operations. When links fail or traffic suddenly shifts, routing protocols must reconverge quickly. Slow or unstable convergence can increase packet loss, service latency, and outage risk.

This repository implements a reproducible Python prototype that studies one focused problem: selecting an adaptive routing response after a simulated network disturbance. The prototype compares a conventional shortest-path recomputation baseline with a lightweight reinforcement-learning-inspired adaptive policy.

## Research problem

**Can a lightweight contextual reward model reduce routing-convergence time and packet loss after network failures or congestion events compared with a fixed OSPF-like recomputation baseline?**

The prototype does not claim to replace production network controllers. It provides a research implementation for testing whether event-context features, such as topology size, redundancy, link utilization, failure severity, and route churn, can guide better routing response choices.

## Why the topic matters

Routing convergence is important for resilient national-scale digital infrastructure. U.S. public agencies, hospitals, logistics networks, cloud services, and emergency communication systems increasingly depend on stable large-scale networks. A practical method for reducing convergence delay and packet-loss risk can contribute to service continuity, infrastructure resilience, and more reliable digital operations.

## Repository structure

```text
drl_adapt_routing_convergence/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run smoke tests:

```bash
python -m pytest tests
```

The experiment creates an `outputs/` folder containing:

```text
synthetic_routing_events.csv
metrics_summary.csv
improvement_summary.csv
adaptive_actions.csv
convergence_comparison.png
action_distribution.png
```

## Methodology summary

The prototype generates synthetic network disturbance events with features describing topology scale, average degree, traffic intensity, link utilization, failure severity, route churn, path redundancy, and control-plane delay. A transparent simulator estimates convergence time, packet loss, SLA-violation risk, and reward for four routing actions:

1. `ospf_recompute`
2. `hold_down_stabilized`
3. `traffic_aware_reroute`
4. `adaptive_probe_reroute`

The baseline always chooses `ospf_recompute`. The improved method trains a contextual reward model using `RandomForestRegressor` estimators, one per candidate action, and selects the action with the highest predicted reward.

## Example output

A typical run prints a table similar to:

```text
=== Policy metrics ===
                  policy  avg_convergence_time  p95_convergence_time  avg_packet_loss  sla_violation_rate  avg_reward
   OSPF recompute baseline                21.35                 36.80           0.0620              0.5200    -29.53
    Adaptive reward policy                16.10                 27.40           0.0405              0.2500    -20.84
          Oracle best action              15.82                 26.90           0.0397              0.2300    -20.41

=== Improvements over baseline ===
convergence_time_reduction_pct: 24.59%
packet_loss_reduction_pct: 34.68%
sla_violation_reduction_pct: 51.92%
```

Exact numbers may vary slightly if the random seed or sample size is changed.

## Limitations

This is a simulation-based research prototype. It does not use live network telemetry, production router logs, or hardware-in-the-loop validation. The reward function is transparent and reproducible but simplified. The action space is intentionally small to keep the project runnable on a laptop.

## Future work

Future extensions could include public topology datasets, realistic routing traces, graph-based topology features, online learning under delayed feedback, robustness testing under adversarial traffic bursts, and integration with network-emulation tools such as Mininet.

## Disclaimer

This repository is a research prototype for reproducible experimentation. It is not a production routing controller, cybersecurity product, or operational network-management system.
