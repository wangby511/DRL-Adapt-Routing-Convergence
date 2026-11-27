# DRL-Adapt Routing Convergence

A reproducible research repository for adaptive routing-convergence optimization in large-scale communication networks, accompanying the **DRL-Adapt** framework (*IEEE Open Journal of the Computer Society*, 2026).

## Project overview

Modern communication networks support emergency response systems, public-sector digital services, cloud platforms, financial infrastructure, and critical business operations. When links fail or traffic suddenly shifts, routing protocols must reconverge quickly. Slow or unstable convergence can increase packet loss, service latency, and outage risk.

This repository provides **two complementary implementations** for adaptive routing convergence optimization:

1. **Full DRL-Adapt MDP Framework (`PyTorch` D3QN + `NetworkX`)** — Implements the sequential Markov Decision Process (MDP) architecture from the DRL-Adapt paper: 1D-CNN event-stream temporal bin encoding, graph-theoretic topological vulnerability features, protocol parameter momentum features, safety-constrained multiplicative Hello/Dead timer and weight adjustments, and a **Dueling Double DQN (`D3QN`)** agent with max-advantage aggregation and **Prioritized Experience Replay (`PER`)**.
2. **Lightweight Contextual Reward Policy (`scikit-learn` Random Forest)** — A fast, counterfactual contextual-bandit baseline using `RandomForestRegressor` estimators to compare adaptive routing action selection against a static OSPF-like recomputation policy and an oracle upper bound.

## Repository structure

```text
DRL-Adapt-Routing-Convergence/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    # Approach 1: Lightweight scikit-learn Random Forest prototype
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
    # Approach 2: Full PyTorch D3QN + NetworkX MDP architecture
    drl_adapt/
      __init__.py
      config.py
      features.py
      env.py
      model.py
      replay.py
      agent.py
      train.py
      eval.py
      utils.py
  experiments/
    run_experiment.py      # Run scikit-learn Random Forest experiment
    run_drl_train.py       # Train PyTorch DRL-Adapt D3QN agent
    run_drl_eval.py        # Evaluate trained PyTorch DRL-Adapt D3QN agent
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py          # Smoke tests for scikit-learn prototype
    test_drl_adapt.py      # Unit & smoke tests for PyTorch D3QN package
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

### 1. Full DRL-Adapt Architecture (PyTorch D3QN)

Train the Dueling Double DQN agent with prioritized replay:

```bash
python experiments/run_drl_train.py --episodes 400 --outdir outputs/drl_adapt
```

Evaluate the trained checkpoint in greedy inference mode:

```bash
python experiments/run_drl_eval.py --model outputs/drl_adapt/drl_adapt_d3qn.pt --episodes 20 --outdir outputs/drl_adapt
```

Outputs saved to `outputs/drl_adapt/`:
- `train_stats.json`: Episode-by-episode reward, convergence time, control overhead, and route flap metrics.
- `drl_adapt_d3qn.pt`: Trained `DuelingDQN` weights.
- `eval_results.json`: Deterministic evaluation metrics across test failure scenarios.

### 2. Lightweight Contextual Reward Prototype (scikit-learn Random Forest)

Run the counterfactual Random Forest experiment and generate summary tables and plots:

```bash
python experiments/run_experiment.py
```

Outputs saved to `outputs/`:
- `synthetic_routing_events.csv`
- `metrics_summary.csv`
- `improvement_summary.csv`
- `adaptive_actions.csv`
- `convergence_comparison.png`
- `action_distribution.png`

### 3. Run tests

```bash
python -m pytest tests
```

## Methodology summary

### Full DRL-Adapt (`src/drl_adapt/`)
- **State representation**: Combines temporal event-stream bins encoded via 1D-CNN (`EventEncoder`), `NetworkX` topological metrics (average shortest path, diameter, clustering coefficient, and localized betweenness vulnerability), and normalized protocol parameters (`hello`, `dead`, `weight`) with step-to-step parameter deltas.
- **Action space & safety constraints**: 75 discrete parameter adjustments (`5` Hello multipliers × `5` Dead multipliers × `3` link-weight deltas) guarded by timer bounds, `dead >= 3 * hello` failure-detection robustness, and minimum stabilization intervals.
- **Multi-objective reward & D3QN**: Balances normalized convergence time, control-plane CPU/bandwidth overhead, and route-flap/loop stability penalties using a Dueling Double DQN with max-advantage normalization and prioritized experience replay.

### Lightweight Contextual Policy (`src/*.py`)
- Simulates synthetic network disturbance events across four high-level routing actions (`ospf_recompute`, `hold_down_stabilized`, `traffic_aware_reroute`, `adaptive_probe_reroute`), training one `RandomForestRegressor` per action to select the highest-reward response over a static `ospf_recompute` baseline.

## Limitations & disclaimer

This repository is a simulation-based research codebase for reproducible experimentation. Neither simulator connects to live production routers, hardware testbeds, or operational control planes. See `docs/limitations.md` for details.
