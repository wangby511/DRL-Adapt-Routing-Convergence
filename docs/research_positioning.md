# Research Positioning

## Relationship to the research field

This project sits at the intersection of control-plane routing optimization, deep reinforcement learning, and large-scale network reliability. Rather than treating routing protocols as static black boxes and only optimizing data-plane traffic engineering, **DRL-Adapt** targets **control-plane convergence dynamics** (failure detection timers, update propagation, and route stabilization).

## Dual-track implementation contribution

To support both faithful algorithmic reproduction and fast educational benchmarking, this repository maintains two complementary tracks:

1. **Sequential Deep RL Track (`src/drl_adapt/`)**:
   - Formulates runtime protocol parameter tuning as a sequential MDP.
   - Implements 1D-CNN event-stream encoding, `NetworkX` topological vulnerability extraction, momentum-aware protocol features, safety-constrained timer/weight actions, and a **Dueling Double DQN (`D3QN`)** with prioritized experience replay.
2. **Lightweight Contextual Bandit Track (`src/*.py`)**:
   - Provides a fast, interpretable `scikit-learn` Random Forest counterfactual reward policy with automated baseline/oracle comparison tables and plots.

## Practical relevance & scope control

Reliable routing convergence is critical for cloud interconnects, digital public infrastructure, financial systems, and emergency communications. While the architecture incorporates operational safety guards (timer bounds, `dead >= 3 * hello`, cooldown intervals), all experiments in this repository are simulation-based and intended for reproducible research rather than direct deployment on production routers.
