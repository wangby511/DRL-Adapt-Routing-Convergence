# Limitations

This repository is scoped as a reproducible simulation-based research codebase.

## Analytical simulation vs. packet-level routing stacks

- Both the `NetworkX` MDP environment (`src/drl_adapt/env.py`) and the tabular contextual simulator (`src/data_generator.py`) model convergence progress, control overhead, packet loss, and route flaps through transparent analytical dynamics rather than full packet-level OSPF/BGP daemons (such as FRRouting, Quagga, or hardware routers).
- Random dense graphs (`gnp_random_graph`) are used by default in `src/drl_adapt/env.py` so experiments run self-contained without requiring external CAIDA topology downloads.

## Simplified action & reward abstractions

- The D3QN environment models global/regional timer multipliers and link-weight deltas, while the Random Forest prototype models four high-level response actions. Production multi-domain networks involve vendor-specific timers, prefix-level route policies, and distributed multi-router interactions.

## Future validation directions

- Importing real-world public topology datasets (e.g., CAIDA ITDK / Topology Zoo) directly into `DRLAdaptEnv`.
- Adding multi-agent decentralized coordination across routers.
- Validating learned policies in container/emulator testbeds (e.g., Mininet + FRRouting) with live control-plane message exchange.
