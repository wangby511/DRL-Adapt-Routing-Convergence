# Limitations

This repository is intentionally scoped as a research prototype.

## Simulation-based data

The dataset is synthetic. It is useful for reproducible experimentation, but it cannot fully represent the complexity of real carrier networks, cloud backbones, or enterprise routing domains.

## Simplified routing actions

The action space contains four abstract routing responses. Production networks include more complex protocol interactions, policy constraints, multi-domain dependencies, and vendor-specific configurations.

## Simplified reward design

The reward function balances convergence time, packet loss, and SLA-violation risk. Real deployments would require stakeholder-specific objectives, safety constraints, and validation against operational incidents.

## No live control-plane integration

The prototype does not connect to routers, SDN controllers, streaming telemetry systems, or network emulators. It should not be interpreted as an operational routing controller.

## Future validation needs

A stronger version of this project should be validated with public topology datasets, emulated networks, realistic traffic matrices, and real failure traces where available.
