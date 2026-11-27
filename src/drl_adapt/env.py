"""DRL-Adapt MDP simulation environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from .config import EnvConfig, TopologyConfig
from .features import (
    compute_topology_features,
    encode_event_stream,
    normalize_protocol_features,
)


@dataclass
class ProtocolState:
    hello: float
    dead: float
    weight: float
    last_hello: float
    last_dead: float
    last_change_step: int


@dataclass
class FailureScenario:
    failure_type: str
    severity: float
    affected_nodes: List[int]


class DRLAdaptEnv:
    """Lightweight MDP simulator for DRL-Adapt routing parameter optimization."""

    def __init__(self, env_config: EnvConfig, topo_config: TopologyConfig, seed: int = 0):
        self.env_config = env_config
        self.topo_config = topo_config
        self.rng = np.random.default_rng(seed)
        self.graph: Optional[nx.Graph] = None
        self.protocol: Optional[ProtocolState] = None
        self.failure: Optional[FailureScenario] = None
        self._topo_features: Optional[np.ndarray] = None
        self.step_count = 0
        self.remaining_time = 0.0
        self.total_overhead = 0.0
        self.total_flaps = 0.0
        self.control_cpu = 0.0
        self.control_bw = 0.0
        self.done = False
        self.action_space = self._build_action_space()

    def _build_action_space(self) -> List[Tuple[float, float, float]]:
        timer_factors = [0.5, 0.75, 1.0, 1.25, 1.5]
        weight_deltas = [-0.1, 0.0, 0.1]
        actions = []
        for h in timer_factors:
            for d in timer_factors:
                for w in weight_deltas:
                    actions.append((h, d, w))
        return actions

    def _generate_topology(self) -> nx.Graph:
        nodes = int(
            self.rng.integers(self.topo_config.min_nodes, self.topo_config.max_nodes + 1)
        )
        graph = nx.gnp_random_graph(
            nodes, self.topo_config.density, seed=int(self.rng.integers(1, 1_000_000))
        )
        if not nx.is_connected(graph):
            components = list(nx.connected_components(graph))
            for i in range(len(components) - 1):
                u = next(iter(components[i]))
                v = next(iter(components[i + 1]))
                graph.add_edge(u, v)

        for u, v in graph.edges:
            delay = float(
                self.rng.uniform(self.topo_config.min_delay_ms, self.topo_config.max_delay_ms)
            )
            graph.edges[u, v]["delay_ms"] = delay
        return graph

    def _sample_failure(self) -> FailureScenario:
        assert self.graph is not None
        failure_types = ["link", "node", "multi", "cascade"]
        failure_type = str(self.rng.choice(failure_types, p=[0.4, 0.25, 0.2, 0.15]))
        nodes = list(self.graph.nodes)
        affected_nodes: List[int] = []

        if failure_type == "link":
            u, v = self.rng.choice(nodes, size=2, replace=False)
            affected_nodes = [int(u), int(v)]
            severity = 1.0
        elif failure_type == "node":
            node = int(self.rng.choice(nodes))
            affected_nodes = [node]
            severity = 1.8
        elif failure_type == "multi":
            count = int(self.rng.integers(2, min(5, len(nodes) + 1)))
            affected_nodes = [int(x) for x in self.rng.choice(nodes, size=count, replace=False)]
            severity = 2.4
        else:
            count = int(self.rng.integers(2, min(6, len(nodes) + 1)))
            affected_nodes = [int(x) for x in self.rng.choice(nodes, size=count, replace=False)]
            severity = 3.0

        return FailureScenario(
            failure_type=failure_type, severity=severity, affected_nodes=affected_nodes
        )

    def _base_convergence_time(self, topo_features: np.ndarray) -> float:
        assert self.failure is not None
        avg_path, diameter, _clustering, vuln = topo_features
        scale = 0.6 * avg_path + 0.4 * diameter + 2.0 * vuln
        base = self.env_config.baseline_conv_s + scale * 3.5
        return float(base * self.failure.severity)

    def reset(self) -> Dict[str, np.ndarray]:
        self.graph = self._generate_topology()
        self.failure = self._sample_failure()
        self._topo_features = compute_topology_features(
            self.graph, self.failure.affected_nodes
        )

        self.protocol = ProtocolState(
            hello=self.env_config.hello_default,
            dead=self.env_config.dead_default,
            weight=self.env_config.weight_default,
            last_hello=self.env_config.hello_default,
            last_dead=self.env_config.dead_default,
            last_change_step=-self.env_config.min_stable_steps,
        )

        self.step_count = 0
        self.done = False
        self.total_overhead = 0.0
        self.total_flaps = 0.0
        self.control_cpu = 0.0
        self.control_bw = 0.0
        self.remaining_time = self._base_convergence_time(self._topo_features)

        return self._build_state(self._topo_features, update_rate=0.0)

    def _apply_action(self, action_idx: int) -> None:
        assert self.protocol is not None
        factor_hello, factor_dead, weight_delta = self.action_space[action_idx]
        if self.step_count - self.protocol.last_change_step < self.env_config.min_stable_steps:
            return

        new_hello = float(
            np.clip(
                self.protocol.hello * factor_hello,
                self.env_config.hello_min,
                self.env_config.hello_max,
            )
        )
        new_dead = float(
            np.clip(
                self.protocol.dead * factor_dead,
                self.env_config.dead_min,
                self.env_config.dead_max,
            )
        )

        if new_dead < 3.0 * new_hello:
            new_dead = 3.0 * new_hello

        new_weight = float(
            np.clip(
                self.protocol.weight + weight_delta,
                self.env_config.weight_min,
                self.env_config.weight_max,
            )
        )

        if (
            new_hello != self.protocol.hello
            or new_dead != self.protocol.dead
            or new_weight != self.protocol.weight
        ):
            self.protocol.last_hello = self.protocol.hello
            self.protocol.last_dead = self.protocol.dead
            self.protocol.hello = new_hello
            self.protocol.dead = new_dead
            self.protocol.weight = new_weight
            self.protocol.last_change_step = self.step_count

    def _simulate_step(self) -> Tuple[float, float, float, float]:
        assert self.protocol is not None and self.failure is not None
        dead_baseline = self.env_config.dead_default
        detection_factor = max(0.4, dead_baseline / max(1.0, self.protocol.dead))
        aggression = dead_baseline / max(1.0, self.protocol.dead)

        instability = max(0.0, aggression - 1.0) * 0.6
        weight_penalty = abs(self.protocol.weight - self.env_config.weight_default) * 0.8
        instability += weight_penalty

        progress = self.env_config.timestep_s * detection_factor / (1.0 + instability)
        self.remaining_time = max(0.0, self.remaining_time - progress)

        overhead_rate = 0.02 + 0.12 * aggression + 0.05 * self.failure.severity
        overhead = overhead_rate * self.env_config.timestep_s
        self.total_overhead += overhead

        flap_rate = max(0.0, aggression - 1.0) * self.failure.severity
        flap_rate += weight_penalty * self.failure.severity
        flaps = flap_rate * self.env_config.timestep_s
        self.total_flaps += flaps

        self.control_cpu = min(1.0, self.control_cpu + overhead_rate * 0.4)
        self.control_bw = min(1.0, self.control_bw + overhead_rate * 0.3)

        return progress, overhead, flaps, instability

    def _build_state(self, topo_features: np.ndarray, update_rate: float) -> Dict[str, np.ndarray]:
        assert self.protocol is not None and self.failure is not None
        base_rate = 5.0 * self.failure.severity
        burstiness = 1.0 + 0.5 * self.failure.severity

        event_bins, event_agg = encode_event_stream(
            self.env_config.event_bins,
            self.env_config.event_types,
            base_rate=base_rate,
            burstiness=burstiness,
            update_rate=update_rate,
            rng=self.rng,
        )

        protocol_features = normalize_protocol_features(
            hello=self.protocol.hello,
            dead=self.protocol.dead,
            weight=self.protocol.weight,
            hello_min=self.env_config.hello_min,
            hello_max=self.env_config.hello_max,
            dead_min=self.env_config.dead_min,
            dead_max=self.env_config.dead_max,
            weight_min=self.env_config.weight_min,
            weight_max=self.env_config.weight_max,
            delta_hello=self.protocol.hello - self.protocol.last_hello,
            delta_dead=self.protocol.dead - self.protocol.last_dead,
        )

        other_features = np.concatenate([event_agg, topo_features, protocol_features], axis=0)

        return {
            "event_bins": event_bins,
            "other": other_features,
        }

    def step(self, action_idx: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, float]]:
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")
        assert self._topo_features is not None

        self._apply_action(action_idx)
        self.step_count += 1

        progress, overhead, flaps, instability = self._simulate_step()
        update_rate = overhead * 100.0

        state = self._build_state(self._topo_features, update_rate=update_rate)

        done = self.remaining_time <= 0.0 or self.step_count >= self.env_config.max_steps
        reward = 0.0
        info: Dict[str, float] = {
            "progress": progress,
            "overhead": overhead,
            "flaps": flaps,
            "instability": instability,
            "remaining_time": self.remaining_time,
        }

        if done:
            conv_time = self.step_count * self.env_config.timestep_s
            reward = self._compute_reward(conv_time)
            self.done = True
            info["conv_time"] = conv_time
            info["total_overhead"] = self.total_overhead
            info["total_flaps"] = self.total_flaps
        elif self.env_config.reward_mode == "dense":
            reward = -(overhead + flaps * 0.5)

        return state, reward, done, info

    def _compute_reward(self, conv_time: float) -> float:
        rconv = -self.env_config.reward_alpha * (conv_time / self.env_config.baseline_conv_s)
        roverhead = -self.env_config.reward_beta * (
            (self.control_cpu / self.env_config.max_cpu)
            + (self.control_bw / self.env_config.max_bw)
        )
        rstability = -self.env_config.reward_eta * self.total_flaps
        loop_penalty = -self.env_config.reward_zeta * max(0.0, self.total_flaps - 5.0)
        return float(rconv + roverhead + rstability + loop_penalty)
