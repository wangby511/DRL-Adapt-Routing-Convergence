"""Feature extraction and event stream simulation for DRL-Adapt."""

from __future__ import annotations

from typing import List, Tuple

import networkx as nx
import numpy as np


def compute_topology_features(
    graph: nx.Graph,
    affected_nodes: List[int],
    decay_lambda: float = 0.2,
) -> np.ndarray:
    if graph.number_of_nodes() <= 1:
        return np.zeros(4, dtype=np.float32)

    try:
        avg_path = nx.average_shortest_path_length(graph)
        diameter = nx.diameter(graph)
    except nx.NetworkXError:
        avg_path = float(graph.number_of_nodes())
        diameter = float(graph.number_of_nodes())

    clustering = nx.average_clustering(graph)
    betweenness = nx.betweenness_centrality(graph, normalized=True)

    vuln = 0.0
    for node in affected_nodes:
        if node not in betweenness:
            continue
        lengths = nx.single_source_shortest_path_length(graph, node)
        for target in graph.nodes:
            dist = lengths[target]
            vuln += betweenness[node] * np.exp(-decay_lambda * dist)

    return np.array([avg_path, diameter, clustering, vuln], dtype=np.float32)


def generate_event_bins(
    bins: int,
    event_types: int,
    base_rate: float,
    burstiness: float,
    rng: np.random.Generator,
) -> np.ndarray:
    rates = np.linspace(base_rate, base_rate * burstiness, bins)
    events = []
    for rate in rates:
        bin_counts = rng.poisson(lam=max(0.1, rate), size=event_types)
        events.append(bin_counts)
    return np.asarray(events, dtype=np.float32)


def normalize_protocol_features(
    hello: float,
    dead: float,
    weight: float,
    hello_min: float,
    hello_max: float,
    dead_min: float,
    dead_max: float,
    weight_min: float,
    weight_max: float,
    delta_hello: float,
    delta_dead: float,
) -> np.ndarray:
    def scale(value: float, min_v: float, max_v: float) -> float:
        if max_v == min_v:
            return 0.0
        return (value - min_v) / (max_v - min_v)

    return np.array(
        [
            scale(hello, hello_min, hello_max),
            scale(dead, dead_min, dead_max),
            scale(weight, weight_min, weight_max),
            delta_hello / max(1.0, hello_max - hello_min),
            delta_dead / max(1.0, dead_max - dead_min),
        ],
        dtype=np.float32,
    )


def encode_event_stream(
    bins: int,
    event_types: int,
    base_rate: float,
    burstiness: float,
    update_rate: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    event_bins = generate_event_bins(bins, event_types, base_rate, burstiness, rng)
    agg = np.array(
        [
            event_bins.sum(),
            update_rate,
            np.var(event_bins),
        ],
        dtype=np.float32,
    )
    return event_bins, agg
