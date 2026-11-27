"""Configuration dataclasses for DRL-Adapt."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TopologyConfig:
    min_nodes: int = 50
    max_nodes: int = 200
    density: float = 0.85
    max_delay_ms: float = 50.0
    min_delay_ms: float = 1.0
    seed: int = 42


@dataclass
class EnvConfig:
    event_bins: int = 10
    event_types: int = 4
    event_window_s: int = 20
    timestep_s: float = 1.0
    max_steps: int = 300
    reward_alpha: float = 1.0
    reward_beta: float = 0.4
    reward_eta: float = 0.7
    reward_zeta: float = 2.0
    baseline_conv_s: float = 50.0
    max_cpu: float = 1.0
    max_bw: float = 1.0
    hello_min: float = 1.0
    hello_max: float = 60.0
    dead_min: float = 3.0
    dead_max: float = 180.0
    hello_default: float = 10.0
    dead_default: float = 40.0
    weight_default: float = 1.0
    weight_min: float = 0.5
    weight_max: float = 1.5
    min_stable_steps: int = 3
    reward_mode: str = "terminal"
    failure_timeout_s: float = 180.0


@dataclass
class TrainConfig:
    episodes: int = 400
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50000
    target_update: int = 200
    min_replay_size: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    prioritized_alpha: float = 0.6
    prioritized_beta_start: float = 0.4
    prioritized_beta_frames: int = 50000
    grad_clip: float = 10.0
    hidden_dim: int = 128
    device: str = "cpu"
