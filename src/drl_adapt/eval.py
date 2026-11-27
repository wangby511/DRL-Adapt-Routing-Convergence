"""Evaluation helpers for DRL-Adapt."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch

from .agent import D3QNAgent
from .config import EnvConfig, TopologyConfig, TrainConfig
from .env import DRLAdaptEnv
from .utils import set_global_seed


def evaluate(
    env_config: EnvConfig,
    topo_config: TopologyConfig,
    train_config: TrainConfig,
    model_path: str | Path,
    episodes: int = 20,
    seed: int = 0,
) -> List[Dict[str, float]]:
    set_global_seed(seed)
    env = DRLAdaptEnv(env_config, topo_config, seed=seed)
    agent = D3QNAgent(env_config, train_config, action_dim=len(env.action_space))
    try:
        state_dict = torch.load(model_path, map_location=train_config.device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=train_config.device)
    agent.q_net.load_state_dict(state_dict)
    agent.q_net.eval()

    results: List[Dict[str, float]] = []
    for episode in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        info: Dict[str, float] = {}
        while not done:
            action = agent.select_action(state, epsilon=0.0)
            state, reward, done, info = env.step(action)
            total_reward += reward
        results.append(
            {
                "episode": episode + 1,
                "reward": total_reward,
                "conv_time_s": info.get("conv_time", env.step_count * env.env_config.timestep_s),
                "overhead": info.get("total_overhead", env.total_overhead),
                "flaps": info.get("total_flaps", env.total_flaps),
            }
        )
    return results
