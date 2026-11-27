"""Training loop for DRL-Adapt."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .agent import D3QNAgent
from .config import EnvConfig, TopologyConfig, TrainConfig
from .env import DRLAdaptEnv
from .replay import PrioritizedReplayBuffer
from .utils import EpisodeStats, set_global_seed


def _stack_batch(batch):
    states, actions, rewards, next_states, dones = zip(*batch)
    state_event = np.stack([s["event_bins"] for s in states], axis=0)
    state_other = np.stack([s["other"] for s in states], axis=0)
    next_event = np.stack([s["event_bins"] for s in next_states], axis=0)
    next_other = np.stack([s["other"] for s in next_states], axis=0)
    return (
        {"event_bins": state_event, "other": state_other},
        np.array(actions),
        np.array(rewards, dtype=np.float32),
        {"event_bins": next_event, "other": next_other},
        np.array(dones, dtype=np.float32),
    )


def train(
    env_config: EnvConfig,
    topo_config: TopologyConfig,
    train_config: TrainConfig,
    seed: int = 0,
) -> Tuple[List[Dict[str, float]], D3QNAgent]:
    set_global_seed(seed)
    env = DRLAdaptEnv(env_config, topo_config, seed=seed)
    agent = D3QNAgent(env_config, train_config, action_dim=len(env.action_space))
    buffer = PrioritizedReplayBuffer(
        capacity=train_config.buffer_size,
        alpha=train_config.prioritized_alpha,
        seed=seed,
    )

    epsilon = train_config.epsilon_start
    beta = train_config.prioritized_beta_start
    beta_increment = (
        1.0 - train_config.prioritized_beta_start
    ) / max(1, train_config.prioritized_beta_frames)

    stats: List[Dict[str, float]] = []
    total_steps = 0

    for episode in range(1, train_config.episodes + 1):
        state = env.reset()
        done = False
        episode_reward = 0.0
        info: Dict[str, float] = {}

        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, done, info = env.step(action)
            buffer.add((state, action, reward, next_state, done))
            state = next_state
            episode_reward += reward
            total_steps += 1

            if len(buffer) >= train_config.min_replay_size:
                batch, indices, weights = buffer.sample(train_config.batch_size, beta)
                beta = min(1.0, beta + beta_increment)
                _loss, td_errors = agent.update(_stack_batch(batch), weights, train_config.gamma)
                priorities = np.abs(td_errors) + 1e-6
                buffer.update_priorities(indices, priorities)

            if total_steps % train_config.target_update == 0:
                agent.update_target()

        epsilon = max(train_config.epsilon_end, epsilon * train_config.epsilon_decay)
        stats.append(
            EpisodeStats(
                episode=episode,
                total_reward=episode_reward,
                conv_time_s=info.get("conv_time", env.step_count * env.env_config.timestep_s),
                overhead=info.get("total_overhead", env.total_overhead),
                flaps=info.get("total_flaps", env.total_flaps),
                steps=env.step_count,
            ).as_dict()
        )

    return stats, agent
