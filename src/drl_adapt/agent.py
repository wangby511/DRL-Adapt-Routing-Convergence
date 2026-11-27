"""Dueling Double DQN (D3QN) agent with prioritized experience replay."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn

from .config import EnvConfig, TrainConfig
from .model import DuelingDQN


class D3QNAgent:
    def __init__(self, env_config: EnvConfig, train_config: TrainConfig, action_dim: int):
        self.env_config = env_config
        self.train_config = train_config
        self.action_dim = action_dim
        self.device = torch.device(train_config.device)

        other_dim = 3 + 4 + 5
        self.q_net = DuelingDQN(
            event_types=env_config.event_types,
            bins=env_config.event_bins,
            other_dim=other_dim,
            hidden_dim=train_config.hidden_dim,
            action_dim=action_dim,
        ).to(self.device)
        self.target_net = DuelingDQN(
            event_types=env_config.event_types,
            bins=env_config.event_bins,
            other_dim=other_dim,
            hidden_dim=train_config.hidden_dim,
            action_dim=action_dim,
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=train_config.lr)
        self.loss_fn = nn.MSELoss(reduction="none")

    def select_action(self, state: Dict[str, np.ndarray], epsilon: float) -> int:
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.action_dim))

        event_bins = torch.tensor(state["event_bins"], dtype=torch.float32, device=self.device)
        other = torch.tensor(state["other"], dtype=torch.float32, device=self.device)
        event_bins = event_bins.unsqueeze(0).permute(0, 2, 1)
        other = other.unsqueeze(0)
        action = self.q_net.act((event_bins, other))
        return int(action.item())

    def update(self, batch, weights: np.ndarray, gamma: float) -> Tuple[float, np.ndarray]:
        states, actions, rewards, next_states, dones = batch

        event_bins = torch.tensor(states["event_bins"], dtype=torch.float32, device=self.device)
        other = torch.tensor(states["other"], dtype=torch.float32, device=self.device)
        next_event_bins = torch.tensor(
            next_states["event_bins"], dtype=torch.float32, device=self.device
        )
        next_other = torch.tensor(next_states["other"], dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)
        weights_t = torch.tensor(weights, dtype=torch.float32, device=self.device)

        event_bins = event_bins.permute(0, 2, 1)
        next_event_bins = next_event_bins.permute(0, 2, 1)

        q_values = self.q_net(event_bins, other).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        next_actions = self.q_net(next_event_bins, next_other).argmax(dim=1)
        next_q = (
            self.target_net(next_event_bins, next_other)
            .gather(1, next_actions.unsqueeze(1))
            .squeeze(1)
        )
        target = rewards_t + gamma * (1.0 - dones_t) * next_q

        td_errors = target.detach() - q_values
        loss = (self.loss_fn(q_values, target.detach()) * weights_t).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.train_config.grad_clip)
        self.optimizer.step()

        return float(loss.item()), td_errors.detach().cpu().numpy()

    def update_target(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())
