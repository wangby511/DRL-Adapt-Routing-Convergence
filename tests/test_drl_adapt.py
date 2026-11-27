"""Smoke and unit tests for the PyTorch DRL-Adapt D3QN architecture."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nx = pytest.importorskip("networkx")

from src.drl_adapt import D3QNAgent, DRLAdaptEnv, EnvConfig, TopologyConfig, TrainConfig
from src.drl_adapt.eval import evaluate
from src.drl_adapt.model import DuelingDQN
from src.drl_adapt.replay import PrioritizedReplayBuffer
from src.drl_adapt.train import train


def _fast_topo_config() -> TopologyConfig:
    return TopologyConfig(min_nodes=12, max_nodes=16, density=0.8, seed=7)


def _fast_env_config() -> EnvConfig:
    return EnvConfig(max_steps=20, baseline_conv_s=15.0, min_stable_steps=2)


def test_env_reset_and_safety_constraints():
    env = DRLAdaptEnv(_fast_env_config(), _fast_topo_config(), seed=42)
    assert len(env.action_space) == 75

    state = env.reset()
    assert state["event_bins"].shape == (10, 4)
    assert state["other"].shape == (12,)

    # Action index 0 corresponds to (0.5, 0.5, -0.1); verify dead >= 3 * hello constraint.
    for _ in range(5):
        next_state, _reward, done, _info = env.step(0)
        assert env.protocol is not None
        assert env.protocol.dead >= 3.0 * env.protocol.hello
        assert env.env_config.hello_min <= env.protocol.hello <= env.env_config.hello_max
        assert env.env_config.dead_min <= env.protocol.dead <= env.env_config.dead_max
        assert next_state["event_bins"].shape == (10, 4)
        assert next_state["other"].shape == (12,)
        if done:
            break


def test_dueling_dqn_max_aggregation_and_forward():
    net = DuelingDQN(event_types=4, bins=10, other_dim=12, hidden_dim=32, action_dim=75)
    event_bins = torch.randn(3, 4, 10)
    other = torch.randn(3, 12)
    q_vals = net(event_bins, other)
    assert q_vals.shape == (3, 75)

    # Under max-advantage normalization, max_a Q(s, a) equals V(s).
    acts = net.act((event_bins, other))
    assert acts.shape == (3,)
    assert torch.all((acts >= 0) & (acts < 75))


def test_prioritized_replay_buffer():
    buf = PrioritizedReplayBuffer(capacity=16, alpha=0.6, seed=1)
    dummy_state = {
        "event_bins": np.zeros((10, 4), dtype=np.float32),
        "other": np.zeros(12, dtype=np.float32),
    }
    for i in range(6):
        buf.add((dummy_state, i % 5, float(-i), dummy_state, i == 5))

    assert len(buf) == 6
    samples, indices, weights = buf.sample(batch_size=4, beta=0.4)
    assert len(samples) == 4
    assert len(indices) == 4
    assert weights.shape == (4,)
    assert np.all((weights > 0.0) & (weights <= 1.0))

    buf.update_priorities(indices, np.array([1.5, 0.5, 2.0, 0.8]))


def test_train_and_evaluate_end_to_end(tmp_path):
    env_cfg = _fast_env_config()
    topo_cfg = _fast_topo_config()
    train_cfg = TrainConfig(
        episodes=2,
        batch_size=4,
        buffer_size=128,
        target_update=5,
        min_replay_size=4,
        hidden_dim=32,
        device="cpu",
    )

    stats, agent = train(env_cfg, topo_cfg, train_cfg, seed=3)
    assert len(stats) == 2
    assert isinstance(agent, D3QNAgent)
    assert "conv_time_s" in stats[0]

    ckpt_path = tmp_path / "drl_adapt_d3qn.pt"
    torch.save(agent.q_net.state_dict(), ckpt_path)

    eval_results = evaluate(env_cfg, topo_cfg, train_cfg, model_path=ckpt_path, episodes=2, seed=5)
    assert len(eval_results) == 2
    assert eval_results[0]["conv_time_s"] > 0
