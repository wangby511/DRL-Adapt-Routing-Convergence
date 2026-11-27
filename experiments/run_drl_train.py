"""Train the PyTorch DRL-Adapt Dueling Double DQN (D3QN) agent.

Usage:
    python experiments/run_drl_train.py --episodes 400 --outdir outputs/drl_adapt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drl_adapt.config import EnvConfig, TopologyConfig, TrainConfig
from src.drl_adapt.train import train


def main() -> None:
    default_outdir = ROOT / "outputs" / "drl_adapt"
    parser = argparse.ArgumentParser(description="Train DRL-Adapt D3QN agent.")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--outdir", type=str, default=str(default_outdir))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    env_config = EnvConfig()
    topo_config = TopologyConfig()
    train_config = TrainConfig(episodes=args.episodes, device=args.device)

    stats, agent = train(env_config, topo_config, train_config, seed=args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stats_path = outdir / "train_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    model_path = outdir / "drl_adapt_d3qn.pt"
    torch.save(agent.q_net.state_dict(), model_path)

    tail = stats[-min(20, len(stats)) :]
    if tail:
        avg_conv = float(np.mean([s["conv_time_s"] for s in tail]))
        avg_ovh = float(np.mean([s["overhead"] for s in tail]))
        avg_flaps = float(np.mean([s["flaps"] for s in tail]))
        avg_rew = float(np.mean([s["total_reward"] for s in tail]))
        print(f"\n=== DRL-Adapt D3QN Training Summary (last {len(tail)} episodes) ===")
        print(f"avg_conv_time_s: {avg_conv:.2f}")
        print(f"avg_overhead:    {avg_ovh:.2f}")
        print(f"avg_flaps:       {avg_flaps:.2f}")
        print(f"avg_reward:      {avg_rew:.4f}")
    print(f"\nSaved training stats to: {stats_path}")
    print(f"Saved model weights to:  {model_path}")


if __name__ == "__main__":
    main()
