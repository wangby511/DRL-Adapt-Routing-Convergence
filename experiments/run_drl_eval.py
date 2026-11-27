"""Evaluate a trained PyTorch DRL-Adapt Dueling Double DQN (D3QN) agent.

Usage:
    python experiments/run_drl_eval.py --model outputs/drl_adapt/drl_adapt_d3qn.pt --episodes 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drl_adapt.config import EnvConfig, TopologyConfig, TrainConfig
from src.drl_adapt.eval import evaluate


def main() -> None:
    default_outdir = ROOT / "outputs" / "drl_adapt"
    default_model = default_outdir / "drl_adapt_d3qn.pt"
    parser = argparse.ArgumentParser(description="Evaluate DRL-Adapt D3QN agent.")
    parser.add_argument("--model", type=str, default=str(default_model))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--outdir", type=str, default=str(default_outdir))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    env_config = EnvConfig()
    topo_config = TopologyConfig()
    train_config = TrainConfig(device=args.device)

    results = evaluate(
        env_config,
        topo_config,
        train_config,
        model_path=args.model,
        episodes=args.episodes,
        seed=args.seed,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / "eval_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    if results:
        avg_conv = float(np.mean([r["conv_time_s"] for r in results]))
        avg_ovh = float(np.mean([r["overhead"] for r in results]))
        avg_flaps = float(np.mean([r["flaps"] for r in results]))
        avg_rew = float(np.mean([r["reward"] for r in results]))
        print(f"\n=== DRL-Adapt D3QN Evaluation Summary ({len(results)} episodes) ===")
        print(f"avg_conv_time_s: {avg_conv:.2f}")
        print(f"avg_overhead:    {avg_ovh:.2f}")
        print(f"avg_flaps:       {avg_flaps:.2f}")
        print(f"avg_reward:      {avg_rew:.4f}")
    print(f"\nSaved evaluation results to: {out_path}")


if __name__ == "__main__":
    main()
