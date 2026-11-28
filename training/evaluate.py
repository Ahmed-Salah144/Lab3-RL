import csv
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from agents.ddqn import DDQNAgent
from agents.dqn import DQNAgent
from config.defaults import RLConfig
from training.env_utils import create_env, get_space_dimensions
from training.tracking import finish_wandb, log_metrics, start_wandb


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    episodes: int | None = None,
    seed: int | None = None,
    use_wandb: bool = True,
) -> tuple[Path, Path]:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_config = checkpoint["config"]
    valid_fields = {item.name for item in fields(RLConfig)}
    config = RLConfig(**{key: value for key, value in saved_config.items() if key in valid_fields})
    episode_count = episodes if episodes is not None else config.eval_episodes
    base_seed = seed if seed is not None else config.seed
    env = create_env(config.env)
    state_dim, action_dim = get_space_dimensions(env)
    agent_class = DDQNAgent if config.algorithm.lower() == "ddqn" else DQNAgent
    agent = agent_class(state_dim, action_dim, config)
    agent.load_checkpoint(checkpoint_path)
    stem = checkpoint_path.stem
    csv_path = Path("results") / f"{stem}_eval.csv"
    summary_path = Path("results") / f"{stem}_eval_summary.json"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    run = start_wandb(config, f"{stem}-eval") if use_wandb else None
    rewards: list[float] = []
    lengths: list[int] = []

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=("episode", "reward", "episode_length"))
            writer.writeheader()
            for episode in range(episode_count):
                state, _ = env.reset(seed=base_seed + episode)
                reward_total = 0.0
                length = 0
                while True:
                    action = agent.select_action(state, epsilon=0.0)
                    state, reward, terminated, truncated, _ = env.step(action)
                    reward_total += float(reward)
                    length += 1
                    if terminated or truncated:
                        break
                rewards.append(reward_total)
                lengths.append(length)
                writer.writerow({"episode": episode + 1, "reward": reward_total, "episode_length": length})
                log_metrics(run, {"eval/reward": reward_total, "eval/episode_length": length}, step=episode + 1)

        summary = {
            "checkpoint": str(checkpoint_path),
            "episodes": episode_count,
            "episode_length": {
                "mean": float(np.mean(lengths)),
                "std": float(np.std(lengths)),
                "min": int(np.min(lengths)),
                "max": int(np.max(lengths)),
            },
            "reward": {"mean": float(np.mean(rewards)), "std": float(np.std(rewards))},
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log_metrics(
            run,
            {
                "eval/episode_length_mean": summary["episode_length"]["mean"],
                "eval/episode_length_std": summary["episode_length"]["std"],
                "eval/reward_mean": summary["reward"]["mean"],
                "eval/reward_std": summary["reward"]["std"],
            },
        )
        print(json.dumps(summary, indent=2))
        print(f"Evaluation CSV saved to {csv_path}")
        print(f"Summary saved to {summary_path}")
        return csv_path, summary_path
    finally:
        env.close()
        finish_wandb(run)