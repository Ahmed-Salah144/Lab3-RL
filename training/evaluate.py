import csv
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from agents.factory import make_agent
from config.defaults import RLConfig
from training.env_utils import create_env, get_space_dimensions
from training.tracking import finish_wandb, start_wandb


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    episodes: int | None = None,
    seed: int | None = None,
    use_wandb: bool = True,
    wandb_run=None,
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
    agent = make_agent(config, state_dim, action_dim)
    agent.load_checkpoint(checkpoint_path)
    stem = checkpoint_path.stem
    csv_path = Path("results") / f"{stem}_eval.csv"
    summary_path = Path("results") / f"{stem}_eval_summary.json"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    owns_run = wandb_run is None
    run = wandb_run if wandb_run is not None else (start_wandb(config, f"{stem}-eval") if use_wandb else None)
    if run is not None:
        run.define_metric("eval_episode", hidden=True)
        run.define_metric("eval_reward", step_metric="eval_episode")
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
                    action = agent.select_action(state)
                    state, reward, terminated, truncated, _ = env.step(action)
                    reward_total += float(reward)
                    length += 1
                    if terminated or truncated:
                        break
                rewards.append(reward_total)
                lengths.append(length)
                writer.writerow({"episode": episode + 1, "reward": reward_total, "episode_length": length})
                if run is not None:
                    run.log({"eval_episode": episode + 1, "eval_reward": reward_total})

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
        if run is not None:
            results = {
                "episode_length_mean": summary["episode_length"]["mean"],
                "episode_length_std": summary["episode_length"]["std"],
                "episode_length_min": summary["episode_length"]["min"],
                "episode_length_max": summary["episode_length"]["max"],
                "reward_mean": summary["reward"]["mean"],
                "reward_std": summary["reward"]["std"],
            }
            # One value per run and key, so W&B draws one bar per run in each chart.
            run.log({f"eval_stats/{name}": value for name, value in results.items()})
        print(json.dumps(summary, indent=2))
        print(f"Evaluation CSV saved to {csv_path}")
        print(f"Summary saved to {summary_path}")
        return csv_path, summary_path
    finally:
        env.close()
        if owns_run:
            finish_wandb(run)