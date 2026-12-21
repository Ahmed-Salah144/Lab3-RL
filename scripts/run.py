"""Train, evaluate and record one configuration (a single point of the sweep).

Example:
  python -m scripts.run --env CartPole-v1 --algorithm ppo --episodes 500 \
      --gamma 0.99 --learning-rate 3e-4 --checkpoint-name ppo_best
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from agents.factory import ALGORITHMS
from config.defaults import default_config
from config.naming import experiment_name
from scripts.sweep import ENVIRONMENTS
from training.evaluate import evaluate_checkpoint
from training.record import record
from training.tracking import finish_wandb, start_wandb
from training.train import train_agent


def run_single(
    env: str,
    algorithm: str,
    episodes: int,
    gamma: float,
    learning_rate: float,
    checkpoint_name: str | None = None,
    seed: int = 42,
    use_wandb: bool = True,
) -> Path:
    config = replace(
        default_config(),
        env=env,
        algorithm=algorithm,
        train_episodes=episodes,
        gamma=gamma,
        learning_rate=learning_rate,
        seed=seed,
    )
    # The run name sets the checkpoint, CSV and W&B run names.
    if checkpoint_name:
        run_name = Path(checkpoint_name).name.removesuffix(".pt")
    else:
        run_name = experiment_name(config)

    print(f"=== {env} {algorithm}: gamma={gamma:g}, learning_rate={learning_rate:g} ===")
    wandb_run = start_wandb(config, run_name, group=f"a4-single-{env}-{algorithm}") if use_wandb else None

    try:
        checkpoint_path = train_agent(config, run_name, use_wandb=False, wandb_run=wandb_run)
        _, summary_path = evaluate_checkpoint(
            checkpoint_path, episodes=config.eval_episodes, use_wandb=False, wandb_run=wandb_run
        )
        evaluation = json.loads(summary_path.read_text(encoding="utf-8"))
        record(checkpoint_path, episodes=1, seed=config.seed, use_wandb=False, wandb_run=wandb_run)
    finally:
        finish_wandb(wandb_run)

    print(
        f"Test reward {evaluation['reward']['mean']:.1f} +/- {evaluation['reward']['std']:.1f}, "
        f"duration {evaluation['episode_length']['mean']:.1f} steps"
    )
    return checkpoint_path


def add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env", required=True, choices=ENVIRONMENTS)
    parser.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    parser.add_argument("--episodes", type=int, required=True, help="Training episodes")
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--checkpoint-name", help="Save as checkpoints/<name>.pt (default: auto-generated)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wandb", action="store_true", help="Run without W&B")


def run_from_args(args: argparse.Namespace) -> None:
    run_single(
        env=args.env,
        algorithm=args.algorithm,
        episodes=args.episodes,
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        checkpoint_name=args.checkpoint_name,
        seed=args.seed,
        use_wandb=not args.no_wandb,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one configuration for an env and algorithm")
    add_run_options(parser)
    run_from_args(parser.parse_args())


if __name__ == "__main__":
    main()