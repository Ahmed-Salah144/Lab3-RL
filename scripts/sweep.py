"""Run the 9 Assignment 4 hyperparameter sweeps for one environment and algorithm.

Grid:
  gamma         in [0.5, 0.7, 0.9]
  learning_rate in [1e-3, 1e-4, 1e-5]

Training episodes scale with the learning rate:
  1e-3 -> 1 x --episodes
  1e-4 -> 3 x --episodes
  1e-5 -> 5 x --episodes

Example:
  python -m scripts.sweep --env CartPole-v1 --algorithm ppo --episodes 500
"""
import argparse
import csv
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

from agents.factory import ALGORITHMS
from config.defaults import RLConfig, default_config
from config.naming import experiment_name
from training.evaluate import evaluate_checkpoint
from training.record import record
from training.tracking import configure_wandb_metrics
from training.train import train_agent

ENVIRONMENTS = ("CartPole-v1", "Acrobot-v1", "MountainCar-v0")
SWEEP_METRIC = "eval_stats/reward_mean"
EPISODE_MULTIPLIERS = {1e-3: 1, 1e-4: 3, 1e-5: 5}


def _last_training_row(checkpoint_path: Path) -> dict[str, float]:
    csv_path = Path("results") / f"{checkpoint_path.stem}_train.csv"
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        return {}
    return {key: float(value) for key, value in rows[-1].items()}


def run_grid_point(base: RLConfig, gamma: float, learning_rate: float, group: str, wandb_run=None) -> dict:
    """Train one configuration, evaluate for 100 greedy episodes (tracking duration), and record a video."""
    learning_rate = float(learning_rate)
    episodes = base.train_episodes * EPISODE_MULTIPLIERS[learning_rate]
    config = replace(base, gamma=float(gamma), learning_rate=learning_rate, train_episodes=episodes)
    run_name = experiment_name(config)
    if wandb_run is not None:
        wandb_run.name = run_name
        wandb_run.config.update(
            {key: value for key, value in vars(config).items() if key not in {"gamma", "learning_rate"}},
            allow_val_change=True,
        )
    print(
        f"\n=== {config.env} {config.algorithm}: gamma={config.gamma:g}, "
        f"learning_rate={config.learning_rate:g}, episodes={config.train_episodes} ==="
    )
    checkpoint_path = train_agent(config, run_name, use_wandb=False, wandb_group=group, wandb_run=wandb_run)
    last_row = _last_training_row(checkpoint_path)
    eval_csv, summary_path = evaluate_checkpoint(
        checkpoint_path, episodes=config.eval_episodes, use_wandb=False, wandb_run=wandb_run
    )
    evaluation = json.loads(summary_path.read_text(encoding="utf-8"))
    video_paths = record(checkpoint_path, episodes=1, seed=config.seed, use_wandb=False, wandb_run=wandb_run)
    return {
        "env": config.env,
        "algorithm": config.algorithm,
        "gamma": config.gamma,
        "learning_rate": config.learning_rate,
        "run_name": run_name,
        "checkpoint": str(checkpoint_path),
        "train_csv": str(Path("results") / f"{run_name}_train.csv"),
        "eval_csv": str(eval_csv),
        "videos": [str(path) for path in video_paths],
        "training_wall_time_seconds": last_row.get("training_wall_time_seconds"),
        "training_episodes": last_row.get("episode"),
        "training_env_steps": last_row.get("env_steps"),
        "final_moving_average_reward": last_row.get("moving_average_reward"),
        "eval": evaluation,
    }


def run_sweep(
    env: str,
    algorithm: str,
    episodes: int,
    seed: int = 42,
    use_wandb: bool = True,
    dry_run: bool = False,
) -> Path | None:
    base = replace(default_config(), env=env, algorithm=algorithm, train_episodes=episodes, seed=seed)
    gammas = base.pg_sweep_values["gamma"]
    learning_rates = base.pg_sweep_values["learning_rate"]
    grid = list(product(gammas, learning_rates))
    group = f"a4-sweep-{env}-{algorithm}"
    print(f"Sweep {group}: {len(grid)} runs, {episodes} base training episodes")
    for gamma, learning_rate in grid:
        print(
            f"  gamma={gamma:g}  learning_rate={learning_rate:g}  "
            f"episodes={episodes * EPISODE_MULTIPLIERS[learning_rate]}"
        )
    if dry_run:
        return None

    results: list[dict] = []
    summary_path = Path("results") / "a4" / f"{env}_{algorithm}_sweep_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        best = max(results, key=lambda item: item["eval"]["reward"]["mean"]) if results else None
        summary_path.write_text(
            json.dumps({"env": env, "algorithm": algorithm, "best": best, "runs": results}, indent=2),
            encoding="utf-8",
        )

    sweep_started = False
    if use_wandb:
        try:
            import wandb

            if not wandb.login(prompt=False, relogin=False):
                raise RuntimeError("not logged in; run `wandb login`")
            sweep_id = wandb.sweep(
                {
                    "name": group,
                    "method": "grid",
                    "metric": {"name": SWEEP_METRIC, "goal": "maximize"},
                    "parameters": {
                        "gamma": {"values": list(gammas)},
                        "learning_rate": {"values": list(learning_rates)},
                    },
                },
                project=base.wandb_project,
                entity=base.wandb_entity,
            )

            def sweep_run() -> None:
                with wandb.init(group=group) as run:
                    configure_wandb_metrics(run)
                    results.append(run_grid_point(base, run.config["gamma"], run.config["learning_rate"], group, run))
                    save()

            sweep_started = True
            wandb.agent(sweep_id, function=sweep_run, project=base.wandb_project, entity=base.wandb_entity)
        except Exception as exc:
            if sweep_started:
                raise
            print(f"W&B sweep unavailable ({exc}). Running the same grid locally without W&B.")

    if not sweep_started:
        for gamma, learning_rate in grid:
            results.append(run_grid_point(base, gamma, learning_rate, group))
            save()

    save()
    print(f"\nSweep summary saved to {summary_path}")
    for item in sorted(results, key=lambda item: item["eval"]["reward"]["mean"], reverse=True):
        print(
            f"  gamma={item['gamma']:g} lr={item['learning_rate']:g}: "
            f"test reward {item['eval']['reward']['mean']:.1f} +/- {item['eval']['reward']['std']:.1f}, "
            f"duration {item['eval']['episode_length']['mean']:.1f} steps"
        )
    return summary_path


def add_sweep_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env", required=True, choices=ENVIRONMENTS)
    parser.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    parser.add_argument(
        "--episodes",
        type=int,
        required=True,
        help="Base training episodes (x1, x3, x5 for lr 1e-3, 1e-4, 1e-5)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wandb", action="store_true", help="Run the grid locally without W&B")
    parser.add_argument("--dry-run", action="store_true", help="Print the 9-run grid and exit")


def run_from_args(args: argparse.Namespace) -> None:
    run_sweep(
        env=args.env,
        algorithm=args.algorithm,
        episodes=args.episodes,
        seed=args.seed,
        use_wandb=not args.no_wandb,
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 9 Assignment 4 sweeps for an env and algorithm")
    add_sweep_options(parser)
    run_from_args(parser.parse_args())


if __name__ == "__main__":
    main()