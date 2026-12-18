"""Grid hyperparameter tuning over discount factor and learning rate.

One call tunes one algorithm on one environment. Every grid point is trained, then tested
for 100 greedy episodes. With W&B enabled the grid is a W&B Sweep (method "grid"), so the
sweep page shows the parallel-coordinates and parameter-importance charts.
"""
import argparse
import csv
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

from config.defaults import RLConfig, default_config, resolved_total_timesteps
from config.naming import experiment_name
from training.evaluate import evaluate_checkpoint
from training.train import train_agent

ALGORITHMS = ("a2c", "ppo", "sac", "dqn", "ddqn")
ENVIRONMENTS = ("CartPole-v1", "Acrobot-v1", "MountainCar-v0")
SWEEP_METRIC = "eval/reward_mean"


def _last_training_row(checkpoint_path: Path) -> dict[str, float]:
    csv_path = Path("results") / f"{checkpoint_path.stem}_train.csv"
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        return {}
    return {key: float(value) for key, value in rows[-1].items()}


def run_grid_point(base: RLConfig, gamma: float, learning_rate: float, group: str, wandb_run=None) -> dict:
    """Train one configuration, test it, and return its result record."""
    config = replace(base, gamma=float(gamma), learning_rate=float(learning_rate))
    run_name = experiment_name(config)
    if wandb_run is not None:
        wandb_run.name = run_name
        wandb_run.config.update(
            {key: value for key, value in vars(config).items() if key not in {"gamma", "learning_rate"}},
            allow_val_change=True,
        )
    print(f"\n=== {config.env} {config.algorithm}: gamma={config.gamma:g}, learning_rate={config.learning_rate:g} ===")
    checkpoint_path = train_agent(config, run_name, use_wandb=False, wandb_group=group, wandb_run=wandb_run)
    last_row = _last_training_row(checkpoint_path)
    _, summary_path = evaluate_checkpoint(checkpoint_path, episodes=config.eval_episodes, use_wandb=False)
    evaluation = json.loads(summary_path.read_text(encoding="utf-8"))
    if wandb_run is not None:
        wandb_run.log(
            {
                "eval/reward_mean": evaluation["reward"]["mean"],
                "eval/reward_std": evaluation["reward"]["std"],
                "eval/episode_length_mean": evaluation["episode_length"]["mean"],
                "eval/episode_length_std": evaluation["episode_length"]["std"],
                "eval/episode_length_min": evaluation["episode_length"]["min"],
                "eval/episode_length_max": evaluation["episode_length"]["max"],
                "train/wall_time": last_row.get("training_wall_time", 0.0),
            }
        )
    return {
        "env": config.env,
        "algorithm": config.algorithm,
        "gamma": config.gamma,
        "learning_rate": config.learning_rate,
        "run_name": run_name,
        "checkpoint": str(checkpoint_path),
        "train_csv": str(Path("results") / f"{run_name}_train.csv"),
        "eval_csv": str(Path("results") / f"{run_name}_eval.csv"),
        "training_wall_time": last_row.get("training_wall_time"),
        "training_episodes": last_row.get("episode"),
        "training_steps": last_row.get("total_steps"),
        "final_moving_average_reward": last_row.get("moving_average_reward"),
        "eval": evaluation,
    }


def run_sweep(
    env: str,
    algorithm: str,
    gammas: tuple[float, ...],
    learning_rates: tuple[float, ...],
    total_timesteps: int | None = None,
    episodes: int | None = None,
    seed: int = 42,
    use_wandb: bool = True,
    project: str | None = None,
    dry_run: bool = False,
    resume: bool = False,
) -> Path | None:
    base = replace(default_config(), env=env, algorithm=algorithm, seed=seed)
    if total_timesteps is not None:
        base = replace(base, total_timesteps=total_timesteps)
    if episodes is not None:
        base = replace(base, episodes=episodes)
    if project is not None:
        base = replace(base, wandb_project=project)
    group = f"a4-sweep-{env}-{algorithm}"
    grid = list(product(gammas, learning_rates))
    budget = (
        f"{resolved_total_timesteps(base)} environment steps"
        if algorithm in {"a2c", "ppo", "sac"}
        else f"{base.episodes} episodes"
    )
    print(f"Sweep {group}: {len(grid)} runs, {budget} each")
    for gamma, learning_rate in grid:
        print(f"  gamma={gamma:g}  learning_rate={learning_rate:g}")
    if dry_run:
        return None

    results: list[dict] = []
    summary_path = Path("results") / "a4" / f"{env}_{algorithm}_sweep_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if resume and summary_path.exists():
        results = json.loads(summary_path.read_text(encoding="utf-8")).get("runs", [])
        done = {(float(item["gamma"]), float(item["learning_rate"])) for item in results}
        grid = [point for point in grid if (float(point[0]), float(point[1])) not in done]
        print(f"Resuming: {len(results)} grid points already done, {len(grid)} left")
        if not grid:
            return summary_path

    def save() -> None:
        best = max(results, key=lambda item: item["eval"]["reward"]["mean"]) if results else None
        summary_path.write_text(
            json.dumps({"env": env, "algorithm": algorithm, "best": best, "runs": results}, indent=2),
            encoding="utf-8",
        )

    sweep_started = False
    if use_wandb and results:
        # A resumed sweep: the remaining points are not a full grid, so each one is logged as an
        # ordinary W&B run in the sweep's group (the group then holds every grid point).
        try:
            import wandb

            if not wandb.login(prompt=False, relogin=False):
                raise RuntimeError("not logged in; run `wandb login`")
            sweep_started = True
            for gamma, learning_rate in grid:
                with wandb.init(
                    project=base.wandb_project,
                    entity=base.wandb_entity,
                    group=group,
                    config={"gamma": gamma, "learning_rate": learning_rate},
                ) as run:
                    results.append(run_grid_point(base, gamma, learning_rate, group, run))
                    save()
        except Exception as exc:
            if sweep_started:
                raise
            print(f"W&B unavailable ({exc}). Running the remaining points locally without W&B.")
    elif use_wandb:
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
    defaults = default_config().pg_sweep_values
    parser.add_argument("--env", required=True, choices=ENVIRONMENTS)
    parser.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(defaults["gamma"]))
    parser.add_argument("--learning-rates", type=float, nargs="+", default=list(defaults["learning_rate"]))
    parser.add_argument("--total-timesteps", type=int, help="Environment steps per run (A2C/PPO/SAC)")
    parser.add_argument("--episodes", type=int, help="Training episodes per run (DQN/DDQN only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", help="W&B project (default: the one in config/defaults.py)")
    parser.add_argument("--no-wandb", action="store_true", help="Run the grid locally without W&B")
    parser.add_argument("--dry-run", action="store_true", help="Print the grid and exit")
    parser.add_argument("--resume", action="store_true", help="Skip grid points already in the sweep summary")


def run_from_args(args: argparse.Namespace) -> None:
    run_sweep(
        env=args.env,
        algorithm=args.algorithm,
        gammas=tuple(args.gammas),
        learning_rates=tuple(args.learning_rates),
        total_timesteps=args.total_timesteps,
        episodes=args.episodes,
        seed=args.seed,
        use_wandb=not args.no_wandb,
        project=args.project,
        dry_run=args.dry_run,
        resume=args.resume,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid hyperparameter tuning over gamma and learning rate")
    add_sweep_options(parser)
    run_from_args(parser.parse_args())


if __name__ == "__main__":
    main()
