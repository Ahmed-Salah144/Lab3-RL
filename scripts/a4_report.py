"""Build the Assignment 4 figures and summary table from the sweep results.

Reads results/a4/*_sweep_summary.json (written by scripts/sweep.py) and writes, per environment:
test-duration figure, training curves, gamma x learning-rate heatmaps, plus one markdown table
that also lists the best DQN/DDQN test results from Assignment 3.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENVIRONMENTS = ("CartPole-v1", "Acrobot-v1", "MountainCar-v0")
ALGORITHMS = ("a2c", "ppo", "sac")
COLORS = {"a2c": "#1b9e77", "ppo": "#d95f02", "sac": "#7570b3", "dqn": "#666666", "ddqn": "#a6761d"}
# CartPole is better when episodes last longer; the other two are better when they end sooner.
LONGER_IS_BETTER = {"CartPole-v1": True, "Acrobot-v1": False, "MountainCar-v0": False}


def read_column(path: Path, columns: tuple[str, ...]) -> list[list[float]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    return [[float(row[column]) for row in rows] for column in columns]


def load_sweeps(a4_dir: Path) -> dict[tuple[str, str], dict]:
    sweeps = {}
    for path in sorted(a4_dir.glob("*_sweep_summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("runs"):
            sweeps[(data["env"], data["algorithm"])] = data
    return sweeps


def best_previous_results(result_dir: Path) -> dict[tuple[str, str], dict]:
    """Best 100-episode DQN/DDQN test result per environment from the Assignment 3 summaries."""
    best: dict[tuple[str, str], dict] = {}
    for path in result_dir.glob("*_eval_summary.json"):
        for env in ENVIRONMENTS:
            for algorithm in ("dqn", "ddqn"):
                if not path.name.startswith(f"{env}_{algorithm}_"):
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("episodes", 0) < 100:
                    continue
                data["name"] = path.name.removesuffix("_eval_summary.json")
                key = (env, algorithm)
                if key not in best or data["reward"]["mean"] > best[key]["reward"]["mean"]:
                    best[key] = data
    return best


def plot_test_durations(env: str, sweeps: dict, previous: dict, result_dir: Path, output_dir: Path) -> None:
    entries = []
    for algorithm in ALGORITHMS:
        sweep = sweeps.get((env, algorithm))
        if sweep:
            best = sweep["best"]
            label = f"{algorithm.upper()} (gamma={best['gamma']:g}, lr={best['learning_rate']:g})"
            entries.append((algorithm, label, Path(best["eval_csv"])))
    for algorithm in ("dqn", "ddqn"):
        item = previous.get((env, algorithm))
        if item:
            entries.append((algorithm, f"{algorithm.upper()} (Assignment 3 best)", result_dir / f"{item['name']}_eval.csv"))
    entries = [entry for entry in entries if entry[2].exists()]
    if not entries:
        return
    figure, axes = plt.subplots(len(entries), 1, figsize=(9, 2.2 * len(entries)), sharex=True, squeeze=False)
    for axis, (algorithm, label, path) in zip(axes[:, 0], entries):
        (durations,) = read_column(path, ("episode_length",))
        axis.plot(range(1, len(durations) + 1), durations, marker="o", markersize=3, linewidth=1, color=COLORS[algorithm])
        axis.set_title(f"{label}: {np.mean(durations):.1f} +/- {np.std(durations):.1f} steps", fontsize=9, loc="left")
        axis.set_ylabel("Duration (steps)")
        axis.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("Test episode")
    direction = "longer is better" if LONGER_IS_BETTER[env] else "shorter is better"
    figure.suptitle(f"{env}: test episode duration, 100 greedy episodes ({direction})")
    figure.tight_layout()
    figure.savefig(output_dir / f"{env}_test_durations.png", dpi=160)
    plt.close(figure)


def plot_training_curves(env: str, sweeps: dict, output_dir: Path) -> None:
    figure, (steps_axis, time_axis) = plt.subplots(1, 2, figsize=(12, 4))
    drawn = False
    for algorithm in ALGORITHMS:
        sweep = sweeps.get((env, algorithm))
        if not sweep or not Path(sweep["best"]["train_csv"]).exists():
            continue
        best = sweep["best"]
        steps, wall_time, average = read_column(
            Path(best["train_csv"]), ("total_steps", "training_wall_time", "moving_average_reward")
        )
        label = f"{algorithm.upper()} (gamma={best['gamma']:g}, lr={best['learning_rate']:g})"
        steps_axis.plot(steps, average, label=label, color=COLORS[algorithm])
        time_axis.plot(wall_time, average, label=label, color=COLORS[algorithm])
        drawn = True
    if drawn:
        steps_axis.set_xlabel("Environment steps")
        time_axis.set_xlabel("Training wall time (s)")
        for axis in (steps_axis, time_axis):
            axis.set_ylabel("Moving-average training reward")
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
        figure.suptitle(f"{env}: training curves of the best configuration per model")
        figure.tight_layout()
        figure.savefig(output_dir / f"{env}_training_curves.png", dpi=160)
    plt.close(figure)


def plot_heatmaps(env: str, sweeps: dict, output_dir: Path) -> None:
    available = [algorithm for algorithm in ALGORITHMS if (env, algorithm) in sweeps]
    if not available:
        return
    figure, axes = plt.subplots(1, len(available), figsize=(4.6 * len(available), 4), squeeze=False)
    for axis, algorithm in zip(axes[0], available):
        runs = sweeps[(env, algorithm)]["runs"]
        gammas = sorted({run["gamma"] for run in runs})
        rates = sorted({run["learning_rate"] for run in runs}, reverse=True)
        grid = np.full((len(gammas), len(rates)), np.nan)
        for run in runs:
            grid[gammas.index(run["gamma"]), rates.index(run["learning_rate"])] = run["eval"]["reward"]["mean"]
        image = axis.imshow(grid, cmap="viridis", aspect="auto")
        middle = (np.nanmin(grid) + np.nanmax(grid)) / 2
        for row in range(len(gammas)):
            for column in range(len(rates)):
                if not np.isnan(grid[row, column]):
                    color = "black" if grid[row, column] > middle else "white"
                    axis.text(column, row, f"{grid[row, column]:.0f}", ha="center", va="center", color=color)
        axis.set_xticks(range(len(rates)), [f"{rate:g}" for rate in rates])
        axis.set_yticks(range(len(gammas)), [f"{gamma:g}" for gamma in gammas])
        axis.set_xlabel("Learning rate")
        axis.set_ylabel("Discount factor (gamma)")
        axis.set_title(algorithm.upper())
        figure.colorbar(image, ax=axis, label="Mean test reward")
    figure.suptitle(f"{env}: mean test reward over 100 episodes for each grid point")
    figure.tight_layout()
    figure.savefig(output_dir / f"{env}_tuning_heatmaps.png", dpi=160)
    plt.close(figure)


def write_table(sweeps: dict, previous: dict, output_dir: Path) -> Path:
    lines = ["# Assignment 4 summary", ""]
    for env in ENVIRONMENTS:
        lines += [f"## {env}", "", "### Best configuration per model", ""]
        lines.append("| Model | gamma | lr | Train time (s) | Train episodes | Test reward | Test duration (steps) | Min-max |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for algorithm in ALGORITHMS:
            sweep = sweeps.get((env, algorithm))
            if not sweep:
                lines.append(f"| {algorithm.upper()} | not run | | | | | | |")
                continue
            best = sweep["best"]
            evaluation = best["eval"]
            lines.append(
                f"| {algorithm.upper()} | {best['gamma']:g} | {best['learning_rate']:g} "
                f"| {best['training_wall_time']:.0f} | {best['training_episodes']:.0f} "
                f"| {evaluation['reward']['mean']:.1f} +/- {evaluation['reward']['std']:.1f} "
                f"| {evaluation['episode_length']['mean']:.1f} +/- {evaluation['episode_length']['std']:.1f} "
                f"| {evaluation['episode_length']['min']}-{evaluation['episode_length']['max']} |"
            )
        for algorithm in ("dqn", "ddqn"):
            item = previous.get((env, algorithm))
            if item:
                lines.append(
                    f"| {algorithm.upper()} (Assignment 3) | see run name | | | "
                    f"| {item['reward']['mean']:.1f} +/- {item['reward']['std']:.1f} "
                    f"| {item['episode_length']['mean']:.1f} +/- {item['episode_length']['std']:.1f} "
                    f"| {item['episode_length']['min']}-{item['episode_length']['max']} |"
                )
        for algorithm in ("dqn", "ddqn"):
            item = previous.get((env, algorithm))
            if item:
                lines += ["", f"{algorithm.upper()} (Assignment 3) run: `{item['name']}`"]
        lines += ["", "### All grid points (mean test reward +/- std, training time)", ""]
        for algorithm in ALGORITHMS:
            sweep = sweeps.get((env, algorithm))
            if not sweep:
                continue
            lines += [f"**{algorithm.upper()}**", "", "| gamma | lr | Test reward | Test duration | Train time (s) |", "| --- | --- | --- | --- | --- |"]
            for run in sorted(sweep["runs"], key=lambda item: (item["gamma"], -item["learning_rate"])):
                lines.append(
                    f"| {run['gamma']:g} | {run['learning_rate']:g} "
                    f"| {run['eval']['reward']['mean']:.1f} +/- {run['eval']['reward']['std']:.1f} "
                    f"| {run['eval']['episode_length']['mean']:.1f} +/- {run['eval']['episode_length']['std']:.1f} "
                    f"| {run['training_wall_time']:.0f} |"
                )
            lines.append("")
    path = output_dir / "summary_table.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Assignment 4 figures and summary table")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    result_dir = Path(args.results_dir)
    output_dir = result_dir / "a4"
    sweeps = load_sweeps(output_dir)
    if not sweeps:
        parser.error(f"No sweep summaries in {output_dir}. Run `python -m scripts.sweep ...` first.")
    previous = best_previous_results(result_dir)
    for env in ENVIRONMENTS:
        plot_test_durations(env, sweeps, previous, result_dir, output_dir)
        plot_training_curves(env, sweeps, output_dir)
        plot_heatmaps(env, sweeps, output_dir)
    table_path = write_table(sweeps, previous, output_dir)
    missing = [f"{env}/{algorithm}" for env in ENVIRONMENTS for algorithm in ALGORITHMS if (env, algorithm) not in sweeps]
    print(f"Figures and {table_path.name} written to {output_dir}")
    if missing:
        print(f"No sweep results yet for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
