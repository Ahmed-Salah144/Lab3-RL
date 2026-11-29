"""Figures and a summary table for the MountainCar-v0 sweep.

Reads results/mountaincar_sweep_summary.json plus each run's _train.csv and _eval.csv, and writes
figures and a markdown table into results/mountaincar/.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
OUT = RESULTS / "mountaincar"
SWEEP = ("gamma", "epsilon_decay", "learning_rate", "buffer_size", "batch_size")
ALGOS = ("dqn", "ddqn")


def read_csv(path: Path, column: str) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        return np.array([float(row[column]) for row in csv.DictReader(handle)])


def smooth(values: np.ndarray, window: int = 50) -> np.ndarray:
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def load_runs() -> list[dict]:
    runs = json.loads((RESULTS / "mountaincar_sweep_summary.json").read_text(encoding="utf-8"))
    for run in runs:
        stem = Path(run["checkpoint"]).stem
        run["train_reward"] = read_csv(RESULTS / f"{stem}_train.csv", "reward")
        run["train_time"] = read_csv(RESULTS / f"{stem}_train.csv", "training_wall_time")[-1]
        run["train_steps"] = read_csv(RESULTS / f"{stem}_train.csv", "total_steps")[-1]
        run["eval_length"] = read_csv(RESULTS / f"{stem}_eval.csv", "episode_length")
        rewards = run["train_reward"]
        hits = np.nonzero(rewards > -200)[0]
        run["first_success"] = int(hits[0] + 1) if len(hits) else None
        run["train_successes"] = int(len(hits))
    return runs


def runs_for(runs: list[dict], algorithm: str, parameter: str) -> list[tuple[object, dict]]:
    selected = []
    for run in runs:
        if run["algorithm"] != algorithm:
            continue
        if run["parameter"] == parameter:
            selected.append((run["value"], run))
        elif run["parameter"] == "baseline":
            selected.append((run["params"][parameter], run))
    return sorted(selected, key=lambda item: item[0])


def plot_parameter(runs: list[dict], parameter: str) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    for column, algorithm in enumerate(ALGOS):
        entries = runs_for(runs, algorithm, parameter)
        curve_axis, box_axis = axes[0][column], axes[1][column]
        for value, run in entries:
            curve_axis.plot(smooth(run["train_reward"]), label=f"{parameter}={value}")
        curve_axis.set_title(f"{algorithm.upper()} training reward (50-ep moving avg)")
        curve_axis.set_xlabel("Episode")
        curve_axis.set_ylabel("Reward")
        curve_axis.legend(fontsize=8)
        box_axis.boxplot([run["eval_length"] for _, run in entries], tick_labels=[str(value) for value, _ in entries])
        box_axis.set_title(f"{algorithm.upper()} test episode duration (100 episodes)")
        box_axis.set_xlabel(parameter)
        box_axis.set_ylabel("Steps to goal (200 = failed)")
        box_axis.set_ylim(0, 210)
    figure.suptitle(f"MountainCar-v0: effect of {parameter}")
    figure.tight_layout()
    figure.savefig(OUT / f"effect_{parameter}.png", dpi=130)
    plt.close(figure)


def plot_baseline(runs: list[dict]) -> None:
    baselines = {run["algorithm"]: run for run in runs if run["parameter"] == "baseline"}
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for algorithm in ALGOS:
        run = baselines.get(algorithm)
        if run is None:
            continue
        axes[0].plot(smooth(run["train_reward"]), label=algorithm.upper())
        axes[1].plot(run["eval_length"], marker=".", linestyle="-", label=algorithm.upper())
    axes[0].set_title("Training reward (50-ep moving avg)")
    axes[0].set_xlabel("Episode")
    axes[1].set_title("Test episode duration per episode")
    axes[1].set_xlabel("Test episode")
    axes[1].set_ylabel("Steps (200 = failed)")
    axes[1].set_ylim(0, 210)
    present = [a for a in ALGOS if a in baselines]
    axes[2].boxplot([baselines[a]["eval_length"] for a in present], tick_labels=[a.upper() for a in present])
    axes[2].set_title("Test episode duration distribution")
    axes[2].set_ylim(0, 210)
    for axis in axes[:2]:
        axis.legend()
    figure.suptitle("MountainCar-v0 baseline: DQN vs DDQN")
    figure.tight_layout()
    figure.savefig(OUT / "baseline_dqn_vs_ddqn.png", dpi=130)
    plt.close(figure)


def table(runs: list[dict]) -> str:
    lines = [
        "| Algorithm | Setting | Train time (s) | Train steps | First success (ep) | Train successes | Test mean steps | Test std | Test min | Test max | Test solved % |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    order = {name: index for index, name in enumerate(("baseline",) + SWEEP)}
    for run in sorted(runs, key=lambda r: (r["algorithm"], order.get(r["parameter"], 99), str(r["value"]))):
        lengths = run["eval_length"]
        setting = "baseline" if run["parameter"] == "baseline" else f"{run['parameter']}={run['value']}"
        solved = 100.0 * np.mean(lengths < 200)
        lines.append(
            f"| {run['algorithm'].upper()} | {setting} | {run['train_time']:.0f} | {int(run['train_steps'])} | "
            f"{run['first_success'] or '-'} | {run['train_successes']} | {lengths.mean():.1f} | {lengths.std():.1f} | "
            f"{int(lengths.min())} | {int(lengths.max())} | {solved:.0f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    plot_baseline(runs)
    for parameter in SWEEP:
        plot_parameter(runs, parameter)
    markdown = table(runs)
    (OUT / "summary_table.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
