"""Parallel MountainCar-v0 experiments: train, then evaluate each run for 100 greedy test episodes.

Usage:
    python -m scripts.mountaincar_experiments --stage pilot --workers 8
    python -m scripts.mountaincar_experiments --stage sweep --workers 10
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

ENV = "MountainCar-v0"

# Baseline chosen from the pilot stage; every sweep run changes exactly one of these.
BASELINE = dict(
    gamma=0.99,
    epsilon_decay=0.99,
    learning_rate=0.001,
    buffer_size=50000,
    batch_size=64,
    target_update_type="hard",
    target_update_interval=200,
    hidden_sizes=(64, 64),
    episodes=800,
)

SWEEP = {
    "gamma": (0.95, 0.99, 0.999),
    "epsilon_decay": (0.95, 0.99, 0.995),
    "learning_rate": (0.0001, 0.001, 0.005),
    "buffer_size": (5000, 50000, 200000),
    "batch_size": (32, 64, 128),
}

# Published tuned DQN config (RL Baselines3 Zoo / sb3 dqn-MountainCar-v0), mapped onto this codebase:
# linear epsilon 1.0 -> 0.07 over the first 20% of 120k steps (~120 episodes) becomes decay 0.978/episode, floor 0.07.
ZOO = dict(
    gamma=0.98,
    epsilon_decay=0.978,
    epsilon_min=0.07,
    learning_rate=0.004,
    buffer_size=10000,
    batch_size=128,
    target_update_type="hard",
    target_update_interval=600,
    hidden_sizes=(256, 256),
    episodes=800,
)

PILOT = [
    {},
    {"target_update_interval": 200},
    {"hidden_sizes": (128, 128)},
    {"episodes": 1000, "epsilon_decay": 0.995},
]


def run_one(job: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from config.defaults import default_config
    from training.evaluate import evaluate_checkpoint
    from training.train import train_agent

    config = replace(default_config(), env=ENV, algorithm=job["algorithm"], **job["params"])
    checkpoint = train_agent(config, job["name"], use_wandb=job["wandb"], wandb_group=job["group"])
    _, summary_path = evaluate_checkpoint(checkpoint, use_wandb=job["wandb"])
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return {**job, "checkpoint": str(checkpoint), "summary": summary}


def build_jobs(stage: str, algorithms: list[str], wandb: bool, tag: str) -> list[dict]:
    jobs = []
    for algorithm in algorithms:
        if stage == "zoo":
            jobs.append({"label": "zoo", "parameter": "zoo", "value": None, "params": dict(ZOO)})
        elif stage == "pilot":
            for index, override in enumerate(PILOT):
                params = {**BASELINE, **override}
                jobs.append({"label": f"pilot{index}", "params": params})
        else:
            # The baseline value of every parameter is the same run, so train it once and share it.
            jobs.append({"label": "baseline", "parameter": "baseline", "value": None, "params": dict(BASELINE)})
            for parameter, values in SWEEP.items():
                for value in values:
                    if BASELINE[parameter] == value:
                        continue
                    params = {**BASELINE, parameter: value}
                    jobs.append({"label": f"{parameter}={value}", "parameter": parameter, "value": value, "params": params})
        for job in jobs:
            job.setdefault("algorithm", algorithm)
    for job in jobs:
        safe = job["label"].replace("=", "-")
        job["name"] = f"{ENV}_{job['algorithm']}_{tag}_{safe}"
        job["group"] = f"mountaincar-{tag}"
        job["wandb"] = wandb
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("pilot", "sweep", "zoo"), required=True)
    parser.add_argument("--algorithms", default="dqn,ddqn")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--only", help="Comma-separated job labels to run, e.g. gamma=0.95,batch_size=32")
    parser.add_argument("--episodes", type=int, help="Override the episode count (used for extended runs)")
    parser.add_argument("--tag", help="Name tag for outputs; defaults to the stage name")
    args = parser.parse_args()
    algorithms = [name.strip() for name in args.algorithms.split(",")]
    tag = args.tag or args.stage
    jobs = build_jobs(args.stage, algorithms, not args.no_wandb, tag)
    if args.only:
        wanted = {label.strip() for label in args.only.split(",")}
        jobs = [job for job in jobs if job["label"] in wanted]
    if args.episodes:
        for job in jobs:
            job["params"]["episodes"] = args.episodes
    output = Path("results") / f"mountaincar_{tag}_{'-'.join(algorithms)}_summary.json"
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # keep the rest of the sweep alive
                print(f"FAILED {job['name']}: {exc}", flush=True)
                continue
            results.append(result)
            length = result["summary"]["episode_length"]
            print(f"DONE {job['name']}: eval length mean={length['mean']:.1f} std={length['std']:.1f}", flush=True)
            output.write_text(json.dumps(results, indent=2, default=list), encoding="utf-8")
    print(f"Summary written to {output}")


if __name__ == "__main__":
    main()
