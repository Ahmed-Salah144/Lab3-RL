import argparse
from dataclasses import replace
from datetime import datetime

from config.defaults import default_config
from training.train import train_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one-factor-at-a-time hyperparameter experiments")
    parser.add_argument("--env", default="CartPole-v1", choices=("CartPole-v1", "Acrobot-v1", "MountainCar-v0"))
    parser.add_argument("--algorithm", default="dqn", choices=("dqn", "ddqn"))
    parser.add_argument("--experiment-name", default="one-factor")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    base = replace(default_config(), env=args.env, algorithm=args.algorithm)
    if args.episodes is not None:
        base = replace(base, episodes=args.episodes)
    run_group = args.experiment_name
    run_index = 0
    for parameter, values in base.sweep_values.items():
        for value in values:
            run_index += 1
            config = replace(base, **{parameter: value})
            run_name = f"{args.env}_{args.algorithm}_{parameter}-{value}_{datetime.now().strftime('%Y%m%d-%H%M%S')}-{run_index}"
            print(f"Running {parameter}={value} in group {run_group}")
            train_agent(config, run_name, use_wandb=not args.no_wandb, wandb_group=run_group)


if __name__ == "__main__":
    main()