import argparse
from dataclasses import replace

from agents.factory import ALGORITHMS
from config.defaults import default_config
from config.naming import experiment_name
from scripts.run import add_run_options
from scripts.run import run_from_args as run_single_from_args
from scripts.sweep import ENVIRONMENTS, add_sweep_options, run_from_args
from training.evaluate import evaluate_checkpoint
from training.record import record
from training.train import train_agent


def add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    parser.add_argument("--env", choices=ENVIRONMENTS)
    parser.add_argument("--gamma", type=float, help="Discount factor")
    parser.add_argument("--learning-rate", type=float, help="Optimizer learning rate")
    parser.add_argument("--episodes", type=int, help="Episodes for training, evaluation, or recording")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--no-wandb", action="store_true")


def config_from_args(args: argparse.Namespace):
    config = default_config()
    updates = {
        "algorithm": args.algorithm,
        "env": args.env,
        "gamma": args.gamma,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
    }
    updates = {key: value for key, value in updates.items() if value is not None}
    if args.command == "train" and args.episodes is not None:
        updates["train_episodes"] = args.episodes
    return replace(config, **updates)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assignment 4: A2C, PPO, SAC")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate", "record"):
        command_parser = subparsers.add_parser(command)
        add_common_options(command_parser)
    add_run_options(subparsers.add_parser("run", help="Train, evaluate and record one configuration"))
    add_sweep_options(subparsers.add_parser("sweep", help="Run the 9 gamma x learning_rate sweeps"))
    args = parser.parse_args()
    if args.command == "run":
        run_single_from_args(args)
        return
    if args.command == "sweep":
        run_from_args(args)
        return
    config = config_from_args(args)

    if args.command == "train":
        run_name = experiment_name(config)
        train_agent(config, run_name, use_wandb=not args.no_wandb)
    elif args.command == "evaluate":
        if not args.checkpoint:
            parser.error("evaluate requires --checkpoint")
        evaluate_checkpoint(args.checkpoint, episodes=args.episodes, seed=args.seed, use_wandb=not args.no_wandb)
    else:
        if not args.checkpoint:
            parser.error("record requires --checkpoint")
        record(args.checkpoint, episodes=args.episodes or 1, seed=args.seed, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()