import argparse
from dataclasses import replace
from datetime import datetime

from config.defaults import default_config
from scripts.record_video import record
from training.evaluate import evaluate_checkpoint
from training.train import train_agent


def add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--algorithm", choices=("dqn", "ddqn"))
    parser.add_argument("--env", choices=("CartPole-v1", "Acrobot-v1", "MountainCar-v0"))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--epsilon-decay", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--buffer-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--no-wandb", action="store_true")


def config_from_args(args: argparse.Namespace):
    config = default_config()
    updates = {
        "algorithm": args.algorithm,
        "env": args.env,
        "gamma": args.gamma,
        "epsilon_decay": args.epsilon_decay,
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    updates = {key: value for key, value in updates.items() if value is not None}
    if args.command == "train" and args.episodes is not None:
        updates["episodes"] = args.episodes
    return replace(config, **updates)


def main() -> None:
    parser = argparse.ArgumentParser(description="DQN/DDQN RL assignment")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate", "record"):
        command_parser = subparsers.add_parser(command)
        add_common_options(command_parser)
    args = parser.parse_args()
    config = config_from_args(args)

    if args.command == "train":
        run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
        train_agent(config, run_name, use_wandb=not args.no_wandb)
    elif args.command == "evaluate":
        if not args.checkpoint:
            parser.error("evaluate requires --checkpoint")
        evaluate_checkpoint(args.checkpoint, episodes=args.episodes, seed=args.seed, use_wandb=not args.no_wandb)
    else:
        if not args.checkpoint:
            parser.error("record requires --checkpoint")
        record(args.checkpoint, episodes=args.episodes or 1, seed=args.seed)


if __name__ == "__main__":
    main()