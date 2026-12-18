import argparse
from dataclasses import replace
from config.defaults import default_config
from config.naming import experiment_name
from scripts.record_video import record
from scripts.sweep import add_sweep_options, run_from_args
from training.evaluate import evaluate_checkpoint
from training.train import train_agent


def add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--algorithm", choices=("dqn", "ddqn", "a2c", "ppo", "sac"))
    parser.add_argument("--env", choices=("CartPole-v1", "Acrobot-v1", "MountainCar-v0"))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--total-timesteps", type=int, help="Training length in environment steps (A2C/PPO/SAC)")
    parser.add_argument("--n-steps", type=int, help="Rollout length (A2C/PPO)")
    parser.add_argument("--gae-lambda", type=float)
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--clip-ratio", type=float, help="PPO clip range")
    parser.add_argument("--ppo-epochs", type=int)
    parser.add_argument("--sac-alpha", type=float, help="Initial SAC entropy temperature")
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--epsilon-decay", type=float)
    parser.add_argument("--epsilon-mode", choices=("decay", "constant"))
    parser.add_argument("--constant-epsilon", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--buffer-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--target-update-type", choices=("hard", "soft"))
    parser.add_argument("--target-update-frequency", type=int)
    parser.add_argument("--target-update-tau", type=float)
    parser.add_argument("--hidden-sizes", help="Comma-separated hidden layer sizes, e.g. 128,128")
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
        "epsilon_mode": args.epsilon_mode,
        "constant_epsilon": args.constant_epsilon,
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "batch_size": args.batch_size,
        "warmup_steps": args.warmup_steps,
        "target_update_type": args.target_update_type,
        "target_update_interval": args.target_update_frequency,
        "target_update_tau": args.target_update_tau,
        "seed": args.seed,
        "n_steps": args.n_steps,
        "gae_lambda": args.gae_lambda,
        "entropy_coef": args.entropy_coef,
        "clip_ratio": args.clip_ratio,
        "ppo_epochs": args.ppo_epochs,
        "sac_alpha": args.sac_alpha,
    }
    updates = {key: value for key, value in updates.items() if value is not None}
    if args.constant_epsilon is not None and args.epsilon_mode is None:
        updates["epsilon_mode"] = "constant"
    if args.hidden_sizes is not None:
        try:
            hidden_sizes = tuple(int(width.strip()) for width in args.hidden_sizes.split(",") if width.strip())
        except ValueError as exc:
            raise SystemExit("--hidden-sizes must be comma-separated positive integers") from exc
        if not hidden_sizes or any(width <= 0 for width in hidden_sizes):
            raise SystemExit("--hidden-sizes must contain positive integers")
        updates["hidden_sizes"] = hidden_sizes
    if args.command == "train" and args.episodes is not None:
        updates["episodes"] = args.episodes
    if args.command == "train" and args.total_timesteps is not None:
        updates["total_timesteps"] = args.total_timesteps
    return replace(config, **updates)


def main() -> None:
    parser = argparse.ArgumentParser(description="RL assignments: DQN, DDQN, A2C, PPO, SAC")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate", "record"):
        command_parser = subparsers.add_parser(command)
        add_common_options(command_parser)
    add_sweep_options(subparsers.add_parser("sweep", help="Grid-tune gamma and learning rate"))
    args = parser.parse_args()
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