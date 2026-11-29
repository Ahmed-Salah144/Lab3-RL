import argparse
from dataclasses import replace
from datetime import datetime
from config.naming import experiment_name
from config.defaults import default_config
from training.train import train_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one-factor-at-a-time hyperparameter experiments")
    parser.add_argument("--env", default="CartPole-v1", choices=("CartPole-v1", "Acrobot-v1", "MountainCar-v0"))
    parser.add_argument("--algorithm", default="dqn", choices=("dqn", "ddqn"))
    parser.add_argument("--experiment-name", default="one-factor")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-update-type", choices=("hard", "soft"))
    parser.add_argument("--target-update-frequency", type=int)
    parser.add_argument("--target-update-tau", type=float)
    parser.add_argument("--hidden-sizes", help="Comma-separated hidden layer sizes, e.g. 128,128")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    base = replace(
        default_config(),
        env=args.env,
        algorithm=args.algorithm,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        target_update_type="hard",
        target_update_interval=200,
        hidden_sizes=(64, 64),
        seed=args.seed,
    )
    updates = {
        "target_update_type": args.target_update_type,
        "target_update_interval": args.target_update_frequency,
        "target_update_tau": args.target_update_tau,
    }
    if args.hidden_sizes is not None:
        updates["hidden_sizes"] = tuple(int(width.strip()) for width in args.hidden_sizes.split(",") if width.strip())
    base = replace(base, **{key: value for key, value in updates.items() if value is not None})
    if args.episodes is not None:
        base = replace(base, episodes=args.episodes)
    run_group = args.experiment_name
    run_index = 0
    for parameter, values in base.sweep_values.items():
        for value in values:
            run_index += 1
            updates = {parameter: value}
            if parameter == "constant_epsilon":
                updates.update({"epsilon_mode": "constant", "epsilon_start": value})
            elif parameter == "epsilon_decay":
                updates["epsilon_mode"] = "decay"
            elif parameter == "target_update_tau":
                updates["target_update_type"] = "soft"
            elif parameter == "target_update_interval":
                updates["target_update_type"] = "hard"
            config = replace(base, **updates)
            run_name = experiment_name(
                config,
                timestamp=f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{run_index:02d}-{parameter}",
            )
            print(f"Running {parameter}={value} in group {run_group}")
            train_agent(config, run_name, use_wandb=not args.no_wandb, wandb_group=run_group)


if __name__ == "__main__":
    main()