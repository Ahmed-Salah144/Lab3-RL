import csv
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from agents.ddqn import DDQNAgent
from agents.dqn import DQNAgent
from config.defaults import RLConfig
from training.env_utils import create_env, get_space_dimensions, seed_everything
from training.tracking import finish_wandb, log_metrics, start_wandb


def train_agent(
    config: RLConfig,
    run_name: str,
    use_wandb: bool = True,
    wandb_group: str | None = None,
) -> Path:
    seed_everything(config.seed)
    env = create_env(config.env)
    state_dim, action_dim = get_space_dimensions(env)
    agent_class = DDQNAgent if config.algorithm.lower() == "ddqn" else DQNAgent
    agent = agent_class(state_dim, action_dim, config)
    checkpoint_path = Path("checkpoints") / f"{run_name}.pt"
    csv_path = Path("results") / f"{run_name}_train.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    run = start_wandb(config, run_name, wandb_group) if use_wandb else None
    recent_rewards: deque[float] = deque(maxlen=config.moving_average_window)
    total_steps = 0
    started_at = time.perf_counter()

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=("episode", "reward", "episode_length", "epsilon", "loss", "moving_average_reward", "total_steps", "training_wall_time"),
            )
            writer.writeheader()
            if config.epsilon_mode not in {"decay", "constant"}:
                raise ValueError("epsilon_mode must be 'decay' or 'constant'")
            epsilon = config.constant_epsilon if config.epsilon_mode == "constant" else config.epsilon_start
            for episode in range(config.episodes):
                state, _ = env.reset(seed=config.seed + episode)
                episode_reward = 0.0
                episode_length = 0
                losses: list[float] = []
                while True:
                    action = agent.select_action(state, epsilon)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    agent.replay_buffer.store(state, action, reward, next_state, terminated)
                    total_steps += 1
                    loss = agent.train_step(environment_steps=total_steps)
                    if loss is not None:
                        losses.append(loss)
                    episode_length += 1
                    episode_reward += float(reward)
                    state = next_state
                    if terminated or truncated:
                        break

                recent_rewards.append(episode_reward)
                average_reward = sum(recent_rewards) / len(recent_rewards)
                mean_loss = sum(losses) / len(losses) if losses else 0.0
                elapsed = time.perf_counter() - started_at
                row = {
                    "episode": episode + 1,
                    "reward": episode_reward,
                    "episode_length": episode_length,
                    "epsilon": epsilon,
                    "loss": mean_loss,
                    "moving_average_reward": average_reward,
                    "total_steps": total_steps,
                    "training_wall_time": elapsed,
                }
                writer.writerow(row)
                csv_file.flush()
                log_metrics(run, row, step=episode + 1)
                print(
                    f"Episode {episode + 1}/{config.episodes}: reward={episode_reward:.1f}, "
                    f"length={episode_length}, epsilon={epsilon:.4f}, loss={mean_loss:.4f}"
                )
                if config.epsilon_mode == "decay":
                    epsilon = max(config.epsilon_min, epsilon * config.epsilon_decay)

        agent.save_checkpoint(checkpoint_path, asdict(config))
        print(f"Checkpoint saved to {checkpoint_path}")
        print(f"Training log saved to {csv_path}")
        return checkpoint_path
    finally:
        env.close()
        finish_wandb(run)