import csv
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from agents.factory import make_agent
from agents.rollout_buffer import RolloutBuffer
from config.defaults import RLConfig, resolved_total_timesteps
from training.env_utils import create_env, get_space_dimensions, seed_everything
from training.tracking import finish_wandb, log_metrics, start_wandb

CSV_FIELDS = (
    "episode",
    "reward",
    "episode_length",
    "epsilon",
    "loss",
    "moving_average_reward",
    "total_steps",
    "training_wall_time",
)


def train_pg_agent(
    config: RLConfig,
    run_name: str,
    use_wandb: bool = True,
    wandb_group: str | None = None,
    wandb_run=None,
) -> Path:
    """Train A2C, PPO or SAC for a fixed budget of environment steps.

    Writes the same per-episode CSV columns as the DQN trainer (epsilon stays 0: these agents
    explore by sampling from their policy). Pass `wandb_run` to log into a run the caller owns.
    """
    seed_everything(config.seed)
    env = create_env(config.env)
    state_dim, action_dim = get_space_dimensions(env)
    agent = make_agent(config, state_dim, action_dim)
    total_timesteps = resolved_total_timesteps(config)
    checkpoint_path = Path("checkpoints") / f"{run_name}.pt"
    csv_path = Path("results") / f"{run_name}_train.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    owns_run = wandb_run is None
    run = wandb_run if wandb_run is not None else (start_wandb(config, run_name, wandb_group) if use_wandb else None)
    recent_rewards: deque[float] = deque(maxlen=config.moving_average_window)
    rollout = RolloutBuffer(agent.device) if agent.on_policy else None
    started_at = time.perf_counter()

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            episode = 0
            episode_reward = 0.0
            episode_length = 0
            losses: list[float] = []
            state, _ = env.reset(seed=config.seed)
            for total_steps in range(1, total_timesteps + 1):
                if agent.on_policy:
                    action, log_prob, value = agent.act(state)
                elif total_steps <= config.sac_start_steps:
                    action = int(env.action_space.sample())
                else:
                    action = agent.act(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                if agent.on_policy:
                    # After a time-limit truncation the episode is cut, but the state still has value.
                    bootstrap_value = agent.value(next_state) if truncated and not terminated else 0.0
                    rollout.add(state, action, reward, value, log_prob, done, bootstrap_value)
                    if len(rollout) >= agent.n_steps:
                        last_value = 0.0 if done else agent.value(next_state)
                        metrics = agent.update(rollout.compute(last_value, config.gamma, config.gae_lambda))
                        rollout.clear()
                        losses.append(metrics["loss"])
                else:
                    agent.replay_buffer.store(state, action, reward, next_state, terminated)
                    if total_steps > config.sac_start_steps and total_steps % config.sac_update_every == 0:
                        metrics = agent.train_step()
                        if metrics is not None:
                            losses.append(metrics["loss"])

                episode_reward += float(reward)
                episode_length += 1
                state = next_state
                if not done:
                    continue

                episode += 1
                recent_rewards.append(episode_reward)
                row = {
                    "episode": episode,
                    "reward": episode_reward,
                    "episode_length": episode_length,
                    "epsilon": 0.0,
                    "loss": sum(losses) / len(losses) if losses else 0.0,
                    "moving_average_reward": sum(recent_rewards) / len(recent_rewards),
                    "total_steps": total_steps,
                    "training_wall_time": time.perf_counter() - started_at,
                }
                writer.writerow(row)
                csv_file.flush()
                log_metrics(run, row, step=episode)
                if episode % 10 == 0:
                    print(
                        f"Step {total_steps}/{total_timesteps} episode {episode}: reward={episode_reward:.1f}, "
                        f"avg{config.moving_average_window}={row['moving_average_reward']:.1f}, loss={row['loss']:.4f}"
                    )
                episode_reward = 0.0
                episode_length = 0
                losses = []
                state, _ = env.reset(seed=config.seed + episode)

        agent.save_checkpoint(checkpoint_path, asdict(config))
        print(f"Checkpoint saved to {checkpoint_path}")
        print(f"Training log saved to {csv_path}")
        return checkpoint_path
    finally:
        env.close()
        if owns_run:
            finish_wandb(run)
