import csv
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from agents.factory import make_agent
from agents.rollout_buffer import RolloutBuffer
from config.defaults import RLConfig, resolved_train_episodes
from training.env_utils import create_env, get_space_dimensions, seed_everything
from training.tracking import finish_wandb, log_metrics, start_wandb

CSV_FIELDS = (
    "episode",
    "env_steps",
    "reward",
    "episode_length",
    "loss",
    "moving_average_reward",
    "training_wall_time_seconds",
)


def train_agent(
    config: RLConfig,
    run_name: str,
    use_wandb: bool = True,
    wandb_group: str | None = None,
    wandb_run=None,
) -> Path:
    """Train A2C, PPO, or SAC for a fixed number of episodes."""
    seed_everything(config.seed)
    env = create_env(config.env)
    state_dim, action_dim = get_space_dimensions(env)
    agent = make_agent(config, state_dim, action_dim)
    num_episodes = resolved_train_episodes(config)
    checkpoint_path = Path("checkpoints") / f"{run_name}.pt"
    csv_path = Path("results") / f"{run_name}_train.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    owns_run = wandb_run is None
    run = wandb_run if wandb_run is not None else (start_wandb(config, run_name, wandb_group) if use_wandb else None)
    if run is not None:
        # x-axis metrics: logged, but with no charts of their own
        run.define_metric("episode", hidden=True)
        run.define_metric("step", hidden=True)

        run.define_metric("episode_length", step_metric="episode")
        run.define_metric("loss", step_metric="step")
        run.define_metric("epsilon", step_metric="step")
        run.define_metric("training_time_seconds", step_metric="step")
    recent_rewards: deque[float] = deque(maxlen=config.moving_average_window)
    rollout = RolloutBuffer(agent.device) if agent.on_policy else None
    total_env_steps = 0
    started_at = time.perf_counter()

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for episode in range(1, num_episodes + 1):
                state, _ = env.reset(seed=config.seed + episode - 1)
                episode_reward = 0.0
                episode_length = 0
                losses: list[float] = []

                while True:
                    if agent.on_policy:
                        action, log_prob, value = agent.act(state)
                    else:
                        action = agent.act(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    total_env_steps += 1
                    episode_length += 1
                    episode_reward += float(reward)

                    if agent.on_policy:
                        # After a time-limit truncation the episode is cut, but the state still has value.
                        bootstrap_value = agent.value(next_state) if truncated and not terminated else 0.0
                        rollout.add(state, action, reward, value, log_prob, done, bootstrap_value)
                        if len(rollout) >= agent.n_steps or (done and episode == num_episodes):
                            last_value = 0.0 if done else agent.value(next_state)
                            metrics = agent.update(
                                rollout.compute(last_value, config.gamma, use_rewards_to_go=agent.use_rewards_to_go)
                            )
                            rollout.clear()
                            losses.append(metrics["loss"])
                            log_metrics(run, {"step": total_env_steps, "loss": metrics["loss"]})
                    else:
                        agent.replay_buffer.store(state, action, reward, next_state, terminated)
                        metrics = agent.train_step()
                        if metrics is not None:
                            losses.append(metrics["loss"])
                            log_metrics(run, {"step": total_env_steps, "loss": metrics["loss"]})

                    state = next_state
                    if done:
                        break

                recent_rewards.append(episode_reward)
                mean_loss = sum(losses) / len(losses) if losses else 0.0
                moving_avg = sum(recent_rewards) / len(recent_rewards)
                elapsed = time.perf_counter() - started_at
                row = {
                    "episode": episode,
                    "env_steps": total_env_steps,
                    "reward": episode_reward,
                    "episode_length": episode_length,
                    "loss": mean_loss,
                    "moving_average_reward": moving_avg,
                    "training_wall_time_seconds": elapsed,
                }
                writer.writerow(row)
                csv_file.flush()
                log_metrics(run, {
                    "episode": episode,
                    "episode_length": episode_length,
                    "moving_average_reward": moving_avg,
                })
                step_metrics = {"step": total_env_steps, "training_time_seconds": elapsed}
                if hasattr(agent, "epsilon"):
                    step_metrics["epsilon"] = agent.epsilon
                log_metrics(run, step_metrics)
                if episode % 10 == 0 or episode == num_episodes:
                    print(
                        f"Episode {episode}/{num_episodes} (env_steps={total_env_steps}): "
                        f"reward={episode_reward:.1f}, length={episode_length} steps, "
                        f"avg{config.moving_average_window}={moving_avg:.1f}, loss={mean_loss:.4f}"
                    )

        agent.save_checkpoint(checkpoint_path, asdict(config))
        print(f"Checkpoint saved to {checkpoint_path}")
        print(f"Training log saved to {csv_path}")
        return checkpoint_path
    finally:
        env.close()
        if owns_run:
            finish_wandb(run)