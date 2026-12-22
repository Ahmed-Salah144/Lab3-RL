from dataclasses import dataclass, field

import torch


@dataclass
class RLConfig:
    env: str = "CartPole-v1"
    algorithm: str = "ppo"
    gamma: float = 0.9
    learning_rate: float = 1e-3
    buffer_size: int = 10000  # replay memory capacity (SAC)
    batch_size: int = 64  # replay memory batch size (SAC)
    hidden_sizes: tuple[int, ...] = (128, 128)
    seed: int = 42
    eval_episodes: int = 100
    moving_average_window: int = 100
    wandb_project: str = "rl-lab4-selected"
    wandb_entity: str | None = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # Policy-gradient settings (A2C / PPO / SAC). Only slide-specified parameters and essential defaults.
    train_episodes: int | None = None  # None -> per-environment default, see resolved_train_episodes
    n_steps: int | None = None  # rollout length; None -> 16 for A2C, 1024 for PPO
    clip_ratio: float = 0.2  # PPO-Clip epsilon (slides 58-62)
    ppo_epochs: int = 10  # Adam passes per PPO rollout (slide 61)
    minibatch_size: int = 64  # minibatch size for PPO updates (slide 61)
    sac_alpha: float = 0.05  # fixed SAC entropy regularization factor alpha (slides 38-44)
    pg_sweep_values: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {
            "gamma": (0.5, 0.7, 0.9),
            "learning_rate": (1e-3, 1e-4, 1e-5),
        }
    )


def default_config() -> RLConfig:
    return RLConfig()


DEFAULT_TRAIN_EPISODES = {"CartPole-v1": 500, "Acrobot-v1": 500, "MountainCar-v0": 500}


def resolved_train_episodes(config: RLConfig) -> int:
    if config.train_episodes is not None:
        return config.train_episodes
    return DEFAULT_TRAIN_EPISODES.get(config.env, 500)


def resolved_n_steps(config: RLConfig) -> int:
    if config.n_steps is not None:
        return config.n_steps
    return 1024 if config.algorithm.lower() == "ppo" else 16
