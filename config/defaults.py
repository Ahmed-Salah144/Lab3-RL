from dataclasses import dataclass, field

import torch


@dataclass
class RLConfig:
    env: str = "CartPole-v1"
    algorithm: str = "dqn"
    gamma: float = 0.99
    learning_rate: float = 0.001
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    buffer_size: int = 10000
    batch_size: int = 64
    target_update_interval: int = 100
    episodes: int = 500
    hidden_sizes: tuple[int, ...] = (128, 128)
    gradient_clip_norm: float = 10.0
    seed: int = 42
    eval_episodes: int = 100
    moving_average_window: int = 100
    wandb_project: str = "rl-lab3"
    wandb_entity: str | None = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    sweep_values: dict[str, tuple[float | int, ...]] = field(
        default_factory=lambda: {
            "gamma": (0.95, 0.99, 0.999),
            "epsilon_decay": (0.99, 0.995, 0.999),
            "learning_rate": (0.0001, 0.001, 0.005),
            "buffer_size": (5000, 10000, 50000),
            "batch_size": (32, 64, 128),
        }
    )


def default_config() -> RLConfig:
    return RLConfig()