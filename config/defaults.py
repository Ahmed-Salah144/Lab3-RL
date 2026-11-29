from dataclasses import dataclass, field

import torch


@dataclass
class RLConfig:
    env: str = "CartPole-v1"
    algorithm: str = "dqn"
    gamma: float = 0.99
    learning_rate: float = 0.001
    epsilon_mode: str = "decay"
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    constant_epsilon: float = 0.99
    buffer_size: int = 10000
    batch_size: int = 64
    warmup_steps: int | None = None
    target_update_type: str = "hard"
    target_update_interval: int = 100
    target_update_tau: float = 0.005
    episodes: int = 500
    hidden_sizes: tuple[int, ...] = (128, 128)
    gradient_clip_norm: float = 10.0
    seed: int = 42
    eval_episodes: int = 100
    moving_average_window: int = 100
    wandb_project: str = "rl-lab3"
    wandb_entity: str | None = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    sweep_values: dict[str, tuple[object, ...]] = field(
        default_factory=lambda: {
            "gamma": (0.80, 0.99, 0.999),
            "constant_epsilon": (0.9, 0.99, 0.999),
            "epsilon_decay": (0.99, 0.995, 0.999),
            "target_update_tau": (0.001, 0.005, 0.01),
            "target_update_interval": (50, 200, 500),
            "buffer_size": (5000, 10000, 50000),
            "hidden_sizes": ((32, 32), (64, 64), (128, 128)),
            "learning_rate": (0.01, 0.001, 0.0001),
        }
    )


def default_config() -> RLConfig:
    return RLConfig()