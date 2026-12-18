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
    # Policy-gradient settings (A2C / PPO / SAC). Training length is counted in environment steps.
    total_timesteps: int | None = None  # None -> per-environment default, see resolved_total_timesteps
    n_steps: int | None = None  # rollout length; None -> 16 for A2C, 1024 for PPO
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    pg_max_grad_norm: float = 0.5
    clip_ratio: float = 0.2
    ppo_epochs: int = 10
    minibatch_size: int = 64
    target_kl: float | None = 0.02
    sac_alpha: float = 0.2
    sac_auto_alpha: bool = True
    sac_target_entropy_scale: float = 0.5
    sac_start_steps: int = 1000
    sac_update_every: int = 1
    pg_sweep_values: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {
            "gamma": (0.5, 0.7, 0.9, 0.99),
            "learning_rate": (1e-3, 1e-4, 1e-5),
        }
    )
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


DEFAULT_TOTAL_TIMESTEPS = {"CartPole-v1": 100_000, "Acrobot-v1": 100_000, "MountainCar-v0": 200_000}


def resolved_total_timesteps(config: RLConfig) -> int:
    if config.total_timesteps is not None:
        return config.total_timesteps
    return DEFAULT_TOTAL_TIMESTEPS.get(config.env, 100_000)


def resolved_n_steps(config: RLConfig) -> int:
    if config.n_steps is not None:
        return config.n_steps
    return 1024 if config.algorithm.lower() == "ppo" else 16
