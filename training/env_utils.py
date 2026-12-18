import random

import gymnasium as gym
import numpy as np
import torch


def create_env(env_name: str, render_mode: str | None = None) -> gym.Env:
    return gym.make(env_name, render_mode=render_mode)


def get_space_dimensions(env: gym.Env) -> tuple[int, int]:
    if not isinstance(env.observation_space, gym.spaces.Box):
        raise TypeError("The agents require a Box observation space")
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise TypeError("The agents require a Discrete action space")
    return int(np.prod(env.observation_space.shape)), int(env.action_space.n)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)