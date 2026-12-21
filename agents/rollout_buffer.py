from typing import NamedTuple

import numpy as np
import torch


class RolloutBatch(NamedTuple):
    states: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


class RolloutBuffer:
    """Stores one on-policy rollout and computes slide-based returns and advantages."""

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.clear()

    def __len__(self) -> int:
        return len(self.rewards)

    def clear(self) -> None:
        self.states: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.values: list[float] = []
        self.log_probs: list[float] = []
        self.dones: list[bool] = []
        self.bootstrap_values: list[float] = []

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
        bootstrap_value: float = 0.0,
    ) -> None:
        """`done` marks the end of an episode (terminated or truncated).

        `bootstrap_value` is only read when `done` is true: 0 after a true termination,
        V(next_state) after a time-limit truncation, so truncation still bootstraps.
        """
        self.states.append(np.array(state, copy=True))
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.log_probs.append(float(log_prob))
        self.dones.append(bool(done))
        self.bootstrap_values.append(float(bootstrap_value))

    def compute(self, last_value: float, gamma: float, use_rewards_to_go: bool = False) -> RolloutBatch:
        """Compute targets and advantages for A2C (1-step TD) or PPO (rewards-to-go).

        `last_value` is V(state after the final stored step); unused if that step ended an episode.
        """
        size = len(self)
        values = np.asarray(self.values, dtype=np.float32)
        returns = np.zeros(size, dtype=np.float32)

        if use_rewards_to_go:
            # PPO-Clip Algorithm 1 (slide 61): discounted rewards-to-go R_hat_t.
            running = last_value
            for step in reversed(range(size)):
                if self.dones[step]:
                    running = self.bootstrap_values[step]
                running = self.rewards[step] + gamma * running
                returns[step] = running
        else:
            # A2C (slides 50 & 53): 1-step TD target r_t + gamma * V(s_{t+1}).
            for step in range(size):
                if self.dones[step]:
                    next_value = self.bootstrap_values[step]
                elif step == size - 1:
                    next_value = last_value
                else:
                    next_value = self.values[step + 1]
                returns[step] = self.rewards[step] + gamma * next_value

        advantages = returns - values
        return RolloutBatch(
            states=torch.as_tensor(np.stack(self.states), dtype=torch.float32, device=self.device),
            actions=torch.as_tensor(self.actions, dtype=torch.int64, device=self.device),
            log_probs=torch.as_tensor(self.log_probs, dtype=torch.float32, device=self.device),
            advantages=torch.as_tensor(advantages, dtype=torch.float32, device=self.device),
            returns=torch.as_tensor(returns, dtype=torch.float32, device=self.device),
        )
