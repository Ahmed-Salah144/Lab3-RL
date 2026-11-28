from collections import deque
from typing import NamedTuple

import numpy as np
import torch


class ReplayBatch(NamedTuple):
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    terminated: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity: int, device: str | torch.device = "cpu"):
        if capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive")
        self.capacity = capacity
        self.device = torch.device(device)
        self._items: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._items)

    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        self._items.append(
            (np.array(state, copy=True), int(action), float(reward), np.array(next_state, copy=True), bool(terminated))
        )

    def sample(self, batch_size: int) -> ReplayBatch:
        if batch_size > len(self._items):
            raise ValueError(f"Cannot sample batch of {batch_size} from buffer of size {len(self._items)}")
        indices = np.random.choice(len(self._items), size=batch_size, replace=False)
        samples = [self._items[index] for index in indices]
        states, actions, rewards, next_states, terminated = zip(*samples)
        return ReplayBatch(
            states=torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.device),
            actions=torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1),
            rewards=torch.as_tensor(rewards, dtype=torch.float32, device=self.device),
            next_states=torch.as_tensor(np.stack(next_states), dtype=torch.float32, device=self.device),
            terminated=torch.as_tensor(terminated, dtype=torch.float32, device=self.device),
        )