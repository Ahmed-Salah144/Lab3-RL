from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from agents.q_network import QNetwork
from agents.replay_buffer import ReplayBatch, ReplayBuffer
from config.defaults import RLConfig


class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, config: RLConfig):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(config.device)
        self.online_network = QNetwork(state_dim, action_dim, config.hidden_sizes).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim, config.hidden_sizes).to(self.device)
        self.sync_target()
        self.optimizer = torch.optim.Adam(self.online_network.parameters(), lr=config.learning_rate)
        self.loss_function = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(config.buffer_size, self.device)
        self.rng = np.random.default_rng(config.seed)
        self.train_steps = 0
        if config.target_update_type not in {"hard", "soft"}:
            raise ValueError("target_update_type must be 'hard' or 'soft'")
        if config.target_update_interval <= 0:
            raise ValueError("target_update_interval must be positive")
        if not 0.0 < config.target_update_tau <= 1.0:
            raise ValueError("target_update_tau must be in (0, 1]")
        if config.warmup_steps is not None and config.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative or None")

    @property
    def effective_warmup_steps(self) -> int:
        return self.config.batch_size if self.config.warmup_steps is None else self.config.warmup_steps

    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.action_dim))
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return int(self.online_network(state_tensor).argmax(dim=1).item())

    def sync_target(self) -> None:
        self.target_network.load_state_dict(self.online_network.state_dict())

    def soft_update_target(self) -> None:
        tau = self.config.target_update_tau
        with torch.no_grad():
            for target_parameter, online_parameter in zip(
                self.target_network.parameters(), self.online_network.parameters()
            ):
                target_parameter.mul_(1.0 - tau).add_(online_parameter, alpha=tau)

    def compute_targets(self, batch: ReplayBatch) -> torch.Tensor:
        with torch.no_grad():
            next_values = self.target_network(batch.next_states).max(dim=1).values
            # Time-limit truncation ends the episode but still bootstraps; only true termination masks the target.
            return batch.rewards + self.config.gamma * (1.0 - batch.terminated) * next_values

    def train_step(self, environment_steps: int | None = None) -> float | None:
        if environment_steps is not None and environment_steps < self.effective_warmup_steps:
            return None
        if len(self.replay_buffer) < self.config.batch_size:
            return None
        batch = self.replay_buffer.sample(self.config.batch_size)
        current_values = self.online_network(batch.states).gather(1, batch.actions).squeeze(1)
        targets = self.compute_targets(batch)
        loss = self.loss_function(current_values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), self.config.gradient_clip_norm)
        self.optimizer.step()
        self.train_steps += 1
        if self.config.target_update_type == "soft":
            self.soft_update_target()
        elif self.train_steps % self.config.target_update_interval == 0:
            self.sync_target()
        return float(loss.detach().item())

    def save_checkpoint(self, path: str | Path, config: dict[str, Any] | None = None) -> None:
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        from dataclasses import asdict

        torch.save(
            {
                "online_state_dict": self.online_network.state_dict(),
                "target_state_dict": self.target_network.state_dict(),
                "config": config if config is not None else asdict(self.config),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
            checkpoint_path,
        )

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.online_network.load_state_dict(checkpoint["online_state_dict"])
        self.target_network.load_state_dict(checkpoint["target_state_dict"])
        return checkpoint