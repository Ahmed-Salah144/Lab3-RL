from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents.q_network import QNetwork
from agents.rollout_buffer import RolloutBatch
from config.defaults import RLConfig, resolved_n_steps


class A2CAgent:
    """Advantage Actor-Critic: one gradient step per rollout of `n_steps` transitions."""

    on_policy = True

    def __init__(self, state_dim: int, action_dim: int, config: RLConfig):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(config.device)
        self.n_steps = resolved_n_steps(config)
        # QNetwork is a plain MLP; here it outputs action logits (actor) and a single state value (critic).
        self.actor = QNetwork(state_dim, action_dim, config.hidden_sizes).to(self.device)
        self.critic = QNetwork(state_dim, 1, config.hidden_sizes).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=config.learning_rate
        )

    def _as_tensor(self, state: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    @torch.no_grad()
    def act(self, state: np.ndarray) -> tuple[int, float, float]:
        """Sample an action for training; returns (action, log-probability, state value)."""
        state_tensor = self._as_tensor(state)
        distribution = Categorical(logits=self.actor(state_tensor))
        action = distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(self.critic(state_tensor).item())

    @torch.no_grad()
    def value(self, state: np.ndarray) -> float:
        return float(self.critic(self._as_tensor(state)).item())

    @torch.no_grad()
    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """Greedy action for testing. `epsilon` is accepted for interface parity with DQN and ignored."""
        return int(self.actor(self._as_tensor(state)).argmax(dim=1).item())

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor):
        distribution = Categorical(logits=self.actor(states))
        return distribution.log_prob(actions), distribution.entropy(), self.critic(states).squeeze(1)

    def _step(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()), self.config.pg_max_grad_norm
        )
        self.optimizer.step()

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        log_probs, entropy, values = self.evaluate_actions(batch.states, batch.actions)
        policy_loss = -(log_probs * batch.advantages).mean()
        value_loss = nn.functional.mse_loss(values, batch.returns)
        entropy_mean = entropy.mean()
        loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_coef * entropy_mean
        self._step(loss)
        return {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy_mean.item()),
        }

    def save_checkpoint(self, path: str | Path, config: dict[str, Any] | None = None) -> None:
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "config": config if config is not None else asdict(self.config),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
            checkpoint_path,
        )

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        return checkpoint
