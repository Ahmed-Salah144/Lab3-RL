from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributions import Categorical

from agents.q_network import QNetwork
from agents.rollout_buffer import RolloutBatch
from config.defaults import RLConfig, resolved_n_steps


class A2CAgent:
    """Advantage Actor-Critic (slides 50-54): separate actor & critic with 1-step TD advantage."""

    on_policy = True
    use_rewards_to_go = False

    def __init__(self, state_dim: int, action_dim: int, config: RLConfig):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(config.device)
        self.n_steps = resolved_n_steps(config)
        # Separate networks: actor outputs action logits, critic outputs V(s).
        self.actor = QNetwork(state_dim, action_dim, config.hidden_sizes).to(self.device)
        self.critic = QNetwork(state_dim, 1, config.hidden_sizes).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)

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
    def select_action(self, state: np.ndarray) -> int:
        """Greedy action for testing."""
        return int(self.actor(self._as_tensor(state)).argmax(dim=1).item())

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        # Slide 53: advantage = r + gamma * V(s') - V(s) (computed in RolloutBuffer)
        log_probs = Categorical(logits=self.actor(batch.states)).log_prob(batch.actions)
        values = self.critic(batch.states).squeeze(1)

        actor_loss = -(log_probs * batch.advantages).mean()
        critic_loss = 0.5 * (batch.returns - values).pow(2).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        return {
            "loss": float((actor_loss + critic_loss).item()),
            "policy_loss": float(actor_loss.item()),
            "value_loss": float(critic_loss.item()),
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
