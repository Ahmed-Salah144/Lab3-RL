import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents.q_network import QNetwork
from agents.replay_buffer import ReplayBuffer
from config.defaults import RLConfig


class SACAgent:
    """Soft Actor-Critic for discrete actions (Christodoulou, 2019).

    The original SAC needs continuous actions. With a categorical policy the expectation over
    actions is computed exactly from the action probabilities, so no reparameterisation is needed
    and each Q-network outputs one value per action.
    """

    on_policy = False

    def __init__(self, state_dim: int, action_dim: int, config: RLConfig):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(config.device)
        hidden = config.hidden_sizes
        self.actor = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q1 = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q1_target = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q2_target = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=config.learning_rate
        )
        self.log_alpha = torch.tensor(math.log(config.sac_alpha), device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
        # Maximum entropy of a categorical policy is log(action_dim); aim for a fraction of it.
        self.target_entropy = config.sac_target_entropy_scale * math.log(action_dim)
        self.replay_buffer = ReplayBuffer(config.buffer_size, self.device)
        self.train_steps = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _as_tensor(self, state: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    @torch.no_grad()
    def act(self, state: np.ndarray) -> int:
        """Sample an action from the stochastic policy for training."""
        return int(Categorical(logits=self.actor(self._as_tensor(state))).sample().item())

    @torch.no_grad()
    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """Greedy action for testing. `epsilon` is accepted for interface parity with DQN and ignored."""
        return int(self.actor(self._as_tensor(state)).argmax(dim=1).item())

    def _soft_update(self, target: nn.Module, online: nn.Module) -> None:
        tau = self.config.target_update_tau
        with torch.no_grad():
            for target_parameter, online_parameter in zip(target.parameters(), online.parameters()):
                target_parameter.mul_(1.0 - tau).add_(online_parameter, alpha=tau)

    def train_step(self) -> dict[str, float] | None:
        config = self.config
        if len(self.replay_buffer) < config.batch_size:
            return None
        batch = self.replay_buffer.sample(config.batch_size)
        alpha = self.alpha.detach()

        with torch.no_grad():
            next_log_probs = torch.log_softmax(self.actor(batch.next_states), dim=1)
            next_probs = next_log_probs.exp()
            next_q = torch.min(self.q1_target(batch.next_states), self.q2_target(batch.next_states))
            next_values = (next_probs * (next_q - alpha * next_log_probs)).sum(dim=1)
            # Time-limit truncation still bootstraps; only true termination masks the target.
            targets = batch.rewards + config.gamma * (1.0 - batch.terminated) * next_values
        q1_values = self.q1(batch.states).gather(1, batch.actions).squeeze(1)
        q2_values = self.q2(batch.states).gather(1, batch.actions).squeeze(1)
        q_loss = nn.functional.mse_loss(q1_values, targets) + nn.functional.mse_loss(q2_values, targets)
        self.q_optimizer.zero_grad(set_to_none=True)
        q_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()), config.gradient_clip_norm
        )
        self.q_optimizer.step()

        log_probs = torch.log_softmax(self.actor(batch.states), dim=1)
        probs = log_probs.exp()
        with torch.no_grad():
            min_q = torch.min(self.q1(batch.states), self.q2(batch.states))
        actor_loss = (probs * (alpha * log_probs - min_q)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), config.gradient_clip_norm)
        self.actor_optimizer.step()

        entropy = -(probs * log_probs).sum(dim=1).detach().mean()
        if config.sac_auto_alpha:
            # Entropy above the target lowers alpha; entropy below it raises alpha.
            alpha_loss = self.log_alpha * (entropy - self.target_entropy)
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()

        self._soft_update(self.q1_target, self.q1)
        self._soft_update(self.q2_target, self.q2)
        self.train_steps += 1
        return {
            "loss": float(q_loss.item()),
            "policy_loss": float(actor_loss.item()),
            "value_loss": float(q_loss.item()),
            "entropy": float(entropy.item()),
            "alpha": float(self.alpha.item()),
        }

    def save_checkpoint(self, path: str | Path, config: dict[str, Any] | None = None) -> None:
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "q1_state_dict": self.q1.state_dict(),
                "q2_state_dict": self.q2.state_dict(),
                "q1_target_state_dict": self.q1_target.state_dict(),
                "q2_target_state_dict": self.q2_target.state_dict(),
                "log_alpha": float(self.log_alpha.item()),
                "config": config if config is not None else asdict(self.config),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
            checkpoint_path,
        )

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.q1.load_state_dict(checkpoint["q1_state_dict"])
        self.q2.load_state_dict(checkpoint["q2_state_dict"])
        self.q1_target.load_state_dict(checkpoint["q1_target_state_dict"])
        self.q2_target.load_state_dict(checkpoint["q2_target_state_dict"])
        with torch.no_grad():
            self.log_alpha.fill_(checkpoint["log_alpha"])
        return checkpoint
