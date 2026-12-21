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
    """Soft Actor-Critic (Lecture 9, slides 36-44), adapted to discrete actions.

    1 actor and 2 critics. Each critic takes (s, a) and outputs one Q(s, a) (slide 44).
    Both losses use actions sampled from the policy (slide 44).

    Adaptation: the slide's Normal/tanh reparameterization needs continuous actions.
    Here the actor is categorical, and its gradient uses the log-probability
    (score-function) policy gradient of Lecture 8.
    """

    on_policy = False

    def __init__(self, state_dim: int, action_dim: int, config: RLConfig):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(config.device)
        hidden = config.hidden_sizes
        # Slide 43: 3 networks. Slide 44: critic inputs are state and action.
        self.actor = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.q1 = QNetwork(state_dim + action_dim, 1, hidden).to(self.device)
        self.q2 = QNetwork(state_dim + action_dim, 1, hidden).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=config.learning_rate
        )
        self.alpha = config.sac_alpha
        self.replay_buffer = ReplayBuffer(config.buffer_size, self.device)
        self.train_steps = 0

    def _as_tensor(self, state: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _q(self, critic: nn.Module, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Q(s, a) for integer actions of shape (batch,), fed to the critic as one-hot."""
        one_hot = nn.functional.one_hot(actions, self.action_dim).float()
        return critic(torch.cat([states, one_hot], dim=1)).squeeze(1)

    @torch.no_grad()
    def act(self, state: np.ndarray) -> int:
        """Sample an action from the stochastic policy for training."""
        return int(Categorical(logits=self.actor(self._as_tensor(state))).sample().item())

    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> int:
        """Greedy action for testing."""
        return int(self.actor(self._as_tensor(state)).argmax(dim=1).item())

    def train_step(self) -> dict[str, float] | None:
        config = self.config
        if len(self.replay_buffer) < config.batch_size:
            return None
        batch = self.replay_buffer.sample(config.batch_size)
        actions = batch.actions.squeeze(1)

        # Slide 44 critic target: r + gamma * (min_i Q_i(s', a') - alpha * log pi(a'|s'))
        with torch.no_grad():
            next_policy = Categorical(logits=self.actor(batch.next_states))
            next_actions = next_policy.sample()  # a' from the current policy
            next_q = torch.min(
                self._q(self.q1, batch.next_states, next_actions),
                self._q(self.q2, batch.next_states, next_actions),
            )
            soft_q = next_q - self.alpha * next_policy.log_prob(next_actions)
            targets = batch.rewards + config.gamma * (1.0 - batch.terminated) * soft_q

        q1_values = self._q(self.q1, batch.states, actions)
        q2_values = self._q(self.q2, batch.states, actions)
        q_loss = nn.functional.mse_loss(q1_values, targets) + nn.functional.mse_loss(q2_values, targets)
        self.q_optimizer.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_optimizer.step()

        # Slide 44 actor objective: maximize min_i Q_i(s, a) - alpha * log pi(a|s),
        # with a sampled from the current policy (not the replayed action).
        policy = Categorical(logits=self.actor(batch.states))
        new_actions = policy.sample()
        log_probs = policy.log_prob(new_actions)
        with torch.no_grad():
            min_q = torch.min(
                self._q(self.q1, batch.states, new_actions),
                self._q(self.q2, batch.states, new_actions),
            )
            signal = min_q - self.alpha * log_probs
        # A sampled discrete action passes no gradient through Q, so weight log pi by the signal.
        actor_loss = -(log_probs * signal).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        self.train_steps += 1
        return {
            "loss": float(q_loss.item()),
            "policy_loss": float(actor_loss.item()),
            "value_loss": float(q_loss.item()),
        }

    def save_checkpoint(self, path: str | Path, config: dict[str, Any] | None = None) -> None:
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "q1_state_dict": self.q1.state_dict(),
                "q2_state_dict": self.q2.state_dict(),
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
        return checkpoint