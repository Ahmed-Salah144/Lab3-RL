import torch

from agents.dqn import DQNAgent
from agents.replay_buffer import ReplayBatch


class DDQNAgent(DQNAgent):
    def compute_targets(self, batch: ReplayBatch) -> torch.Tensor:
        with torch.no_grad():
            # Separating selection from evaluation reduces the max-induced overestimation in DQN.
            next_actions = self.online_network(batch.next_states).argmax(dim=1, keepdim=True)
            next_values = self.target_network(batch.next_states).gather(1, next_actions).squeeze(1)
            return batch.rewards + self.config.gamma * (1.0 - batch.terminated) * next_values