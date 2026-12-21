import torch
from torch import nn
from torch.distributions import Categorical

from agents.a2c import A2CAgent
from agents.rollout_buffer import RolloutBatch


class PPOAgent(A2CAgent):
    """PPO-Clip (slides 57-61): clipped surrogate objective with separate actor and critic updates."""

    use_rewards_to_go = True

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        config = self.config
        size = batch.states.shape[0]
        metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
        updates = 0
        for _ in range(config.ppo_epochs):
            for indices in torch.randperm(size, device=self.device).split(config.minibatch_size):
                states = batch.states[indices]
                actions = batch.actions[indices]
                advantages = batch.advantages[indices]
                returns = batch.returns[indices]

                # Slide 61, step 6: maximize clipped PPO objective via Adam.
                log_probs = Categorical(logits=self.actor(states)).log_prob(actions)
                ratio = torch.exp(log_probs - batch.log_probs[indices])
                clipped_ratio = torch.clamp(ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
                actor_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()

                # Slide 61, step 7: fit value function by MSE regression on rewards-to-go.
                values = self.critic(states).squeeze(1)
                critic_loss = nn.functional.mse_loss(values, returns)
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                self.critic_optimizer.step()

                metrics["policy_loss"] += float(actor_loss.item())
                metrics["value_loss"] += float(critic_loss.item())
                metrics["loss"] += float((actor_loss + critic_loss).item())
                updates += 1
        return {key: value / max(updates, 1) for key, value in metrics.items()}
