import torch
from torch import nn

from agents.a2c import A2CAgent
from agents.rollout_buffer import RolloutBatch


class PPOAgent(A2CAgent):
    """PPO-Clip: reuses each rollout for several epochs of minibatch updates on the clipped objective."""

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        config = self.config
        size = batch.states.shape[0]
        advantages = batch.advantages
        if size > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        updates = 0
        approx_kl = 0.0
        for _ in range(config.ppo_epochs):
            for indices in torch.randperm(size, device=self.device).split(config.minibatch_size):
                log_probs, entropy, values = self.evaluate_actions(batch.states[indices], batch.actions[indices])
                ratio = torch.exp(log_probs - batch.log_probs[indices])
                clipped_ratio = torch.clamp(ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
                # Taking the minimum removes the incentive to move the policy far from the one that collected the data.
                policy_loss = -torch.min(ratio * advantages[indices], clipped_ratio * advantages[indices]).mean()
                value_loss = nn.functional.mse_loss(values, batch.returns[indices])
                entropy_mean = entropy.mean()
                loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_mean
                self._step(loss)
                metrics["loss"] += float(loss.item())
                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy_mean.item())
                updates += 1
            with torch.no_grad():
                new_log_probs, _, _ = self.evaluate_actions(batch.states, batch.actions)
                approx_kl = float((batch.log_probs - new_log_probs).mean().item())
            if config.target_kl is not None and approx_kl > 1.5 * config.target_kl:
                break
        metrics = {key: value / max(updates, 1) for key, value in metrics.items()}
        metrics["approx_kl"] = approx_kl
        return metrics
