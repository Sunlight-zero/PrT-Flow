"""CrossQ-style SAC-Flow updates for training without offline demonstrations."""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.types import Condition
from dp_modified.rl.algorithms.sac_flow.learner_utils import gradient_norm, parameters_frozen
from dp_modified.rl.algorithms.sac_flow.options import SACFlowOptions
from dp_modified.rl.algorithms.sac_flow.process import SACFlowActorOperator
from dp_modified.rl.algorithms.sac_flow.replay import SACFlowSequenceBatch
from dp_modified.rl.critics import ActionCritic, ActionCriticInput
from dp_modified.rl.contracts.types import RLUpdateResult


class FromScratchSACFlowLearner:
    """Own separate Adam optimizers, joint critic calls, and delayed actor updates."""

    def __init__(self, actor: ActionBackbone, critic: ActionCritic, operator: SACFlowActorOperator, options: SACFlowOptions, *, action_dim: int, device: torch.device, seed: int, observation_key: str) -> None:
        """Create the online learner for one-step learned-noise policies.

        Args:
            actor: Canonical stochastic velocity/logstd backbone.
            critic: Twin CrossQ critic with mutable running statistics.
            operator: Shared sampling/log-probability operation.
            options: Learning rates, entropy target, and actor delay.
            action_dim: One action width Da; horizon is one.
            device: Network and RNG device.
            seed: Local learner RNG seed.
            observation_key: Task-owned observation field.

        Returns:
            An initialized learner with three independent Adam states.
        """

        self.actor, self.critic, self.operator, self.options = actor, critic, operator, options
        self.action_dim, self.device, self.observation_key = action_dim, device, observation_key
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(options.sac_alpha), device=device))
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=options.actor_learning_rate, betas=(0.5, 0.999))
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=options.critic_learning_rate, betas=(0.5, 0.999))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=options.alpha_learning_rate, betas=(0.5, 0.999))
        self.update_steps = 0

    def update(
        self, batch: SACFlowSequenceBatch, *, mode: str,
        actor_supervision_batch: SACFlowSequenceBatch | None = None,
        update_actor: bool = True,
    ) -> RLUpdateResult:
        """Update critics each call and actor/alpha every policy_delay calls.

        Args:
            batch: Float32 primitive one-step transitions; action ``(B,1,Da)``.
            mode: Must be online; no demonstration regression is performed.
            actor_supervision_batch: Must be absent; CrossQ has no demo anchor.
            update_actor: Must be true; policy_delay owns actor update timing.

        Returns:
            Completed optimizer calls and numeric measurements. Actor and
            temperature losses/entropy are absent when the delayed actor
            update does not run; ``actor/updated`` explicitly records that fact.
        """

        if mode != "online" or batch.horizon != 1:
            raise ValueError("from-scratch learner requires online primitive transitions.")
        if actor_supervision_batch is not None or not update_actor:
            raise ValueError("from-scratch learner owns delayed updates and accepts no demo supervision.")
        batch = batch.to(self.device)
        current_condition = self.operator.condition_from_observation(batch.observations, observation_key=self.observation_key)
        next_condition = self.operator.condition_from_observation(batch.next_observations[:, -1], observation_key=self.observation_key)
        self.actor.eval()
        with torch.no_grad():
            next_actions, next_log_prob = self.operator.sample_with_log_prob(self.actor, batch.actions.shape, next_condition, generator=self.rng)
        assert next_log_prob is not None
        self.critic.train()
        joint = self.critic(ActionCriticInput(Condition(global_cond=torch.cat((batch.observations, batch.next_observations[:, -1]))), torch.cat((batch.actions, next_actions)))).values
        current_q, next_q = joint.split(batch.batch_size, dim=1)
        target = batch.rewards[:, -1] + self.options.gamma * batch.masks[:, -1] * (next_q.detach().min(dim=0).values - self.log_alpha.exp().detach() * next_log_prob.flatten())
        critic_loss = 0.5 * (current_q - target).square().mean(dim=1).sum()
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = gradient_norm(self.critic.parameters(), device=self.device)
        self._finite(critic_loss, critic_grad)
        self.critic_optimizer.step()
        optimizer_steps = 1
        self.update_steps += 1
        actor_loss = entropy = alpha_loss = torch.zeros((), device=self.device)
        actor_updated = self.update_steps % self.options.policy_delay == 0
        if actor_updated:
            self.actor.train()
            actions, log_prob = self.operator.sample_with_log_prob(self.actor, batch.actions.shape, current_condition, generator=self.rng)
            assert log_prob is not None
            self.critic.eval()
            with parameters_frozen(self.critic):
                q = self.critic(ActionCriticInput(Condition(global_cond=batch.observations), actions)).values.min(dim=0).values
            actor_loss = (self.log_alpha.exp().detach() * log_prob.flatten() - q).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_grad = gradient_norm(self.actor.parameters(), device=self.device)
            self._finite(actor_loss, actor_grad)
            self.actor_optimizer.step()
            optimizer_steps += 1
            entropy = -log_prob.detach().mean()
            # Upstream from-scratch scripts call mean(log_prob) "entropy";
            # our metric is H=-mean(log_prob), so their objective becomes
            # alpha * (H - target_entropy), the same entropy-target convention
            # used by the corrected offline-to-online learner.
            alpha_loss = self.log_alpha.exp() * (entropy - self.options.target_entropy)
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self._finite(alpha_loss, self.log_alpha.grad)
            self.alpha_optimizer.step()
            optimizer_steps += 1
        self.actor.eval()
        self.critic.eval()
        self._finite(self.log_alpha)
        metrics = {
            "critic/loss": float(critic_loss.detach()),
            "critic/q_mean": float(current_q.detach().mean()),
            "critic/grad_norm": float(critic_grad),
            "alpha/value": float(self.log_alpha.exp().detach()),
            "actor/updated": float(actor_updated),
            "optimizer/update_step": float(self.update_steps),
        }
        if actor_updated:
            metrics.update({
                "actor/loss": float(actor_loss.detach()),
                "actor/entropy": float(entropy),
                "alpha/loss": float(alpha_loss.detach()),
            })
        return RLUpdateResult(metrics=metrics, optimizer_steps=optimizer_steps)

    @staticmethod
    def _finite(*values: torch.Tensor | None) -> None:
        """Raise for nonfinite loss or gradient tensors supplied in values."""

        if any(value is not None and not bool(torch.isfinite(value).all()) for value in values):
            raise FloatingPointError("nonfinite from-scratch SAC-Flow update.")

    def state_dict(self) -> dict[str, object]:
        """Return critic statistics, optimizer states, entropy, delay counter, and RNG."""

        return {"schema_version": 1, "critic": self.critic.state_dict(), "actor_optimizer": self.actor_optimizer.state_dict(), "critic_optimizer": self.critic_optimizer.state_dict(), "alpha_optimizer": self.alpha_optimizer.state_dict(), "log_alpha": self.log_alpha.detach().clone(), "rng_state": self.rng.get_state(), "update_steps": self.update_steps}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore a complete learner state; policy weights load separately."""

        if state.get("schema_version") != 1:
            raise ValueError("invalid from-scratch learner state schema.")
        critic = state.get("critic")
        if not isinstance(critic, Mapping) or not all(isinstance(v, torch.Tensor) for v in critic.values()):
            raise ValueError("from-scratch learner critic state is invalid.")
        self.critic.load_state_dict(dict(critic))
        for key, optimizer in (("actor_optimizer", self.actor_optimizer), ("critic_optimizer", self.critic_optimizer), ("alpha_optimizer", self.alpha_optimizer)):
            value = state.get(key)
            if not isinstance(value, Mapping):
                raise ValueError(f"missing learner {key}.")
            optimizer.load_state_dict(dict(value))
        alpha, rng = state.get("log_alpha"), state.get("rng_state")
        steps = state.get("update_steps")
        if not isinstance(alpha, torch.Tensor) or not isinstance(rng, torch.Tensor) or not isinstance(steps, int) or steps < 0:
            raise ValueError("incomplete from-scratch entropy/RNG/delay state.")
        with torch.no_grad():
            self.log_alpha.copy_(alpha)
        self.rng.set_state(rng.cpu())
        self.update_steps = steps
