"""Reference-SAC actor and critic modules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from tensordict import TensorDictBase
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, TanhNormal

from dp_modified.core.types import ActionOutput, ObsBatch
from dp_modified.policy.protocols import PolicyRolloutSpec
from dp_modified.rl.contracts.action import BoundedActionSpec
from dp_modified.rl.critics import ActionCriticInput, ConditionFieldSpec, FlattenConditionFeatures, SingleQMLPCritic
from dp_modified.core.types import Condition
from dp_modified.envs.action_chunk import ActionChunkController


class TensorDictActionCriticAdapter(nn.Module):
    """Adapt TorchRL flat prefixes to the public single-Q critic contract."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_dims: Sequence[int]) -> None:
        """Construct one public single-Q critic for arbitrary TorchRL prefixes."""

        super().__init__()
        self.critic = SingleQMLPCritic(
            FlattenConditionFeatures((ConditionFieldSpec("global_cond", (observation_dim,)),)),
            action_steps=1,
            action_dim=action_dim,
            hidden_dims=tuple(hidden_dims),
            activation="relu",
            layer_norm=False,
            initialization="torch_default",
        )

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return TorchRL-compatible ``(...,1)`` values."""

        if observation.shape[:-1] != action.shape[:-1]:
            raise ValueError("reference SAC observation/action prefixes must match.")
        prefix = observation.shape[:-1]
        flat_observation = observation.reshape(-1, observation.shape[-1])
        flat_action = action.reshape(-1, action.shape[-1]).unsqueeze(1)
        output = self.critic(
            ActionCriticInput(
                condition=Condition(global_cond=flat_observation),
                action=flat_action,
            )
        ).values.squeeze(0)
        return cast(torch.Tensor, output).reshape(*prefix, 1)


class _GaussianParameters(nn.Module):
    """Split float ``(...,2*Da)`` outputs into mean and bounded positive scale."""

    def __init__(self, log_std_min: float, log_std_max: float) -> None:
        """Store scale limits.

        Args:
            log_std_min: Lower natural-log standard deviation bound.
            log_std_max: Upper natural-log standard deviation bound.

        Returns:
            None.
        """
        super().__init__()
        if not log_std_min < log_std_max:
            raise ValueError("log_std_min must be less than log_std_max")
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract Gaussian parameters.

        Args:
            value: Floating tensor shaped ``(...,2*Da)``, mean then log std.

        Returns:
            Mean and positive scale tensors, both shaped ``(...,Da)``.
        """
        loc, log_std = value.chunk(2, dim=-1)
        return loc, log_std.clamp(self.log_std_min, self.log_std_max).exp()


class _SampleCachedTanhNormal(TanhNormal):
    """Score reparameterized samples using their original Gaussian preimage."""

    _t: torch.distributions.Transform

    def __init__(self, loc: torch.Tensor, scale: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> None:
        """Build a tanh Gaussian with cached transform inputs.

        Args:
            loc: Floating Gaussian means shaped ``(..., Da)``.
            scale: Positive Gaussian standard deviations of the same shape.
            low: Floating lower action bounds shaped ``(Da,)``.
            high: Floating upper action bounds shaped ``(Da,)``.

        Returns:
            None. Immediate ``log_prob(rsample())`` retains the Gaussian sample
            rather than numerically inverting a saturated float action. Scores
            of unrelated actions still use the ordinary inverse transform.
        """
        super().__init__(loc, scale, low=low, high=high, safe_tanh=False)
        # Cache the whole composition, including non-unit environment bounds.
        # TanhTransform's analytic log-Jacobian is stable at large preimages.
        self._t = self._t.with_cache(1)
        self.transforms = [self._t]


class GaussianReferenceActor(nn.Module):
    """Bounded Gaussian actor whose limits come from the environment spec."""

    def __init__(
        self,
        observation_dim: int,
        action_spec: BoundedActionSpec,
        hidden_dims: Sequence[int],
        *,
        observation_key: tuple[str, str],
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ) -> None:
        """Build the TorchRL probabilistic actor for one observation field.

        Args:
            observation_dim: Width of the selected flat observation.
            action_spec: Flat bounded action specification.
            hidden_dims: Positive Gaussian MLP hidden widths.
            observation_key: Nested TensorDict key read by the actor.
            log_std_min: Lower natural-log standard deviation bound.
            log_std_max: Upper natural-log standard deviation bound.

        Returns:
            None.
        """

        super().__init__()
        if observation_dim <= 0 or not hidden_dims:
            raise ValueError("observation_dim and hidden_dims must be positive/non-empty.")
        if len(action_spec.shape) != 1 or int(action_spec.shape[0]) <= 0:
            raise ValueError(f"Reference SAC requires a flat non-empty action spec, got {tuple(action_spec.shape)}.")
        action_dim = int(action_spec.shape[0])
        self.action_dim = action_dim
        layers: list[nn.Module] = []
        in_dim = observation_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU()])
            in_dim = hidden_dim
        layers.extend([nn.Linear(in_dim, 2 * action_dim), _GaussianParameters(log_std_min, log_std_max)])
        module = TensorDictModule(nn.Sequential(*layers), in_keys=[observation_key], out_keys=["loc", "scale"])
        self.actor = ProbabilisticActor(
            module,
            in_keys=["loc", "scale"],
            spec=action_spec,
            distribution_class=_SampleCachedTanhNormal,
            distribution_kwargs={"low": action_spec.space.low, "high": action_spec.space.high},
            return_log_prob=True,
        )

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Sample an action under the active TorchRL exploration mode.

        Args:
            tensordict: Batch containing the configured observation field.

        Returns:
            Input batch with bounded action and log-probability fields.
        """

        return self.actor(tensordict)

    def act(self, tensordict: TensorDictBase, *, deterministic: bool) -> TensorDictBase:
        """Write a bounded action with explicit stochasticity.

        Args:
            tensordict: Batch containing the configured observation field.
            deterministic: Select mode/mean action instead of random sampling.

        Returns:
            Batch with bounded ``action``.
        """

        mode = ExplorationType.DETERMINISTIC if deterministic else ExplorationType.RANDOM
        with set_exploration_type(mode):
            return self.actor(tensordict)

class GaussianEvaluationPolicy(nn.Module):
    """Standalone evaluation wrapper around the actor only."""

    def __init__(self, actor: GaussianReferenceActor, *, observation_key: str, horizon: int = 1) -> None:
        """Initialize the actor-only evaluation wrapper.

        Args:
            actor: Loaded bounded Gaussian actor.
            observation_key: Flat field selected from ``ObsBatch``.
            horizon: Number of generated and executed actions; divides actor width.

        Returns:
            None.
        """

        super().__init__()
        self.actor = actor
        self.observation_key = observation_key
        self.horizon = horizon
        if horizon <= 0 or actor.action_dim % horizon:
            raise ValueError("Gaussian actor width must be divisible by horizon")

    @property
    def rollout_spec(self) -> PolicyRolloutSpec:
        """Return the single-step Gaussian policy rollout contract."""

        return PolicyRolloutSpec(
            observation_steps=1,
            prediction_steps=self.horizon,
            action_steps=self.horizon,
            latency_steps=0,
            action_dim=self.actor.action_dim // self.horizon,
            action_alignment="future",
        )

    @torch.no_grad()
    def predict_action(self, obs: ObsBatch) -> ActionOutput:
        """Return a deterministic joint action chunk ``(B,H,Da)``.

        Args:
            obs: Float observation fields shaped ``(B,T,D)``.

        Returns:
            Bounded float32 action and prediction tensors shaped ``(B,H,Da)``.
        """

        value = obs.data.get(self.observation_key)
        if value is None or value.ndim != 3:
            raise ValueError(f"evaluation observation must be (B,T,D), got {None if value is None else tuple(value.shape)}")
        current = value[:, -1]
        td = torchrl_tensordict(current, self.observation_key)
        output = self.actor.act(td, deterministic=True)
        action = output.get("action")
        chunk = action.to(dtype=torch.float32).reshape(current.shape[0], self.horizon, -1)
        return ActionOutput(action=chunk, action_pred=chunk)


class GaussianChunkCollectionPolicy(nn.Module):
    """Execute a joint Gaussian action chunk with an episode-local queue."""

    def __init__(self, actor: GaussianReferenceActor, horizon: int) -> None:
        """Bind the collection actor.

        Args:
            actor: Joint bounded Gaussian with flattened width ``H*Da``.
            horizon: Number of actions executed before sampling again.

        Returns:
            None.
        """
        super().__init__()
        self.actor = actor
        self.horizon = horizon
        self.controller = ActionChunkController()

    def reset(self) -> None:
        """Clear episode-local actions; return None without reseeding RNG."""
        self.controller.reset()

    def on_resume_boundary(self) -> None:
        """Clear queued actions at a restored episode boundary; return None."""
        self.reset()

    def act(self, tensordict: TensorDictBase, *, deterministic: bool) -> TensorDictBase:
        """Write the next primitive action.

        Args:
            tensordict: Unbatched current observation, float32 ``state(D)``.
            deterministic: Use the Gaussian mode instead of a random sample.

        Returns:
            Input mapping with float32 bounded ``action(Da)``.
        """
        if not self.controller.has_next():
            with torch.no_grad():
                sampled = self.actor.act(tensordict.clone(), deterministic=deterministic)
            self.controller.load(sampled.get("action").reshape(self.horizon, -1))
        return tensordict.set("action", self.controller.pop())


def torchrl_tensordict(value: torch.Tensor, observation_key: str) -> TensorDictBase:
    """Build a batch TensorDict for an actor observation field.

    Args:
        value: Current observation tensor shaped ``(B,D)``.
        observation_key: Nested field name below ``observation``.

    Returns:
        TensorDict with batch size ``(B,)`` on ``value.device``.
    """

    from tensordict import TensorDict

    return TensorDict({("observation", observation_key): value}, batch_size=[value.shape[0]], device=value.device)
