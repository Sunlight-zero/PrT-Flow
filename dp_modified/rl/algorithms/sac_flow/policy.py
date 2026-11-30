"""SAC-Flow collection policy and its shared actor interfaces."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, TypedDict

import torch
from tensordict import TensorDictBase

from dp_modified.core.checkpoint_types import PolicyTransferState, parse_policy_transfer_state
from dp_modified.envs.action_chunk import ActionChunkController
from dp_modified.backbones.base import ActionBackbone
from dp_modified.rl.algorithms.sac_flow.process import SACFlowActorOperator


class SACFlowPolicyState(TypedDict):
    """Exact actor-only wrapper stored inside a SAC-Flow RL checkpoint."""

    schema_version: Literal[2]
    policy: PolicyTransferState


def parse_sac_flow_policy_state(
    value: object,
    field_name: str = "policy_state",
) -> SACFlowPolicyState:
    """Parse the exact schema-2 SAC-Flow actor wrapper.

    Args:
        value: Deserialized RL ``policy_state`` containing only the wrapper
            version and complete canonical policy transfer state.
        field_name: Dotted field name used in validation errors.

    Returns:
        A typed wrapper whose inner state contains the full policy module and
        ordinary normalizer state.

    Raises:
        ValueError: If wrapper keys, wrapper version, or inner transfer state
            do not match the portable SAC-Flow contract.
    """

    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping.")
    expected = {"schema_version", "policy"}
    if set(value) != expected:
        missing = sorted(expected - set(value))
        unexpected = sorted(str(key) for key in set(value) - expected)
        raise ValueError(f"{field_name} keys must be exact; missing={missing}, unexpected={unexpected}.")
    version = value.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version != 2:
        raise ValueError(f"{field_name}.schema_version must be the integer 2.")
    policy = parse_policy_transfer_state(value.get("policy"), f"{field_name}.policy")
    return {"schema_version": 2, "policy": policy}


def _generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a device-local generator with an explicit seed."""

    value = torch.Generator(device=device)
    value.manual_seed(int(seed))
    return value


class SACFlowCollectionPolicy(torch.nn.Module):
    """Queue one sampled action chunk while advancing online RNG per step."""

    def __init__(
        self,
        backbone: ActionBackbone,
        operator: SACFlowActorOperator,
        *,
        observation_key: str,
        horizon: int,
        action_dim: int,
        device: torch.device,
        seed: int,
    ) -> None:
        """Initialize a training collection policy.

        Args:
            backbone: Mutable SAC-Flow actor backbone.
            operator: Algorithm-private flow sampler bound to the canonical
                policy process.
            observation_key: Flat field below ``observation``.
            horizon: Number of actions generated per chunk.
            action_dim: Per-action width.
            device: Actor and RNG device.
            seed: Initial online RNG seed.
        """

        super().__init__()
        self.backbone = backbone
        self.operator = operator
        self.observation_key = observation_key
        self.horizon = horizon
        self.action_dim = action_dim
        self.device = device
        self.rng = _generator(device, seed)
        self.controller = ActionChunkController()
        self.rng_advance_count = 0
        self.policy_call_count = 0

    def reset(self) -> None:
        """Clear action queue at a new environment episode without reseeding."""

        self.controller.reset()

    def on_resume_boundary(self) -> None:
        """Clear queue while retaining the checkpoint-restored RNG state."""

        self.reset()

    def act(self, tensordict: TensorDictBase, *, deterministic: bool) -> TensorDictBase:
        """Write one bounded ``(Da,)`` action into an environment TensorDict.

        Args:
            tensordict: Current unbatched observation TensorDict.
            deterministic: Ignored for collection; source collection is
                stochastic and uses the configured inference noise.

        Returns:
            The input TensorDict with a float32 action field.
        """

        del deterministic
        state = tensordict.get(("observation", self.observation_key), None)
        if not isinstance(state, torch.Tensor) or state.ndim != 1 or state.dtype != torch.float32:
            raise ValueError(
                f"SAC-Flow collection expects observation.{self.observation_key} float32 (D), "
                f"got {None if state is None else (state.dtype, tuple(state.shape))}."
            )
        # The author splits online_rng on every environment step, even while
        # an action chunk remains queued. A scalar draw preserves that
        # observable RNG advancement without generating a discarded actor chunk.
        torch.rand((), device=self.device, generator=self.rng)
        self.rng_advance_count += 1
        if not self.controller.has_next():
            condition = self.operator.condition_from_observation(
                state.to(self.device),
                observation_key=self.observation_key,
                generator=self.rng,
            )
            with torch.no_grad():
                chunk = self.operator.sample_action(
                    self.backbone,
                    torch.Size((1, self.horizon, self.action_dim)),
                    condition,
                    generator=self.rng,
                    deterministic=False,
                    noise_std=self.operator.inference_noise_std,
                )
            if tuple(chunk.shape) != (1, self.horizon, self.action_dim):
                raise ValueError(f"SAC-Flow collection chunk has invalid shape {tuple(chunk.shape)}.")
            self.controller.load(chunk[0].to(dtype=torch.float32))
            self.policy_call_count += 1
        action = self.controller.pop().to(device=tensordict.device, dtype=torch.float32)
        tensordict.set("action", action)
        return tensordict

    def collection_state_dict(self) -> dict[str, object]:
        """Return RNG and diagnostics required for method resume."""

        return {
            "rng_state": self.rng.get_state(),
            "rng_advance_count": self.rng_advance_count,
            "policy_call_count": self.policy_call_count,
        }

    def load_collection_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore collection RNG state and counters."""

        rng_state = state.get("rng_state")
        if not isinstance(rng_state, torch.Tensor):
            raise ValueError("SAC-Flow collection policy state is missing RNG state.")
        self.rng.set_state(rng_state)
        for name in ("rng_advance_count", "policy_call_count"):
            value = state.get(name, 0)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"SAC-Flow collection policy {name} must be a non-negative integer.")
            setattr(self, name, value)


__all__ = [
    "SACFlowCollectionPolicy",
    "SACFlowPolicyState",
    "parse_sac_flow_policy_state",
]
