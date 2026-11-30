"""TorchRL callable bridges for repository-neutral environment policies."""

from __future__ import annotations

import torch
from tensordict import TensorDictBase

from dp_modified.core.types import ObsBatch
from dp_modified.envs.action_chunk import ActionChunkController
from dp_modified.policy.protocols import EnvironmentPolicy, EvaluationPolicy


class TorchRLPolicyCallableAdapter(torch.nn.Module):
    """Expose an ``EnvironmentPolicy`` with isolated construction probing."""

    def __init__(
        self,
        policy: EnvironmentPolicy,
        *,
        deterministic: bool,
        action_spec: object | None = None,
        random_frames: int = 0,
    ) -> None:
        """Initialize collection mode and an exact random-warmup counter.

        Args:
            policy: Repository-neutral environment policy.
            deterministic: Whether formal policy calls use deterministic mode.
            action_spec: Optional bounded spec used for probes and warmup.
            random_frames: Exact count of initial spec-random interactions.
        """

        super().__init__()
        if random_frames < 0:
            raise ValueError("random_frames must be non-negative.")
        self.policy = policy
        self.deterministic = deterministic
        self.action_spec = action_spec
        self.random_frames = random_frames
        self.register_buffer("interaction_frames", torch.zeros((), dtype=torch.long), persistent=True)
        self._probe_mode = False

    def set_probe_mode(self, enabled: bool) -> None:
        """Enable a stateless probe used only during collector construction.

        Args:
            enabled: Whether calls should emit zero-spec actions without
                consuming interaction or policy state.
        """

        self._probe_mode = enabled

    def on_resume_boundary(self) -> None:
        """Clear wrapped policy state before a resumed collector starts."""

        self._reset_wrapped_policy(resume_boundary=True)

    def _reset_wrapped_policy(self, *, resume_boundary: bool) -> None:
        """Invoke an optional state-reset hook without requiring one on SAC actors."""

        method_name = "on_resume_boundary" if resume_boundary else "reset"
        method = getattr(self.policy, method_name, None)
        if callable(method):
            method()

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Write one action without consuming formal state during probe mode.

        Args:
            tensordict: Current unbatched environment observation.

        Returns:
            Input batch with one float32 ``action`` field.
        """

        if self._probe_mode:
            if self.action_spec is None or not hasattr(self.action_spec, "zero"):
                raise RuntimeError("collector probe requires an action spec with zero().")
            tensordict.set("action", self.action_spec.zero().to(device=tensordict.device, dtype=torch.float32))
            return tensordict
        is_init = tensordict.get("is_init", None)
        if isinstance(is_init, torch.Tensor) and bool(is_init.reshape(-1)[0].item()):
            self._reset_wrapped_policy(resume_boundary=False)
        frame = int(self.interaction_frames.item())
        self.interaction_frames.add_(1)
        if frame < self.random_frames:
            if self.action_spec is None or not hasattr(self.action_spec, "rand"):
                raise RuntimeError("random warmup requires an action spec with rand().")
            tensordict.set("action", self.action_spec.rand().to(device=tensordict.device, dtype=torch.float32))
            return tensordict
        return self.policy.act(tensordict, deterministic=self.deterministic)


class ChunkedPolicyAdapter(torch.nn.Module):
    """Execute a repository evaluation policy through a shared action queue."""

    def __init__(
        self,
        policy: EvaluationPolicy,
        *,
        observation_key: str,
        observation_steps: int,
        action_spec: object,
    ) -> None:
        """Initialize history and environment action bounds from the spec.

        Args:
            policy: Unified policy producing ``(B,Ta,Da)`` chunks.
            observation_key: Low-dimensional observation field name.
            observation_steps: Number of history steps supplied to the policy.
            action_spec: Environment action bounds used for final clipping.
        """

        super().__init__()
        if observation_steps <= 0:
            raise ValueError("observation_steps must be positive.")
        self.policy = policy
        self.observation_key = observation_key
        self.observation_steps = observation_steps
        self.action_spec = action_spec
        self._controller = ActionChunkController()
        self._history: list[torch.Tensor] = []
        self._trajectory_id: int | None = None

    def reset(self) -> None:
        """Clear action queue, history, and trajectory marker."""

        self._controller.reset()
        self._history.clear()
        self._trajectory_id = None

    def on_resume_boundary(self) -> None:
        """Apply the explicit new-episode boundary semantics."""

        self.reset()

    def act(self, tensordict: TensorDictBase, *, deterministic: bool) -> TensorDictBase:
        """Write the next bounded action while preserving chunk order.

        Args:
            tensordict: Unbatched current observation and optional trajectory id.
            deterministic: Required policy contract flag; chunked evaluation
                policies are already deterministic at this boundary.

        Returns:
            Input batch with the next queued bounded ``(Da,)`` action.
        """

        del deterministic
        trajectory = tensordict.get(("collector", "trajectory_id"), None)
        trajectory_id = None if trajectory is None else int(trajectory.reshape(-1)[0].item())
        if trajectory_id is not None and trajectory_id != self._trajectory_id:
            self.reset()
            self._trajectory_id = trajectory_id
        state = tensordict.get(("observation", self.observation_key))
        if state.dtype is not torch.float32 or state.ndim != 1:
            raise ValueError(
                f"environment policy expects observation.{self.observation_key} float32 shape (D), "
                f"got {state.dtype} {tuple(state.shape)}"
            )
        self._history.append(state.detach())
        self._history = self._history[-self.observation_steps :]
        if not self._controller.has_next():
            selected = self._history
            if len(selected) < self.observation_steps:
                selected = [selected[0]] * (self.observation_steps - len(selected)) + selected
            obs = ObsBatch({self.observation_key: torch.stack(selected, dim=0).unsqueeze(0)})
            with torch.no_grad():
                output = self.policy.predict_action(obs)
            action = output.action
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] <= 0:
                raise ValueError(f"evaluation policy action must have shape (1,Ta,Da), got {tuple(action.shape)}")
            self._controller.load(action[0].to(dtype=torch.float32))
        action = self._controller.pop().to(device=tensordict.device)
        if hasattr(self.action_spec, "low") and hasattr(self.action_spec, "high"):
            action = torch.maximum(action, self.action_spec.low.to(action.device))
            action = torch.minimum(action, self.action_spec.high.to(action.device))
        tensordict.set("action", action)
        return tensordict

    def get_extra_state(self) -> dict[str, object]:
        """Return queue/history state for diagnostics and checkpoint ownership.

        Returns:
            Controller queue, observation history, and trajectory id.
        """

        return {
            "controller": self._controller.state_dict(),
            "history": [item.clone() for item in self._history],
            "trajectory_id": self._trajectory_id,
        }

    def set_extra_state(self, state: object) -> None:
        """Restore validated state or fail instead of silently changing shape.

        Args:
            state: Mapping produced by :meth:`get_extra_state`.
        """

        if not isinstance(state, dict):
            raise ValueError("chunked policy extra state must be a mapping.")
        controller = state.get("controller")
        history = state.get("history", [])
        trajectory_id = state.get("trajectory_id")
        if not isinstance(controller, dict) or not isinstance(history, list):
            raise ValueError("chunked policy extra state has invalid fields.")
        if trajectory_id is not None and not isinstance(trajectory_id, int):
            raise ValueError("trajectory_id must be an integer or None.")
        if not all(isinstance(item, torch.Tensor) for item in history):
            raise ValueError("chunked policy history must contain tensors.")
        self._controller.load_state_dict(controller)
        self._history = [item.detach().clone() for item in history]
        self._trajectory_id = trajectory_id
