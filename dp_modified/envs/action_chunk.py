"""Stateful single-environment action-chunk execution queue."""

from __future__ import annotations

import torch


class ActionChunkController:
    """Consume one ``(Ta, Da)`` float32 action chunk in execution order.

    This controller is deliberately limited to one environment.  It does not
    call a policy or environment, perform clipping, compute rewards, or
    support vector-environment partial resets.  Callers must reset it after an
    episode terminates or is truncated.
    """

    def __init__(self) -> None:
        self._actions: torch.Tensor | None = None
        self._index = 0

    def reset(self) -> None:
        """Discard all queued actions and return to the empty state."""

        self._actions = None
        self._index = 0

    def load(self, actions: torch.Tensor) -> None:
        """Load a non-empty float32 action chunk.

        Args:
            actions: CPU or device-local float32 tensor with complete shape
                ``(Ta, Da)`` and positive ``Ta``/``Da``.  Each ``pop`` returns
                one row with shape ``(Da,)``.

        Raises:
            TypeError: If ``actions`` is not a tensor.
            ValueError: If dtype, rank, or dimensions violate the contract.
            RuntimeError: If unconsumed actions are already queued.
        """

        if not isinstance(actions, torch.Tensor):
            raise TypeError(f"actions must be a torch.Tensor, got {type(actions).__name__}.")
        if actions.dtype != torch.float32:
            raise ValueError(f"actions must have dtype torch.float32, got {actions.dtype}.")
        if actions.ndim != 2 or actions.shape[0] <= 0 or actions.shape[1] <= 0:
            raise ValueError(f"actions must have non-empty shape (Ta, Da), got {tuple(actions.shape)}.")
        if self.has_next():
            raise RuntimeError("Cannot load a new action chunk while the current queue is non-empty; reset first.")
        self._actions = actions.detach()
        self._index = 0

    def has_next(self) -> bool:
        """Return whether at least one action remains in the queue."""

        return self._actions is not None and self._index < self._actions.shape[0]

    def pop(self) -> torch.Tensor:
        """Pop the next action as a float32 tensor with shape ``(Da,)``.

        Raises:
            RuntimeError: If no action is queued.
        """

        if not self.has_next() or self._actions is None:
            raise RuntimeError("Cannot pop an action from an empty action queue.")
        action = self._actions[self._index].clone()
        self._index += 1
        return action

    def state_dict(self) -> dict[str, object]:
        """Return queue tensor and cursor state for collector checkpointing."""

        return {
            "actions": None if self._actions is None else self._actions.clone(),
            "index": self._index,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore a previously saved queue without silently changing shape."""

        actions = state.get("actions")
        index = state.get("index", 0)
        if actions is not None and not isinstance(actions, torch.Tensor):
            raise ValueError("action queue checkpoint actions must be a tensor or None.")
        if not isinstance(index, int) or index < 0:
            raise ValueError("action queue checkpoint index must be a non-negative integer.")
        self._actions = None if actions is None else actions.detach().clone()
        self._index = index
        if self._actions is not None and index > self._actions.shape[0]:
            raise ValueError("action queue checkpoint index exceeds queued action length.")
