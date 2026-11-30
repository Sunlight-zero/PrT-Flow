"""Concrete MLP critics used by RL algorithms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast
import math

import torch
from torch import nn

from dp_modified.rl.critics.base import (
    ActionCritic,
    ActionCriticInput,
    ActionCriticOutput,
    ConditionFeatureAdapter,
)

ActivationName = Literal["relu", "gelu", "mish"]
InitializationName = Literal["torch_default", "xavier_uniform"]


def _activation(name: ActivationName, gelu_approximate: Literal["none", "tanh"] = "none") -> nn.Module:
    """Build an activation.

    Args:
        name: Supported nonlinearity.
        gelu_approximate: GELU evaluation formula; ignored by other activations.

    Returns:
        A parameter-free activation module.
    """

    return {"relu": nn.ReLU(), "gelu": nn.GELU(approximate=gelu_approximate), "mish": nn.Mish()}[name]


class _MLPScalarHead(nn.Module):
    """Scalar MLP head mapping ``(B,D)`` to ``(B,)``."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        *,
        activation: ActivationName,
        layer_norm: bool,
        initialization: InitializationName,
        layer_norm_eps: float = 1.0e-5,
        gelu_approximate: Literal["none", "tanh"] = "none",
    ) -> None:
        """Construct a scalar MLP.

        Args:
            input_dim: Width of floating input features ``(B,D)``.
            hidden_dims: Ordered positive hidden widths.
            activation: Hidden nonlinearity.
            layer_norm: Whether to normalize hidden activations.
            initialization: Linear weight/bias initialization rule.
            layer_norm_eps: Positive finite LayerNorm variance stabilizer.
            gelu_approximate: Exact or tanh-approximate GELU.

        Returns:
            None; forward returns floating values ``(B,)``.
        """

        super().__init__()
        if input_dim <= 0 or not hidden_dims or any(not isinstance(v, int) or v <= 0 for v in hidden_dims):
            raise ValueError("critic input and hidden dimensions must be positive; hidden_dims cannot be empty.")
        if activation not in {"relu", "gelu", "mish"}:
            raise ValueError(f"unsupported critic activation {activation!r}.")
        if initialization not in {"torch_default", "xavier_uniform"}:
            raise ValueError(f"unsupported critic initialization {initialization!r}.")
        if not math.isfinite(layer_norm_eps) or layer_norm_eps <= 0:
            raise ValueError("critic layer_norm_eps must be finite and positive.")
        if gelu_approximate not in {"none", "tanh"}:
            raise ValueError("critic gelu_approximate must be none or tanh.")
        layers: list[nn.Module] = []
        width = input_dim
        for hidden in hidden_dims:
            linear = nn.Linear(width, hidden)
            if initialization == "xavier_uniform":
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(_activation(activation, gelu_approximate))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden, eps=layer_norm_eps))
            width = hidden
        output = nn.Linear(width, 1)
        if initialization == "xavier_uniform":
            nn.init.xavier_uniform_(output.weight)
            nn.init.zeros_(output.bias)
        layers.append(output)
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return scalar values with shape ``(B,)``."""

        if features.ndim != 2 or not features.is_floating_point() or not bool(torch.isfinite(features).all().item()):
            raise ValueError("critic features must be finite floating point with shape (B,D).")
        return cast(torch.Tensor, self.network(features)).squeeze(-1)


class _ActionMLPBase(ActionCritic):
    """Shared validation and feature assembly for action MLP critics."""

    def __init__(
        self,
        condition_adapter: ConditionFeatureAdapter,
        *,
        action_steps: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        activation: ActivationName = "gelu",
        layer_norm: bool = False,
        initialization: InitializationName = "torch_default",
        layer_norm_eps: float = 1.0e-5,
        gelu_approximate: Literal["none", "tanh"] = "none",
    ) -> None:
        """Configure an action MLP's input and numerical settings.

        Args:
            condition_adapter: Converts condition to floating ``(B,Dc)`` features.
            action_steps: Action horizon Ta.
            action_dim: Action width Da; inputs are floating ``(B,Ta,Da)``.
            hidden_dims: Ordered hidden layer widths.
            activation: Hidden nonlinearity.
            layer_norm: Whether to normalize hidden activations.
            initialization: Linear initialization rule.
            layer_norm_eps: LayerNorm variance stabilizer.
            gelu_approximate: Exact or tanh-approximate GELU formula.

        Returns:
            None; subclasses construct their Q heads from these settings.
        """
        super().__init__()
        if action_steps <= 0 or action_dim <= 0:
            raise ValueError("action_steps and action_dim must be positive.")
        self.condition_adapter = condition_adapter
        self.action_steps = action_steps
        self.action_dim = action_dim
        input_dim = condition_adapter.output_dim + action_steps * action_dim
        self._heads = nn.ModuleList()
        self._hidden_dims = tuple(hidden_dims)
        self._activation = activation
        self._layer_norm = layer_norm
        self._initialization = initialization
        self._layer_norm_eps = layer_norm_eps
        self._gelu_approximate = gelu_approximate
        self._input_dim = input_dim

    def _features(self, inputs: ActionCriticInput) -> torch.Tensor:
        """Validate an action input and assemble ``(B,Dc+Ta*Da)`` features."""

        if not isinstance(inputs, ActionCriticInput):
            raise TypeError(f"action critic requires ActionCriticInput, got {type(inputs).__name__}.")
        action = inputs.action
        if action.ndim != 3 or tuple(action.shape[1:]) != (self.action_steps, self.action_dim):
            raise ValueError(
                f"critic action must have shape (B,{self.action_steps},{self.action_dim}), got {tuple(action.shape)}."
            )
        if not action.is_floating_point() or not bool(torch.isfinite(action).all().item()):
            raise ValueError("critic action must be finite floating point.")
        condition_features = self.condition_adapter(inputs.condition)
        if condition_features.shape[0] != action.shape[0]:
            raise ValueError("critic condition and action batch dimensions must match.")
        return torch.cat((condition_features, action.reshape(action.shape[0], -1)), dim=1)


class TwinQMLPCritic(_ActionMLPBase):
    """Twin independent MLP Q critic returning ``(2,B)`` values."""

    def __init__(self, condition_adapter: ConditionFeatureAdapter, **kwargs: object) -> None:
        """Construct two independently initialized Q heads."""

        super().__init__(condition_adapter, **kwargs)  # type: ignore[arg-type]
        self.q1 = _MLPScalarHead(
            self._input_dim,
            self._hidden_dims,
            activation=self._activation,
            layer_norm=self._layer_norm,
            initialization=self._initialization,
            layer_norm_eps=self._layer_norm_eps,
            gelu_approximate=self._gelu_approximate,
        )
        self.q2 = _MLPScalarHead(
            self._input_dim,
            self._hidden_dims,
            activation=self._activation,
            layer_norm=self._layer_norm,
            initialization=self._initialization,
            layer_norm_eps=self._layer_norm_eps,
            gelu_approximate=self._gelu_approximate,
        )

    def forward(self, inputs: ActionCriticInput) -> ActionCriticOutput:
        """Return twin Q values with shape ``(2,B)``."""

        features = self._features(inputs)
        return ActionCriticOutput(values=torch.stack((self.q1(features), self.q2(features)), dim=0))


class SingleQMLPCritic(_ActionMLPBase):
    """Single MLP Q critic returning ``(1,B)`` values."""

    def __init__(self, condition_adapter: ConditionFeatureAdapter, **kwargs: object) -> None:
        """Construct one scalar Q head."""

        super().__init__(condition_adapter, **kwargs)  # type: ignore[arg-type]
        self.q = _MLPScalarHead(
            self._input_dim,
            self._hidden_dims,
            activation=self._activation,
            layer_norm=self._layer_norm,
            initialization=self._initialization,
            layer_norm_eps=self._layer_norm_eps,
            gelu_approximate=self._gelu_approximate,
        )

    def forward(self, inputs: ActionCriticInput) -> ActionCriticOutput:
        """Return one Q value row with shape ``(1,B)``."""

        return ActionCriticOutput(values=self.q(self._features(inputs)).unsqueeze(0))


__all__ = ["SingleQMLPCritic", "TwinQMLPCritic"]
