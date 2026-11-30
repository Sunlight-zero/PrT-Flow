"""Gated flattened-chunk Flow-G action backbone."""

from __future__ import annotations

from typing import Literal, cast

import torch
import torch.nn as nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.backbones.chunk_mlp import _activation_factory, _prepare_chunk_inputs, _validate_dimensions
from dp_modified.core.types import Condition


class FlowGActionBackbone(ActionBackbone):
    """Predict ``sigmoid(gate) * (candidate - action_flat)`` velocity."""

    def __init__(
        self,
        action_dim: int,
        prediction_horizon: int,
        global_cond_dim: int,
        candidate_hidden_dims: tuple[int, ...] = (512, 512, 512, 512),
        gate_hidden_dim: int = 256,
        candidate_activation: str = "gelu",
        gate_activation: str = "silu",
        gate_bias_init: float = 5.0,
        initialization: Literal["torch_default", "author"] = "torch_default",
        gelu_approximate: Literal["none", "tanh"] = "none",
    ) -> None:
        """Construct the gated Flow-G velocity network.

        Args:
            action_dim: Per-step action width ``D_a``; canonical value 5.
            prediction_horizon: Flattened chunk length ``T_p``; canonical 5.
            global_cond_dim: Condition width ``D_c``; canonical 46.
            candidate_hidden_dims: Candidate MLP widths; canonical four 512s.
            gate_hidden_dim: Hidden width of the SiLU gate MLP.
            candidate_activation: Candidate MLP activation.
            gate_activation: Gate hidden activation.
            gate_bias_init: Final gate bias, canonically 5.0.
            initialization: ``author`` uses Xavier candidate weights and
                corrected truncated LeCun gate input weights; ``torch_default``
                preserves the historical parameter values and RNG consumption.
            gelu_approximate: Candidate GELU formula, ``none`` or ``tanh``.

        Returns:
            None; constructs a velocity module with unchanged state keys.

        The final gate Linear is explicitly initialized to zero weights and
        ``gate_bias_init`` bias, matching the observed reference behavior.
        """

        super().__init__()
        if initialization not in {"torch_default", "author"}:
            raise ValueError("Flow-G initialization must be torch_default or author.")
        if gelu_approximate not in {"none", "tanh"}:
            raise ValueError("Flow-G gelu_approximate must be none or tanh.")
        _validate_dimensions(action_dim, prediction_horizon, global_cond_dim)
        if not candidate_hidden_dims or any(width <= 0 for width in candidate_hidden_dims):
            raise ValueError(f"candidate_hidden_dims must contain positive widths, got {candidate_hidden_dims}.")
        if gate_hidden_dim <= 0:
            raise ValueError(f"gate_hidden_dim must be positive, got {gate_hidden_dim}.")
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon
        self.global_cond_dim = global_cond_dim
        flat_dim = prediction_horizon * action_dim
        input_dim = global_cond_dim + flat_dim + 1
        self.candidate = _build_mlp(
            input_dim,
            flat_dim,
            candidate_hidden_dims,
            candidate_activation,
        )
        self.gate = nn.Sequential(
            nn.Linear(input_dim, gate_hidden_dim),
            _activation_factory(gate_activation)(),
            nn.Linear(gate_hidden_dim, flat_dim),
        )
        for module in self.candidate:
            if isinstance(module, nn.GELU):
                module.approximate = gelu_approximate
            if initialization == "author" and isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        if initialization == "author":
            first_gate = self.gate[0]
            if not isinstance(first_gate, nn.Linear):
                raise RuntimeError("Flow-G gate must begin with a Linear layer.")
            std = input_dim ** -0.5 / 0.87962566103423978
            nn.init.trunc_normal_(first_gate.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(first_gate.bias)
        final_gate = self.gate[-1]
        if not isinstance(final_gate, nn.Linear):
            raise RuntimeError("Flow-G gate construction did not end in a Linear layer.")
        nn.init.zeros_(final_gate.weight)
        nn.init.constant_(final_gate.bias, gate_bias_init)

    def forward(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        extra_times: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return gated velocity with shape ``(B,T_p,D_a)``.

        Args:
            trajectory: Float action chunk ``(B,T_p,D_a)``.
            time: Float flow time ``(B,)`` or a scalar broadcast to B.
            condition: ``global_cond`` must be float-compatible ``(B,D_c)``.
            extra_times: Unused extension field from ``ActionBackbone``.

        Returns:
            Float velocity tensor ``(B,T_p,D_a)``. The gate is computed from
            the same concatenated ``[condition, action_flat, time]`` vector as
            the candidate network.
        """

        del extra_times
        flat, time_column, global_cond = _prepare_chunk_inputs(
            trajectory,
            time,
            condition,
            action_dim=self.action_dim,
            prediction_horizon=self.prediction_horizon,
            global_cond_dim=self.global_cond_dim,
        )
        inputs = torch.cat((global_cond, flat, time_column), dim=-1)
        candidate = self.candidate(inputs)
        gate = torch.sigmoid(self.gate(inputs))
        return cast(torch.Tensor, (gate * (candidate - flat)).reshape_as(trajectory))


def _build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: tuple[int, ...],
    activation: str,
) -> nn.Sequential:
    """Build an activation-interleaved MLP for Flow-G candidate velocity."""

    layers: list[nn.Module] = []
    previous = input_dim
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(previous, hidden_dim), _activation_factory(activation)()))
        previous = hidden_dim
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)
