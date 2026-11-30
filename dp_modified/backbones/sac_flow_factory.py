"""Shared construction contract for SAC-Flow Flow-G and Flow-T actors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from dp_modified.backbones.base import ActionBackbone
from dp_modified.backbones.flow_g import FlowGActionBackbone
from dp_modified.backbones.flow_t import FlowTActionBackbone
from dp_modified.backbones.stochastic_flow import StochasticFlowBackbone


@dataclass(frozen=True)
class SACFlowBackboneSpec:
    """Complete Flow-G/Flow-T topology and tensor contract.

    Args:
        actor_type: ``flow_g`` or ``flow_t`` variant selector.
        action_dim: Per-step action width ``D_a``.
        prediction_horizon: Generated action horizon ``T_p``.
        global_cond_dim: Flattened condition width ``D_c``.
        candidate_hidden_dims: Flow-G candidate widths.
        gate_hidden_dim: Flow-G gate hidden width.
        candidate_activation: Flow-G candidate activation.
        gate_activation: Flow-G gate activation.
        gate_bias_init: Flow-G final gate bias used during fresh construction.
        initialization: Flow-G weight distribution, ``torch_default`` or ``author``.
        gelu_approximate: Flow-G candidate GELU formula, ``none`` or ``tanh``.
        d_model: Flow-T transformer width.
        num_heads: Flow-T attention head count.
        num_layers: Flow-T decoder layer count.
        ffn_multiplier: Flow-T FFN expansion multiplier.
        stochastic: Select the one-step from-scratch topology with learned
            logstd and batch renormalization; false selects chunked IL/RL.
    """

    actor_type: Literal["flow_g", "flow_t"]
    action_dim: int
    prediction_horizon: int
    global_cond_dim: int
    candidate_hidden_dims: tuple[int, ...] = (512, 512, 512, 512)
    gate_hidden_dim: int = 256
    candidate_activation: str = "gelu"
    gate_activation: str = "silu"
    gate_bias_init: float = 5.0
    initialization: Literal["torch_default", "author"] = "torch_default"
    gelu_approximate: Literal["none", "tanh"] = "none"
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    ffn_multiplier: int = 4
    stochastic: bool = False

    def __post_init__(self) -> None:
        """Reject invalid dimensions and Flow-G-only construction settings.

        Returns:
            None; raises ValueError for invalid or unused construction choices.
        """

        if self.actor_type not in {"flow_g", "flow_t"}:
            raise ValueError(f"SAC-Flow actor_type must be 'flow_g' or 'flow_t', got {self.actor_type!r}.")
        if self.initialization not in {"torch_default", "author"} or self.gelu_approximate not in {"none", "tanh"}:
            raise ValueError("Unsupported Flow-G initialization or gelu_approximate.")
        if (self.actor_type != "flow_g" or self.stochastic) and (self.initialization != "torch_default" or self.gelu_approximate != "none"):
            raise ValueError("initialization and gelu_approximate overrides require the chunked Flow-G backbone.")
        for name, value in (
            ("action_dim", self.action_dim),
            ("prediction_horizon", self.prediction_horizon),
            ("global_cond_dim", self.global_cond_dim),
            ("gate_hidden_dim", self.gate_hidden_dim),
            ("d_model", self.d_model),
            ("num_heads", self.num_heads),
            ("num_layers", self.num_layers),
            ("ffn_multiplier", self.ffn_multiplier),
        ):
            if value <= 0:
                raise ValueError(f"SAC-Flow {name} must be positive, got {value}.")
        if not self.candidate_hidden_dims or any(value <= 0 for value in self.candidate_hidden_dims):
            raise ValueError("SAC-Flow candidate_hidden_dims must contain positive widths.")
        if self.d_model % self.num_heads != 0:
            raise ValueError("SAC-Flow d_model must be divisible by num_heads.")


def build_sac_flow_backbone(spec: SACFlowBackboneSpec) -> ActionBackbone:
    """Build one abstract SAC-Flow actor from a shared immutable spec.

    Args:
        spec: Complete actor topology and ``(T_p,D_a,D_c)`` contract.

    Returns:
        A Flow-G or Flow-T :class:`ActionBackbone` whose output preserves the
        input trajectory shape ``(B,T_p,D_a)``.
    """

    if spec.stochastic:
        return StochasticFlowBackbone(
            actor_type=spec.actor_type, action_dim=spec.action_dim,
            prediction_horizon=spec.prediction_horizon, global_cond_dim=spec.global_cond_dim,
            hidden_dim=spec.gate_hidden_dim, d_model=spec.d_model,
            num_heads=spec.num_heads, num_layers=spec.num_layers,
            candidate_hidden_dims=spec.candidate_hidden_dims,
            candidate_activation=spec.candidate_activation,
            gate_activation=spec.gate_activation, gate_bias_init=spec.gate_bias_init,
            ffn_multiplier=spec.ffn_multiplier,
        )
    if spec.actor_type == "flow_g":
        return FlowGActionBackbone(
            action_dim=spec.action_dim,
            prediction_horizon=spec.prediction_horizon,
            global_cond_dim=spec.global_cond_dim,
            candidate_hidden_dims=spec.candidate_hidden_dims,
            gate_hidden_dim=spec.gate_hidden_dim,
            candidate_activation=spec.candidate_activation,
            gate_activation=spec.gate_activation,
            gate_bias_init=spec.gate_bias_init,
            initialization=spec.initialization,
            gelu_approximate=spec.gelu_approximate,
        )
    return FlowTActionBackbone(
        action_dim=spec.action_dim,
        prediction_horizon=spec.prediction_horizon,
        global_cond_dim=spec.global_cond_dim,
        d_model=spec.d_model,
        num_heads=spec.num_heads,
        num_layers=spec.num_layers,
        ffn_multiplier=spec.ffn_multiplier,
    )


__all__ = ["SACFlowBackboneSpec", "build_sac_flow_backbone"]
