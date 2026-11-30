"""From-scratch Flow-G/T topologies with learned Gaussian transition scales."""

from __future__ import annotations

import math
from typing import Literal, cast

import torch
from torch import nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.backbones.batch_renorm import BatchRenorm
from dp_modified.backbones.chunk_mlp import _activation_factory, _prepare_chunk_inputs, _validate_dimensions
from dp_modified.backbones.flow_g import _build_mlp
from dp_modified.backbones.flow_t import _FlowTDecoderLayer
from dp_modified.core.types import Condition


class StochasticFlowBackbone(ActionBackbone):
    """Predict velocity and learned logstd for the official from-scratch route."""

    @property
    def has_learned_step_noise(self) -> bool:
        """Return True: this backbone owns the Gaussian transition scale."""
        return True

    def __init__(
        self, *, actor_type: Literal["flow_g", "flow_t"], action_dim: int,
        prediction_horizon: int, global_cond_dim: int, hidden_dim: int = 128,
        d_model: int = 64, num_heads: int = 4, num_layers: int = 2,
        candidate_hidden_dims: tuple[int, ...] | None = None,
        candidate_activation: str = "silu", gate_activation: str = "silu",
        gate_bias_init: float = 5.0, ffn_multiplier: int = 4,
    ) -> None:
        """Construct G sinusoidal-time gates or T batch-renormalized decoder.

        Args:
            actor_type: Finite network topology selector.
            action_dim: Per-step action width Da.
            prediction_horizon: Must be one for the published online route.
            global_cond_dim: Observation width D.
            hidden_dim: Flow-G gate width and default candidate width (128).
            d_model: Flow-T width, published value 64.
            num_heads: Number of attention heads.
            num_layers: Number of decoder layers.
            candidate_hidden_dims: Flow-G candidate widths; None uses hidden_dim.
            candidate_activation: Flow-G candidate hidden activation.
            gate_activation: Flow-G gate hidden activation.
            gate_bias_init: Flow-G final gate bias; default 5.0.
            ffn_multiplier: Flow-T decoder feedforward expansion; default 4.

        Returns:
            An initialized network with learned transition logstd heads.
        """

        super().__init__()
        _validate_dimensions(action_dim, prediction_horizon, global_cond_dim)
        if actor_type not in {"flow_g", "flow_t"}:
            raise ValueError("stochastic actor_type must be 'flow_g' or 'flow_t'.")
        if prediction_horizon != 1:
            raise ValueError("from-scratch stochastic Flow-G/T requires prediction_horizon=1.")
        self.actor_type = actor_type
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon
        self.global_cond_dim = global_cond_dim
        if actor_type == "flow_g":
            candidate_hidden_dims = (hidden_dim,) if candidate_hidden_dims is None else candidate_hidden_dims
            if hidden_dim <= 0 or not candidate_hidden_dims or any(width <= 0 for width in candidate_hidden_dims):
                raise ValueError("stochastic Flow-G hidden widths must be positive.")
            if not math.isfinite(gate_bias_init):
                raise ValueError("stochastic Flow-G gate_bias_init must be finite.")
            self.input_norm = BatchRenorm(global_cond_dim + action_dim)
            self.time_mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
            width = global_cond_dim + action_dim + 32
            self.gate = nn.Sequential(nn.Linear(width, hidden_dim), _activation_factory(gate_activation)(), nn.Linear(hidden_dim, action_dim))
            self.candidate = _build_mlp(width, action_dim, candidate_hidden_dims, candidate_activation)
            self.logstd = nn.Sequential(nn.Linear(global_cond_dim, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, action_dim))
            final = cast(nn.Linear, self.gate[-1])
            nn.init.zeros_(final.weight)
            nn.init.constant_(final.bias, gate_bias_init)
        else:
            if d_model < 4 or num_heads <= 0 or d_model % num_heads or num_layers <= 0 or ffn_multiplier <= 0:
                raise ValueError("stochastic Flow-T requires d_model>=4, divisible heads, and positive layers/FFN multiplier.")
            self.observation_norm = BatchRenorm(global_cond_dim)
            self.action_norm = BatchRenorm(action_dim)
            self.observation_encoder = nn.Sequential(nn.Linear(global_cond_dim, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, d_model))
            self.action_projection = nn.Linear(action_dim, d_model)
            self.time_mlp = nn.Sequential(nn.Linear(1, d_model // 4), nn.SiLU(), nn.Linear(d_model // 4, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, d_model))
            self.layers = nn.ModuleList([_FlowTDecoderLayer(d_model, num_heads, ffn_multiplier * d_model) for _ in range(num_layers)])
            for layer in self.layers:
                layer.self_norm = BatchRenorm(d_model)
                layer.cross_norm = BatchRenorm(d_model)
                layer.ffn_norm = BatchRenorm(d_model)
            self.velocity_head = nn.Linear(d_model, action_dim)
            self.logstd_head = nn.Linear(d_model, action_dim)

    def predict_distribution(self, trajectory: torch.Tensor, time: torch.Tensor, condition: Condition) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return float32 velocity/logstd ``(B,1,Da)`` for inputs of that shape.

        Args:
            trajectory: Float32 noisy action ``(B,1,Da)``.
            time: Float32 flow time ``(B,)``.
            condition: Float32 global observation ``(B,D)``.

        Returns:
            Velocity and tanh-bounded logstd in [-5,2], both ``(B,1,Da)``.
        """

        flat, time_column, observation = _prepare_chunk_inputs(trajectory, time, condition, action_dim=self.action_dim, prediction_horizon=1, global_cond_dim=self.global_cond_dim)
        if self.actor_type == "flow_g":
            frequency = torch.exp(torch.arange(16, device=time.device, dtype=time.dtype) * (-math.log(10000.0) / 15.0))
            phase = time_column * frequency.unsqueeze(0)
            embedding = self.time_mlp(torch.cat((phase.sin(), phase.cos()), dim=-1))
            inputs = torch.cat((self.input_norm(torch.cat((observation, flat), dim=-1)), embedding), dim=-1)
            velocity = torch.sigmoid(self.gate(inputs)) * (self.candidate(inputs) - flat)
            raw_std = self.logstd(observation)
        else:
            memory = self.observation_encoder(self.observation_norm(observation)).unsqueeze(1)
            query = (self.action_projection(self.action_norm(flat)) + self.time_mlp(time_column)).unsqueeze(1)
            mask = torch.zeros((1, 1), dtype=query.dtype, device=query.device)
            for layer in self.layers:
                query = layer(query, memory, mask)
            velocity = self.velocity_head(query[:, 0])
            raw_std = self.logstd_head(query[:, 0])
        return velocity.reshape_as(trajectory), (-5.0 + 3.5 * (raw_std.tanh() + 1.0)).reshape_as(trajectory)

    def forward(self, trajectory: torch.Tensor, time: torch.Tensor, condition: Condition, *, extra_times: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """Return velocity ``(B,1,Da)``; args follow predict_distribution."""

        del extra_times
        return self.predict_distribution(trajectory, time, condition)[0]
