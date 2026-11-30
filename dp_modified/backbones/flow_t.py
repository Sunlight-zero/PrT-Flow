"""Single-action-token Flow-T transformer backbone."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.backbones.chunk_mlp import _prepare_chunk_inputs, _validate_dimensions
from dp_modified.core.types import Condition


class FlowTActionBackbone(ActionBackbone):
    """Decode one flattened action token against one condition memory token."""

    def __init__(
        self,
        action_dim: int,
        prediction_horizon: int,
        global_cond_dim: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_multiplier: int = 4,
    ) -> None:
        """Construct the post-residual-LayerNorm Flow-T topology.

        Args:
            action_dim: Per-step action width ``D_a``; canonical value 5.
            prediction_horizon: Chunk horizon ``T_p``; canonical value 5.
            global_cond_dim: Observation condition width; canonical value 46.
            d_model: Transformer width, canonical 128 and at least 4. The
                observation and time MLP widths follow the source ratios
                ``d_model//2`` and ``d_model//4``.
            num_heads: Attention head count, canonical 4.
            num_layers: Decoder layer count, canonical 2.
            ffn_multiplier: FFN expansion multiplier, canonical 4.

        The flattened ``T_p*D_a`` action is exactly one token and the encoded
        condition is exactly one memory token. Each decoder layer performs
        self-attention residual + LayerNorm, cross-attention residual +
        LayerNorm, then GELU FFN residual + LayerNorm.
        """

        super().__init__()
        _validate_dimensions(action_dim, prediction_horizon, global_cond_dim)
        if d_model < 4:
            raise ValueError("Flow-T d_model must be at least 4.")
        if num_heads <= 0 or num_layers <= 0 or ffn_multiplier <= 0:
            raise ValueError("Flow-T dimensions and layer counts must be positive.")
        if d_model % num_heads != 0:
            raise ValueError(f"Flow-T d_model={d_model} must be divisible by num_heads={num_heads}.")
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon
        self.global_cond_dim = global_cond_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ffn_multiplier = ffn_multiplier
        observation_hidden_dim = d_model // 2
        time_hidden_dim = d_model // 4
        self.observation_encoder = nn.Sequential(
            nn.Linear(global_cond_dim, observation_hidden_dim),
            nn.SiLU(),
            nn.Linear(observation_hidden_dim, d_model),
        )
        self.action_projection = nn.Linear(prediction_horizon * action_dim, d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_hidden_dim),
            nn.SiLU(),
            nn.Linear(time_hidden_dim, observation_hidden_dim),
            nn.SiLU(),
            nn.Linear(observation_hidden_dim, d_model),
        )
        self.layers = nn.ModuleList(
            [_FlowTDecoderLayer(d_model, num_heads, d_model * ffn_multiplier) for _ in range(num_layers)]
        )
        self.velocity_head = nn.Linear(d_model, prediction_horizon * action_dim)

    def forward(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        extra_times: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return transformer velocity with shape ``(B,T_p,D_a)``.

        Args:
            trajectory: Float noisy chunk ``(B,T_p,D_a)``; internally one
                flattened action token of width ``T_p*D_a`` is formed.
            time: Float flow time ``(B,)`` or scalar broadcast to B.
            condition: Must contain ``global_cond=(B,D_c)``.
            extra_times: Unused extension field from the shared interface.

        Returns:
            Float velocity tensor ``(B,T_p,D_a)``. Attention sees query and
            memory axes ``(B,1,d_model)`` and ``(B,1,d_model)`` respectively.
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
        memory = self.observation_encoder(global_cond).unsqueeze(1)
        action_token = self.action_projection(flat).unsqueeze(1)
        time_embedding = self.time_mlp(time_column).unsqueeze(1)
        query = action_token + time_embedding
        diagonal_mask = torch.zeros((1, 1), device=query.device, dtype=query.dtype)
        for layer in self.layers:
            query = layer(query, memory, diagonal_mask)
        velocity = self.velocity_head(query[:, 0, :])
        return cast(torch.Tensor, velocity.reshape_as(trajectory))


class _FlowTDecoderLayer(nn.Module):
    """One post-residual-LayerNorm self/cross-attention decoder layer."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int) -> None:
        """Create one decoder layer with batch-first attention tensors."""

        super().__init__()
        self.self_attention = _FlowTAttention(d_model, num_heads)
        self.cross_attention = _FlowTAttention(d_model, num_heads)
        # Flax LayerNorm uses epsilon=1e-6 by default in the source module.
        self.self_norm: nn.Module = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_norm: nn.Module = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )
        self.ffn_norm: nn.Module = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        self_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one decoder layer to query/memory token tensors.

        Args:
            query: Action token tensor ``(B,1,d_model)``.
            memory: Observation memory token tensor ``(B,1,d_model)``.
            self_attention_mask: Float additive mask ``(1,1)``; zero is the
                diagonal-only mask for the single action token.

        Returns:
            Updated action token tensor ``(B,1,d_model)``.
        """

        self_output = self.self_attention(query, query, query, self_attention_mask)
        query = self.self_norm(query + self_output)
        cross_output = self.cross_attention(query, memory, memory, None)
        query = self.cross_norm(query + cross_output)
        return cast(torch.Tensor, self.ffn_norm(query + self.ffn(query)))


class _FlowTAttention(nn.Module):
    """Source-shaped multi-head attention with separate Q/K/V projections."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        """Create attention projections for ``d_model // num_heads`` heads."""

        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("Flow-T attention width must be divisible by head count.")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_projection = nn.Linear(d_model, d_model)
        self.k_projection = nn.Linear(d_model, d_model)
        self.v_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply scaled dot-product attention to batch-first token tensors."""

        batch_size, query_length, _ = query.shape
        key_length = key.shape[1]

        def split_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.q_projection(query))
        k = split_heads(self.k_projection(key))
        v = split_heads(self.v_projection(value))
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        if mask is not None:
            scores = scores + mask
        weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(weights, v).transpose(1, 2).reshape(batch_size, query_length, self.d_model)
        if output.shape[1] != query_length or k.shape[2] != key_length:
            raise RuntimeError("Flow-T attention changed its token contract unexpectedly.")
        return cast(torch.Tensor, self.out_projection(output))
