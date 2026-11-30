"""Independent scalar-causal Transformer heads in learned SO(d) frames."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from dp_modified.backbones.causal_inverse_autograd import CausalInverseCore, implicit_causal_inverse
from dp_modified.backbones.causal_transformer_execution import CausalTransformerChainExecutor, JTTForwardExecution
from dp_modified.backbones.invertible_action_map import (
    InvertibleActionMapBackbone,
    InvertibleMapOutput,
    TensorUniformChainExecutor,
    _validate_invertible_action_map_inputs,
)
from dp_modified.backbones.orthogonal import special_orthogonal_matrices, special_orthogonal_matrix
from dp_modified.backbones.scalar_maps import (
    MonotoneScalarMap,
    StepParameterizedRationalQuadraticSplineScalarMap,
)
from dp_modified.core.types import Condition

RotationExecution = Literal["independent", "batched", "cpu_batched_pinned"]


def _build_transformer_decoder(
    *,
    d_model: int,
    num_attention_heads: int,
    num_layers: int,
    ffn_dim: int,
    dropout: float,
) -> nn.TransformerDecoder:
    """Build the pre-LN Transformer decoder stack used by one or more heads.

    Args:
        d_model: Token embedding width.
        num_attention_heads: Self/cross-attention head count.
        num_layers: Number of decoder layers in the stack.
        ffn_dim: Feed-forward hidden width in each decoder layer.
        dropout: Decoder dropout probability, required to be zero by callers.

    Returns:
        A batch-first pre-LN decoder with the requested geometry.
    """

    decoder_layer = nn.TransformerDecoderLayer(
        d_model=d_model,
        nhead=num_attention_heads,
        dim_feedforward=ffn_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerDecoder(decoder_layer, num_layers=num_layers)


def _initialize_transformer_modules(module: nn.Module) -> None:
    """Apply the canonical initialization to a head or shared decoder tree.

    Args:
        module: Registered module tree containing Transformer projections,
            attention layers, and normalization layers.

    Returns:
        ``None`` after initializing the module tree in place.
    """

    for child in module.modules():
        if isinstance(child, nn.Linear):
            nn.init.normal_(child.weight, mean=0.0, std=0.02)
            if child.bias is not None:
                nn.init.zeros_(child.bias)
        elif isinstance(child, nn.MultiheadAttention):
            if child.in_proj_weight is not None:
                nn.init.normal_(child.in_proj_weight, mean=0.0, std=0.02)
            if child.in_proj_bias is not None:
                nn.init.zeros_(child.in_proj_bias)
            if child.bias_k is not None:
                nn.init.normal_(child.bias_k, mean=0.0, std=0.02)
            if child.bias_v is not None:
                nn.init.normal_(child.bias_v, mean=0.0, std=0.02)
        elif isinstance(child, nn.LayerNorm):
            nn.init.ones_(child.weight)
            nn.init.zeros_(child.bias)


class _OrthogonalCausalTransformerHead(nn.Module):
    """One shifted-causal scalar-map head with an optional private decoder."""

    def __init__(
        self,
        *,
        dimension: int,
        observation_horizon: int,
        condition_dim: int,
        d_model: int,
        num_attention_heads: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float,
        rotation_init_std: float,
        output_init_std: float,
        build_transformer_decoder: bool,
        scalar_map: MonotoneScalarMap,
    ) -> None:
        """Construct one scalar-map head with independent non-decoder parameters.

        Args:
            dimension: Flattened scalar action width ``d = Tp * Da``.
            observation_horizon: Number of observation memory tokens ``To``.
            condition_dim: Width of one observation token ``Dc / To``.
            d_model: Transformer embedding width.
            num_attention_heads: Number of self/cross-attention heads.
            num_layers: Number of pre-LN Transformer decoder layers.
            ffn_dim: Decoder feed-forward hidden width.
            dropout: Decoder dropout, fixed at zero for deterministic inverse.
            rotation_init_std: Standard deviation for the unconstrained
                skew-matrix parameter.
            output_init_std: Standard deviation for the final scalar-map output;
                scalar-owned identity-rate rows are subsequently zeroed.
            build_transformer_decoder: Whether this head owns a private decoder.
                Shared-decoder backbones set this false and supply their decoder
                when evaluating scalar-map parameters.
            scalar_map: Stateless scalar-map strategy that interprets the raw
                conditioner outputs.
        """

        super().__init__()
        self.dimension = dimension
        self.observation_horizon = observation_horizon
        self.condition_dim = condition_dim
        self.d_model = d_model

        self.rotation_parameter = nn.Parameter(torch.empty(dimension, dimension))
        self.scalar_projection = nn.Linear(1, d_model)
        self.action_position = nn.Parameter(torch.empty(dimension, d_model))
        self.observation_projection = nn.Linear(condition_dim, d_model)
        self.memory_position = nn.Parameter(torch.empty(1 + observation_horizon, d_model))
        self.condition_mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.decoder: nn.TransformerDecoder | None = (
            _build_transformer_decoder(
                d_model=d_model,
                num_attention_heads=num_attention_heads,
                num_layers=num_layers,
                ffn_dim=ffn_dim,
                dropout=dropout,
            )
            if build_transformer_decoder
            else None
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, scalar_map.raw_parameter_dim)
        self._cached_no_grad_rotation: tuple[torch.Tensor, torch.Tensor] | None = None

        target_attention_mask = torch.full((dimension, dimension), float("-inf"))
        target_attention_mask = torch.triu(target_attention_mask, diagonal=1)
        self.register_buffer("target_attention_mask", target_attention_mask, persistent=False)
        self._initialize_parameters(rotation_init_std, output_init_std)
        rows = scalar_map.zero_initial_output_rows
        if rows:
            with torch.no_grad():
                self.output.weight[list(rows)] = 0
                self.output.bias[list(rows)] = 0

    def _initialize_parameters(self, rotation_init_std: float, output_init_std: float) -> None:
        """Apply the documented normal initialization to this head.

        Args:
            rotation_init_std: Standard deviation for the unconstrained
                rotation parameter.
            output_init_std: Standard deviation for the final affine output.

        Returns:
            ``None``. Parameters are initialized in place.
        """

        _initialize_transformer_modules(self)

        nn.init.normal_(self.rotation_parameter, mean=0.0, std=rotation_init_std)
        nn.init.normal_(self.action_position, mean=0.0, std=0.02)
        nn.init.normal_(self.memory_position, mean=0.0, std=0.02)
        nn.init.normal_(self.output.weight, mean=0.0, std=output_init_std)
        nn.init.zeros_(self.output.bias)

    def rotation(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the current ``SO(d)`` frame and its transpose.

        Returns:
            A tuple containing the orthogonal frame and its transpose, both
            with shape ``(d,d)``.
        """

        if not torch.is_grad_enabled() and self._cached_no_grad_rotation is not None:
            return self._cached_no_grad_rotation
        return special_orthogonal_matrix(self.rotation_parameter)

    def __getstate__(self) -> dict[str, object]:
        """Return module state with no sampling-scope tensor in a copied head.

        Returns:
            Standard nn.Module serialization/deepcopy state with the transient
            rotation cache cleared, even when copied during an active scope.
        """
        state: dict[str, object] = super().__getstate__()
        state["_cached_no_grad_rotation"] = None
        return state

    def raw_parameters(
        self,
        y: torch.Tensor,
        time: torch.Tensor,
        global_cond: torch.Tensor,
        *,
        transformer_decoder: nn.TransformerDecoder | None = None,
    ) -> torch.Tensor:
        """Predict raw scalar-map parameters from rotated scalar inputs.

        Args:
            y: Rotated action coordinates with shape ``(B,d)``. Each output
                depends only on earlier coordinates.
            time: Flow times with shape ``(B,)`` and the same floating dtype and
                device as ``y``.
            global_cond: Flattened observation condition with shape
                ``(B,Dc)``; it is reshaped row-major to ``(B,To,Dc/To)``.
            transformer_decoder: Optional backbone-owned shared decoder. It is
                required when this head was constructed without a private one.

        Returns:
            Raw scalar-map parameters with leading shape ``(B,d)`` and the
            same dtype/device as ``y``.
        """

        if y.ndim != 2 or y.shape[1] != self.dimension:
            raise ValueError(
                f"rotated action coordinates must have shape (B,{self.dimension}), got {tuple(y.shape)}."
            )
        batch_size = y.shape[0]
        if time.ndim != 1 or time.shape[0] != batch_size:
            raise ValueError(f"time must have shape ({batch_size},), got {tuple(time.shape)}.")
        if global_cond.ndim != 2 or global_cond.shape[0] != batch_size:
            raise ValueError(
                f"global_cond must have shape ({batch_size},Dc), got {tuple(global_cond.shape)}."
            )
        expected_width = self.observation_horizon * self.condition_dim
        if global_cond.shape[1] != expected_width:
            raise ValueError(
                f"global_cond must have width {expected_width}, got {global_cond.shape[1]}."
            )

        time_embedding = _sinusoidal_time_embedding(time, self.d_model)
        time_token = time_embedding.unsqueeze(1)
        observation = global_cond.reshape(batch_size, self.observation_horizon, self.condition_dim)
        observation_tokens = self.observation_projection(observation)
        memory = torch.cat((time_token, observation_tokens), dim=1)
        memory = memory + self.memory_position.to(device=memory.device, dtype=memory.dtype).unsqueeze(0)
        memory = self.condition_mlp(memory)

        action_tokens = torch.cat((torch.zeros_like(y[:, :1]), y[:, :-1]), dim=1)
        target = self.scalar_projection(action_tokens.unsqueeze(-1))
        target = target + self.action_position.to(device=target.device, dtype=target.dtype).unsqueeze(0)

        target_mask = self.target_attention_mask.to(device=target.device, dtype=target.dtype)
        decoder = self.decoder if transformer_decoder is None else transformer_decoder
        if decoder is None:
            raise RuntimeError("A head without a private decoder requires transformer_decoder.")
        hidden = decoder(
            target,
            memory,
            tgt_mask=target_mask,
            tgt_is_causal=True,
        )
        return self.output(self.final_norm(hidden))


class OrthogonalCausalTransformerActionBackbone(InvertibleActionMapBackbone):
    """One or more orthogonal scalar-causal Transformer local maps.

    The public generator flattens ``(B,Tp,Da)`` row-major to ``(B,d)``. Each
    head evaluates a shifted causal scalar map in its own learned
    ``SO(d)`` frame. ``velocity`` sums all strategy-owned generators on the
    same input; ``step`` composes their strategy-owned forward finite substeps
    and exact forward log determinants in order. ``inverse_step`` is available
    only when the selected scalar-map strategy implements an explicit
    finite-step inverse.
    """

    def __init__(
        self,
        action_dim: int,
        prediction_horizon: int,
        observation_horizon: int,
        global_cond_dim: int,
        *,
        num_orthogonal_heads: int = 4,
        d_model: int = 128,
        num_attention_heads: int = 4,
        num_layers: int = 8,
        ffn_dim: int = 512,
        dropout: float = 0.0,
        rotation_init_std: float = 0.05,
        freeze_orthogonal_frames: bool = False,
        output_init_std: float = 1.0e-3,
        head_step_scale: float = 1.0,
        dependency_mode: Literal["strict_causal"] = "strict_causal",
        share_transformer_decoder: bool = False,
        forward_execution: JTTForwardExecution = "standard",
        rotation_execution: RotationExecution = "independent",
        scalar_map: MonotoneScalarMap,
    ) -> None:
        """Construct an orthogonal causal Transformer with optional decoder sharing.

        Args:
            action_dim: Per-step action width ``Da``.
            prediction_horizon: Number of scalar action rows ``Tp``.
            observation_horizon: Number of flattened observation tokens ``To``.
            global_cond_dim: Flattened condition width ``Dc``.  Non-divisible
                widths are zero-padded internally for the final memory token.
            num_orthogonal_heads: Number of fully independent SO(d) heads.
            d_model: Pre-LN decoder embedding width.
            num_attention_heads: Self/cross-attention head count.
            num_layers: Decoder depth per orthogonal head.
            ffn_dim: Decoder feed-forward width.
            dropout: Must be exactly zero so repeated forward-map parameter
                evaluation is deterministic in training mode.
            rotation_init_std: Positive standard deviation for each head's
                unconstrained rotation parameter.
            freeze_orthogonal_frames: Freeze each initialized rotation parameter
                without changing its values, state-dict keys, or forward map.
                False keeps the existing learned-frame behavior.
            output_init_std: Positive standard deviation for each final raw
                scalar-map projection; it must remain nonzero for first-backward
                reach.
            head_step_scale: Positive non-parameter scale applied to the
                analytic generator and to every finite local step. It does not
                change the number or shape of checkpoint parameters.
            dependency_mode: Saved dependency mode, fixed to strict_causal.
            share_transformer_decoder: Share only the Transformer decoder layer
                stack across orthogonal heads. Rotations, token and condition
                projections, positions, final norms, and scalar-map outputs remain
                independent. The default false preserves existing topology and
                checkpoint parameter keys.
            forward_execution: Optional fixed-shape rate-RQS finite-step
                executor: standard, eager, compile_step, compile_chain, or
                compile_step_cudagraphs. The last option additionally replays
                compiled steps/backward with CUDA Graphs. Finish pending
                backward work before starting a new native sampling iteration;
                it does not insert iteration markers between finite steps.
                The default retains ordinary execution. Accelerated modes keep
                the same parameters and inverse. Only compile_step_cudagraphs
                enables gradient CUDA Graphs; no-grad complete sampling remains
                separately controlled by the process.
            rotation_execution: Matrix-exponential execution for every forward,
                inverse, and sampling-cache path. ``independent`` preserves
                legacy per-head arithmetic. Experimental ``batched`` evaluates
                all heads together. ``cpu_batched_pinned`` computes that batch
                on CPU and freshly pins/copies it back while preserving AD.
                FP32 roundoff can differ; trained-weight inverse/density
                validation remains required before deployment.
            scalar_map: Stateless monotone spline strategy.
        Returns:
            ``None``; the constructor creates the registered neural modules
            while ``head_step_scale`` remains an ordinary float attribute.
        """

        super().__init__()
        _require_positive_int(action_dim, "action_dim")
        _require_positive_int(prediction_horizon, "prediction_horizon")
        _require_positive_int(observation_horizon, "observation_horizon")
        _require_positive_int(global_cond_dim, "global_cond_dim")
        _require_positive_int(num_orthogonal_heads, "num_orthogonal_heads")
        _require_positive_int(d_model, "d_model")
        _require_positive_int(num_attention_heads, "num_attention_heads")
        _require_positive_int(num_layers, "num_layers")
        _require_positive_int(ffn_dim, "ffn_dim")
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal time embedding, got {d_model}.")
        if d_model % num_attention_heads != 0:
            raise ValueError(
                f"d_model must be divisible by num_attention_heads, got {d_model} and {num_attention_heads}."
            )
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not math.isfinite(float(dropout)):
            raise ValueError(f"dropout must be the finite float 0.0, got {dropout!r}.")
        if float(dropout) != 0.0:
            raise ValueError(f"dropout must be exactly 0.0 for deterministic inverse, got {dropout!r}.")
        _require_positive_finite(rotation_init_std, "rotation_init_std")
        if not isinstance(freeze_orthogonal_frames, bool):
            raise ValueError("freeze_orthogonal_frames must be a boolean.")
        _require_positive_finite(output_init_std, "output_init_std")
        _require_positive_finite(head_step_scale, "head_step_scale")
        if dependency_mode != "strict_causal":
            raise ValueError("dependency_mode must be strict_causal.")
        if not isinstance(scalar_map, MonotoneScalarMap):
            raise ValueError(f"scalar_map must be a MonotoneScalarMap, got {type(scalar_map).__name__}.")
        if forward_execution not in {"standard", "eager", "compile_step", "compile_chain", "compile_step_cudagraphs"}:
            raise ValueError(
                "forward_execution must be standard, eager, compile_step, compile_chain, or compile_step_cudagraphs"
            )
        if rotation_execution not in {"independent", "batched", "cpu_batched_pinned"}:
            raise ValueError("rotation_execution must be independent, batched, or cpu_batched_pinned")
        if forward_execution != "standard" and type(scalar_map) is not StepParameterizedRationalQuadraticSplineScalarMap:
            raise ValueError("accelerated forward_execution requires rate-RQS.")
        if not isinstance(share_transformer_decoder, bool):
            raise ValueError(
                "share_transformer_decoder must be a boolean, "
                f"got {share_transformer_decoder!r}."
            )
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon
        self.observation_horizon = observation_horizon
        self.global_cond_dim = global_cond_dim
        self.condition_width = math.ceil(global_cond_dim / observation_horizon) * observation_horizon
        self.dimension = prediction_horizon * action_dim
        self.num_orthogonal_heads = num_orthogonal_heads
        self.d_model = d_model
        self.num_attention_heads = num_attention_heads
        self.num_layers = num_layers
        self.ffn_dim = ffn_dim
        self.dropout = float(dropout)
        self.rotation_init_std = float(rotation_init_std)
        self.freeze_orthogonal_frames = freeze_orthogonal_frames
        self.output_init_std = float(output_init_std)
        self.head_step_scale = float(head_step_scale)
        self.share_transformer_decoder = share_transformer_decoder
        self.forward_execution = forward_execution
        self.rotation_execution = rotation_execution
        self._chain_executor: CausalTransformerChainExecutor | None = None
        self.scalar_map = scalar_map
        condition_dim = self.condition_width // observation_horizon
        self.heads = nn.ModuleList(
            [
                self._build_head(condition_dim=condition_dim)
                for _ in range(num_orthogonal_heads)
            ]
        )
        self.shared_transformer_decoder: nn.TransformerDecoder | None = None
        for head in self.heads:
            head.rotation_parameter.requires_grad_(not freeze_orthogonal_frames)
        if share_transformer_decoder:
            self.shared_transformer_decoder = _build_transformer_decoder(
                d_model=d_model,
                num_attention_heads=num_attention_heads,
                num_layers=num_layers,
                ffn_dim=ffn_dim,
                dropout=float(dropout),
            )
            _initialize_transformer_modules(self.shared_transformer_decoder)

    def _build_head(self, *, condition_dim: int) -> _OrthogonalCausalTransformerHead:
        """Construct one registered head without changing map execution.

        Args:
            condition_dim: Padded observation width per memory token. Geometry,
                initialization and scalar-map settings are read from this actor.

        Returns:
            An independent Transformer head. A conditioner-specific subclass
            overrides this hook before any Transformer modules are constructed.
        """
        return _OrthogonalCausalTransformerHead(
            dimension=self.dimension, observation_horizon=self.observation_horizon,
            condition_dim=condition_dim, d_model=self.d_model,
            num_attention_heads=self.num_attention_heads, num_layers=self.num_layers,
            ffn_dim=self.ffn_dim, dropout=self.dropout,
            rotation_init_std=self.rotation_init_std, output_init_std=self.output_init_std,
            build_transformer_decoder=not self.share_transformer_decoder, scalar_map=self.scalar_map,
        )

    def __getstate__(self) -> dict[str, object]:
        """Return serialization/deepcopy state without transient compiled closures.

        Returns:
            Standard nn.Module state with the executor cache cleared. A copied
            actor recreates its executor against its own parameters on demand.
        """
        state: dict[str, object] = super().__getstate__()
        state["_chain_executor"] = None
        return state

    def _accelerated_executor(self, trajectory: torch.Tensor) -> CausalTransformerChainExecutor | None:
        """Return a lazily bound executor for a supported execution context.

        Args:
            trajectory: Floating ``(B,Tp,Da)`` input whose dtype selects support.

        Returns:
            Executor for float32/64 without autocast, or None for standard
            execution. Unsupported contexts preserve the original validation.
        """
        if self.forward_execution == "standard" or trajectory.dtype not in (torch.float32, torch.float64):
            return None
        if torch.is_autocast_enabled(trajectory.device.type):
            return None
        if self._chain_executor is None:
            self._chain_executor = CausalTransformerChainExecutor(self)
        return self._chain_executor

    def forward_uniform_chain(
        self, trajectory: torch.Tensor, condition: Condition, *, step_count: int, log_prob: torch.Tensor,
    ) -> InvertibleMapOutput | None:
        """Optionally compose uniform steps with call-local orthogonal frames.

        Args:
            trajectory: Floating starting chunk ``(B,Tp,Da)``.
            condition: Public batch-aligned global condition ``(B,Dc)``.
            step_count: Positive K, using local times i/K and widths 1/K.
            log_prob: Matching starting density ``(B,)``.

        Returns:
            Equivalent final map/density when accelerated execution is active,
            or None requesting the process's ordinary local-step loop.
        """
        executor = self._accelerated_executor(trajectory)
        if executor is None:
            return None
        return executor.forward_uniform_chain(trajectory, condition, step_count=step_count, log_prob=log_prob)

    def tensor_uniform_chain_executor(self, trajectory: torch.Tensor) -> TensorUniformChainExecutor | None:
        """Expose a pure chain for process-owned complete sampling compilation.

        Args:
            trajectory: Floating ``(B,Tp,Da)`` template selecting dtype/device.

        Returns:
            Transient executor for eager or compiled FP32/FP64 execution outside
            autocast, otherwise None. Native sampling always
            traces pure steps without nesting the training compiler. Gradient-
            bearing calls use the ordinary process and the executor's separately
            configured step or chain callable.
        """
        if self.forward_execution not in {"eager", "compile_step", "compile_chain", "compile_step_cudagraphs"}:
            return None
        return self._accelerated_executor(trajectory)

    def rotations(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Return head frames using the explicitly selected exponential mode.

        Returns:
            One ``(R,R.T)`` pair of floating ``(d,d)`` tensors per head in
            module order, with the parameters' dtype/device and autograd
            connections. A no-grad sampling scope reuses its unchanged frames;
            grad-enabled callers always construct fresh differentiable frames.
            This method retains no tensors beyond the existing sampling scope.
            ``independent`` preserves per-head construction; ``batched`` uses
            one stacked exponential with potentially different FP32 roundoff.
            ``cpu_batched_pinned`` includes current parameters' D2H, CPU batched
            exponential, fresh pinning and asynchronous H2D. Transfers retain
            autograd and parameter dtype.
        """
        if not torch.is_grad_enabled():
            cached = tuple(head._cached_no_grad_rotation for head in self.heads)
            if all(value is not None for value in cached):
                return tuple(value for value in cached if value is not None)
        if self.rotation_execution == "independent":
            return tuple(head.rotation() for head in self.heads)
        parameters = torch.stack([head.rotation_parameter for head in self.heads])
        if self.rotation_execution == "cpu_batched_pinned":
            cpu_frames, _ = special_orthogonal_matrices(parameters.to(device="cpu"))
            matrices = (
                cpu_frames.pin_memory().to(device=parameters.device, non_blocking=True)
                if parameters.is_cuda else cpu_frames.to(device=parameters.device)
            )
            return tuple(zip(matrices.unbind(0), matrices.transpose(-2, -1).unbind(0), strict=True))
        matrices, transposes = special_orthogonal_matrices(parameters)
        return tuple(zip(matrices.unbind(0), transposes.unbind(0), strict=True))

    @contextmanager
    def no_grad_sampling_cache(self) -> Iterator[None]:
        """Cache unchanged head frames during one no-grad sample.

        Returns:
            A context manager that constructs frames with ``rotation_execution``
            and reuses them over all finite steps. It restores an outer scope on
            exceptional exit. Parameters must remain unchanged in the scope;
            no cache persists between separate samples or optimizer updates.

        Raises:
            RuntimeError: If entered while autograd is enabled. Gradient-bearing
                callers instead use fresh differentiable frames.
        """

        if torch.is_grad_enabled():
            raise RuntimeError("no_grad_sampling_cache requires disabled autograd.")
        previous = [head._cached_no_grad_rotation for head in self.heads]
        try:
            for head, rotation in zip(self.heads, self.rotations(), strict=True):
                head._cached_no_grad_rotation = rotation
            yield
        finally:
            for head, value in zip(self.heads, previous, strict=True):
                head._cached_no_grad_rotation = value

    def _padded_condition(self, condition: Condition) -> Condition:
        """Pad a non-divisible flattened condition for token reshaping.

        Args:
            condition: Backbone condition whose ``global_cond`` has the public
                width configured at construction time.

        Returns:
            A condition with the same fields and a zero-padded global tensor
            only when the configured width is not divisible by ``To``.

        Raises:
            ValueError: If the condition is missing ``global_cond`` or has a
                width other than the configured public width.
        """

        global_cond = condition.global_cond
        if global_cond is None:
            raise ValueError("orthogonal causal Transformer requires condition.global_cond.")
        if global_cond.ndim != 2 or global_cond.shape[1] != self.global_cond_dim:
            raise ValueError(
                "condition.global_cond must have public width "
                f"{self.global_cond_dim}, got {tuple(global_cond.shape)}."
            )
        padding = self.condition_width - self.global_cond_dim
        if padding == 0:
            return condition
        return Condition(
            global_cond=torch.cat(
                (global_cond, torch.zeros((global_cond.shape[0], padding), device=global_cond.device, dtype=global_cond.dtype)),
                dim=1,
            ),
            sequence_cond=condition.sequence_cond,
            tokens=condition.tokens,
            masks=condition.masks,
        )

    def velocity(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
    ) -> torch.Tensor:
        """Return the multi-head scalar-map generator."""

        inputs = _validate_invertible_action_map_inputs(
            trajectory,
            time,
            self._padded_condition(condition),
            action_dim=self.action_dim,
            prediction_horizon=self.prediction_horizon,
            global_cond_dim=self.condition_width,
        )
        flat = trajectory.reshape(trajectory.shape[0], self.dimension)
        velocity = torch.zeros_like(flat)
        for head, (matrix, matrix_transpose) in zip(self.heads, self.rotations(), strict=True):
            y = flat @ matrix_transpose
            raw_parameters = head.raw_parameters(
                y,
                inputs.time,
                inputs.global_cond,
                transformer_decoder=self.shared_transformer_decoder,
            )
            generator = self.scalar_map.generator(y, raw_parameters)
            _validate_scalar_map_tensor(generator, y, "scalar_map.generator")
            velocity = velocity + generator @ matrix
        if self.head_step_scale != 1.0:
            velocity = velocity * self.head_step_scale
        return velocity.reshape_as(trajectory)

    def step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Apply the sequential finite head maps and compute their log-determinants."""

        executor = self._accelerated_executor(trajectory)
        if executor is not None:
            return executor.step(trajectory, time, condition, step_size=step_size, log_prob=log_prob)
        inputs = _validate_invertible_action_map_inputs(
            trajectory,
            time,
            self._padded_condition(condition),
            action_dim=self.action_dim,
            prediction_horizon=self.prediction_horizon,
            global_cond_dim=self.condition_width,
            step_size=step_size,
            log_prob=log_prob,
        )
        assert inputs.step_size is not None
        assert inputs.log_prob is not None
        local_step = self._homotopy_fraction(inputs.step_size)
        if not local_step.requires_grad and float(local_step.detach().item()) == 0.0:
            zero_log_det = torch.zeros_like(inputs.log_prob)
            return InvertibleMapOutput(trajectory, inputs.log_prob, zero_log_det)
        flat = trajectory.reshape(trajectory.shape[0], self.dimension)
        applied_log_det = torch.zeros_like(inputs.log_prob)
        for head, (matrix, matrix_transpose) in zip(self.heads, self.rotations(), strict=True):
            y = flat @ matrix_transpose
            raw_parameters = head.raw_parameters(
                y,
                inputs.time,
                inputs.global_cond,
                transformer_decoder=self.shared_transformer_decoder,
            )
            mapped = self.scalar_map.forward_step(y, raw_parameters, local_step)
            _validate_scalar_map_output(mapped.values, mapped.log_derivative, y, "scalar_map.forward_step")
            flat = mapped.values @ matrix
            applied_log_det = applied_log_det + mapped.log_derivative.sum(dim=1)
        output_log_prob = inputs.log_prob - applied_log_det
        return InvertibleMapOutput(flat.reshape_as(trajectory), output_log_prob, applied_log_det)

    def inverse_step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Invert head maps with scoped first-order implicit differentiation.

        Args:
            trajectory: Floating ``(B,Tp,Da)`` trajectory to invert.
            time: Floating ``(B,)`` flow times.
            condition: Batch-aligned canonical observation condition.
            step_size: Scalar local step fraction.
            log_prob: Floating ``(B,)`` input trajectory log density.

        Returns:
            Inverse trajectory and exact density/log determinant with input
            dtype and shapes. Opted-in private deterministic scalar heads use
            implicit first-order VJPs in float32/64. Other cases retain checkpoint AD;
            no-grad inference retains the direct numeric path.
        """

        if not self.scalar_map.supports_step_inverse:
            raise NotImplementedError(
                f"{type(self.scalar_map).__name__} defines a macroscopically invertible finite step, "
                "but does not implement its explicit inverse."
            )
        inputs = _validate_invertible_action_map_inputs(
            trajectory,
            time,
            self._padded_condition(condition),
            action_dim=self.action_dim,
            prediction_horizon=self.prediction_horizon,
            global_cond_dim=self.condition_width,
            step_size=step_size,
            log_prob=log_prob,
        )
        assert inputs.step_size is not None
        assert inputs.log_prob is not None
        local_step = self._homotopy_fraction(inputs.step_size)
        if float(local_step.detach().item()) == 0.0:
            zero_log_det = torch.zeros_like(inputs.log_prob)
            return InvertibleMapOutput(trajectory, inputs.log_prob, zero_log_det)
        flat = trajectory.reshape(trajectory.shape[0], self.dimension)
        applied_log_det = torch.zeros_like(inputs.log_prob)
        for head, (matrix, matrix_transpose) in reversed(tuple(zip(self.heads, self.rotations(), strict=True))):
            if self._uses_implicit_inverse(flat):
                core = CausalInverseCore(
                    inverse=partial(self._inverse_scalar_core, head),
                    raw_parameters=head.raw_parameters, scalar_map=self.scalar_map,
                )
                parameters = tuple(value for name, value in head.named_parameters()
                                   if name != "rotation_parameter" and value.requires_grad)
                recovered, applied_log_det = implicit_causal_inverse(
                    core, flat @ matrix_transpose, inputs.time, inputs.global_cond,
                    local_step, applied_log_det, parameters,
                )
                flat = recovered @ matrix
            elif torch.is_grad_enabled():
                flat, applied_log_det = checkpoint(
                    self._inverse_head, head, flat, inputs.time,
                    inputs.global_cond, local_step, applied_log_det, matrix, matrix_transpose,
                    use_reentrant=False,
                )
            else:
                flat, applied_log_det = self._inverse_head(
                    head, flat, inputs.time, inputs.global_cond, local_step, applied_log_det,
                    matrix, matrix_transpose,
                )
        output_log_prob = inputs.log_prob - applied_log_det
        return InvertibleMapOutput(flat.reshape_as(trajectory), output_log_prob, applied_log_det)

    def _uses_implicit_inverse(self, trajectory: torch.Tensor) -> bool:
        """Select the supported first-order inverse implementation.

        Args:
            trajectory: Floating coordinates carrying the inverse dtype/device.

        Returns:
            True only for opted-in grad-enabled private-head scalar maps in float32/64 on
            CPU/CUDA without autocast. Shared decoders, other scalar maps,
            dtypes/devices, autocast and no-grad retain the existing paths. The
            constructor already rejects nonzero conditioner dropout.
        """

        return (
            torch.is_grad_enabled() and self.shared_transformer_decoder is None
            and self.scalar_map.supports_implicit_inverse
            and trajectory.dtype in (torch.float32, torch.float64)
            and trajectory.device.type in ("cpu", "cuda")
            and not torch.is_autocast_enabled(trajectory.device.type)
        )

    def _inverse_head(
        self,
        head: _OrthogonalCausalTransformerHead,
        flat: torch.Tensor,
        time: torch.Tensor,
        global_cond: torch.Tensor,
        local_step: torch.Tensor,
        log_det: torch.Tensor,
        matrix: torch.Tensor,
        matrix_transpose: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Invert one head while retaining its exact causal arithmetic.

        Args:
            head: Head owning rotation and scalar conditioner parameters.
            flat: Floating ``(B,Tp*Da)`` head output coordinates.
            time: Floating ``(B,)`` flow times.
            global_cond: Floating ``(B,condition_width)`` encoded observations.
            local_step: Rank-zero floating local map fraction.
            log_det: Floating ``(B,)`` accumulated inverse log determinant.
            matrix: Differentiable floating ``(d,d)`` frame for this head.
            matrix_transpose: Matching ``(d,d)`` transposed frame, supplied as
                an explicit checkpoint input to preserve the batched AD graph.

        Returns:
            Recovered ``(B,Tp*Da)`` coordinates and ``(B,)`` cumulative inverse log
            determinant, both with the input dtype/device.
        """

        z = flat @ matrix_transpose
        recovered, log_det = self._inverse_scalar_core(head, z, time, global_cond, local_step, log_det)
        return recovered @ matrix, log_det

    def _inverse_scalar_core(
        self, head: _OrthogonalCausalTransformerHead, z: torch.Tensor,
        time: torch.Tensor, global_cond: torch.Tensor, local_step: torch.Tensor,
        log_det: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the one shared sequential inverse used by forward and AD replay.

        Args:
            head: Causal conditioner head; may use the shared decoder.
            z: Floating rotated outputs ``(B,Tp*Da)``.
            time: Matching floating flow times ``(B,)``.
            global_cond: Matching floating conditions ``(B,condition_width)``.
            local_step: Matching rank-zero floating map fraction.
            log_det: Matching cumulative inverse log determinant ``(B,)``.

        Returns:
            Recovered coordinates ``(B,Tp*Da)`` and cumulative log determinant
            ``(B,)``, preserving the original per-coordinate addition order.
        """

        recovered: list[torch.Tensor] = []
        for index in range(self.dimension):
            prefix = torch.cat(recovered, dim=1) if recovered else z[:, :0]
            future = torch.zeros((z.shape[0], self.dimension - index), dtype=z.dtype, device=z.device)
            partial_y = torch.cat((prefix, future), dim=1)
            raw_parameters = head.raw_parameters(
                partial_y, time, global_cond,
                transformer_decoder=self.shared_transformer_decoder,
            )
            inverse = self.scalar_map.inverse_step(z[:, index], raw_parameters[:, index], local_step)
            _validate_scalar_map_output(inverse.values, inverse.log_derivative, z[:, index], "scalar_map.inverse_step")
            recovered.append(inverse.values.unsqueeze(1))
            log_det = log_det + inverse.log_derivative
        return torch.cat(recovered, dim=1), log_det

    def _homotopy_fraction(self, step_size: torch.Tensor) -> torch.Tensor:
        """Scale one validated step size and enforce the monotone interval.

        Args:
            step_size: Rank-zero floating tensor in ``[0,1]`` with the input
                trajectory's dtype and device.

        Returns:
            ``step_size * head_step_scale`` as the rank-zero local step tensor
            preserving input dtype/device and autograd relationship. Both
            legacy homotopy and direct step-parameterized strategies receive
            this value through the common scalar-map capability.

        Raises:
            ValueError: If the scaled finite homotopy fraction is outside the
                allowed closed interval ``[0,1]``.
        """

        fraction = step_size * self.head_step_scale
        numeric_step_size = float(step_size.detach().item())
        numeric_fraction = float(fraction.detach().item())
        if not math.isfinite(numeric_fraction) or not 0.0 <= numeric_fraction <= 1.0:
            raise ValueError(
                "finite homotopy fraction must be in [0,1]; "
                f"head_step_scale={self.head_step_scale}, step_size={numeric_step_size}, "
                f"homotopy_fraction={numeric_fraction}, allowed interval=[0,1]."
            )
        return fraction

def _sinusoidal_time_embedding(time: torch.Tensor, d_model: int) -> torch.Tensor:
    """Return a device-local continuous sinusoidal time embedding.

    Args:
        time: One-dimensional flow times with shape ``(B,)``.
        d_model: Requested embedding width; it must be even.

    Returns:
        A tensor with shape ``(B,d_model)`` on the same device and with the
        same floating dtype as ``time``.
    """

    if time.ndim != 1:
        raise ValueError(f"time must be rank 1 for sinusoidal embedding, got {tuple(time.shape)}.")
    half = d_model // 2
    indices = torch.arange(half, device=time.device, dtype=time.dtype)
    frequencies = torch.exp(-math.log(10000.0) * indices / float(half))
    angles = time.unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)


def _require_positive_int(value: int, name: str) -> None:
    """Require one strictly positive integer constructor value.

    Args:
        value: Candidate constructor value.
        name: Parameter name used in the validation error.

    Returns:
        ``None`` when ``value`` is valid.
    """

    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _require_positive_finite(value: float, name: str) -> None:
    """Require one strictly positive finite numeric constructor value.

    Args:
        value: Candidate constructor value.
        name: Parameter name used in the validation error.

    Returns:
        ``None`` when ``value`` is valid.
    """

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or numeric_value <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")


def _validate_scalar_map_tensor(
    value: torch.Tensor,
    reference: torch.Tensor,
    name: str,
) -> None:
    """Validate one strategy tensor against a scalar action tensor.

    Args:
        value: Strategy-produced tensor expected to have ``reference.shape``.
        reference: Floating scalar tensor defining expected shape, dtype, and
            device.
        name: Contract field name used in validation errors.

    Returns:
        ``None`` after shape, dtype, device, and finite-value validation.

    Raises:
        ValueError: If the strategy output violates the scalar-map contract.
    """

    if value.shape != reference.shape:
        raise ValueError(f"{name} must have shape {tuple(reference.shape)}, got {tuple(value.shape)}.")
    if value.dtype != reference.dtype:
        raise ValueError(f"{name} dtype must match trajectory: expected {reference.dtype}, got {value.dtype}.")
    if value.device != reference.device:
        raise ValueError(f"{name} device must match trajectory: expected {reference.device}, got {value.device}.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must use a floating dtype, got {value.dtype}.")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _validate_scalar_map_output(
    values: torch.Tensor,
    log_derivative: torch.Tensor,
    reference: torch.Tensor,
    name: str,
) -> None:
    """Validate both tensors returned by a scalar-map finite step.

    Args:
        values: Strategy-produced transformed or recovered scalar values.
        log_derivative: Strategy-produced elementwise log derivative tensor.
        reference: Scalar action tensor defining expected shape, dtype, and
            device.
        name: Contract field prefix used in validation errors.

    Returns:
        ``None`` after validating both strategy outputs.
    """

    _validate_scalar_map_tensor(values, reference, f"{name}.values")
    _validate_scalar_map_tensor(log_derivative, reference, f"{name}.log_derivative")


__all__ = ["OrthogonalCausalTransformerActionBackbone"]
