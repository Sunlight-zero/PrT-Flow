"""Generic model component factories driven by ModelSpec."""

from __future__ import annotations

from dp_modified.backbones.base import ActionBackbone
from dp_modified.backbones.orthogonal_causal_transformer import OrthogonalCausalTransformerActionBackbone
from dp_modified.backbones.scalar_maps import (
    MonotoneScalarMap,
    RationalQuadraticSplineScalarMap,
    StepParameterizedRationalQuadraticSplineScalarMap,
)
from dp_modified.backbones.sac_flow_factory import SACFlowBackboneSpec, build_sac_flow_backbone
from dp_modified.core.horizon import Horizon
from dp_modified.core.specs import ModelSpec
from dp_modified.encoders.base import ObservationEncoder
from dp_modified.encoders.fake import FlattenObsEncoder
from dp_modified.experiment.component_options import (
    BackboneOptions,
    EncoderOptions,
    FlattenEncoderOptions,
    OrthogonalCausalTransformerBackboneOptions,
    ProcessOptions,
    RateRationalQuadraticSplineScalarMapOptions,
    RationalQuadraticSplineScalarMapOptions,
    SACFlowBackboneOptions,
)
from dp_modified.processes.base import GenerativeProcess
from dp_modified.processes.invertible_flow_matching import InvertibleFlowMatchingConfig, InvertibleFlowMatchingProcess
from dp_modified.processes.flow_matching import FlowMatchingConfig, FlowMatchingProcess
from dp_modified.processes.sac_flow_matching import SACFlowMatchingConfig, SACFlowMatchingProcess


def build_encoder(
    options: EncoderOptions,
    *,
    model_spec: ModelSpec,
    horizon: Horizon,
) -> tuple[ObservationEncoder, int]:
    """Build an observation encoder and its flattened condition width.

    Args:
        options: One parsed encoder-options variant.
        model_spec: Task-owned observation fields and action dimension.
        horizon: Observation, prediction, and execution horizons.

    Returns:
        The encoder and width of its flattened global condition.
    """

    if isinstance(options, FlattenEncoderOptions):
        keys = list(model_spec.observation.fields if options.keys is None else options.keys)
        unknown = set(keys) - set(model_spec.observation.fields)
        if unknown:
            raise ValueError(f"Encoder keys are absent from ModelSpec: {sorted(unknown)}")
        per_step_dim = sum(_shape_size(model_spec.observation.fields[key].shape) for key in keys)
        return FlattenObsEncoder(keys=keys), horizon.obs_steps * per_step_dim
    raise AssertionError("unreachable encoder option variant")


def build_backbone(
    options: BackboneOptions,
    *,
    action_dim: int,
    global_cond_dim: int,
    horizon: Horizon | None = None,
) -> ActionBackbone:
    """Build an action backbone without task-specific knowledge.

    Args:
        options: One parsed backbone-options variant. Chunk actors read
            ``prediction_horizon`` from ``horizon.pred_steps`` unless the
            option contains an explicit value.
        action_dim: Per-step action width ``D_a``.
        global_cond_dim: Width of ``Condition.global_cond``.
        horizon: Shared horizon used by flattened chunk actors.

    Returns:
        An ``ActionBackbone`` whose output preserves trajectory shape.
    """

    if isinstance(options, OrthogonalCausalTransformerBackboneOptions):
        prediction_horizon = (
            horizon.pred_steps
            if options.prediction_horizon is None and horizon is not None
            else options.prediction_horizon
        )
        if prediction_horizon is None or prediction_horizon <= 0:
            raise ValueError("Chunk backbones require a positive prediction_horizon or shared horizon.")
        if horizon is None:
            raise ValueError("orthogonal_causal_transformer requires a shared horizon with obs_steps.")
        if prediction_horizon != horizon.pred_steps:
            raise ValueError(
                "orthogonal_causal_transformer prediction_horizon must match shared "
                f"horizon.pred_steps ({prediction_horizon} != {horizon.pred_steps})."
            )
        return OrthogonalCausalTransformerActionBackbone(
            action_dim=action_dim,
            prediction_horizon=prediction_horizon,
            observation_horizon=horizon.obs_steps,
            global_cond_dim=global_cond_dim,
            num_orthogonal_heads=options.num_orthogonal_heads,
            d_model=options.d_model,
            num_attention_heads=options.num_attention_heads,
            num_layers=options.num_layers,
            ffn_dim=options.ffn_dim,
            dropout=options.dropout,
            rotation_init_std=options.rotation_init_std,
            output_init_std=options.output_init_std,
            freeze_orthogonal_frames=options.freeze_orthogonal_frames,
            head_step_scale=options.head_step_scale,
            dependency_mode=options.dependency_mode,
            share_transformer_decoder=options.share_transformer_decoder,
            forward_execution=options.forward_execution,
            rotation_execution=options.rotation_execution,
            scalar_map=_build_scalar_map(options),
        )
    if isinstance(options, SACFlowBackboneOptions):
        prediction_horizon = (
            horizon.pred_steps
            if options.prediction_horizon is None and horizon is not None
            else options.prediction_horizon
        )
        if prediction_horizon is None:
            prediction_horizon = 0
        if prediction_horizon <= 0:
            raise ValueError("Chunk backbones require a positive prediction_horizon or shared horizon.")
        return build_sac_flow_backbone(
            SACFlowBackboneSpec(
                actor_type=options.actor_type,
                action_dim=action_dim,
                prediction_horizon=prediction_horizon,
                global_cond_dim=global_cond_dim,
                candidate_hidden_dims=options.candidate_hidden_dims,
                gate_hidden_dim=options.gate_hidden_dim,
                candidate_activation=options.candidate_activation,
                gate_activation=options.gate_activation,
                gate_bias_init=options.gate_bias_init,
                initialization=options.initialization,
                gelu_approximate=options.gelu_approximate,
                d_model=options.d_model,
                num_heads=options.num_heads,
                num_layers=options.num_layers,
                ffn_multiplier=options.ffn_multiplier,
                stochastic=options.stochastic,
            )
        )
    raise AssertionError("unreachable backbone option variant")


def _build_scalar_map(
    options: OrthogonalCausalTransformerBackboneOptions,
) -> MonotoneScalarMap:
    """Build the stateless scalar-map strategy selected by typed options.

    Args:
        options: Transformer backbone options containing one
            nested scalar-map option variant.

    Returns:
        An RQS or bounded-rate RQS strategy with no registered
        parameters.
    """

    scalar_options = options.scalar_map
    if isinstance(scalar_options, RationalQuadraticSplineScalarMapOptions):
        return RationalQuadraticSplineScalarMap(
            endpoint_derivatives=scalar_options.endpoint_derivatives,
            bins=scalar_options.bins,
            tail_bound=scalar_options.tail_bound,
            min_bin_width=scalar_options.min_bin_width,
            min_bin_height=scalar_options.min_bin_height,
            min_derivative=scalar_options.min_derivative,
            max_log_derivative=scalar_options.max_log_derivative,
        )
    if isinstance(scalar_options, RateRationalQuadraticSplineScalarMapOptions):
        return StepParameterizedRationalQuadraticSplineScalarMap(
            endpoint_derivatives=scalar_options.endpoint_derivatives,
            bins=scalar_options.bins,
            tail_bound=scalar_options.tail_bound,
            min_bin_width=scalar_options.min_bin_width,
            min_bin_height=scalar_options.min_bin_height,
            min_derivative=scalar_options.min_derivative,
            max_log_derivative=scalar_options.max_log_derivative,
            rate_bound=scalar_options.rate_bound,
        )
    raise AssertionError("unreachable scalar-map option variant")


def build_process(options: ProcessOptions) -> GenerativeProcess:
    """Build a generative process independently of task and backbone type.

    Args:
        options: One parsed process-options variant. SAC-Flow variants keep
            Euler/noise behavior inside their named process config and never
            inspect a concrete backbone class.

    Returns:
        A ``GenerativeProcess`` with standard loss/sample contracts.
    """

    if isinstance(options, FlowMatchingConfig):
        return FlowMatchingProcess(options)
    if isinstance(options, InvertibleFlowMatchingConfig):
        return InvertibleFlowMatchingProcess(options)
    if isinstance(options, SACFlowMatchingConfig):
        return SACFlowMatchingProcess(options)
    raise AssertionError("unreachable process option variant")


def _shape_size(shape: tuple[int, ...]) -> int:
    """Return the flattened product of one feature shape tuple."""

    size = 1
    for value in shape:
        size *= value
    return size
