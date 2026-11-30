"""Named component options and parsers for raw model configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Literal, cast

from dp_modified.processes.action_base import (
    ActionBaseConfig,
    StandardNormalActionBaseConfig,
)
from dp_modified.processes.action_terminal_map import (
    ActionTerminalMapConfig,
    IdentityActionTerminalMapConfig,
    TanhActionTerminalMapConfig,
)
from dp_modified.processes.invertible_flow_matching import InvertibleFlowMatchingConfig
from dp_modified.processes.flow_matching import FlowMatchingConfig
from dp_modified.processes.sac_flow_matching import SACFlowMatchingConfig


@dataclass(frozen=True)
class FlattenEncoderOptions:
    """Options for flattening selected observation fields."""

    keys: tuple[str, ...] | None = None


EncoderOptions = FlattenEncoderOptions


def _parse_endpoint_derivatives(value: object) -> Literal["learned", "unit"]:
    """Validate the explicit spline endpoint semantics.

    Args:
        value: Raw endpoint option, defaulting at callers to ``learned``.

    Returns:
        ``learned`` for historical 3K+1 raw outputs or ``unit`` for 3K-1
        outputs and constant endpoint slopes. Other values/types raise.
    """
    if value == "learned":
        return "learned"
    if value == "unit":
        return "unit"
    raise ValueError("scalar_map.endpoint_derivatives must be learned or unit.")


@dataclass(frozen=True)
class RationalQuadraticSplineScalarMapOptions:
    """Options for monotone RQS causal scalar maps."""

    bins: int = 16
    tail_bound: float = 8.0
    min_bin_width: float = 1.0e-3
    min_bin_height: float = 1.0e-3
    min_derivative: float = 1.0e-3
    max_log_derivative: float = 3.0
    endpoint_derivatives: Literal["learned", "unit"] = "learned"

    def __post_init__(self) -> None:
        """Validate spline geometry, derivative bounds and endpoint semantics.

        Returns:
            None after every immutable spline option satisfies its contract.
        """

        _require_positive_int_option(self.bins, "scalar_map.bins")
        _parse_endpoint_derivatives(self.endpoint_derivatives)
        if self.bins <= 1:
            raise ValueError(f"scalar_map.bins must be greater than one, got {self.bins!r}.")
        _require_positive_finite_option(self.tail_bound, "scalar_map.tail_bound")
        _require_positive_finite_option(self.min_bin_width, "scalar_map.min_bin_width")
        _require_positive_finite_option(self.min_bin_height, "scalar_map.min_bin_height")
        _require_positive_finite_option(self.min_derivative, "scalar_map.min_derivative")
        _require_positive_finite_option(self.max_log_derivative, "scalar_map.max_log_derivative")
        if self.bins * self.min_bin_width >= 2.0 * self.tail_bound:
            raise ValueError("scalar_map.min_bin_width is incompatible with bins and tail_bound.")
        if self.bins * self.min_bin_height >= 2.0 * self.tail_bound:
            raise ValueError("scalar_map.min_bin_height is incompatible with bins and tail_bound.")
        if self.min_derivative >= 1.0:
            raise ValueError("scalar_map.min_derivative must be less than one.")


@dataclass(frozen=True)
class RateRationalQuadraticSplineScalarMapOptions:
    """Options for the identity-centered step-parameterized RQS family."""

    bins: int = 16
    tail_bound: float = 8.0
    min_bin_width: float = 1.0e-3
    min_bin_height: float = 1.0e-3
    min_derivative: float = 1.0e-3
    max_log_derivative: float = 3.0
    rate_bound: float = 32.0
    endpoint_derivatives: Literal["learned", "unit"] = "learned"

    def __post_init__(self) -> None:
        """Validate spline geometry and the positive finite rate bound.

        Returns:
            ``None`` after all rate-RQS options satisfy the fixed schema.

        Raises:
            ValueError: If a spline geometry or rate-bound option is invalid.
        """

        _require_positive_int_option(self.bins, "scalar_map.bins")
        _parse_endpoint_derivatives(self.endpoint_derivatives)
        if self.bins <= 1:
            raise ValueError(f"scalar_map.bins must be greater than one, got {self.bins!r}.")
        _require_positive_finite_option(self.tail_bound, "scalar_map.tail_bound")
        _require_positive_finite_option(self.min_bin_width, "scalar_map.min_bin_width")
        _require_positive_finite_option(self.min_bin_height, "scalar_map.min_bin_height")
        _require_positive_finite_option(self.min_derivative, "scalar_map.min_derivative")
        _require_positive_finite_option(self.max_log_derivative, "scalar_map.max_log_derivative")
        _require_positive_finite_option(self.rate_bound, "scalar_map.rate_bound")
        if self.bins * self.min_bin_width >= 2.0 * self.tail_bound:
            raise ValueError("scalar_map.min_bin_width is incompatible with bins and tail_bound.")
        if self.bins * self.min_bin_height >= 2.0 * self.tail_bound:
            raise ValueError("scalar_map.min_bin_height is incompatible with bins and tail_bound.")
        if self.min_derivative >= 1.0:
            raise ValueError("scalar_map.min_derivative must be less than one.")


ScalarMapOptions = RationalQuadraticSplineScalarMapOptions | RateRationalQuadraticSplineScalarMapOptions


@dataclass(frozen=True)
class OrthogonalCausalTransformerBackboneOptions:
    """Options for independent scalar-causal Transformer flow heads."""

    scalar_map: ScalarMapOptions
    prediction_horizon: int | None = None
    dependency_mode: Literal["strict_causal"] = "strict_causal"
    share_transformer_decoder: bool = False
    forward_execution: Literal[
        "standard", "eager", "compile_step", "compile_chain", "compile_step_cudagraphs"
    ] = "standard"
    rotation_execution: Literal["independent", "batched", "cpu_batched_pinned"] = "independent"
    num_orthogonal_heads: int = 4
    d_model: int = 128
    num_attention_heads: int = 4
    num_layers: int = 8
    ffn_dim: int = 512
    dropout: float = 0.0
    rotation_init_std: float = 0.05
    freeze_orthogonal_frames: bool = False
    output_init_std: float = 1.0e-3
    head_step_scale: float = 1.0

    def __post_init__(self) -> None:
        """Reject invalid Transformer geometry and deterministic-flow values."""

        if self.prediction_horizon is not None:
            _require_positive_int_option(self.prediction_horizon, "prediction_horizon")
        if self.dependency_mode != "strict_causal":
            raise ValueError("backbone.dependency_mode must be strict_causal.")
        if not isinstance(self.share_transformer_decoder, bool):
            raise ValueError(
                "share_transformer_decoder must be a boolean, "
                f"got {self.share_transformer_decoder!r}."
            )
        if self.forward_execution not in {"standard", "eager", "compile_step", "compile_chain", "compile_step_cudagraphs"}:
            raise ValueError(
                "forward_execution must be standard, eager, compile_step, compile_chain, or compile_step_cudagraphs"
            )
        if self.rotation_execution not in {"independent", "batched", "cpu_batched_pinned"}:
            raise ValueError("rotation_execution must be independent, batched, or cpu_batched_pinned")
        if self.forward_execution != "standard" and not isinstance(self.scalar_map, RateRationalQuadraticSplineScalarMapOptions):
            raise ValueError("accelerated forward_execution requires rate-RQS.")
        _require_positive_int_option(self.num_orthogonal_heads, "num_orthogonal_heads")
        _require_positive_int_option(self.d_model, "d_model")
        _require_positive_int_option(self.num_attention_heads, "num_attention_heads")
        _require_positive_int_option(self.num_layers, "num_layers")
        _require_positive_int_option(self.ffn_dim, "ffn_dim")
        if self.d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal time embedding, got {self.d_model}.")
        if self.d_model % self.num_attention_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_attention_heads, "
                f"got {self.d_model} and {self.num_attention_heads}."
            )
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool):
            raise ValueError(f"dropout must be exactly 0.0, got {self.dropout!r}.")
        if not math.isfinite(float(self.dropout)) or float(self.dropout) != 0.0:
            raise ValueError(f"dropout must be exactly 0.0, got {self.dropout!r}.")
        _require_positive_finite_option(self.rotation_init_std, "rotation_init_std")
        if not isinstance(self.freeze_orthogonal_frames, bool):
            raise ValueError("freeze_orthogonal_frames must be a boolean.")
        _require_positive_finite_option(self.output_init_std, "output_init_std")
        _require_positive_finite_option(self.head_step_scale, "head_step_scale")


@dataclass(frozen=True)
class SACFlowBackboneOptions:
    """Flow-G/Flow-T options, including explicit chunked Flow-G numerics.

    ``initialization`` selects fresh Flow-G parameter distributions;
    ``gelu_approximate`` selects its candidate GELU formula during all execution.
    Defaults preserve existing checkpoints' construction and evaluation behavior.
    """

    actor_type: Literal["flow_g", "flow_t"]
    prediction_horizon: int | None = None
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


BackboneOptions = OrthogonalCausalTransformerBackboneOptions | SACFlowBackboneOptions


ProcessOptions = (
    FlowMatchingConfig
    | SACFlowMatchingConfig
    | InvertibleFlowMatchingConfig
)


def parse_encoder_options(config: Mapping[str, object]) -> EncoderOptions:
    """Parse one raw encoder section into a finite named option type.

    Args:
        config: Encoder YAML section with a ``type`` discriminator.

    Returns:
        One named encoder-options variant accepted by ``build_encoder``.
    """

    encoder_type = _string(config.get("type", "flatten"))
    if encoder_type in {"flatten", "fake"}:
        raw_keys = config.get("keys")
        return FlattenEncoderOptions(None if raw_keys is None else _string_tuple(raw_keys, "encoder.keys"))
    raise ValueError(f"Unknown encoder type {encoder_type!r}.")


def parse_backbone_options(config: Mapping[str, object]) -> BackboneOptions:
    """Parse one raw backbone section into a finite named option type.

    Args:
        config: Backbone YAML section with a ``type`` discriminator.

    Returns:
        One named backbone-options variant accepted by ``build_backbone``.
    """

    backbone_type = _string(config.get("type", "mlp"))
    if backbone_type == "orthogonal_causal_transformer":
        if config.get("spectral_path") is not None:
            raise ValueError("Unsupported Transformer spectral_path.")
        prediction_horizon = config.get("prediction_horizon")
        dependency_mode = _string(config.get("dependency_mode", "strict_causal"))
        scalar_map = _parse_scalar_map_options(config)
        return OrthogonalCausalTransformerBackboneOptions(
            prediction_horizon=None if prediction_horizon is None else _integer(prediction_horizon),
            dependency_mode=cast(Literal["strict_causal"], dependency_mode),
            share_transformer_decoder=_boolean(
                config.get("share_transformer_decoder", False),
                "backbone.share_transformer_decoder",
            ),
            forward_execution=cast(
                Literal["standard", "eager", "compile_step", "compile_chain", "compile_step_cudagraphs"],
                _string(config.get("forward_execution", "standard")),
            ),
            rotation_execution=cast(
                Literal["independent", "batched", "cpu_batched_pinned"],
                _string(config.get("rotation_execution", "independent")),
            ),
            num_orthogonal_heads=_integer(config.get("num_orthogonal_heads", 4)),
            d_model=_integer(config.get("d_model", 128)),
            num_attention_heads=_integer(config.get("num_attention_heads", 4)),
            num_layers=_integer(config.get("num_layers", 8)),
            ffn_dim=_integer(config.get("ffn_dim", 512)),
            dropout=_floating(config.get("dropout", 0.0)),
            rotation_init_std=_floating(config.get("rotation_init_std", 0.05)),
            freeze_orthogonal_frames=_boolean(
                config.get("freeze_orthogonal_frames", False),
                "backbone.freeze_orthogonal_frames",
            ),
            output_init_std=_floating(config.get("output_init_std", 1.0e-3)),
            head_step_scale=_positive_finite_field(
                config.get("head_step_scale", 1.0),
                "backbone.head_step_scale",
            ),
            scalar_map=scalar_map,
        )
    if backbone_type in {"flow_g", "flow_t"}:
        prediction_horizon = config.get("prediction_horizon")
        stochastic = _boolean(config.get("stochastic", False), "backbone.stochastic")
        if stochastic:
            shared_keys = {"type", "prediction_horizon", "stochastic"}
            variant_keys = (
                {"candidate_hidden_dims", "gate_hidden_dim", "candidate_activation", "gate_activation", "gate_bias_init"}
                if backbone_type == "flow_g" else {"d_model", "num_heads", "num_layers", "ffn_multiplier"}
            )
            unsupported = sorted(set(config) - shared_keys - variant_keys)
            if unsupported:
                raise ValueError(
                    f"stochastic {backbone_type} does not use backbone fields {unsupported}; "
                    "remove them instead of silently ignoring them."
                )
        gate_hidden_dim = _integer(config.get("gate_hidden_dim", 256))
        initialization = _string(config.get("initialization", "torch_default"))
        gelu_approximate = _string(config.get("gelu_approximate", "none"))
        if initialization not in {"torch_default", "author"}:
            raise ValueError("Flow-G initialization must be torch_default or author.")
        if gelu_approximate not in {"none", "tanh"}:
            raise ValueError("Flow-G gelu_approximate must be none or tanh.")
        if backbone_type != "flow_g" and (initialization != "torch_default" or gelu_approximate != "none"):
            raise ValueError("initialization and gelu_approximate overrides require the chunked Flow-G backbone.")
        return SACFlowBackboneOptions(
            actor_type=cast(Literal["flow_g", "flow_t"], backbone_type),
            prediction_horizon=None if prediction_horizon is None else _integer(prediction_horizon),
            candidate_hidden_dims=_integer_tuple(
                config.get("candidate_hidden_dims", [gate_hidden_dim] if stochastic else [512, 512, 512, 512]), "backbone.candidate_hidden_dims"
            ),
            gate_hidden_dim=gate_hidden_dim,
            candidate_activation=_string(config.get("candidate_activation", "silu" if stochastic else "gelu")),
            gate_activation=_string(config.get("gate_activation", "silu")),
            gate_bias_init=_floating(config.get("gate_bias_init", 5.0)),
            initialization=cast(Literal["torch_default", "author"], initialization),
            gelu_approximate=cast(Literal["none", "tanh"], gelu_approximate),
            d_model=_integer(config.get("d_model", 128)),
            num_heads=_integer(config.get("num_heads", 4)),
            num_layers=_integer(config.get("num_layers", 2)),
            ffn_multiplier=_integer(config.get("ffn_multiplier", 4)),
            stochastic=stochastic,
        )
    raise ValueError(f"Unknown backbone type {backbone_type!r}.")


def parse_process_options(config: Mapping[str, object]) -> ProcessOptions:
    """Parse one raw process section into a finite named option type.

    Args:
        config: Process YAML section with a ``type`` discriminator.

    Returns:
        One named process-options variant accepted by ``build_process``.
    """

    process_type = _string(config.get("type", "invertible_flow_matching"))
    if process_type != "invertible_flow_matching" and "terminal_map" in config:
        raise ValueError("process.terminal_map requires invertible_flow_matching.")
    if process_type == "flow_matching":
        return FlowMatchingConfig(
            num_inference_steps=_integer(config.get("num_inference_steps", 10)),
            time_epsilon=_floating(config.get("time_epsilon", 1.0e-4)),
        )
    if process_type == "invertible_flow_matching":
        if config.get("sampling_precision", "native") != "native":
            raise ValueError("process.sampling_precision must be native.")
        raw_sampling_execution = config.get("sampling_execution", "standard")
        if not isinstance(raw_sampling_execution, str) or raw_sampling_execution not in {"standard", "compile_native"}:
            raise ValueError("process.sampling_execution must be standard or compile_native.")
        raw_training_mode = config.get("training_mode", "analytic_velocity")
        if not isinstance(raw_training_mode, str) or raw_training_mode not in {"analytic_velocity", "finite_step"}:
            raise ValueError(
                "process.training_mode must be one of analytic_velocity or finite_step, "
                f"got {raw_training_mode!r}."
            )
        raw_finite_grid_prediction = config.get("finite_grid_prediction", "difference_quotient")
        if not isinstance(raw_finite_grid_prediction, str) or raw_finite_grid_prediction not in {
            "difference_quotient",
            "zero_step_generator",
        }:
            raise ValueError(
                "process.finite_grid_prediction must be one of difference_quotient or "
                f"zero_step_generator, got {raw_finite_grid_prediction!r}."
            )
        return InvertibleFlowMatchingConfig(
            sampling_execution=cast(Literal["standard", "compile_native"], raw_sampling_execution),
            sampling_cudagraphs=_boolean(config.get("sampling_cudagraphs", False), "process.sampling_cudagraphs"),
            num_inference_steps=_integer(config.get("num_inference_steps", 16)),
            training_mode=cast(Literal["analytic_velocity", "finite_step"], raw_training_mode),
            finite_grid_prediction=cast(
                Literal["difference_quotient", "zero_step_generator"],
                raw_finite_grid_prediction,
            ),
            base=_parse_action_base_config(config),
            terminal_map=_parse_action_terminal_map_config(config),
        )
    if process_type == "sac_flow_matching":
        output_transform = _string(config.get("output_transform", "tanh"))
        if output_transform not in {"clip", "tanh"}:
            raise ValueError(f"Unknown SAC-Flow output transform {output_transform!r}.")
        return SACFlowMatchingConfig(
            num_inference_steps=_integer(config.get("num_inference_steps", 4)),
            time_epsilon=_floating(config.get("time_epsilon", 0.0)),
            sampling_noise_std=_floating(config.get("sampling_noise_std", 0.0)),
            reuse_step_noise=bool(config.get("reuse_step_noise", False)),
            fixed_step_noise_seed=_integer(config.get("fixed_step_noise_seed", 42)),
            output_transform=cast(Literal["clip", "tanh"], output_transform),
        )
    raise ValueError(f"Unknown process type {process_type!r}.")


def _parse_action_base_config(config: Mapping[str, object]) -> ActionBaseConfig:
    """Parse the nested invertible-process action-base schema.

    Args:
        config: Complete raw ``model.process`` mapping.  ``base`` may be
            absent, in which case the standard-normal base is selected.

    Returns:
        A fixed typed standard-normal base configuration.

    Raises:
        ValueError: If ``process.base`` is not a mapping, names an unknown
            base, contains unknown fields, or has a non-numeric/invalid value.
    """

    raw_base = config.get("base")
    if raw_base is None:
        return StandardNormalActionBaseConfig()
    if not isinstance(raw_base, Mapping):
        raise ValueError("process.base must be a mapping when provided.")
    base = dict(raw_base)
    raw_type = base.get("type", "standard_normal")
    if not isinstance(raw_type, str):
        raise ValueError(f"process.base.type must be a string, got {raw_type!r}.")
    if raw_type == "standard_normal":
        unknown = sorted(set(base).difference({"type"}))
        if unknown:
            full_keys = ", ".join(f"process.base.{key}" for key in unknown)
            raise ValueError(f"Unknown fields for process.base: {full_keys}.")
        return StandardNormalActionBaseConfig()
    raise ValueError(
        "Unknown process.base.type "
        f"{raw_type!r}; expected standard_normal or temporal_spectral_gaussian."
    )


def _parse_action_terminal_map_config(config: Mapping[str, object]) -> ActionTerminalMapConfig:
    """Parse the nested exact terminal-map schema for invertible flow.

    Args:
        config: Complete raw ``model.process`` mapping. ``terminal_map`` may
            be absent, selecting the identity map.

    Returns:
        A typed identity or tanh terminal-map configuration.

    Raises:
        ValueError: If the nested value, discriminator, fields, or numeric
            parameters violate the finite terminal-map schema.
    """

    raw_terminal_map = config.get("terminal_map")
    if raw_terminal_map is None:
        return IdentityActionTerminalMapConfig()
    if not isinstance(raw_terminal_map, Mapping):
        raise ValueError("process.terminal_map must be a mapping when provided.")
    terminal_map = dict(raw_terminal_map)
    raw_type = terminal_map.get("type", "identity")
    if not isinstance(raw_type, str):
        raise ValueError(f"process.terminal_map.type must be a string, got {raw_type!r}.")
    if raw_type == "identity":
        _reject_unknown_fields(
            terminal_map,
            {"type"},
            "process.terminal_map[type=identity]",
        )
        return IdentityActionTerminalMapConfig()
    if raw_type == "tanh":
        _reject_unknown_fields(
            terminal_map,
            {"type", "training_epsilon"},
            "process.terminal_map[type=tanh]",
        )
        return TanhActionTerminalMapConfig(
            training_epsilon=_positive_finite_field(
                terminal_map.get("training_epsilon", 1.0e-6),
                "process.terminal_map.training_epsilon",
            )
        )
    raise ValueError(
        "Unknown process.terminal_map.type "
        f"{raw_type!r}; expected identity, tanh, temporal_spectral, "
        "temporal_spectral_tanh, identity_core_tanh, or "
        "temporal_spectral_identity_core_tanh."
    )


def _parse_scalar_map_options(config: Mapping[str, object]) -> ScalarMapOptions:
    """Parse the explicit nested spline strategy."""

    raw_scalar_map = config.get("scalar_map")
    if not isinstance(raw_scalar_map, Mapping):
        raise ValueError("backbone.scalar_map must be an explicit mapping.")
    if "s_max" in config:
        raise ValueError("backbone.s_max is unsupported.")
    scalar_map = dict(raw_scalar_map)
    scalar_type = _string(scalar_map.get("type"))
    if scalar_type == "rqs":
        _reject_unknown_fields(
            scalar_map,
            {
                "type",
                "bins",
                "tail_bound",
                "min_bin_width",
                "min_bin_height",
                "min_derivative",
                "max_log_derivative",
                "endpoint_derivatives",
            },
            "backbone.scalar_map[type=rqs]",
        )
        return RationalQuadraticSplineScalarMapOptions(
            endpoint_derivatives=_parse_endpoint_derivatives(scalar_map.get("endpoint_derivatives", "learned")),
            bins=_integer(scalar_map.get("bins", 16)),
            tail_bound=_floating(scalar_map.get("tail_bound", 8.0)),
            min_bin_width=_floating(scalar_map.get("min_bin_width", 1.0e-3)),
            min_bin_height=_floating(scalar_map.get("min_bin_height", 1.0e-3)),
            min_derivative=_floating(scalar_map.get("min_derivative", 1.0e-3)),
            max_log_derivative=_floating(scalar_map.get("max_log_derivative", 3.0)),
        )
    if scalar_type == "rate_rqs":
        _reject_unknown_fields(
            scalar_map,
            {
                "type",
                "bins",
                "tail_bound",
                "min_bin_width",
                "min_bin_height",
                "min_derivative",
                "max_log_derivative",
                "rate_bound",
                "endpoint_derivatives",
            },
            "backbone.scalar_map[type=rate_rqs]",
        )
        return RateRationalQuadraticSplineScalarMapOptions(
            endpoint_derivatives=_parse_endpoint_derivatives(scalar_map.get("endpoint_derivatives", "learned")),
            bins=_integer(scalar_map.get("bins", 16)),
            tail_bound=_floating(scalar_map.get("tail_bound", 8.0)),
            min_bin_width=_floating(scalar_map.get("min_bin_width", 1.0e-3)),
            min_bin_height=_floating(scalar_map.get("min_bin_height", 1.0e-3)),
            min_derivative=_floating(scalar_map.get("min_derivative", 1.0e-3)),
            max_log_derivative=_floating(scalar_map.get("max_log_derivative", 3.0)),
            rate_bound=_floating(scalar_map.get("rate_bound", 32.0)),
        )
    raise ValueError(f"Unknown scalar-map type {scalar_type!r}.")


def _reject_unknown_fields(config: Mapping[str, object], allowed: set[str], label: str) -> None:
    """Reject fields outside one fixed nested component schema."""

    unknown = sorted(set(config).difference(allowed))
    if unknown:
        raise ValueError(f"Unknown fields for {label}: {unknown}.")


def _integer(value: object) -> int:
    """Convert a scalar config value to int with the historical semantics."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"Expected an integer-compatible scalar, got {type(value).__name__}.")
    return int(value)


def _floating(value: object) -> float:
    """Convert a scalar config value to float with the historical semantics."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"Expected a float-compatible scalar, got {type(value).__name__}.")
    return float(value)


def _positive_finite_field(value: object, key: str) -> float:
    """Parse and validate one positive finite process-base scalar by full key.

    Args:
        value: Raw YAML scalar, accepted as a numeric value or numeric string.
        key: Complete configuration path used in errors and diagnostics.

    Returns:
        The validated value converted to a Python ``float``.

    Raises:
        ValueError: If ``value`` is not numeric, positive, and finite.
    """

    if isinstance(value, bool) or not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"{key} must be a numeric scalar, got {value!r}.")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{key} must be a numeric scalar, got {value!r}.") from error
    if not math.isfinite(numeric_value) or numeric_value <= 0.0:
        raise ValueError(f"{key} must be a positive finite number, got {value!r}.")
    return numeric_value


def _string(value: object) -> str:
    """Convert a scalar config value to its string representation."""

    return str(value)


def _integer_tuple(value: object, label: str) -> tuple[int, ...]:
    """Parse an integer sequence from a component option."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence.")
    return tuple(_integer(item) for item in value)


def _floating_tuple(value: object, label: str) -> tuple[float, ...]:
    """Parse a finite floating sequence from a component option."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence.")
    parsed = tuple(_floating(item) for item in value)
    if any(not math.isfinite(item) for item in parsed):
        raise ValueError(f"{label} must contain finite values.")
    return parsed


def _string_tuple(value: object, label: str) -> tuple[str, ...]:
    """Parse a string sequence from a component option."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence.")
    return tuple(str(item) for item in value)


def _boolean(value: object, label: str) -> bool:
    """Parse one strict boolean component option."""

    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean, got {value!r}.")
    return value


def _require_positive_int_option(value: int, name: str) -> None:
    """Require a strictly positive integer option value."""

    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _require_positive_finite_option(value: float, name: str) -> None:
    """Require a strictly positive finite numeric option value.

    Args:
        value: Already parsed typed option value.
        name: Qualified option name used in validation errors.

    Returns:
        ``None`` when the value satisfies the contract.
    """

    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")


__all__ = [
    "BackboneOptions",
    "EncoderOptions",
    "FlattenEncoderOptions",
    "OrthogonalCausalTransformerBackboneOptions",
    "ProcessOptions",
    "RateRationalQuadraticSplineScalarMapOptions",
    "RationalQuadraticSplineScalarMapOptions",
    "SACFlowBackboneOptions",
    "ScalarMapOptions",
    "parse_backbone_options",
    "parse_encoder_options",
    "parse_process_options",
]
