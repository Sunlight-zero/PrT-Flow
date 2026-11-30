"""Evaluation execution choices that preserve the saved policy identity."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Literal

from dp_modified.core.config import ConfigDict
from dp_modified.experiment.policy_config import PolicyBuildConfig, parse_policy_build_config


EvaluationExecution = Literal["saved", "eager"]


def validate_evaluation_execution(execution: str) -> EvaluationExecution:
    """Validate an evaluation execution choice without constructing a policy.

    Args:
        execution: ``saved`` preserves configured optimizations; ``eager``
            disables only the supported compilation and CUDA graph choices.
    Returns:
        The validated finite execution choice.
    """
    if execution not in {"saved", "eager"}:
        raise ValueError(f"evaluation execution must be saved or eager, got {execution!r}.")
    return "saved" if execution == "saved" else "eager"


def require_saved_evaluation_execution(execution: EvaluationExecution, *, algorithm: str) -> None:
    """Reject execution overrides for an algorithm that has not implemented them.

    Args:
        execution: Requested deployment execution choice.
        algorithm: Registered algorithm name used in the error message.
    Returns:
        None when the saved execution is requested; otherwise raises ValueError.
    """
    if validate_evaluation_execution(execution) != "saved":
        raise ValueError(f"{algorithm} evaluation does not support execution={execution!r}.")


def evaluation_policy_config(
    policy_config: PolicyBuildConfig, *, execution: EvaluationExecution = "saved",
) -> PolicyBuildConfig:
    """Copy a policy construction config with only execution optimizations disabled.

    Args:
        policy_config: Original validated horizon/model contract. It must still
            be used for checkpoint identity validation and strict state loading.
        execution: ``saved`` returns the original configuration. ``eager``
            disables supported backbone compilation and native sampler
            compilation/CUDA graphs, without adding absent configuration keys.
    Returns:
        A construction-only configuration preserving all shapes, weights,
        sampling mathematics, precision and rotation execution. This copy is
        never a replacement for the checkpoint's identity/hash configuration.
    """
    if validate_evaluation_execution(execution) == "saved":
        return policy_config
    backbone = deepcopy(dict(policy_config.backbone))
    process = deepcopy(dict(policy_config.process))
    forward = backbone.get("forward_execution")
    if forward is not None:
        if backbone.get("type") != "orthogonal_causal_transformer":
            raise ValueError("eager evaluation cannot override this backbone's forward_execution.")
        allowed = {"standard", "eager", "compile_step", "compile_chain", "compile_step_cudagraphs"}
        if forward not in allowed:
            raise ValueError(f"unsupported saved forward_execution: {forward!r}.")
        if forward not in {"standard", "eager"}:
            backbone["forward_execution"] = "eager"
    if "sampling_execution" in process or "sampling_cudagraphs" in process:
        if process.get("type") != "invertible_flow_matching":
            raise ValueError("eager evaluation cannot override this process's sampling execution.")
        if "sampling_execution" in process:
            if process["sampling_execution"] not in {"standard", "compile_native"}:
                raise ValueError(f"unsupported saved sampling_execution: {process['sampling_execution']!r}.")
            process["sampling_execution"] = "standard"
        if "sampling_cudagraphs" in process:
            if not isinstance(process["sampling_cudagraphs"], bool):
                raise ValueError("saved sampling_cudagraphs must be bool.")
            process["sampling_cudagraphs"] = False
    return replace(policy_config, backbone=backbone, process=process)


def evaluation_runtime_config(
    config: Mapping[str, object], execution: EvaluationExecution = "saved",
) -> ConfigDict:
    """Return a construction-config copy for standalone evaluation.

    Args:
        config: Original resolved configuration. Eager mode changes only
            generative-policy execution options. Gaussian SAC has no shared model.
            Validate checkpoint identity separately.
        execution: Requested evaluation execution choice.
    Returns:
        An independent mapping with only supported execution fields changed.
        Keep the original configuration for strict transfer-state hash checks.
    """
    result = deepcopy(dict(config))
    if validate_evaluation_execution(execution) == "saved":
        return result
    algorithm = config.get("algorithm")
    gaussian_sac = isinstance(algorithm, Mapping) and algorithm.get("type") == "reference_sac"
    original = parse_policy_build_config(config, required=not gaussian_sac)
    if original is None:
        return result
    runtime = evaluation_policy_config(original, execution=execution)
    raw_model = result["model"]
    assert isinstance(raw_model, Mapping)
    model = dict(raw_model)
    model["backbone"] = dict(runtime.backbone)
    model["process"] = dict(runtime.process)
    result["model"] = model
    return result
