"""Explicit inference interventions applied only after strict source loading."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal

from dp_modified.core.types import MetadataScalar
from dp_modified.policy.transfer import hash_tensor_mapping
from dp_modified.policy.protocols import EvaluationPolicy
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.processes.evaluation_sampling import VelocityEulerEvaluationProcess
from dp_modified.processes.invertible_flow_matching import InvertibleFlowMatchingProcess
from dp_modified.processes.sac_flow_matching import SACFlowMatchingProcess


@dataclass(frozen=True)
class EvaluationIntervention:
    """Explicit evaluation sampling choices; never part of saved policy identity."""

    sampler: Literal["saved", "velocity_euler"] = "saved"
    sampling_noise_std: float | None = None

    def __post_init__(self) -> None:
        """Validate finite choices and nonnegative sigma; return None."""
        if self.sampler not in {"saved", "velocity_euler"}:
            raise ValueError("evaluation sampler must be saved or velocity_euler.")
        if self.sampling_noise_std is not None and (
            isinstance(self.sampling_noise_std, bool)
            or not math.isfinite(self.sampling_noise_std) or self.sampling_noise_std < 0
        ):
            raise ValueError("evaluation sampling_noise_std must be finite and nonnegative.")
        if self.sampler != "saved" and self.sampling_noise_std is not None:
            raise ValueError("Euler and SAC-Flow sigma interventions cannot be combined.")

    @property
    def active(self) -> bool:
        """Return whether inference differs from the saved process."""
        return self.sampler != "saved" or self.sampling_noise_std is not None


def apply_evaluation_intervention(
    policy: EvaluationPolicy, intervention: EvaluationIntervention,
) -> dict[str, MetadataScalar]:
    """Replace only the parameter-free process of an already loaded policy.

    Args:
        policy: Independent inference policy whose original source identity and
            state have already passed strict loading. Training callers restore
            its original process after a scoped auxiliary evaluation.
        intervention: Explicit sampler or SAC-Flow step-noise standard deviation.
    Returns:
        Scalar provenance including the unchanged full tensor-state hash.
        The default returns an empty mapping and performs no copy or RNG draw.
    """
    if not intervention.active:
        return {}
    if not isinstance(policy, VisuomotorPolicy):
        raise ValueError("sampling interventions require a shared VisuomotorPolicy.")
    source = policy.process
    if source.state_dict():
        raise ValueError("sampling interventions require a parameter-free source process.")
    before = hash_tensor_mapping(policy.state_dict())
    metadata: dict[str, MetadataScalar] = {"sampler": intervention.sampler, "policy_sha256": before}
    if intervention.sampler == "velocity_euler":
        if not isinstance(source, InvertibleFlowMatchingProcess):
            raise ValueError("velocity_euler requires an invertible_flow_matching source process.")
        policy.process = VelocityEulerEvaluationProcess(source.local_config)
        metadata.update(sampler="velocity_euler", exact_density_claim=False)
    elif intervention.sampling_noise_std is not None:
        if not isinstance(source, SACFlowMatchingProcess):
            raise ValueError("sampling_noise_std intervention requires a sac_flow_matching source process.")
        if policy.backbone.has_learned_step_noise:
            raise ValueError("sigma intervention cannot override a learned step-noise scale.")
        policy.process = SACFlowMatchingProcess(replace(source.sac_config, sampling_noise_std=intervention.sampling_noise_std))
        metadata.update(sampling_noise_std_source=source.sac_config.sampling_noise_std,
                        sampling_noise_std=intervention.sampling_noise_std)
    if hash_tensor_mapping(policy.state_dict()) != before:
        policy.process = source
        raise RuntimeError("evaluation intervention changed policy tensor state.")
    return metadata


def parse_evaluation_sampling_modes(value: object) -> tuple[str, ...]:
    """Validate periodic IL sampling modes, keeping finite-map primary.

    Args: value: YAML list, or None for the unchanged single evaluation.
    Returns: Exactly finite_map, optionally followed by velocity_euler.
    """
    if value is None:
        return ("finite_map",)
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value) or tuple(value) not in {
        ("finite_map",), ("finite_map", "velocity_euler"),
    }:
        raise ValueError("evaluation.sampling_modes must be [finite_map] or [finite_map, velocity_euler].")
    return tuple(value)
