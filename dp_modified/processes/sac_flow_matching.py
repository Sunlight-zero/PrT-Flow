"""SAC-Flow actor behavior for Flow Matching IL, without SAC/RL losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.tensor_checks import require_action_trajectory, require_same_shape
from dp_modified.core.types import Condition, LossOutput, SampleOutput
from dp_modified.processes.flow_matching import FlowMatchingConfig, FlowMatchingProcess


@dataclass(frozen=True)
class SACFlowMatchingConfig:
    """Training/sampling settings for one SAC-Flow IL actor variant."""

    num_inference_steps: int
    time_epsilon: float = 0.0
    sampling_noise_std: float = 0.0
    reuse_step_noise: bool = False
    fixed_step_noise_seed: int = 42
    output_transform: Literal["clip", "tanh"] = "tanh"


class SACFlowMatchingProcess(FlowMatchingProcess):
    """Reuse standard Flow Matching loss with configurable actor sampling."""

    def __init__(self, config: SACFlowMatchingConfig) -> None:
        """Validate and store SAC-Flow IL process settings.

        Args:
            config: Number of Euler steps, training time clamp, optional
                per-step Gaussian noise, noise reuse policy, and final action
                transform.

        Raises:
            ValueError: If a step count, noise scale, epsilon, or transform is
                outside the supported range.
        """

        _validate_config(config)
        super().__init__(
            FlowMatchingConfig(
                num_inference_steps=config.num_inference_steps,
                time_epsilon=config.time_epsilon,
            )
        )
        # Keep the public process config as the complete SAC-Flow config. The
        # inherited loss only reads the shared ``time_epsilon`` field.
        self.config = config  # type: ignore[assignment]
        self.sac_config = config

    def training_loss(
        self,
        backbone: ActionBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Compute the shared linear Flow Matching BC loss.

        Args:
            backbone: Any ``ActionBackbone``; no concrete actor type is
                inspected.
            clean_action: Float target trajectory ``(B,T_p,D_a)``.
            condition: Backbone condition, typically global ``(B,D_c)``.
            generator: Optional caller-owned RNG for Gaussian/time sampling.

        Returns:
            ``LossOutput`` with scalar MSE loss and finite process metrics. No
            critic, entropy, log-probability, or replay-buffer term exists in
            this IL process.
        """

        require_action_trajectory(clean_action, "clean_action")
        return super().training_loss(backbone, clean_action, condition, generator=generator)

    @torch.no_grad()
    def sample(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        return_chain: bool = False,
    ) -> SampleOutput:
        """Euler-sample an action trajectory with variant-configured noise.

        Args:
            backbone: Any action backbone implementing the shared ``(B,Tp,Da)``
                velocity contract.
            shape: Requested trajectory shape ``(B,T_p,D_a)``.
            condition: Conditioning tensors for the backbone.
            generator: Caller-owned generator for initial noise and, when
                configured, independently sampled step noise.
            return_chain: If true, return CPU copies after each Euler step.

        Returns:
            ``SampleOutput`` with trajectory shape exactly ``shape`` and values
            in ``[-1,1]`` after ``tanh`` or clipping. Metrics include step
            count, noise standard deviation, and reuse flag; metadata contains
            the transform name.
        """

        if len(shape) != 3 or any(int(value) <= 0 for value in shape):
            raise ValueError(f"SAC-Flow sample shape must be positive (B,Tp,Da), got {tuple(shape)}.")
        reference: torch.Tensor | None = next(backbone.parameters(), None)
        if reference is None:
            reference = next(backbone.buffers(), None)
        if reference is not None:
            device = reference.device
            dtype = reference.dtype
        elif condition.global_cond is not None:
            device = condition.global_cond.device
            dtype = condition.global_cond.dtype
        else:
            device = torch.device("cpu")
            dtype = torch.float32
        trajectory = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        chain: list[torch.Tensor] | None = [] if return_chain else None
        config = self.sac_config
        dt = 1.0 / float(config.num_inference_steps)
        fixed_noise: torch.Tensor | None = None
        if config.sampling_noise_std > 0.0 and config.reuse_step_noise:
            fixed_generator = torch.Generator(device=device)
            fixed_generator.manual_seed(config.fixed_step_noise_seed)
            fixed_noise = torch.randn(shape, device=device, dtype=dtype, generator=fixed_generator)

        for step_index in range(config.num_inference_steps):
            time_value = torch.full(
                (shape[0],),
                step_index * dt,
                device=device,
                dtype=dtype,
            )
            velocity, learned_log_std = backbone.predict_distribution(trajectory, time_value, condition)
            if learned_log_std is not None:
                require_same_shape(learned_log_std, trajectory, "learned_log_std", "trajectory")
            if tuple(velocity.shape) != tuple(shape):
                raise ValueError(
                    "SAC-Flow backbone output must preserve sample shape "
                    f"{tuple(shape)}, got {tuple(velocity.shape)}."
                )
            mean_next = trajectory + velocity * dt
            if config.sampling_noise_std > 0.0 or learned_log_std is not None:
                noise = fixed_noise if learned_log_std is None else None
                if noise is None:
                    noise = torch.randn(shape, device=device, dtype=dtype, generator=generator)
                std = config.sampling_noise_std if learned_log_std is None else learned_log_std.exp()
                trajectory = mean_next + std * noise
            else:
                trajectory = mean_next
            if chain is not None:
                chain.append(trajectory.detach().cpu())

        if config.output_transform == "tanh":
            trajectory = torch.tanh(trajectory)
        else:
            trajectory = trajectory.clamp(-1.0, 1.0)
        metrics: dict[str, torch.Tensor | float | int] = {
            "eval/sample_steps": float(config.num_inference_steps),
            "eval/sampling_noise_std": float(config.sampling_noise_std),
            "eval/reuse_step_noise": float(config.reuse_step_noise),
        }
        return SampleOutput(
            trajectory=trajectory,
            chain=chain,
            metrics=metrics,
            metadata={"eval/output_transform": config.output_transform},
        )


def _validate_config(config: SACFlowMatchingConfig) -> None:
    """Validate process values before constructing PyTorch modules."""

    if config.num_inference_steps <= 0:
        raise ValueError("SAC-Flow num_inference_steps must be positive.")
    if not 0.0 <= config.time_epsilon < 0.5:
        raise ValueError("SAC-Flow time_epsilon must be in [0, 0.5).")
    if config.sampling_noise_std < 0.0:
        raise ValueError("SAC-Flow sampling_noise_std must be non-negative.")
    if config.output_transform not in {"clip", "tanh"}:
        raise ValueError(f"Unsupported SAC-Flow output_transform {config.output_transform!r}.")
