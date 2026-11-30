"""Flow matching process for action trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.tensor_checks import require_action_trajectory, require_same_shape
from dp_modified.core.types import Condition, LossOutput, SampleOutput
from dp_modified.processes.base import GenerativeProcess


@dataclass(frozen=True)
class FlowMatchingConfig:
    """Configuration for linear flow matching."""

    num_inference_steps: int = 10
    time_epsilon: float = 1.0e-4


class FlowMatchingProcess(GenerativeProcess):
    """Linear interpolation flow matching with Euler sampling."""

    def __init__(self, config: FlowMatchingConfig | None = None) -> None:
        super().__init__()
        self.config = config or FlowMatchingConfig()

    def training_loss(
        self,
        backbone: ActionBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Compute velocity prediction loss."""

        require_action_trajectory(clean_action, "clean_action")
        noise = torch.randn(clean_action.shape, device=clean_action.device, dtype=clean_action.dtype, generator=generator)
        time = torch.rand((clean_action.shape[0],), device=clean_action.device, dtype=clean_action.dtype, generator=generator)
        time = time.clamp(self.config.time_epsilon, 1.0 - self.config.time_epsilon)
        time_view = time.view(-1, 1, 1)
        noisy_action = (1.0 - time_view) * noise + time_view * clean_action
        target = clean_action - noise
        prediction = backbone(noisy_action, time, condition)
        require_same_shape(prediction, target, "prediction", "target")
        loss = F.mse_loss(prediction, target)
        metrics = {
            "process/time_mean": time.mean(),
            "process/velocity_norm": target.norm(dim=-1).mean(),
            "process/pred_norm": prediction.norm(dim=-1).mean(),
            "process/target_norm": target.norm(dim=-1).mean(),
        }
        from dp_modified.diagnostics.fm import residual_bucket_metrics
        metrics.update(residual_bucket_metrics(prediction, target, time))
        return LossOutput(loss=loss, metrics=metrics)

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
        """Sample from noise to action with Euler integration."""

        device = next(backbone.parameters()).device
        dtype = next(backbone.parameters()).dtype
        initial_noise = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        return self.sample_from_initial_noise(
            backbone,
            initial_noise,
            condition,
            return_chain=return_chain,
        )

    @torch.no_grad()
    def sample_from_initial_noise(
        self,
        backbone: ActionBackbone,
        initial_noise: torch.Tensor,
        condition: Condition,
        *,
        return_chain: bool = False,
    ) -> SampleOutput:
        """Integrate the production Euler sampler from explicit Gaussian coordinates.

        Args:
            backbone: Velocity predictor evaluated at every Euler grid point.
            initial_noise: Finite floating standard-Gaussian coordinates with
                complete shape ``(B,Tp,Da)`` on the backbone device/dtype.
            condition: Backbone condition whose populated tensors use batch
                size ``B``.
            return_chain: Whether to retain detached CPU states after every
                configured Euler step.

        Returns:
            A :class:`SampleOutput` with trajectory shape ``(B,Tp,Da)`` and
            an optional chain of length ``num_inference_steps``. This method
            performs no random draw and never advances an RNG.

        Raises:
            ValueError: If the initial coordinates or condition violate the
                sampler shape, dtype, device, or finiteness contract.
        """

        require_action_trajectory(initial_noise, "initial_noise")
        reference = next(backbone.parameters())
        if initial_noise.device != reference.device or initial_noise.dtype != reference.dtype:
            raise ValueError(
                "initial_noise must match backbone device/dtype: "
                f"expected {reference.device}/{reference.dtype}, got "
                f"{initial_noise.device}/{initial_noise.dtype}."
            )
        if not torch.isfinite(initial_noise).all():
            raise ValueError("initial_noise must contain only finite values.")
        _validate_condition_batch(condition, initial_noise.shape[0])
        trajectory = initial_noise
        chain: list[torch.Tensor] | None = [] if return_chain else None
        dt = 1.0 / float(self.config.num_inference_steps)
        for idx in range(self.config.num_inference_steps):
            time_value = torch.full(
                (initial_noise.shape[0],),
                idx * dt,
                device=initial_noise.device,
                dtype=initial_noise.dtype,
            )
            velocity = backbone(trajectory, time_value, condition)
            require_same_shape(velocity, trajectory, "velocity", "trajectory")
            if not torch.isfinite(velocity).all():
                raise ValueError("Euler velocity contains non-finite values.")
            trajectory = trajectory + dt * velocity
            if chain is not None:
                chain.append(trajectory.detach().cpu())
        return SampleOutput(trajectory=trajectory, chain=chain, metrics={"eval/sample_steps": float(self.config.num_inference_steps)})


def _validate_condition_batch(condition: Condition, batch_size: int) -> None:
    """Require every populated condition tensor to share the sampler batch.

    Args:
        condition: Potentially global, sequential, token, and mask condition.
        batch_size: Positive batch size of the sampled action trajectory.

    Returns:
        ``None`` when all populated tensor fields start with ``batch_size``.

    Raises:
        ValueError: If a populated field is scalar or has a mismatched batch.
    """

    tensors: list[tuple[str, torch.Tensor]] = []
    for name in ("global_cond", "sequence_cond", "tokens"):
        value = getattr(condition, name)
        if value is not None:
            tensors.append((name, value))
    if condition.masks is not None:
        tensors.extend((f"masks.{name}", value) for name, value in condition.masks.items())
    for name, value in tensors:
        if value.ndim == 0 or value.shape[0] != batch_size:
            raise ValueError(
                f"condition.{name} must start with batch size {batch_size}, got {tuple(value.shape)}."
            )
