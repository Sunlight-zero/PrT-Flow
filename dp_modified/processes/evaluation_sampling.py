"""Forward-only evaluation adapters, deliberately without RL density APIs."""
from __future__ import annotations

import torch

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.types import Condition, SampleOutput
from dp_modified.processes.base import GenerativeProcess
from dp_modified.processes.invertible_flow_matching import InvertibleFlowMatchingConfig, InvertibleFlowMatchingProcess


class VelocityEulerEvaluationProcess(GenerativeProcess):
    """Evaluation-only velocity integration; no training or density capability."""

    def __init__(self, config: InvertibleFlowMatchingConfig) -> None:
        """Build an independent parameter-free process from saved settings.

        Args: config: Original finite-map configuration.
        Returns: None. Training and all density methods remain unavailable.
        """
        super().__init__()
        self.source = InvertibleFlowMatchingProcess(config)

    @torch.no_grad()
    def sample(
        self, backbone: ActionBackbone, shape: torch.Size, condition: Condition,
        *, generator: torch.Generator | None = None, return_chain: bool = False,
    ) -> SampleOutput:
        """Draw once then Euler-integrate floating ``(B,Tp,Da)`` actions.

        Args: backbone: Velocity provider. shape: Action shape. condition:
            Batch-aligned encoding. generator: Owned Gaussian stream.
            return_chain: Retain CPU intermediate states.
        Returns: Forward-only sampled actions; no density measurements.
        """
        reference = next(backbone.parameters())
        noise = torch.randn(shape, device=reference.device, dtype=reference.dtype, generator=generator)
        return self.sample_from_initial_noise(backbone, noise, condition, return_chain=return_chain)

    def sample_from_initial_noise(
        self, backbone: ActionBackbone, initial_noise: torch.Tensor,
        condition: Condition, *, return_chain: bool = False,
    ) -> SampleOutput:
        """Integrate explicit floating ``(B,Tp,Da)`` standard coordinates.

        Args: backbone: Velocity provider. initial_noise: Standard coordinates
            matching backbone dtype/device. condition: Batch-aligned encoding.
            return_chain: Retain CPU states after each step and the terminal.
        Returns: Forward-only action trajectory without advancing any RNG.
        """
        return self.source.sample_velocity_euler_from_initial_noise(
            backbone, initial_noise, condition, return_chain=return_chain,
        )
