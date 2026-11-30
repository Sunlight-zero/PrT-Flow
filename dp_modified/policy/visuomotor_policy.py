"""Unified visuomotor policy wrapper."""

from __future__ import annotations

import time
from typing import cast

import torch
import torch.nn as nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.horizon import Horizon
from dp_modified.core.tensor_checks import require_action_trajectory
from dp_modified.core.types import ActionBatch, ActionOutput, Condition, LossOutput, ObsBatch
from dp_modified.data.normalizer import Normalizer
from dp_modified.encoders.base import EncoderAugmentationMode, ObservationEncoder
from dp_modified.processes.base import GenerativeProcess
from dp_modified.policy.protocols import PolicyRolloutSpec


class VisuomotorPolicy(nn.Module):
    """Robot policy wrapper around encoder, backbone, process, and normalizer."""

    def __init__(
        self,
        encoder: ObservationEncoder,
        backbone: ActionBackbone,
        process: GenerativeProcess,
        normalizer: Normalizer,
        horizon: Horizon,
        action_dim: int,
    ) -> None:
        """Bind the policy components and action shape."""

        super().__init__()
        if action_dim <= 0:
            raise ValueError("action_dim must be positive.")
        self.encoder = encoder
        self.backbone = backbone
        self.process = process
        self.normalizer = normalizer
        self.horizon = horizon
        self.action_dim = action_dim
        self._evaluation_generator: torch.Generator | None = None
        self.evaluation_call_count = 0

    def encode_condition(
        self,
        obs: ObsBatch,
        *,
        generator: torch.Generator | None = None,
        augmentation_mode: EncoderAugmentationMode = "module",
    ) -> Condition:
        """Normalize observations and encode one policy condition.

        Args:
            obs: Float observation fields shaped ``(B,To,...)``.
            generator: Optional caller-owned encoder/augmentation generator.
            augmentation_mode: Normal module behavior or deterministic crop
                behavior for teacher/objective fitting.

        Returns:
            A :class:`Condition` produced by this policy's own encoder.
        """

        return self.encode_condition_with_encoder(
            obs,
            self.encoder,
            generator=generator,
            augmentation_mode=augmentation_mode,
        )

    def encode_condition_with_encoder(
        self,
        obs: ObsBatch,
        encoder: ObservationEncoder,
        *,
        generator: torch.Generator | None = None,
        augmentation_mode: EncoderAugmentationMode = "module",
    ) -> Condition:
        """Normalize observations and run an explicitly selected encoder.

        Args:
            obs: Raw observation fields shaped ``(B,To,...)``.
            encoder: Encoder module to use, including a frozen target encoder.
            generator: Optional caller-owned augmentation generator.
            augmentation_mode: Encoder augmentation behavior.

        Returns:
            Encoder-produced condition with the canonical normalization and
            horizon contract applied.
        """

        nobs = self.normalizer.normalize_obs(obs)
        return cast(
            Condition,
            encoder(
                nobs,
                self.horizon,
                generator=generator,
                augmentation_mode=augmentation_mode,
            ),
        )

    def encoder_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return the live encoder parameters in registration order."""

        return tuple(self.encoder.parameters())

    def non_encoder_actor_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return backbone and process parameters excluding the encoder."""

        encoder_ids = {id(parameter) for parameter in self.encoder.parameters()}
        return tuple(parameter for parameter in self.parameters() if id(parameter) not in encoder_ids)

    @property
    def rollout_spec(self) -> PolicyRolloutSpec:
        """Return the policy's immutable temporal/action rollout contract."""

        return PolicyRolloutSpec(
            observation_steps=self.horizon.obs_steps,
            prediction_steps=self.horizon.pred_steps,
            action_steps=self.horizon.action_steps,
            latency_steps=self.horizon.latency_steps,
            action_dim=self.action_dim,
            action_alignment=self.horizon.action_alignment,
        )

    def begin_evaluation(self, seed: int) -> None:
        """Start a scoped stochastic evaluation session on the policy device.

        Args:
            seed: Explicit non-negative seed used only by subsequent
                :meth:`predict_action` calls in this session.
        """

        if seed < 0:
            raise ValueError("evaluation seed must be non-negative.")
        reference: torch.Tensor | None = next(self.backbone.parameters(), None)
        if reference is None:
            reference = next(self.backbone.buffers(), None)
        device = torch.device("cpu") if reference is None else reference.device
        self._evaluation_generator = torch.Generator(device=device)
        self._evaluation_generator.manual_seed(seed)
        self.evaluation_call_count = 0

    def end_evaluation(self) -> None:
        """End the scoped session and remove its transient generator."""

        self._evaluation_generator = None

    def compute_loss(
        self,
        obs: ObsBatch,
        action: ActionBatch,
        *,
        generator: torch.Generator | None = None,
        encoder_generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Compute process loss for a full action trajectory.

        Args:
            obs: Raw observation fields shaped `(B,To,...)`.
            action: Raw full action target `(B,Tp,Da)`.
            generator: Optional process-owned training generator.
            encoder_generator: Optional distinct augmentation generator.

        Returns:
            Scalar loss and numeric process and encoder metrics.
        """

        require_action_trajectory(action.action, "action.action")
        expected_action_shape = (
            action.action.shape[0],
            self.horizon.pred_steps,
            self.action_dim,
        )
        if tuple(action.action.shape) != expected_action_shape:
            raise ValueError(
                "action.action must match the policy training contract "
                f"(B,Tp,Da)={expected_action_shape}, got {tuple(action.action.shape)}."
            )
        naction = self.normalizer.normalize_action(action)
        crop_generator = generator if encoder_generator is None else encoder_generator
        condition = self.encode_condition(obs, generator=crop_generator)
        output = self.process.training_loss(
            self.backbone,
            naction.action,
            condition,
            generator=generator,
        )
        metrics = dict(output.metrics)
        if condition.global_cond is not None:
            metrics["encoder/condition_norm"] = condition.global_cond.norm(dim=-1).mean()
        return LossOutput(
            loss=output.loss,
            metrics=metrics,
            metadata=dict(output.metadata),
        )

    def compute_normalized_process_loss(
        self,
        obs: ObsBatch,
        normalized_action: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        encoder_generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Compute the standard process loss for an already-normalized target.

        Args:
            obs: Raw observation fields shaped ``(B,To,...)``.
            normalized_action: Finite normalized action target ``(B,Tp,Da)``.
            generator: Optional process training generator.
            encoder_generator: Optional encoder augmentation generator.

        Returns:
            The process-owned loss without applying action normalization again.
        """

        require_action_trajectory(normalized_action, "normalized_action")
        expected = (normalized_action.shape[0], self.horizon.pred_steps, self.action_dim)
        if tuple(normalized_action.shape) != expected:
            raise ValueError(f"normalized_action must have shape (B,Tp,Da)={expected}.")
        if not bool(torch.isfinite(normalized_action).all().item()):
            raise ValueError("normalized_action must be finite.")
        crop_generator = generator if encoder_generator is None else encoder_generator
        condition = self.encode_condition(obs, generator=crop_generator)
        output = self.process.training_loss(self.backbone, normalized_action, condition, generator=generator)
        metrics = dict(output.metrics)
        if condition.global_cond is not None:
            metrics["encoder/condition_norm"] = condition.global_cond.norm(dim=-1).mean()
        return LossOutput(loss=output.loss, metrics=metrics, metadata=dict(output.metadata))

    @torch.no_grad()
    def predict_action(self, obs: ObsBatch) -> ActionOutput:
        """Generate a trajectory whose first ``Ta`` tokens are executable.

        Args:
            obs: Float observation fields shaped ``(B,To,...)`` whose final
                token is the current decision observation.

        Returns:
            Full future prediction ``action_pred=(B,Tp,Da)`` and executable
            prefix ``action=action_pred[:,:Ta]``.
        """

        output = self._predict_action(
            obs,
            generator=self._evaluation_generator,
        )
        self.evaluation_call_count += 1
        return output

    @torch.no_grad()
    def predict_action_with_generator(
        self,
        obs: ObsBatch,
        *,
        generator: torch.Generator,
    ) -> ActionOutput:
        """Forward-only sample using exactly one caller-owned RNG stream.

        Args:
            obs: Float observation fields shaped `(B,To,...)`.
            generator: Explicit device-local generator used in fixed order by
                encoder augmentation and process base sampling.

        Returns:
            Full and executable raw action chunks. This collection-oriented
            adapter does not change ``evaluation_call_count``.
        """

        return self._predict_action(
            obs,
            generator=generator,
        )

    @torch.no_grad()
    def _predict_action(
        self,
        obs: ObsBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> ActionOutput:
        """Generate and denormalize one action trajectory."""

        condition = self.encode_condition(obs, generator=generator)
        batch_size = next(iter(obs.data.values())).shape[0]
        shape = torch.Size(
            (batch_size, self.horizon.pred_steps, self.action_dim)
        )
        start = time.perf_counter()
        sample = self.process.sample_evaluation(
            self.backbone,
            shape,
            condition,
            generator=generator,
        )
        action_pred = self.normalizer.unnormalize_action_tensor(sample.trajectory)
        latency_ms = (time.perf_counter() - start) * 1000.0
        action = action_pred[:, : self.horizon.action_steps]
        metrics = dict(sample.metrics)
        metrics["eval/inference_latency_ms"] = latency_ms
        return ActionOutput(
            action=action,
            action_pred=action_pred,
            metrics=metrics,
            metadata=dict(sample.metadata),
        )
