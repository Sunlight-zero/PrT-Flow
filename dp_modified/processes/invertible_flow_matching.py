"""CFM training with deterministic invertible forward local-map sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F

from dp_modified.backbones.base import ActionBackbone
from dp_modified.backbones.invertible_action_map import InvertibleActionMapBackbone
from dp_modified.core.tensor_checks import require_action_trajectory, require_same_shape
from dp_modified.core.types import Condition, LossOutput, SampleOutput
from dp_modified.processes.action_base import (
    ActionBaseConfig,
    ActionBaseOutput,
    StandardNormalActionBaseConfig,
    build_action_base,
)
from dp_modified.processes.action_terminal_map import (
    ActionTerminalMapConfig,
    IdentityActionTerminalMapConfig,
    TanhActionTerminalMapConfig,
    build_action_terminal_map,
)
from dp_modified.processes.flow_matching import FlowMatchingConfig, FlowMatchingProcess
from dp_modified.processes.base import ReparameterizedDensitySampleOutput
from dp_modified.processes.native_flow_execution import NativeFlowExecution


InvertibleTrainingMode = Literal["analytic_velocity", "finite_step"]
FiniteGridPrediction = Literal["difference_quotient", "zero_step_generator"]


@dataclass(frozen=True)
class InvertibleFlowMatchingConfig:
    """Configuration for deterministic finite-map flow matching.

    ``sampling_precision=native`` is recorded in saved policy configurations.
    ``sampling_execution=compile_native`` optionally fuses no-grad native
    standard-normal/tanh sampling for backbones exposing a tensor chain. Other
    calls retain ordinary execution. ``sampling_cudagraphs`` adds owned-output
    CUDA graph replay only to that optional compiled path.
    """

    num_inference_steps: int = 16
    training_mode: InvertibleTrainingMode = "analytic_velocity"
    finite_grid_prediction: FiniteGridPrediction = "difference_quotient"
    base: ActionBaseConfig = field(default_factory=StandardNormalActionBaseConfig)
    terminal_map: ActionTerminalMapConfig = field(default_factory=IdentityActionTerminalMapConfig)
    sampling_precision: Literal["native"] = "native"
    sampling_execution: Literal["standard", "compile_native"] = "standard"
    sampling_cudagraphs: bool = False

    def __post_init__(self) -> None:
        """Validate local-step count, training mode, and typed base config.

        Args:
            None. Dataclass fields are validated from the constructed object.

        Returns:
            ``None`` after validation.

        Raises:
            ValueError: If a step count, training mode, or base config is
                outside the fixed process schema.
        """

        if not isinstance(self.num_inference_steps, int) or self.num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be a positive integer, got {self.num_inference_steps!r}.")
        if self.sampling_precision != "native":
            raise ValueError("sampling_precision must be native.")
        if self.sampling_execution not in {"standard", "compile_native"}:
            raise ValueError("sampling_execution must be standard or compile_native.")
        if not isinstance(self.sampling_cudagraphs, bool):
            raise ValueError("sampling_cudagraphs must be bool.")
        if self.training_mode not in {"analytic_velocity", "finite_step"}:
            raise ValueError(
                "training_mode must be one of analytic_velocity or finite_step, "
                f"got {self.training_mode!r}."
            )
        if self.finite_grid_prediction not in {"difference_quotient", "zero_step_generator"}:
            raise ValueError(
                "finite_grid_prediction must be one of difference_quotient or zero_step_generator, "
                f"got {self.finite_grid_prediction!r}."
            )
        if self.training_mode != "finite_step" and self.finite_grid_prediction != "difference_quotient":
            raise ValueError("zero_step_generator finite-grid prediction requires training_mode='finite_step'.")
        if not isinstance(self.base, StandardNormalActionBaseConfig):
            raise ValueError("base must be a standard-normal action base.")
        if not isinstance(self.terminal_map, (IdentityActionTerminalMapConfig, TanhActionTerminalMapConfig)):
            raise ValueError("terminal_map must be identity or tanh.")


@dataclass(frozen=True)
class DensitySampleOutput:
    """Differentiable sample, represented-action density, and terminal diagnostics."""

    trajectory: torch.Tensor
    log_prob: torch.Tensor
    chain: list[torch.Tensor] | None
    terminal_log_det: torch.Tensor | None = None
    terminal_numerical_surrogate_count: torch.Tensor | None = None
    terminal_numerical_surrogate_max_abs_input: torch.Tensor | None = None
    terminal_density_recomputed: bool = False


@dataclass(frozen=True)
class _PreTerminalSampleOutput:
    """Internal base/local-map result before any terminal coordinate map."""

    trajectory: torch.Tensor
    log_prob: torch.Tensor
    chain: list[torch.Tensor] | None


@dataclass(frozen=True)
class _ForwardSampleOutput:
    """Internal forward chain without a represented-action density claim."""

    trajectory: torch.Tensor
    pre_terminal_log_prob: torch.Tensor
    chain: list[torch.Tensor] | None
    terminal_log_det: torch.Tensor | None = None
    terminal_numerical_surrogate_count: torch.Tensor | None = None
    terminal_numerical_surrogate_max_abs_input: torch.Tensor | None = None


class InvertibleFlowMatchingProcess(FlowMatchingProcess):
    """Train straight paths and sample with deterministic invertible forward maps."""

    def __init__(self, config: InvertibleFlowMatchingConfig | None = None) -> None:
        """Construct a process with one fixed local-step count.

        Args:
            config: Optional immutable process configuration. ``None`` selects
                analytic training, 16 steps, and a standard-normal base.

        Returns:
            ``None``; the process owns the typed base strategy but no base
            parameters or random state.
        """

        local_config = config or InvertibleFlowMatchingConfig()
        super().__init__(
            FlowMatchingConfig(
                num_inference_steps=local_config.num_inference_steps,
                time_epsilon=0.0,
            )
        )
        self.local_config = local_config
        self.action_base = build_action_base(local_config.base)
        self.action_terminal_map = build_action_terminal_map(local_config.terminal_map)
        self._native_execution: NativeFlowExecution | None = None
        self._native_compile_backend = "inductor"

    def __getstate__(self) -> dict[str, object]:
        """Return serializable state without transient actor-bound closures.

        Returns:
            Ordinary module state; copied/restored policies bind their own
            backbone executor lazily at the next supported no-grad sample.
        """
        state: dict[str, object] = super().__getstate__()
        state["_native_execution"] = None
        return state

    def training_loss(
        self,
        backbone: ActionBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Compute analytic or deployed finite-step straight-path CFM loss.

        Args:
            backbone: An :class:`InvertibleActionMapBackbone` capability that
                supplies analytic velocity and deterministic finite steps.
            clean_action: Floating normalized action trajectories with shape
                ``(B,Tp,Da)``.
            condition: Backbone condition whose ``global_cond`` matches the
                backbone contract.
            generator: Optional caller-owned generator.  Analytic standard
                training preserves the historical ``randn`` then ``rand``
                draw order; finite-step training draws one base and one grid
                integer per batch item.

        Returns:
            A scalar :class:`LossOutput` with the process metrics and, for
            finite-step training, the numeric mean finite-map log determinant.
        """

        training_action = self._prepare_training_action(clean_action)
        local_backbone = _require_local_backbone(backbone)
        if (
            self.local_config.training_mode == "analytic_velocity"
            and isinstance(self.local_config.base, StandardNormalActionBaseConfig)
        ):
            return super().training_loss(backbone, training_action, condition, generator=generator)
        if self.local_config.training_mode == "analytic_velocity":
            return self._analytic_spectral_training_loss(
                local_backbone,
                training_action,
                condition,
                generator=generator,
            )
        return self._finite_step_training_loss(
            local_backbone,
            training_action,
            condition,
            generator=generator,
        )

    def _prepare_training_action(self, clean_action: torch.Tensor) -> torch.Tensor:
        """Convert bounded demonstration targets to process coordinates.

        Args:
            clean_action: Floating normalized demonstration actions shaped
                ``(B,Tp,Da)``. For a tanh terminal map, values recorded at
                exactly ``-1`` or ``1`` are represented by its configured
                strict-interior surrogate because those endpoints have no
                finite inverse.

        Returns:
            The action tensor consumed by the straight-path or finite-step
            process. The identity terminal map leaves targets in action coordinates.

        Raises:
            ValueError: If tanh targets are outside the closed normalized
                interval or the action tensor is malformed.
        """

        terminal_config = self.local_config.terminal_map
        if not isinstance(terminal_config, TanhActionTerminalMapConfig):
            return clean_action
        require_action_trajectory(clean_action, "clean_action")
        if not torch.isfinite(clean_action).all():
            raise ValueError("clean_action must contain only finite values.")
        if bool((clean_action.abs() > 1.0).any().item()):
            raise ValueError("tanh terminal-map training targets must lie in the closed interval [-1, 1].")
        epsilon = float(terminal_config.training_epsilon)
        interior = torch.where(
            clean_action >= 1.0,
            clean_action.new_tensor(1.0 - epsilon),
            torch.where(clean_action <= -1.0, clean_action.new_tensor(-1.0 + epsilon), clean_action),
        )
        return self.action_terminal_map.inverse(interior).trajectory

    def terminal_training_coordinates(self, clean_action: torch.Tensor) -> torch.Tensor:
        """Convert bounded demonstrations to pre-terminal process coordinates.

        Args:
            clean_action: Floating normalized demonstration actions shaped
                ``(B,Tp,Da)``. Bounded endpoints use the same strict-interior
                surrogate as ordinary process training.

        Returns:
            Float action targets shaped ``(B,Tp,Da)`` immediately before the
            configured terminal map.
        """

        return self._prepare_training_action(clean_action)

    def _analytic_spectral_training_loss(
        self,
        backbone: InvertibleActionMapBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        *,
        generator: torch.Generator | None,
    ) -> LossOutput:
        """Compute analytic velocity CFM using the selected spectral base.

        Args:
            backbone: Local-map capability used through its analytic velocity
                call path.
            clean_action: Floating target actions with shape ``(B,Tp,Da)``.
            condition: Per-batch backbone condition.
            generator: Optional caller-owned generator for one base draw and a
                uniform continuous path-time draw.

        Returns:
            The standard four-metric straight-path CFM loss, with a spectral
            base sample as ``x0``.
        """

        require_action_trajectory(clean_action, "clean_action")
        base_output = self._draw_training_base(clean_action, generator=generator)
        time = torch.rand(
            (clean_action.shape[0],),
            device=clean_action.device,
            dtype=clean_action.dtype,
            generator=generator,
        )
        time = time.clamp(self.config.time_epsilon, 1.0 - self.config.time_epsilon)
        time_view = time.view(-1, 1, 1)
        noisy_action = (1.0 - time_view) * base_output.trajectory + time_view * clean_action
        target = clean_action - base_output.trajectory
        prediction = backbone(noisy_action, time, condition)
        require_same_shape(prediction, target, "prediction", "target")
        loss = F.mse_loss(prediction, target)
        metrics = _straight_path_metrics(time, prediction, target)
        from dp_modified.diagnostics.fm import residual_bucket_metrics
        metrics.update(residual_bucket_metrics(prediction, target, time))
        return LossOutput(loss=loss, metrics=metrics)

    def _finite_step_training_loss(
        self,
        backbone: InvertibleActionMapBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        *,
        generator: torch.Generator | None,
    ) -> LossOutput:
        """Train the finite macro-map on its deployed ``h=1/N`` grid.

        Args:
            backbone: Local-map capability whose ``step`` method is called once
                for the sampled batch times.
            clean_action: Floating target actions with shape ``(B,Tp,Da)``.
            condition: Per-batch backbone condition.
            generator: Optional caller-owned generator used by ``randn`` and
                target-device ``randint``; no Python random state is used.

        Returns:
            Difference-quotient MSE against the straight-path velocity, plus
            finite numeric process metrics including mean forward log-det.
        """

        require_action_trajectory(clean_action, "clean_action")
        base_output = self._draw_training_base(clean_action, generator=generator)
        step_count = self.local_config.num_inference_steps
        step_indices = torch.randint(
            low=0,
            high=step_count,
            size=(clean_action.shape[0],),
            device=clean_action.device,
            generator=generator,
        )
        return self._finite_grid_loss(backbone, clean_action, condition, base_output.trajectory, step_indices)

    def finite_grid_training_loss(
        self,
        backbone: InvertibleActionMapBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        step_indices: torch.Tensor,
        *,
        target_space: Literal["action", "terminal_preimage"] = "terminal_preimage",
        valid_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Evaluate finite-step FM on caller-selected deployed grid indices.

        Args:
            backbone: Local-map capability, possibly a borrowed trainable suffix.
            clean_action: Normalized float demonstration actions ``(B,Tp,Da)``;
                terminal endpoint conversion is identical to ordinary IL.
            condition: Matching batch of encoded observations.
            step_indices: Int64 ``(B,)`` indices in ``[0,N)`` on the action device.
            target_space: ``terminal_preimage`` preserves ordinary invertible
                process training. ``action`` instead supervises normalized
                environment-action coordinates directly.
            valid_mask: Optional float32 ``(B,Tp)`` mask. Invalid padded
                action tokens contribute zero while the loss retains the
                repository's full-tensor mean reduction.
            generator: Independent device generator for one process base draw.

        Returns:
            Mean over all batch/action coordinates of the original finite-step
            FM loss, with h=1/N and no reweighting for a restricted grid.
        """
        if self.local_config.training_mode != "finite_step":
            raise ValueError("explicit grid training requires finite_step mode.")
        if target_space not in {"action", "terminal_preimage"}:
            raise ValueError("target_space must be action or terminal_preimage.")
        training_action = (
            clean_action
            if target_space == "action"
            else self.terminal_training_coordinates(clean_action)
        )
        require_action_trajectory(training_action, "clean_action")
        if (step_indices.dtype != torch.int64 or step_indices.shape != (clean_action.shape[0],)
                or step_indices.device != clean_action.device
                or bool(((step_indices < 0) | (step_indices >= self.local_config.num_inference_steps)).any())):
            raise ValueError("step_indices must be device-local int64 (B,) in [0,N).")
        if valid_mask is not None:
            if valid_mask.dtype != torch.float32 or valid_mask.shape != clean_action.shape[:2]:
                raise ValueError("valid_mask must be float32 with shape (B,Tp).")
            if valid_mask.device != clean_action.device:
                raise ValueError("valid_mask must be on the clean_action device.")
        base = self._draw_training_base(training_action, generator=generator)
        return self._finite_grid_loss(
            backbone,
            training_action,
            condition,
            base.trajectory,
            step_indices,
            valid_mask=valid_mask,
        )

    def _finite_grid_loss(
        self, backbone: InvertibleActionMapBackbone, clean_action: torch.Tensor,
        condition: Condition, base_action: torch.Tensor, step_indices: torch.Tensor,
        *, valid_mask: torch.Tensor | None = None,
    ) -> LossOutput:
        """Return FM loss for prepared ``(B,Tp,Da)`` targets/base and int64 ``(B,)`` grid.

        Args:
            backbone: Local finite map.
            clean_action: Targets already converted to process coordinates.
            condition: Encoded batch observations.
            base_action: Process base samples matching the target shape.
            step_indices: Validated deployed grid indices.

        Returns:
            Original difference-quotient MSE and process metrics.
        """
        step_count = self.local_config.num_inference_steps
        time = step_indices.to(dtype=clean_action.dtype) / float(step_count)
        time_view = time.view(-1, 1, 1)
        noisy_action = (1.0 - time_view) * base_action + time_view * clean_action
        target = clean_action - base_action
        step_size = 1.0 / float(step_count)
        mapped = None
        if self.local_config.finite_grid_prediction == "difference_quotient":
            mapped = backbone.step(
                noisy_action,
                time,
                condition,
                step_size=step_size,
                log_prob=torch.zeros(
                    clean_action.shape[0],
                    device=clean_action.device,
                    dtype=clean_action.dtype,
                ),
            )
            require_same_shape(mapped.trajectory, noisy_action, "mapped.trajectory", "noisy_action")
            _require_per_sample_density(mapped.log_prob, clean_action.shape[0], "mapped.log_prob")
            _require_per_sample_density(mapped.log_det, clean_action.shape[0], "mapped.log_det")
            _require_finite(mapped.trajectory, "mapped.trajectory")
            _require_finite(mapped.log_prob, "mapped.log_prob")
            _require_finite(mapped.log_det, "mapped.log_det")
            prediction = (mapped.trajectory - noisy_action) / step_size
        else:
            prediction = backbone.velocity(noisy_action, time, condition)
            require_same_shape(prediction, noisy_action, "prediction", "noisy_action")
            _require_finite(prediction, "prediction")
        squared = (prediction - target).square()
        loss = (
            squared.mean()
            if valid_mask is None
            else (squared * valid_mask.unsqueeze(-1)).mean()
        )
        metrics = _straight_path_metrics(time, prediction, target)
        if mapped is not None:
            metrics["process/finite_step_log_det_mean"] = mapped.log_det.mean()
        if valid_mask is not None:
            metrics["process/finite_step_valid_fraction"] = valid_mask.mean()
        from dp_modified.diagnostics.fm import residual_bucket_metrics
        metrics.update(residual_bucket_metrics(prediction, target, time))
        return LossOutput(loss=loss, metrics=metrics)

    def density_support_mask(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Declare actual deployed terminal support without modifying actions.

        Args: trajectory: Normalized float (B,Tp,Da). Returns: Bool (B,) finite
            support; bounded terminal maps exclude endpoints as production density.
        """
        require_action_trajectory(trajectory, "trajectory")
        valid = torch.isfinite(trajectory).all(dim=(1, 2))
        if isinstance(self.local_config.terminal_map, TanhActionTerminalMapConfig):
            valid = valid & (trajectory.abs() < 1.0).all(dim=(1, 2))
        return valid

    def _draw_training_base(
        self,
        clean_action: torch.Tensor,
        *,
        generator: torch.Generator | None,
    ) -> ActionBaseOutput:
        """Draw one standard-noise tensor and transform it with the action base.

        Args:
            clean_action: Reference tensor defining the training shape, dtype,
                and device; it has shape ``(B,Tp,Da)``.
            generator: Optional caller-owned generator for the sole base draw.

        Returns:
            Selected-base coordinates and their exact per-sample base density.
        """

        standard_noise = torch.randn(
            clean_action.shape,
            device=clean_action.device,
            dtype=clean_action.dtype,
            generator=generator,
        )
        output = self.action_base.from_standard_noise(standard_noise)
        require_same_shape(output.trajectory, clean_action, "base.trajectory", "clean_action")
        _require_per_sample_density(output.log_prob, clean_action.shape[0], "base.log_prob")
        _require_finite(output.trajectory, "base.trajectory")
        _require_finite(output.log_prob, "base.log_prob")
        return output

    def sample_with_log_prob(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
        return_chain: bool = False,
    ) -> DensitySampleOutput:
        """Sample a deterministic local chain and return differentiable density.

        Args:
            backbone: Invertible local-map capability used for every step.
            shape: Positive action shape ``(B,Tp,Da)``.
            condition: Per-batch condition with a matching global width.
            generator: Optional caller-owned generator for one standard-normal
                coordinate draw.
            initial_noise: Optional standard Gaussian coordinates ``z`` with
                the requested shape/dtype/device; when supplied, generator
                state is not advanced.
            return_chain: Whether to retain detached CPU states after each
                finite map.

        Returns:
            A differentiable final trajectory, exact per-sample log probability
            ``(B,)``, and an optional detached trajectory chain.

        Raises:
            TypeError, ValueError, NotImplementedError: If the backbone or
                tensor contracts do not support the requested chain.

        The process draws standard Gaussian coordinates ``z`` exactly once
        unless ``initial_noise`` is supplied.  The supplied tensor is also
        interpreted as ``z``; the selected action base deterministically maps
        it to ``x0`` before local steps.  No transition noise is introduced.
        """

        local_backbone = _require_local_backbone(backbone)
        forward = self._sample_forward_chain(
            local_backbone,
            shape,
            condition,
            generator=generator,
            initial_noise=initial_noise,
            return_chain=return_chain,
        )
        log_prob = forward.pre_terminal_log_prob
        terminal_density_recomputed = False
        if forward.terminal_log_det is not None:
            has_numerical_surrogate = (
                forward.terminal_numerical_surrogate_count is not None
                and bool((forward.terminal_numerical_surrogate_count > 0).any().item())
            )
            if has_numerical_surrogate:
                try:
                    log_prob = self.log_prob(local_backbone, forward.trajectory, condition)
                except NotImplementedError as error:
                    raise NotImplementedError(
                        "A tanh terminal output required a nearest-interior floating-point "
                        "surrogate. Exact density for that represented action requires "
                        f"{type(local_backbone).__name__}.inverse_step()."
                    ) from error
                terminal_density_recomputed = True
            else:
                log_prob = log_prob - forward.terminal_log_det
        return DensitySampleOutput(
            trajectory=forward.trajectory,
            log_prob=log_prob,
            chain=forward.chain,
            terminal_log_det=forward.terminal_log_det,
            terminal_numerical_surrogate_count=forward.terminal_numerical_surrogate_count,
            terminal_numerical_surrogate_max_abs_input=(
                forward.terminal_numerical_surrogate_max_abs_input
            ),
            terminal_density_recomputed=terminal_density_recomputed,
        )

    def _sample_forward_chain(
        self,
        backbone: InvertibleActionMapBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None,
        initial_noise: torch.Tensor | None,
        return_chain: bool,
    ) -> _ForwardSampleOutput:
        """Run the base, local maps, and terminal map without inverse density.

        Args:
            backbone: Validated forward local-map capability.
            shape: Positive action trajectory shape ``(B,Tp,Da)``.
            condition: Batch-aligned condition for every local map.
            generator: Optional base-coordinate random-number stream.
            initial_noise: Optional explicit standard coordinates ``(B,Tp,Da)``.
            return_chain: Whether to retain detached CPU intermediate states.

        Returns:
            Final deployed trajectory, exact pre-terminal density diagnostic,
            optional chain, and terminal-map diagnostics. No represented-action
            density is requested or returned.
        """

        pre_terminal = self._sample_pre_terminal_chain(
            backbone,
            shape,
            condition,
            generator=generator,
            initial_noise=initial_noise,
            return_chain=return_chain,
        )
        trajectory = pre_terminal.trajectory
        chain = pre_terminal.chain
        pre_terminal_log_prob = pre_terminal.log_prob
        terminal_log_det: torch.Tensor | None = None
        terminal_numerical_surrogate_count: torch.Tensor | None = None
        terminal_numerical_surrogate_max_abs_input: torch.Tensor | None = None
        if not isinstance(self.local_config.terminal_map, IdentityActionTerminalMapConfig):
            terminal_output = self.action_terminal_map.forward(trajectory)
            require_same_shape(
                terminal_output.trajectory,
                trajectory,
                "terminal_output.trajectory",
                "trajectory",
            )
            _require_per_sample_density(
                terminal_output.log_det,
                shape[0],
                "terminal_output.log_det",
            )
            _require_finite(terminal_output.trajectory, "terminal_output.trajectory")
            _require_finite(terminal_output.log_det, "terminal_output.log_det")
            trajectory = terminal_output.trajectory
            terminal_log_det = terminal_output.log_det
            terminal_numerical_surrogate_count = terminal_output.numerical_surrogate_count
            terminal_numerical_surrogate_max_abs_input = (
                terminal_output.numerical_surrogate_max_abs_input
            )
            if chain is not None:
                chain.append(trajectory.detach().cpu())
        return _ForwardSampleOutput(
            trajectory=trajectory,
            pre_terminal_log_prob=pre_terminal_log_prob,
            chain=chain,
            terminal_log_det=terminal_log_det,
            terminal_numerical_surrogate_count=terminal_numerical_surrogate_count,
            terminal_numerical_surrogate_max_abs_input=(
                terminal_numerical_surrogate_max_abs_input
            ),
        )

    def _sample_pre_terminal_chain(
        self,
        backbone: InvertibleActionMapBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None,
        initial_noise: torch.Tensor | None,
        return_chain: bool,
    ) -> _PreTerminalSampleOutput:
        """Run the shared base and local forward maps exactly once.

        Args:
            backbone: Validated invertible local-map backbone.
            shape: Positive action shape ``(B,Tp,Da)``.
            condition: Batch-aligned local-map condition.
            generator: Optional caller-owned base-noise generator.
            initial_noise: Optional explicit standard coordinates.
            return_chain: Whether to retain detached CPU local states.

        Returns:
            Pre-terminal trajectory and density shaped ``(B,)`` plus the
            optional ordered local-state chain.
        """

        _validate_sample_shape(shape)
        reference = _reference_tensor(backbone, condition)
        base_output = self._initialize_base(
            shape,
            reference,
            generator=generator,
            initial_noise=initial_noise,
        )
        trajectory = base_output.trajectory
        pre_terminal_log_prob = base_output.log_prob
        chain: list[torch.Tensor] | None = [] if return_chain else None
        step_count = self.local_config.num_inference_steps
        if not return_chain:
            composed = backbone.forward_uniform_chain(
                trajectory, condition, step_count=step_count, log_prob=pre_terminal_log_prob,
            )
            if composed is not None:
                return _PreTerminalSampleOutput(composed.trajectory, composed.log_prob, None)
        step_size = 1.0 / float(step_count)
        for index in range(step_count):
            time = torch.full(
                (shape[0],),
                float(index) / float(step_count),
                device=trajectory.device,
                dtype=trajectory.dtype,
            )
            output = backbone.step(
                trajectory,
                time,
                condition,
                step_size=step_size,
                log_prob=pre_terminal_log_prob,
            )
            trajectory = output.trajectory
            pre_terminal_log_prob = output.log_prob
            if chain is not None:
                chain.append(trajectory.detach().cpu())
        return _PreTerminalSampleOutput(
            trajectory=trajectory,
            log_prob=pre_terminal_log_prob,
            chain=chain,
        )

    def sample_reparameterized_with_log_prob(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
        return_chain: bool = False,
    ) -> ReparameterizedDensitySampleOutput:
        """Sample with the continuous-real terminal change-of-variables.

        Args:
            backbone: Invertible forward local-map capability.
            shape: Positive action trajectory shape ``(B,Tp,Da)``.
            condition: Batch-aligned backbone condition.
            generator: Optional caller-owned generator for one base draw.
            initial_noise: Optional explicit standard coordinates; when given,
                the generator is not advanced.
            return_chain: Whether to retain detached CPU intermediate states.

        Returns:
            Final actions, real sampled-action log probability ``(B,)``, the
            optional forward chain, and typed terminal diagnostics. This API
            never invokes an inverse or fixed-action log_prob.
        """

        local_backbone = _require_local_backbone(backbone)
        if (
            self.local_config.sampling_execution == "compile_native"
            and not torch.is_grad_enabled() and not return_chain
            and type(self.local_config.base) is StandardNormalActionBaseConfig
            and type(self.local_config.terminal_map) is TanhActionTerminalMapConfig
        ):
            _validate_sample_shape(shape)
            reference = _reference_tensor(local_backbone, condition)
            if reference.dtype in (torch.float32, torch.float64) and not torch.is_autocast_enabled(reference.device.type):
                # This is the only RNG draw even if the optional capability
                # declines the call: ordinary execution reuses initial_noise.
                if initial_noise is None:
                    initial_noise = torch.randn(
                        shape, dtype=reference.dtype, device=reference.device, generator=generator,
                    )
                if (initial_noise.shape != shape or initial_noise.dtype != reference.dtype
                        or initial_noise.device != reference.device):
                    raise ValueError("initial_noise shape/dtype/device must match requested backbone input")
                executor = local_backbone.tensor_uniform_chain_executor(initial_noise)
                if executor is not None:
                    if self._native_execution is None or self._native_execution.executor is not executor:
                        self._native_execution = NativeFlowExecution(
                            executor, cudagraphs=self.local_config.sampling_cudagraphs,
                            backend=self._native_compile_backend,
                        )
                    compiled = self._native_execution.sample(
                        initial_noise, condition, step_count=self.local_config.num_inference_steps,
                    )
                    if compiled is not None:
                        return compiled
        pre_terminal = self._sample_pre_terminal_chain(
            local_backbone,
            shape,
            condition,
            generator=generator,
            initial_noise=initial_noise,
            return_chain=return_chain,
        )
        terminal = self.action_terminal_map.forward_reparameterized(
            pre_terminal.trajectory
        )
        require_same_shape(
            terminal.trajectory,
            pre_terminal.trajectory,
            "terminal_output.trajectory",
            "pre_terminal.trajectory",
        )
        if (
            terminal.trajectory.dtype != pre_terminal.trajectory.dtype
            or terminal.trajectory.device != pre_terminal.trajectory.device
        ):
            raise ValueError(
                "terminal_output.trajectory must preserve pre-terminal dtype/device."
            )
        _require_per_sample_density(
            terminal.real_forward_log_det,
            shape[0],
            "terminal_output.real_forward_log_det",
        )
        if (
            terminal.real_forward_log_det.dtype != terminal.trajectory.dtype
            or terminal.real_forward_log_det.device != terminal.trajectory.device
        ):
            raise ValueError(
                "terminal_output.real_forward_log_det must share trajectory dtype/device."
            )
        _require_finite(terminal.trajectory, "terminal_output.trajectory")
        _require_finite(
            terminal.real_forward_log_det,
            "terminal_output.real_forward_log_det",
        )
        for name, diagnostic in (
            ("terminal_canonical_mismatch_count", terminal.canonical_mismatch_count),
            ("terminal_endpoint_surrogate_count", terminal.endpoint_surrogate_count),
            (
                "terminal_canonical_mismatch_max_abs_input",
                terminal.canonical_mismatch_max_abs_input,
            ),
        ):
            if diagnostic is not None:
                if diagnostic.ndim != 1 or diagnostic.shape[0] != shape[0]:
                    raise ValueError(
                        f"{name} must have shape ({shape[0]},), got {tuple(diagnostic.shape)}."
                    )
                if diagnostic.device != terminal.trajectory.device:
                    raise ValueError(f"{name} must share the trajectory device.")
                if name.endswith("_count"):
                    if diagnostic.dtype != torch.int64:
                        raise ValueError(f"{name} must use torch.int64 count dtype.")
                elif diagnostic.dtype != terminal.trajectory.dtype:
                    raise ValueError(f"{name} must share the trajectory dtype.")
                _require_finite(diagnostic, name)
                if bool((diagnostic < 0).any().item()):
                    raise ValueError(f"{name} must be non-negative.")
        real_action_log_prob = (
            pre_terminal.log_prob - terminal.real_forward_log_det
        )
        _require_finite(real_action_log_prob, "real_action_log_prob")
        chain = pre_terminal.chain
        if (
            chain is not None
            and not isinstance(
                self.local_config.terminal_map,
                IdentityActionTerminalMapConfig,
            )
        ):
            chain.append(terminal.trajectory.detach().cpu())
        return ReparameterizedDensitySampleOutput(
            trajectory=terminal.trajectory,
            real_action_log_prob=real_action_log_prob,
            chain=chain,
            pre_terminal_log_prob=pre_terminal.log_prob,
            pre_terminal_trajectory=pre_terminal.trajectory,
            terminal_real_forward_log_det=terminal.real_forward_log_det,
            terminal_canonical_mismatch_count=terminal.canonical_mismatch_count,
            terminal_endpoint_surrogate_count=terminal.endpoint_surrogate_count,
            terminal_canonical_mismatch_max_abs_input=(
                terminal.canonical_mismatch_max_abs_input
            ),
        )

    def log_prob(
        self,
        backbone: ActionBackbone,
        trajectory: torch.Tensor,
        condition: Condition,
    ) -> torch.Tensor:
        """Return arbitrary deployed normalized-action density by inverse chaining.

        Args:
            backbone: Macroscopically invertible local-map backbone that also
                provides the optional explicit ``inverse_step`` operation.
            trajectory: Arbitrary floating normalized action trajectory
                ``(B,Tp,Da)``. With a tanh terminal map every element must be
                strictly inside ``(-1,1)``.
            condition: Condition used by every inverse local step.

        Returns:
            Exact per-sample density ``(B,)`` under the discrete local-map
            chain.

        Raises:
            NotImplementedError: If the backbone supports forward sampled-action
                density but does not implement arbitrary-action inverse chaining.
        """

        local_backbone = _require_local_backbone(backbone)
        _validate_sample_shape(torch.Size(trajectory.shape))
        if not trajectory.is_floating_point():
            raise ValueError(f"trajectory must use a floating dtype, got {trajectory.dtype}.")
        batch_size = trajectory.shape[0]
        inverse_log_det_sum = torch.zeros(batch_size, device=trajectory.device, dtype=trajectory.dtype)
        current = trajectory
        if not isinstance(self.local_config.terminal_map, IdentityActionTerminalMapConfig):
            terminal_output = self.action_terminal_map.inverse(current)
            require_same_shape(
                terminal_output.trajectory,
                current,
                "terminal_output.trajectory",
                "trajectory",
            )
            _require_per_sample_density(
                terminal_output.log_det,
                batch_size,
                "terminal_output.log_det",
            )
            current = terminal_output.trajectory
            inverse_log_det_sum = inverse_log_det_sum + terminal_output.log_det
        return self._inverse_pre_terminal_log_prob(
            local_backbone,
            current,
            condition,
            inverse_log_det_sum=inverse_log_det_sum,
        )

    def log_prob_pre_terminal(
        self,
        backbone: ActionBackbone,
        trajectory: torch.Tensor,
        condition: Condition,
    ) -> torch.Tensor:
        """Score a fixed sampled coordinate before the terminal action map.

        Args:
            backbone: Macroscopically invertible local-map backbone providing
                ``inverse_step`` for every finite Flow step.
            trajectory: Actual collection-time pre-terminal coordinates with
                floating shape ``(B,Tp,Da)``. They must be retained from the
                forward sample rather than reconstructed from bounded actions.
            condition: Batch-aligned condition used by every inverse local step.

        Returns:
            Differentiable per-sample Flow density ``(B,)`` in pre-terminal
            coordinates. A fixed terminal-map Jacobian is intentionally absent
            because it cancels from PPO old/new likelihood ratios evaluated at
            this same retained coordinate.

        Raises:
            TypeError, ValueError, NotImplementedError: If the backbone or
                tensors violate the invertible fixed-coordinate contract.
        """

        local_backbone = _require_local_backbone(backbone)
        _validate_sample_shape(torch.Size(trajectory.shape))
        if not trajectory.is_floating_point():
            raise ValueError(f"trajectory must use a floating dtype, got {trajectory.dtype}.")
        return self._inverse_pre_terminal_log_prob(
            local_backbone,
            trajectory,
            condition,
            inverse_log_det_sum=trajectory.new_zeros((trajectory.shape[0],)),
        )

    def _inverse_pre_terminal_log_prob(
        self,
        backbone: InvertibleActionMapBackbone,
        trajectory: torch.Tensor,
        condition: Condition,
        *,
        inverse_log_det_sum: torch.Tensor,
    ) -> torch.Tensor:
        """Invert local Flow steps from a validated pre-terminal coordinate."""

        batch_size = trajectory.shape[0]
        current = trajectory
        step_count = self.local_config.num_inference_steps
        step_size = 1.0 / float(step_count)
        for index in reversed(range(step_count)):
            time = torch.full(
                (batch_size,),
                float(index) / float(step_count),
                device=trajectory.device,
                dtype=trajectory.dtype,
            )
            try:
                output = backbone.inverse_step(
                    current,
                    time,
                    condition,
                    step_size=step_size,
                    log_prob=torch.zeros_like(inverse_log_det_sum),
                )
            except NotImplementedError as error:
                raise NotImplementedError(
                    "InvertibleFlowMatchingProcess.log_prob() evaluates arbitrary actions and requires "
                    f"{type(backbone).__name__}.inverse_step(); sampled-action probability from "
                    "sample_with_log_prob() remains available without an explicit inverse."
                ) from error
            current = output.trajectory
            inverse_log_det_sum = inverse_log_det_sum + output.log_det
        return self.action_base.log_prob(current) + inverse_log_det_sum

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
        """Generate actions by the forward chain without represented density.

        Args:
            backbone: Invertible local-map capability used for every step.
            shape: Positive action shape ``(B,Tp,Da)``.
            condition: Per-batch condition with a matching global width.
            generator: Optional caller-owned generator for the single base
                coordinate draw.
            return_chain: Whether to include detached CPU intermediate states.

        Returns:
            A no-grad :class:`SampleOutput` with full trajectory shape
            ``(B,Tp,Da)`` and forward sampling diagnostics. This ordinary
            deployment path never invokes ``inverse_step`` and does not claim
            a represented-action log probability.
        """

        local_backbone = _require_local_backbone(backbone)
        output = self._sample_forward_chain(
            local_backbone,
            shape,
            condition,
            generator=generator,
            initial_noise=None,
            return_chain=return_chain,
        )
        return self._as_sample_output(output)

    @torch.no_grad()
    def sample_velocity_euler_from_initial_noise(
        self, backbone: ActionBackbone, initial_noise: torch.Tensor,
        condition: Condition, *, return_chain: bool = False,
    ) -> SampleOutput:
        """Integrate the instantaneous velocity for forward-only evaluation.

        Args:
            backbone: Local-map capability exposing instantaneous velocity.
            initial_noise: Floating standard Gaussian coordinates ``(B,Tp,Da)``
                matching the backbone device/dtype. No random draw is made.
            condition: Batch-aligned encoded observations.
            return_chain: Retain CPU states after each Euler step and terminal.
        Returns:
            Native-precision actions after K explicit updates at k/K and one
            terminal map. No invertibility or exact-density claim is made.
        """
        _validate_sample_shape(initial_noise.shape)
        local_backbone = _require_local_backbone(backbone)
        _validate_initial_noise(initial_noise, initial_noise.shape, _reference_tensor(local_backbone, condition))
        trajectory = self.action_base.from_standard_noise(initial_noise).trajectory
        chain: list[torch.Tensor] | None = [] if return_chain else None
        steps = self.local_config.num_inference_steps
        dt = 1.0 / steps
        for index in range(steps):
            time = torch.full((trajectory.shape[0],), index * dt,
                              dtype=trajectory.dtype, device=trajectory.device)
            velocity = local_backbone.velocity(trajectory, time, condition)
            require_same_shape(velocity, trajectory, "velocity", "trajectory")
            _require_finite(velocity, "Euler velocity")
            trajectory = trajectory + dt * velocity
            _require_finite(trajectory, "Euler trajectory")
            if chain is not None:
                chain.append(trajectory.detach().cpu())
        trajectory = self.action_terminal_map.forward(trajectory).trajectory
        _require_finite(trajectory, "Euler terminal trajectory")
        if chain is not None:
            chain.append(trajectory.detach().cpu())
        return SampleOutput(trajectory=trajectory, chain=chain, metrics={
            "eval/sample_steps": float(steps), "eval/sampler_velocity_euler": 1.0,
            "eval/represented_action_density_requested": 0.0,
            "eval/represented_action_density_exact": 0.0,
        })

    @torch.no_grad()
    def sample_evaluation(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        return_chain: bool = False,
    ) -> SampleOutput:
        """Generate evaluation actions through the forward-only deployment path.

        Args:
            backbone: Invertible forward local-map capability used per step.
            shape: Positive action trajectory shape ``(B,Tp,Da)``.
            condition: Batch-aligned evaluation condition.
            generator: Optional caller-owned base-coordinate random stream.
            return_chain: Whether to retain detached CPU intermediate states.

        Returns:
            Strictly deployed actions and forward diagnostics without requesting
            or exposing represented-action density.
        """

        return self.sample(
            backbone,
            shape,
            condition,
            generator=generator,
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
        """Run the forward-only finite-map chain from Gaussian coordinates.

        Args:
            backbone: Invertible local-map capability used for every step.
            initial_noise: Finite floating standard Gaussian coordinates with
                complete shape ``(B,Tp,Da)`` on the backbone dtype/device.
            condition: Per-batch condition used by all deterministic maps.
            return_chain: Whether to retain detached CPU intermediate states.

        Returns:
            A public :class:`SampleOutput` with the same trajectory, chain,
            and forward-only metrics semantics as :meth:`sample`. No RNG is
            consumed and no represented-action density is requested.
        """

        local_backbone = _require_local_backbone(backbone)
        output = self._sample_forward_chain(
            local_backbone,
            torch.Size(initial_noise.shape),
            condition,
            generator=None,
            initial_noise=initial_noise,
            return_chain=return_chain,
        )
        return self._as_sample_output(output)

    def _as_sample_output(self, output: _ForwardSampleOutput) -> SampleOutput:
        """Expose forward output without making a represented-density claim.

        Args:
            output: Internal forward-chain sample with pre-terminal density
                retained only as an explicitly named diagnostic.

        Returns:
            Public sample with full trajectory, optional chain, and stable
            numeric metrics. ``represented_action_density_requested=0`` makes
            explicit that no returned metric is the deployed action density.
        """

        metrics: dict[str, torch.Tensor | float | int] = {
            "eval/sample_steps": float(self.local_config.num_inference_steps),
            "eval/pre_squash_log_prob_mean": output.pre_terminal_log_prob.mean(),
            "eval/represented_action_density_requested": 0.0,
            "eval/represented_action_density_exact": 0.0,
        }
        if output.terminal_log_det is not None:
            metrics["eval/terminal_map_steps"] = 1.0
            metrics["eval/terminal_log_abs_det_mean"] = output.terminal_log_det.mean()
        if output.terminal_numerical_surrogate_count is not None:
            count = output.terminal_numerical_surrogate_count.sum()
            metrics["eval/terminal_numerical_surrogate_count"] = count
            metrics["eval/terminal_numerical_surrogate_fraction"] = count / float(
                output.trajectory.numel()
            )
            maximum = output.terminal_numerical_surrogate_max_abs_input
            if maximum is None:
                raise AssertionError("terminal numerical-surrogate maximum is missing.")
            metrics["eval/terminal_numerical_surrogate_max_abs_input"] = maximum.max()
            metrics["eval/terminal_density_recomputed_for_surrogate"] = 0.0
        return SampleOutput(trajectory=output.trajectory, chain=output.chain, metrics=metrics)

    def _initialize_base(
        self,
        shape: torch.Size,
        reference: torch.Tensor,
        *,
        generator: torch.Generator | None,
        initial_noise: torch.Tensor | None,
    ) -> ActionBaseOutput:
        """Create base coordinates from one standard-noise draw or supplied ``z``.

        Args:
            shape: Positive action shape ``(B,Tp,Da)``.
            reference: Backbone parameter/buffer defining output dtype/device.
            generator: Optional generator for the one ``torch.randn`` call.
            initial_noise: Optional caller-provided standard Gaussian
                coordinates ``z`` with exactly ``shape``; supplying it does
                not consume generator state.

        Returns:
            Selected-base coordinates ``x0`` and exact per-sample base log
            probability with shape ``(B,)``.
        """

        if initial_noise is None:
            standard_noise = torch.randn(
                shape,
                device=reference.device,
                dtype=reference.dtype,
                generator=generator,
            )
        else:
            _validate_initial_noise(initial_noise, shape, reference)
            standard_noise = initial_noise
        output = self.action_base.from_standard_noise(standard_noise)
        _require_per_sample_density(output.log_prob, shape[0], "base.log_prob")
        _require_finite(output.trajectory, "base.trajectory")
        _require_finite(output.log_prob, "base.log_prob")
        return output


def _require_local_backbone(backbone: ActionBackbone) -> InvertibleActionMapBackbone:
    """Narrow the public process dependency to the local-map capability.

    Args:
        backbone: Public action-backbone interface supplied by the policy.

    Returns:
        The same object narrowed to the invertible local-map capability.

    Raises:
        TypeError: If the supplied backbone cannot execute finite local maps.
    """

    if not isinstance(backbone, InvertibleActionMapBackbone):
        raise TypeError(
            f"InvertibleFlowMatchingProcess requires a InvertibleActionMapBackbone, got {type(backbone).__name__}."
        )
    return backbone


def _reference_tensor(backbone: InvertibleActionMapBackbone, condition: Condition) -> torch.Tensor:
    """Find the dtype/device reference used for process-created tensors.

    Args:
        backbone: Local-map backbone whose first parameter or buffer is used.
        condition: Fallback condition containing a global tensor.

    Returns:
        A tensor defining the device and dtype for process-created state.

    Raises:
        ValueError: If neither the backbone nor condition exposes a reference.
    """

    parameter = next(backbone.parameters(), None)
    if parameter is not None:
        return parameter
    buffer = next(backbone.buffers(), None)
    if buffer is not None:
        return buffer
    if condition.global_cond is not None:
        return condition.global_cond
    raise ValueError("Cannot infer local-flow dtype/device from backbone or condition.")


def _validate_sample_shape(shape: torch.Size) -> None:
    """Require the action trajectory shape ``(B,Tp,Da)``.

    Args:
        shape: Candidate batch, prediction-horizon, and action-width shape.

    Returns:
        ``None`` when all three dimensions are positive.

    Raises:
        ValueError: If rank is not three or any dimension is non-positive.
    """

    if len(shape) != 3 or any(size <= 0 for size in shape):
        raise ValueError(f"shape must contain positive (B,Tp,Da) dimensions, got {tuple(shape)}.")


def _validate_initial_noise(
    initial_noise: torch.Tensor,
    shape: torch.Size,
    reference: torch.Tensor,
) -> None:
    """Require caller-provided standard Gaussian coordinates to match state.

    Args:
        initial_noise: Caller-provided standard Gaussian coordinates ``z``
            with shape ``(B,Tp,Da)``.
        shape: Required positive action shape ``(B,Tp,Da)``.
        reference: Backbone tensor defining required dtype and device.

    Returns:
        ``None`` after validating shape, floating dtype/device, and finite
        values.  The tensor is not copied or modified.
    """

    if initial_noise.shape != shape:
        raise ValueError(f"initial_noise must have shape {tuple(shape)}, got {tuple(initial_noise.shape)}.")
    if initial_noise.dtype != reference.dtype:
        raise ValueError(
            f"initial_noise dtype must match backbone reference: expected {reference.dtype}, got {initial_noise.dtype}."
        )
    if initial_noise.device != reference.device:
        raise ValueError(
            f"initial_noise device must match backbone reference: expected {reference.device}, got {initial_noise.device}."
        )
    if not initial_noise.is_floating_point():
        raise ValueError(f"initial_noise must use a floating dtype, got {initial_noise.dtype}.")
    if not bool(torch.isfinite(initial_noise).all().item()):
        raise ValueError("initial_noise must contain only finite values.")


def _straight_path_metrics(
    time: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor | float | int]:
    """Build the stable scalar metrics shared by analytic and finite CFM.

    Args:
        time: Per-item grid or continuous flow times with shape ``(B,)``.
        prediction: Predicted velocity/difference quotient with shape
            ``(B,Tp,Da)``.
        target: Straight-path target velocity with shape ``(B,Tp,Da)``.

    Returns:
        Numeric tensor metrics containing time mean, prediction norm, and
        target norm under the repository's existing ``process/*`` names.
    """

    return {
        "process/time_mean": time.mean(),
        "process/velocity_norm": target.norm(dim=-1).mean(),
        "process/pred_norm": prediction.norm(dim=-1).mean(),
        "process/target_norm": target.norm(dim=-1).mean(),
    }


def _require_per_sample_density(value: torch.Tensor, batch_size: int, name: str) -> None:
    """Require one local-map density tensor to have shape ``(B,)``.

    Args:
        value: Candidate density tensor.
        batch_size: Expected batch dimension.
        name: Field name used in the validation error.

    Returns:
        ``None`` after confirming shape and floating dtype.

    Raises:
        ValueError: If shape or dtype does not match the density contract.
    """

    if value.ndim != 1 or value.shape[0] != batch_size:
        raise ValueError(f"{name} must have shape ({batch_size},), got {tuple(value.shape)}.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must use a floating dtype, got {value.dtype}.")


def _require_finite(value: torch.Tensor, name: str) -> None:
    """Require all values in a process intermediate tensor to be finite.

    Args:
        value: Tensor whose numerical values are checked.
        name: Field name used in the validation error.

    Returns:
        ``None`` when every element is finite.

    Raises:
        ValueError: If any element is NaN or infinite.
    """

    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


__all__ = [
    "DensitySampleOutput",
    "InvertibleFlowMatchingConfig",
    "InvertibleFlowMatchingProcess",
    "InvertibleTrainingMode",
    "ReparameterizedDensitySampleOutput",
]
