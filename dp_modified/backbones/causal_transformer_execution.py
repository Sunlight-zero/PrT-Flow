"""Tensor-only finite-step execution for exact causal Transformer backbones."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING, Literal

import torch

from dp_modified.backbones.invertible_action_map import (
    InvertibleMapOutput, TensorUniformChainExecutor, _validate_invertible_action_map_inputs,
)
from dp_modified.backbones.rqs_kernels import rqs_forward_tensor_with_validity
from dp_modified.backbones.scalar_maps import StepParameterizedRationalQuadraticSplineScalarMap
from dp_modified.core.types import Condition

if TYPE_CHECKING:
    from dp_modified.backbones.orthogonal_causal_transformer import OrthogonalCausalTransformerActionBackbone

ForwardExecution = Literal["standard", "eager", "compile_step", "compile_chain"]
JTTForwardExecution = ForwardExecution | Literal["compile_step_cudagraphs"]
TensorResult = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
ChainResult = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
Rotations = tuple[torch.Tensor, ...]
StepCore = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Rotations, torch.Tensor], TensorResult]
ChainCore = Callable[[torch.Tensor, torch.Tensor, Rotations, torch.Tensor, int, torch.Tensor], ChainResult]


class CausalTransformerChainExecutor(TensorUniformChainExecutor):
    """Transient callables sharing the actor's modules without registering them.

    No sampled tensors are retained between calls. The owning backbone drops
    this object when copied or serialized, so compiled closures never bind a
    copied policy to another actor's parameters.
    """

    def __init__(self, actor: OrthogonalCausalTransformerActionBackbone, *, backend: str = "inductor") -> None:
        """Bind an actor and optional internal compiler backend; return None.

        Args:
            actor: Strict-causal rate-RQS actor.
            backend: Compiler backend; tests may inject ``aot_eager``.
        """
        if type(actor.scalar_map) is not StepParameterizedRationalQuadraticSplineScalarMap:
            raise TypeError("accelerated Transformer execution requires rate-RQS")
        self.actor = actor
        self.scalar = actor.scalar_map
        self._run_step: StepCore = self._step_core
        self._run_chain: ChainCore = self._chain_core
        options: dict[str, str | int | bool] | None = (
            {"triton.cudagraphs": actor.forward_execution == "compile_step_cudagraphs", "compile_threads": 1}
            if backend == "inductor" else None
        )
        if actor.forward_execution in ("compile_step", "compile_step_cudagraphs", "compile_chain"):
            self._run_step = torch.compile(
                self._step_core, backend=backend, fullgraph=True, dynamic=False, options=options,
            )
        if actor.forward_execution == "compile_chain":
            self._run_chain = torch.compile(
                self._chain_core, backend=backend, fullgraph=True, dynamic=False, options=options,
            )

    def _step_core(
        self, flat: torch.Tensor, global_cond: torch.Tensor, time: torch.Tensor,
        fraction: torch.Tensor, rotations: Rotations, log_prob: torch.Tensor,
    ) -> TensorResult:
        """Map (B,d) scalars and return values, (B,) logdet, scalar bool validity.

        Args:
            flat: Floating rotated-source coordinates ``(B,d)``.
            global_cond: Matching condition ``(B,Dc)``.
            time: Matching flow times ``(B,)``.
            fraction: Matching scalar head step in ``[0,1]``.
            rotations: One differentiable ``(d,d)`` SO(d) frame per head.
            log_prob: Matching ``(B,)`` reference for density allocation.

        Returns:
            Mapped coordinates, accumulated log determinant and one numerical
            validity flag; no host synchronization or data-dependent branch.
        """
        valid = torch.isfinite(flat).all() & torch.isfinite(global_cond).all() & torch.isfinite(time).all()
        applied_log_det = torch.zeros_like(log_prob)
        scalar = self.scalar
        for head, matrix in zip(self.actor.heads, rotations, strict=True):
            y = flat @ matrix.transpose(0, 1)
            raw: torch.Tensor = head.raw_parameters(
                y, time, global_cond, transformer_decoder=self.actor.shared_transformer_decoder,
            )
            bounded = scalar.rate_bound * torch.tanh(raw / scalar.rate_bound)
            values, log_derivative, scalar_valid = rqs_forward_tensor_with_validity(
                y, fraction * bounded, bins=scalar.bins, tail_bound=scalar.tail_bound,
                min_bin_width=scalar.min_bin_width, min_bin_height=scalar.min_bin_height,
                min_derivative=scalar.min_derivative, max_log_derivative=scalar.max_log_derivative,
                endpoint_derivatives=scalar.endpoint_derivatives,
            )
            valid = valid & torch.isfinite(y).all() & torch.isfinite(raw).all() & scalar_valid
            flat = values @ matrix
            applied_log_det = applied_log_det + log_derivative.sum(dim=1)
        valid = valid & torch.isfinite(flat).all() & torch.isfinite(applied_log_det).all()
        return flat, applied_log_det, valid

    def prepare_inputs(
        self, trajectory: torch.Tensor, condition: Condition, *, step_count: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None:
        """Prepare current SO frames and finite-step controls for a pure chain.

        Args:
            trajectory: Floating ``(B,Tp,Da)`` starting coordinates.
            condition: Matching global condition, padded by the backbone.
            step_count: Positive uniform step count K.

        Returns:
            Validated condition and fresh frames followed by scalar fraction;
            None requests ordinary execution for zero steps or autocast.
        """
        if not isinstance(step_count, int) or isinstance(step_count, bool) or step_count <= 0:
            raise ValueError("step_count must be a positive integer")
        if torch.is_autocast_enabled(trajectory.device.type):
            return None
        actor = self.actor
        fraction_value = actor.head_step_scale / step_count
        if not math.isfinite(fraction_value) or not 0.0 <= fraction_value <= 1.0:
            raise ValueError("finite homotopy fraction must be in [0,1]")
        if fraction_value == 0.0:
            return None
        inputs = _validate_invertible_action_map_inputs(
            trajectory, trajectory.new_zeros((trajectory.shape[0],)), actor._padded_condition(condition),
            action_dim=actor.action_dim, prediction_horizon=actor.prediction_horizon,
            global_cond_dim=actor.condition_width,
        )
        rotations = tuple(matrix for matrix, _ in actor.rotations())
        return inputs.global_cond, (*rotations, trajectory.new_tensor(fraction_value))

    def _execute_step(
        self, flat: torch.Tensor, global_cond: torch.Tensor, time: torch.Tensor,
        fraction: torch.Tensor, rotations: Rotations, log_prob: torch.Tensor,
    ) -> TensorResult:
        """Run one step and own inference results outside CUDA Graph storage.

        Args:
            flat: Floating action coordinates ``(B,Tp*Da)``.
            global_cond: Matching floating condition ``(B,Dc)``.
            time: Matching floating flow times ``(B,)``.
            fraction: Matching floating scalar homotopy fraction.
            rotations: Differentiable floating ``(Tp*Da,Tp*Da)`` head frames.
            log_prob: Matching floating reference density ``(B,)``.

        Returns:
            Floating mapped coordinates ``(B,Tp*Da)``, floating logdet
            ``(B,)`` and scalar bool validity. No-grad CUDA Graph results
            have independent storage before another compiled step runs;
            autograd outputs retain their original backward lifecycle.
        """
        output, log_det, valid = self._run_step(flat, global_cond, time, fraction, rotations, log_prob)
        if self.actor.forward_execution == "compile_step_cudagraphs" and not torch.is_grad_enabled():
            return output.clone(), log_det.clone(), valid.clone()
        return output, log_det, valid

    def forward_tensor(
        self, trajectory: torch.Tensor, global_cond: torch.Tensor,
        log_prob: torch.Tensor, step_count: int, auxiliary: tuple[torch.Tensor, ...],
    ) -> ChainResult:
        """Execute the tensor-only uniform chain using prepared runtime tensors.

        Args:
            trajectory: Floating initial actions ``(B,Tp,Da)``.
            global_cond: Matching prepared condition ``(B,Dc)``.
            log_prob: Matching initial density ``(B,)``.
            step_count: Positive static number of uniform steps.
            auxiliary: Per-head SO frames followed by scalar step fraction.

        Returns:
            Final actions, density, summed logdet and aggregate bool validity.
        """
        return self._chain_core(
            trajectory, global_cond, auxiliary[:-1], log_prob, step_count, auxiliary[-1],
            use_compiled_steps=False,
        )

    def _chain_core(
        self, trajectory: torch.Tensor, global_cond: torch.Tensor, rotations: Rotations,
        log_prob: torch.Tensor, step_count: int, fraction: torch.Tensor, *,
        use_compiled_steps: bool = True,
    ) -> ChainResult:
        """Compose a uniform chain and return trajectory, density, scalar validity.

        Args:
            trajectory: Floating ``(B,Tp,Da)`` starting coordinates.
            global_cond: Matching padded condition ``(B,Dc)``.
            rotations: Per-head differentiable ``(d,d)`` orthogonal frames.
            log_prob: Matching starting density ``(B,)``.
            step_count: Positive static number of steps on the unit interval.
            fraction: Validated matching scalar step times the head scale.
            use_compiled_steps: Reuse the training step callable when True;
                False exposes pure tensor steps for the outer sampling compiler.

        Returns:
            Final trajectory, density, summed logdet and numerical validity.
        """
        flat = trajectory.flatten(1)
        valid = torch.isfinite(log_prob).all()
        total_log_det = torch.zeros_like(log_prob)
        for index in range(step_count):
            time = trajectory.new_full((trajectory.shape[0],), index / step_count)
            # Outer sampling and whole-chain compilation trace pure steps;
            # ordinary training chains reuse the configured step callable.
            if not use_compiled_steps or self.actor.forward_execution == "compile_chain":
                flat, log_det, step_valid = self._step_core(flat, global_cond, time, fraction, rotations, log_prob)
            else:
                flat, log_det, step_valid = self._execute_step(flat, global_cond, time, fraction, rotations, log_prob)
            log_prob = log_prob - log_det
            total_log_det = total_log_det + log_det
            valid = valid & step_valid & torch.isfinite(log_prob).all()
        return flat.reshape_as(trajectory), log_prob, total_log_det, valid

    @staticmethod
    def _require_valid(valid: torch.Tensor) -> None:
        """Raise for a false scalar bool numerical status; otherwise return None."""
        if not bool(valid.item()):
            raise ValueError("exact Transformer map has invalid spline geometry or nonfinite intermediate/output")

    def step(
        self, trajectory: torch.Tensor, time: torch.Tensor, condition: Condition, *,
        step_size: float | torch.Tensor, log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Validate and execute one finite step, including training BC steps.

        Args:
            trajectory: Floating ``(B,Tp,Da)`` input.
            time: Matching scalar or ``(B,)`` flow time.
            condition: Public condition with matching global tensor ``(B,Dc)``.
            step_size: Matching scalar or Python float in ``[0,1]``.
            log_prob: Matching density ``(B,)``.

        Returns:
            Original-shaped trajectory and exact density/logdet ``(B,)``.
            Nondifferentiable zero steps return an exact identity.
        """
        actor = self.actor
        inputs = _validate_invertible_action_map_inputs(
            trajectory, time, actor._padded_condition(condition),
            action_dim=actor.action_dim, prediction_horizon=actor.prediction_horizon,
            global_cond_dim=actor.condition_width, step_size=step_size, log_prob=log_prob,
        )
        assert inputs.step_size is not None
        fraction = inputs.step_size * actor.head_step_scale
        # User-supplied scalar control values remain checked at the boundary.
        numeric_fraction = float(fraction.detach().item())
        if not math.isfinite(numeric_fraction) or not 0.0 <= numeric_fraction <= 1.0:
            raise ValueError("finite homotopy fraction must be in [0,1]")
        if not fraction.requires_grad and numeric_fraction == 0.0:
            return InvertibleMapOutput(trajectory, log_prob, torch.zeros_like(log_prob))
        rotations = tuple(matrix for matrix, _ in actor.rotations())
        flat, log_det, valid = self._execute_step(
            trajectory.flatten(1), inputs.global_cond, inputs.time, fraction, rotations, log_prob,
        )
        density = log_prob - log_det
        self._require_valid(valid & torch.isfinite(density).all())
        return InvertibleMapOutput(flat.reshape_as(trajectory), density, log_det)

    def forward_uniform_chain(
        self, trajectory: torch.Tensor, condition: Condition, *, step_count: int, log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Execute validated uniform steps with call-local differentiable frames.

        Args:
            trajectory: Floating starting chunk ``(B,Tp,Da)``.
            condition: Matching public global condition ``(B,Dc)``.
            step_count: Positive integer K, using h=1/K and times i/K.
            log_prob: Starting density ``(B,)`` with matching dtype/device.

        Returns:
            Final chunk and exact density/total forward log determinant.
            CUDA no-grad chains start a new generation before any compiled
            step. Callers must finish any pending training backward first.
        """
        if not isinstance(step_count, int) or isinstance(step_count, bool) or step_count <= 0:
            raise ValueError("step_count must be a positive integer")
        actor = self.actor
        inputs = _validate_invertible_action_map_inputs(
            trajectory, trajectory.new_zeros((trajectory.shape[0],)), actor._padded_condition(condition),
            action_dim=actor.action_dim, prediction_horizon=actor.prediction_horizon,
            global_cond_dim=actor.condition_width, step_size=1.0 / step_count, log_prob=log_prob,
        )
        assert inputs.step_size is not None
        fraction = inputs.step_size * actor.head_step_scale
        numeric_fraction = float(fraction.detach().item())
        if not math.isfinite(numeric_fraction) or not 0.0 <= numeric_fraction <= 1.0:
            raise ValueError("finite homotopy fraction must be in [0,1]")
        if not fraction.requires_grad and numeric_fraction == 0.0:
            return InvertibleMapOutput(trajectory, log_prob, torch.zeros_like(log_prob))
        if (self.actor.forward_execution == "compile_step_cudagraphs"
                and trajectory.is_cuda and not torch.is_grad_enabled()):
            # A preceding native sample explicitly advances the generation
            # counter. Canonical deployment must then advance it as well:
            # live actor gradient buffers may otherwise keep appending graph
            # nodes to the completed training path on every evaluation call.
            torch.compiler.cudagraph_mark_step_begin()
        rotations = tuple(matrix for matrix, _ in actor.rotations())
        output, density, total_log_det, valid = self._run_chain(
            trajectory, inputs.global_cond, rotations, log_prob, step_count, fraction,
        )
        self._require_valid(valid)
        return InvertibleMapOutput(output, density, total_log_det)


__all__ = ["CausalTransformerChainExecutor", "ForwardExecution", "JTTForwardExecution"]
