"""Opt-in no-grad native sampling through an abstract tensor-chain capability."""

from __future__ import annotations

from collections.abc import Callable

import torch

from dp_modified.backbones.invertible_action_map import TensorUniformChainExecutor
from dp_modified.core.density import standard_normal_log_prob
from dp_modified.core.types import Condition
from dp_modified.processes.action_terminal_map import _tanh_forward_tensor
from dp_modified.processes.base import ReparameterizedDensitySampleOutput


SampleTensors = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]
SampleCore = Callable[[torch.Tensor, torch.Tensor, int, tuple[torch.Tensor, ...]], SampleTensors]


class NativeFlowExecution:
    """Transient compiled standard-normal/tanh sampler with caller-owned outputs.

    The process owns this ordinary Python object, never network parameters.
    Its cache must be discarded on process copy/serialization. Gradient-enabled
    sampling uses the ordinary process, including its existing density ledger.
    """

    def __init__(
        self, executor: TensorUniformChainExecutor, *, cudagraphs: bool,
        backend: str = "inductor",
    ) -> None:
        """Bind a pure chain capability and compile its complete native sampler.

        Args:
            executor: Abstract backbone-owned chain capability.
            cudagraphs: Enable CUDA graph replay, with owned output clones.
            backend: Compiler backend; CPU verification may use ``aot_eager``.

        Returns:
            None. Compilation is lazy until the first supported sample.
        """
        self.executor = executor
        self.cudagraphs = cudagraphs
        options: dict[str, str | int | bool] | None = (
            {"triton.cudagraphs": cudagraphs, "compile_threads": 1}
            if backend == "inductor" else None
        )
        self._sample: SampleCore = torch.compile(
            self._tensor_sample, backend=backend, fullgraph=True,
            dynamic=False, options=options,
        )

    def _tensor_sample(
        self, noise: torch.Tensor, global_cond: torch.Tensor, step_count: int,
        auxiliary: tuple[torch.Tensor, ...],
    ) -> SampleTensors:
        """Compute the complete native sample and aggregate numerical validity.

        Args:
            noise: Standard coordinates ``(B,Tp,Da)``, float32/float64.
            global_cond: Matching prepared condition ``(B,Dc)``.
            step_count: Positive static chain length.
            auxiliary: Fresh backbone-owned tensors for this call.

        Returns:
            Action, real logp, pre-terminal action/logp, real terminal logdet,
            mismatch/endpoint counts, mismatch maximum and scalar bool validity.
        """
        base_logp = standard_normal_log_prob(noise)
        valid = torch.isfinite(noise).all() & torch.isfinite(base_logp).all()
        pre, pre_logp, _, chain_valid = self.executor.forward_tensor(
            noise, global_cond, base_logp, step_count, auxiliary,
        )
        valid = valid & chain_valid & torch.isfinite(pre).all() & torch.isfinite(pre_logp).all()
        terminal = _tanh_forward_tensor(pre)
        logp = pre_logp - terminal.real_forward_log_det
        for value in (
            terminal.trajectory, terminal.canonical_log_det, terminal.real_forward_log_det,
            terminal.numerical_surrogate_max_abs_input,
            terminal.canonical_mismatch_max_abs_input,
            terminal.canonical_mismatch_count, terminal.endpoint_surrogate_count, logp,
        ):
            valid = valid & torch.isfinite(value).all()
        for value in (
            terminal.canonical_mismatch_count, terminal.endpoint_surrogate_count,
            terminal.canonical_mismatch_max_abs_input,
        ):
            valid = valid & (value >= 0).all()
        return (
            terminal.trajectory, logp, pre, pre_logp, terminal.real_forward_log_det,
            terminal.canonical_mismatch_count, terminal.endpoint_surrogate_count,
            terminal.canonical_mismatch_max_abs_input, valid,
        )

    def sample(
        self, noise: torch.Tensor, condition: Condition, *, step_count: int,
    ) -> ReparameterizedDensitySampleOutput | None:
        """Prepare live inputs and return checked, owned native sample tensors.

        Args:
            noise: Standard coordinates ``(B,Tp,Da)`` matching the backbone.
            condition: Public batch-aligned condition.
            step_count: Positive number of uniform finite steps.

        Returns:
            Typed sample with ``chain=None``, or None to request the ordinary
            process using the same noise draw. Numerical failures raise.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("compiled native sampling requires disabled autograd")
        prepared = self.executor.prepare_inputs(noise, condition, step_count=step_count)
        if prepared is None:
            return None
        global_cond, auxiliary = prepared
        if self.cudagraphs and noise.is_cuda:
            torch.compiler.cudagraph_mark_step_begin()
        result = self._sample(noise, global_cond, step_count, auxiliary)
        if not bool(result[-1].item()):
            raise ValueError("compiled native sample has nonfinite base/map/terminal/density or invalid geometry")
        # Captured buffers belong to the graph. All public fields must survive
        # another collection call, a parameter update and checkpoint reload.
        values = tuple(value.clone() for value in result[:-1]) if self.cudagraphs else result[:-1]
        action, logp, pre, pre_logp, terminal_ld, mismatch_count, endpoint_count, maximum = values
        for value in (action, pre):
            if value.shape != noise.shape or value.dtype != noise.dtype or value.device != noise.device:
                raise ValueError("compiled action violates shape/dtype/device contract")
        for value in (logp, pre_logp, terminal_ld, maximum):
            if value.shape != (noise.shape[0],) or value.dtype != noise.dtype or value.device != noise.device:
                raise ValueError("compiled density/diagnostic violates tensor contract")
        for value in (mismatch_count, endpoint_count):
            if value.shape != (noise.shape[0],) or value.dtype != torch.int64 or value.device != noise.device:
                raise ValueError("compiled count violates tensor contract")
        return ReparameterizedDensitySampleOutput(
            trajectory=action, real_action_log_prob=logp, chain=None,
            pre_terminal_log_prob=pre_logp, pre_terminal_trajectory=pre,
            terminal_real_forward_log_det=terminal_ld,
            terminal_canonical_mismatch_count=mismatch_count,
            terminal_endpoint_surrogate_count=endpoint_count,
            terminal_canonical_mismatch_max_abs_input=maximum,
        )
