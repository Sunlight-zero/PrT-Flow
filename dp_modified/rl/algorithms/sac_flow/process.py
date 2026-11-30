"""SAC-Flow actor operations with explicit path or exact-action density."""

from __future__ import annotations

from dp_modified.core.numpy_types import NumpyArray

import math
from contextlib import nullcontext
from typing import Literal, Protocol

import numpy as np
import torch
from dp_modified.backbones.base import ActionBackbone
from dp_modified.backbones.invertible_action_map import InvertibleActionMapBackbone
from dp_modified.core.tensor_checks import require_action_trajectory, require_same_shape
from dp_modified.core.types import Condition, LossOutput, ObsBatch
from dp_modified.data.normalizer import Normalizer
from dp_modified.processes.sac_flow_matching import SACFlowMatchingProcess
from dp_modified.processes.base import GenerativeProcess
from dp_modified.processes.invertible_flow_matching import InvertibleFlowMatchingProcess
from dp_modified.rl.actors.exact_flow import ExactFlowActionDistribution


class SACFlowConditionEncoder(Protocol):
    """Canonical policy condition-encoding seam used by SAC-Flow."""

    def __call__(
        self,
        obs: ObsBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> Condition:
        """Normalize and encode batch/time-leading observations."""

        ...


class SACFlowActorOperator:
    """Own SAC likelihood, BC, and collection behavior outside policy state."""

    def __init__(
        self,
        process: GenerativeProcess,
        *,
        actor_type: Literal["flow_g", "flow_t", "exact_action"],
        offline_noise_std: float,
        online_noise_std: float,
        tanh_epsilon: float = 1.0e-6,
        condition_encoder: SACFlowConditionEncoder | None = None,
        exact_distribution: ExactFlowActionDistribution | None = None,
        offline_bc_mode: Literal["velocity", "finite_step"] = "velocity",
        offline_bc_target_space: Literal["action", "terminal_preimage"] = "action",
        action_scale: torch.Tensor | None = None,
        action_bias: torch.Tensor | None = None,
    ) -> None:
        """Bind algorithm operations to one canonical Flow Matching process.

        Args:
            process: Canonical policy process supplying sampler settings.
            actor_type: Flow-G/T path sampler or explicit exact-action adapter.
            offline_noise_std: Transition noise used by offline actor updates.
            online_noise_std: Transition noise used by online actor updates.
            tanh_epsilon: Numerical epsilon in the tanh Jacobian correction.
            condition_encoder: Canonical policy callback. When supplied, raw
                observation tensors are converted to ``ObsBatch`` with shape
                ``(B,To,D)`` and passed through the policy Normalizer and
                encoder before actor execution. ``None`` is retained only for
                small legacy algorithm-unit fixtures that already supply a
                :class:`Condition` directly.
            exact_distribution: Optional terminal-density adapter. It replaces
                sampling/log probability. ``offline_bc_mode='finite_step'``
                additionally selects the deployed finite-map BC objective.
            offline_bc_mode: Offline actor supervision. ``velocity`` preserves
                baseline action CFM; ``finite_step`` uses one deployed local
                map without changing the selected target coordinates.
            offline_bc_target_space: Offline target coordinates, defaulting
                to baseline action space independently of supervision mode.
                Pre-tanh supervision requires explicit ``terminal_preimage``.
            action_scale: Positive float32 environment action scale ``(Da,)``.
            action_bias: Finite float32 offset ``(Da,)`` paired with scale;
                both omitted means unit action coordinates.

        Returns:
            None; binds the independently selected supervision and coordinates.
        """
        if actor_type not in {"flow_g", "flow_t", "exact_action"}:
            raise ValueError(f"unsupported SAC-Flow actor_type {actor_type!r}.")
        if actor_type == "exact_action":
            if exact_distribution is None or exact_distribution.policy.process is not process:
                raise ValueError("exact_action requires a distribution bound to this process.")
            if offline_noise_std or online_noise_std:
                raise ValueError("exact_action cannot add stochastic transition noise.")
        elif exact_distribution is not None:
            raise ValueError("source-path operator cannot bind an exact distribution.")
        if offline_bc_mode not in {"velocity", "finite_step"}:
            raise ValueError("SAC-Flow offline_bc_mode must be velocity or finite_step.")
        if offline_bc_target_space not in {"action", "terminal_preimage"}:
            raise ValueError(
                "SAC-Flow offline_bc_target_space must be action or terminal_preimage."
            )
        if offline_bc_mode == "finite_step":
            if exact_distribution is None or not isinstance(process, InvertibleFlowMatchingProcess):
                raise ValueError("finite_step offline BC requires an exact invertible process.")
            if process.local_config.training_mode != "finite_step":
                raise ValueError("finite_step offline BC requires process.training_mode='finite_step'.")
        if actor_type != "exact_action" and not isinstance(process, SACFlowMatchingProcess):
            raise TypeError("SAC-Flow actor operator requires SACFlowMatchingProcess.")
        if isinstance(process, SACFlowMatchingProcess) and process.sac_config.output_transform != "tanh":
            raise ValueError("SAC-Flow RL actor operator requires process.output_transform='tanh'.")
        for name, value in (("offline_noise_std", offline_noise_std), ("online_noise_std", online_noise_std)):
            if value < 0.0:
                raise ValueError(f"SAC-Flow {name} must be non-negative.")
        if tanh_epsilon <= 0.0:
            raise ValueError("SAC-Flow tanh_epsilon must be positive.")
        self.process = process
        self.exact_distribution = exact_distribution
        self.actor_type = actor_type
        self.offline_noise_std = float(offline_noise_std)
        self.online_noise_std = float(online_noise_std)
        self.tanh_epsilon = float(tanh_epsilon)
        self.offline_bc_mode = offline_bc_mode
        self.offline_bc_target_space = offline_bc_target_space
        if self.offline_bc_target_space == "terminal_preimage" and not isinstance(
            process, InvertibleFlowMatchingProcess
        ):
            raise ValueError("terminal_preimage offline BC requires an exact invertible process.")
        if condition_encoder is not None and not callable(condition_encoder):
            raise TypeError("SAC-Flow condition_encoder must be callable.")
        self.condition_encoder = condition_encoder
        if (action_scale is None) != (action_bias is None):
            raise ValueError("action scale and bias must be provided together.")
        if action_scale is not None and (not bool(torch.isfinite(action_scale).all()) or not bool((action_scale > 0).all())):
            raise ValueError("action scale must be finite and positive.")
        if action_bias is not None and not bool(torch.isfinite(action_bias).all()):
            raise ValueError("action bias must be finite.")
        self.action_scale, self.action_bias = action_scale, action_bias
        self._fixed_noise_cache: dict[tuple[tuple[int, ...], torch.device, torch.dtype], torch.Tensor] = {}

    def validate_action_normalizer(self, normalizer: Normalizer) -> None:
        """Check saved action coordinates against this operator before loading.

        Args:
            normalizer: Staged canonical normalizer. Exact affine actors need
                finite mean/std vectors (Da,) matching their environment bounds;
                exact identity actors need no action statistics. Source-path
                actors retain their existing normalization contract.

        Returns:
            None. Raises ValueError on incompatible exact-action coordinates
            without mutating the operator, normalizer, or policy tensors.
        """

        if self.exact_distribution is None:
            return
        stats = normalizer.action_stats
        if self.action_scale is None:
            if stats is not None:
                raise ValueError(
                    "SAC-Flow exact_action requires identity action normalization; "
                    "observation normalization is supported."
                )
            return
        if stats is None or stats.scale is not None or stats.offset is not None:
            raise ValueError("exact-action from_scratch requires environment-bound mean/std action normalization.")
        action_dim = self.exact_distribution.policy.action_dim
        if (tuple(stats.mean.shape) != (action_dim,)
                or tuple(stats.std.shape) != (action_dim,)
                or not bool(torch.isfinite(stats.mean).all())
                or not bool(torch.isfinite(stats.std).all())
                or not bool((stats.std >= 1.0e-6).all())):
            raise ValueError("exact-action Box scale/bias must be finite (Da,) with scale >= 1e-6.")
        assert self.action_bias is not None
        if (not torch.equal(self.action_scale.detach().cpu(), stats.std.detach().cpu())
                or not torch.equal(self.action_bias.detach().cpu(), stats.mean.detach().cpu())):
            raise ValueError("saved exact-action normalization does not match environment bounds.")

    @property
    def inference_noise_std(self) -> float:
        """Return transition-noise scale (zero for deterministic exact maps)."""
        if isinstance(self.process, SACFlowMatchingProcess):
            return self.process.sac_config.sampling_noise_std
        return 0.0

    def condition_from_observation(
        self,
        observation: torch.Tensor,
        *,
        observation_key: str,
        generator: torch.Generator | None = None,
    ) -> Condition:
        """Encode a raw SAC observation through the canonical policy seam.

        Args:
            observation: Float observation tensor shaped ``(D)``, ``(B,D)``,
                or ``(B,To,D)``. The returned condition keeps the leading
                batch dimension and uses the policy's normalizer before its
                encoder when a canonical callback is bound.
            observation_key: ModelSpec field name used in the ``ObsBatch``.
            generator: Optional caller-owned generator for encoder
                augmentation and other policy condition randomness.

        Returns:
            A canonical encoder-produced :class:`Condition`, or a direct
            last-observation global condition only for compatibility fixtures
            whose operator was explicitly constructed without a callback.

        Raises:
            ValueError: If the observation shape or key is invalid.
        """

        if not observation_key:
            raise ValueError("SAC-Flow observation_key must be non-empty.")
        if observation.ndim == 1:
            batched = observation.reshape(1, 1, -1)
        elif observation.ndim == 2:
            batched = observation.unsqueeze(1)
        elif observation.ndim == 3:
            batched = observation
        else:
            raise ValueError(
                "SAC-Flow observations must have shape (D), (B,D), or (B,To,D), "
                f"got {tuple(observation.shape)}."
            )
        if self.condition_encoder is None:
            return _detach_condition(
                Condition(global_cond=batched[:, -1].reshape(batched.shape[0], -1))
            )
        # SAC deliberately trains only the canonical policy backbone. The
        # encoder and Normalizer still run here, but their condition must not
        # retain a graph that would accumulate gradients across actor/critic
        # updates. ``detach`` below also protects this seam if a custom
        # encoder internally re-enables grad mode.
        with torch.no_grad():
            condition = self.condition_encoder(
                ObsBatch(data={observation_key: batched}),
                generator=generator,
            )
        return _detach_condition(condition)

    def flow_bc_loss(
        self,
        backbone: ActionBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        valid: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Compute source BC flow loss with the ``(B,H)`` action mask.

        Args:
            backbone: Abstract action backbone returning ``(B,H,Da)`` velocity.
            clean_action: Float32 demonstration chunk shaped ``(B,H,Da)``.
            condition: Backbone condition containing ``global_cond=(B,D)``.
            valid: Float32 source validity mask shaped ``(B,H)``.
            generator: Optional caller-owned generator for noise and time.

        Returns:
            Scalar masked MSE and scalar process diagnostics.
        """

        require_action_trajectory(clean_action, "clean_action")
        if valid.ndim != 2 or valid.shape != clean_action.shape[:2]:
            raise ValueError(
                f"SAC-Flow valid must have shape (B,H)={tuple(clean_action.shape[:2])}, got {tuple(valid.shape)}."
            )
        if valid.dtype != torch.float32:
            raise ValueError(f"SAC-Flow valid must be float32, got {valid.dtype}.")
        if self.offline_bc_mode == "finite_step":
            assert isinstance(self.process, InvertibleFlowMatchingProcess)
            step_indices = torch.randint(
                0,
                self.process.local_config.num_inference_steps,
                (clean_action.shape[0],),
                device=clean_action.device,
                generator=generator,
            )
            output = self.process.finite_grid_training_loss(
                _require_invertible_backbone(backbone),
                clean_action,
                condition,
                step_indices,
                target_space=self.offline_bc_target_space,
                valid_mask=valid,
                generator=generator,
            )
            metrics = dict(output.metrics)
            metrics.update(
                {
                    "bc_flow_loss": output.loss.detach(),
                    "flow_time_mean": step_indices.to(clean_action.dtype).mean()
                    / float(self.process.local_config.num_inference_steps),
                    "flow_valid_fraction": valid.detach().mean(),
                    "flow_bc_step_size": 1.0 / float(self.process.local_config.num_inference_steps),
                    "flow_bc_target_terminal_preimage": float(
                        self.offline_bc_target_space == "terminal_preimage"
                    ),
                }
            )
            return LossOutput(loss=output.loss, metrics=metrics)
        training_action = clean_action
        if self.offline_bc_target_space == "terminal_preimage":
            assert isinstance(self.process, InvertibleFlowMatchingProcess)
            training_action = self.process.terminal_training_coordinates(clean_action)
        noise = torch.randn(
            clean_action.shape,
            device=clean_action.device,
            dtype=clean_action.dtype,
            generator=generator,
        )
        time = torch.rand(
            (clean_action.shape[0],),
            device=clean_action.device,
            dtype=clean_action.dtype,
            generator=generator,
        )
        noisy = (1.0 - time[:, None, None]) * noise + time[:, None, None] * training_action
        target = training_action - noise
        prediction = backbone(noisy, time, condition)
        require_same_shape(prediction, target, "prediction", "target")
        squared = (prediction - target).square()
        loss = (squared * valid.to(device=squared.device).unsqueeze(-1)).mean()
        return LossOutput(
            loss=loss,
            metrics={
                "bc_flow_loss": loss.detach(),
                "flow_time_mean": time.detach().mean(),
                "flow_valid_fraction": valid.detach().mean(),
                "flow_bc_target_terminal_preimage": float(
                    self.offline_bc_target_space == "terminal_preimage"
                ),
            },
        )

    def sample_with_log_prob(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        noise_std: float | None = None,
        deterministic: bool = False,
        initial_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Generate a chunk and the explicitly selected joint log probability.

        Args:
            backbone: Abstract vector field, or the bound exact policy backbone.
            shape: Requested trajectory shape ``(B,H,Da)``.
            condition: Condition containing ``global_cond=(B,D)``.
            generator: Caller-owned RNG for initial and Flow-T step noise.
            noise_std: Transition noise standard deviation; defaults to the
                configured inference value.
            deterministic: If true, omit transition noise and log-probability.
            initial_noise: Optional explicit prior sample shaped ``shape``.

        Returns:
            ``(environment_action, log_prob)`` where float32 action is
            ``(B,H,Da)`` and log probability is ``(B,1)`` or ``None``.
            Source mode preserves its path score. Exact mode includes both
            the terminal tanh and optional environment-affine Jacobians and
            never adds random transition noise. Deterministic omits log-prob,
            but retains the random base, matching the source API convention.
        """

        if len(shape) != 3 or any(int(value) <= 0 for value in shape):
            raise ValueError(f"SAC-Flow action shape must be positive (B,H,Da), got {tuple(shape)}.")
        if self.exact_distribution is not None:
            if backbone is not self.exact_distribution.policy.backbone:
                raise ValueError("exact distribution and learner must share the actor.")
            if noise_std not in (None, 0.0):
                raise ValueError("exact_action does not support transition noise.")
            cache_scope = (
                backbone.no_grad_sampling_cache()
                if isinstance(backbone, InvertibleActionMapBackbone)
                and not torch.is_grad_enabled()
                else nullcontext()
            )
            with cache_scope:
                sample = self.exact_distribution.rsample_action(
                    condition,
                    generator=generator,
                    initial_noise=initial_noise,
                )
            if tuple(sample.normalized_action.shape) != tuple(shape):
                raise ValueError("exact action shape differs from requested SAC-Flow chunk.")
            action = self._exact_environment_action(sample.normalized_action)
            exact_log_prob = sample.log_prob.reshape(shape[0], 1)
            if self.action_scale is not None:
                exact_scale = self.action_scale.to(device=action.device, dtype=action.dtype)
                # H action steps contain H copies of the per-step affine map.
                exact_log_prob = exact_log_prob - shape[1] * exact_scale.log().sum()
            return action, None if deterministic else exact_log_prob
        assert isinstance(self.process, SACFlowMatchingProcess)
        if noise_std is None:
            noise_std = self.process.sac_config.sampling_noise_std
        if noise_std < 0.0:
            raise ValueError("SAC-Flow noise_std must be non-negative.")
        reference: torch.Tensor | None = next(backbone.parameters(), None)
        if reference is None:
            reference = next(backbone.buffers(), None)
        if reference is None:
            if condition.global_cond is None:
                raise ValueError("SAC-Flow process needs a device/dtype source.")
            device = condition.global_cond.device
            dtype = condition.global_cond.dtype
        else:
            device = reference.device
            dtype = reference.dtype
        if initial_noise is None:
            trajectory = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        else:
            if tuple(initial_noise.shape) != tuple(shape):
                raise ValueError("SAC-Flow initial_noise shape must equal requested action shape.")
            trajectory = initial_noise.to(device=device, dtype=dtype)
        log_prob: torch.Tensor | None
        if deterministic:
            log_prob = None
        else:
            log_prob = (-0.5 * trajectory.square() - 0.5 * torch.log(torch.tensor(2.0 * torch.pi, device=device, dtype=dtype))).sum(
                dim=(-1, -2), keepdim=True
            )
        process_config = self.process.sac_config
        dt = 1.0 / float(process_config.num_inference_steps)
        fixed_noise: torch.Tensor | None = None
        if not deterministic and noise_std > 0.0 and self.actor_type == "flow_g":
            fixed_noise = self._fixed_step_noise(shape, device=device, dtype=dtype)
        for step_index in range(process_config.num_inference_steps):
            time = torch.full((shape[0],), step_index * dt, device=device, dtype=dtype)
            velocity, learned_log_std = backbone.predict_distribution(trajectory, time, condition)
            require_same_shape(velocity, trajectory, "velocity", "trajectory")
            if learned_log_std is not None:
                require_same_shape(learned_log_std, trajectory, "learned_log_std", "trajectory")
            mean_next = trajectory + dt * velocity
            if deterministic or (noise_std == 0.0 and learned_log_std is None):
                trajectory = mean_next
            else:
                noise = fixed_noise if learned_log_std is None else None
                if noise is None:
                    noise = torch.randn(shape, device=device, dtype=dtype, generator=generator)
                std = torch.full_like(trajectory, noise_std) if learned_log_std is None else learned_log_std.exp()
                trajectory = mean_next + std * noise
                assert log_prob is not None
                normalized = (trajectory - mean_next) / std
                log_prob = log_prob + (
                    -0.5 * normalized.square()
                    - 0.5 * torch.log(torch.tensor(2.0 * torch.pi, device=device, dtype=dtype))
                    - std.log()
                ).sum(dim=(-1, -2), keepdim=True)
        action = torch.tanh(trajectory)
        if log_prob is not None:
            scale = 1.0 if self.action_scale is None else self.action_scale.to(device=device, dtype=dtype)
            correction = torch.log(scale * (1.0 - action.square()) + self.tanh_epsilon).sum(
                dim=(-1, -2), keepdim=True
            )
            # Preserve the author's correction sign exactly.
            log_prob = log_prob - correction
            log_prob = log_prob.reshape(shape[0], 1)
        if self.action_scale is not None and self.action_bias is not None:
            action = action * self.action_scale.to(device=device, dtype=dtype) + self.action_bias.to(device=device, dtype=dtype)
        return action, log_prob

    def _exact_environment_action(self, normalized_action: torch.Tensor) -> torch.Tensor:
        """Map an exact policy sample to environment action coordinates.

        Args:
            normalized_action: Floating full chunk (B,H,Da) in the terminal
                map's normalized coordinates.

        Returns:
            The same-shaped action after a * scale + bias, or the original
            tensor for identity coordinates. The canonical evaluator owns
            the same transform through its saved action normalizer.
        """

        if self.action_scale is None or self.action_bias is None:
            return normalized_action
        if (self.action_scale.shape != normalized_action.shape[-1:]
                or self.action_bias.shape != normalized_action.shape[-1:]):
            raise ValueError("exact-action scale/bias must match the per-step action width.")
        scale = self.action_scale.to(normalized_action.device, normalized_action.dtype)
        bias = self.action_bias.to(normalized_action.device, normalized_action.dtype)
        return normalized_action * scale + bias

    def _fixed_step_noise(
        self,
        shape: torch.Size,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the cached JAX Threefry fixed-key Gaussian pattern.

        Args:
            shape: Complete action trajectory shape ``(B,H,Da)``.
            device: Target device for the returned tensor.
            dtype: Target floating dtype; source-compatible values are first
                generated in float32 and then converted.

        Returns:
            A tensor shaped ``shape`` whose float32 values match
            ``jax.random.normal(jax.random.PRNGKey(seed), shape)`` under the
            frozen source environment's partitionable Threefry2x32 PRNG.
        """

        key = (tuple(int(value) for value in shape), device, dtype)
        assert isinstance(self.process, SACFlowMatchingProcess)
        cached = self._fixed_noise_cache.get(key)
        if cached is None:
            values = _jax_threefry_normal(key[0], self.process.sac_config.fixed_step_noise_seed)
            cached = torch.from_numpy(values).to(device=device, dtype=dtype)
            self._fixed_noise_cache[key] = cached
        return cached

    @torch.no_grad()
    def sample_action(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
        noise_std: float | None = None,
    ) -> torch.Tensor:
        """Generate a detached action chunk for collection/evaluation.

        Args:
            backbone: Abstract Flow-G/T vector-field backbone.
            shape: Requested trajectory shape ``(B,H,Da)``.
            condition: Condition containing ``global_cond=(B,D)``.
            generator: Caller-owned RNG for initial and Flow-T step noise.
            deterministic: If true, omit transition noise.
            noise_std: Optional transition noise standard deviation.

        Returns:
            Detached bounded action trajectory shaped ``(B,H,Da)``.
        """

        action, _ = self.sample_with_log_prob(
            backbone,
            shape,
            condition,
            generator=generator,
            deterministic=deterministic,
            noise_std=noise_std,
        )
        return action


def _detach_condition(condition: Condition) -> Condition:
    """Detach every tensor in a canonical SAC condition, including masks.

    Args:
        condition: Canonical condition whose optional fields contain tensors
            with arbitrary backbone-specific leading shapes.

    Returns:
        A condition with the same field values, devices, dtypes, and shapes,
        but with no autograd history in any tensor field.
    """

    return Condition(
        global_cond=None if condition.global_cond is None else condition.global_cond.detach(),
        sequence_cond=None if condition.sequence_cond is None else condition.sequence_cond.detach(),
        tokens=None if condition.tokens is None else condition.tokens.detach(),
        masks=None
        if condition.masks is None
        else {key: value.detach() for key, value in condition.masks.items()},
    )


def _jax_threefry_normal(shape: tuple[int, ...], seed: int) -> NumpyArray:
    """Generate the frozen JAX float32 normal stream without a JAX dependency.

    Args:
        shape: Positive output dimensions. JAX flattens the partitionable
            uint64 iota in row-major order before reshaping to this shape.
        seed: Non-negative 32-bit seed encoded as ``PRNGKey(seed) == [0,seed]``.

    Returns:
        A writable float32 NumPy array with the requested shape and the same
        Threefry bits and inverse-error-function transform as JAX 0.6.2.
    """

    if not shape or any(value <= 0 for value in shape):
        raise ValueError(f"JAX-compatible normal shape must be positive, got {shape}.")
    if seed < 0 or seed > np.iinfo(np.uint32).max:
        raise ValueError("JAX-compatible fixed noise seed must fit uint32.")
    count = math.prod(shape)
    counters = np.arange(count, dtype=np.uint64)
    x0 = np.asarray(counters >> np.uint64(32), dtype=np.uint32)
    x1 = np.asarray(counters, dtype=np.uint32)
    key0 = np.uint32(0)
    key1 = np.uint32(seed)
    key2 = key0 ^ key1 ^ np.uint32(0x1BD11BDA)
    keys = (key0, key1, key2)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))

    with np.errstate(over="ignore"):
        x0 = x0 + keys[0]
        x1 = x1 + keys[1]
        for block in range(5):
            for rotation in rotations[block % 2]:
                x0 = x0 + x1
                x1 = ((x1 << np.uint32(rotation)) | (x1 >> np.uint32(32 - rotation))) ^ x0
            x0 = x0 + keys[(block + 1) % 3]
            x1 = x1 + keys[(block + 2) % 3] + np.uint32(block + 1)

    bits = x0 ^ x1
    float_bits = (bits >> np.uint32(9)) | np.uint32(0x3F800000)
    unit = float_bits.view(np.float32) - np.float32(1.0)
    lower = np.nextafter(np.float32(-1.0), np.float32(0.0), dtype=np.float32)
    uniform = np.maximum(lower, unit * (np.float32(1.0) - lower) + lower)
    transformed = torch.erfinv(torch.from_numpy(uniform.copy())).mul_(float(np.float32(np.sqrt(2.0))))
    return transformed.numpy().reshape(shape).copy()


def _require_invertible_backbone(backbone: ActionBackbone) -> InvertibleActionMapBackbone:
    """Return the finite-map capability required by offline Exact BC.

    Args:
        backbone: Algorithm-owned actor implementing the abstract backbone API.

    Returns:
        The same actor narrowed to the deterministic invertible-map contract.

    Raises:
        TypeError: If the actor cannot execute a finite forward map.
    """

    if not isinstance(backbone, InvertibleActionMapBackbone):
        raise TypeError("finite_step offline BC requires InvertibleActionMapBackbone.")
    return backbone


__all__ = ["SACFlowActorOperator"]
