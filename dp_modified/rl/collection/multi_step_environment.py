"""Task-neutral action-chunk execution for Gymnasium environments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import gymnasium
import numpy as np
import numpy.typing as npt

from dp_modified.core.specs import ModelSpec
from dp_modified.envs.base import ChunkTerminationSpec, EnvironmentFactory, EnvironmentMode, SuccessSpec
from dp_modified.diagnostics.types import ActionSemantics, DiagnosticThresholds, InitialStateRecord, PrimitiveStepRecord
from dp_modified.envs.diagnostic_adapters import PrimitiveSampler, adapter_for_environment

ObservationMapping = dict[str, npt.NDArray[np.float32]]
ObservationAdapter = Callable[[object], Mapping[str, object]]


@dataclass(frozen=True)
class MultiStepResult:
    """Result of one raw action chunk.

    ``next_observation`` is the terminal/truncated pre-reset history. When an
    episode ends, ``reset_observation`` is the separately reset history.
    """

    next_observation: ObservationMapping
    reset_observation: ObservationMapping | None
    primitive_rewards: npt.NDArray[np.float32]
    macro_return: float
    bootstrap_discount: float
    executed_steps: int
    terminated: bool
    truncated: bool
    success: bool
    info: Mapping[str, object]
    episode_metrics: Mapping[str, float]
    render_frame: object | None = None
    success_defined: bool = False
    diagnostic_records: tuple[PrimitiveStepRecord, ...] = ()
    diagnostic_initial: InitialStateRecord | None = None
    diagnostic_semantics: ActionSemantics | None = None
    diagnostic_capabilities: tuple[str, ...] = ()
    diagnostic_protocol: Mapping[str, str | int | float] | None = None


class _ActionSpec(Protocol):
    shape: object


class MultiStepEnvironment:
    """Execute fixed-length action chunks while preserving history semantics."""

    def __init__(
        self,
        factory: EnvironmentFactory,
        *,
        seed: int,
        model_spec: ModelSpec,
        observation_steps: int,
        action_steps: int,
        action_spec: _ActionSpec,
        mode: EnvironmentMode,
        gamma: float,
        bootstrap_on_truncation: bool,
        observation_adapter: ObservationAdapter | None = None,
        render_mode: str | None = None,
        diagnostic_thresholds: DiagnosticThresholds = DiagnosticThresholds(),
        diagnostic_enabled: bool = True,
    ) -> None:
        """Create one validated environment and an empty history.

        Args:
            factory: Task-owned factory creating a Gymnasium-compatible env,
                optionally exposing a typed ``chunk_termination_spec``.
            seed: Seed used for the first reset.
            model_spec: Exact observation field and action-width contract.
            observation_steps: History length ``To``.
            action_steps: Chunk length ``Ta``.
            action_spec: Continuous flat action spec with shape ``(Da,)``.
            mode: Factory mode, normally ``train`` or ``eval``.
            gamma: Raw-step discount used for macro return/bootstrapping.
            bootstrap_on_truncation: Whether truncation is a continuing MDP
                transition for the decision-level Bellman target.
            observation_adapter: Optional task-owned raw observation adapter.
            render_mode: Optional environment render mode fixed at construction.

        Returns:
            None after validating capabilities and constructing the environment.
        """

        if observation_steps <= 0 or action_steps <= 0 or model_spec.action_dim <= 0:
            raise ValueError("observation_steps, action_steps, and action_dim must be positive.")
        if not np.isfinite(gamma) or not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be finite and in (0,1].")
        if not isinstance(bootstrap_on_truncation, bool):
            raise ValueError("bootstrap_on_truncation must be bool.")
        chunk_termination = getattr(factory, "chunk_termination_spec", ChunkTerminationSpec())
        if not isinstance(chunk_termination, ChunkTerminationSpec):
            raise TypeError("environment factory chunk_termination_spec must be a ChunkTerminationSpec.")
        self._success_chunk_terminal = mode == "train" and chunk_termination.training_success_terminal
        self.env = factory.make(mode=mode, render_mode=render_mode, seed=seed)
        self._capture_render = render_mode == "rgb_array"
        if not all(callable(getattr(self.env, name, None)) for name in ("reset", "step", "close")):
            raise TypeError("multi-step factory must create an environment with reset/step/close.")
        action_space = getattr(self.env, "action_space", None)
        if not isinstance(action_space, gymnasium.spaces.Box):
            raise ValueError("multi-step environments require a continuous Gymnasium Box action space.")
        if action_space.shape != (model_spec.action_dim,) or not np.issubdtype(action_space.dtype, np.floating):
            raise ValueError("environment action shape/dtype does not match ModelSpec.action_dim.")
        if not np.isfinite(action_space.low).all() or not np.isfinite(action_space.high).all():
            raise ValueError("environment action bounds must be finite.")
        spec_shape = tuple(int(value) for value in getattr(action_spec, "shape", ()))
        if spec_shape != (model_spec.action_dim,):
            raise ValueError(f"action spec must have shape ({model_spec.action_dim},), got {spec_shape}.")
        self.factory = factory
        self.seed = int(seed)
        self.model_spec = model_spec
        self.observation_steps = int(observation_steps)
        self.action_steps = int(action_steps)
        self.action_dim = int(model_spec.action_dim)
        self.gamma = float(gamma)
        self.bootstrap_on_truncation = bootstrap_on_truncation
        self._adapter = observation_adapter or _default_observation_adapter
        self._field_shapes = {key: field.shape for key, field in model_spec.observation.fields.items()}
        if not self._field_shapes:
            raise ValueError("multi-step environments require at least one observation field.")
        self._success_spec = getattr(factory, "success_spec", SuccessSpec(defined=False))
        if not isinstance(self._success_spec, SuccessSpec):
            raise TypeError("environment factory success_spec must be a SuccessSpec.")
        self._history: dict[str, list[npt.NDArray[np.float32]]] = {key: [] for key in self._field_shapes}
        self._closed = False
        self._reset_count = 0
        self._success_seen = False
        self._diagnostic_adapter = adapter_for_environment(self.env, self.action_dim, fallback_dt_s=.05) if mode == "eval" and diagnostic_enabled else None
        if self._diagnostic_adapter is not None:
            self._diagnostic_adapter.configure_thresholds(diagnostic_thresholds)
        self._diagnostic_sampler: PrimitiveSampler | None = None
        self._diagnostic_initial: InitialStateRecord | None = None
        self._diagnostic_chunk = 0

    @property
    def observation_fields(self) -> tuple[str, ...]:
        """Return model-spec observation field order."""

        return tuple(self._field_shapes)

    def reset(self, *, seed: int | None = None) -> ObservationMapping:
        """Reset and left-fill every field to ``(To,*field_shape)``."""

        if self._closed:
            raise RuntimeError("cannot reset a closed multi-step environment.")
        observation, _info = self.env.reset(seed=self.seed if seed is None else seed)
        current = self._adapt_observation(observation)
        self._history = {key: [value.copy() for _ in range(self.observation_steps)] for key, value in current.items()}
        self._success_seen = False
        self._reset_count += 1
        self._reset_diagnostics()
        return self.current_observation()

    def _reset_diagnostics(self) -> None:
        """Start diagnostic-only identity after an actual environment reset."""
        if self._diagnostic_adapter is not None:
            self._diagnostic_sampler = PrimitiveSampler(self._diagnostic_adapter, self._reset_count, self.seed)
            self._diagnostic_initial = self._diagnostic_sampler.initial()
            self._diagnostic_chunk = 0

    def current_observation(self) -> ObservationMapping:
        """Return a copied history mapping with one time axis per field."""

        if any(len(values) != self.observation_steps for values in self._history.values()):
            raise RuntimeError("multi-step environment must be reset before observation.")
        return {
            key: np.stack(values, axis=0).astype(np.float32, copy=True)
            for key, values in self._history.items()
        }

    def render(self) -> object:
        """Return the current environment frame for explicitly enabled capture."""

        render = getattr(self.env, "render", None)
        if not callable(render):
            raise ValueError("environment does not expose render() for video capture.")
        return render()

    def step(self, action_chunk: npt.NDArray[np.float32]) -> MultiStepResult:
        """Execute a chunk and preserve pre-reset and reset observations.

        Args:
            action_chunk: Finite float32 controller actions shaped ``(Ta,Da)``.

        Returns:
            MultiStepResult with discounted native rewards and separate terminal
            and reset histories. An opted-in training success becomes terminal
            only after all Ta actions; then terminal overrides simultaneous
            truncation and bootstrap is zero. Earlier raw boundaries retain
            their original semantics and may shorten the chunk.
        """

        action = np.asarray(action_chunk)
        expected = (self.action_steps, self.action_dim)
        if action.dtype != np.dtype(np.float32) or action.shape != expected:
            raise ValueError(f"action chunk must be float32 with shape {expected}, got {action.dtype} {action.shape}.")
        if not np.isfinite(action).all():
            raise ValueError("action chunk must be finite.")
        rewards: list[float] = []
        terminated = False
        truncated = False
        info: Mapping[str, object] = {}
        success = self._success_seen
        chunk_success = False
        diagnostic_initial = self._diagnostic_initial
        self._diagnostic_initial = None
        diagnostic_records: list[PrimitiveStepRecord] = []
        for action_index, raw_action in enumerate(action):
            result = self.env.step(np.array(raw_action, dtype=np.float32, copy=True))
            if not isinstance(result, tuple) or len(result) not in {4, 5}:
                raise TypeError("environment step must return four or five values.")
            observation = result[0]
            reward = float(result[1])
            terminated = bool(result[2])
            truncated = bool(result[3]) if len(result) == 5 else False
            info = result[4] if len(result) == 5 and isinstance(result[4], Mapping) else (
                result[3] if len(result) == 4 and isinstance(result[3], Mapping) else {}
            )
            current = self._adapt_observation(observation)
            for key, value in current.items():
                self._history[key].append(value)
                self._history[key] = self._history[key][-self.observation_steps :]
            primitive_success = self._success_spec.extract(info)
            chunk_success = chunk_success or primitive_success
            success = success or primitive_success
            rewards.append(reward)
            if self._diagnostic_sampler is not None:
                diagnostic_records.append(self._diagnostic_sampler.after_step(raw_action, chunk_id=self._diagnostic_chunk, chunk_index=action_index, reward=reward, success=primitive_success, terminated=terminated, truncated=truncated, info=info))
            if terminated or truncated:
                break
        if not rewards:
            raise RuntimeError("environment executed zero actions.")
        executed_steps = len(rewards)
        self._diagnostic_chunk += 1
        # Capture before the automatic terminal reset so batched videos retain
        # the actual final simulator frame. This is enabled only for the
        # explicitly rendered evaluation path.
        render_frame: object | None = self.env.render() if self._capture_render else None
        if self._success_chunk_terminal and executed_steps == self.action_steps and chunk_success:
            terminated = True
            truncated = False
        primitive = np.asarray(rewards, dtype=np.float32)
        macro_return = float(sum((self.gamma**index) * reward for index, reward in enumerate(rewards)))
        next_observation = self.current_observation()
        reset_observation: ObservationMapping | None = None
        if terminated or truncated:
            reset_raw, reset_info = self.env.reset()
            reset_current = self._adapt_observation(reset_raw)
            self._history = {
                key: [value.copy() for _ in range(self.observation_steps)] for key, value in reset_current.items()
            }
            reset_observation = self.current_observation()
            self._reset_count += 1
            self._success_seen = False
            self._reset_diagnostics()
        else:
            self._success_seen = success
        metrics = {
            key: float(value)
            for key, value in info.items()
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
        }
        metrics["success"] = float(success)
        return MultiStepResult(
            success_defined=self._success_spec.defined,
            next_observation=next_observation,
            reset_observation=reset_observation,
            primitive_rewards=primitive,
            macro_return=macro_return,
            bootstrap_discount=(
                0.0
                if terminated or (truncated and not self.bootstrap_on_truncation)
                else float(self.gamma**executed_steps)
            ),
            executed_steps=executed_steps,
            terminated=terminated,
            truncated=truncated,
            success=bool(success),
            info=dict(info),
            episode_metrics=metrics,
            render_frame=render_frame,
            diagnostic_records=tuple(diagnostic_records),
            diagnostic_initial=diagnostic_initial,
            diagnostic_semantics=self._diagnostic_adapter.semantics if self._diagnostic_adapter is not None else None,
            diagnostic_capabilities=self._diagnostic_adapter.capabilities if self._diagnostic_adapter is not None else (),
            diagnostic_protocol=self._diagnostic_adapter.protocol if self._diagnostic_adapter is not None else None,
        )

    def _adapt_observation(self, observation: object) -> ObservationMapping:
        """Adapt and validate one raw observation mapping."""

        raw = self._adapter(observation)
        if set(raw) != set(self._field_shapes):
            raise ValueError(f"observation keys do not match ModelSpec: expected={set(self._field_shapes)}, got={set(raw)}")
        result: ObservationMapping = {}
        for key, shape in self._field_shapes.items():
            value = np.asarray(raw[key])
            if value.shape != shape or not np.issubdtype(value.dtype, np.floating):
                raise ValueError(f"observation field {key!r} must be floating with shape {shape}, got {value.dtype} {value.shape}")
            value = value.astype(np.float32, copy=True)
            if not np.isfinite(value).all():
                raise ValueError(f"observation field {key!r} must be finite.")
            result[key] = value
        return result

    def close(self) -> None:
        """Close the environment exactly once."""

        if not self._closed:
            self.env.close()
            self._closed = True


def _default_observation_adapter(observation: object) -> Mapping[str, object]:
    """Accept a raw mapping or a single-field observation."""

    values = observation if isinstance(observation, Mapping) else {"state": observation}
    converted: dict[str, object] = {}
    for key, value in values.items():
        array = np.asarray(value)
        if array.dtype == np.uint8:
            converted[str(key)] = array.astype(np.float32) / np.float32(255.0)
        else:
            converted[str(key)] = value
    return converted


__all__ = ["MultiStepEnvironment", "MultiStepResult", "ObservationMapping"]
