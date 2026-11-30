"""TorchRL adapters for task-owned Gymnasium environments."""

from __future__ import annotations

from collections.abc import Mapping
from dp_modified.core.numpy_types import NumpyArray

from dataclasses import dataclass
import sys
from types import ModuleType
from typing import Any, cast

import gymnasium
import numpy as np
import torch
from tensordict import TensorDictBase
from torchrl.data import Composite, UnboundedContinuous
from torchrl.envs import GymWrapper, TransformedEnv
from torchrl.envs.libs.gym import default_info_dict_reader
from torchrl.envs.transforms import Compose, DoubleToFloat, InitTracker, ObservationTransform

from dp_modified.envs.base import EnvironmentFactory, EnvironmentMode, RewardSpec, SuccessSpec
from dp_modified.envs.semantics import EnvironmentSemanticDescriptor
from dp_modified.envs.diagnostic_adapters import DiagnosticAdapter, adapter_for_environment


class _NestObservation(ObservationTransform):
    """Move GymWrapper's flat observation to a configured nested field."""

    def __init__(self, field_name: str) -> None:
        """Configure one flat Gym observation field for nested output.

        Args:
            field_name: Field name below the canonical ``observation`` node.
        """

        super().__init__(in_keys=["observation"], out_keys=[("observation", field_name)])
        self.field_name = field_name

    def _call(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Nest one float observation tensor without changing its values."""

        value = tensordict.pop("observation")
        tensordict.set(("observation", self.field_name), value)
        return tensordict

    def _reset(self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase) -> TensorDictBase:
        """Apply the same nesting to reset output."""

        del tensordict
        return self._call(tensordict_reset)

    def transform_observation_spec(self, observation_spec: Composite) -> Composite:
        """Transform the flat observation spec into the configured tree.

        Args:
            observation_spec: GymWrapper's flat composite observation spec.

        Returns:
            Composite with the observation below its canonical nested key.
        """

        state_spec = observation_spec["observation"]
        fields: dict[object, object] = {}
        for key in observation_spec.keys(include_nested=True, leaves_only=True):
            if key == "observation":
                continue
            fields[key] = observation_spec.get(key)
        fields[("observation", self.field_name)] = state_spec
        return Composite(fields)


class _NestObservationFields(ObservationTransform):
    """Move direct leaves of a flat Gym ``Dict`` below canonical observation."""

    _RESERVED = {
        "observation",
        "next",
        "action",
        "reward",
        "terminated",
        "truncated",
        "done",
        "success",
        "is_success",
        "is_init",
    }

    def __init__(self, fields: tuple[str, ...]) -> None:
        """Configure the raw observation field names to nest.

        Args:
            fields: Unique one-level keys from the raw Gym Dict space.  Each
                leaf is moved to ``('observation', field)`` and no info leaf
                is inferred from runtime TensorDict keys.
        """

        if not fields or any(not field or field in self._RESERVED for field in fields):
            raise ValueError("Dict observation fields must be non-empty and not reserved canonical names.")
        if len(set(fields)) != len(fields):
            raise ValueError("Dict observation fields must be unique.")
        self.fields = fields
        super().__init__(
            in_keys=list(fields),
            out_keys=[("observation", field) for field in fields],
        )

    def _call(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Nest exactly the configured raw leaves and preserve info fields."""

        if len(self.fields) == 1 and self.fields[0] not in tensordict.keys(include_nested=False):
            value = tensordict.pop("observation")
            tensordict.set(("observation", self.fields[0]), value)
            return tensordict
        for field in self.fields:
            value = tensordict.pop(field)
            tensordict.set(("observation", field), value)
        return tensordict

    def _reset(self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase) -> TensorDictBase:
        """Apply the same field mapping to reset output."""

        del tensordict
        return self._call(tensordict_reset)

    def transform_observation_spec(self, observation_spec: Composite) -> Composite:
        """Transform only raw Dict leaves while preserving other root specs."""

        fields: dict[object, object] = {}
        if len(self.fields) == 1 and self.fields[0] not in observation_spec.keys(include_nested=False):
            value = observation_spec.get("observation")
            for key in observation_spec.keys(include_nested=True, leaves_only=True):
                if key != "observation":
                    fields[key] = observation_spec.get(key)
            fields[("observation", self.fields[0])] = value
            return Composite(fields)
        for key in observation_spec.keys(include_nested=True, leaves_only=True):
            if isinstance(key, tuple):
                fields[key] = observation_spec.get(key)
            elif key in self.fields:
                fields[("observation", key)] = observation_spec.get(key)
            else:
                fields[key] = observation_spec.get(key)
        return Composite(fields)


class _NumpySuccessInfoWrapper(gymnasium.Wrapper[object, object, object, object]):
    """Normalize Gym boolean success info for TorchRL's info reader."""

    def __init__(self, env: gymnasium.Env[object, object], success_spec: SuccessSpec) -> None:
        """Store the task-owned extractor used to produce canonical success.

        Args:
            env: Raw task environment using Gymnasium's five-value API.
            success_spec: Task-owned info extractor.
        """

        super().__init__(env)
        self.success_spec = success_spec

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[object, dict[str, object]]:
        """Return reset info with scalar success represented as NumPy data."""

        observation, raw_info = self.env.reset(seed=seed, options=options)
        info: dict[str, object] = dict(raw_info) if isinstance(raw_info, dict) else {}
        info["success"] = np.asarray(self.success_spec.extract(info), dtype=np.bool_)
        return observation, info

    def step(self, action: object) -> tuple[object, float, bool, bool, dict[str, object]]:
        """Return step info with scalar success represented as NumPy data.

        Args:
            action: Raw action accepted by the wrapped environment.

        Returns:
            Gymnasium five-value step tuple with canonical boolean success.
        """

        observation, reward, terminated, truncated, raw_info = self.env.step(action)
        info: dict[str, object] = dict(raw_info) if isinstance(raw_info, dict) else {}
        info["success"] = np.asarray(self.success_spec.extract(info), dtype=np.bool_)
        return observation, float(reward), bool(terminated), bool(truncated), info


class TorchRLEnvironmentAdapter(TransformedEnv):
    """Wrap one raw environment with canonical observation and outcome fields."""

    def __init__(
        self,
        factory: EnvironmentFactory,
        *,
        mode: EnvironmentMode,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        """Create a fresh adapter and pass the explicit seed to the factory.

        Args:
            factory: Task-owned raw environment factory.
            mode: Training or evaluation mode.
            render_mode: Optional raw rendering mode.
            seed: Optional initial environment seed owned by the run.
        """

        raw_env = factory.make(mode=mode, render_mode=render_mode, seed=seed)
        diagnostic_raw_env = raw_env
        success_spec = getattr(factory, "success_spec", SuccessSpec(defined=False))
        if success_spec.defined:
            raw_env = _NumpySuccessInfoWrapper(raw_env, success_spec)
        base_env = GymWrapper(raw_env)
        if success_spec.defined:
            base_env.set_info_dict_reader(info_dict_reader=default_info_dict_reader(keys=["success"]))
            base_env.observation_spec.set("success", UnboundedContinuous(shape=torch.Size([]), dtype=torch.bool))
        transforms: list[ObservationTransform] = []
        observation_space = raw_env.observation_space
        if isinstance(observation_space, gymnasium.spaces.Dict):
            raw_keys = tuple(observation_space.spaces)
            if not all(isinstance(key, str) for key in raw_keys):
                raise ValueError("Dict observation keys must be strings.")
            raw_fields = cast(tuple[str, ...], raw_keys)
            if any(isinstance(subspace, gymnasium.spaces.Dict) for subspace in observation_space.spaces.values()):
                raise ValueError("Nested Dict observations are not supported by the canonical TorchRL adapter.")
            if not raw_fields or any(not field or field in _NestObservationFields._RESERVED for field in raw_fields):
                raise ValueError("Dict observation keys must be non-empty and not reserved canonical names.")
            float64_fields = [
                field for field in raw_fields if _observation_leaf_dtype(observation_space, field) == np.float64
            ]
            if float64_fields:
                transforms.append(DoubleToFloat(in_keys=float64_fields, out_keys=float64_fields))
            transforms.append(InitTracker())
            transforms.append(_NestObservationFields(raw_fields))
        else:
            observation_key = str(getattr(factory, "observation_key", "state"))
            observation_dtype = _observation_leaf_dtype(raw_env.observation_space, observation_key)
            if observation_dtype == np.float64:
                transforms.append(DoubleToFloat(in_keys=["observation"], out_keys=["observation"]))
            transforms.append(InitTracker())
            transforms.append(_NestObservation(observation_key))
        super().__init__(base_env, Compose(*transforms))
        self._diagnostic_raw_env = diagnostic_raw_env

    def make_diagnostic_adapter(self) -> DiagnosticAdapter:
        """Return raw environment's owned read-only capability; no TorchRL mutation."""
        raw = self._diagnostic_raw_env
        shape = raw.action_space.shape
        if shape is None or len(shape) != 1:
            raise ValueError("diagnostics requires flat environment action shape")
        return adapter_for_environment(raw, int(shape[0]), fallback_dt_s=float(getattr(raw, "dt", 1.0)))


def _observation_leaf_dtype(space: object, key: str) -> object | None:
    """Return the selected Gym observation leaf dtype at the third-party boundary."""

    spaces = getattr(space, "spaces", None)
    if isinstance(spaces, Mapping):
        leaf = spaces.get(key)
        return None if leaf is None else getattr(leaf, "dtype", None)
    return getattr(space, "dtype", None)


def make_torchrl_environment(
    factory: EnvironmentFactory,
    *,
    mode: EnvironmentMode,
    render_mode: str | None = None,
    seed: int | None = None,
) -> TorchRLEnvironmentAdapter:
    """Build a fresh TorchRL environment with task-owned observation fields.

    Args:
        factory: Raw environment factory.
        mode: Training or evaluation mode.
        render_mode: Optional render mode.
        seed: Optional deterministic initial seed.

    Returns:
        TorchRL environment emitting float32 nested observations and canonical
        ``next`` reward/termination fields.
    """

    return TorchRLEnvironmentAdapter(factory, mode=mode, render_mode=render_mode, seed=seed)


@dataclass(frozen=True)
class GymEnvironmentFactory:
    """Create a standard Gymnasium environment with explicit outcome semantics."""

    environment_id: str
    observation_key: str = "state"
    success_spec: SuccessSpec = SuccessSpec(defined=False)

    @property
    def semantic_descriptor(self) -> EnvironmentSemanticDescriptor:
        """Return registered native semantics without constructing an environment.

        Args:
            None; resolves the existing Gymnasium registration.
        Returns:
            Native reward/boundary identity with explicit observation key.
        """
        return EnvironmentSemanticDescriptor(
            environment_id=f"gymnasium:{self.environment_id}",
            observation_semantics=f"native-float32:{self.observation_key}:v1",
            action_semantics="native-bounded-continuous:v1", reward_definition="registered-native:v1",
            success_definition=self.success_spec.semantic_definition_id,
            termination_rule="registered-native:v1", truncation_rule="gymnasium-time-limit:v1",
            chunk_terminal_rule="native-flags:v1", max_episode_steps=gymnasium.spec(self.environment_id).max_episode_steps,
            environment_parameters={"gymnasium_version": gymnasium.__version__},
        )

    def make(
        self,
        *,
        mode: EnvironmentMode,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> gymnasium.Env[object, object]:
        """Create a fresh registered environment and seed its first reset.

        Args:
            mode: Training/evaluation mode; standard Gym construction is the
                same for both.
            render_mode: Optional render mode fixed at environment creation.
            seed: Optional deterministic seed for the first reset.

        Returns:
            Fresh registered Gymnasium environment.
        """

        del mode
        # Gymnasium 0.29 probes the optional ``mujoco_py`` import before its
        # native ``mujoco`` backend. A partially installed mujoco_py can raise
        # an OSError (rather than ImportError) while compiling in a read-only
        # environment. Hide only that optional module during native MuJoCo
        # environment import; restore normal import resolution immediately.
        spec = gymnasium.spec(self.environment_id)
        entry_point = str(spec.entry_point)
        suppress_mujoco_py = entry_point.startswith("gymnasium.envs.mujoco") and "mujoco_py" not in sys.modules
        if suppress_mujoco_py:
            sys.modules["mujoco_py"] = ModuleType("mujoco_py")
        try:
            env = gymnasium.make(self.environment_id, render_mode=render_mode)
        finally:
            if suppress_mujoco_py:
                del sys.modules["mujoco_py"]
        if seed is not None:
            env.reset(seed=seed)
        return cast(gymnasium.Env[object, object], env)


def _extract_toy_success(info: Mapping[str, object]) -> bool:
    """Return the deterministic fixture's explicit success flag."""

    return bool(info.get("success", False))


@dataclass(frozen=True)
class DeterministicContinuousFactory:
    """Factory for the bounded deterministic RL contract fixture."""

    state_dim: int = 2
    max_steps: int = 32
    success_spec: SuccessSpec = SuccessSpec(defined=True, extractor=_extract_toy_success, definition_id="info.success:v1")
    observation_key: str = "state"

    @property
    def semantic_descriptor(self) -> EnvironmentSemanticDescriptor:
        """Return the deterministic fixture's actual raw-step behavior identity.

        Args:
            None; reads the resolved state width and time limit.
        Returns:
            Descriptor of identity coordinates, fixture reward and info success.
        """
        return EnvironmentSemanticDescriptor(
            environment_id="deterministic_continuous:v1",
            observation_semantics=f"identity-float32:{self.observation_key}:v1",
            action_semantics="bounded-minus-one-one:v1", reward_definition="deterministic-distance:v1",
            success_definition=self.success_spec.semantic_definition_id,
            termination_rule="fixture-native:v1", truncation_rule="max_steps:v1",
            chunk_terminal_rule="native-flags:v1", max_episode_steps=self.max_steps,
            environment_parameters={"state_dim": self.state_dim},
            bootstrap_constraint=self.reward_spec.bootstrap_on_truncation,
        )

    @property
    def reward_spec(self) -> RewardSpec:
        """Declare the fixture's raw-step discount and truncation semantics."""

        return RewardSpec(0.99, "environment_step", bootstrap_on_truncation=True)

    def make(
        self,
        *,
        mode: EnvironmentMode,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> gymnasium.Env[object, object]:
        """Create a fresh deterministic environment; seed is applied on reset.

        Args:
            mode: Training/evaluation mode; fixture dynamics are shared.
            render_mode: Ignored because this fixture has no renderer.
            seed: Optional deterministic seed for the first reset.

        Returns:
            Fresh bounded deterministic contract environment.
        """

        del mode, render_mode
        env = DeterministicContinuousEnv(state_dim=self.state_dim, max_steps=self.max_steps)
        if seed is not None:
            env.reset(seed=seed)
        return cast(gymnasium.Env[object, object], env)


class DeterministicContinuousEnv(gymnasium.Env[NumpyArray, NumpyArray]):
    """Small deterministic bounded-control fixture for RL contract tests."""

    metadata = {"render_modes": []}

    def __init__(self, *, state_dim: int = 2, max_steps: int = 32) -> None:
        """Initialize a seeded state-to-zero control problem.

        Args:
            state_dim: Positive continuous state width.
            max_steps: Positive independent truncation limit.
        """

        super().__init__()
        if state_dim <= 0 or max_steps <= 0:
            raise ValueError("state_dim and max_steps must be positive.")
        self.state_dim = state_dim
        self.max_steps = max_steps
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (state_dim,), dtype=np.float32)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self._state = np.zeros(state_dim, dtype=np.float32)
        self._steps = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NumpyArray, dict[str, Any]]:
        """Reset to a deterministic seed-dependent state.

        Args:
            seed: Optional seed controlling the deterministic initial offset.
            options: Unused Gymnasium reset options.

        Returns:
            Float32 state shaped ``(state_dim,)`` and initial success info.
        """

        del options
        super().reset(seed=seed)
        self._state = np.linspace(0.8, -0.8, self.state_dim, dtype=np.float32)
        if seed is not None:
            self._state += np.float32((seed % 7) * 0.01)
        self._steps = 0
        return self._state.copy(), {"success": False}

    def step(self, action: NumpyArray) -> tuple[NumpyArray, float, bool, bool, dict[str, Any]]:
        """Advance one bounded transition and expose task success in info.

        Args:
            action: Float action shaped ``(1,)`` and clipped to ``[-1,1]``.

        Returns:
            Next state, dense reward, termination, truncation, and explicit
            success info using Gymnasium's five-value contract.
        """

        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (1,):
            raise ValueError(f"action must have shape (1,), got {action_array.shape}")
        clipped = np.clip(action_array, -1.0, 1.0)[0]
        self._state = self._state.copy()
        self._state[0] += np.float32(0.2 * clipped)
        self._state[1:] *= np.float32(0.98)
        self._steps += 1
        distance = float(np.square(self._state).mean())
        reward = -distance - 0.01 * float(clipped * clipped)
        terminated = bool(distance < 0.0025)
        truncated = bool(self._steps >= self.max_steps and not terminated)
        return self._state.copy(), reward, terminated, truncated, {"success": terminated}
