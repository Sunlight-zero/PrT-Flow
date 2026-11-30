"""Robomimic Lift low-dimensional normalization and Gymnasium adapter."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import gymnasium
import h5py
import numpy as np
from gymnasium import spaces
from gymnasium.core import RenderFrame

from dp_modified.envs.base import ChunkTerminationSpec, EnvironmentFactory, EnvironmentMode, RewardSpec, SuccessSpec
from dp_modified.core.policy_artifacts import canonical_config_sha256
from dp_modified.envs.semantics import EnvironmentSemanticDescriptor

if TYPE_CHECKING:
    from dp_modified.envs.diagnostic_adapters import DiagnosticAdapter


DEFAULT_LIFT_LOW_DIM_KEYS: tuple[str, ...] = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
)

TrainingTransitionSemantics = Literal[
    "native",
    "sac_flow_sparse",
    "sac_flow_source_parity",
    "native_success_chunk_terminal",
]
SAC_FLOW_SPARSE_TRANSFORM_VERSION = "robomimic_sac_flow_sparse_v2"
SAC_FLOW_SOURCE_PARITY_TRANSFORM_VERSION = "robomimic_sac_flow_source_parity_v1"


def _extract_robomimic_success(info: Mapping[str, object]) -> bool:
    """Extract Robomimic's explicit ``is_success['task']`` signal."""

    value = info.get("is_success", False)
    if isinstance(value, Mapping):
        return bool(value.get("task", any(bool(item) for item in value.values())))
    return bool(value)

ROBOMIMIC_SUCCESS_SPEC = SuccessSpec(
    defined=True,
    extractor=_extract_robomimic_success,
    monitor_key="eval/success_rate",
    definition_id="robomimic.is_success.task:v1",
)

class LowdimTransform(Protocol):
    """Transform raw Robomimic state/actions at the environment boundary."""

    @property
    def observation_dim(self) -> int:
        """Return the policy state width."""

        ...

    @property
    def action_dim(self) -> int:
        """Return the controller action width."""

        ...

    def normalize_observation(self, raw_observation: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return policy state with the same leading dimensions."""

        ...

    def denormalize_action(self, normalized_action: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return raw controller action with the same leading dimensions."""

        ...


@dataclass(frozen=True)
class IdentityLowdimTransform:
    """Keep official HDF5 raw observations and controller actions unchanged."""

    observation_dim: int
    action_dim: int = 7

    def normalize_observation(self, raw_observation: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Validate and return a float32 state array."""

        return _as_last_dim(raw_observation, self.observation_dim, "observation")

    def denormalize_action(self, normalized_action: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Validate and return a float32 controller action array."""

        return _as_last_dim(normalized_action, self.action_dim, "action")


class RobomimicLowdimEnv(gymnasium.Env[dict[str, np.ndarray[Any, Any]], np.ndarray[Any, Any]]):
    """Wrap one legacy Robomimic environment with a Gymnasium lowdim API."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(
        self,
        raw_env: Any,
        transform: LowdimTransform,
        *,
        low_dim_keys: tuple[str, ...] = DEFAULT_LIFT_LOW_DIM_KEYS,
        max_episode_steps: int = 300,
        render_mode: str | None = None,
        initial_seed: int | None = None,
        training_transition_semantics: TrainingTransitionSemantics = "native",
    ) -> None:
        """Initialize one environment wrapper.

        Args:
            raw_env: Robomimic ``EnvRobosuite`` instance at the third-party
                boundary.
            transform: Shared validated min/max transform.
            low_dim_keys: Ordered raw observation fields concatenated to state.
            max_episode_steps: Explicit source-compatible time-limit budget.
            render_mode: Fixed Gymnasium rendering mode.
            initial_seed: Seed consumed by the first reset when the caller
                does not provide another seed.
            training_transition_semantics: ``native`` preserves Robomimic
                rewards/termination. ``sac_flow_sparse`` and
                ``sac_flow_source_parity`` map raw rewards
                ``0/1`` to ``-1/0`` and terminates at first success.
                ``native_success_chunk_terminal`` preserves raw rewards and
                boundaries here; the factory capability delegates success
                termination to the shared chunk executor after a full chunk.

        Returns:
            None after validating options and setting wrapper state/spaces.
        """

        super().__init__()
        if not low_dim_keys:
            raise ValueError("low_dim_keys must not be empty.")
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive.")
        self.raw_env = raw_env
        self.transform = transform
        self.low_dim_keys = low_dim_keys
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self._pending_seed = initial_seed
        self._step_count = 0
        self._last_success = False
        if not isinstance(training_transition_semantics, str) or training_transition_semantics not in {"native", "sac_flow_sparse", "sac_flow_source_parity", "native_success_chunk_terminal"}:
            raise ValueError("unsupported Robomimic training transition semantics.")
        self.training_transition_semantics = training_transition_semantics
        self.action_space = spaces.Box(
            low=-np.ones(transform.action_dim, dtype=np.float32),
            high=np.ones(transform.action_dim, dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(transform.observation_dim,),
                    dtype=np.float32,
                )
            }
        )

    @property
    def observation_key(self) -> str:
        """Return the canonical task observation field name."""

        return "state"

    def make_diagnostic_adapter(self) -> "DiagnosticAdapter":
        """Return owned Lift physical adapter or public action-only capability.

        Returns: Adapter reading actual controller action and existing raw state.
        """
        from dp_modified.envs.diagnostic_adapters import ActionOnlyAdapter
        from dp_modified.envs.lift_diagnostic_adapter import LiftDiagnosticAdapter
        inner = getattr(self.raw_env, "env", None)
        if inner is not None and hasattr(inner, "cube_body_id") and hasattr(inner, "cube"):
            return LiftDiagnosticAdapter(self)
        return ActionOnlyAdapter(self.transform.action_dim, 1.0 / float(getattr(inner, "control_freq", 20)), actual_action_reader=lambda: np.asarray(self.diagnostic_last_action, dtype=np.float32), transform_id=type(self.transform).__name__)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, object]]:
        """Reset the legacy environment and return normalized state plus info.

        Args:
            seed: Optional deterministic seed.  If omitted, a seed supplied to
                the factory is consumed once on this first reset.
            options: Optional ``initial_state`` array for deterministic replay.

        Returns:
            ``(obs, info)`` where ``obs['state']`` is finite float32 ``(19,)``.
        """

        effective_seed = seed if seed is not None else self._pending_seed
        self._pending_seed = None
        if effective_seed is not None:
            super().reset(seed=effective_seed)
            np.random.seed(effective_seed)
        raw_options = {} if options is None else options
        initial_state = raw_options.get("initial_state")
        if initial_state is not None:
            reset_to = getattr(self.raw_env, "reset_to", None)
            if not callable(reset_to):
                raise ValueError("Robomimic environment does not support options['initial_state'].")
            raw_observation = reset_to({"states": np.asarray(initial_state).copy()})
        else:
            raw_observation = self.raw_env.reset()
        self._step_count = 0
        self._last_success = False
        return self._observation(raw_observation), {"is_success": {"task": False}, "success": False}

    def step(
        self,
        action: np.ndarray[Any, Any],
    ) -> tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, object]]:
        """Execute one finite normalized action using source affine semantics.

        Args:
            action: Float controller action shaped ``(Da,)``, where Da is
                the transform's source-derived width. Values outside the nominal
                ``[-1, 1]`` policy interval are accepted and passed through
                the source affine inverse transform unchanged; only shape and
                finiteness are validated.

        Returns:
            Gymnasium ``(observation, reward, terminated, truncated, info)``.
            Robomimic's fixed-horizon task termination is preserved and the
            configured episode limit is reported as truncation.
        """

        normalized = np.asarray(action, dtype=np.float32)
        if normalized.shape != (self.transform.action_dim,):
            raise ValueError(f"Lift action must have shape {(self.transform.action_dim,)}, got {normalized.shape}.")
        if not np.isfinite(normalized).all():
            raise ValueError("Lift normalized action must be finite.")
        controller_action = self.transform.denormalize_action(normalized)
        self.diagnostic_last_action = controller_action.copy()
        raw_result = self.raw_env.step(controller_action)
        if not isinstance(raw_result, tuple) or len(raw_result) not in {4, 5}:
            raise TypeError("Robomimic step must return a four- or five-value tuple.")
        raw_observation = raw_result[0]
        reward = float(raw_result[1])
        raw_terminated = bool(raw_result[2])
        if len(raw_result) == 4:
            raw_truncated = False
            raw_info = raw_result[3]
        else:
            raw_truncated = bool(raw_result[3])
            raw_info = raw_result[4]
        info: dict[str, object] = dict(raw_info) if isinstance(raw_info, Mapping) else {}
        success = _raw_success(self.raw_env)
        info["is_success"] = {"task": success}
        info["success"] = success
        self._last_success = success
        self._step_count += 1
        truncated = raw_truncated or self._step_count >= self.max_episode_steps
        terminated = raw_terminated
        if self.training_transition_semantics in {"sac_flow_sparse", "sac_flow_source_parity"}:
            if not np.isfinite(reward) or reward not in {0.0, 1.0}:
                raise ValueError("SAC-Flow reward semantics require native Robomimic rewards in {0,1}.")
            reward_success = reward == 1.0
            if reward_success != success:
                raise ValueError("Robomimic native reward and task success disagree under SAC-Flow semantics.")
            reward = 0.0 if reward_success else -1.0
            terminated = reward_success
            truncated = truncated or (raw_terminated and not reward_success)
        return self._observation(raw_observation), reward, terminated, truncated, info

    def render(self) -> RenderFrame | None:
        """Render one RGB frame when the raw environment supports it."""

        render = getattr(self.raw_env, "render", None)
        if not callable(render):
            return None
        if self.render_mode == "human":
            result = render(mode="human")
        else:
            result = render(mode="rgb_array", height=256, width=256, camera_name="agentview")
        return None if result is None else cast(RenderFrame, np.asarray(result))

    def close(self) -> None:
        """Close the legacy Robosuite resources."""

        close = getattr(self.raw_env, "close", None)
        if callable(close):
            close()

    def _observation(self, raw_observation: object) -> dict[str, np.ndarray[Any, Any]]:
        """Extract, concatenate, and normalize the ordered lowdim fields."""

        if isinstance(raw_observation, Mapping):
            observation_mapping = cast(Mapping[str, object], raw_observation)
        else:
            getter = getattr(self.raw_env, "get_observation", None)
            if not callable(getter):
                raise TypeError("Robomimic reset/step did not return a mapping observation.")
            loaded_observation = getter()
            if not isinstance(loaded_observation, Mapping):
                raise TypeError("Robomimic get_observation did not return a mapping.")
            observation_mapping = cast(Mapping[str, object], loaded_observation)
        values: list[np.ndarray[Any, Any]] = []
        for key in self.low_dim_keys:
            if key not in observation_mapping:
                raise ValueError(f"Robomimic observation is missing lowdim key {key!r}.")
            values.append(np.asarray(observation_mapping[key], dtype=np.float32).reshape(-1))
        state = np.concatenate(values, axis=0)
        normalized = self.transform.normalize_observation(state)
        return {"state": normalized}


@dataclass(frozen=True)
class RobomimicHdf5LowdimEnvironmentFactory(EnvironmentFactory):
    """Create raw-state Robomimic environments from official HDF5 metadata."""

    dataset_path: Path
    low_dim_keys: tuple[str, ...]
    observation_dim: int
    max_episode_steps: int = 300
    action_dim: int = 7
    success_spec: SuccessSpec = ROBOMIMIC_SUCCESS_SPEC
    observation_key: str = "state"
    training_transition_semantics: TrainingTransitionSemantics = "native"
    training_reward_shaping: bool = False
    reward_gamma: float = 0.99
    _transform: IdentityLowdimTransform = field(init=False, repr=False, compare=False)

    @property
    def semantic_descriptor(self) -> EnvironmentSemanticDescriptor:
        """Return raw-state semantics using only HDF5's environment metadata.

        Args:
            None; reads the source env_args attribute without simulator creation.
        Returns:
            Native coordinates and task reward/boundary identity.
        """
        with h5py.File(self.dataset_path, "r") as dataset:
            metadata = json.loads(dataset["data"].attrs["env_args"])
        if not isinstance(metadata, Mapping):
            raise ValueError("Robomimic environment metadata must be a mapping.")
        return _robomimic_semantic_descriptor(
            metadata=metadata, observation_key=self.observation_key, low_dim_keys=self.low_dim_keys,
            coordinate_transform="native-identity:v1", max_episode_steps=self.max_episode_steps,
            transition_semantics=self.training_transition_semantics, shaping=self.training_reward_shaping,
            success_definition=self.success_spec.semantic_definition_id,
            normalizer_sha256=None,
        )

    @property
    def chunk_termination_spec(self) -> ChunkTerminationSpec:
        """Expose task-selected training success termination at chunk end.

        Args:
            None.

        Returns:
            Capability consumed by generic chunk execution, never raw stepping.
        """
        return ChunkTerminationSpec(self.training_transition_semantics == "native_success_chunk_terminal")

    @property
    def reward_spec(self) -> RewardSpec:
        """Expose the configured per-primitive-step Bellman contract.

        Args:
            None.

        Returns:
            Validated reward discount with bootstrapping on time-limit truncation.
        """

        return RewardSpec(self.reward_gamma, "environment_step", bootstrap_on_truncation=True)

    def __post_init__(self) -> None:
        """Validate HDF5 path, dimensions, and configured reward semantics.

        Args:
            None; uses configured factory fields.

        Returns:
            None after validating fields and constructing the identity transform.
        """

        _ = self.reward_spec
        path = Path(self.dataset_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Robomimic HDF5 dataset does not exist: {path}")
        if not self.low_dim_keys or self.observation_dim <= 0 or self.action_dim <= 0 or self.max_episode_steps <= 0:
            raise ValueError("Robomimic HDF5 environment dimensions/options are invalid.")
        if not isinstance(self.training_transition_semantics, str) or self.training_transition_semantics not in {"native", "sac_flow_sparse", "sac_flow_source_parity", "native_success_chunk_terminal"}:
            raise ValueError("unsupported Robomimic training transition semantics.")
        if not isinstance(self.training_reward_shaping, bool):
            raise ValueError("training_reward_shaping must be bool.")
        object.__setattr__(self, "dataset_path", path)
        object.__setattr__(self, "_transform", IdentityLowdimTransform(self.observation_dim, self.action_dim))

    def make(
        self,
        *,
        mode: EnvironmentMode,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> gymnasium.Env[object, object]:
        """Create one fresh simulator from HDF5-owned environment metadata.

        Args:
            mode: Enable requested reward shaping only for training; evaluation
                preserves the reward settings stored in the HDF5 metadata.
            render_mode: Optional human or RGB rendering mode.
            seed: Seed consumed by the wrapper's first reset.

        Returns:
            Independent low-dimensional Gymnasium environment using raw state
            observations and controller actions with the configured task limits.
        """

        if render_mode not in {None, "rgb_array", "human"}:
            raise ValueError(f"unsupported Robomimic render_mode {render_mode!r}.")
        os.environ.setdefault("MUJOCO_GL", "egl")
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils

        ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": list(self.low_dim_keys)})
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=str(self.dataset_path))
        if not isinstance(env_meta, Mapping):
            raise ValueError("Robomimic HDF5 environment metadata must be a mapping.")
        metadata = dict(env_meta)
        raw_kwargs = metadata.get("env_kwargs")
        if not isinstance(raw_kwargs, Mapping):
            raise ValueError("Robomimic HDF5 metadata must contain env_kwargs.")
        env_kwargs = dict(raw_kwargs)
        env_kwargs["has_renderer"] = render_mode == "human"
        env_kwargs["has_offscreen_renderer"] = render_mode == "rgb_array"
        if mode == "train" and self.training_reward_shaping:
            env_kwargs["reward_shaping"] = True
        metadata["env_kwargs"] = env_kwargs
        raw_env = EnvUtils.create_env_from_metadata(
            env_meta=metadata,
            render=render_mode == "human",
            render_offscreen=render_mode == "rgb_array",
            use_image_obs=False,
        )
        inner = getattr(raw_env, "env", None)
        if inner is not None and hasattr(inner, "hard_reset"):
            inner.hard_reset = False
        return cast(
            gymnasium.Env[object, object],
            RobomimicLowdimEnv(
                raw_env,
                self._transform,
                low_dim_keys=self.low_dim_keys,
                max_episode_steps=self.max_episode_steps,
                render_mode=render_mode,
                initial_seed=seed,
                training_transition_semantics=(
                    self.training_transition_semantics if mode == "train" else "native"
                ),
            ),
        )


__all__ = [
    "DEFAULT_LIFT_LOW_DIM_KEYS",
    "IdentityLowdimTransform",
    "ROBOMIMIC_SUCCESS_SPEC",
    "RobomimicHdf5LowdimEnvironmentFactory",
    "RobomimicLowdimEnv",
    "SAC_FLOW_SPARSE_TRANSFORM_VERSION",
    "SAC_FLOW_SOURCE_PARITY_TRANSFORM_VERSION",
    "TrainingTransitionSemantics",
]


def _as_last_dim(
    value: np.ndarray[Any, Any],
    dimension: int,
    label: str,
) -> np.ndarray[Any, Any]:
    """Validate one tensor-like value's final feature dimension."""

    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0 or array.shape[-1] != dimension:
        raise ValueError(f"{label} final dimension must be {dimension}, got {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values.")
    return array


def _robomimic_semantic_descriptor(
    *, metadata: Mapping[str, object], observation_key: str, low_dim_keys: tuple[str, ...],
    coordinate_transform: str, max_episode_steps: int, transition_semantics: TrainingTransitionSemantics,
    shaping: bool, normalizer_sha256: str | None, success_definition: str,
) -> EnvironmentSemanticDescriptor:
    """Describe actual lowdim behavior from the factory's parsed source fields.

    Args:
        metadata: Deserialized source environment metadata, including task id
            and original reward settings. Render flags are excluded because
            make() overrides them independently of training mathematics.
        observation_key: Public observation leaf.
        low_dim_keys: Ordered raw Robomimic state leaves.
        coordinate_transform: Explicit observation/action transform version.
        max_episode_steps: Actual primitive-step wrapper time limit.
        transition_semantics: Existing native/sparse/chunk terminal rule.
        shaping: Whether training overrides native reward_shaping to True.
        normalizer_sha256: Source affine normalizer identity, or None for raw state.
        success_definition: Explicit owner definition id, never callable repr.
    Returns:
        Canonical semantics with actual source metadata and coordinate identity.
    """
    source = dict(metadata)
    raw_kwargs = source.get("env_kwargs")
    if isinstance(raw_kwargs, Mapping):
        source["env_kwargs"] = {key: value for key, value in raw_kwargs.items()
                                if key not in {"has_renderer", "has_offscreen_renderer"}}
    identities = {"environment_metadata": canonical_config_sha256(source)}
    if normalizer_sha256 is not None:
        identities["environment_normalizer"] = normalizer_sha256
    sparse = transition_semantics in {"sac_flow_sparse", "sac_flow_source_parity"}
    reward_definition = (
        SAC_FLOW_SOURCE_PARITY_TRANSFORM_VERSION
        if transition_semantics == "sac_flow_source_parity"
        else SAC_FLOW_SPARSE_TRANSFORM_VERSION
        if sparse
        else "robosuite-native:v1"
    )
    return EnvironmentSemanticDescriptor(
        environment_id=f"robomimic:{source.get('env_name', 'source-metadata')}:v1",
        observation_semantics=f"{coordinate_transform}:{observation_key}:{json.dumps(low_dim_keys)}",
        action_semantics=coordinate_transform, reward_definition=reward_definition,
        success_definition=success_definition, termination_rule="reward-success:v1" if sparse else "raw-env-done:v1",
        truncation_rule="raw-truncated-or-wrapper-time-limit-or-sparse-failed-done:v1" if sparse else "raw-truncated-or-wrapper-time-limit:v1",
        chunk_terminal_rule=transition_semantics, max_episode_steps=max_episode_steps,
        reward_parameters={"training_shaping_override": shaping}, asset_identities=identities,
        bootstrap_constraint=True,
        environment_parameters={"evaluation_reward": "native:v1"},
    )


def _raw_success(raw_env: Any) -> bool:
    """Convert a Robomimic ``is_success`` mapping to one boolean."""

    checker = getattr(raw_env, "is_success", None)
    if not callable(checker):
        return False
    value = checker()
    if isinstance(value, Mapping):
        return bool(value.get("task", any(bool(item) for item in value.values())))
    return bool(value)
