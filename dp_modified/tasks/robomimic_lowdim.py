"""Task composition for official low-dimensional Robomimic HDF5 data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Literal, cast
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset

from dp_modified.core.config_values import config_float, config_int
from dp_modified.diagnostics.options import parse_diagnostic_thresholds
from dp_modified.diagnostics.types import DiagnosticThresholds
from dp_modified.data.assets import DatasetAssetManifest, describe_asset
from dp_modified.core.file_integrity import parse_sha256
from dp_modified.core.horizon import Horizon
from dp_modified.core.numpy_types import NumpyArray
from dp_modified.core.specs import ModelSpec, ObservationField, ObservationSpec
from dp_modified.core.types import BatchDict
from dp_modified.data.normalizer import Normalizer, TensorStats
from dp_modified.data.robomimic_lowdim_dataset import (
    RobomimicHdf5LowdimDatasetOptions,
    RobomimicHdf5LowdimSequenceDataset,
)
from dp_modified.envs.base import EnvironmentFactory, SuccessSpec
from dp_modified.envs.robomimic_lowdim import (
    DEFAULT_LIFT_LOW_DIM_KEYS,
    ROBOMIMIC_SUCCESS_SPEC,
    SAC_FLOW_SPARSE_TRANSFORM_VERSION,
    SAC_FLOW_SOURCE_PARITY_TRANSFORM_VERSION,
    RobomimicHdf5LowdimEnvironmentFactory,
    TrainingTransitionSemantics,
)
from dp_modified.eval.base import BaseEvaluator
from dp_modified.eval.robomimic_lowdim_evaluator import (
    RobomimicLowdimEvaluator,
    RobomimicLowdimEvaluatorOptions,
)
from dp_modified.tasks.base import BaseTask, DatasetLimits, EvaluatorBuildContext
from dp_modified.tasks.capabilities import (
    EnvironmentBuildContext,
    EnvironmentProvider,
    OfflineTransitionBuildContext,
    OfflineTransitionProvider,
    PolicyNormalizerProvider,
    SuccessProvider,
)
from dp_modified.data.offline_transitions import OfflineTransitionSource, load_offline_transition_source


def relocate_evaluation_hdf5(
    task_type: str, options: Mapping[str, object], dataset_path: Path,
) -> dict[str, object]:
    """Bind the archived HDF5 identity to a local file for evaluation."""
    source = options.get("source")
    if task_type != "robomimic_lowdim" or not isinstance(source, Mapping) or source.get("type") != "robomimic_hdf5":
        raise ValueError("--robomimic-hdf5 requires a low-dimensional Robomimic HDF5 checkpoint.")
    if not source.get("dataset_sha256"):
        raise ValueError("Relocating an evaluation HDF5 requires its saved dataset SHA-256.")
    # Task construction verifies the saved digest against the relocated file.
    return {**options, "source": {**source, "dataset_path": str(dataset_path.resolve())}}


@dataclass(frozen=True)
class RobomimicHdf5SourceOptions:
    """Official raw low-dimensional Robomimic HDF5 asset settings."""

    type: Literal["robomimic_hdf5"]
    dataset_path: Path
    task_name: str
    low_dim_keys: tuple[str, ...]
    dataset_sha256: str | None
    offline_transition_manifest: Path | None
    val_ratio: float
    split_seed: int


@dataclass(frozen=True)
class RobomimicLowdimTaskOptions:
    """Validated common horizons plus one explicit data/source variant."""

    source: RobomimicHdf5SourceOptions
    observation_steps: int = 1
    prediction_horizon: int = 4
    action_steps: int = 4
    max_train_episodes: int | None = None
    max_episode_steps: int = 300
    observation_normalization: Literal["dataset_minmax", "identity"] = "dataset_minmax"
    training_transition_semantics: TrainingTransitionSemantics = "native"
    training_reward_shaping: bool = False
    reward_gamma: float = 0.99
    diagnostic_thresholds: DiagnosticThresholds = DiagnosticThresholds()


class RobomimicLowdimTask(
    BaseTask[RobomimicLowdimTaskOptions],
    EnvironmentProvider,
    OfflineTransitionProvider,
    PolicyNormalizerProvider,
    SuccessProvider,
):
    """Build the shared IL data and task-owned Lift environment seams."""

    def dataset_asset_manifest(self) -> DatasetAssetManifest:
        """Return current data, normalization and environment source identities.

        Args:
            None; reads this task's explicitly owned source files.
        Returns:
            HDF5 dataset identity and the optional prepared transition manifest.
        """
        source = self.options.source
        assets = [describe_asset("dataset", source.dataset_path)]
        if source.offline_transition_manifest is not None:
            assets.append(describe_asset("offline_transition_manifest", source.offline_transition_manifest))
        return DatasetAssetManifest(1, tuple(assets))

    def validate_options(self, options: Mapping[str, object]) -> RobomimicLowdimTaskOptions:
        """Parse paths, horizons, and task dimensions with fail-fast checks.

        Args:
            options: YAML task option mapping, including optional
                ``reward_gamma``: finite per-primitive-step discount in (0, 1].
                ``training_transition_semantics`` selects native stepping,
                sparse primitive-success termination, or native reward with
                task-advertised complete-chunk success termination.

        Returns:
            Immutable :class:`RobomimicLowdimTaskOptions`.

        Raises:
            ValueError: If required paths, dimensions, or options are invalid.
            FileNotFoundError: If one required source asset is absent.
        """

        raw_reward_gamma = options.get("reward_gamma", 0.99)
        if isinstance(raw_reward_gamma, bool):
            raise ValueError("reward_gamma must be a numeric discount, not bool.")
        reward_gamma = config_float(raw_reward_gamma, name="reward_gamma")
        if not math.isfinite(reward_gamma) or not 0.0 < reward_gamma <= 1.0:
            raise ValueError("reward_gamma must be finite and in (0, 1].")
        raw_source = options.get("source")
        if not isinstance(raw_source, Mapping):
            raise ValueError("Robomimic lowdim task.options.source must be a mapping.")
        source_type = str(raw_source.get("type", ""))
        if source_type != "robomimic_hdf5":
            raise ValueError("Robomimic lowdim source.type must be 'robomimic_hdf5'.")
        if "dataset_path" not in raw_source or "task_name" not in raw_source:
            raise ValueError("Robomimic HDF5 source requires dataset_path and task_name.")
        dataset_path = _required_path(raw_source["dataset_path"], "dataset_path")
        raw_keys = raw_source.get("low_dim_keys", DEFAULT_LIFT_LOW_DIM_KEYS)
        if not isinstance(raw_keys, (list, tuple)) or not all(isinstance(key, str) for key in raw_keys):
            raise ValueError("Robomimic HDF5 low_dim_keys must be a string sequence.")
        low_dim_keys = tuple(raw_keys)
        if not low_dim_keys or len(set(low_dim_keys)) != len(low_dim_keys):
            raise ValueError("Robomimic HDF5 low_dim_keys must be non-empty and unique.")
        raw_hash = raw_source.get("dataset_sha256")
        dataset_sha256 = None if raw_hash is None else parse_sha256(raw_hash, name="dataset_sha256")
        if dataset_sha256 is not None:
            from dp_modified.core.file_integrity import require_file_sha256

            require_file_sha256(dataset_path, dataset_sha256, label="Robomimic HDF5 dataset")
        manifest_value = raw_source.get("offline_transition_manifest")
        manifest = None if manifest_value is None else Path(str(manifest_value)).expanduser().resolve()
        val_ratio = float(raw_source.get("val_ratio", 0.1))
        split_seed = config_int(raw_source.get("split_seed", 0), name="split_seed")
        if not 0.0 < val_ratio < 1.0 or split_seed < 0:
            raise ValueError("Robomimic HDF5 val_ratio must be in (0,1) and split_seed non-negative.")
        _inspect_hdf5(
            dataset_path,
            low_dim_keys,
            configured_task_name=str(raw_source["task_name"]),
        )
        source = RobomimicHdf5SourceOptions(
            type="robomimic_hdf5",
            dataset_path=dataset_path,
            task_name=str(raw_source["task_name"]),
            low_dim_keys=low_dim_keys,
            dataset_sha256=dataset_sha256,
            offline_transition_manifest=manifest,
            val_ratio=val_ratio,
            split_seed=split_seed,
        )
        observation_steps = config_int(options.get("observation_steps", 1), name="observation_steps")
        prediction_horizon = config_int(options.get("prediction_horizon", 4), name="prediction_horizon")
        action_steps = config_int(options.get("action_steps", 4), name="action_steps")
        max_train_episodes = (
            None
            if options.get("max_train_episodes") is None
            else config_int(options["max_train_episodes"], name="max_train_episodes")
        )
        max_episode_steps = config_int(options.get("max_episode_steps", 300), name="max_episode_steps")
        normalization_value = options.get("observation_normalization", "dataset_minmax")
        if normalization_value not in {"dataset_minmax", "identity"}:
            raise ValueError(
                "Robomimic observation_normalization must be 'dataset_minmax' or 'identity'."
            )
        semantics_value = options.get("training_transition_semantics", "native")
        if not isinstance(semantics_value, str) or semantics_value not in {"native", "sac_flow_sparse", "sac_flow_source_parity", "native_success_chunk_terminal"}:
            raise ValueError(
                "Robomimic training_transition_semantics must be 'native', 'sac_flow_sparse', "
                "'sac_flow_source_parity', or 'native_success_chunk_terminal'."
            )
        training_reward_shaping = options.get("training_reward_shaping", False)
        if not isinstance(training_reward_shaping, bool):
            raise ValueError("Robomimic training_reward_shaping must be bool.")
        if observation_steps <= 0 or prediction_horizon <= 0 or action_steps <= 0:
            raise ValueError("observation_steps, prediction_horizon, and action_steps must be positive.")
        if action_steps > prediction_horizon:
            raise ValueError("action_steps must be <= prediction_horizon.")
        if max_train_episodes is not None and max_train_episodes <= 0:
            raise ValueError("max_train_episodes must be positive when provided.")
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive.")
        if training_reward_shaping and semantics_value == "sac_flow_sparse":
            raise ValueError(
                "Robomimic training_reward_shaping cannot be combined with "
                "training_transition_semantics='sac_flow_sparse'."
            )
        if training_reward_shaping and semantics_value == "sac_flow_source_parity":
            raise ValueError(
                "Robomimic training_reward_shaping cannot be combined with "
                "training_transition_semantics='sac_flow_source_parity'."
            )
        if (
            training_reward_shaping
            and source.offline_transition_manifest is not None
        ):
            raise ValueError(
                "Robomimic training_reward_shaping cannot be combined with "
                "offline_transition_manifest because stored rewards are unshaped."
            )
        return RobomimicLowdimTaskOptions(
            source=source,
            observation_steps=observation_steps,
            prediction_horizon=prediction_horizon,
            action_steps=action_steps,
            max_train_episodes=max_train_episodes,
            max_episode_steps=max_episode_steps,
            observation_normalization=cast(
                Literal["dataset_minmax", "identity"],
                normalization_value,
            ),
            training_transition_semantics=cast(
                TrainingTransitionSemantics,
                semantics_value,
            ),
            training_reward_shaping=training_reward_shaping,
            reward_gamma=reward_gamma,
            diagnostic_thresholds=parse_diagnostic_thresholds(options.get("diagnostic_thresholds")),
        )

    def build_model_spec(self) -> ModelSpec:
        """Infer observation and controller widths from the owned data source.

        Args:
            None; uses the validated task source.

        Returns:
            Lowdim ``state=(D,)`` and action width ``Da``, consistent across demos.
        """

        source = self.options.source
        state_dim, action_dim = _inspect_hdf5(
            source.dataset_path, source.low_dim_keys
        )

        return ModelSpec(
            observation=ObservationSpec(
                fields={"state": ObservationField(shape=(state_dim,), modality="low_dim")}
            ),
            action_dim=action_dim,
        )

    def build_datasets(
        self,
        *,
        horizon: Horizon,
        limits: DatasetLimits,
    ) -> tuple[Dataset[BatchDict], Dataset[BatchDict]]:
        """Build complete-horizon windows from disjoint train and validation demonstrations.

        Args:
            horizon: Shared policy horizon, which must match the task options.
            limits: Optional trainer sample/episode bounds.

        Returns:
            ``(train_dataset, validation_dataset)`` following the common
            top-level batch labels.
        """

        if horizon.obs_steps != self.options.observation_steps:
            raise ValueError("Task observation_steps disagrees with the shared horizon.")
        if horizon.pred_steps != self.options.prediction_horizon:
            raise ValueError("Task prediction_horizon disagrees with the shared horizon.")
        if horizon.action_steps != self.options.action_steps:
            raise ValueError("Task action_steps disagrees with the shared horizon.")
        source = self.options.source
        return (
            RobomimicHdf5LowdimSequenceDataset(
                RobomimicHdf5LowdimDatasetOptions(
                    dataset_path=source.dataset_path,
                    low_dim_keys=source.low_dim_keys,
                    observation_steps=horizon.obs_steps,
                    prediction_horizon=horizon.pred_steps,
                    split="train",
                    val_ratio=source.val_ratio,
                    seed=source.split_seed,
                    max_samples=limits.max_train_samples,
                )
            ),
            RobomimicHdf5LowdimSequenceDataset(
                RobomimicHdf5LowdimDatasetOptions(
                    dataset_path=source.dataset_path,
                    low_dim_keys=source.low_dim_keys,
                    observation_steps=horizon.obs_steps,
                    prediction_horizon=horizon.pred_steps,
                    split="val",
                    val_ratio=source.val_ratio,
                    seed=source.split_seed,
                    max_samples=limits.max_val_samples,
                )
            ),
        )

    def build_normalizer(
        self,
        *,
        train_dataset: Dataset[BatchDict],
        model_spec: ModelSpec,
    ) -> Normalizer:
        """Return source/task-selected normalization for offline training.

        Args:
            train_dataset: Training samples used by the task data contract.
            model_spec: Source-derived state and action dimensions.

        Returns:
            Identity for explicit source-parity mode;
            otherwise HDF5 dataset min/max statistics.
        """

        del train_dataset
        source = self.options.source
        if self.options.observation_normalization == "identity":
            return Normalizer()
        return _hdf5_normalizer(source, model_spec)

    def build_policy_normalizer(self, *, model_spec: ModelSpec) -> Normalizer:
        """Return the configured runtime policy normalization.

        Args:
            model_spec: Source-derived state and action dimensions.

        Returns:
            Identity for explicit source-parity mode;
            otherwise HDF5 dataset min/max statistics.
        """

        source = self.options.source
        if self.options.observation_normalization == "identity":
            return Normalizer()
        return _hdf5_normalizer(source, model_spec)

    def build_environment_factory(
        self,
        *,
        context: EnvironmentBuildContext,
    ) -> EnvironmentFactory:
        """Build a source-specific environment with task-owned reward discount.

        Args:
            context: Model spec with lowdim ``state=(D,)`` and source action width.

        Returns:
            HDF5 factory with per-primitive-step ``reward_gamma`` and
            continuing-time-limit bootstrapping, after validating dimensions.
        """

        if context.model_spec.action_dim != self.model_spec.action_dim:
            raise ValueError("Robomimic lowdim action width differs from task ModelSpec.")
        state = context.model_spec.observation.fields.get("state")
        expected = self.model_spec.observation.fields["state"]
        if state is None or state.shape != expected.shape or state.modality != "low_dim":
            raise ValueError("Robomimic lowdim observation state differs from task ModelSpec.")
        source = self.options.source
        return RobomimicHdf5LowdimEnvironmentFactory(
            dataset_path=source.dataset_path,
            low_dim_keys=source.low_dim_keys,
            observation_dim=context.model_spec.observation.fields["state"].shape[0],
            action_dim=context.model_spec.action_dim,
            max_episode_steps=self.options.max_episode_steps,
            training_transition_semantics=self.options.training_transition_semantics,
            training_reward_shaping=self.options.training_reward_shaping,
            reward_gamma=self.options.reward_gamma,
        )

    def build_offline_transition_source(
        self,
        *,
        context: OfflineTransitionBuildContext,
    ) -> OfflineTransitionSource | None:
        """Open offline transitions only when their boundaries match the task.

        Args:
            context: Expected observation field shapes and action dimension.

        Returns:
            Validated native or sparse HDF5 transitions, or None when absent.

        Raises:
            ValueError: If existing primitive transitions are requested with
                chunk-success terminal semantics; no chunk reconstruction is
                implemented for offline manifests.
        """

        source_options = self.options.source
        manifest = source_options.offline_transition_manifest
        if manifest is None:
            return None
        if self.options.training_transition_semantics == "native_success_chunk_terminal":
            raise ValueError(
                "native_success_chunk_terminal cannot use offline_transition_manifest: "
                "stored primitive boundaries do not represent chunk-success terminals."
            )
        source = load_offline_transition_source(manifest)
        state = context.model_spec.observation.fields.get("state")
        if state is None or set(source.observations) != {"state"} or tuple(source.observations["state"].shape[1:]) != state.shape:
            raise ValueError("Robomimic offline observations differ from ModelSpec.")
        if source.actions.shape[1] != context.model_spec.action_dim:
            raise ValueError("Robomimic offline actions differ from ModelSpec.")
        if self.options.training_transition_semantics == "sac_flow_sparse":
            return _sac_flow_sparse_source(source)
        if self.options.training_transition_semantics == "sac_flow_source_parity":
            return _sac_flow_source_parity_source(source)
        return source

    @property
    def success_spec(self) -> SuccessSpec:
        """Return success extracted from Robomimic ``is_success['task']``."""

        return ROBOMIMIC_SUCCESS_SPEC

    def build_evaluator(
        self,
        *,
        context: EvaluatorBuildContext,
        options: Mapping[str, object],
    ) -> BaseEvaluator:
        """Build a task evaluator with the requested episode execution scope.

        Args:
            context: Output, device, horizon, and observation/action shape contracts.
            options: Evaluation settings; ``episode_batch_size`` counts environments
                per wave; policies execute their existing valid action chunks.

        Returns:
            The low-dimensional task evaluator with validated rollout settings.
        """

        factory = self.build_environment_factory(
            context=EnvironmentBuildContext(model_spec=context.model_spec)
        )
        from dp_modified.tasks.base import validate_evaluation_options
        validate_evaluation_options(options, allowed={"protocol", "episodes", "max_steps",
            "start_seed", "n_vis", "fps", "policy_seed", "episode_batch_size", "stop_on_success"}, protocols={"episodes"})
        episode_batch_size = config_int(options.get("episode_batch_size", 1), name="eval.episode_batch_size")
        stop_on_success = options.get("stop_on_success", False)
        if not isinstance(stop_on_success, bool):
            raise ValueError("eval.stop_on_success must be bool.")
        evaluator_options = RobomimicLowdimEvaluatorOptions(
            episodes=config_int(options.get("episodes", 1), name="eval.episodes"),
            max_steps=config_int(options.get("max_steps", self.options.max_episode_steps), name="eval.max_steps"),
            start_seed=config_int(options.get("start_seed", 100000), name="eval.start_seed"),
            n_vis=config_int(options.get("n_vis", 0), name="eval.n_vis"),
            fps=config_int(options.get("fps", 20), name="eval.fps"),
            policy_seed=(
                None
                if options.get("policy_seed") is None
                else config_int(options["policy_seed"], name="eval.policy_seed")
            ),
            episode_batch_size=episode_batch_size,
            stop_on_success=stop_on_success,
        )
        return RobomimicLowdimEvaluator(
            evaluator_options,
            diagnostic_options=context.diagnostics,
            diagnostic_thresholds=self.options.diagnostic_thresholds,
            environment_factory=factory,
            output_dir=context.output_dir,
            device=context.device,
            observation_steps=context.horizon.obs_steps,
            action_steps=context.horizon.action_steps,
            observation_dim=context.model_spec.observation.fields["state"].shape[0],
            action_dim=context.model_spec.action_dim,
        )


def _sac_flow_sparse_source(source: OfflineTransitionSource) -> OfflineTransitionSource:
    """Build a read-only episode-safe ``-1/0`` transition view.

    Args:
        source: Native Robomimic one-step transitions. Rewards are float32
            ``(N,)``; boolean terminated/truncated ``(N,)`` delimit episodes.

    Returns:
        A new :class:`OfflineTransitionSource` whose arrays are detached from
        the source. Each episode stops at its first native reward ``1``;
        rewards become ``-1/0`` and masks distinguish success termination
        from a non-success dataset boundary. Provenance includes a versioned
        transform fingerprint.

    Raises:
        ValueError: If rewards/markers are not binary, episode boundaries are
            incomplete, or the transform would produce an empty view.
    """

    rewards = np.asarray(source.rewards)
    terminals = np.asarray(source.terminated)
    if not np.all(np.isin(rewards, np.asarray([0.0, 1.0], dtype=np.float32))):
        raise ValueError("sac_flow_sparse offline rewards must be exactly in {0,1}.")
    if terminals.dtype != np.bool_:
        raise ValueError("sac_flow_sparse offline terminal markers must be boolean.")
    boundaries = np.flatnonzero(np.logical_or(terminals, source.truncated))
    if boundaries.size == 0 or int(boundaries[-1]) != len(source) - 1:
        raise ValueError("sac_flow_sparse source must end every episode including the final row.")

    retained: list[int] = []
    derived_masks: list[float] = []
    derived_terminals: list[bool] = []
    derived_truncated: list[bool] = []
    episode_start = 0
    for raw_end in boundaries.tolist():
        if raw_end < episode_start:
            raise ValueError("sac_flow_sparse source contains an empty episode.")
        positives = np.flatnonzero(rewards[episode_start : raw_end + 1] == 1.0)
        success_end = None if positives.size == 0 else episode_start + int(positives[0])
        retained_end = raw_end if success_end is None else success_end
        for index in range(episode_start, retained_end + 1):
            retained.append(index)
            is_boundary = index == retained_end
            is_success = success_end is not None and index == success_end
            derived_masks.append(0.0 if is_success else 1.0)
            derived_terminals.append(is_success)
            derived_truncated.append(is_boundary and not is_success)
        episode_start = raw_end + 1
    if not retained:
        raise ValueError("sac_flow_sparse source transform produced no transitions.")

    indices = np.asarray(retained, dtype=np.int64)
    arrays: dict[str, NumpyArray] = {
        "observations": np.asarray(source.observations["state"][indices], dtype=np.float32).copy(),
        "actions": np.asarray(source.actions[indices], dtype=np.float32).copy(),
        "rewards": np.asarray(rewards[indices] - 1.0, dtype=np.float32),
        "bootstrap_masks": np.asarray(derived_masks, dtype=np.float32),
        "terminated": np.asarray(derived_terminals, dtype=bool),
        "truncated": np.asarray(derived_truncated, dtype=bool),
        "episode_ids": np.asarray(source.episode_ids[indices], dtype=np.int64),
        "steps_in_episode": np.asarray(source.steps_in_episode[indices], dtype=np.int64),
        "next_observations": np.asarray(source.next_observations["state"][indices], dtype=np.float32).copy(),
    }
    source_manifest_sha256 = _manifest_digest(source)
    transform_contract = {
        "version": SAC_FLOW_SPARSE_TRANSFORM_VERSION,
        "source_manifest_sha256": source_manifest_sha256,
        "reward": "native_0_to_-1_native_1_to_0",
        "termination": "first_native_success",
        "non_success_boundary": "truncated_bootstrap",
    }
    transform_fingerprint = hashlib.sha256(
        json.dumps(transform_contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    metadata = dict(source.manifest.metadata)
    metadata.update(
        {
            "sequence_semantics": "episode_safe",
            "training_transition_semantics": "sac_flow_sparse",
            "transition_transform_version": SAC_FLOW_SPARSE_TRANSFORM_VERSION,
            "transition_transform_sha256": transform_fingerprint,
            "source_manifest_sha256": source_manifest_sha256,
            "derived_content_sha256": {
                name: _array_digest(value) for name, value in arrays.items()
            },
        }
    )
    manifest = replace(
        source.manifest,
        count=len(retained),
        shapes={
            "observations.state": tuple(arrays["observations"].shape),
            "next_observations.state": tuple(arrays["next_observations"].shape),
            **{name: tuple(value.shape) for name, value in arrays.items() if name not in {"observations", "next_observations"}},
        },
        dtypes={
            "observations.state": str(arrays["observations"].dtype),
            "next_observations.state": str(arrays["next_observations"].dtype),
            **{name: str(value.dtype) for name, value in arrays.items() if name not in {"observations", "next_observations"}},
        },
        fields={name: name + ".npy" for name in ("actions", "rewards", "bootstrap_masks", "terminated", "truncated", "episode_ids", "steps_in_episode")},
        observation_fields={"state": "observations.npy"},
        next_observation_fields={"state": "next_observations.npy"},
        relabel_tool=SAC_FLOW_SPARSE_TRANSFORM_VERSION,
        metadata=metadata,
    )
    return OfflineTransitionSource(
        observations={"state": arrays["observations"]},
        actions=arrays["actions"],
        rewards=arrays["rewards"],
        bootstrap_masks=arrays["bootstrap_masks"],
        terminated=arrays["terminated"],
        truncated=arrays["truncated"],
        next_observations={"state": arrays["next_observations"]},
        episode_ids=arrays["episode_ids"],
        steps_in_episode=arrays["steps_in_episode"],
        manifest=manifest,
        manifest_path=None,
    )


def _sac_flow_source_parity_source(source: OfflineTransitionSource) -> OfflineTransitionSource:
    """Map native rewards to ``-1/0`` without dropping or relabeling rows.

    Args:
        source: Episode-safe native HDF5 rows whose rewards are exactly
            ``{0,1}``; terminals, masks, coordinates, and successor states are
            already source-derived by the preparation step.

    Returns:
        Detached read-only transitions with identical length, coordinates,
        terminals, masks, and observations; only rewards become ``-1/0``.

    Raises:
        ValueError: If native rewards are not exactly binary.
    """

    rewards = np.asarray(source.rewards)
    if not np.all(np.isin(rewards, np.asarray([0.0, 1.0], dtype=np.float32))):
        raise ValueError("sac_flow_source_parity offline rewards must be exactly in {0,1}.")
    arrays: dict[str, NumpyArray] = {
        "observations": np.asarray(source.observations["state"], dtype=np.float32).copy(),
        "actions": np.asarray(source.actions, dtype=np.float32).copy(),
        "rewards": np.asarray(rewards - 1.0, dtype=np.float32),
        "bootstrap_masks": np.asarray(source.bootstrap_masks, dtype=np.float32).copy(),
        "terminated": np.asarray(source.terminated, dtype=bool).copy(),
        "truncated": np.asarray(source.truncated, dtype=bool).copy(),
        "episode_ids": np.asarray(source.episode_ids, dtype=np.int64).copy(),
        "steps_in_episode": np.asarray(source.steps_in_episode, dtype=np.int64).copy(),
        "next_observations": np.asarray(
            source.next_observations["state"], dtype=np.float32
        ).copy(),
    }
    source_manifest_sha256 = _manifest_digest(source)
    transform_contract = {
        "version": SAC_FLOW_SOURCE_PARITY_TRANSFORM_VERSION,
        "source_manifest_sha256": source_manifest_sha256,
        "reward": "native_0_to_-1_native_1_to_0",
        "termination": "preserve_source_dones",
        "bootstrap_masks": "preserve_source_one_minus_dones",
    }
    transform_fingerprint = hashlib.sha256(
        json.dumps(transform_contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    metadata = dict(source.manifest.metadata)
    metadata.update(
        {
            "sequence_semantics": "episode_safe",
            "source_boundary_semantics": "preserve_source_dones",
            "training_transition_semantics": "sac_flow_source_parity",
            "transition_transform_version": SAC_FLOW_SOURCE_PARITY_TRANSFORM_VERSION,
            "transition_transform_sha256": transform_fingerprint,
            "source_manifest_sha256": source_manifest_sha256,
            "derived_content_sha256": {
                name: _array_digest(value) for name, value in arrays.items()
            },
        }
    )
    manifest = replace(
        source.manifest,
        relabel_tool=SAC_FLOW_SOURCE_PARITY_TRANSFORM_VERSION,
        metadata=metadata,
    )
    return OfflineTransitionSource(
        observations={"state": arrays["observations"]},
        actions=arrays["actions"],
        rewards=arrays["rewards"],
        bootstrap_masks=arrays["bootstrap_masks"],
        terminated=arrays["terminated"],
        truncated=arrays["truncated"],
        next_observations={"state": arrays["next_observations"]},
        episode_ids=arrays["episode_ids"],
        steps_in_episode=arrays["steps_in_episode"],
        manifest=manifest,
        manifest_path=None,
    )


def _array_digest(value: NumpyArray) -> str:
    """Hash one contiguous array including dtype and complete shape."""

    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _manifest_digest(source: OfflineTransitionSource) -> str:
    """Hash the exact source manifest file or its canonical mapping."""

    if source.manifest_path is not None:
        digest = hashlib.sha256()
        with source.manifest_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    return hashlib.sha256(
        json.dumps(
            source.manifest.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _required_path(value: object, name: str) -> Path:
    """Resolve a required task path and ensure it is a regular file."""

    path = Path(str(value)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Robomimic lowdim {name} does not exist: {path}")
    return path


def _inspect_hdf5(
    path: Path,
    low_dim_keys: tuple[str, ...],
    *,
    configured_task_name: str | None = None,
) -> tuple[int, int]:
    """Validate aligned HDF5 fields and infer state/controller widths.

    Args:
        path: Official HDF5 with ``data/demo_*/actions`` and ``obs`` groups.
        low_dim_keys: Ordered observation leaves, each shaped ``(N,...)``.
        configured_task_name: Optional public task name checked against env_args.

    Returns:
        ``(D, Da)`` for concatenated state and controller actions. Every demo
        must have the same positive ``Da`` and observation shapes.
    """

    shapes: dict[str, tuple[int, ...]] = {}
    action_dim: int | None = None
    with h5py.File(path, "r") as dataset:
        if "data" not in dataset or not dataset["data"].keys():
            raise ValueError("Robomimic HDF5 must contain non-empty data/demo_* groups.")
        if configured_task_name is not None:
            raw_env_args = dataset["data"].attrs.get("env_args")
            if not isinstance(raw_env_args, str):
                raise ValueError("Robomimic HDF5 data group is missing string env_args metadata.")
            try:
                env_args = json.loads(raw_env_args)
            except json.JSONDecodeError as error:
                raise ValueError("Robomimic HDF5 env_args metadata is not valid JSON.") from error
            env_name = env_args.get("env_name") if isinstance(env_args, Mapping) else None
            if not isinstance(env_name, str):
                raise ValueError("Robomimic HDF5 env_args is missing string env_name.")
            if _canonical_robomimic_task(configured_task_name) != _canonical_robomimic_task(env_name):
                raise ValueError(
                    "Robomimic configured task_name disagrees with HDF5 env_name: "
                    f"{configured_task_name!r} != {env_name!r}."
                )
        for demo_name in dataset["data"].keys():
            demo = dataset[f"data/{demo_name}"]
            if "actions" not in demo or len(demo["actions"].shape) != 2 or demo["actions"].shape[1] <= 0:
                raise ValueError(f"Robomimic HDF5 demo {demo_name!r} actions must have shape (N,Da), Da>0.")
            width = int(demo["actions"].shape[1])
            if action_dim is not None and width != action_dim:
                raise ValueError("Robomimic HDF5 action width differs across demos.")
            action_dim = width
            length = int(demo["actions"].shape[0])
            for key in low_dim_keys:
                field_path = f"obs/{key}"
                if field_path not in demo:
                    raise ValueError(f"Robomimic HDF5 demo {demo_name!r} is missing {field_path!r}.")
                field = demo[field_path]
                if int(field.shape[0]) != length or len(field.shape) < 2:
                    raise ValueError(f"Robomimic HDF5 field {key!r} is not transition-aligned.")
                shape = tuple(int(value) for value in field.shape[1:])
                if key in shapes and shapes[key] != shape:
                    raise ValueError(f"Robomimic HDF5 field {key!r} shape differs across demos.")
                shapes[key] = shape
    assert action_dim is not None
    return sum(int(np.prod(shapes[key])) for key in low_dim_keys), action_dim


def _hdf5_normalizer(source: RobomimicHdf5SourceOptions, model_spec: ModelSpec) -> Normalizer:
    """Stream train demonstration min/max statistics into one state normalizer."""

    expected_dim = model_spec.observation.fields["state"].shape[0]
    minimum = np.full(expected_dim, np.inf, dtype=np.float64)
    maximum = np.full(expected_dim, -np.inf, dtype=np.float64)
    with h5py.File(source.dataset_path, "r") as dataset:
        names = sorted(dataset["data"].keys(), key=_demo_sort_key)
        rng = np.random.default_rng(source.split_seed)
        shuffled = np.asarray(names, dtype=object)
        rng.shuffle(shuffled)
        val_count = max(1, int(round(len(names) * source.val_ratio)))
        if val_count >= len(names):
            val_count = len(names) - 1
        train_names = [str(value) for value in shuffled[val_count:].tolist()]
        for demo_name in train_names:
            demo = dataset[f"data/{demo_name}"]
            values = [
                np.asarray(demo[f"obs/{key}"], dtype=np.float32).reshape(len(demo["actions"]), -1)
                for key in source.low_dim_keys
            ]
            state = np.concatenate(values, axis=-1)
            if state.shape[1] != expected_dim or not np.isfinite(state).all():
                raise ValueError("Robomimic HDF5 normalizer encountered invalid state data.")
            minimum = np.minimum(minimum, state.min(axis=0))
            maximum = np.maximum(maximum, state.max(axis=0))
    width = np.maximum(maximum - minimum, 1.0e-6)
    scale = torch.from_numpy((2.0 / width).astype(np.float32))
    offset = torch.from_numpy((-1.0 - minimum * (2.0 / width)).astype(np.float32))
    return Normalizer(
        obs_stats={
            "state": TensorStats(
                mean=torch.from_numpy(((minimum + maximum) / 2.0).astype(np.float32)),
                std=torch.from_numpy((width / 2.0).astype(np.float32)),
                scale=scale,
                offset=offset,
            )
        }
    )


def _demo_sort_key(name: str) -> tuple[int, str]:
    """Sort conventional Robomimic demo names numerically."""

    match = re.fullmatch(r"demo_(\d+)", name)
    return (int(match.group(1)), name) if match is not None else (2**63 - 1, name)


def _canonical_robomimic_task(name: str) -> str:
    """Map public short task labels and Robosuite environment names together."""

    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    aliases = {
        "lift": "lift",
        "can": "can",
        "pickplacecan": "can",
        "square": "square",
        "nutassemblysquare": "square",
        "transport": "transport",
        "twoarmtransport": "transport",
    }
    return aliases.get(compact, compact)
