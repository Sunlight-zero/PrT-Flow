"""Dataset- and environment-driven OGBench low-dimensional task adapter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from gymnasium.spaces import Box, Dict as DictSpace
from torch.utils.data import Dataset

from dp_modified.core.horizon import Horizon
from dp_modified.data.assets import DatasetAssetManifest, describe_asset
from dp_modified.core.config_values import config_float, config_int
from dp_modified.core.specs import ModelSpec, ObservationField, ObservationSpec
from dp_modified.core.types import BatchDict
from dp_modified.data.normalizer import Normalizer
from dp_modified.data.ogbench_dataset import (
    OGBenchDataSpec,
    OGBenchSequenceDataset,
    OGBenchSequenceDatasetConfig,
    load_ogbench_arrays,
)
from dp_modified.data.offline_transitions import OfflineTransitionSource, load_offline_transition_source
from dp_modified.envs.base import EnvironmentFactory, EnvironmentMode, SuccessSpec
from dp_modified.envs.ogbench_factory import OGBENCH_SUCCESS_SPEC, OGBenchEnvironmentFactory
from dp_modified.eval.base import BaseEvaluator
from dp_modified.eval.ogbench_evaluator import OGBenchEvaluator, OGBenchEvaluatorOptions
from dp_modified.tasks.base import BaseTask, DatasetLimits, EvaluatorBuildContext
from dp_modified.tasks.base import validate_evaluation_options
from dp_modified.tasks.capabilities import (
    EnvironmentBuildContext,
    EnvironmentProvider,
    EvaluationModelSpecProvider,
    OfflineTransitionBuildContext,
    OfflineTransitionProvider,
    PolicyNormalizerProvider,
    SuccessProvider,
)


@dataclass(frozen=True)
class OGBenchLowdimTaskOptions:
    """Validated paths and semantics for one OGBench low-dimensional task.

    ``train_dataset_path`` and ``val_dataset_path`` point to the official
    train/validation files for one dataset. ``environment_name`` is passed
    directly to Gymnasium; the evaluator does not infer another environment
    from the dataset filename. Both dataset paths may be absent for online RL;
    dimensions then come from the environment. IL requires both paths.
    """

    train_dataset_path: Path | None
    val_dataset_path: Path | None
    environment_name: str
    observation_key: str = "state"
    action_clip_epsilon: float = 1.0e-5
    pad_before: int = 0
    pad_after: int = 0
    rl_transition_manifest: Path | None = None
    reward_discount: float = 0.99
    bootstrap_on_truncation: bool = True


class OGBenchLowdimTask(
    BaseTask[OGBenchLowdimTaskOptions],
    EnvironmentProvider,
    EvaluationModelSpecProvider,
    OfflineTransitionProvider,
    PolicyNormalizerProvider,
    SuccessProvider,
):
    """Build OGBench datasets, identity normalization, and evaluation."""

    def dataset_asset_manifest(self) -> DatasetAssetManifest:
        """Return fixed train/validation and optional prepared source identities.

        Args:
            None; reads the explicitly declared source files.
        Returns:
            Version1 finite NPZ/prepared-manifest asset list.
        """
        assets = [describe_asset(role, path) for role, path in (
            ("train_dataset", self.options.train_dataset_path),
            ("validation_dataset", self.options.val_dataset_path),
        ) if path is not None]
        if self.options.rl_transition_manifest is not None:
            assets.append(describe_asset("offline_transition_manifest", self.options.rl_transition_manifest))
        return DatasetAssetManifest(1, tuple(assets))

    def validate_options(self, options: Mapping[str, object]) -> OGBenchLowdimTaskOptions:
        """Convert raw YAML options into a validated immutable task object.

        Args:
            options: Explicit environment name, optional train/validation NPZ
                paths, and optional prepared RL transition manifest.

        Returns:
            Parsed ``OGBenchLowdimTaskOptions``.

        Raises:
            ValueError: If a required option or range is invalid.
        """

        required = ("environment_name",)
        missing = [key for key in required if key not in options]
        if missing:
            raise ValueError(f"OGBench task.options is missing required keys: {missing}")
        observation_key = str(options.get("observation_key", "state"))
        epsilon = config_float(options.get("action_clip_epsilon", 1.0e-5))
        pad_before = config_int(options.get("pad_before", 0))
        pad_after = config_int(options.get("pad_after", 0))
        manifest_value = options.get("rl_transition_manifest")
        reward_discount = config_float(options.get("reward_discount", 0.99))
        bootstrap_on_truncation = options.get("bootstrap_on_truncation", True)
        if not isinstance(bootstrap_on_truncation, bool):
            raise ValueError("bootstrap_on_truncation must be bool.")
        if not 0.0 < reward_discount <= 1.0:
            raise ValueError("reward_discount must be in (0,1].")
        rl_transition_manifest = None if manifest_value is None else Path(str(manifest_value))
        if observation_key != "state":
            raise ValueError(f"OGBench low-dimensional observation_key must be 'state', got {observation_key!r}.")
        if not 0.0 <= epsilon < 1.0:
            raise ValueError(f"action_clip_epsilon must be in [0, 1), got {epsilon}.")
        if pad_before < 0 or pad_after < 0:
            raise ValueError("pad_before and pad_after must be non-negative.")
        return OGBenchLowdimTaskOptions(
            train_dataset_path=None if options.get("train_dataset_path") is None else Path(str(options["train_dataset_path"])),
            val_dataset_path=None if options.get("val_dataset_path") is None else Path(str(options["val_dataset_path"])),
            environment_name=str(options["environment_name"]),
            observation_key=observation_key,
            action_clip_epsilon=epsilon,
            pad_before=pad_before,
            pad_after=pad_after,
            rl_transition_manifest=rl_transition_manifest,
            reward_discount=reward_discount,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )

    def build_model_spec(self) -> ModelSpec:
        """Infer environment dimensions and validate any supplied dataset paths.

        Args:
            None; validates configured train/validation arrays and environment.
        Returns:
            A low-dimensional ``ModelSpec`` whose state/action widths are
            shared by supplied train/validation data and the selected env.
        """

        expected: tuple[int, int] | None = None
        for path in (self.options.train_dataset_path, self.options.val_dataset_path):
            if path is None:
                continue
            observations, actions, _ = load_ogbench_arrays(str(path.resolve()))
            if observations.shape[1] <= 0 or actions.shape[1] <= 0:
                raise ValueError(f"OGBench feature widths must be positive; {path} has {observations.shape} and {actions.shape}.")
            if not np.all(np.isfinite(observations)) or not np.all(np.isfinite(actions)):
                raise ValueError(f"OGBench observations/actions must be finite: {path}.")
            shape = (int(observations.shape[1]), int(actions.shape[1]))
            if expected is None:
                expected = shape
            elif shape != expected:
                raise ValueError(f"Train/validation OGBench shapes disagree: {expected} versus {shape}.")
        return self._environment_model_spec(expected=expected, mode="train")

    def build_evaluation_model_spec(self) -> ModelSpec:
        """Infer deployment dimensions from the selected environment alone.

        Args:
            None; creates and closes one environment without loading NPZ arrays
            or transition manifests saved in a training configuration.
        Returns:
            ModelSpec with float32 low-dimensional ``state`` observations
            ``(B,T,Do)`` and action trajectories ``(B,Tp,Da)``. The checkpoint's
            module/normalizer shapes are still checked by strict state loading.
        """
        return self._environment_model_spec(expected=None, mode="eval")

    def _environment_model_spec(
        self, *, expected: tuple[int, int] | None, mode: EnvironmentMode,
    ) -> ModelSpec:
        """Validate selected environment spaces and release the shape probe.

        Args:
            expected: Optional dataset observation/action widths for training.
            mode: Explicit training or evaluation environment construction mode.
        Returns:
            ModelSpec containing one low-dimensional state field and action width.
        """
        factory = OGBenchEnvironmentFactory(self.options.environment_name)
        env = factory.make(mode=mode)
        try:
            observation_space = env.observation_space
            if isinstance(observation_space, DictSpace):
                if self.options.observation_key not in observation_space.spaces:
                    raise ValueError(
                        f"OGBench observation space is missing {self.options.observation_key!r}."
                    )
                observation_space = observation_space[self.options.observation_key]
            action_space = env.action_space
            if expected is None:
                if not isinstance(observation_space, Box) or len(observation_space.shape) != 1 or not isinstance(action_space, Box) or len(action_space.shape) != 1:
                    raise ValueError("OGBench model spec requires flat Box spaces.")
                expected = (observation_space.shape[0], action_space.shape[0])
            observation_dim, action_dim = expected
            if not isinstance(observation_space, Box) or observation_space.shape != (observation_dim,):
                raise ValueError("OGBench observation shape does not match the dataset contract.")
            if not isinstance(action_space, Box) or action_space.shape != (action_dim,):
                raise ValueError(
                    "OGBench environment action space does not match dataset: "
                    f"{getattr(action_space, 'shape', None)} != {(action_dim,)}."
                )
            if not np.all(np.isfinite(action_space.low)) or not np.all(np.isfinite(action_space.high)):
                raise ValueError("OGBench environment action bounds must be finite.")
        finally:
            env.close()
        return ModelSpec(
            observation=ObservationSpec(
                fields={
                    self.options.observation_key: ObservationField(shape=(observation_dim,), modality="low_dim"),
                }
            ),
            action_dim=action_dim,
        )

    def build_datasets(
        self,
        *,
        horizon: Horizon,
        limits: DatasetLimits,
    ) -> tuple[Dataset[BatchDict], Dataset[BatchDict]]:
        """Build official train and validation sequence datasets.

        Args:
            horizon: Shared policy horizon; OGBench uses ``obs_steps=1`` and
                ``pred_steps=5`` in the canonical configurations.
            limits: Trainer-derived sample limits. The train limit is applied
                during compact index construction; validation remains an
                official split and is bounded at dataloader time.

        Returns:
            ``(train_dataset, validation_dataset)`` whose samples follow the
            top-level ``BatchDict`` contract without RL fields.
        """

        if self.options.train_dataset_path is None or self.options.val_dataset_path is None:
            raise ValueError("OGBench IL requires both train_dataset_path and val_dataset_path.")
        spec = OGBenchDataSpec(
            observation_key=self.options.observation_key,
            action_clip_epsilon=self.options.action_clip_epsilon,
        )
        train_config = OGBenchSequenceDatasetConfig(
            horizon=horizon.pred_steps,
            obs_steps=horizon.obs_steps,
            max_samples=limits.max_train_samples,
            pad_before=self.options.pad_before,
            pad_after=self.options.pad_after,
            val_ratio=0.0,
            split="train",
        )
        val_config = OGBenchSequenceDatasetConfig(
            horizon=horizon.pred_steps,
            obs_steps=horizon.obs_steps,
            max_samples=limits.max_val_samples,
            pad_before=self.options.pad_before,
            pad_after=self.options.pad_after,
            val_ratio=0.0,
            split="val",
        )
        return (
            OGBenchSequenceDataset(self.options.train_dataset_path, train_config, spec),
            OGBenchSequenceDataset(self.options.val_dataset_path, val_config, spec),
        )

    def build_normalizer(
        self,
        *,
        train_dataset: Dataset[BatchDict],
        model_spec: ModelSpec,
    ) -> Normalizer:
        """Return identity normalization for raw OGBench state/action values."""

        del train_dataset, model_spec
        return Normalizer()

    def build_policy_normalizer(self, *, model_spec: ModelSpec) -> Normalizer:
        """Return identity normalization for task-backed online RL."""

        del model_spec
        return Normalizer()

    def build_environment_factory(
        self,
        *,
        context: EnvironmentBuildContext,
    ) -> EnvironmentFactory:
        """Build the shared raw OGBench environment factory.

        Args:
            context: Model contract used to guard the supported low-dimensional
                observation/action dimensions.

        Returns:
            A fresh-environment factory owning OGBench registration and the
            explicit environment name.

        Raises:
            ValueError: If the capability is requested with an incompatible
                model specification.
        """

        # Environment construction validates spaces only. Dataset validation
        # belongs to build_model_spec/build_datasets, and must not be pulled
        # into standalone evaluation through this shared environment seam.
        expected = self.build_evaluation_model_spec()
        if context.model_spec.action_dim != expected.action_dim:
            raise ValueError("OGBench environment capability action_dim differs from task ModelSpec.")
        state = context.model_spec.observation.fields.get(self.options.observation_key)
        expected_state = expected.observation.fields[self.options.observation_key]
        if state is None or state.shape != expected_state.shape:
            raise ValueError("OGBench environment capability state shape differs from task ModelSpec.")
        return OGBenchEnvironmentFactory(self.options.environment_name, reward_discount=self.options.reward_discount, bootstrap_on_truncation=self.options.bootstrap_on_truncation)

    def build_offline_transition_source(
        self,
        *,
        context: OfflineTransitionBuildContext,
    ) -> OfflineTransitionSource | None:
        """Open prepared transitions when a manifest is configured.

        Args:
            context: Observation fields/dimensions and action width to validate.

        Returns:
            Read-only float32 primitive source matching the environment, or
            None when online RL was configured without offline transitions.
        """

        manifest = self.options.rl_transition_manifest
        if manifest is None:
            return None
        source = load_offline_transition_source(manifest)
        state = context.model_spec.observation.fields.get(self.options.observation_key)
        if state is None or set(source.observations) != {self.options.observation_key} or tuple(source.observations[self.options.observation_key].shape[1:]) != tuple(state.shape):
            raise ValueError("prepared OGBench transition observations do not match the task model spec.")
        if context.model_spec.action_dim != source.actions.shape[1]:
            raise ValueError("prepared OGBench transition actions do not match the task model spec.")
        if source.manifest.environment != self.options.environment_name:
            raise ValueError(
                "prepared OGBench transition environment does not match task environment: "
                f"{source.manifest.environment!r} != {self.options.environment_name!r}."
            )
        return source

    @property
    def success_spec(self) -> SuccessSpec:
        """Return OGBench's explicit ``info['success']`` semantics."""

        return OGBENCH_SUCCESS_SPEC

    def build_evaluator(
        self,
        *,
        context: EvaluatorBuildContext,
        options: Mapping[str, object],
    ) -> BaseEvaluator:
        """Build the explicit low-dimensional Gymnasium rollout evaluator.

        Args:
            context: Shared output/device/horizon/model resources.
            options: Evaluation mapping. It becomes scalar options such as
                ``max_steps``, ``n_episodes`` and ``n_vis``; the environment
                name remains task-owned.

        Returns:
            An ``OGBenchEvaluator`` producing scalar reward/success metrics.
        """

        validate_evaluation_options(options, allowed={"protocol", "max_steps", "episodes", "n_vis", "start_seed", "fps", "policy_seed", "sampling_protocol"},
            protocols={"episodes"})
        sampling_protocol = options.get("sampling_protocol", "fixed_panel")
        if sampling_protocol not in ("fixed_panel", "source_stream"):
            raise ValueError("sampling_protocol must be fixed_panel or source_stream.")
        environment_factory = self.build_environment_factory(
            context=EnvironmentBuildContext(model_spec=context.model_spec)
        )
        return OGBenchEvaluator(
            diagnostic_options=context.diagnostics,
            options=OGBenchEvaluatorOptions(
                max_steps=config_int(options.get("max_steps", 1000)),
                n_episodes=config_int(options.get("episodes", 50)),
                n_vis=config_int(options.get("n_vis", 0)),
                start_seed=config_int(options.get("start_seed", 0)),
                fps=config_int(options.get("fps", 20)),
                policy_seed=(
                    None if options.get("policy_seed") is None else config_int(options["policy_seed"])
                ),
                observation_key=self.options.observation_key,
                sampling_protocol="source_stream" if sampling_protocol == "source_stream" else "fixed_panel",
            ),
            output_dir=context.output_dir,
            device=context.device,
            env_factory=environment_factory,
            state_shape=context.model_spec.observation.fields[self.options.observation_key].shape,
            action_dim=context.model_spec.action_dim,
        )
