"""Registry-driven RL composition root."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping, Protocol, cast, runtime_checkable

import torch

from dp_modified.core.specs import ModelSpec, ObservationField, ObservationSpec
from dp_modified.core.horizon import Horizon
from dp_modified.data.normalizer import Normalizer
from dp_modified.envs.base import EnvironmentFactory
from dp_modified.eval.base import EvaluationRunner
from dp_modified.eval.rl_evaluator import RLEvaluator
from dp_modified.policy.protocols import EvaluationPolicy, RolloutSpecifiedPolicy
from dp_modified.rl.algorithms.reference_sac.builder import ReferenceSACBuilder
from dp_modified.rl.algorithms.sac_flow.builder import SACFlowBuilder
from dp_modified.data.offline_transitions import OfflineTransitionSource
from dp_modified.rl.contracts.action import BoundedActionSpec
from dp_modified.rl.contracts.algorithm import RLAlgorithm
from dp_modified.rl.contracts.collection import Collector
from dp_modified.rl.integrations.torchrl.environment import (
    DeterministicContinuousFactory,
    GymEnvironmentFactory,
    make_torchrl_environment,
)
from dp_modified.rl.runtime.options import CollectorOptions, RLRunOptions, parse_rl_options
from dp_modified.rl.runtime.policy_initialization import PolicyInitializationOptions
from dp_modified.experiment.factory import parse_and_validate_policy_components
from dp_modified.experiment.policy_config import PolicyBuildConfig, parse_policy_build_config, parse_action_horizon
from dp_modified.experiment.evaluation_execution import EvaluationExecution, validate_evaluation_execution
from dp_modified.tasks.capabilities import (
    EnvironmentBuildContext,
    EnvironmentProvider,
    EvaluationModelSpecProvider,
    OfflineTransitionBuildContext,
    OfflineTransitionProvider,
    PolicyNormalizerProvider,
    SuccessProvider,
)
from dp_modified.tasks.base import EvaluatorBuildContext
from dp_modified.tasks.registry import TASK_FACTORIES, build_task


class RLAlgorithmBuilder(Protocol):
    """Registry builder seam for training and actor-only evaluation."""

    artifactless_eval_supported: bool

    def parse_options(self, config: Mapping[str, object]) -> object:
        """Parse algorithm-private options.

        Args:
            config: Opaque mapping below ``algorithm.options``.

        Returns:
            Builder-owned validated options object.
        """

        ...

    def build_training(self, context: "RLBuildContext") -> "RLTrainingComponents":
        """Build one algorithm through the shared composition context.

        Args:
            context: Method-neutral model, action, device, and run resources.

        Returns:
            Algorithm implementing the shared training lifecycle.
        """

        ...

    def build_evaluation_policy(self, context: "RLEvaluationBuildContext") -> EvaluationPolicy:
        """Build only an actor/evaluation policy from actor checkpoint state."""

        ...


@runtime_checkable
class RLPreEnvironmentValidator(Protocol):
    """Optional method-owned validation that must precede task construction."""

    def validate_pre_environment(
        self,
        *,
        algorithm_options: Mapping[str, object],
        collector_options: CollectorOptions,
    ) -> None:
        """Validate composition without constructing modules or consuming RNG."""

        ...

@dataclass(frozen=True)
class RLBuildContext:
    """Neutral context supplied to an algorithm training builder."""

    algorithm_options: Mapping[str, object]
    run_dir: Path
    device: torch.device
    model_spec: ModelSpec
    action_spec: BoundedActionSpec
    environment_factory: EnvironmentFactory
    collector_options: CollectorOptions
    offline_transition_source: OfflineTransitionSource | None
    online_total_frames: int
    seed: int
    normalizer: Normalizer
    policy_config: PolicyBuildConfig | None
    policy_initialization: PolicyInitializationOptions | None
    resume_from: Path | None
    action_horizon: Horizon = Horizon(1, 1, 1, 0, "future")


@dataclass(frozen=True)
class RLEvaluationBuildContext:
    """Neutral context supplied to an actor-only evaluation builder."""

    algorithm_options: Mapping[str, object]
    policy_state: Mapping[str, object]
    device: torch.device
    model_spec: ModelSpec
    action_spec: BoundedActionSpec
    normalizer: Normalizer
    policy_config: PolicyBuildConfig | None
    execution: EvaluationExecution = "saved"
    action_horizon: Horizon = Horizon(1, 1, 1, 0, "future")


@dataclass(frozen=True)
class RLTrainingComponents:
    """Method-owned algorithm and its matching environment collector."""

    algorithm: RLAlgorithm
    collector: Collector


@dataclass
class RLExperimentBundle:
    """Constructed components owned by one RL training run."""

    options: RLRunOptions
    environment_factory: EnvironmentFactory
    algorithm: RLAlgorithm
    collector: Collector
    evaluator: EvaluationRunner
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        """Idempotently close the collector owned by this composition bundle."""

        if self._closed:
            return
        try:
            self.collector.shutdown()
        finally:
            self._closed = True


ALGORITHM_REGISTRY: dict[str, RLAlgorithmBuilder] = {
    "reference_sac": ReferenceSACBuilder(),
    "sac_flow": SACFlowBuilder(),
}


def _environment_and_task(
    options: RLRunOptions, *, evaluation: bool = False,
) -> tuple[EnvironmentFactory, object | None]:
    """Build a raw environment through Gym or a registered task capability.

    Args:
        options: Parsed run options selecting one environment provider.
        evaluation: Use an optional task-owned deployment model spec without
            loading training data. Training retains its original data checks.

    Returns:
        A fresh-environment factory with explicit success semantics.

    Raises:
        TypeError: If a selected task lacks an environment or success
            capability.
    """

    if options.environment.type == "toy":
        return DeterministicContinuousFactory(
            state_dim=options.environment.state_dim,
            max_steps=options.environment.max_steps,
        ), None
    if options.environment.type == "gym":
        if options.environment.environment_id is None:
            raise ValueError("gym environment options are missing environment_id.")
        return GymEnvironmentFactory(options.environment.environment_id), None
    if options.environment.task_type is None or options.environment.task_options is None:
        raise ValueError("task environment options are incomplete.")
    task = build_task(options.environment.task_type, options.environment.task_options)
    if not isinstance(task, EnvironmentProvider):
        raise TypeError(f"task {options.environment.task_type!r} does not implement EnvironmentProvider.")
    if not isinstance(task, SuccessProvider):
        raise TypeError(f"task {options.environment.task_type!r} does not implement SuccessProvider.")
    model_spec = (task.build_evaluation_model_spec()
                  if evaluation and isinstance(task, EvaluationModelSpecProvider) else task.model_spec)
    factory = task.build_environment_factory(context=EnvironmentBuildContext(model_spec=model_spec))
    factory_success = getattr(factory, "success_spec", None)
    if factory_success != task.success_spec:
        raise ValueError(
            f"task {options.environment.task_type!r} returned an environment factory "
            "whose success_spec differs from the task-owned SuccessProvider contract."
        )
    return factory, task


def _environment_factory(options: RLRunOptions) -> EnvironmentFactory:
    """Build an environment factory while retaining task construction in one place."""

    return _environment_and_task(options)[0]


def _validate_evaluation_monitor(options: RLRunOptions, factory: EnvironmentFactory) -> None:
    """Reject success monitoring when the environment declares it undefined.

    Args:
        options: Parsed evaluation options containing the requested monitor.
        factory: Selected environment factory with explicit success semantics.

    Raises:
        ValueError: If ``eval/success_rate`` is selected for a task without a
            success definition.
    """

    success_spec = getattr(factory, "success_spec", None)
    if options.evaluation.monitor_key == "eval/success_rate" and (
        success_spec is None or not success_spec.defined
    ):
        raise ValueError(
            "evaluation.monitor_key='eval/success_rate' requires a task-owned, defined SuccessSpec."
        )


def _build_context(
    options: RLRunOptions,
    *,
    config: Mapping[str, object],
    run_dir: Path,
    resume_from: Path | None,
) -> tuple[EnvironmentFactory, object | None, RLBuildContext]:
    """Probe only environment specs and return a neutral builder context.

    Args:
        options: Parsed shared RL options.
        run_dir: Run root supplied to the algorithm builder.

    Returns:
        The reusable environment factory, task capability object, and neutral
        algorithm context.
    """

    factory, task = _environment_and_task(options)
    _validate_evaluation_monitor(options, factory)
    device = torch.device(options.collector.device)
    # Static model/action specs do not require training reward semantics.  An
    # evaluation-mode probe keeps method-owned initial policy gates ahead of
    # any train-environment construction.
    probe = make_torchrl_environment(factory, mode="eval", seed=options.seed)
    try:
        model_spec = _resolve_model_spec(task, _model_spec_from_environment(probe))
        action_spec = cast(BoundedActionSpec, probe.action_spec)
    finally:
        probe.close()
    offline_source: OfflineTransitionSource | None = None
    if isinstance(task, OfflineTransitionProvider):
        offline_source = task.build_offline_transition_source(
            context=OfflineTransitionBuildContext(model_spec=model_spec),
        )
    if task is None:
        normalizer = Normalizer()
    elif isinstance(task, PolicyNormalizerProvider):
        normalizer = task.build_policy_normalizer(model_spec=model_spec)
    else:
        raise TypeError(
            f"task {options.environment.task_type!r} does not implement PolicyNormalizerProvider."
        )
    policy_initialization = options.policy_init
    if resume_from is not None:
        policy_initialization = None
    policy_config = parse_policy_build_config(
        config,
        required=options.algorithm_type != "reference_sac",
    )
    return factory, task, RLBuildContext(
        algorithm_options=options.algorithm_options,
        run_dir=run_dir,
        device=device,
        model_spec=model_spec,
        action_spec=action_spec,
        environment_factory=factory,
        collector_options=options.collector,
        offline_transition_source=offline_source,
        online_total_frames=options.collector.budget.amount,
        seed=options.seed,
        normalizer=normalizer,
        policy_config=policy_config,
        action_horizon=parse_action_horizon(config),
        policy_initialization=policy_initialization,
        resume_from=resume_from,
    )


def _build_evaluator(
    options: RLRunOptions,
    *,
    factory: EnvironmentFactory,
    task: object | None,
    policy: EvaluationPolicy,
    model_spec: ModelSpec,
    run_dir: Path,
    device: torch.device,
) -> EvaluationRunner:
    """Build task-owned or generic evaluation from capabilities only.

    Args:
        options: Shared RL rollout settings.
        factory: Environment factory selected by the environment provider.
        task: Optional task adapter returned by ``_environment_and_task``.
        policy: Actor-only policy whose rollout contract supplies the horizon.
        model_spec: Environment observation/action contract.
        run_dir: Run root receiving task-owned videos.
        device: Device consumed by the evaluator's observation batches.

    Returns:
        A neutral evaluation runner. Task environments must provide their own
        evaluator; generic Gym/toy environments use the generic fallback.

    Raises:
        TypeError: If a task has no evaluator capability or the policy has no
            required temporal rollout capability.
        ValueError: If the task returns no usable evaluator.
    """

    if options.environment.type == "task":
        build_evaluator = getattr(task, "build_evaluator", None)
        if not callable(build_evaluator):
            raise TypeError(
                f"task {options.environment.task_type!r} must provide build_evaluator for task-backed RL evaluation."
            )
        if not isinstance(policy, RolloutSpecifiedPolicy):
            raise TypeError("task-backed RL evaluation requires policy.rollout_spec capability.")
        rollout_spec = policy.rollout_spec
        horizon = Horizon(
            obs_steps=rollout_spec.observation_steps,
            pred_steps=rollout_spec.prediction_steps,
            action_steps=rollout_spec.action_steps,
            latency_steps=rollout_spec.latency_steps,
            action_alignment=rollout_spec.action_alignment,
        )
        evaluator = build_evaluator(
            context=EvaluatorBuildContext(
                output_dir=run_dir,
                device=device,
                horizon=horizon,
                model_spec=model_spec,
                diagnostics=options.evaluation.diagnostics,
            ),
            options={
                "protocol": options.evaluation.protocol,
                **({"max_steps": options.evaluation.max_steps} if options.evaluation.max_steps is not None else {}),
                "episodes": options.evaluation.episodes,
                "n_vis": options.evaluation.n_vis,
                "start_seed": options.evaluation.start_seed,
                "fps": options.evaluation.fps,
                "policy_seed": options.evaluation.policy_seed,
                **options.evaluation.protocol_options,
            },
        )
        if evaluator is None:
            raise ValueError("task build_evaluator returned None for an enabled RL task evaluation.")
        if not isinstance(evaluator, EvaluationRunner):
            raise TypeError("task build_evaluator must return an EvaluationRunner-compatible object.")
        return evaluator
    if options.evaluation.max_steps is None:
        raise ValueError("generic RL evaluation requires explicit evaluation.max_steps.")
    if options.evaluation.protocol != "episodes" or options.evaluation.protocol_options:
        raise ValueError("generic RL evaluation supports only the episodes protocol and common scope options.")
    return RLEvaluator(
        factory,
        diagnostic_options=options.evaluation.diagnostics,
        episodes=options.evaluation.episodes,
        max_steps=options.evaluation.max_steps,
        start_seed=options.evaluation.start_seed,
        policy_seed=options.evaluation.policy_seed,
        device=device,
        output_dir=run_dir,
        n_vis=options.evaluation.n_vis,
        fps=options.evaluation.fps,
    )


def validate_rl_config(config: Mapping[str, object]) -> RLRunOptions:
    """Check runtime, algorithm and policy options without opening data or a simulator."""
    options = parse_rl_options(config, run_dir=Path("."))
    builder = ALGORITHM_REGISTRY.get(options.algorithm_type)
    if builder is None:
        raise ValueError(f"Unknown RL algorithm {options.algorithm_type!r}; registered={sorted(ALGORITHM_REGISTRY)}")
    if options.environment.type == "task" and options.environment.task_type not in TASK_FACTORIES:
        raise ValueError(f"Unknown task type {options.environment.task_type!r}; registered={sorted(TASK_FACTORIES)}")
    builder.parse_options(options.algorithm_options)
    policy_config = parse_policy_build_config(config, required=options.algorithm_type != "reference_sac")
    if policy_config is not None:
        parse_and_validate_policy_components(config, horizon=policy_config.horizon)
    return options


def build_rl_experiment(
    config: Mapping[str, object],
    *,
    run_dir: Path,
    resume_from: Path | None = None,
) -> RLExperimentBundle:
    """Build RL through the algorithm registry without method branches.

    Args:
        config: Fully resolved production RL configuration.
        run_dir: Run directory receiving checkpoints, metrics, and artifacts.

    Returns:
        Algorithm-neutral training, collection, and evaluation components.
    """

    options = parse_rl_options(config, run_dir=run_dir)
    builder = ALGORITHM_REGISTRY.get(options.algorithm_type)
    if builder is None:
        raise ValueError(f"Unknown RL algorithm {options.algorithm_type!r}; registered={sorted(ALGORITHM_REGISTRY)}")
    if resume_from is None:
        raw_resume = config.get("resume_from")
        if isinstance(raw_resume, str) and raw_resume:
            resume_from = Path(raw_resume)
    if isinstance(builder, RLPreEnvironmentValidator):
        builder.validate_pre_environment(
            algorithm_options=options.algorithm_options,
            collector_options=options.collector,
        )
    factory, task, context = _build_context(
        options,
        config=config,
        run_dir=run_dir,
        resume_from=resume_from,
    )
    components = builder.build_training(context)
    algorithm = components.algorithm
    collector = components.collector
    try:
        evaluator = _build_evaluator(
            options,
            factory=factory,
            task=task,
            policy=algorithm.evaluation_policy,
            model_spec=context.model_spec,
            run_dir=run_dir,
            device=torch.device(options.collector.device),
        )
    except BaseException:
        # The collector is spawned before task evaluator construction.  The
        # composition root owns the whole build transaction and must close it
        # even when evaluator construction fails before a bundle is returned.
        collector.shutdown()
        raise
    return RLExperimentBundle(options, factory, algorithm, collector, evaluator)


def build_rl_evaluation_components(
    config: Mapping[str, object],
    *,
    policy_state: Mapping[str, object],
    run_dir: Path,
    algorithm_type: str | None = None,
    allow_non_task_registered_artifact: bool = False,
    execution: EvaluationExecution = "saved",
) -> tuple[RLRunOptions, EvaluationPolicy, EvaluationRunner]:
    """Build a standalone RL actor/evaluator without critic or optimizer.

    Args:
        config: Resolved RL configuration containing algorithm-private options.
        policy_state: Actor-only checkpoint state.
        run_dir: Run root used for task evaluation artifacts.
        algorithm_type: Explicit checkpoint selector. When supplied, it must be
            registered and match the resolved configuration.
        allow_non_task_registered_artifact: Allow a caller that already
            validated a registered checkpoint descriptor to rebuild a direct
            Gym actor/evaluator from its saved run config.
        execution: Saved execution, or explicitly supported eager evaluation
            that preserves checkpoint identity and disables compilation only.

    Returns:
        Parsed shared options, actor-only evaluation policy, and evaluator.
    """

    execution = validate_evaluation_execution(execution)
    options = parse_rl_options(config, run_dir=run_dir)
    selected_algorithm = options.algorithm_type if algorithm_type is None else algorithm_type
    builder = ALGORITHM_REGISTRY.get(selected_algorithm)
    if builder is None:
        raise ValueError(f"Unknown RL algorithm {selected_algorithm!r}; registered={sorted(ALGORITHM_REGISTRY)}")
    if selected_algorithm != options.algorithm_type:
        raise ValueError(
            "RL checkpoint algorithm does not match resolved config: "
            f"checkpoint={selected_algorithm!r}, config={options.algorithm_type!r}."
        )
    registered_gym_fallback = (
        allow_non_task_registered_artifact and options.environment.type != "task"
    )
    if not builder.artifactless_eval_supported and not registered_gym_fallback:
        raise ValueError(
            f"RL algorithm {selected_algorithm!r} requires a registered portable policy_artifact for evaluation."
        )
    factory, task = _environment_and_task(options, evaluation=True)
    _validate_evaluation_monitor(options, factory)
    probe = make_torchrl_environment(factory, mode="eval", seed=options.evaluation.start_seed)
    try:
        model_spec = _resolve_model_spec(task, _model_spec_from_environment(probe), evaluation=True)
        if task is None:
            normalizer = Normalizer()
        elif isinstance(task, PolicyNormalizerProvider):
            normalizer = task.build_policy_normalizer(model_spec=model_spec)
        else:
            raise TypeError(
                f"task {options.environment.task_type!r} does not implement PolicyNormalizerProvider."
            )
        context = RLEvaluationBuildContext(
            algorithm_options=options.algorithm_options,
            policy_state=policy_state,
            device=torch.device(options.collector.device),
            model_spec=model_spec,
            action_spec=cast(BoundedActionSpec, probe.action_spec),
            normalizer=normalizer,
            policy_config=parse_policy_build_config(
                config,
                required=selected_algorithm != "reference_sac",
            ),
            execution=execution,
            action_horizon=parse_action_horizon(config),
        )
        policy = builder.build_evaluation_policy(context)
    finally:
        probe.close()
    evaluator = _build_evaluator(
        options,
        factory=factory,
        task=task,
        policy=policy,
        model_spec=context.model_spec,
        run_dir=run_dir,
        device=torch.device(options.collector.device),
    )
    return options, policy, evaluator


class _TensorSpec(Protocol):
    """Shape capability consumed from a TorchRL tensor spec."""

    shape: Sequence[int]


class _ObservationSpec(Protocol):
    """Nested observation-spec operations consumed at composition time."""

    def keys(self, *, include_nested: bool, leaves_only: bool) -> Sequence[object]: ...
    def get(self, key: object) -> _TensorSpec: ...


class _EnvironmentSpecProbe(Protocol):
    """Narrow TorchRL environment spec surface used by the factory."""

    observation_spec: _ObservationSpec
    action_spec: BoundedActionSpec


def _model_spec_from_environment(environment: _EnvironmentSpecProbe) -> ModelSpec:
    """Derive the neutral observation/action contract from environment specs.

    Args:
        environment: TorchRL environment whose observation leaves live below
            ``observation.<field>`` and whose action spec is a flat ``(Da,)``.

    Returns:
        A ``ModelSpec`` retaining every direct observation field and action
        dimension without selecting an algorithm-specific field.
    """

    fields: dict[str, ObservationField] = {}
    for key in environment.observation_spec.keys(include_nested=True, leaves_only=True):
        if not isinstance(key, tuple) or len(key) != 2 or key[0] != "observation":
            continue
        field_name = str(key[1])
        spec = environment.observation_spec.get(key)
        shape = tuple(int(value) for value in spec.shape)
        modality: Literal["rgb", "low_dim"] = "rgb" if len(shape) == 3 else "low_dim"
        fields[field_name] = ObservationField(shape=shape, modality=modality)
    if not fields:
        raise ValueError("RL environment exposes no direct observation.<field> specs.")
    action_shape = tuple(int(value) for value in environment.action_spec.shape)
    if len(action_shape) != 1 or action_shape[0] <= 0:
        raise ValueError(f"RL environment action spec must have flat shape (Da,), got {action_shape}.")
    return ModelSpec(observation=ObservationSpec(fields=fields), action_dim=action_shape[0])


def _resolve_model_spec(
    task: object | None, environment_spec: ModelSpec, *, evaluation: bool = False,
) -> ModelSpec:
    """Use a task's canonical field order after validating environment shapes.

    Args:
        task: Optional registered task capability.  Task-backed providers own
            the model contract and its stable observation-field order; generic
            environments have no task contract and therefore use the probe.
        environment_spec: Model contract derived from the TorchRL environment
            leaves.  Its keys and shapes are checked against a task contract.
        evaluation: Prefer the optional task-owned deployment specification;
            the ordinary training path continues to validate dataset shapes.

    Returns:
        The task-owned ``ModelSpec`` for a registered task, preserving the
        order used by its dataset/encoder, or the environment-derived spec for
        generic environments.

    Raises:
        TypeError: If a task does not expose a valid ``ModelSpec``.
        ValueError: If task and environment action/observation contracts differ.
    """

    if task is None:
        return environment_spec
    task_spec = (task.build_evaluation_model_spec()
                 if evaluation and isinstance(task, EvaluationModelSpecProvider)
                 else getattr(task, "model_spec", None))
    if task_spec is None:
        return environment_spec
    if not isinstance(task_spec, ModelSpec):
        raise TypeError("task-backed RL providers must expose a ModelSpec-valued model_spec property.")
    if task_spec.action_dim != environment_spec.action_dim:
        raise ValueError(
            "task/environment action dimensions differ: "
            f"task={task_spec.action_dim}, environment={environment_spec.action_dim}."
        )
    task_fields = task_spec.observation.fields
    environment_fields = environment_spec.observation.fields
    if set(task_fields) != set(environment_fields):
        raise ValueError(
            "task/environment observation fields differ: "
            f"task={sorted(task_fields)}, environment={sorted(environment_fields)}."
        )
    for key, task_field in task_fields.items():
        environment_field = environment_fields[key]
        if task_field != environment_field:
            raise ValueError(
                f"task/environment observation contract differs for {key!r}: "
                f"task={task_field}, environment={environment_field}."
            )
    return task_spec
