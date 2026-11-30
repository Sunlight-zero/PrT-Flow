"""Reference-SAC registry builder and actor-only evaluation construction."""

from __future__ import annotations
from dp_modified.envs.semantics import validate_environment_constraints

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, cast

import torch
from torchrl.data import Bounded
from dp_modified.core.horizon import Horizon
from dp_modified.rl.contracts.action import BoundedActionSpec
from dp_modified.rl.algorithms.sac_flow.source_replay import SourceCompatibleReplay

from dp_modified.core.specs import ModelSpec
from dp_modified.policy.protocols import EvaluationPolicy
from dp_modified.rl.algorithms.reference_sac.algorithm import ReferenceSACAlgorithm
from dp_modified.rl.algorithms.reference_sac.models import GaussianEvaluationPolicy, GaussianReferenceActor
from dp_modified.rl.algorithms.reference_sac.options import ReferenceSACOptions, parse_options
from dp_modified.rl.integrations.torchrl.collector import TorchRLSyncCollectorAdapter

if TYPE_CHECKING:
    from dp_modified.experiment.rl_factory import RLBuildContext, RLEvaluationBuildContext, RLTrainingComponents


class ReferenceSACBuilder:
    """Build Reference SAC training or actor-only evaluation components."""

    type_name = "reference_sac"
    artifactless_eval_supported = True

    def parse_options(self, config: Mapping[str, object]) -> ReferenceSACOptions:
        """Parse only Reference-SAC-owned options.

        Args:
            config: Opaque ``algorithm.options`` mapping.

        Returns:
            Validated Reference SAC options.
        """

        return parse_options(config)

    def build_training(self, context: RLBuildContext) -> RLTrainingComponents:
        """Build the complete Reference-SAC algorithm for training.

        Args:
            context: Neutral composition context with model/action specs,
                device, run directory, and private options.

        Returns:
            Training algorithm with actor, losses, optimizers, and replay.
        """

        if context.policy_initialization is not None:
            raise ValueError("reference_sac does not support policy_init in this design scope")
        context.collector_options.budget.require_unit("primitive_steps")
        options = self.parse_options(context.algorithm_options)
        validate_environment_constraints(context.environment_factory, discount=options.gamma, bootstrap_on_truncation=True)
        observation_key, observation_dim = _reference_observation(context.model_spec)
        replay = replace(options.replay, directory=Path(context.run_dir) / "replay_last")
        options = replace(options, replay=replay)
        horizon = _chunk_horizon(context.action_horizon)
        sequence_replay = None
        source = context.offline_transition_source
        if source is not None:
            if source.manifest.metadata.get("sequence_semantics", "source_physical") != "source_physical":
                raise ValueError("Reference SAC requires source_physical transition semantics")
            if context.collector_options.frames_per_batch != 1:
                raise ValueError("Source-backed SAC requires one primitive frame per safe commit")
            sequence_replay = SourceCompatibleReplay(
                source, manifest_path=None, horizon=horizon, discount=options.gamma,
                batch_size=options.replay.batch_size, dataset_proportion=1.0,
                buffer_size=options.replay.capacity, online_capacity=context.online_total_frames,
                run_dir=context.run_dir, seed=context.seed, observation_key=observation_key,
            )
        algorithm = ReferenceSACAlgorithm(
            observation_dim=observation_dim,
            observation_key=observation_key,
            action_spec=_joint_action_spec(context.action_spec, horizon),
            options=options,
            device=context.device,
            horizon=horizon,
            sequence_replay=sequence_replay,
        )
        if context.collector_options.backend != "torchrl_sync":
            raise ValueError(
                "Reference SAC requires collector.backend='torchrl_sync', "
                f"got {context.collector_options.backend!r}."
            )
        collector = TorchRLSyncCollectorAdapter(
            context.environment_factory,
            algorithm.collection_policy,
            frames_per_batch=context.collector_options.frames_per_batch,
            total_frames=context.collector_options.budget.amount,
            init_random_frames=context.collector_options.init_random_frames,
            seed=context.seed,
            device=torch.device(context.collector_options.device),
            storing_device=torch.device(context.collector_options.storing_device),
            policy_device=torch.device(context.collector_options.device),
            env_device=torch.device("cpu"),
        )
        from dp_modified.experiment.rl_factory import RLTrainingComponents

        return RLTrainingComponents(algorithm=algorithm, collector=collector)

    def build_evaluation_policy(self, context: RLEvaluationBuildContext) -> EvaluationPolicy:
        """Build only the Gaussian actor; no critic, optimizer, replay, or loss.

        Args:
            context: Actor-only context containing model/action specs and
                checkpoint policy state.

        Returns:
            Loaded Gaussian evaluation policy.
        """

        options = self.parse_options(context.algorithm_options)
        observation_key, observation_dim = _reference_observation(context.model_spec)
        horizon = _chunk_horizon(context.action_horizon)
        actor = GaussianReferenceActor(
            observation_dim,
            _joint_action_spec(context.action_spec, horizon),
            options.actor_hidden_dims,
            observation_key=("observation", observation_key),
            log_std_min=options.log_std_min,
            log_std_max=options.log_std_max,
        ).to(context.device)
        policy = GaussianEvaluationPolicy(actor, observation_key=observation_key, horizon=horizon)
        actor_state = context.policy_state.get("actor")
        if not isinstance(actor_state, Mapping):
            raise ValueError("RL policy_state must contain an actor mapping.")
        policy.actor.load_state_dict(actor_state)
        return policy


def _chunk_horizon(horizon: Horizon) -> int:
    """Validate Gaussian chunk timing.

    Args:
        horizon: Canonical future horizon supplied by composition.

    Returns:
        Joint action length H; only obs1/Tp=Ta/latency0 is supported.
    """
    if horizon.obs_steps != 1 or horizon.pred_steps != horizon.action_steps or horizon.latency_steps != 0:
        raise ValueError("Reference SAC requires obs1, pred_steps=action_steps, latency0")
    return horizon.action_steps


def _joint_action_spec(spec: BoundedActionSpec, horizon: int) -> BoundedActionSpec:
    """Repeat primitive bounds over the flattened joint action.

    Args:
        spec: Float32 bounded primitive action specification ``(Da,)``.
        horizon: Number of generated/executed action tokens.

    Returns:
        Bounded float32 joint specification ``(H*Da,)``.
    """
    return cast(BoundedActionSpec, Bounded(
        low=spec.space.low.repeat(horizon), high=spec.space.high.repeat(horizon),
        shape=(int(spec.shape[-1]) * horizon,), dtype=spec.space.low.dtype, device=spec.space.low.device,
    ))


def _reference_observation(model_spec: ModelSpec) -> tuple[str, int]:
    """Select the single flat low-dimensional field supported by Reference SAC.

    Args:
        model_spec: Complete environment model contract supplied by composition.

    Returns:
        ``(field_name, feature_dimension)`` for the Gaussian actor and Q models.

    Raises:
        ValueError: If the environment requires image, structured, or multiple
            observation fields that this reference baseline does not implement.
    """

    if len(model_spec.observation.fields) != 1:
        raise ValueError("Reference SAC requires exactly one observation field.")
    observation_key, field = next(iter(model_spec.observation.fields.items()))
    if field.modality != "low_dim" or len(field.shape) != 1 or field.shape[0] <= 0:
        raise ValueError(
            "Reference SAC requires one flat low-dimensional observation field, "
            f"got {observation_key!r} shape={field.shape} modality={field.modality!r}."
        )
    return observation_key, field.shape[0]
