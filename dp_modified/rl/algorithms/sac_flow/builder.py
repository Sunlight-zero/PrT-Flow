"""Composition builder for the continuous SAC-Flow workflow."""

from __future__ import annotations
from dp_modified.envs.semantics import validate_environment_constraints

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import torch

from dp_modified.core.policy_artifacts import PolicyArtifactTemplate
from dp_modified.core.specs import ModelSpec
from dp_modified.data.normalizer import TensorStats
from dp_modified.experiment.component_options import SACFlowBackboneOptions, parse_backbone_options
from dp_modified.experiment.policy_config import PolicyBuildConfig
from dp_modified.experiment.factory import build_policy
from dp_modified.policy.protocols import EvaluationPolicy
from dp_modified.policy.transfer import load_policy_transfer_state
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.processes.sac_flow_matching import SACFlowMatchingProcess
from dp_modified.rl.actors.exact_flow import ExactFlowActionDistribution
from dp_modified.rl.algorithms.sac_flow.algorithm import SACFlowAlgorithm
from dp_modified.rl.algorithms.sac_flow.learner import SACFlowLearner
from dp_modified.rl.algorithms.sac_flow.from_scratch import FromScratchSACFlowLearner
from dp_modified.rl.algorithms.sac_flow.options import ParsedSACFlowOptions, parse_options
from dp_modified.rl.algorithms.sac_flow.policy import SACFlowCollectionPolicy, parse_sac_flow_policy_state
from dp_modified.rl.algorithms.sac_flow.process import SACFlowActorOperator
from dp_modified.rl.algorithms.sac_flow.replay import (
    EpisodeSafeSourceReplay,
    OnlineSequenceReplay,
    SACFlowReplay,
    SourceSequenceSampler,
    SourceCompatibleReplay,
)
from dp_modified.rl.algorithms.sac_flow.sharded_replay import RotatingSourceReplay
from dp_modified.rl.critics import ActionCritic, ConditionFieldSpec, build_critic
from dp_modified.rl.integrations.torchrl.collector import TorchRLSyncCollectorAdapter
from dp_modified.rl.runtime.policy_initialization import PolicyInitializationReport, initialize_policy_from_il
from dp_modified.experiment.evaluation_execution import evaluation_policy_config

if TYPE_CHECKING:
    from dp_modified.experiment.rl_factory import RLBuildContext, RLEvaluationBuildContext, RLTrainingComponents


class SACFlowBuilder:
    """Build continuous SAC-Flow from the shared task/model composition."""

    type_name = "sac_flow"
    artifactless_eval_supported = False

    def parse_options(self, config: Mapping[str, object]) -> ParsedSACFlowOptions:
        """Parse strict continuous SAC-Flow options."""

        return parse_options(config)

    def validate_pre_environment(
        self,
        *,
        algorithm_options: Mapping[str, object],
        collector_options: object,
    ) -> None:
        """Validate SAC-Flow options before task construction."""

        del collector_options
        self.parse_options(algorithm_options)

    def build_training(self, context: RLBuildContext) -> RLTrainingComponents:
        """Build policy, learner, replay, algorithm, and TorchRL collector.

        Args:
            context: Task-owned flat observation spec, bounded action spec,
                canonical policy config, device, replay source, and run settings.
                From-scratch actions are float32 (B,1,Da); exact policies use
                the same environment-bound affine in collection and evaluation.

        Returns:
            Shared training components with the selected CrossQ or paired
            learner, continuous action operator, replay, and collector.
        """

        context.collector_options.budget.require_unit("primitive_steps")
        options = self.parse_options(context.algorithm_options)
        validate_environment_constraints(context.environment_factory, discount=options.gamma, bootstrap_on_truncation=True)
        policy_config = _require_policy_config(context.policy_config, "SAC-Flow training")
        observation_key, observation_dim = _sac_flow_observation(context.model_spec)
        source = context.offline_transition_source
        if options.training_mode != "from_scratch" and source is None:
            raise ValueError("SAC-Flow offline/adapters require an offline transition source.")
        if source is not None and options.source_sequence_boundary == "terminated_only" and (
            source.manifest.metadata.get("sequence_semantics", "source_physical") != "source_physical"
            or "rotation_manifests" in source.manifest.metadata
        ):
            raise ValueError("source_sequence_boundary='terminated_only' requires a static source_physical source.")
        action_scale: torch.Tensor | None = None
        action_bias: torch.Tensor | None = None
        if options.training_mode == "from_scratch":
            bounds = context.action_spec.space
            action_scale = ((bounds.high - bounds.low) / 2).to(context.device)
            action_bias = ((bounds.high + bounds.low) / 2).to(context.device)
            # Canonical evaluation uses the same environment-coordinate affine
            # transform as the likelihood sampler, saved in portable policy state.
            context.normalizer.action_stats = TensorStats(mean=action_bias.cpu(), std=action_scale.cpu())
        policy = build_policy(
            policy_config,
            model_spec=context.model_spec,
            normalizer=context.normalizer,
            device=context.device,
        )
        initialization_report: PolicyInitializationReport | None = None
        initialization = context.policy_initialization
        if initialization is not None:
            if initialization.report_path is None:
                initialization = replace(initialization, report_path=context.run_dir / "policy_init_report.json")
            initialization_report = initialize_policy_from_il(initialization, policy, policy_config)
        operator = _build_operator(policy, policy_config, options, action_scale=action_scale, action_bias=action_bias)
        action_dim = int(context.model_spec.action_dim)
        horizon = policy_config.horizon.pred_steps
        learner: SACFlowLearner | FromScratchSACFlowLearner
        if options.training_mode == "from_scratch":
            backbone_options = parse_backbone_options(dict(policy_config.backbone))
            if options.policy_density == "source_path" and (
                not isinstance(backbone_options, SACFlowBackboneOptions) or not backbone_options.stochastic
            ):
                raise ValueError("source-path from_scratch requires model.backbone.stochastic=true (learned transition noise).")
            if horizon != 1:
                raise ValueError("from_scratch requires a one-step action horizon.")
            critic = _build_critic(options, observation_dim, action_dim, horizon, context.device)
            learner = FromScratchSACFlowLearner(policy.backbone, critic, operator, options, action_dim=action_dim, device=context.device, seed=context.seed, observation_key=observation_key)
            policy.eval()
        else:
            critic = _build_critic(options, observation_dim, action_dim, horizon, context.device)
            learner = SACFlowLearner(
                policy.backbone, critic, operator, options,
                horizon=horizon, observation_dim=observation_dim, action_dim=action_dim,
                device=context.device, seed=int(context.seed), observation_key=observation_key,
            )
        replay: SACFlowReplay
        source_anchor_sampler: SourceSequenceSampler | None = None
        if options.training_mode != "from_scratch":
            assert source is not None
            # Keep a checkpointed demonstration stream with an independent RNG.
            if "rotation_manifests" not in source.manifest.metadata:
                source_anchor_sampler = SourceSequenceSampler(
                    source, horizon=horizon, discount=options.gamma,
                    batch_size=options.batch_size, dataset_proportion=options.dataset_proportion,
                    seed=int(context.seed) + 1_000_003, observation_key=observation_key,
                    source_sequence_boundary=options.source_sequence_boundary,
                )
            semantics = source.manifest.metadata.get("sequence_semantics", "source_physical")
            if "rotation_manifests" in source.manifest.metadata:
                if options.online_actor_supervision != "sample_action_mse":
                    raise ValueError("rotating sources do not support a fixed source_flow_bc anchor.")
                if options.dataset_proportion != 1.0:
                    raise ValueError("rotating sources require complete offline_to_online data.")
                replay = RotatingSourceReplay(source, horizon=horizon, discount=options.gamma, batch_size=options.batch_size, buffer_size=options.buffer_size, online_capacity=context.online_total_frames, run_dir=context.run_dir, seed=context.seed, observation_key=observation_key, replace_interval=options.dataset_replace_interval)
            elif semantics == "source_physical":
                replay = SourceCompatibleReplay(
                    source,
                    manifest_path=None,
                    horizon=horizon,
                    discount=options.gamma,
                    batch_size=options.batch_size,
                    dataset_proportion=options.dataset_proportion,
                    buffer_size=options.buffer_size,
                    online_capacity=context.online_total_frames,
                    run_dir=context.run_dir,
                    seed=int(context.seed),
                    observation_key=observation_key,
                    source_sequence_boundary=options.source_sequence_boundary,
                )
            elif semantics == "episode_safe":
                replay = EpisodeSafeSourceReplay(
                    source,
                    horizon=horizon,
                    discount=options.gamma,
                    batch_size=options.batch_size,
                    dataset_proportion=options.dataset_proportion,
                    buffer_size=options.buffer_size,
                    run_dir=context.run_dir,
                    seed=int(context.seed),
                    observation_key=observation_key,
                )
            else:
                raise ValueError(
                    "SAC-Flow offline source metadata.sequence_semantics must be "
                    "'source_physical' or 'episode_safe'."
                )
        else:
            replay = OnlineSequenceReplay(
                observation_dim=observation_dim,
                action_dim=action_dim,
                horizon=horizon,
                discount=options.gamma,
                batch_size=options.batch_size,
                capacity=options.buffer_size,
                run_dir=context.run_dir,
                seed=int(context.seed),
            )
        collection_policy = SACFlowCollectionPolicy(
            policy.backbone,
            operator,
            observation_key=observation_key,
            horizon=horizon,
            action_dim=action_dim,
            device=context.device,
            seed=int(context.seed) + 17,
        )
        algorithm = SACFlowAlgorithm(
            policy=policy,
            operator=operator,
            policy_config=policy_config,
            learner=learner,
            replay=replay,
            source_anchor_sampler=source_anchor_sampler,
            options=options,
            collection_policy=collection_policy,
            evaluation_policy=policy,
            observation_key=observation_key,
            action_dim=action_dim,
            online_total_frames=context.online_total_frames,
            initialization_report=initialization_report,
            policy_artifact_template=PolicyArtifactTemplate(
                schema_version=2,
                codec="sac_flow_actor",
                config_key="resolved_config",
                default_state="online",
                state_paths={"online": "policy_state.policy"},
            ),
        )
        if context.collector_options.backend != "torchrl_sync":
            raise ValueError(
                "SAC-Flow requires collector.backend='torchrl_sync', "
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
        """Build a deployment policy without interpreting training-only options.

        Args:
            context: Saved policy config, model dimensions, normalizer, and
                schema-2 policy transfer state. Only training_mode (adapter
                topology) and policy_density affect deployment.
                ``execution=eager`` disables compilation in a construction
                copy; the original policy config still binds strict loading.

        Returns:
            A strictly loaded canonical policy with the saved sampling process
            and normalizer; no learner, optimizer, or replay is constructed.
        """

        policy_config = _require_policy_config(context.policy_config, "SAC-Flow evaluation")
        runtime_config = evaluation_policy_config(policy_config, execution=context.execution)
        policy = build_policy(
            runtime_config,
            model_spec=context.model_spec,
            normalizer=context.normalizer,
            device=context.device,
        )
        # Deployment is governed by model/process and transfer state. In
        # particular, historical unused optimizer keys must not block eval.
        actor_options = {
            key: value for key, value in context.algorithm_options.items()
            if key in {"training_mode", "policy_density"}
        }
        if (actor_options.get("policy_density") == "exact_action"
                and actor_options.get("training_mode") != "from_scratch"):
            actor_options.update(offline_noise_std=0.0, online_noise_std=0.0)
        options = self.parse_options(actor_options)
        transfer_state = parse_sac_flow_policy_state(context.policy_state)["policy"]
        load_policy_transfer_state(policy, policy_config, transfer_state, strict=True)
        if options.training_mode == "from_scratch" and options.policy_density == "exact_action":
            bounds = context.action_spec.space
            _build_operator(
                policy, policy_config, options,
                action_scale=((bounds.high - bounds.low) / 2).to(context.device),
                action_bias=((bounds.high + bounds.low) / 2).to(context.device),
            )
        else:
            _build_operator(policy, policy_config, options)
        return policy


def _build_critic(
    options: ParsedSACFlowOptions,
    observation_dim: int,
    action_dim: int,
    horizon: int,
    device: torch.device,
) -> ActionCritic:
    """Construct exactly one critic through the shared public factory.

    Args:
        options: Validated protocol and explicit critic numerical settings.
        observation_dim: Floating global condition width Dc, input ``(B,Dc)``.
        action_dim: Floating action width Da, input ``(B,horizon,Da)``.
        horizon: Number of action tokens; CrossQ requires one.
        device: Target parameter device.

    Returns:
        Twin action critic returning floating Q values ``(2,B)``.
    """

    config: dict[str, object] = {"hidden_dims": options.critic_hidden_dims}
    if options.training_mode == "from_scratch":
        config["type"] = "crossq"
    else:
        config.update(
            type="twin_q_mlp",
            activation=options.critic_activation,
            layer_norm=options.critic_layer_norm,
            initialization=options.critic_initialization,
        )
        if options.critic_layer_norm:
            config["layer_norm_eps"] = options.critic_layer_norm_eps
        if options.critic_activation == "gelu":
            config["gelu_approximate"] = options.critic_gelu_approximate
    critic = build_critic(
        config,
        condition_spec=(ConditionFieldSpec("global_cond", (observation_dim,)),),
        action_steps=horizon,
        action_dim=action_dim,
        kind="action",
    )
    assert isinstance(critic, ActionCritic)
    return critic.to(device)


def _build_operator(
    policy: VisuomotorPolicy,
    policy_config: PolicyBuildConfig,
    options: ParsedSACFlowOptions,
    *,
    action_scale: torch.Tensor | None = None,
    action_bias: torch.Tensor | None = None,
) -> SACFlowActorOperator:
    """Bind source-path or exact-action sampling to the same SAC-Flow flow.

    Args:
        policy: Canonical float32 policy. Exact offline-to-online mode requires
            identity action normalization; exact from-scratch mode uses the
            saved environment-bound affine transform. Both require a frozen
            flatten encoder and complete Tp == Ta.
        policy_config: Resolved model and horizon configuration.
        options: Algorithm options declaring the probability definition.
        action_scale: Optional positive float32 environment scale ``(Da,)``.
        action_bias: Optional float32 offset ``(Da,)`` paired with scale.

    Returns:
        An actor operator sharing the policy backbone and source BC objective.
    """
    if options.policy_density == "exact_action":
        stats = policy.normalizer.action_stats
        if options.training_mode == "from_scratch":
            if stats is None:
                raise ValueError("exact-action from_scratch requires environment-bound mean/std action normalization.")
            if (action_scale is None) != (action_bias is None):
                raise ValueError("action scale and bias must be provided together.")
            if action_scale is None:
                action_scale, action_bias = stats.std, stats.mean
        elif action_scale is not None or action_bias is not None:
            raise ValueError("exact-action environment affine belongs only to from_scratch.")
        if policy_config.horizon.pred_steps != policy_config.horizon.action_steps:
            raise ValueError("SAC-Flow exact_action requires Tp == Ta.")
        if policy_config.horizon.obs_steps != 1 or policy_config.horizon.latency_steps != 0:
            raise ValueError("SAC-Flow exact_action requires one current observation and zero latency.")
        if str(policy_config.encoder.get("type")) != "flatten":
            raise ValueError("SAC-Flow exact_action requires a non-trainable flatten encoder.")
        terminal = policy_config.process.get("terminal_map")
        if not isinstance(terminal, Mapping) or terminal.get("type") != "tanh":
            raise ValueError("SAC-Flow exact_action requires a tanh terminal map into environment actions.")
        operator = SACFlowActorOperator(
            policy.process, actor_type="exact_action",
            offline_noise_std=options.offline_noise_std,
            online_noise_std=options.online_noise_std,
            offline_bc_mode=options.offline_bc_mode,
            offline_bc_target_space=options.offline_bc_target_space,
            condition_encoder=policy.encode_condition,
            exact_distribution=ExactFlowActionDistribution(policy),
            action_scale=action_scale,
            action_bias=action_bias,
        )
        operator.validate_action_normalizer(policy.normalizer)
        return operator
    process, actor_type = _shared_policy_components(policy, policy_config)
    return SACFlowActorOperator(
        process, actor_type=actor_type,
        offline_noise_std=options.offline_noise_std,
        online_noise_std=options.online_noise_std,
        condition_encoder=policy.encode_condition,
        action_scale=action_scale,
        action_bias=action_bias,
    )


def _shared_policy_components(
    policy: VisuomotorPolicy,
    policy_config: PolicyBuildConfig,
) -> tuple[SACFlowMatchingProcess, Literal["flow_g", "flow_t"]]:
    """Validate the canonical Flow-G/T policy selected by the shared factory."""

    process = policy.process
    if not isinstance(process, SACFlowMatchingProcess):
        raise ValueError("SAC-Flow shared policy requires model.process.type='sac_flow_matching'.")
    if process.sac_config.output_transform != "tanh":
        raise ValueError("SAC-Flow RL requires model.process.output_transform='tanh'.")
    backbone_options = parse_backbone_options(dict(policy_config.backbone))
    if not isinstance(backbone_options, SACFlowBackboneOptions):
        raise ValueError("SAC-Flow shared policy requires a Flow-G or Flow-T backbone.")
    return process, backbone_options.actor_type


def _require_policy_config(
    policy_config: PolicyBuildConfig | None,
    label: str,
) -> PolicyBuildConfig:
    """Require canonical policy configuration for SAC-Flow composition."""

    if policy_config is None:
        raise ValueError(f"{label} requires horizon and model policy sections.")
    return policy_config


def _sac_flow_observation(model_spec: ModelSpec) -> tuple[str, int]:
    """Validate SAC-Flow's single flat low-dimensional observation contract."""

    if len(model_spec.observation.fields) != 1:
        raise ValueError("SAC-Flow requires exactly one flat low-dimensional observation field.")
    key, field = next(iter(model_spec.observation.fields.items()))
    if field.modality != "low_dim" or len(field.shape) != 1 or field.shape[0] <= 0:
        raise ValueError(
            "SAC-Flow requires one flat low-dimensional observation field, "
            f"got {key!r} shape={field.shape} modality={field.modality!r}."
        )
    return key, field.shape[0]


__all__ = ["SACFlowBuilder"]
