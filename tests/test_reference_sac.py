"""Reference-SAC vertical package and actor-only evaluation tests."""

from __future__ import annotations

from pathlib import Path

import torch
import pytest
from tensordict import TensorDict
from torchrl.data import Bounded

from dp_modified.core.types import ObsBatch
from dp_modified.experiment.rl_factory import build_rl_evaluation_components, build_rl_experiment
from dp_modified.rl.algorithms.reference_sac.algorithm import ReferenceSACAlgorithm
from dp_modified.rl.algorithms.reference_sac.models import GaussianEvaluationPolicy, GaussianReferenceActor
from dp_modified.rl.algorithms.reference_sac.options import parse_options


def _smoke_config(*, gym: bool = False) -> dict[str, object]:
    return {
        "environment": {
            "type": "gym" if gym else "toy",
            "options": {"id": "Pendulum-v1"} if gym else {"state_dim": 2, "max_steps": 32},
        },
        "algorithm": {
            "type": "reference_sac",
            "options": {
                "actor_hidden_dims": [64, 64],
                "critic_hidden_dims": [64, 64],
                "replay": {"capacity": 256, "batch_size": 8},
                "updates_per_batch": 1,
                "min_replay_size": 8,
            },
        },
        "collector": {
            "backend": "torchrl_sync",
            "frames_per_batch": 2,
            "budget": {"amount": 8, "unit": "primitive_steps"},
            "init_random_frames": 0,
            "device": "cpu",
            "storing_device": "cpu",
        },
        "evaluation": {"episodes": 1, "max_steps": 6},
        "checkpoint": {},
        "logging": {"wandb": False},
    }


@pytest.mark.simulator
def test_reference_sac_actor_uses_real_environment_bounds(tmp_path: Path) -> None:
    """The Gaussian actor remains bounded by Pendulum's [-2,2] action spec."""

    config = _smoke_config(gym=True)
    config["collector"]["device"] = "cpu"
    config["collector"]["budget"]["amount"] = 2
    config["collector"]["frames_per_batch"] = 2
    config["collector"]["init_random_frames"] = 0
    bundle = build_rl_experiment(config, run_dir=tmp_path)
    try:
        assert isinstance(bundle.algorithm, ReferenceSACAlgorithm)
        algorithm = bundle.algorithm
        actor = algorithm.collection_policy
        assert isinstance(actor, GaussianReferenceActor)
        output = algorithm.evaluation_policy.predict_action(ObsBatch({"state": torch.zeros(1, 1, 3)}))
        assert output.action.shape == (1, 1, 1)
        assert torch.all(output.action <= 2.0)
        assert torch.all(output.action >= -2.0)
        assert algorithm.loss_module.tensor_keys.terminated == "terminated"
        assert algorithm.loss_module.tensor_keys.done == "done"
        env = bundle.collector
        del env
    finally:
        bundle.collector.shutdown()


def test_reference_sac_update_changes_actor_critic_and_alpha(tmp_path: Path) -> None:
    """One real SAC update changes all trainable components and stays finite."""

    config = _smoke_config()
    config["collector"]["device"] = "cpu"
    config["collector"]["budget"]["amount"] = 8
    config["collector"]["frames_per_batch"] = 8
    config["collector"]["init_random_frames"] = 0
    config["algorithm"]["options"]["min_replay_size"] = 4
    config["algorithm"]["options"]["replay"]["batch_size"] = 4
    bundle = build_rl_experiment(config, run_dir=tmp_path)
    try:
        collected = next(iter(bundle.collector))
        assert isinstance(bundle.algorithm, ReferenceSACAlgorithm)
        algorithm = bundle.algorithm
        actor_before = {key: value.detach().clone() for key, value in algorithm.actor.state_dict().items()}
        critic_before = [
            value.detach().clone()
            for _, value in algorithm.loss_module.qvalue_network_params.items(include_nested=True, leaves_only=True)
        ]
        target_before = [
            value.detach().clone()
            for _, value in algorithm.loss_module.target_qvalue_network_params.items(include_nested=True, leaves_only=True)
        ]
        alpha_before = algorithm.loss_module.log_alpha.detach().clone()
        algorithm.ingest(collected)
        result = algorithm.update_once()
        assert all(torch.isfinite(torch.tensor(value)) for value in result.metrics.values() if isinstance(value, (float, int)))
        assert any(not torch.equal(value, algorithm.actor.state_dict()[key]) for key, value in actor_before.items())
        critic_after = [
            value
            for _, value in algorithm.loss_module.qvalue_network_params.items(include_nested=True, leaves_only=True)
        ]
        assert any(not torch.equal(before, after) for before, after in zip(critic_before, critic_after, strict=True))
        target_after = [
            value
            for _, value in algorithm.loss_module.target_qvalue_network_params.items(include_nested=True, leaves_only=True)
        ]
        assert any(not torch.equal(before, after) for before, after in zip(target_before, target_after, strict=True))
        assert not torch.equal(alpha_before, algorithm.loss_module.log_alpha.detach())
    finally:
        bundle.collector.shutdown()


def test_rl_model_checkpoint_builds_actor_only_policy(tmp_path: Path) -> None:
    """Standalone builder loads policy_state without constructing a learner."""

    config = _smoke_config()
    config["collector"]["device"] = "cpu"
    config["collector"]["budget"]["amount"] = 2
    config["collector"]["frames_per_batch"] = 2
    config["collector"]["init_random_frames"] = 0
    config["algorithm"]["options"]["min_replay_size"] = 99
    bundle = build_rl_experiment(config, run_dir=tmp_path)
    policy_state = dict(bundle.algorithm.policy_state_dict())
    bundle.collector.shutdown()
    _, policy, evaluator = build_rl_evaluation_components(config, policy_state=policy_state, run_dir=tmp_path, execution="eager")
    result = evaluator.run(policy)
    assert "eval/reward" in result.metrics
    assert "eval/success_rate" in result.metrics
    assert not any(name in repr(policy).lower() for name in ("critic", "optimizer", "replay"))


def test_reference_sac_actor_supports_multidimensional_action_spec() -> None:
    """Actor distribution and evaluation chunk preserve arbitrary flat ``Da``."""

    action_spec = Bounded(
        low=torch.tensor([-2.0, -0.5]),
        high=torch.tensor([2.0, 0.5]),
        shape=(2,),
        dtype=torch.float32,
    )
    actor = GaussianReferenceActor(
        3,
        action_spec,
        (8,),
        observation_key=("observation", "state"),
    )
    transition = TensorDict(
        {("observation", "state"): torch.zeros(4, 3)},
        batch_size=[4],
    )
    sampled = actor.act(transition, deterministic=False).get("action")
    assert sampled.shape == (4, 2)
    assert torch.all(sampled >= action_spec.low)
    assert torch.all(sampled <= action_spec.high)

    policy = GaussianEvaluationPolicy(actor, observation_key="state")
    output = policy.predict_action(ObsBatch({"state": torch.zeros(4, 1, 3)}))
    assert output.action.shape == (4, 1, 2)


def test_reference_sac_algorithm_state_does_not_duplicate_public_actor(tmp_path: Path) -> None:
    """Private algorithm state excludes actor parameters owned by ``policy_state``."""

    config = _smoke_config()
    config["collector"]["device"] = "cpu"
    config["collector"]["budget"]["amount"] = 2
    config["collector"]["frames_per_batch"] = 2
    config["collector"]["init_random_frames"] = 0
    bundle = build_rl_experiment(config, run_dir=tmp_path)
    try:
        algorithm_state = bundle.algorithm.algorithm_state_dict()
        loss_state = algorithm_state["loss"]
        assert isinstance(loss_state, dict)
        assert not any(str(key).startswith("actor_network_params.") for key in loss_state)
    finally:
        bundle.collector.shutdown()


def test_reference_sac_constructs_requested_networks_and_optimizer_groups(tmp_path: Path) -> None:
    """The real SAC learner must use the scientific recipe, not just save its YAML."""
    config = _smoke_config()
    config['collector']['device'] = 'cpu'
    config['algorithm']['options'].update(
        actor_hidden_dims=[256, 512, 256], critic_hidden_dims=[512, 512, 512, 512],
        actor_learning_rate=3e-4, critic_learning_rate=1e-3, alpha_learning_rate=1e-3,
        log_std_min=-4.0, log_std_max=1.0,
    )
    bundle = build_rl_experiment(config, run_dir=tmp_path)
    try:
        algorithm = bundle.algorithm
        assert isinstance(algorithm, ReferenceSACAlgorithm)
        layers = [m for m in algorithm.actor.modules() if isinstance(m, torch.nn.Linear)]
        assert [m.out_features for m in layers] == [256, 512, 256, 2 * algorithm.actor.action_dim]
        q_weights = [v for k, v in algorithm.algorithm_state_dict()['loss'].items()
                     if k.startswith('qvalue_network_params') and k.endswith('weight')]
        assert [v.shape[-2] for v in q_weights] == [512, 512, 512, 512, 1]
        assert [o.param_groups[0]['lr'] for o in [algorithm.actor_optimizer, algorithm.critic_optimizer,
                                                algorithm.alpha_optimizer]] == [3e-4, 1e-3, 1e-3]
        with torch.no_grad():
            layers[-1].weight.zero_()
            layers[-1].bias.zero_()
            layers[-1].bias[algorithm.actor.action_dim:] = 100.0
        td = TensorDict({('observation', 'state'): torch.zeros(3, 2)}, batch_size=[3])
        dist = algorithm.actor.actor.get_dist(td)
        torch.testing.assert_close(dist.base_dist.base_dist.scale, torch.full((3, algorithm.actor.action_dim), torch.exp(torch.tensor(1.0))))
        assert torch.isfinite(dist.rsample()).all()
    finally:
        bundle.collector.shutdown()


@pytest.mark.parametrize('key', ['hidden_dims', 'learning_rate', 'actor_hidden_dim'])
def test_reference_sac_rejects_unconsumed_options(key: str) -> None:
    """Misspelled or removed schema fields cannot silently change an experiment."""
    with pytest.raises(ValueError, match='Unknown reference_sac options'):
        parse_options({key: 1})


@pytest.mark.parametrize('key', ['actor_learning_rate', 'critic_learning_rate', 'alpha_learning_rate', 'log_std_min'])
def test_reference_sac_rejects_nonfinite_scalars(key: str) -> None:
    with pytest.raises(ValueError, match='finite'):
        parse_options({key: float('nan')})
