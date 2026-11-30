"""Evaluation execution preserves saved identities, tensors, and sampled actions."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torchrl.data import Bounded

from dp_modified.backbones.causal_transformer_execution import CausalTransformerChainExecutor
from dp_modified.core.specs import ModelSpec, ObservationField, ObservationSpec
from dp_modified.core.types import ObsBatch
from dp_modified.data.normalizer import Normalizer
from dp_modified.experiment.evaluation_execution import (
    evaluation_policy_config, evaluation_runtime_config,
)
from dp_modified.experiment.factory import build_policy
from dp_modified.experiment.policy_config import parse_policy_build_config, policy_config_sha256
from dp_modified.experiment.rl_factory import RLEvaluationBuildContext
from dp_modified.policy.transfer import build_policy_transfer_state, load_policy_transfer_state
from dp_modified.rl.algorithms.sac_flow.builder import SACFlowBuilder


def _config(forward="compile_step_cudagraphs"):
    actor = dict(
        type="orthogonal_causal_transformer", num_orthogonal_heads=1, forward_execution=forward,
        rotation_execution="batched", output_init_std=.02,
        scalar_map=dict(type="rate_rqs", bins=4, tail_bound=8., rate_bound=16.),
        dependency_mode="strict_causal", d_model=4, num_attention_heads=1,
        num_layers=1, ffn_dim=8, dropout=0.,
    )
    return dict(
        horizon=dict(obs_steps=1, pred_steps=1, action_steps=1, latency_steps=0, action_alignment="future"),
        model=dict(encoder=dict(type="flatten", keys=["state"]), backbone=actor,
                   process=dict(type="invertible_flow_matching", num_inference_steps=2,
                                training_mode="finite_step", terminal_map=dict(type="tanh"),
                                sampling_precision="native", sampling_execution="compile_native",
                                sampling_cudagraphs=True)),
    )


def _spec():
    return ModelSpec(ObservationSpec({"state": ObservationField((3,), "low_dim")}), action_dim=2)


def test_execution_copy_preserves_saved_identity_and_nonexecution_fields():
    config = _config()
    original = deepcopy(config)
    saved = parse_policy_build_config(config)
    runtime = evaluation_policy_config(saved, execution="eager")
    assert config == original
    assert evaluation_policy_config(saved) is saved
    expected = deepcopy(config)
    expected["model"]["backbone"]["forward_execution"] = "eager"
    expected["model"]["process"].update(sampling_execution="standard", sampling_cudagraphs=False)
    assert evaluation_runtime_config(config, "eager") == expected
    assert runtime.backbone["rotation_execution"] == saved.backbone["rotation_execution"]
    assert runtime.process["sampling_precision"] == saved.process["sampling_precision"]
    # Old artifacts hash sampler execution. Never change the global hash rule
    # or pass the runtime copy to strict identity validation.
    assert policy_config_sha256(runtime) != policy_config_sha256(saved)
    runtime.process["terminal_map"]["type"] = "identity"
    assert config == original


@pytest.mark.parametrize("forward", [None, "standard", "eager"])
def test_eager_does_not_add_or_change_uncompiled_fields(forward):
    config = _config(forward=forward)
    if forward is None:
        del config["model"]["backbone"]["forward_execution"]
    del config["model"]["process"]["sampling_execution"]
    del config["model"]["process"]["sampling_cudagraphs"]
    assert evaluation_runtime_config(config, "eager") == config


def test_eager_strict_load_and_compiled_cpu_action_parity(monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        saved = parse_policy_build_config(_config())
        source = build_policy(saved, model_spec=_spec(), normalizer=Normalizer(), device=torch.device("cpu"))
        state = build_policy_transfer_state(source, saved)
        source.backbone._chain_executor = CausalTransformerChainExecutor(source.backbone, backend="eager")
        source.process._native_compile_backend = "eager"
        source.eval()
        obs = ObsBatch({"state": torch.tensor([[[.1, -.2, .3]]])})
        with torch.no_grad():
            reference = source.predict_action_with_generator(obs, generator=torch.Generator().manual_seed(71))

        def forbidden_compile(*args, **kwargs):
            raise AssertionError("eager evaluation must not call torch.compile")

        monkeypatch.setattr(torch, "compile", forbidden_compile)
        runtime_config = evaluation_policy_config(saved, execution="eager")
        runtime = build_policy(runtime_config, model_spec=_spec(), normalizer=Normalizer(), device=torch.device("cpu"))
        load = load_policy_transfer_state(runtime, saved, state, strict=True)
        assert load.strict and load.config_hash_match
        assert runtime.process.local_config.sampling_execution == "standard"
        assert not runtime.process.local_config.sampling_cudagraphs
        runtime.eval()
        for key, tensor in source.state_dict().items():
            assert torch.equal(tensor, runtime.state_dict()[key])
        with torch.no_grad():
            actual = runtime.predict_action_with_generator(obs, generator=torch.Generator().manual_seed(71))
        assert actual.action.shape == (1, 1, 2)
        assert actual.action.dtype == torch.float32
        torch.testing.assert_close(actual.action, reference.action, atol=2e-6, rtol=2e-6)
        # A changed model identity is never excused by eager execution.
        bad = dict(state, policy_config_sha256="0" * 64)
        with pytest.raises(ValueError, match="policy_config_sha256 mismatch"):
            load_policy_transfer_state(runtime, saved, bad, strict=True)
        with pytest.raises(ValueError, match="policy_config_sha256 mismatch"):
            load_policy_transfer_state(runtime, runtime_config, state, strict=True)
    finally:
        torch.set_num_threads(previous_threads)
        torch._dynamo.reset()


def test_sac_flow_builder_honors_eager_and_original_strict_identity(monkeypatch):
    saved = parse_policy_build_config(_config())
    source = build_policy(saved, model_spec=_spec(), normalizer=Normalizer(), device=torch.device("cpu"))
    state = build_policy_transfer_state(source, saved)
    context = RLEvaluationBuildContext(
        algorithm_options={"training_mode": "offline_to_online", "policy_density": "exact_action"},
        policy_state={"schema_version": 2, "policy": state},
        device=torch.device("cpu"), model_spec=_spec(),
        action_spec=Bounded(low=-torch.ones(2), high=torch.ones(2)),
        normalizer=Normalizer(), policy_config=saved, execution="eager",
    )
    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("unexpected compile"))
    policy = SACFlowBuilder().build_evaluation_policy(context)
    assert policy.backbone.forward_execution == "eager"
    assert policy.process.local_config.sampling_execution == "standard"
    bad = deepcopy(context.policy_state)
    bad["policy"]["module_state"]["unexpected.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="module mismatch"):
        SACFlowBuilder().build_evaluation_policy(replace(context, policy_state=bad))


def test_invalid_execution_is_rejected():
    with pytest.raises(ValueError, match="must be saved or eager"):
        evaluation_runtime_config(_config(), "automatic")


def test_reference_sac_eager_preserves_model_free_runtime_configuration():
    original = {
        "algorithm": {"type": "reference_sac"},
        "horizon": {
            "obs_steps": 1,
            "pred_steps": 5,
            "action_steps": 5,
            "latency_steps": 0,
            "action_alignment": "future",
        },
    }
    runtime = evaluation_runtime_config(original, "eager")
    assert runtime == original
    assert runtime is not original
