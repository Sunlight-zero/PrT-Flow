"""Focused tests for complete policy plus Normalizer transfer state."""

from __future__ import annotations

import hashlib

import pytest
import torch
from torch import nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.horizon import Horizon
from dp_modified.core.types import Condition
from dp_modified.data.normalizer import Normalizer, TensorStats, parse_normalizer_state
from dp_modified.encoders.base import ObservationEncoder
from dp_modified.policy.transfer import (
    build_policy_transfer_state,
    hash_normalizer_state,
    load_module_state,
    load_policy_transfer_state,
)
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.processes.flow_matching import FlowMatchingConfig, FlowMatchingProcess
from dp_modified.experiment.policy_config import PolicyBuildConfig


class _LearnedEncoder(ObservationEncoder):
    """Small learned encoder used to prove encoder parameters transfer."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(3, 4)

    def forward(self, obs, horizon, *, generator=None):
        del horizon, generator
        return Condition(global_cond=self.projection(obs.data["state"][:, -1]))


class _Backbone(ActionBackbone):
    """Minimal parameter-and-buffer backbone with shape-preserving output."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 4))
        self.register_buffer("offset", torch.ones(2))

    def forward(self, trajectory, time, condition, *, extra_times=None):
        del time, extra_times
        assert condition.global_cond is not None
        return trajectory + condition.global_cond[:, :2, None] * self.weight[:, :2].mean() + self.offset.mean()


def _policy() -> VisuomotorPolicy:
    """Construct a complete learned policy with a non-identity normalizer."""

    normalizer = Normalizer(
        obs_stats={
            "state": TensorStats(
                mean=torch.tensor([1.0, 2.0, 3.0]),
                std=torch.tensor([2.0, 2.0, 2.0]),
            )
        },
        action_stats=TensorStats(
            mean=torch.tensor([0.1, 0.2]),
            std=torch.tensor([0.5, 0.6]),
            scale=torch.tensor([0.5, 0.6]),
            offset=torch.tensor([0.1, 0.2]),
        ),
    )
    return VisuomotorPolicy(
        encoder=_LearnedEncoder(),
        backbone=_Backbone(),
        process=FlowMatchingProcess(FlowMatchingConfig(num_inference_steps=2)),
        normalizer=normalizer,
        horizon=Horizon(1, 2, 2, 0, "future"),
        action_dim=2,
    )


def _config() -> PolicyBuildConfig:
    """Return a minimal canonical policy config for hash binding."""

    return PolicyBuildConfig(
        horizon=Horizon(1, 2, 2, 0, "future"),
        encoder={"type": "fixture"},
        backbone={"type": "fixture"},
        process={"type": "fixture"},
    )


def test_exact_round_trip_includes_module_and_normalizer_and_cpu_clones() -> None:
    """All policy components and ordinary Normalizer state survive transfer."""

    source = _policy()
    target = _policy()
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(0.37)
        source.backbone.offset.fill_(4.0)
    state = build_policy_transfer_state(source, _config())
    assert "encoder.projection.weight" in state["module_state"]
    assert "process.betas" not in state["module_state"]
    assert state["normalizer_state"]["obs_stats"]["state"]["mean"].device.type == "cpu"
    result = load_policy_transfer_state(target, _config(), state, strict=True)
    assert result.config_hash_match
    assert result.missing == ()
    assert result.unexpected == ()
    assert result.shape_mismatch == ()
    assert result.action_head_state_sha256 == hashlib.sha256().hexdigest()
    assert torch.equal(target.backbone.offset, torch.full_like(target.backbone.offset, 4.0))
    assert torch.equal(
        target.normalizer.state_dict()["obs_stats"]["state"]["mean"],
        source.normalizer.state_dict()["obs_stats"]["state"]["mean"],
    )


def test_state_is_independent_and_hash_is_content_sensitive() -> None:
    """Returned state does not share storage and changes hash on content edits."""

    source = _policy()
    state = build_policy_transfer_state(source, _config())
    original_hash = hash_normalizer_state(state["normalizer_state"])
    state["module_state"]["encoder.projection.weight"].add_(1.0)
    state["normalizer_state"]["obs_stats"]["state"]["mean"][0] += 1.0
    assert not torch.equal(state["module_state"]["encoder.projection.weight"], source.encoder.projection.weight)
    assert hash_normalizer_state(state["normalizer_state"]) != original_hash


def test_malformed_transfer_has_no_partial_policy_or_normalizer_mutation() -> None:
    """A malformed normalizer is rejected before module tensors are copied."""

    source = _policy()
    target = _policy()
    before_module = {key: value.detach().clone() for key, value in target.state_dict().items()}
    before_normalizer = target.normalizer.state_dict()
    state = build_policy_transfer_state(source, _config())
    state["module_state"]["encoder.projection.weight"].fill_(8.0)
    state["normalizer_state"]["action_stats"]["scale"] = None  # type: ignore[index]
    with pytest.raises(ValueError, match="scale and offset"):
        load_policy_transfer_state(target, _config(), state, strict=True)
    assert all(torch.equal(before_module[key], value) for key, value in target.state_dict().items())
    after_normalizer = target.normalizer.state_dict()
    assert after_normalizer["schema_version"] == before_normalizer["schema_version"]
    assert after_normalizer["obs_stats"].keys() == before_normalizer["obs_stats"].keys()
    for key in before_normalizer["obs_stats"]:
        before_stats = before_normalizer["obs_stats"][key]
        after_stats = after_normalizer["obs_stats"][key]
        for name in ("mean", "std", "scale", "offset"):
            before_value = before_stats[name]
            after_value = after_stats[name]
            assert (before_value is None and after_value is None) or (
                before_value is not None and after_value is not None and torch.equal(before_value, after_value)
            )


def test_nonstrict_loads_compatible_module_and_replaces_complete_normalizer() -> None:
    """Non-strict mode tolerates module/config mismatches only."""

    source = _policy()
    target = _policy()
    state = build_policy_transfer_state(source, _config())
    state["module_state"].pop("backbone.offset")
    state["normalizer_state"]["obs_stats"]["state"]["mean"].fill_(9.0)
    other_config = PolicyBuildConfig(
        horizon=Horizon(1, 2, 2, 0, "future"),
        encoder={"type": "other"},
        backbone={"type": "fixture"},
        process={"type": "fixture"},
    )
    result = load_policy_transfer_state(target, other_config, state, strict=False)
    assert not result.config_hash_match
    assert result.missing == ("backbone.offset",)
    assert torch.equal(
        target.normalizer.obs_stats["state"].mean,
        torch.full_like(target.normalizer.obs_stats["state"].mean, 9.0),
    )


def test_identity_normalizer_state_is_distinct_from_missing_state() -> None:
    """Explicit identity state parses, while missing state is rejected."""

    identity = Normalizer().state_dict()
    parsed = parse_normalizer_state(identity)
    assert parsed["obs_stats"] == {}
    assert parsed["action_stats"] is None
    with pytest.raises(ValueError, match="exact"):
        parse_normalizer_state({"schema_version": 1, "obs_stats": {}})


def test_normalizer_stats_require_all_four_feature_shapes_and_dtypes_to_match() -> None:
    """A valid mean/std pair cannot be combined with unrelated scale/offset."""

    state = _policy().normalizer.state_dict()
    stats = state["obs_stats"]["state"]
    stats["scale"] = torch.ones(2, dtype=torch.float64)
    stats["offset"] = torch.ones(2, dtype=torch.float64)
    with pytest.raises(ValueError, match="mean/std/scale/offset"):
        parse_normalizer_state(state)


@pytest.mark.parametrize("bad_layout", ["sparse", "meta"])
def test_unsupported_source_layout_is_rejected_before_any_transfer_mutation(bad_layout: str) -> None:
    """Sparse/meta source tensors cannot partially load module or normalizer state."""

    source = _policy()
    target = _policy()
    state = build_policy_transfer_state(source, _config())
    keys = sorted(state["module_state"])
    first, second = keys[:2]
    state["module_state"][first].fill_(8.0)
    original_second = state["module_state"][second]
    if bad_layout == "sparse":
        state["module_state"][second] = torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long),
            torch.empty((0,), dtype=original_second.dtype),
            original_second.shape,
        )
    else:
        state["module_state"][second] = torch.empty(
            original_second.shape,
            dtype=original_second.dtype,
            device="meta",
        )
    before_module = {key: value.detach().clone() for key, value in target.state_dict().items()}
    before_normalizer = target.normalizer.state_dict()

    with pytest.raises(ValueError, match="(unsupported layout|meta tensor)"):
        load_policy_transfer_state(target, _config(), state, strict=True)

    assert all(torch.equal(before_module[key], value) for key, value in target.state_dict().items())
    _assert_normalizer_equal(target.normalizer.state_dict(), before_normalizer)


def test_load_module_state_rolls_back_if_commit_copy_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected commit copy error restores every already-copied tensor."""

    source = _policy()
    target = _policy()
    source_state = {key: value.detach().clone() for key, value in source.state_dict().items()}
    keys = sorted(source_state)
    first, second = keys[:2]
    source_state[first].fill_(6.0)
    source_state[second].fill_(7.0)
    before = {key: value.detach().clone() for key, value in target.state_dict().items()}
    failing_pointer = target.state_dict()[second].data_ptr()
    original_copy = torch.Tensor.copy_
    failed = False

    def fail_second_target(self: torch.Tensor, source_tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        """Fail only when the second target tensor enters the commit phase."""

        nonlocal failed
        if self.data_ptr() == failing_pointer and not failed:
            failed = True
            raise RuntimeError("injected commit copy failure")
        return original_copy(self, source_tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_second_target)
    with pytest.raises(RuntimeError, match="injected commit copy failure"):
        load_module_state(target, source_state, strict=True)

    assert all(torch.equal(before[key], value) for key, value in target.state_dict().items())


def test_policy_transfer_rolls_back_module_and_normalizer_on_commit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late module copy failure leaves the complete policy transaction unchanged."""

    source = _policy()
    target = _policy()
    with torch.no_grad():
        source.normalizer.obs_stats["state"].mean.fill_(8.0)
        source.normalizer.action_stats.mean.fill_(9.0)  # type: ignore[union-attr]
        target.normalizer.obs_stats["state"].mean.fill_(-8.0)
        target.normalizer.action_stats.mean.fill_(-9.0)  # type: ignore[union-attr]
    state = build_policy_transfer_state(source, _config())
    before_module = {key: value.detach().clone() for key, value in target.state_dict().items()}
    before_normalizer = target.normalizer.state_dict()
    keys = sorted(state["module_state"])
    failing_pointer = target.state_dict()[keys[1]].data_ptr()
    original_copy = torch.Tensor.copy_
    failed = False

    def fail_once(self: torch.Tensor, source_tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        """Inject one commit-only error while allowing rollback to complete."""

        nonlocal failed
        if self.data_ptr() == failing_pointer and not failed:
            failed = True
            raise RuntimeError("injected policy commit copy failure")
        return original_copy(self, source_tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_once)
    with pytest.raises(RuntimeError, match="injected policy commit copy failure"):
        load_policy_transfer_state(target, _config(), state, strict=True)

    assert all(torch.equal(before_module[key], value) for key, value in target.state_dict().items())
    _assert_normalizer_equal(target.normalizer.state_dict(), before_normalizer)


def _assert_normalizer_equal(left: object, right: object) -> None:
    """Compare nested Normalizer state tensors exactly."""

    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        assert torch.equal(left, right)
        return
    if isinstance(left, dict) and isinstance(right, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_normalizer_equal(left[key], right[key])
        return
    assert left == right
