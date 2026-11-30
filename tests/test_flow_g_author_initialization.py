"""Author construction and historical defaults retain their recorded numerics."""

import hashlib
import math

import pytest
import torch
from torch import nn

from dp_modified.backbones.flow_g import FlowGActionBackbone
from dp_modified.backbones.sac_flow_factory import SACFlowBackboneSpec, build_sac_flow_backbone
from dp_modified.core.horizon import Horizon
from dp_modified.core.types import Condition
from dp_modified.experiment.component_factories import build_backbone
from dp_modified.experiment.component_options import parse_backbone_options


@pytest.mark.parametrize("author,state_hash,rng_hash,expected", [
    (False, "57f16a698a212adb2691db6af483d1bf96cdcb147f29ed2099e05f3beac4dc62",
     "4b4dfd0a8917abf09f924188b0fc5959d51a2cb76e304bdc1c438721a7b33b80",
     [[[-.28218549489974976, -.1253461241722107], [.04658103361725807, -.17997002601623535]],
      [[-.6832807064056396, -.5296216607093811], [-.33908259868621826, -.5637805461883545]]]),
    (True, "7bdd0a6185f294197a9f6b727c15d4ef5f71095107376eee1daebd5f926abed5",
     "29765ec63e3e68ca0632870d24456c2b921e1949626950dcd65d096a4b836472",
     [[[-.039067018777132034, -.09437964111566544], [-.19958536326885223, -.29228517413139343]],
      [[-.44038355350494385, -.4225722551345825], [-.6653455495834351, -.7689581513404846]]]),
])
def test_public_constructor_matches_recorded_default_and_author_oracles(author, state_hash, rng_hash, expected):
    """Oracles come from 8ed7b69 defaults and isolated author commit e530cd0."""
    config = dict(type="flow_g", candidate_hidden_dims=[8, 8], gate_hidden_dim=4)
    if author:
        config.update(initialization="author", gelu_approximate="tanh")
    torch.manual_seed(131)
    model = build_backbone(parse_backbone_options(config), action_dim=2, global_cond_dim=3,
                           horizon=Horizon(1, 2, 2, 0, "future"))
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    assert digest.hexdigest() == state_hash
    assert hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest() == rng_hash
    output = model(torch.arange(8, dtype=torch.float32).reshape(2, 2, 2) / 10,
        torch.tensor([.2, .8]), Condition(global_cond=torch.arange(6, dtype=torch.float32).reshape(2, 3) / 10))
    torch.testing.assert_close(output, torch.tensor(expected), rtol=1e-6, atol=1e-7)
    output.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_author_constructor_distribution_and_unchanged_state_keys():
    """Port the frozen author's distribution and strict state reload assertions."""
    torch.manual_seed(0)
    model = build_sac_flow_backbone(SACFlowBackboneSpec("flow_g", 5, 5, 46,
        initialization="author", gelu_approximate="tanh"))
    assert isinstance(model, FlowGActionBackbone)
    assert sum(parameter.numel() for parameter in model.parameters()) == 863282
    for layer in model.candidate:
        if isinstance(layer, nn.Linear):
            bound = math.sqrt(6 / (layer.in_features + layer.out_features))
            assert layer.weight.abs().max() <= bound
            assert torch.count_nonzero(layer.bias) == 0
        if isinstance(layer, nn.GELU):
            assert layer.approximate == "tanh"
    first, last = model.gate[0], model.gate[2]
    assert isinstance(first, nn.Linear) and isinstance(last, nn.Linear)
    assert first.weight.abs().max() <= 2 / math.sqrt(72) / .87962566103423978
    assert float(first.weight.detach().var()) == pytest.approx(1 / 72, rel=.04)
    assert torch.count_nonzero(first.bias) == torch.count_nonzero(last.weight) == 0
    assert torch.all(last.bias == 5)
    default = FlowGActionBackbone(5, 5, 46)
    assert model.state_dict().keys() == default.state_dict().keys()
    default.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.parametrize("options", [
    {"initialization": "unknown"}, {"gelu_approximate": "unknown"},
    {"type": "flow_t", "initialization": "author"},
    {"type": "flow_t", "gelu_approximate": "tanh"},
    {"stochastic": True, "initialization": "author"},
    {"stochastic": True, "gelu_approximate": "tanh"},
])
def test_invalid_or_unused_author_options_fail_during_parsing(options):
    with pytest.raises(ValueError, match="initialization|gelu_approximate"):
        parse_backbone_options({"type": "flow_g", **options})


@pytest.mark.parametrize("kind,stochastic", [("flow_t", False), ("flow_g", True)])
def test_direct_factory_rejects_unused_author_settings(kind, stochastic):
    with pytest.raises(ValueError, match="chunked Flow-G"):
        SACFlowBackboneSpec(kind, 5, 5, 46, stochastic=stochastic, initialization="author")
