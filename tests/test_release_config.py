from pathlib import Path

import pytest

from dp_modified.core.config import load_yaml_config
from dp_modified.core.horizon import Horizon
from dp_modified.experiment.component_factories import build_backbone
from dp_modified.experiment.component_options import parse_backbone_options
from dp_modified.experiment.rl_factory import validate_rl_config
from dp_modified.tasks.registry import build_task
from dp_modified.tasks.robomimic_lowdim import relocate_evaluation_hdf5


@pytest.mark.parametrize(
    "path", sorted(Path("configs").glob("*/*.yaml"))
)
def test_release_rl_recipe_parses_without_opening_assets(path):
    assert validate_rl_config(load_yaml_config(path)).collector.budget.amount > 0


def test_flow_t_parameter_count():
    horizon = Horizon(obs_steps=1, pred_steps=4, action_steps=4, latency_steps=0, action_alignment="future")
    options = parse_backbone_options(
        {"type": "flow_t", "d_model": 128, "num_heads": 4, "num_layers": 2, "ffn_multiplier": 4}
    )
    backbone = build_backbone(options, action_dim=7, global_cond_dim=19, horizon=horizon)
    assert sum(parameter.numel() for parameter in backbone.parameters()) == 556572


def test_robomimic_relocation_preserves_identity_and_checks_hash(tmp_path):
    config = load_yaml_config("configs/can/prt-flow.yaml")
    task = config["environment"]["options"]["task"]
    original = task["options"]
    dataset = tmp_path / "low_dim_v141.hdf5"
    dataset.write_bytes(b"wrong dataset")
    relocated = relocate_evaluation_hdf5(task["type"], original, dataset)
    assert relocated["source"]["dataset_path"] == str(dataset.resolve())
    assert relocated["source"]["dataset_sha256"] == original["source"]["dataset_sha256"]
    assert original["source"]["dataset_path"] == "data/robomimic/can/low_dim_v141.hdf5"
    with pytest.raises(ValueError, match="SHA-256"):
        build_task(task["type"], relocated)
