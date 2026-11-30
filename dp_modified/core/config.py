"""Hydra-backed YAML configuration loading."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import yaml


ConfigDict = dict[str, Any]


def load_yaml_config(path: str | Path) -> ConfigDict:
    """Load a YAML config file, resolving Hydra defaults when present.

    Configurations below a repository ``configs/`` directory are composed
    from that directory, not from their immediate parent. This keeps nested
    files such as ``configs/sac-flow/flow_g_il_smoke.yaml`` able to inherit
    ``/base`` and other root-level defaults while preserving the old behavior
    for standalone YAML files outside ``configs/``.
    """

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    raw = _load_plain_yaml(config_path)
    if "defaults" not in raw:
        return raw
    config_root = _find_config_root(config_path)
    config_dir = str(config_root)
    config_name = config_path.resolve().relative_to(config_root).with_suffix("").as_posix()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=config_name)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise ValueError(f"Top-level YAML object must be a mapping, got {type(resolved).__name__}.")
    return dict(resolved)


def _find_config_root(config_path: Path) -> Path:
    """Return the nearest ancestor named ``configs`` or the file parent.

    Args:
        config_path: YAML path whose resolved ancestors are inspected.

    Returns:
        Absolute config root suitable for Hydra ``initialize_config_dir``.
    """

    resolved = config_path.resolve()
    for parent in (resolved.parent, *resolved.parents):
        if parent.name == "configs":
            return parent
    return resolved.parent


def _load_plain_yaml(config_path: Path) -> ConfigDict:
    """Load one YAML file without resolving Hydra defaults."""

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML object must be a mapping, got {type(data).__name__}.")
    return data


def parse_scalar(value: str) -> Any:
    """Parse a CLI override scalar using YAML's scalar parser."""

    return yaml.safe_load(value)


def set_by_dotted_key(config: ConfigDict, dotted_key: str, value: Any) -> None:
    """Set a nested config value using a dotted key."""

    if not dotted_key:
        raise ValueError("Override key must not be empty.")
    keys = dotted_key.split(".")
    node: ConfigDict = config
    for key in keys[:-1]:
        child = node.get(key)
        if child is None:
            child = {}
            node[key] = child
        if not isinstance(child, dict):
            raise ValueError(f"Cannot set {dotted_key}: {key} is not a mapping.")
        node = child
    node[keys[-1]] = value


def apply_overrides(config: ConfigDict, overrides: list[str]) -> ConfigDict:
    """Return a copy of `config` with Hydra-style dotted overrides applied."""

    resolved = deepcopy(config)
    if not overrides:
        return resolved
    dotlist: list[str] = []
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must use key=value format, got {override!r}.")
        key, raw_value = override.split("=", 1)
        dotlist.append(f"{key.strip()}={raw_value.strip()}")
    merged = OmegaConf.merge(OmegaConf.create(resolved), OmegaConf.from_dotlist(dotlist))
    container = OmegaConf.to_container(merged, resolve=True)
    if not isinstance(container, dict):
        raise ValueError(f"Resolved config must be a mapping, got {type(container).__name__}.")
    return dict(container)


def save_yaml_config(config: Mapping[str, object], path: str | Path) -> None:
    """Save a config dictionary as YAML."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
