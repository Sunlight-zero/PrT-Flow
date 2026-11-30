"""Checkpoint helpers for the new training stack."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from dataclasses import dataclass, field
import re
from typing import Literal, Mapping

import torch

from dp_modified.core.checkpoint_types import CheckpointPayload, parse_checkpoint_payload
from dp_modified.core.config_values import config_int


def validate_alignment_compatibility(
    current_config: Mapping[str, object],
    checkpoint_config: object,
) -> None:
    """Require identical future-action horizons before loading IL weights.

    Args:
        current_config: Resolved runtime config containing a complete horizon.
        checkpoint_config: Deserialized checkpoint config object.

    Returns:
        ``None`` when both configs declare the same future-action horizon.

    Raises:
        ValueError: If either config is legacy/partial or their horizon values
            differ.
    """

    current_horizon = _horizon_mapping(current_config, "current config")
    if current_horizon.get("action_alignment") != "future":
        raise ValueError(
            "Current config must declare horizon.action_alignment='future'; "
            "observation-aligned runtime semantics are not supported."
        )
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError(
            "Checkpoint is missing a resolved config with "
            "horizon.action_alignment='future'; old observation-aligned "
            "checkpoints require their historical runtime."
        )
    saved_horizon = _horizon_mapping(checkpoint_config, "checkpoint config")
    if saved_horizon.get("action_alignment") != "future":
        raise ValueError(
            "Checkpoint horizon.action_alignment is missing or is not 'future'; "
            "old observation-aligned checkpoints cannot be safely loaded."
        )
    horizon_keys = ("obs_steps", "pred_steps", "action_steps", "latency_steps")
    missing = [key for key in horizon_keys if key not in current_horizon]
    missing.extend(f"checkpoint.{key}" for key in horizon_keys if key not in saved_horizon)
    if missing:
        raise ValueError(
            "Future-action checkpoint compatibility requires a complete horizon "
            f"signature; missing {', '.join(missing)}."
        )
    current_signature = {
        key: config_int(current_horizon[key], name=f"horizon.{key}") for key in horizon_keys
    }
    saved_signature = {
        key: config_int(saved_horizon[key], name=f"checkpoint.horizon.{key}")
        for key in horizon_keys
    }
    mismatches = [
        key for key in horizon_keys if current_signature[key] != saved_signature[key]
    ]
    if mismatches:
        details = ", ".join(
            f"{key}: current={current_signature[key]}, checkpoint={saved_signature[key]}"
            for key in mismatches
        )
        raise ValueError(
            "Future-action checkpoint horizon signature mismatch; loading these "
            f"weights would change the time contract ({details})."
        )


def _horizon_mapping(config: Mapping[str, object], label: str) -> Mapping[str, object]:
    """Return a config horizon mapping or reject an ambiguous schema."""

    horizon = config.get("horizon")
    if not isinstance(horizon, Mapping):
        raise ValueError(f"{label} is missing a horizon mapping and cannot be aligned safely.")
    return horizon


def save_checkpoint(
    payload: CheckpointPayload | Mapping[str, object],
    path: str | Path,
    formats: list[str] | None = None,
) -> None:
    """Save a checkpoint payload in one or more formats.

    Supported formats:
    - `pt`: full torch payload, default.
    - `ckpt`: same full torch payload with `.ckpt` suffix.
    - `safetensors`: tensor-only state dict sidecar when safetensors is installed.
    """

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    formats = formats or ["pt"]
    if "pt" in formats:
        torch.save(payload, checkpoint_path.with_suffix(".pt"))
    if "ckpt" in formats:
        torch.save(payload, checkpoint_path.with_suffix(".ckpt"))
    if "safetensors" in formats:
        _save_safetensors(payload, checkpoint_path.with_suffix(".safetensors"))


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> CheckpointPayload:
    """Load a named IL or RL checkpoint payload.

    The raw ``torch.load`` result is the permitted deserialization ``Any``
    boundary. It is parsed as one of the four named schemas before returning.
    """

    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    return parse_checkpoint_payload(payload)


@dataclass
class TopKCheckpointManager:
    """Retain the best task-evaluation checkpoints without trainer config access."""

    directory: Path
    k: int
    mode: Literal["max", "min"]
    monitor_key: str
    entries: list[tuple[float, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.entries = self._rank(self._discover_entries())
        self._prune_files()

    def register(self, score: float, epoch: int, save: Callable[[str], None]) -> None:
        """Save one candidate, remove stale files, and update serializable state."""

        if self.k <= 0:
            self.entries = []
            self._prune_files()
            return
        metric_name = self.monitor_key.replace("/", "_")
        name = f"topk_epoch{epoch:04d}_{metric_name}{score:.3f}.pt"
        ranked = [*self.entries, (score, name)]
        ranked.sort(key=lambda item: item[0], reverse=self.mode == "max")
        retained = ranked[: self.k]
        stale = ranked[self.k :]
        self.entries = retained
        if any(retained_name == name for _, retained_name in retained):
            # Update state before serialization so the model checkpoint includes
            # the ranking entry that selected it.
            save(name)
        for _, stale_name in stale:
            stem = Path(stale_name).stem
            for stale_path in self.directory.glob(f"{stem}.*"):
                stale_path.unlink()
        self._prune_files()

    def state_dict(self) -> list[tuple[float, str]]:
        """Return checkpoint ranking state for resume."""

        return list(self.entries)

    def load_state_dict(self, state: object) -> None:
        """Restore scores only for checkpoints present in this run directory.

        Args:
            state: Serialized ``[(score, basename), ...]`` ranking from a run.

        Returns:
            None. Missing source-run files cannot occupy target ranking slots
            or cause an existing target checkpoint to be pruned.
        """

        if not isinstance(state, list):
            return
        entries = self._discover_entries()
        available = {name for _, name in entries}
        for item in state:
            if isinstance(item, (list, tuple)) and len(item) == 2 and str(item[1]) in available:
                entries.append((float(item[0]), str(item[1])))
        self.entries = self._rank(entries)
        self._prune_files()

    def _rank(self, entries: list[tuple[float, str]]) -> list[tuple[float, str]]:
        by_name = {name: score for score, name in entries}
        ranked = [(score, name) for name, score in by_name.items()]
        ranked.sort(key=lambda item: item[0], reverse=self.mode == "max")
        return ranked[: self.k]

    def _discover_entries(self) -> list[tuple[float, str]]:
        metric_name = re.escape(self.monitor_key.replace("/", "_"))
        pattern = re.compile(rf"^topk_epoch\d+_{metric_name}(-?\d+(?:\.\d+)?)$")
        entries: list[tuple[float, str]] = []
        seen_stems: set[str] = set()
        for path in self.directory.glob("topk_*"):
            if not path.is_file() or path.stem in seen_stems:
                continue
            match = pattern.match(path.stem)
            if match is None:
                continue
            seen_stems.add(path.stem)
            entries.append((float(match.group(1)), f"{path.stem}.pt"))
        return entries

    def _prune_files(self) -> None:
        """Remove top-k files not represented by the retained ranking."""

        retained_stems = {Path(name).stem for _, name in self.entries}
        for path in self.directory.glob("topk_*"):
            if path.is_file() and path.stem not in retained_stems:
                path.unlink()


def _save_safetensors(payload: Mapping[str, object], path: Path) -> None:
    """Save tensor state into a safetensors sidecar when available."""

    try:
        from safetensors.torch import save_file
    except ModuleNotFoundError:
        skipped = path.with_suffix(path.suffix + ".skipped.txt")
        skipped.write_text("safetensors is not installed in this environment.\n", encoding="utf-8")
        return

    tensors: dict[str, torch.Tensor] = {}

    def collect(value: object, prefix: str) -> None:
        """Flatten nested policy transfer mappings into tensor sidecar keys."""

        if isinstance(value, torch.Tensor):
            tensors[prefix] = value.detach().cpu()
            return
        if isinstance(value, Mapping):
            for key, child in value.items():
                if isinstance(key, str):
                    collect(child, f"{prefix}.{key}")

    for section in ("policy_state", "ema_policy_state"):
        collect(payload.get(section), section)
    if tensors:
        save_file(tensors, str(path))
