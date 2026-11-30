"""Mapping-aware, read-only primitive offline transition sources (v2)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import cast

import numpy as np

from dp_modified.core.numpy_types import NumpyArray


OFFLINE_TRANSITION_SCHEMA = "dp_modified.offline_transition_source.v2"
_SCALAR_FIELDS = (
    "actions",
    "rewards",
    "bootstrap_masks",
    "terminated",
    "truncated",
    "episode_ids",
    "steps_in_episode",
)


def _relative_path(value: object, *, name: str) -> str:
    """Validate one manifest-relative, non-traversing file path."""

    if not isinstance(value, str) or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ValueError(f"offline transition {name} path must be relative and stay below the manifest root.")
    return value


@dataclass(frozen=True)
class OfflineTransitionManifest:
    """Provenance and storage metadata for a v2 primitive source."""

    schema: str
    dataset_selector: str
    environment: str
    count: int
    shapes: Mapping[str, tuple[int, ...]]
    dtypes: Mapping[str, str]
    source_hashes: Mapping[str, str]
    relabel_tool: str
    action_clip_epsilon: float
    fields: Mapping[str, str]
    observation_fields: Mapping[str, str]
    next_observation_fields: Mapping[str, str]
    transition_unit: str
    action_coordinates: str
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate fixed manifest vocabulary and path declarations."""

        if self.schema != OFFLINE_TRANSITION_SCHEMA:
            raise ValueError(
                f"unsupported offline transition schema {self.schema!r}; run migrate_offline_transition_source.py for v1."
            )
        if not isinstance(self.count, int) or isinstance(self.count, bool) or self.count <= 0:
            raise ValueError("offline transition manifest count must be a positive integer.")
        if self.transition_unit != "environment_step" or self.action_coordinates != "environment":
            raise ValueError("v2 source requires environment_step/environment coordinates.")
        if not self.observation_fields or set(self.observation_fields) != set(self.next_observation_fields):
            raise ValueError("observation_fields and next_observation_fields must be non-empty with equal keys.")
        if set(self.fields) != set(_SCALAR_FIELDS):
            raise ValueError(f"manifest scalar fields must be exactly {set(_SCALAR_FIELDS)}.")
        expected_array_keys = set(_SCALAR_FIELDS) | {
            f"observations.{key}" for key in self.observation_fields
        } | {f"next_observations.{key}" for key in self.next_observation_fields}
        for name, mapping in (("shapes", self.shapes), ("dtypes", self.dtypes)):
            if set(mapping) != expected_array_keys:
                raise ValueError(
                    f"manifest {name} keys must exactly describe every scalar and observation array."
                )
        # In-memory test and composition-root sources may omit file hashes. A
        # serialized v2 manifest is checked below by ``from_mapping`` and must
        # always carry hashes for every declared array.
        if self.source_hashes and set(self.source_hashes) != expected_array_keys:
            raise ValueError("manifest source_hashes keys must exactly describe every scalar and observation array.")
        for key, shape in self.shapes.items():
            if not isinstance(key, str) or not isinstance(shape, tuple) or not shape or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in shape
            ):
                raise ValueError(f"manifest shape for {key!r} is invalid.")
        for key, dtype in self.dtypes.items():
            if not isinstance(dtype, str) or not dtype:
                raise ValueError(f"manifest dtype for {key!r} is invalid.")
        for key, digest in self.source_hashes.items():
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"manifest source hash for {key!r} is invalid.")
        for mapping_name, mapping in (
            ("fields", self.fields),
            ("observation_fields", self.observation_fields),
            ("next_observation_fields", self.next_observation_fields),
        ):
            for key, path in mapping.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(f"manifest {mapping_name} keys must be non-empty strings.")
                _relative_path(path, name=f"{mapping_name}.{key}")
        declared_paths = tuple(self.fields.values()) + tuple(self.observation_fields.values()) + tuple(
            self.next_observation_fields.values()
        )
        if len(set(declared_paths)) != len(declared_paths):
            raise ValueError("manifest array paths must be unique.")

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible metadata."""

        return {
            "schema": self.schema,
            "dataset_selector": self.dataset_selector,
            "environment": self.environment,
            "count": self.count,
            "shapes": {key: list(value) for key, value in self.shapes.items()},
            "dtypes": dict(self.dtypes),
            "source_hashes": dict(self.source_hashes),
            "relabel_tool": self.relabel_tool,
            "action_clip_epsilon": self.action_clip_epsilon,
            "fields": dict(self.fields),
            "observation_fields": dict(self.observation_fields),
            "next_observation_fields": dict(self.next_observation_fields),
            "transition_unit": self.transition_unit,
            "action_coordinates": self.action_coordinates,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "OfflineTransitionManifest":
        """Parse and validate a v2 JSON manifest."""

        if value.get("schema") != OFFLINE_TRANSITION_SCHEMA:
            raise ValueError("offline transition source is not v2; run migrate_offline_transition_source.py.")
        mappings: dict[str, dict[str, str]] = {}
        for name in ("fields", "observation_fields", "next_observation_fields"):
            raw = value.get(name)
            if not isinstance(raw, Mapping):
                raise ValueError(f"offline transition manifest {name} must be a mapping.")
            mappings[name] = {str(key): _relative_path(path, name=f"{name}.{key}") for key, path in raw.items()}
        raw_shapes = value.get("shapes")
        raw_dtypes = value.get("dtypes")
        raw_hashes = value.get("source_hashes")
        metadata = value.get("metadata", {})
        if not isinstance(raw_shapes, Mapping) or not isinstance(raw_dtypes, Mapping) or not isinstance(raw_hashes, Mapping):
            raise ValueError("offline transition manifest shapes/dtypes/source_hashes must be mappings.")
        if not isinstance(metadata, Mapping):
            raise ValueError("offline transition manifest metadata must be a mapping.")
        shapes: dict[str, tuple[int, ...]] = {}
        for key, raw_shape in raw_shapes.items():
            if not isinstance(key, str) or not isinstance(raw_shape, (list, tuple)) or not all(isinstance(v, int) and v > 0 for v in raw_shape):
                raise ValueError(f"invalid manifest shape for {key!r}.")
            shapes[key] = tuple(raw_shape)
        expected_array_keys = set(_SCALAR_FIELDS) | {
            f"observations.{key}" for key in mappings["observation_fields"]
        } | {f"next_observations.{key}" for key in mappings["next_observation_fields"]}
        if set(raw_shapes) != expected_array_keys or set(raw_dtypes) != expected_array_keys or set(raw_hashes) != expected_array_keys:
            raise ValueError("serialized v2 manifest must describe every scalar and observation array.")
        return cls(
            schema=cast(str, value["schema"]),
            dataset_selector=cast(str, value.get("dataset_selector", "")),
            environment=cast(str, value.get("environment", "")),
            count=cast(int, value["count"]),
            shapes=shapes,
            dtypes={str(key): str(dtype) for key, dtype in raw_dtypes.items()},
            source_hashes={str(key): str(digest) for key, digest in raw_hashes.items()},
            relabel_tool=cast(str, value.get("relabel_tool", "")),
            action_clip_epsilon=float(cast(int | float, value.get("action_clip_epsilon", 0.0))),
            fields=mappings["fields"],
            observation_fields=mappings["observation_fields"],
            next_observation_fields=mappings["next_observation_fields"],
            transition_unit=cast(str, value.get("transition_unit", "")),
            action_coordinates=cast(str, value.get("action_coordinates", "")),
            metadata=dict(metadata),
        )


@dataclass(frozen=True)
class OfflineTransitionSource:
    """Validated v2 primitive rows in environment/task coordinates."""

    observations: Mapping[str, NumpyArray]
    actions: NumpyArray
    rewards: NumpyArray
    bootstrap_masks: NumpyArray
    terminated: NumpyArray
    truncated: NumpyArray
    next_observations: Mapping[str, NumpyArray]
    episode_ids: NumpyArray
    steps_in_episode: NumpyArray
    manifest: OfflineTransitionManifest
    manifest_path: Path | None = None

    def __post_init__(self) -> None:
        """Validate v2 mapping, primitive coordinate, and episode contracts."""

        if self.manifest.schema != OFFLINE_TRANSITION_SCHEMA:
            raise ValueError("OfflineTransitionSource requires schema v2; use migration CLI for v1.")
        if set(self.observations) != set(self.next_observations) or set(self.observations) != set(self.manifest.observation_fields):
            raise ValueError("observation and next-observation key sets must match the manifest.")
        arrays: dict[str, NumpyArray] = {
            "actions": self.actions,
            "rewards": self.rewards,
            "bootstrap_masks": self.bootstrap_masks,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "episode_ids": self.episode_ids,
            "steps_in_episode": self.steps_in_episode,
        }
        count: int | None = None
        all_values: dict[str, NumpyArray] = {
            **arrays,
            **{f"observations.{k}": v for k, v in self.observations.items()},
            **{f"next_observations.{k}": v for k, v in self.next_observations.items()},
        }
        for key, value in all_values.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(f"offline transition field {key!r} must be a NumPy array.")
            if value.ndim == 0 or value.shape[0] <= 0:
                raise ValueError(f"offline transition field {key!r} must have a non-empty leading dimension.")
            if count is None:
                count = int(value.shape[0])
            elif value.shape[0] != count:
                raise ValueError("offline transition fields must have equal leading dimensions.")
            value.flags.writeable = False
        if count != self.manifest.count:
            raise ValueError(f"offline transition count {count} disagrees with manifest {self.manifest.count}.")
        if self.actions.dtype != np.float32 or self.rewards.dtype != np.float32 or self.bootstrap_masks.dtype != np.float32:
            raise ValueError("actions/rewards/bootstrap_masks must be float32.")
        if self.terminated.dtype != np.bool_ or self.truncated.dtype != np.bool_:
            raise ValueError("terminated/truncated must be bool arrays.")
        if self.episode_ids.dtype != np.int64 or self.steps_in_episode.dtype != np.int64:
            raise ValueError("episode_ids/steps_in_episode must be int64 arrays.")
        for key, value in self.observations.items():
            other = self.next_observations[key]
            if value.dtype != np.float32 or other.dtype != np.float32 or value.shape != other.shape or not _all_finite(value) or not _all_finite(other):
                raise ValueError(f"observation field {key!r} must be finite float32 with matching shapes.")
            for prefix, array in (("observations", value), ("next_observations", other)):
                expected_shape = self.manifest.shapes.get(f"{prefix}.{key}")
                expected_dtype = self.manifest.dtypes.get(f"{prefix}.{key}")
                if expected_shape is not None and tuple(array.shape) != expected_shape:
                    raise ValueError(f"manifest shape mismatch for {prefix}.{key!r}.")
                if expected_dtype is not None and str(array.dtype) != expected_dtype:
                    raise ValueError(f"manifest dtype mismatch for {prefix}.{key!r}.")
        if not _all_finite(self.actions) or not _all_finite(self.rewards) or not _all_finite(self.bootstrap_masks):
            raise ValueError("offline transition numeric fields must be finite.")
        if any(np.any((block < 0.0) | (block > 1.0)) for block in (
            self.bootstrap_masks[start:start + 65_536]
            for start in range(0, len(self.bootstrap_masks), 65_536)
        )):
            raise ValueError("bootstrap_masks must be in [0,1].")
        if any(np.any(np.logical_and(self.terminated[start:start + 65_536], self.truncated[start:start + 65_536])) for start in range(0, len(self.terminated), 65_536)):
            raise ValueError("terminated and truncated cannot both be true.")
        self._validate_episode_coordinates()
        for name, value in arrays.items():
            expected = self.manifest.shapes.get(name)
            if expected is not None and tuple(value.shape) != expected:
                raise ValueError(f"manifest shape mismatch for {name!r}.")
            expected_dtype = self.manifest.dtypes.get(name)
            if expected_dtype is not None and str(value.dtype) != expected_dtype:
                raise ValueError(f"manifest dtype mismatch for {name!r}.")
        if self.manifest_path is not None:
            object.__setattr__(self, "manifest_path", Path(self.manifest_path).resolve())

    def _validate_episode_coordinates(self) -> None:
        """Require zero-based contiguous coordinates within each episode."""

        if self.episode_ids[0] < 0 or self.steps_in_episode[0] != 0:
            raise ValueError("episode ids must be non-negative and first step must be zero.")
        for start in range(1, len(self.episode_ids), 65_536):
            stop = min(start + 65_536, len(self.episode_ids))
            same_episode = self.episode_ids[start:stop] == self.episode_ids[start - 1:stop - 1]
            current_steps = self.steps_in_episode[start:stop]
            previous_steps = self.steps_in_episode[start - 1:stop - 1]
            previous_boundary = np.logical_or(self.terminated[start - 1:stop - 1], self.truncated[start - 1:stop - 1])
            if np.any(same_episode & (current_steps != previous_steps + 1)):
                raise ValueError("steps_in_episode must increment by one within an episode.")
            if np.any(~same_episode & ((self.episode_ids[start:stop] <= self.episode_ids[start - 1:stop - 1]) | (current_steps != 0))):
                raise ValueError("episode ids must increase and new episodes must start at step zero.")
            if np.any(~same_episode & ~previous_boundary):
                raise ValueError("a new episode must follow a terminal or truncated row.")
            if np.any(same_episode & previous_boundary):
                raise ValueError("terminal rows must be followed by a new episode.")

    def __len__(self) -> int:
        """Return primitive row count."""

        return self.manifest.count


def _all_finite(array: NumpyArray) -> bool:
    """Validate finite values with at most 65,536 source rows in temporary RAM."""

    return all(bool(np.isfinite(array[start:start + 65_536]).all()) for start in range(0, len(array), 65_536))


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file in bounded chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_offline_transition_source(manifest_path: str | Path, *, verify_hashes: bool = True) -> OfflineTransitionSource:
    """Load and fully validate a v2 source from manifest-relative NumPy files."""

    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"offline transition manifest does not exist: {manifest_file}")
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("offline transition manifest JSON must be an object.")
    manifest = OfflineTransitionManifest.from_mapping(raw)
    root = manifest_file.parent

    def load_array(name: str, reference: str) -> NumpyArray:
        path = (root / _relative_path(reference, name=name)).resolve()
        if root != path and root not in path.parents:
            raise ValueError(f"offline transition field path escapes manifest root: {reference!r}")
        if not path.is_file() or path.suffix != ".npy":
            raise ValueError(f"offline transition field {name!r} must reference an existing .npy file.")
        expected = manifest.source_hashes.get(name)
        if verify_hashes:
            if expected is None or sha256_file(path) != expected:
                raise ValueError(f"offline transition field {name!r} hash mismatch.")
        return cast(NumpyArray, np.load(path, mmap_mode="r", allow_pickle=False))

    scalar = {name: load_array(name, manifest.fields[name]) for name in _SCALAR_FIELDS}
    observations = {key: load_array(f"observations.{key}", path) for key, path in manifest.observation_fields.items()}
    next_observations = {key: load_array(f"next_observations.{key}", path) for key, path in manifest.next_observation_fields.items()}
    return OfflineTransitionSource(
        observations=observations,
        actions=scalar["actions"],
        rewards=scalar["rewards"],
        bootstrap_masks=scalar["bootstrap_masks"],
        terminated=scalar["terminated"],
        truncated=scalar["truncated"],
        next_observations=next_observations,
        episode_ids=scalar["episode_ids"],
        steps_in_episode=scalar["steps_in_episode"],
        manifest=manifest,
        manifest_path=manifest_file,
    )


def write_manifest(path: str | Path, manifest: OfflineTransitionManifest) -> None:
    """Atomically write a validated JSON manifest."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


__all__ = [
    "OFFLINE_TRANSITION_SCHEMA",
    "OfflineTransitionManifest",
    "OfflineTransitionSource",
    "load_offline_transition_source",
    "sha256_file",
    "write_manifest",
]
