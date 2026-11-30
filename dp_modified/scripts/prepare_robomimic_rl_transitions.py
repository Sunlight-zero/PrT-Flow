"""Prepare episode-safe one-step transitions from official Robomimic HDF5."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from dp_modified.core.numpy_types import NumpyArray, NumpyMemmap
from dp_modified.data.offline_transitions import (
    OFFLINE_TRANSITION_SCHEMA,
    OfflineTransitionManifest,
    load_offline_transition_source,
    sha256_file,
    write_manifest,
)


DEFAULT_LOW_DIM_KEYS = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
)


def prepare_transitions(
    dataset_path: Path,
    output_dir: Path,
    *,
    task_name: str,
    low_dim_keys: tuple[str, ...] = DEFAULT_LOW_DIM_KEYS,
) -> Path:
    """Stream HDF5 demonstrations into an atomic v2 primitive source.

    Args:
        dataset_path: Official HDF5 containing ``data/demo_*/obs`` and actions.
        output_dir: New or reusable destination for v2 ``.npy`` files and manifest.
        task_name: Human-readable task/environment identity recorded in provenance.
        low_dim_keys: Ordered fields flattened and concatenated into state ``(D,)``.

    Returns:
        Absolute path to the verified ``manifest.json``.
    """

    dataset_path = dataset_path.resolve()
    if not dataset_path.is_file() or not task_name or not low_dim_keys:
        raise ValueError("Robomimic preparation requires a dataset, task name, and lowdim keys.")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(dataset_path, "r") as dataset:
        if "data" not in dataset:
            raise ValueError("Robomimic HDF5 is missing data group.")
        demos = sorted(dataset["data"].keys(), key=_demo_sort_key)
        if not demos:
            raise ValueError("Robomimic HDF5 has no demonstrations.")
        lengths = [int(dataset[f"data/{name}/actions"].shape[0]) for name in demos]
        if any(length < (1 if "next_obs" in dataset[f"data/{name}"] else 2) for name, length in zip(demos, lengths, strict=True)):
            raise ValueError("Every Robomimic demo must contain at least one paired transition.")
        first_state = _state_rows(dataset[f"data/{demos[0]}"], low_dim_keys, slice(0, 1))
        state_dim = int(first_state.shape[1])
        action_dim = int(dataset[f"data/{demos[0]}/actions"].shape[1])
        widths = [length if "next_obs" in dataset[f"data/{name}"] else length - 1 for name, length in zip(demos, lengths, strict=True)]
        count = sum(widths)
        temporary_paths = {name: output_dir / f".{name.replace('.', '_')}.npy.tmp" for name in _FIELD_SHAPES}
        arrays = _open_temporary_arrays(temporary_paths, count, state_dim, action_dim)
        cursor = 0
        episode_cursor = 0
        try:
            for demo_name, length, width in zip(demos, lengths, widths, strict=True):
                demo = dataset[f"data/{demo_name}"]
                states = _state_rows(demo, low_dim_keys, slice(0, length))
                next_states = _state_rows(demo, low_dim_keys, slice(0, length), group="next_obs") if "next_obs" in demo else states[1:]
                actions = np.asarray(demo["actions"][:width], dtype=np.float32)
                if actions.shape != (width, action_dim) or not np.isfinite(actions).all():
                    raise ValueError(f"Robomimic demo {demo_name!r} actions must be finite with shape {(width, action_dim)}.")
                if states.shape != (length, state_dim) or next_states.shape != (width, state_dim):
                    raise ValueError(f"Robomimic demo {demo_name!r} observations do not align with actions.")
                rewards = _scalar_rows(demo, "rewards", width)
                source_dones = _scalar_rows(demo, "dones", width)
                if not np.all((source_dones == 0) | (source_dones == 1)):
                    raise ValueError(f"Robomimic demo {demo_name!r} dones must be binary.")
                terminated = source_dones.astype(bool)
                # Dones can remain true for multiple post-success frames in
                # Robomimic demonstrations. Every recorded done is an episode
                # boundary for the v2 episode-safe replay contract. A demo's
                # last usable transition is truncated when no success is stored.
                truncated = np.zeros_like(terminated)
                truncated[-1] = not terminated[-1]
                boundaries = terminated | truncated
                rows = slice(cursor, cursor + width)
                arrays["observations.state"][rows] = states[:width]
                arrays["actions"][rows] = actions
                arrays["rewards"][rows] = rewards
                arrays["bootstrap_masks"][rows] = (~terminated).astype(np.float32)
                arrays["terminated"][rows] = terminated
                arrays["truncated"][rows] = truncated
                local_ids = np.cumsum(np.concatenate(([0], boundaries[:-1].astype(np.int64))))
                starts = np.maximum.accumulate(np.where(np.concatenate(([True], boundaries[:-1])), np.arange(width), 0))
                arrays["episode_ids"][rows] = episode_cursor + local_ids
                arrays["steps_in_episode"][rows] = np.arange(width, dtype=np.int64) - starts
                episode_cursor += int(local_ids[-1]) + 1
                arrays["next_observations.state"][rows] = next_states
                cursor += width
            if cursor != count:
                raise AssertionError("Robomimic transition count changed during preparation.")
            for array in arrays.values():
                array.flush()
        finally:
            arrays.clear()
    field_paths: dict[str, str] = {}
    field_hashes: dict[str, str] = {}
    for name, temporary in temporary_paths.items():
        destination = output_dir / f"{name}.npy"
        temporary.replace(destination)
        field_paths[name] = destination.name
        field_hashes[name] = sha256_file(destination)
    manifest = OfflineTransitionManifest(
        schema=OFFLINE_TRANSITION_SCHEMA,
        dataset_selector=f"robomimic-{task_name}-mh-low_dim_v141",
        environment=f"robomimic:{task_name}",
        count=count,
        shapes={
            "observations.state": (count, state_dim),
            "actions": (count, action_dim),
            "rewards": (count,),
            "bootstrap_masks": (count,),
            "terminated": (count,),
            "truncated": (count,),
            "episode_ids": (count,),
            "steps_in_episode": (count,),
            "next_observations.state": (count, state_dim),
        },
        dtypes={name: str(arrays_dtype) for name, arrays_dtype in _manifest_dtypes(field_paths).items()},
        source_hashes=field_hashes,
        relabel_tool="robomimic_hdf5_native_rewards_v2",
        action_clip_epsilon=0.0,
        fields={name: field_paths[name] for name in _SCALAR_FIELDS},
        observation_fields={"state": field_paths["observations.state"]},
        next_observation_fields={"state": field_paths["next_observations.state"]},
        transition_unit="environment_step",
        action_coordinates="environment",
        metadata={
            "raw_dataset_path": str(dataset_path),
            "raw_dataset_sha256": sha256_file(dataset_path),
            "task_name": task_name,
            "low_dim_keys": list(low_dim_keys),
            "demo_count": len(demos),
            "sequence_semantics": "episode_safe",
            "terminal_policy": "native dones retained; unsuccessful demo boundary truncated with bootstrap",
            "episode_coordinates": "split after each stored done and each demo boundary, including post-success frames",
            "next_observation_policy": "native next_obs when present; otherwise shift obs and omit unpaired last row",
        },
    )
    manifest_path = output_dir / "manifest.json"
    write_manifest(manifest_path, manifest)
    load_offline_transition_source(manifest_path, verify_hashes=True)
    return manifest_path


_FIELD_SHAPES = {
    "observations.state",
    "actions",
    "rewards",
    "bootstrap_masks",
    "terminated",
    "truncated",
    "episode_ids",
    "steps_in_episode",
    "next_observations.state",
}

_SCALAR_FIELDS = {
    "actions",
    "rewards",
    "bootstrap_masks",
    "terminated",
    "truncated",
    "episode_ids",
    "steps_in_episode",
}


def _open_temporary_arrays(
    paths: dict[str, Path], count: int, state_dim: int, action_dim: int
) -> dict[str, NumpyMemmap]:
    """Create fixed-shape float32 memmaps for streaming preparation."""

    shapes = {
        "observations.state": (count, state_dim),
        "actions": (count, action_dim),
        "rewards": (count,),
        "bootstrap_masks": (count,),
        "terminated": (count,),
        "truncated": (count,),
        "episode_ids": (count,),
        "steps_in_episode": (count,),
        "next_observations.state": (count, state_dim),
    }
    dtypes = {name: (np.bool_ if name in {"terminated", "truncated"} else np.int64 if name in {"episode_ids", "steps_in_episode"} else np.float32) for name in paths}
    return {name: np.lib.format.open_memmap(path, mode="w+", dtype=dtypes[name], shape=shapes[name]) for name, path in paths.items()}


def _manifest_dtypes(paths: dict[str, str]) -> dict[str, str]:
    """Return v2 dtype metadata for named prepared arrays."""

    return {
        name: "bool" if name in {"terminated", "truncated"} else "int64" if name in {"episode_ids", "steps_in_episode"} else "float32"
        for name in paths
    }


def _state_rows(  # type: ignore[explicit-any]  # private h5py adapter boundary
    demo: h5py.Group, keys: tuple[str, ...], selection: slice, *, group: str = "obs"
) -> NumpyArray:
    """Read ordered HDF5 state fields.

    Args:
        demo: Raw data/demo_* HDF5 group.
        keys: Ordered observation field names to concatenate.
        selection: Shared row slice for each field.
        group: Native obs or next_obs group name.

    Returns:
        Finite float32 state array shaped (N,D), with D the summed field width.
    """

    values: list[NumpyArray] = []
    count: int | None = None
    for key in keys:
        field_path = f"{group}/{key}"
        if field_path not in demo:
            raise ValueError(f"Robomimic demo is missing {field_path!r}.")
        value = np.asarray(demo[field_path][selection], dtype=np.float32)
        if value.ndim < 2:
            raise ValueError(f"Robomimic field {key!r} must have shape (N,...).")
        value = value.reshape(value.shape[0], -1)
        if count is None:
            count = value.shape[0]
        elif value.shape[0] != count:
            raise ValueError("Robomimic lowdim fields are not row-aligned.")
        values.append(value)
    state = np.concatenate(values, axis=-1).astype(np.float32, copy=False)
    if not np.isfinite(state).all():
        raise ValueError("Robomimic state contains non-finite values.")
    return state


def _scalar_rows(demo: h5py.Group, key: str, count: int) -> NumpyArray:
    """Read a required scalar field.

    Args:
        demo: Raw data/demo_* HDF5 group.
        key: Native rewards or dones dataset name.
        count: Number of paired transition rows to read.

    Returns:
        Finite float32 values shaped (count,); missing fields are errors.
    """

    if key not in demo:
        raise ValueError(f"Robomimic RL preparation requires native {key!r}.")
    value = np.asarray(demo[key][:count], dtype=np.float32).reshape(-1)
    if value.shape != (count,) or not np.isfinite(value).all():
        raise ValueError(f"Robomimic field {key!r} must be finite with shape {(count,)}.")
    return value


def _demo_sort_key(name: str) -> tuple[int, str]:
    """Sort conventional demo ids numerically."""

    suffix = name.removeprefix("demo_")
    return (int(suffix), name) if suffix.isdigit() else (2**63 - 1, name)


def main() -> None:
    """Parse one official dataset preparation request."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--low-dim-keys", nargs="+", default=list(DEFAULT_LOW_DIM_KEYS))
    args = parser.parse_args()
    print(
        prepare_transitions(
            args.dataset,
            args.output_dir,
            task_name=args.task_name,
            low_dim_keys=tuple(args.low_dim_keys),
        )
    )


if __name__ == "__main__":
    main()
