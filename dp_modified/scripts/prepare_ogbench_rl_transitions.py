"""Prepare source-compatible OGBench one-step transitions for SAC-Flow."""

from __future__ import annotations

from dp_modified.core.numpy_types import NumpyArray

import argparse
from collections.abc import Mapping
from importlib.metadata import version
from dataclasses import replace
from pathlib import Path

import numpy as np

from dp_modified.data.offline_transitions import (
    OFFLINE_TRANSITION_SCHEMA,
    OfflineTransitionManifest,
    load_offline_transition_source,
    sha256_file,
    write_manifest,
)


def load_regular_source_dataset(raw_path: Path) -> tuple[dict[str, NumpyArray], str]:
    """Load raw NPZ and reproduce the author's regular-transition compaction.

    Args:
        raw_path: Raw OGBench NPZ containing observations, actions, terminals,
            and for single-task relabeling qpos/qvel (when provided).

    Returns:
        ``(dataset, raw_sha256)`` where dataset retains float32 regular
        observations/actions/terminals/next_observations and relabel metadata.

    Raises:
        ValueError: If the raw NPZ does not satisfy the source loader contract.
    """

    if not raw_path.is_file():
        raise FileNotFoundError(f"raw OGBench dataset does not exist: {raw_path}")
    raw_hash = sha256_file(raw_path)
    with np.load(raw_path, allow_pickle=False) as file:
        required = ("observations", "actions", "terminals")
        missing = [name for name in required if name not in file]
        if missing:
            raise ValueError(f"raw OGBench NPZ is missing fields: {missing}")
        dataset: dict[str, NumpyArray] = {
            "observations": np.asarray(file["observations"], dtype=np.float32),
            "actions": np.asarray(file["actions"], dtype=np.float32),
            "terminals": np.asarray(file["terminals"], dtype=np.float32).reshape(-1),
        }
        for name in ("qpos", "qvel", "button_states"):
            if name in file:
                dataset[name] = np.asarray(file[name])
    _validate_raw_arrays(dataset)
    observation_mask = (1.0 - dataset["terminals"]).astype(bool)
    next_observation_mask = np.concatenate(([False], observation_mask[:-1]))
    regular = {
        "next_observations": dataset["observations"][next_observation_mask],
        "observations": dataset["observations"][observation_mask],
        "actions": dataset["actions"][observation_mask],
    }
    new_terminals = np.concatenate((dataset["terminals"][1:], np.asarray([1.0], dtype=np.float32)))
    regular["terminals"] = new_terminals[observation_mask].astype(np.float32)
    for name in ("qpos", "qvel", "button_states"):
        if name in dataset:
            regular[name] = dataset[name][next_observation_mask]
    return regular, raw_hash


def prepare_transitions(
    raw_path: Path,
    output_dir: Path,
    *,
    dataset_selector: str,
    environment_name: str,
    action_clip_epsilon: float = 1.0e-5,
    bootstrap_on_truncation: bool = True,
    max_episodes: int | None = None,
) -> Path:
    """Relabel and write one complete prepared transition source.

    Args:
        raw_path: Raw training NPZ for one OGBench single-task selector.
        output_dir: Destination directory for six arrays and ``manifest.json``.
        dataset_selector: Canonical OGBench dataset selector recorded in the
            manifest.
        environment_name: Explicit single-task Gymnasium environment id.
        action_clip_epsilon: Margin for clipping actions to the open interval
            ``(-1, 1)``.

    Returns:
        Absolute path to the atomically written manifest.
    """

    if not 0.0 <= action_clip_epsilon < 1.0:
        raise ValueError("action_clip_epsilon must be in [0,1).")
    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive when provided.")
    dataset, raw_hash = load_regular_source_dataset(raw_path)
    if not {"qpos", "qvel"}.issubset(dataset):
        raise ValueError("single-task OGBench relabeling requires raw qpos and qvel arrays.")
    try:
        import gymnasium
        from ogbench.relabel_utils import relabel_dataset
    except ImportError as error:
        raise RuntimeError("OGBench preparation requires gymnasium and the ogbench package.") from error
    environment = gymnasium.make(environment_name, terminate_at_goal=True)
    try:
        relabel_dataset(environment_name, environment, dataset)
    finally:
        environment.close()
    for name in ("rewards", "masks"):
        if name not in dataset:
            raise ValueError(f"OGBench relabeler did not produce {name!r}.")
    actions = np.clip(
        np.asarray(dataset["actions"], dtype=np.float32),
        -1.0 + action_clip_epsilon,
        1.0 - action_clip_epsilon,
    ).astype(np.float32, copy=False)
    observations = np.asarray(dataset["observations"], dtype=np.float32)
    source_ends = np.asarray(dataset["terminals"], dtype=np.float32).reshape(-1).astype(bool)
    successes = np.asarray(dataset["masks"], dtype=np.float32).reshape(-1) == 0.0
    selected, terminated, truncated = _select_episode_prefixes(source_ends, successes, max_episodes=max_episodes)
    observations = observations[selected]
    actions = actions[selected]
    rewards = np.asarray(dataset["rewards"], dtype=np.float32).reshape(-1)[selected]
    next_observations = np.asarray(dataset["next_observations"], dtype=np.float32)[selected]
    selected_success = successes[selected]
    if not np.array_equal(terminated, selected_success) or np.any(truncated & selected_success):
        raise RuntimeError("successor transition selection produced inconsistent terminal flags.")
    bootstrap_masks = np.ones(len(selected), dtype=np.float32)
    bootstrap_masks[terminated] = 0.0
    if not bootstrap_on_truncation:
        bootstrap_masks[truncated] = 0.0
    done = np.logical_or(terminated, truncated)
    episode_ids = np.cumsum(np.concatenate((np.asarray([0], dtype=np.int64), done[:-1].astype(np.int64))))
    steps = np.zeros_like(episode_ids, dtype=np.int64)
    for index in range(1, len(steps)):
        steps[index] = 0 if episode_ids[index] != episode_ids[index - 1] else steps[index - 1] + 1
    fields = {
        "observations_state": observations,
        "actions": actions,
        "rewards": rewards,
        "bootstrap_masks": bootstrap_masks,
        "terminated": terminated,
        "truncated": truncated,
        "episode_ids": episode_ids,
        "steps_in_episode": steps,
        "next_observations_state": next_observations,
    }
    _validate_prepared_arrays(fields)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    field_paths: dict[str, str] = {}
    field_hashes: dict[str, str] = {}
    for name, array in fields.items():
        path = output_dir / f"{name}.npy"
        _atomic_save_npy(path, array)
        field_paths[name] = path.name
        field_hashes[name] = sha256_file(path)
    try:
        relabel_version = f"ogbench:{version('ogbench')}"
    except ImportError:
        relabel_version = "ogbench:unknown"
    manifest_names = {
        **{name: name for name in ("actions", "rewards", "bootstrap_masks", "terminated", "truncated", "episode_ids", "steps_in_episode")},
        "observations_state": "observations.state",
        "next_observations_state": "next_observations.state",
    }
    manifest = OfflineTransitionManifest(
        schema=OFFLINE_TRANSITION_SCHEMA,
        dataset_selector=dataset_selector,
        environment=environment_name,
        count=int(fields["rewards"].shape[0]),
        shapes={manifest_names[name]: tuple(int(value) for value in array.shape) for name, array in fields.items()},
        dtypes={manifest_names[name]: str(array.dtype) for name, array in fields.items()},
        source_hashes={manifest_names[name]: digest for name, digest in field_hashes.items()},
        relabel_tool=f"{relabel_version}:relabel_dataset:successor_state_v1",
        action_clip_epsilon=float(action_clip_epsilon),
        fields={name: field_paths[name] for name in ("actions", "rewards", "bootstrap_masks", "terminated", "truncated", "episode_ids", "steps_in_episode")},
        observation_fields={"state": field_paths["observations_state"]},
        next_observation_fields={"state": field_paths["next_observations_state"]},
        transition_unit="environment_step",
        action_coordinates="environment",
        metadata={
            "raw_dataset_path": str(raw_path.resolve()),
            "raw_dataset_sha256": raw_hash,
            "regular_compaction": "SAC-FLOW offline-to-online envs/ogbench_utils.py load_dataset compact_dataset=False",
            "qpos_qvel_removed": True,
            "sequence_semantics": "source_physical",
            "reward_state": "successor_s_i_plus_1",
            "success_termination": "first_success_inclusive_drop_tail",
            "bootstrap_on_truncation": bootstrap_on_truncation,
            "max_episodes": max_episodes,
        },
    )
    manifest_path = output_dir / "manifest.json"
    write_manifest(manifest_path, manifest)
    _verify_prepared_source(manifest_path, fields)
    return manifest_path


def _select_episode_prefixes(source_ends: NumpyArray, successes: NumpyArray, *, max_episodes: int | None) -> tuple[NumpyArray, NumpyArray, NumpyArray]:
    """Select each episode through first successor-state success, or timeout."""

    if source_ends.ndim != 1 or successes.ndim != 1 or len(source_ends) != len(successes) or len(source_ends) == 0:
        raise ValueError("source episode ends and successes must be equal nonempty vectors.")
    if not bool(source_ends[-1]):
        raise ValueError("source transitions must end at an explicit episode boundary.")
    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive when provided.")
    ends = np.flatnonzero(source_ends) + 1
    starts = np.concatenate(([0], ends[:-1]))
    if max_episodes is not None:
        starts, ends = starts[:max_episodes], ends[:max_episodes]
    keep = np.zeros(len(source_ends), dtype=bool)
    for start, end in zip(starts, ends, strict=True):
        successful = np.flatnonzero(successes[start:end])
        kept_end = int(start + successful[0] + 1) if len(successful) else int(end)
        keep[int(start) : kept_end] = True
    selected = np.flatnonzero(keep)
    terminated = successes[selected].astype(bool)
    truncated = source_ends[selected].astype(bool) & ~terminated
    return selected, terminated, truncated


def _validate_raw_arrays(dataset: dict[str, NumpyArray]) -> None:
    """Validate raw arrays before applying source compaction."""

    observations, actions, terminals = (dataset[name] for name in ("observations", "actions", "terminals"))
    if observations.ndim != 2 or actions.ndim != 2 or terminals.ndim != 1:
        raise ValueError("raw OGBench observations/actions/terminals must have ranks 2/2/1.")
    if not len(observations) == len(actions) == len(terminals):
        raise ValueError("raw OGBench observation/action/terminal counts differ.")
    if len(observations) == 0 or not np.all(np.isfinite(observations)) or not np.all(np.isfinite(actions)):
        raise ValueError("raw OGBench observations/actions must be non-empty and finite.")


def prepare_sharded_transitions(raw_dir: Path, output_dir: Path, *, dataset_selector: str, environment_name: str, action_clip_epsilon: float = 1.0e-5, bootstrap_on_truncation: bool = True, max_episodes: int | None = None) -> Path:
    """Prepare sorted official training NPZ shards sequentially, one at a time.

    Args:
        raw_dir: Directory containing official NPZ shards; ``*-val.npz`` is
            excluded from RL training sources.
        output_dir: New collection directory for per-shard memmapped v2 arrays.
        dataset_selector: Dataset identity recorded in provenance.
        environment_name: Goal used to relabel every training shard.
        action_clip_epsilon: Open action-bound clipping margin.
        bootstrap_on_truncation: Whether time-limit transitions bootstrap.
        max_episodes: Optional positive episode cap applied to each shard.

    Returns:
        Collection manifest pointing to the first shard and a hash-checked
        ordered rotation list. Preparation memory is bounded by one raw shard,
        runtime sampling memory by one batch; no 100M concatenation is made.
    """

    paths = sorted(path for path in raw_dir.glob("*.npz") if not path.name.endswith("-val.npz"))
    if not paths:
        raise ValueError("no training NPZ shards found in raw_dataset_dir.")
    if output_dir.exists():
        raise FileExistsError(f"collection output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    manifests: list[Path] = []
    for index, path in enumerate(paths):
        manifests.append(prepare_transitions(path, output_dir / f"shard-{index:04d}", dataset_selector=dataset_selector, environment_name=environment_name, action_clip_epsilon=action_clip_epsilon, bootstrap_on_truncation=bootstrap_on_truncation, max_episodes=max_episodes))
    first = load_offline_transition_source(manifests[0]).manifest
    collection = replace(first,
        fields={key: f"shard-0000/{value}" for key, value in first.fields.items()},
        observation_fields={key: f"shard-0000/{value}" for key, value in first.observation_fields.items()},
        next_observation_fields={key: f"shard-0000/{value}" for key, value in first.next_observation_fields.items()},
        metadata={**dict(first.metadata), "rotation_manifests": [str(path.relative_to(output_dir.resolve())) for path in manifests], "rotation_hashes": [sha256_file(path) for path in manifests], "rotation_order": "sorted training NPZ filenames; validation files excluded"},
    )
    manifest_path = output_dir / "manifest.json"
    write_manifest(manifest_path, collection)
    load_offline_transition_source(manifest_path)
    return manifest_path.resolve()


def _validate_prepared_arrays(fields: Mapping[str, NumpyArray]) -> None:
    """Validate final v2 primitive transition contract."""

    count = len(fields["rewards"])
    for name, array in fields.items():
        expected_dtype = np.bool_ if name in {"terminated", "truncated"} else np.int64 if name in {"episode_ids", "steps_in_episode"} else np.float32
        if array.dtype != expected_dtype or len(array) != count:
            raise ValueError(f"prepared field {name!r} has invalid dtype/count.")
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError(f"prepared field {name!r} must be finite.")
    if fields["observations_state"].ndim != 2 or fields["actions"].ndim != 2 or fields["next_observations_state"].ndim != 2:
        raise ValueError("prepared observations/actions/next_observations must be rank 2.")
    if fields["observations_state"].shape != fields["next_observations_state"].shape:
        raise ValueError("prepared observations and next_observations shapes differ.")


def _atomic_save_npy(path: Path, array: NumpyArray) -> None:
    """Write one NumPy file through a temporary sibling and replace it."""

    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, np.asarray(array), allow_pickle=False)
    temporary.replace(path)


def _verify_prepared_source(manifest_path: Path, expected: Mapping[str, NumpyArray]) -> None:
    """Reopen the manifest and compare shapes, finite values, and samples."""

    source = load_offline_transition_source(manifest_path, verify_hashes=True)
    actuals: dict[str, NumpyArray] = {
        "observations_state": source.observations["state"],
        "actions": source.actions,
        "rewards": source.rewards,
        "bootstrap_masks": source.bootstrap_masks,
        "terminated": source.terminated,
        "truncated": source.truncated,
        "episode_ids": source.episode_ids,
        "steps_in_episode": source.steps_in_episode,
        "next_observations_state": source.next_observations["state"],
    }
    for name, expected_array in expected.items():
        actual = actuals[name]
        if tuple(actual.shape) != tuple(expected_array.shape) or actual.dtype != expected_array.dtype:
            raise ValueError(f"prepared source verification failed for {name!r}.")
        if actual.dtype.kind in "f" and not np.all(np.isfinite(actual)):
            raise ValueError(f"prepared source verification found non-finite {name!r}.")
    if source.manifest.count > 0 and not np.array_equal(source.observations["state"][0], expected["observations_state"][0]):
        raise ValueError("prepared source verification first observation differs.")


def main() -> None:
    """Parse preparation arguments and write one prepared source."""

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-dataset", type=Path)
    source.add_argument("--raw-dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-selector", default="cube-triple-play-singletask-task4-v0")
    parser.add_argument("--environment-name", default="cube-triple-singletask-task4-v0")
    parser.add_argument("--action-clip-epsilon", type=float, default=1.0e-5)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--no-bootstrap-on-truncation", action="store_true")
    args = parser.parse_args()
    prepare = prepare_sharded_transitions if args.raw_dataset_dir is not None else prepare_transitions
    manifest = prepare(
        args.raw_dataset_dir if args.raw_dataset_dir is not None else args.raw_dataset,
        args.output_dir,
        dataset_selector=args.dataset_selector,
        environment_name=args.environment_name,
        action_clip_epsilon=args.action_clip_epsilon,
        bootstrap_on_truncation=not args.no_bootstrap_on_truncation,
        max_episodes=args.max_episodes,
    )
    print(manifest)


if __name__ == "__main__":
    main()
