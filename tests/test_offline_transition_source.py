"""Neutral prepared-transition source and author compaction tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dp_modified.data.offline_transitions import (
    OFFLINE_TRANSITION_SCHEMA,
    OfflineTransitionManifest,
    OfflineTransitionSource,
    load_offline_transition_source,
    write_manifest,
)
from dp_modified.scripts.prepare_ogbench_rl_transitions import load_regular_source_dataset


def test_regular_ogbench_compaction_matches_source_loader(tmp_path: Path) -> None:
    """Regular source arrays remove terminal rows and shift next observations."""

    raw_path = tmp_path / "raw.npz"
    observations = np.arange(5 * 2, dtype=np.float32).reshape(5, 2)
    actions = np.arange(5, dtype=np.float32).reshape(5, 1)
    terminals = np.asarray([0, 0, 1, 0, 1], dtype=np.float32)
    np.savez(
        raw_path,
        observations=observations,
        actions=actions,
        terminals=terminals,
        qpos=np.arange(5 * 21, dtype=np.float32).reshape(5, 21),
        qvel=np.arange(5 * 21, dtype=np.float32).reshape(5, 21) + 1000.0,
    )
    dataset, _ = load_regular_source_dataset(raw_path)
    assert np.array_equal(dataset["observations"], observations[[0, 1, 3]])
    assert np.array_equal(dataset["next_observations"], observations[[1, 2, 4]])
    assert np.array_equal(dataset["actions"], actions[[0, 1, 3]])
    assert np.array_equal(dataset["terminals"], np.asarray([0, 1, 1], dtype=np.float32))
    assert np.array_equal(dataset["qpos"], np.arange(5 * 21, dtype=np.float32).reshape(5, 21)[[1, 2, 4]])
    assert np.array_equal(
        dataset["qvel"],
        (np.arange(5 * 21, dtype=np.float32).reshape(5, 21) + 1000.0)[[1, 2, 4]],
    )


def test_prepared_source_manifest_reopens_read_only(tmp_path: Path) -> None:
    """Manifest-relative arrays are hash-checked and immutable at the API."""

    arrays = {
        "observations.state": np.zeros((4, 2), dtype=np.float32),
        "actions": np.zeros((4, 1), dtype=np.float32),
        "rewards": np.arange(4, dtype=np.float32),
        "bootstrap_masks": np.ones(4, dtype=np.float32),
        "terminated": np.zeros(4, dtype=bool),
        "truncated": np.zeros(4, dtype=bool),
        "episode_ids": np.zeros(4, dtype=np.int64),
        "steps_in_episode": np.arange(4, dtype=np.int64),
        "next_observations.state": np.ones((4, 2), dtype=np.float32),
    }
    field_paths: dict[str, str] = {}
    hashes: dict[str, str] = {}
    import hashlib

    for name, array in arrays.items():
        path = tmp_path / f"{name}.npy"
        np.save(path, array)
        field_paths[name] = path.name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = OfflineTransitionManifest(
        schema=OFFLINE_TRANSITION_SCHEMA,
        dataset_selector="fixture",
        environment="fixture-env",
        count=4,
        shapes={name: tuple(array.shape) for name, array in arrays.items()},
        dtypes={name: str(array.dtype) for name, array in arrays.items()},
        source_hashes=hashes,
        relabel_tool="fixture",
        action_clip_epsilon=1.0e-5,
        fields={name: field_paths[name] for name in ("actions", "rewards", "bootstrap_masks", "terminated", "truncated", "episode_ids", "steps_in_episode")},
        observation_fields={"state": field_paths["observations.state"]},
        next_observation_fields={"state": field_paths["next_observations.state"]},
        transition_unit="environment_step",
        action_coordinates="environment",
        metadata={},
    )
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, manifest)
    source = load_offline_transition_source(manifest_path)
    assert isinstance(source, OfflineTransitionSource)
    assert source.observations["state"].flags.writeable is False
    assert source.manifest.schema == OFFLINE_TRANSITION_SCHEMA


def test_neutral_source_is_consumable_by_non_algorithm_one_step_reader(tmp_path: Path) -> None:
    """A toy one-step consumer can use the source without importing SAC-Flow."""

    observations = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    actions = np.asarray([[0.1], [0.2]], dtype=np.float32)
    rewards = np.asarray([1.0, -1.0], dtype=np.float32)
    masks = np.asarray([1.0, 0.0], dtype=np.float32)
    terminals = np.asarray([0.0, 1.0], dtype=np.float32)
    next_observations = observations + 1.0
    arrays = {
        "observations.state": observations,
        "actions": actions,
        "rewards": rewards,
        "bootstrap_masks": masks,
        "terminated": terminals.astype(bool),
        "truncated": np.zeros(2, dtype=bool),
        "episode_ids": np.asarray([0, 0], dtype=np.int64),
        "steps_in_episode": np.asarray([0, 1], dtype=np.int64),
        "next_observations.state": next_observations,
    }
    fields: dict[str, str] = {}
    hashes: dict[str, str] = {}
    import hashlib

    for name, array in arrays.items():
        path = tmp_path / f"{name}.npy"
        np.save(path, array)
        fields[name] = path.name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    write_manifest(
        manifest_path,
        OfflineTransitionManifest(
            schema=OFFLINE_TRANSITION_SCHEMA,
            dataset_selector="neutral-consumer-fixture",
            environment="fixture-env",
            count=2,
            shapes={name: tuple(array.shape) for name, array in arrays.items()},
            dtypes={name: str(array.dtype) for name, array in arrays.items()},
            source_hashes=hashes,
            relabel_tool="fixture",
            action_clip_epsilon=1.0e-5,
            fields={name: fields[name] for name in ("actions", "rewards", "bootstrap_masks", "terminated", "truncated", "episode_ids", "steps_in_episode")},
            observation_fields={"state": fields["observations.state"]},
            next_observation_fields={"state": fields["next_observations.state"]},
            transition_unit="environment_step",
            action_coordinates="environment",
            metadata={},
        ),
    )
    source = load_offline_transition_source(manifest_path)

    # This intentionally models a non-algorithm one-step reader: it knows only
    # the neutral source contract and never constructs a task or SAC-Flow.
    rows = [
        (
            source.observations["state"][index],
            source.actions[index],
            source.rewards[index],
            source.bootstrap_masks[index],
            source.terminated[index],
            source.next_observations["state"][index],
        )
        for index in range(len(source))
    ]
    assert len(rows) == 2
    assert np.array_equal(rows[1][0], np.asarray([3.0, 4.0], dtype=np.float32))
    assert float(rows[0][2]) == 1.0
    assert float(rows[1][4]) == 1.0
