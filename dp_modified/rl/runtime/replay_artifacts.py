"""Run-owned replay file snapshots and resume-clone transactions.

This module handles byte identity and ownership, never replay layout or learning.
"""

from __future__ import annotations

import fcntl
import hashlib
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from dp_modified.core.checkpoint_types import RLDataPipelineArtifactPayload, RLDataPipelinePayload
from dp_modified.rl.contracts.training import RLDataPipelineArtifact, RLDataPipelineCheckpoint
from dp_modified.rl.runtime.checkpoint import resolve_artifact
from dp_modified.training.checkpoint import load_checkpoint


class ReplayArtifactStore:
    """Own immutable snapshots and one locked writable resume clone per run."""

    def __init__(self, run_dir: Path) -> None:
        """Bind file ownership without creating files.

        Args:
            run_dir: Absolute run root owning snapshot and resume subdirectories.
        Returns:
            None.
        """
        self.run_dir = run_dir
        self.live_directory: Path | None = None
        self.live_lock: BinaryIO | None = None

    @contextmanager
    def prepare_resume(self, checkpoint: RLDataPipelineCheckpoint | None) -> Iterator[RLDataPipelineCheckpoint | None]:
        """Prepare writable replay artifacts, rolling back if owner loading fails.

        Args:
            checkpoint: Validated state and immutable source files, or absent replay.
        Yields:
            Original state with byte-exact writable copies, or unchanged embedded
            state when no external files exist. The lifetime lock remains held
            after successful loading until close_live is called.
        """
        if checkpoint is None or not checkpoint.artifacts:
            yield checkpoint
            return
        writable, directory, lock = self._copy_pipeline_artifacts(checkpoint.artifacts, destination=self.run_dir)
        try:
            yield RLDataPipelineCheckpoint(state=dict(checkpoint.state), artifacts=writable)
        except BaseException:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
            shutil.rmtree(directory, ignore_errors=True)
            raise
        self.live_directory = directory
        self.live_lock = lock

    def close_live(self, *, delete: bool) -> None:
        """Release a clone after its owner closes all memmaps; optionally reap it.

        Args:
            delete: True only when final checkpoint or pre-fit cleanup permits deletion.
        Returns:
            None. A deletion failure retains the lock so cleanup can be retried.
        """
        if self.live_lock is None:
            return
        if delete and self.live_directory is not None:
            shutil.rmtree(self.live_directory, ignore_errors=False)
            self.live_directory = None
        fcntl.flock(self.live_lock.fileno(), fcntl.LOCK_UN)
        self.live_lock.close()
        self.live_lock = None

    def cleanup_unreferenced_snapshots(self) -> None:
        """Delete only snapshot units not referenced by any retained checkpoint."""

        snapshot_root = (self.run_dir / "replay_checkpoints").resolve()
        if not snapshot_root.is_dir():
            return
        referenced: set[Path] = set()
        try:
            for checkpoint_path in (self.run_dir / "checkpoints").glob("*.pt"):
                payload = load_checkpoint(checkpoint_path)
                pipeline = payload.get("data_pipeline_state")
                if not isinstance(pipeline, Mapping):
                    continue
                artifacts = pipeline.get("artifacts")
                if not isinstance(artifacts, Mapping):
                    raise ValueError("retained checkpoint has malformed pipeline artifacts.")
                for descriptor in artifacts.values():
                    if not isinstance(descriptor, Mapping):
                        raise ValueError("retained checkpoint has malformed pipeline artifact descriptor.")
                    reference = descriptor.get("path")
                    if not isinstance(reference, str) or not reference:
                        raise ValueError("retained checkpoint has malformed pipeline artifact reference.")
                    artifact = (self.run_dir / reference).resolve()
                    if artifact.parent.parent == snapshot_root:
                        referenced.add(artifact.parent)
        except (FileNotFoundError, RuntimeError, TypeError, ValueError):
            # A foreign/corrupt retained checkpoint makes liveness ambiguous;
            # preserve every snapshot rather than risk deleting referenced data.
            return
        for directory in snapshot_root.iterdir():
            resolved = directory.resolve()
            if directory.is_dir() and resolved not in referenced:
                self.remove_snapshot(resolved)


    def remove_snapshot(self, directory: Path) -> None:
        """Remove one validated direct child of this run's snapshot root."""

        snapshot_root = (self.run_dir / "replay_checkpoints").resolve()
        resolved = directory.resolve()
        if resolved.parent != snapshot_root:
            raise ValueError(f"refusing to remove non-snapshot directory: {resolved}")
        shutil.rmtree(resolved, ignore_errors=False)


    def snapshot(
        self,
        checkpoint: RLDataPipelineCheckpoint,
        *,
        checkpoint_name: str,
        run_step: int,
    ) -> RLDataPipelineCheckpoint:
        """Copy mutable replay files into a checkpoint-owned immutable unit.

        Args:
            checkpoint: Pipeline metadata and live run-local replay artifacts.
            checkpoint_name: Checkpoint filename used only as a readable
                snapshot-directory prefix.
            run_step: Committed lifecycle coordinate used in the directory prefix.

        Returns:
            The unchanged pipeline state paired with copied artifact paths.
            Every save receives a unique directory, so a later live-ring write
            cannot invalidate an earlier checkpoint.
        """

        if not checkpoint.artifacts:
            return checkpoint
        stem = Path(checkpoint_name).stem
        snapshot_root = self.run_dir / "replay_checkpoints"
        snapshot_root.mkdir(parents=True, exist_ok=True)
        directory = Path(
            tempfile.mkdtemp(
                prefix=f"{stem}_run{run_step:08d}_",
                dir=snapshot_root,
            )
        )
        copied: dict[str, RLDataPipelineArtifact] = {}
        try:
            for index, (key, artifact) in enumerate(sorted(checkpoint.artifacts.items())):
                if not _valid_artifact_key(key):
                    raise ValueError(f"invalid pipeline artifact key: {key!r}")
                if artifact.copy_mode != "byte_exact":
                    raise ValueError(f"unsupported pipeline copy mode for {key!r}.")
                source = artifact.path.resolve()
                if source != self.run_dir and self.run_dir not in source.parents:
                    raise ValueError(f"pipeline artifact escapes run directory: {source}")
                if not source.is_file():
                    raise FileNotFoundError(f"pipeline artifact does not exist: {source}")
                source_hash = _file_sha256(source)
                if artifact.sha256 is not None and artifact.sha256 != source_hash:
                    raise ValueError(f"pipeline artifact hash mismatch for {key!r}.")
                target = directory / f"{index:04d}{source.suffix}"
                shutil.copyfile(source, target)
                target_hash = _file_sha256(target)
                if source_hash != target_hash:
                    raise IOError("pipeline snapshot artifact hash changed while copying")
                copied[key] = RLDataPipelineArtifact(
                    path=target.resolve(), copy_mode="byte_exact", sha256=target_hash
                )
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return RLDataPipelineCheckpoint(state=dict(checkpoint.state), artifacts=copied)


    def serialize(self, checkpoint: RLDataPipelineCheckpoint) -> RLDataPipelinePayload:
        """Validate artifact ownership and convert refs to run-relative paths.

        Args:
            checkpoint: Pipeline state plus named artifact paths owned by the
                current run directory.

        Returns:
            Embedded schema-2 pipeline mapping with hashed artifact descriptors.

        Raises:
            ValueError: If an artifact name, copy mode, hash, or path is invalid.
            FileNotFoundError: If an advertised artifact is not a file.
        """

        artifacts: dict[str, RLDataPipelineArtifactPayload] = {}
        for key, artifact in checkpoint.artifacts.items():
            if not _valid_artifact_key(key):
                raise ValueError(f"invalid pipeline artifact key: {key!r}")
            if artifact.copy_mode != "byte_exact":
                raise ValueError(f"unsupported pipeline copy mode for {key!r}.")
            path = artifact.path.resolve()
            if path != self.run_dir and self.run_dir not in path.parents:
                raise ValueError(f"pipeline artifact escapes run directory: {path}")
            if not path.is_file():
                raise FileNotFoundError(f"pipeline artifact does not exist: {path}")
            digest = _file_sha256(path)
            if artifact.sha256 != digest:
                raise ValueError(f"pipeline artifact {key!r} must carry its current SHA-256.")
            artifacts[key] = {
                "path": str(path.relative_to(self.run_dir)),
                "copy_mode": "byte_exact",
                "sha256": digest,
            }
        return RLDataPipelinePayload(
            schema_version=2,
            state=dict(checkpoint.state),
            artifacts=artifacts,
        )


    def resolve(
        self,
        value: object,
        *,
        source_root: Path,
        required: bool,
    ) -> RLDataPipelineCheckpoint | None:
        """Purely validate serialized pipeline metadata and artifact hashes.

        Args:
            value: Embedded schema-2 checkpoint payload or ``None``.
            source_root: Checkpoint run root for safe relative resolution.
            required: Whether the run requires a replay payload.

        Returns:
            Resolved read-only artifacts without loading or copying replay.

        Raises:
            ValueError: If schema, paths, modes, or hashes are incompatible.
        """

        if value is None:
            if required:
                raise ValueError("checkpoint is configured to save replay but contains no pipeline state.")
            return None
        if not isinstance(value, Mapping):
            raise ValueError("RL data_pipeline_state has invalid schema.")
        expected_keys = {"schema_version", "state", "artifacts"}
        if set(value) != expected_keys or value.get("schema_version") != 2:
            raise ValueError("RL embedded data-pipeline schema must be exact schema 2.")
        state = value.get("state")
        artifacts = value.get("artifacts")
        if not isinstance(state, Mapping) or not isinstance(artifacts, Mapping):
            raise ValueError("RL data-pipeline artifact must contain state and artifacts mappings.")
        resolved: dict[str, RLDataPipelineArtifact] = {}
        for key, descriptor in artifacts.items():
            if not isinstance(key, str) or not _valid_artifact_key(key):
                raise ValueError(f"invalid RL pipeline artifact key: {key!r}")
            if not isinstance(descriptor, Mapping) or set(descriptor) != {"path", "copy_mode", "sha256"}:
                raise ValueError(f"RL pipeline artifact descriptor for {key!r} is invalid.")
            path = descriptor.get("path")
            mode = descriptor.get("copy_mode")
            digest = descriptor.get("sha256")
            if mode != "byte_exact" or not isinstance(path, str) or not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
                raise ValueError(f"RL pipeline artifact descriptor for {key!r} is invalid.")
            source = resolve_artifact(source_root, path)
            if _file_sha256(source) != digest:
                raise ValueError(f"RL pipeline artifact hash mismatch for {key!r}.")
            resolved[key] = RLDataPipelineArtifact(
                path=source, copy_mode="byte_exact", sha256=digest
            )
        return RLDataPipelineCheckpoint(state=dict(state), artifacts=resolved)


    def _copy_pipeline_artifacts(
        self,
        artifacts: Mapping[str, RLDataPipelineArtifact],
        *,
        destination: Path,
    ) -> tuple[dict[str, RLDataPipelineArtifact], Path, BinaryIO]:
        """Transactionally clone a resumed pipeline into writable run storage.

        Every artifact is copied byte-for-byte into an internal numeric name.
        Replay layout interpretation belongs to the owning algorithm and is
        deliberately absent from this shared transaction.

        Args:
            artifacts: Resolved, hashed artifact descriptors.
            destination: New run root that will own the copied artifacts.

        Returns:
            Named absolute paths for the writable copies and their unique
            owning directory, plus the already-held lifetime lock. The lock is
            acquired before publishing ``live_*``, so a concurrent reaper can
            never observe an unlocked current clone. Checkpoint-owned source
            artifacts are never opened writable, including for same-root
            resume.
        """

        resume_root = destination / "replay_resume"
        resume_root.mkdir(parents=True, exist_ok=True)
        self._reap_closed_resume_directories(resume_root)
        staging = Path(tempfile.mkdtemp(prefix=".staging_", dir=resume_root))
        live = resume_root / f"live_{staging.name.removeprefix('.staging_')}"
        live_lock: BinaryIO | None = None
        try:
            output_paths: dict[str, Path] = {}
            output_hashes: dict[str, str] = {}
            for index, (key, artifact) in enumerate(sorted(artifacts.items())):
                source = artifact.path.resolve()
                if artifact.copy_mode != "byte_exact" or not source.is_file():
                    raise ValueError(f"pipeline artifact {key!r} is not a byte-exact regular file.")
                source_hash = _file_sha256(source)
                if artifact.sha256 != source_hash:
                    raise ValueError(f"pipeline artifact hash mismatch for {key!r}.")
                target = staging / f"{index:04d}{source.suffix}"
                shutil.copyfile(source, target)
                target_hash = _file_sha256(target)
                if target_hash != source_hash:
                    raise IOError(f"pipeline artifact target hash mismatch for {key!r}.")
                output_paths[key] = target
                output_hashes[key] = target_hash
            live_lock = self._lock_resume_live_directory(staging)
            staging.replace(live)
        except BaseException:
            if live_lock is not None:
                fcntl.flock(live_lock.fileno(), fcntl.LOCK_UN)
                live_lock.close()
            shutil.rmtree(staging, ignore_errors=True)
            shutil.rmtree(live, ignore_errors=True)
            raise
        assert live_lock is not None
        return (
            {
                key: RLDataPipelineArtifact(
                    path=(live / path.name).resolve(),
                    copy_mode="byte_exact",
                    sha256=output_hashes[key],
                )
                for key, path in output_paths.items()
            },
            live.resolve(),
            live_lock,
        )


    @staticmethod
    def _lock_resume_live_directory(directory: Path) -> BinaryIO:
        """Acquire and retain an exclusive lifetime lock for one live clone."""

        handle = (directory / ".active.lock").open("a+b")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            handle.close()
            raise
        return handle


    @staticmethod
    def _reap_closed_resume_directories(resume_root: Path) -> None:
        """Remove only historical live clones whose owner lock is released."""

        for directory in resume_root.glob("live_*"):
            if not directory.is_dir():
                continue
            try:
                handle = (directory / ".active.lock").open("a+b")
            except FileNotFoundError:
                continue
            try:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                shutil.rmtree(directory, ignore_errors=False)
            finally:
                handle.close()



def _file_sha256(path: Path) -> str:
    """Hash one pipeline artifact without loading it into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _valid_artifact_key(value: object) -> bool:
    """Validate the finite artifact-key grammar shared by runtime schemas."""

    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) is not None
