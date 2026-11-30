"""Task-owned content identities for supported dataset assets."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal

from dp_modified.core.file_integrity import sha256_file


@dataclass(frozen=True)
class DatasetAsset:
    """Logical content identity; path locates content, independent of identity."""

    asset_id: str
    kind: Literal["file", "directory"]
    path: Path
    content_sha256: str

    def __post_init__(self) -> None:
        """Validate the finite owner-supplied asset identity.

        Args:
            None; validates fields without opening or hashing content again.
        Returns:
            None after rejecting malformed ids, kinds, paths or digests.
        """
        if not isinstance(self.asset_id, str) or not self.asset_id or self.kind not in {"file", "directory"}:
            raise ValueError("dataset asset requires a nonempty logical id and finite kind.")
        if not isinstance(self.path, Path):
            raise ValueError("dataset asset path must be a Path locator.")
        if not isinstance(self.content_sha256, str) or len(self.content_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.content_sha256):
            raise ValueError("dataset asset content hash must be a SHA-256 digest.")


@dataclass(frozen=True)
class DatasetAssetManifest:
    """Versioned finite set of task-owned data and metadata sources."""

    version: int
    assets: tuple[DatasetAsset, ...]

    def __post_init__(self) -> None:
        """Validate current manifest version and logical id uniqueness.

        Args:
            None; validates the owner-supplied asset set.
        Returns:
            None after rejecting unsupported schemas or duplicate logical ids.
        """
        if isinstance(self.version, bool) or self.version != 1:
            raise ValueError("unsupported dataset asset manifest version.")
        if len({asset.asset_id for asset in self.assets}) != len(self.assets):
            raise ValueError("dataset asset ids must be unique.")

    def identity(self) -> dict[str, str]:
        """Return sorted logical id-to-content hashes, excluding locating paths.

        Args:
            None; consumes this finite asset list.
        Returns:
            Mapping suitable for persisted data provenance; duplicate ids fail.
        """
        result = {asset.asset_id: asset.content_sha256 for asset in self.assets}
        if len(result) != len(self.assets):
            raise ValueError("dataset asset ids must be unique.")
        return dict(sorted(result.items()))


def describe_asset(asset_id: str, path: Path) -> DatasetAsset:
    """Stream file SHA or hash sorted relative directory names and file SHAs.

    Args:
        asset_id: Stable task-owned logical id, independent of storage location.
        path: Existing HDF5/NPZ/metadata file or Zarr directory. All symlinks
            are rejected. Directory files ending .lock or .tmp are ignored as
            transient coordination files; other files, including hidden Zarr
            metadata, participate in the identity.
    Returns:
        Content descriptor excluding absolute directory names from the hash.
    """
    if not asset_id or path.is_symlink():
        raise ValueError("asset id must be nonempty and symlinks are unsupported.")
    if path.is_file():
        return DatasetAsset(asset_id, "file", path, sha256_file(path, label=asset_id))
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = []
    for entry in sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()):
        if entry.is_symlink():
            raise ValueError(f"dataset directory contains unsupported symlink: {entry}")
        if entry.is_file() and not entry.name.endswith((".lock", ".tmp")):
            files.append((entry.relative_to(path).as_posix(), sha256_file(entry, label=asset_id)))
    digest = hashlib.sha256(json.dumps(files, separators=(",", ":")).encode()).hexdigest()
    return DatasetAsset(asset_id, "directory", path, digest)
