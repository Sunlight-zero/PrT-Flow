"""Small, shared integrity checks for immutable runtime assets."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def parse_sha256(value: object, *, name: str) -> str:
    """Validate and return one lowercase 64-character SHA-256 digest.

    Args:
        value: Candidate digest received from configuration or another
            deserialization boundary.
        name: Human-readable field name used in validation errors.

    Returns:
        The validated lowercase hexadecimal digest.

    Raises:
        ValueError: If ``value`` is not a lowercase 64-character hexadecimal
            string.
    """

    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase 64-character SHA-256 hex string.")
    return value


def sha256_file(path: Path, *, label: str) -> str:
    """Hash one regular file in bounded 1 MiB chunks.

    Args:
        path: File whose bytes are hashed.
        label: Human-readable asset label used in missing-file errors.

    Returns:
        Lowercase hexadecimal SHA-256 digest of the file bytes.

    Raises:
        FileNotFoundError: If ``path`` is not a regular file.
    """

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file_sha256(path: Path, expected: str, *, label: str) -> str:
    """Require a file's SHA-256 digest to match a declared value.

    Args:
        path: File whose bytes are checked.
        expected: Declared lowercase 64-character SHA-256 digest.
        label: Human-readable asset label used in the mismatch error.

    Returns:
        The computed lowercase hexadecimal digest after validation succeeds.

    Raises:
        ValueError: If ``expected`` is malformed or the file digest differs
            from it.
        FileNotFoundError: If ``path`` is not a regular file.
    """

    parsed_expected = parse_sha256(expected, name=f"{label} expected SHA-256")
    actual = sha256_file(path, label=label)
    if actual != parsed_expected:
        resolved = Path(path).expanduser().resolve()
        raise ValueError(
            f"{label} SHA-256 mismatch: expected={parsed_expected}, actual={actual}, path={resolved}"
        )
    return actual
