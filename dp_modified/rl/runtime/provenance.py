"""Canonical comparison of parsed environment-owner semantics."""

from __future__ import annotations

from dp_modified.envs.semantics import EnvironmentSemanticDescriptor, parse_environment_semantics


def verify_environment_semantics_hash(
    stored_hash: object, stored_semantics: object, current: EnvironmentSemanticDescriptor,
) -> str:
    """Bind the checkpoint's finite owner descriptor to the current environment.

    Args:
        stored_hash: Canonical environment semantics SHA from the public envelope.
        stored_semantics: Serialized fixed descriptor supplied by its producer.
        current: Parsed descriptor supplied by the current environment owner.
    Returns:
        Verified SHA; malformed evidence and behavior changes fail before loading state.
    """
    embedded = parse_environment_semantics(stored_semantics)
    checkpoint_hash = embedded.sha256()
    if stored_hash != checkpoint_hash:
        raise ValueError("checkpoint environment_semantics_sha256 does not match its descriptor.")
    if current.sha256() != checkpoint_hash:
        raise ValueError("resume environment semantics differ from the checkpoint.")
    return checkpoint_hash
