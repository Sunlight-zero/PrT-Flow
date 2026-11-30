"""Compare fully composed experiment configurations before allocating resources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def configuration_differences(
    baseline: Mapping[str, object], candidate: Mapping[str, object], *, prefix: str = ""
) -> dict[str, tuple[object, object]]:
    """Return exact leaf differences, including missing fields.

    Args:
        baseline: Resolved reference configuration with string mapping keys.
        candidate: Resolved candidate after CLI overrides.
        prefix: Dotted parent path used by recursive mapping comparisons.

    Returns:
        Dotted paths mapped to ``(baseline, candidate)`` values. Lists are atomic;
        missing values use the printable string ``<absent>``.
    """
    differences: dict[str, tuple[object, object]] = {}
    for key in sorted(baseline.keys() | candidate.keys()):
        path = f"{prefix}.{key}" if prefix else key
        left = baseline.get(key, "<absent>")
        right = candidate.get(key, "<absent>")
        if key not in baseline or key not in candidate:
            differences[path] = (left, right)
        elif isinstance(left, Mapping) and isinstance(right, Mapping):
            differences.update(configuration_differences(left, right, prefix=path))
        elif type(left) is not type(right) or left != right:
            differences[path] = (left, right)
    return differences


def require_declared_differences(
    baseline: Mapping[str, object],
    candidate: Mapping[str, object],
    allowed: Sequence[str],
) -> dict[str, tuple[object, object]]:
    """Reject undeclared or stale experiment differences before training.

    Args:
        baseline: Fully composed reference configuration.
        candidate: Fully composed candidate including CLI overrides.
        allowed: Exact dotted leaf paths intended to differ; no wildcards or
            ignored sections. Include operational differences such as ``name``.

    Returns:
        The complete difference mapping when it exactly matches the declaration.

    Raises:
        ValueError: If any difference is undeclared or a declared change is absent.
    """
    differences = configuration_differences(baseline, candidate)
    unexpected = sorted(differences.keys() - set(allowed))
    stale = sorted(set(allowed) - differences.keys())
    if unexpected or stale:
        details = "\n".join(
            f"  {key}: {left!r} -> {right!r}"
            for key, (left, right) in differences.items()
        )
        raise ValueError(
            f"Configuration comparison failed: undeclared={unexpected}, "
            f"declared but unchanged={stale}\n{details}"
        )
    return differences
