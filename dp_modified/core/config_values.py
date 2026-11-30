"""Small scalar conversions used after narrowing raw YAML mappings."""

from __future__ import annotations


def config_int(value: object, *, name: str = "config value") -> int:
    """Convert one integer-compatible YAML scalar."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"{name} must be an integer-compatible scalar.")
    return int(value)


def config_float(value: object, *, name: str = "config value") -> float:
    """Convert one float-compatible YAML scalar."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"{name} must be a float-compatible scalar.")
    return float(value)


__all__ = ["config_float", "config_int"]
