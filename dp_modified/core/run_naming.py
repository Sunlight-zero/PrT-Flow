"""Experiment run naming helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re


def build_run_name(config_name: str, *, now: datetime | None = None) -> str:
    """Return `YYYY.MM.DD-HH.MM.SS-<name>` using a filesystem-safe suffix."""

    timestamp = (now or datetime.now()).strftime("%Y.%m.%d-%H.%M.%S")
    suffix = re.sub(r"[^a-z0-9]+", "-", config_name.lower()).strip("-")
    return f"{timestamp}-{suffix or 'run'}"


def resolve_run_dir(
    *,
    output_root: str | Path,
    config_name: str,
    explicit_output_dir: Path | None,
    now: datetime | None = None,
) -> Path:
    """Use an explicit directory or create a timestamped default run path."""

    if explicit_output_dir is not None:
        return explicit_output_dir
    return Path(output_root) / build_run_name(config_name, now=now)
