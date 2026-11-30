"""Resolve a training resume request into stable run artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResumeSource:
    """Resolved files and directory owned by one interrupted training run."""

    checkpoint_path: Path
    run_dir: Path
    config_path: Path
    requested_directory: bool


def resolve_resume_source(path: str | Path) -> ResumeSource:
    """Resolve a run directory or full-state checkpoint into resume artifacts.

    Args:
        path: Existing run directory, its ``checkpoints`` directory, or a
            checkpoint file. A run directory resumes from
            ``checkpoints/last.pt``.

    Returns:
        Paths to the selected checkpoint, owning run directory, and saved
        resolved configuration.

    Raises:
        FileNotFoundError: If a directory resume lacks ``config.yaml`` or
            ``checkpoints/last.pt``.
    """

    requested = Path(path)
    if requested.is_dir():
        run_dir = requested.parent if requested.name == "checkpoints" else requested
        checkpoint_path = run_dir / "checkpoints" / "last.pt"
        config_path = run_dir / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Resume run directory has no config.yaml: {run_dir}")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Resume run directory has no full-state checkpoints/last.pt: {run_dir}"
            )
        return ResumeSource(
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            config_path=config_path,
            requested_directory=True,
        )

    checkpoint_path = requested
    run_dir = requested.parent.parent if requested.parent.name == "checkpoints" else requested.parent
    return ResumeSource(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        config_path=run_dir / "config.yaml",
        requested_directory=False,
    )
