"""Explicit task registry used only at the experiment composition root."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from dp_modified.tasks.base import BaseTask
from dp_modified.tasks.robomimic_lowdim import RobomimicLowdimTask
from dp_modified.tasks.ogbench_lowdim import OGBenchLowdimTask


TASK_FACTORIES: dict[str, Callable[[Mapping[str, object]], BaseTask[object]]] = {
    "robomimic_lowdim": RobomimicLowdimTask,
    "ogbench_lowdim": OGBenchLowdimTask,
}


def build_task(task_type: str, options: Mapping[str, object]) -> BaseTask[object]:
    """Construct a registered task with validated options."""

    try:
        factory = TASK_FACTORIES[task_type]
    except KeyError as error:
        supported = ", ".join(sorted(TASK_FACTORIES))
        raise ValueError(f"Unknown task type {task_type!r}; supported types: {supported}.") from error
    return factory(options)
