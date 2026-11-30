"""World-frame finite differences and stable SO(3) rotation logarithms."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from dp_modified.diagnostics.types import FloatArray, KinematicSample


def rotation_velocity(current: FloatArray, previous: FloatArray, dt_s: float) -> FloatArray:
    """Return world angular velocity using stable axis-angle, including near pi.

    Args: current/previous: SO(3) float64 (3,3). dt_s: Positive interval s.
    Returns: float64 (3,) world-frame angular velocity rad/s.
    """
    if dt_s <= 0:
        raise ValueError("rotation dt must be positive")
    return np.asarray(Rotation.from_matrix(current @ previous.T).as_rotvec() / dt_s, dtype=np.float64)


def finite_difference(samples: list[KinematicSample]) -> tuple[list[FloatArray], list[FloatArray], list[FloatArray], bool]:
    """Differentiate position from initial state, using actual neighboring times.

    Args: samples: Initial and subsequent world positions with increasing s.
    Returns: Velocity, acceleration, jerk arrays; uniform flag. Irregular
        acceleration uses velocity midpoint intervals; irregular jerk omitted.
    """
    if len(samples) < 2:
        return [], [], [], True
    times = np.asarray([sample.time_s for sample in samples])
    dt = np.diff(times)
    if np.any(dt <= 0) or any(sample.position_unit != samples[0].position_unit or sample.position.shape != samples[0].position.shape for sample in samples):
        raise ValueError("kinematic samples require increasing times and consistent shape/unit")
    uniform = bool(np.allclose(dt, dt[0], rtol=1e-9, atol=1e-9))
    position = np.stack([sample.position for sample in samples])
    velocity = np.diff(position, axis=0) / dt[:, None]
    velocity_times = .5 * (times[1:] + times[:-1])
    acceleration = np.diff(velocity, axis=0) / np.diff(velocity_times)[:, None]
    jerk = np.diff(acceleration, axis=0) / dt[0] if uniform else np.empty((0, position.shape[1]))
    return list(velocity), list(acceleration), list(jerk), uniform


def angular_difference(samples: list[KinematicSample | None]) -> tuple[list[FloatArray], list[FloatArray]]:
    """Differentiate contiguous rotations at velocity interval midpoint times.

    Args: samples: Ordered initial/control samples; missing sample or rotation
        interrupts both derivative histories. Returns: World angular velocity
        float64 (3,) rad/s and acceleration (3,) rad/s² over valid consecutive
        intervals; irregular sampling uses actual neighboring midpoint spacing.
    """
    velocities: list[FloatArray] = []
    accelerations: list[FloatArray] = []
    previous: KinematicSample | None = None
    previous_velocity: FloatArray | None = None
    previous_midpoint: float | None = None
    for sample in samples:
        if sample is None or sample.rotation is None:
            previous = None
            previous_velocity = None
            previous_midpoint = None
            continue
        if previous is not None and previous.rotation is not None:
            velocity = rotation_velocity(sample.rotation, previous.rotation, sample.time_s - previous.time_s)
            midpoint = .5 * (sample.time_s + previous.time_s)
            velocities.append(velocity)
            if previous_velocity is not None and previous_midpoint is not None:
                accelerations.append((velocity - previous_velocity) / (midpoint - previous_midpoint))
            previous_velocity, previous_midpoint = velocity, midpoint
        previous = sample
    return velocities, accelerations
