"""Episode-isolated read-only accumulators with explicit summary reductions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from abc import ABC, abstractmethod
from dataclasses import asdict, replace

import numpy as np

from dp_modified.diagnostics.aggregation import SampleStatistics
from dp_modified.diagnostics.kinematics import angular_difference, finite_difference, rotation_velocity
from dp_modified.diagnostics.registry import FAMILY_REGISTRY, PRODUCTION_CATALOGUE, EpisodeFamilyAccumulator, MetricCatalogue
from dp_modified.diagnostics.types import (
    ActionSemantics, DiagnosticOptions, DiagnosticReport, EpisodeDiagnosticRecord,
    DiagnosticThresholds, EvaluationSplit, Event, FamilyEpisodeResult, InitialStateRecord, KinematicSample, MetricDefinition, PrimitiveStepRecord, Reducer,
)

PREFIX = "eval/diagnostics/"


MetricWriter = Callable[[str, float | int | None, int, str, str], None]
NormWriter = Callable[[str, list[float], str], None]


class BaseEpisodeAccumulator(ABC):
    """Shared episode collection and scalar construction, with no family dispatch."""

    def __init__(self, semantics: ActionSemantics, thresholds: DiagnosticThresholds = DiagnosticThresholds()) -> None:
        """Bind controller semantics/thresholds; return empty episode owner."""
        self.semantics, self.thresholds = semantics, thresholds
        self.initial: InitialStateRecord | None = None
        self.rows: list[PrimitiveStepRecord] = []
        self.definitions: list[MetricDefinition] = []
        self.norm_samples: dict[str, SampleStatistics] = {}

    def reset(self, initial: InitialStateRecord) -> None:
        """Start initial's episode and clear local history; return None."""
        self.initial, self.rows = initial, []
        self.definitions, self.norm_samples = [], {}

    def observe(self, record: PrimitiveStepRecord) -> None:
        """Store executed valid primitive record; return None."""
        if record.valid:
            self.rows.append(record)

    @abstractmethod
    def compute(self, put: MetricWriter, norms: NormWriter, missing: dict[str, str]) -> tuple[tuple[Event, float], ...]:
        """Write family metrics through callbacks; return episode event sequence.

        Args: put: Finite scalar/count/definition writer. norms: Raw norm writer.
            missing: Owned missing-reason output. Returns: Ordered event/time(s).
        """
        ...

    def finalize_episode(self) -> FamilyEpisodeResult:
        """Return finalized record, definitions and raw samples through public contract."""
        if self.initial is None:
            raise RuntimeError("diagnostic episode must be reset before finalize")
        metrics: dict[str, float | int] = {}
        counts: dict[str, int] = {}
        missing: dict[str, str] = {}

        def put(name: str, value: float | int | None, count: int, unit: str, formula: str) -> None:
            """Record value and its definition/count; None records missing; return None."""
            key = PREFIX + name
            counts[key] = count
            if count == 0:
                value = None
            if value is None:
                missing[key] = "no_valid_samples"
            else:
                if not np.isfinite(value):
                    raise ValueError(f"nonfinite diagnostic metric {key}")
                metrics[key] = value
            self.definitions.append(MetricDefinition(key, unit, "evaluation", "episode", "sum" if name.endswith(("numerator", "denominator")) else "episode_mean", "valid episodes", formula))

        def norms(name: str, samples: list[float], unit: str) -> None:
            """Add norm RMS/P95 and sample count to the episode; return None."""
            stats = SampleStatistics()
            for sample in samples:
                stats.add(sample)
            self.norm_samples[PREFIX + name] = stats
            put(name + "_rms", stats.rms(), stats.count, unit, "sqrt(sum(norm squared)/valid primitive count)")
            put(name + "_p95", stats.p95(), stats.count, unit, "NumPy linear-interpolated quantile(norm,0.95)")

        events = self.compute(put, norms, missing)
        record = EpisodeDiagnosticRecord(self.initial.episode_id, self.initial.env_id, metrics, counts, missing, events, samples={key: tuple(stats.samples) for key, stats in self.norm_samples.items()}, split=self.initial.split)
        return FamilyEpisodeResult(record, tuple(self.definitions))


class OutcomeAccumulator(BaseEpisodeAccumulator):
    """Independent outcome computation owner."""

    def compute(self, put: MetricWriter, norms: NormWriter, missing: dict[str, str]) -> tuple[tuple[Event, float], ...]:
        """Compute owned episode from rows; return events; callback arguments match base."""
        assert self.initial is not None
        rows = self.rows
        nonfinite_count = int(self.initial.missing_reason is not None) + sum(row.missing_reason is not None for row in rows)
        put("state/nonfinite_count", nonfinite_count, len(rows) + 1, "count", "nonfinite read-only geometry samples including initial")
        if nonfinite_count:
            missing[PREFIX + "state/physical"] = "nonfinite_diagnostic_state"
        success = any(row.success for row in rows)
        success_defined = any(row.success is not None for row in rows)
        first = next((row.time_s - self.initial.time_s for row in rows if row.success), None)
        for name, value, unit in (
            ("success", int(success) if success_defined else None, "bool"),
            ("primitive_return", sum(row.reward for row in rows), "reward"),
            ("steps", len(rows), "primitive"),
            ("duration", sum(row.dt_s for row in rows), "s"),
            ("first_success_time", first, "s"),
            ("timeout", int(bool(rows) and rows[-1].truncated), "bool"),
        ):
            count = int(first is not None) if name == "first_success_time" else int(success_defined) if name == "success" else 1
            put("outcome/" + name, value, count, unit, name)
        if not success_defined:
            for name in ("success", "first_success_time"):
                missing[PREFIX + "outcome/" + name] = "success_undefined"
        return ()


class ActionAccumulator(BaseEpisodeAccumulator):
    """Independent action computation owner."""

    def compute(self, put: MetricWriter, norms: NormWriter, missing: dict[str, str]) -> tuple[tuple[Event, float], ...]:
        """Compute owned episode from rows; return events; callback arguments match base."""
        assert self.initial is not None
        rows = self.rows
        if not rows:
            return ()
        self.semantics.validate(rows[0].action.size)
        actions = np.stack([row.action for row in rows]).astype(np.float64)
        for group, indices in self.semantics.groups.items():
            selected = actions[:, indices]
            unit = self.semantics.units[group]
            base = "action/" + group + "/"
            norms(base + "amplitude", np.linalg.norm(selected, axis=1).tolist(), unit)
            put(base + "variance", float(np.var(selected, axis=0).mean()), len(rows), unit + "^2", "mean population variance across group coordinates")
            local = [float(np.var(selected[max(0, index - int(self.thresholds.action_variance_window_s / row.dt_s) + 1):index + 1], axis=0).mean()) for index, row in enumerate(rows)]
            put(base + "local_variance", float(np.mean(local)), len(local), unit + "^2", "mean trailing 1s coordinate population variance")
            norms(base + "delta", np.linalg.norm(np.diff(selected, axis=0), axis=1).tolist(), unit)
            norms(base + "second_difference", np.linalg.norm(np.diff(selected, n=2, axis=0), axis=1).tolist(), unit)
            cosines = [float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(selected[:-1], selected[1:], strict=True) if np.linalg.norm(a) > self.thresholds.action_direction_min_norm and np.linalg.norm(b) > self.thresholds.action_direction_min_norm]
            put(base + "direction_reversal_count", sum(c < self.thresholds.action_reversal_cosine for c in cosines), len(cosines), "count", "cosine below frozen reversal threshold; both norms above frozen direction minimum")
            put(base + "lag1_direction_correlation", float(np.mean(cosines)) if cosines else None, len(cosines), "1", "mean adjacent action direction cosine")
            if self.semantics.lower is not None and self.semantics.upper is not None:
                low, high = self.semantics.lower[list(indices)], self.semantics.upper[list(indices)]
                saturated = np.any((selected - low <= self.thresholds.action_saturation_bound_fraction * (high - low)) | (high - selected <= self.thresholds.action_saturation_bound_fraction * (high - low)), axis=1)
                put(base + "saturation_numerator", int(saturated.sum()), len(rows), "primitive", "any group coordinate within 1% actual bounds")
                put(base + "saturation_denominator", len(rows), len(rows), "primitive", "valid primitive count")
                put(base + "saturation_fraction", float(saturated.mean()), len(rows), "1", "saturated primitives/valid primitives")
                longest = current = 0.0
                for flag, row in zip(saturated, rows, strict=True):
                    current = current + row.dt_s if flag else 0.0
                    longest = max(longest, current)
                put(base + "saturation_longest_duration", longest, len(rows), "s", "longest consecutive saturated control interval")
        if self.semantics.gripper is not None:
            grip = self.semantics.gripper
            state: bool | None = None
            switches = 0
            for row in rows:
                value = float(row.action[grip.index]) * (1 if grip.close_positive else -1)
                next_state = True if value >= self.thresholds.gripper_dead_zone else False if value <= -self.thresholds.gripper_dead_zone else state
                switches += int(state is not None and next_state != state)
                state = next_state
            put("action/gripper/switch_count", switches, len(rows), "count", "hysteresis +/- task threshold; unknown initial state excluded")
        return ()


class ChunkAccumulator(BaseEpisodeAccumulator):
    """Independent chunk computation owner."""

    def compute(self, put: MetricWriter, norms: NormWriter, missing: dict[str, str]) -> tuple[tuple[Event, float], ...]:
        """Compute owned episode from rows; return events; callback arguments match base."""
        assert self.initial is not None
        rows = self.rows
        if not rows:
            return ()
        self.semantics.validate(rows[0].action.size)
        actions = np.stack([row.action for row in rows]).astype(np.float64)
        for group, indices in self.semantics.groups.items():
            selected = actions[:, indices]
            unit = self.semantics.units[group]
            base = "action/" + group + "/"
            deltas = np.linalg.norm(np.diff(selected, axis=0), axis=1)
            for kind in ("chunk_internal", "chunk_boundary"):
                values = [float(delta) for delta, row in zip(deltas, rows[1:], strict=True) if (row.chunk_index == 0) == (kind == "chunk_boundary")]
                norms(base + kind + "/delta", values, unit)
            for index in sorted({row.chunk_index for row in rows}):
                values = [float(delta) for delta, row in zip(deltas, rows[1:], strict=True) if row.chunk_index == index]
                norms(base + f"chunk_index_{index}/delta", values, unit)
        return ()


class KinematicsAccumulator(BaseEpisodeAccumulator):
    """Independent kinematics computation owner."""

    def compute(self, put: MetricWriter, norms: NormWriter, missing: dict[str, str]) -> tuple[tuple[Event, float], ...]:
        """Write movement metrics from contiguous valid position/rotation segments.

        Args: put: Scalar/count/definition callback. norms: Norm/sample callback.
            missing: Reason output. Collected CPU float64 position (2/3,) and
            rotation (3,3) samples use seconds and m/px; None breaks histories.
        Returns: Empty event tuple; callbacks receive segment-only derivatives
            and pauses. Path requires all positions; net requires both endpoints.
        """
        assert self.initial is not None
        rows = self.rows
        raw_samples = [self.initial.kinematics] + [row.kinematics for row in rows]
        samples = [sample for sample in raw_samples if sample is not None]
        if not samples:
            missing[PREFIX + "kinematics/position"] = "no_valid_position_samples"
            return ()
        if samples:
            unit = samples[0].position_unit
            base = "kinematics/" + unit + "/"
            segments: list[list[KinematicSample]] = []
            segment: list[KinematicSample] = []
            for sample in raw_samples:
                if sample is None:
                    if segment:
                        segments.append(segment)
                    segment = []
                else:
                    segment.append(sample)
            if segment:
                segments.append(segment)
            differences = [finite_difference(segment) for segment in segments]
            velocity = [value for difference in differences for value in difference[0]]
            acceleration = [value for difference in differences for value in difference[1]]
            jerk = [value for difference in differences for value in difference[2]]
            uniform = all(difference[3] for difference in differences)
            for label, series, power in (("speed", velocity, 1), ("acceleration", acceleration, 2), ("jerk", jerk, 3)):
                norms(base + label, [float(np.linalg.norm(value)) for value in series], unit + "/s^" + str(power))
            if not uniform:
                for suffix in ("rms", "p95"):
                    missing[PREFIX + base + "jerk_" + suffix] = "irregular_sampling"
            native = [float(np.linalg.norm(sample.linear_velocity)) for sample in samples if sample.linear_velocity is not None]
            norms(base + "native_velocity", native, unit + "/s")
            deltas = [float(np.linalg.norm(b.position - a.position)) for segment in segments for a, b in zip(segment[:-1], segment[1:], strict=True)]
            path = sum(deltas)
            endpoints_valid = raw_samples[0] is not None and raw_samples[-1] is not None
            net = float(np.linalg.norm(samples[-1].position - samples[0].position)) if endpoints_valid else None
            complete = len(samples) == len(raw_samples)
            put(base + "path", path if complete else None, len(deltas), unit, "sum consecutive position displacement norms; complete episode state required")
            put(base + "net_displacement", net, int(endpoints_valid), unit, "norm(episode final position-initial position); both endpoints required")
            ratio_valid = complete and net is not None and net > 1e-6
            put(base + "path_net_ratio", path / net if ratio_valid and net is not None else None, int(ratio_valid), "1", "complete path/net for net>1e-6 position unit")
            position_missing = len(raw_samples) - len(samples)
            put(base + "position_missing_count", position_missing, len(raw_samples), "sample", "missing positions break linear derivatives and pause history")
            if position_missing:
                missing[PREFIX + base + "position"] = "missing_position_breaks_continuity"
                missing[PREFIX + base + "path"] = "incomplete_position_path"
                missing[PREFIX + base + "path_net_ratio"] = "incomplete_position_path"
            pause_duration = run = 0.0
            pause_count = 0
            for segment, difference in zip(segments, differences, strict=True):
                run = 0.0
                for index, velocity_vector in enumerate(difference[0]):
                    interval = segment[index + 1].time_s - segment[index].time_s
                    if np.linalg.norm(velocity_vector) < (self.thresholds.pause_speed_m_s if unit == "m" else self.thresholds.pause_speed_px_s):
                        run += interval
                    else:
                        if run >= self.thresholds.pause_min_duration_s - 1e-9:
                            pause_count += 1
                            pause_duration += run
                        run = 0.0
                if run >= self.thresholds.pause_min_duration_s - 1e-9:
                    pause_count += 1
                    pause_duration += run
            put(base + "pause_count", pause_count if velocity else None, len(velocity), "count", "speed below threshold for minimum duration within contiguous valid positions")
            put(base + "pause_duration", pause_duration if velocity else None, len(velocity), "s", "total duration of qualifying contiguous valid low-speed segments")
            angular, angular_acceleration_vectors = angular_difference(raw_samples)
            norms(base + "angular_speed", [float(np.linalg.norm(value)) for value in angular], "rad/s")
            angular_acceleration = [float(np.linalg.norm(value)) for value in angular_acceleration_vectors]
            norms(base + "angular_acceleration", angular_acceleration, "rad/s^2")
            rotation_missing = sum(sample is None or sample.rotation is None for sample in raw_samples)
            put(base + "rotation_missing_count", rotation_missing, len(raw_samples), "sample", "missing rotations break angular derivative history")
            if rotation_missing:
                missing[PREFIX + base + "rotation"] = "missing_rotation_breaks_continuity"
        return ()


class ProgressAccumulator(BaseEpisodeAccumulator):
    """Independent progress computation owner."""

    def compute(self, put: MetricWriter, norms: NormWriter, missing: dict[str, str]) -> tuple[tuple[Event, float], ...]:
        """Write observed progress scalars, known transitions and valid windows.

        Args: put: Scalar/count/definition callback. norms: Unused norm callback.
            missing: Reason output. Collected progress contains optional finite
            geometry scalars and event names; row times/durations are seconds.
        Returns: Observed event/time(s) tuple. Missing progress clears transition
            history; missing coverage/metre distance clears its own window.
            Each endpoint counts once, preferring a valid coverage window over
            distance; anchor is latest sample at least stall_window_s earlier.
        """
        assert self.initial is not None
        rows = self.rows
        progress = [(row, row.progress) for row in rows if row.progress is not None]
        for field in ("eef_object_distance", "horizontal_distance", "vertical_distance", "orientation_error", "object_height", "clearance", "coverage"):
            values = [float(value) for _, sample in progress if (value := getattr(sample, field)) is not None and np.isfinite(value)]
            unit = "rad" if field == "orientation_error" else "1" if field == "coverage" else (progress[0][1].geometry_unit if progress else "m")
            for label, value in (("min", min(values) if values else None), ("max", max(values) if values else None), ("final", values[-1] if values else None)):
                put("progress/" + field + "/" + label, value, len(values), unit, label + " valid task geometry")
        sequence: list[tuple[Event, float]] = []
        previous: tuple[Event, ...] = ()
        errors = recoveries = regressions = 0
        error_time: float | None = None
        recovery_times: list[float] = []
        progress_missing = sum(row.progress is None for row in rows)
        for row in rows:
            sample = row.progress
            if sample is None:
                previous = ()
                error_time = None
                continue
            for event in sample.events:
                if event not in previous:
                    sequence.append((event, row.time_s - self.initial.time_s))
            if "grasp" in previous and "grasp" not in sample.events:
                regressions += 1
                errors += 1
                error_time = row.time_s
            if "off_table" in previous and "off_table" not in sample.events:
                regressions += 1
            if error_time is not None and "grasp" in sample.events:
                recoveries += 1
                recovery_times.append(row.time_s - error_time)
                error_time = None
            previous = sample.events
        for event in ("reach", "contact", "grasp", "off_table", "success"):
            first = next((time for name, time in sequence if name == event), None)
            duration = sum(row.dt_s for row, sample in progress if event in sample.events)
            put("progress/" + event + "/first_time", first, int(first is not None), "s", "first event onset since episode initial")
            put("progress/" + event + "/duration", duration, len(progress), "s", "sum control intervals with event true")
        for before, after in (("reach", "contact"), ("contact", "grasp"), ("grasp", "off_table"), ("off_table", "success")):
            before_times = [time for event, time in sequence if event == before]
            after_times = [time for event, time in sequence if event == after]
            eligible = bool(before_times)
            transition = eligible and any(a >= min(before_times) for a in after_times)
            put(f"progress/{before}_to_{after}/numerator", int(transition), 1, "episode", "episode with predecessor followed by successor")
            put(f"progress/{before}_to_{after}/denominator", int(eligible), 1, "episode", "episode with predecessor event")
        put("progress/regression_count", regressions, len(progress), "count", "grasp/off_table true-to-false transitions")
        put("progress/recovery_numerator", recoveries, len(progress), "count", "grasp reentry following error")
        put("progress/recovery_denominator", errors, len(progress), "count", "observed grasp losses")
        put("progress/recovery_time", float(np.mean(recovery_times)) if recovery_times else None, len(recovery_times), "s", "mean grasp reentry time after loss")
        stalls = valid_windows = 0
        coverage_history: list[tuple[float, float]] = []
        distance_history: list[tuple[float, float]] = []
        field_missing = 0
        for row in rows:
            sample = row.progress
            if sample is None:
                coverage_history.clear()
                distance_history.clear()
                continue
            if sample.coverage is None:
                coverage_history.clear()
            else:
                coverage_history.append((row.time_s, sample.coverage))
            if sample.eef_object_distance is None or sample.geometry_unit != "m":
                distance_history.clear()
            else:
                distance_history.append((row.time_s, sample.eef_object_distance))
            field_missing += int(sample.coverage is None and (sample.eef_object_distance is None or sample.geometry_unit != "m"))
            coverage_prior = [value for time, value in coverage_history[:-1] if row.time_s - time >= self.thresholds.stall_window_s - 1e-9]
            distance_prior = [value for time, value in distance_history[:-1] if row.time_s - time >= self.thresholds.stall_window_s - 1e-9]
            if coverage_prior and sample.coverage is not None:
                valid_windows += 1
                stalls += int(sample.coverage - coverage_prior[-1] < self.thresholds.stall_coverage_improvement)
            elif distance_prior and sample.eef_object_distance is not None:
                valid_windows += 1
                stalls += int(distance_prior[-1] - sample.eef_object_distance < self.thresholds.stall_distance_improvement_m)
        put("progress/stall_window_count", stalls if valid_windows else None, valid_windows, "window", "one window per endpoint; latest contiguous valid anchor at least window seconds earlier; coverage preferred to metre distance")
        if not valid_windows:
            missing[PREFIX + "progress/stall_window_count"] = "no_contiguous_valid_progress_window"
        if progress_missing or field_missing:
            missing[PREFIX + "progress/continuity"] = "missing_progress_breaks_event_or_window_history"
        return tuple(sequence)


class ContactAccumulator(BaseEpisodeAccumulator):
    """Independent contact computation owner."""

    def compute(self, put: MetricWriter, norms: NormWriter, missing: dict[str, str]) -> tuple[tuple[Event, float], ...]:
        """Compute owned episode from rows; return events; callback arguments match base."""
        assert self.initial is not None
        rows = self.rows
        contacts = [(row, row.contact) for row in rows if row.contact is not None]
        bilateral_duration = single_duration = target_duration = non_target_duration = 0.0
        bilateral_interruptions = non_target_onsets = 0
        previous_bilateral: bool | None = False
        previous_non_target: bool | None = False
        slip: list[float] = []
        relative_delta: list[float] = []
        previous_position = None
        previous_position_time: float | None = None
        previous_rotation = None
        previous_rotation_time: float | None = None
        relative_rotation: list[float] = []
        missing_frames = missing_positions = missing_rotations = missing_grasp = 0
        robot_valid_duration = 0.0
        for row in rows:
            contact_sample = row.contact
            if contact_sample is None:
                missing_frames += 1
                previous_position = previous_rotation = None
                previous_position_time = previous_rotation_time = None
                previous_bilateral = previous_non_target = None
                continue
            robot_contact_known = contact_sample.left_target is not None and contact_sample.right_target is not None
            robot_valid_duration += row.dt_s * robot_contact_known
            bilateral = contact_sample.left_target is True and contact_sample.right_target is True
            bilateral_duration += row.dt_s * bilateral
            single_duration += row.dt_s * (robot_contact_known and ((contact_sample.left_target is True) != (contact_sample.right_target is True)))
            target_duration += row.dt_s * (bilateral or contact_sample.left_target is True or contact_sample.right_target is True or contact_sample.target_contact is True)
            non_target_duration += row.dt_s * contact_sample.non_target
            bilateral_interruptions += int(robot_contact_known and previous_bilateral is True and not bilateral)
            non_target_onsets += int(contact_sample.non_target and previous_non_target is False)
            grasp = row.progress is not None and "grasp" in row.progress.events
            missing_grasp += int(row.progress is None)
            if grasp and contact_sample.object_in_gripper_position is not None:
                if previous_position is not None and previous_position_time is not None:
                    delta = float(np.linalg.norm(contact_sample.object_in_gripper_position - previous_position))
                    relative_delta.append(delta)
                    slip.append(delta / (row.time_s - previous_position_time))
                previous_position, previous_position_time = contact_sample.object_in_gripper_position, row.time_s
            else:
                missing_positions += int(grasp and contact_sample.object_in_gripper_position is None)
                previous_position = previous_position_time = None
            if grasp and contact_sample.object_in_gripper_rotation is not None:
                if previous_rotation is not None and previous_rotation_time is not None:
                    relative_rotation.append(float(np.linalg.norm(rotation_velocity(contact_sample.object_in_gripper_rotation, previous_rotation, row.time_s - previous_rotation_time))))
                previous_rotation, previous_rotation_time = contact_sample.object_in_gripper_rotation, row.time_s
            else:
                missing_rotations += int(grasp and contact_sample.object_in_gripper_rotation is None)
                previous_rotation = previous_rotation_time = None
            previous_bilateral = bilateral if robot_contact_known else None
            previous_non_target = contact_sample.non_target
        put("contact/missing_frame_count", missing_frames, len(rows), "sample", "missing contact interrupts derivatives and transitions")
        put("contact/missing_position_count", missing_positions, len(rows), "sample", "missing grasp relative position interrupts translation history")
        put("contact/missing_rotation_count", missing_rotations, len(rows), "sample", "missing grasp relative rotation interrupts rotation history")
        put("contact/missing_grasp_count", missing_grasp, len(rows), "sample", "unknown grasp state interrupts relative pose history")
        if missing_frames:
            missing[PREFIX + "contact/continuity"] = "missing_contact_breaks_continuity"
        if missing_positions:
            missing[PREFIX + "contact/relative_position"] = "missing_position_breaks_continuity"
        if missing_rotations:
            missing[PREFIX + "contact/relative_rotation"] = "missing_rotation_breaks_continuity"
        if missing_grasp:
            missing[PREFIX + "contact/grasp"] = "missing_grasp_breaks_continuity"
        robot_contacts = any(contact_sample.left_target is not None and contact_sample.right_target is not None for _, contact_sample in contacts)
        for label, value, unit in (("bilateral_duration", bilateral_duration if robot_contacts else None, "s"), ("bilateral_interruptions", bilateral_interruptions if robot_contacts else None, "count"), ("single_side_numerator", single_duration if robot_contacts else None, "s"), ("single_side_denominator", robot_valid_duration if robot_contacts else None, "s"), ("target_duration", target_duration, "s"), ("non_target_duration", non_target_duration, "s"), ("non_target_count", non_target_onsets, "count")):
            put("contact/" + label, value, len(contacts), unit, label + " from read-only contact at control rate")
        norms("contact/relative_position_delta", relative_delta, "m")
        norms("contact/slip_speed", slip, "m/s")
        norms("contact/relative_angular_speed", relative_rotation, "rad/s")
        return ()


class RolloutDiagnostics:
    """Dispatch registered families, isolate episode identity and retain bounded traces."""

    def __init__(self, semantics: ActionSemantics, options: DiagnosticOptions = DiagnosticOptions(), *, capabilities: tuple[str, ...] = ("outcome", "action", "chunk"), protocol: Mapping[str, str | float | int] | None = None, thresholds: DiagnosticThresholds = DiagnosticThresholds()) -> None:
        """Set semantics/options/capabilities/protocol; return empty diagnostic session."""
        self.options = options
        self.capabilities = capabilities
        self.protocol = {**asdict(thresholds), **dict(protocol or {})}
        self.thresholds = thresholds
        requested = options.families or ("outcome", "action", "chunk", "kinematics", "progress", "contact")
        if options.families and set(requested) - set(capabilities):
            raise ValueError(f"unsupported explicit diagnostic families: {set(requested) - set(capabilities)}")
        self.missing_capabilities: dict[str, str] = {family: "unsupported_capability" for family in requested if family not in capabilities}
        self.factories = tuple(FAMILY_REGISTRY.get(family) for family in requested if family in capabilities) if options.preset != "off" else ()
        self.semantics = semantics
        self.active: dict[tuple[EvaluationSplit, int, int], tuple[EpisodeFamilyAccumulator, ...]] = {}
        self.last_step: dict[tuple[EvaluationSplit, int, int], int] = {}
        self.episodes: list[EpisodeDiagnosticRecord] = []
        self.trace_rows: dict[tuple[EvaluationSplit, int, int], list[PrimitiveStepRecord]] = {}
        self.traces: list[tuple[PrimitiveStepRecord, ...]] = []
        self.trace_initials: list[InitialStateRecord] = []
        self.pending_initials: dict[tuple[EvaluationSplit, int, int], InitialStateRecord] = {}
        self.catalogue = MetricCatalogue()
        self.split_catalogues: dict[EvaluationSplit, MetricCatalogue] = {}

    def reset(self, initial: InitialStateRecord) -> None:
        """Start initial identity; reject duplicate active episode; return None."""
        identity = (initial.split, initial.episode_id, initial.env_id)
        if identity in self.active or any((r.split, r.episode_id, r.env_id) == identity for r in self.episodes):
            raise ValueError("duplicate diagnostic episode identity")
        accumulators = tuple(factory(self.semantics, self.thresholds) for factory in self.factories)
        for accumulator in accumulators:
            accumulator.reset(initial)
        self.active[identity] = accumulators
        self.last_step[identity] = 0
        if sum(key[0] == initial.split for key in self.trace_rows) + sum(state.split == initial.split for state in self.trace_initials) < self.options.trace_episodes:
            self.trace_rows[identity] = []
            self.pending_initials[identity] = initial

    def observe(self, record: PrimitiveStepRecord) -> None:
        """Observe valid identity/step once; ignore inactive padding records; return None."""
        if not record.valid or self.options.preset == "off":
            return
        identity = (record.split, record.episode_id, record.env_id)
        if identity not in self.active or record.step != self.last_step[identity] + 1:
            raise ValueError("diagnostic primitive must belong to active episode in consecutive order")
        self.last_step[identity] = record.step
        for accumulator in self.active[identity]:
            accumulator.observe(record)
        if identity in self.trace_rows and len(self.trace_rows[identity]) < self.options.max_trace_steps:
            self.trace_rows[identity].append(record)

    def finalize_episode(self, episode_id: int, env_id: int = 0, *, split: EvaluationSplit = "eval") -> EpisodeDiagnosticRecord:
        """Finalize episode_id/env_id once; return merged typed episode record."""
        identity = (split, episode_id, env_id)
        accumulators = self.active.pop(identity)
        metrics: dict[str, float | int] = {}
        counts: dict[str, int] = {}
        missing: dict[str, str] = {}
        events: tuple[tuple[Event, float], ...] = ()
        samples: dict[str, tuple[float, ...]] = {}
        for accumulator in accumulators:
            finalized = accumulator.finalize_episode()
            record = finalized.record
            metrics.update(record.metrics)
            counts.update(record.counts)
            missing.update(record.missing)
            samples.update(record.samples)
            events = record.events or events
            self.catalogue.register(finalized.definitions)
            self.split_catalogues.setdefault(split, MetricCatalogue()).register(finalized.definitions)
        selected = identity in self.trace_rows
        if selected:
            self.traces.append(tuple(self.trace_rows.pop(identity)))
            self.trace_initials.append(self.pending_initials.pop(identity))
        result = EpisodeDiagnosticRecord(episode_id, env_id, metrics, counts, missing, events, selected, samples, split)
        self.episodes.append(result)
        return result

    def _summarize_episodes(self, episodes: list[EpisodeDiagnosticRecord]) -> DiagnosticReport:
        """Reduce one split through shared explicit reducers.

        Args: episodes: Finalized single-split records with scalar norm samples.
        Returns: Equal-episode means, valid counts, exact pooled RMS/P95 and
            numerator/denominator ratios; no cross-split samples or live owner state.
        """
        metrics: dict[str, float | int] = {}
        definitions = self.split_catalogues[episodes[0].split].definitions()
        for definition in definitions:
            values = [float(episode.metrics[definition.key]) for episode in episodes if definition.key in episode.metrics]
            if values:
                metrics[definition.key] = float(sum(values)) if definition.reducer == "sum" else float(np.mean(values))
            metrics[definition.key + "/valid_episode_count"] = len(values)
        count_definitions = tuple(replace(d, key=d.key + "/valid_episode_count", unit="episode", reducer="sum", formula="number of episodes with defined metric", denominator="none") for d in definitions)
        pooled_definitions: list[MetricDefinition] = []
        by_key = {definition.key: definition for definition in definitions}
        pooled_reducers: tuple[tuple[str, Reducer], ...] = (("rms", "pooled_rms"), ("p95", "pooled_p95"))
        pooled: dict[str, SampleStatistics] = {}
        for episode in episodes:
            for name, norm_values in episode.samples.items():
                stats = pooled.setdefault(name, SampleStatistics())
                for norm_value in norm_values:
                    stats.add(norm_value)
        for name, stats in pooled.items():
            for suffix, reducer in pooled_reducers:
                value = stats.rms() if suffix == "rms" else stats.p95()
                key = name + "_pooled_" + suffix
                if value is not None:
                    metrics[key] = value
                source = by_key[name + "_" + suffix]
                pooled_definitions.append(replace(source, key=key, reducer=reducer, sample_unit="primitive", denominator="valid primitive norm count"))
            metrics[name + "/pooled_count"] = stats.count
            pooled_definitions.append(MetricDefinition(name + "/pooled_count", "primitive", "evaluation", "primitive", "sum", "none", "number of valid primitive norms"))
        for definition in definitions:
            if definition.key.endswith("/denominator") or definition.key.endswith("_denominator"):
                numerator_key = definition.key[:-len("denominator")] + "numerator"
                numerator = sum(float(episode.metrics.get(numerator_key, 0)) for episode in episodes)
                denominator = sum(float(episode.metrics.get(definition.key, 0)) for episode in episodes)
                metrics[definition.key] = denominator
                metrics[numerator_key] = numerator
                ratio_key = definition.key[:-len("denominator")] + "ratio"
                if denominator:
                    metrics[ratio_key] = numerator / denominator
                pooled_definitions.append(replace(definition, key=ratio_key, reducer="ratio", unit="1", denominator=definition.key, formula=numerator_key + "/" + definition.key))
        return DiagnosticReport(metrics, tuple(episodes), definitions + count_definitions + tuple(pooled_definitions))

    def summarize(self) -> DiagnosticReport:
        """Reduce splits independently; primary aliases use test or generic eval only.

        Args: None. Returns: Report with explicit split episodes/traces, qualified
            train/test metrics/definitions/counts, and primary test/eval aliases.
            Test traces take priority within the global published trace budget.
        """
        splits = {episode.split for episode in self.episodes}
        primary: EvaluationSplit = "test" if "test" in splits else "eval"
        metrics: dict[str, float | int] = {}
        definitions: list[MetricDefinition] = []
        for split in ("eval", "train", "test"):
            episodes = [episode for episode in self.episodes if episode.split == split]
            if not episodes:
                continue
            report = self._summarize_episodes(episodes)
            if split == primary:
                metrics.update(report.metrics)
                definitions.extend(report.definitions)
            if split != "eval":
                prefix = PREFIX + split + "/"
                metrics.update({key.replace(PREFIX, prefix, 1): value for key, value in report.metrics.items()})
                definitions.extend(replace(definition, key=definition.key.replace(PREFIX, prefix, 1), denominator=definition.denominator.replace(PREFIX, prefix), formula=definition.formula.replace(PREFIX, prefix)) for definition in report.definitions)
        order = sorted(range(len(self.traces)), key=lambda index: (self.trace_initials[index].split != primary, self.trace_initials[index].split, index))[:self.options.trace_episodes]
        traces = tuple(self.traces[index] for index in order)
        initials = tuple(self.trace_initials[index] for index in order)
        identities = {(initial.split, initial.episode_id, initial.env_id) for initial in initials}
        episodes_out = tuple(replace(episode, trace_selected=(episode.split, episode.episode_id, episode.env_id) in identities) for episode in self.episodes)
        episodes_out = tuple(replace(episode, metrics={key.replace(PREFIX, PREFIX + episode.split + "/", 1): value for key, value in episode.metrics.items()}, counts={key.replace(PREFIX, PREFIX + episode.split + "/", 1): value for key, value in episode.counts.items()}, missing={key.replace(PREFIX, PREFIX + episode.split + "/", 1): value for key, value in episode.missing.items()}, samples={key.replace(PREFIX, PREFIX + episode.split + "/", 1): value for key, value in episode.samples.items()}) if episode.split != "eval" else episode for episode in episodes_out)
        protocol = {**self.protocol, "primary_split": primary, "split_aggregation": "independent_episode_and_pooled_reductions", "trace_selection": "primary_split_first_global_budget"}
        for split in ("eval", "train", "test"):
            protocol[split + "_episode_count"] = sum(episode.split == split for episode in self.episodes)
        return DiagnosticReport(metrics, episodes_out, tuple(definitions) + PRODUCTION_CATALOGUE.definitions(), traces, trace_eligible_count=len(self.episodes), capabilities=self.capabilities, missing_capabilities=self.missing_capabilities, protocol=protocol, trace_initials=initials)


for _family, _owner in (
    ("outcome", OutcomeAccumulator), ("action", ActionAccumulator),
    ("chunk", ChunkAccumulator), ("kinematics", KinematicsAccumulator),
    ("progress", ProgressAccumulator), ("contact", ContactAccumulator),
):
    FAMILY_REGISTRY.register(_family, _owner)
