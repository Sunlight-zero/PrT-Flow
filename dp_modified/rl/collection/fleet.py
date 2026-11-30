"""Synchronous and spawned fleets of :mod:`multi_step_environment` workers."""

from __future__ import annotations

from collections.abc import Mapping
import random
import multiprocessing as mp
import time
import traceback
from collections.abc import Callable
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from dp_modified.core.specs import ModelSpec
from dp_modified.envs.base import EnvironmentFactory, EnvironmentMode
from dp_modified.diagnostics.types import DiagnosticThresholds
from dp_modified.rl.collection.multi_step_environment import (
    MultiStepEnvironment,
    MultiStepResult,
    ObservationAdapter,
    ObservationMapping,
)

ASYNC_START_METHOD = "spawn"


class MultiStepEnvironmentFleet(Protocol):
    """Common fleet lifecycle and chunk execution contract."""

    def reset_all(self, *, reset_round: int = 0) -> tuple[ObservationMapping, ...]: ...

    def step_all(self, chunks: npt.NDArray[np.float32]) -> tuple[MultiStepResult, ...]: ...

    def render_all(self) -> tuple[object, ...]: ...

    def state_dict(self) -> Mapping[str, object]: ...

    def load_state_dict(self, state: Mapping[str, object]) -> None: ...

    def close(self) -> None: ...


class _FleetActionSpec(Protocol):
    """Structural action-spec surface passed to a multi-step worker."""

    shape: object


class _SpawnContext(Protocol):
    """Typed subset of a multiprocessing context used by the spawned fleet."""

    def Process(
        self,
        *,
        target: Callable[[EnvironmentFactory, Mapping[str, object], _Connection], None],
        args: tuple[EnvironmentFactory, Mapping[str, object], _Connection],
        name: str,
    ) -> mp.Process: ...


class SyncMultiStepEnvironmentFleet:
    """Run ``N`` independent multi-step environments in one process."""

    def __init__(
        self,
        factory: EnvironmentFactory,
        *,
        seed: int,
        model_spec: ModelSpec,
        observation_steps: int,
        action_steps: int,
        action_spec: object,
        mode: EnvironmentMode,
        gamma: float,
        bootstrap_on_truncation: bool,
        num_environments: int,
        observation_adapter: ObservationAdapter | None = None,
        render_mode: str | None = None,
        diagnostic_thresholds: DiagnosticThresholds = DiagnosticThresholds(),
        diagnostic_enabled: bool = True,
    ) -> None:
        """Construct and validate the requested synchronous fleet.

        Args:
            factory: Task-owned environment factory.
            seed: Root environment seed.
            model_spec: Observation fields and action dimension.
            observation_steps: Policy history length.
            action_steps: Executed action chunk length.
            action_spec: Flat continuous environment action specification.
            mode: Training or evaluation environment mode.
            gamma: Discount per raw environment step.
            bootstrap_on_truncation: Whether truncation remains a continuing
                Bellman transition.
            num_environments: Number of in-process environments.
            observation_adapter: Optional raw-observation adapter.
            render_mode: Optional environment render mode fixed at construction.
        """

        if num_environments <= 0:
            raise ValueError("num_environments must be positive.")
        self.seed = int(seed)
        self.num_environments = int(num_environments)
        self.action_steps = int(action_steps)
        self.action_dim = int(model_spec.action_dim)
        self._reset_round = 0
        self._environments = [
            MultiStepEnvironment(
                factory,
                seed=self.seed + index,
                model_spec=model_spec,
                observation_steps=observation_steps,
                action_steps=action_steps,
                action_spec=cast(_FleetActionSpec, action_spec),
                mode=mode,
                gamma=gamma,
                bootstrap_on_truncation=bootstrap_on_truncation,
                observation_adapter=observation_adapter,
                render_mode=render_mode,
                diagnostic_thresholds=diagnostic_thresholds,
                diagnostic_enabled=diagnostic_enabled,
            )
            for index in range(self.num_environments)
        ]
        self._closed = False

    def reset_all(self, *, reset_round: int = 0) -> tuple[ObservationMapping, ...]:
        """Reset all workers with ``seed + index + round*N`` derivation."""

        if reset_round < 0:
            raise ValueError("reset_round must be non-negative.")
        self._reset_round = int(reset_round)
        return tuple(
            environment.reset(seed=self.seed + index + reset_round * self.num_environments)
            for index, environment in enumerate(self._environments)
        )

    def step_all(self, chunks: npt.NDArray[np.float32]) -> tuple[MultiStepResult, ...]:
        """Execute a ``(Nenv,Ta,Da)`` CPU float32 chunk batch."""

        values = np.asarray(chunks)
        expected = (self.num_environments, self.action_steps, self.action_dim)
        if values.dtype != np.dtype(np.float32) or values.shape != expected:
            raise ValueError(f"fleet chunks must be float32 shape {expected}, got {values.dtype} {values.shape}.")
        return tuple(environment.step(values[index]) for index, environment in enumerate(self._environments))

    def state_dict(self) -> Mapping[str, object]:
        """Return logical fleet coordinates, excluding live environments."""

        return {"schema_version": 1, "seed": self.seed, "num_environments": self.num_environments, "reset_round": self._reset_round}

    def render_all(self) -> tuple[object, ...]:
        """Return one current frame per environment when rendering is enabled."""

        return tuple(environment.render() for environment in self._environments)

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Load and validate logical reset coordinates."""

        if state.get("schema_version") != 1 or state.get("seed") != self.seed or state.get("num_environments") != self.num_environments:
            raise ValueError("fleet state schema or dimensions are incompatible.")
        reset_round = state.get("reset_round")
        if not isinstance(reset_round, int) or isinstance(reset_round, bool) or reset_round < 0:
            raise ValueError("fleet reset_round is invalid.")
        self._reset_round = reset_round

    def close(self) -> None:
        """Close all environments idempotently."""

        if self._closed:
            return
        errors: list[BaseException] = []
        for environment in self._environments:
            try:
                environment.close()
            except BaseException as error:
                errors.append(error)
        self._closed = True
        if errors:
            raise RuntimeError(f"failed to close {len(errors)} fleet environments.") from errors[0]


class _Connection(Protocol):
    def send(self, value: object) -> None: ...
    def recv(self) -> object: ...
    def poll(self, timeout: float | None = None) -> bool: ...
    def close(self) -> None: ...


def _worker_main(
    factory: EnvironmentFactory,
    environment_kwargs: Mapping[str, object],
    connection: _Connection,
) -> None:
    """Spawn worker receiving only serializable CPU arrays and commands.

    The worker seed is applied before factory construction so task factories
    that consume process-global CPU RNG during construction are reproducible.
    The subsequent ``reset`` commands still receive the fleet's explicit
    ``seed + index + reset_round * num_environments`` values; construction
    seeding does not replace or alter that reset seed contract.

    Args:
        factory: Task environment factory executed inside this CPU worker.
        environment_kwargs: Validated fleet arguments, including the worker seed.
        connection: Parent pipe carrying reset, step, and close commands.

    Returns:
        None after closing the environment and connection.
    """

    environment: MultiStepEnvironment | None = None
    try:
        worker_seed = cast(int, environment_kwargs["seed"])
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        environment = MultiStepEnvironment(
            factory,
            seed=worker_seed,
            model_spec=cast(ModelSpec, environment_kwargs["model_spec"]),
            observation_steps=cast(int, environment_kwargs["observation_steps"]),
            action_steps=cast(int, environment_kwargs["action_steps"]),
            action_spec=cast(_FleetActionSpec, environment_kwargs["action_spec"]),
            mode=cast(EnvironmentMode, environment_kwargs["mode"]),
            gamma=cast(float, environment_kwargs["gamma"]),
            bootstrap_on_truncation=cast(bool, environment_kwargs["bootstrap_on_truncation"]),
            observation_adapter=cast(ObservationAdapter | None, environment_kwargs.get("observation_adapter")),
            render_mode=cast(str | None, environment_kwargs.get("render_mode")),
            diagnostic_thresholds=cast(DiagnosticThresholds, environment_kwargs.get("diagnostic_thresholds", DiagnosticThresholds())),
            diagnostic_enabled=bool(environment_kwargs.get("diagnostic_enabled", True)),
        )
        connection.send(("ready", None))
        while True:
            message = connection.recv()
            if not isinstance(message, tuple) or len(message) != 2 or not isinstance(message[0], str):
                raise RuntimeError("fleet worker received malformed command.")
            command, payload = message
            if command == "reset":
                connection.send(("ok", environment.reset(seed=cast(int, payload))))
            elif command == "step":
                connection.send(("ok", environment.step(np.asarray(payload, dtype=np.float32))))
            elif command == "render":
                connection.send(("ok", environment.render()))
            elif command == "close":
                connection.send(("ok", None))
                return
            else:
                raise ValueError(f"unknown fleet worker command {command!r}")
    except BaseException as error:  # pragma: no cover - executed in child
        try:
            connection.send(("error", {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if environment is not None:
            environment.close()
        connection.close()


class AsyncMultiStepEnvironmentFleet:
    """Spawn one environment worker per fleet member."""

    def __init__(
        self,
        factory: EnvironmentFactory,
        *,
        seed: int,
        model_spec: ModelSpec,
        observation_steps: int,
        action_steps: int,
        action_spec: object,
        mode: EnvironmentMode,
        gamma: float,
        bootstrap_on_truncation: bool,
        num_environments: int,
        observation_adapter: ObservationAdapter | None = None,
        timeout_seconds: float = 300.0,
        render_mode: str | None = None,
        diagnostic_thresholds: DiagnosticThresholds = DiagnosticThresholds(),
        diagnostic_enabled: bool = True,
    ) -> None:
        """Construct spawned workers and wait for every ready handshake.

        Args:
            factory: Pickleable task-owned environment factory.
            seed: Root worker seed.
            model_spec: Observation fields and action dimension.
            observation_steps: Policy history length.
            action_steps: Executed action chunk length.
            action_spec: Flat continuous environment action specification.
            mode: Training or evaluation environment mode.
            gamma: Discount per raw environment step.
            bootstrap_on_truncation: Whether truncation remains a continuing
                Bellman transition.
            num_environments: Number of spawned workers.
            observation_adapter: Optional pickleable observation adapter.
            timeout_seconds: Per-worker communication and shutdown timeout.
            render_mode: Optional environment render mode fixed at construction.
        """

        if num_environments <= 0 or timeout_seconds <= 0:
            raise ValueError("num_environments and timeout_seconds must be positive.")
        if observation_adapter is not None:
            # A callable adapter is process-pickled with the factory. This is
            # intentional: workers never receive a policy or CUDA tensor.
            if not callable(observation_adapter):
                raise TypeError("observation_adapter must be callable.")
        self.seed = int(seed)
        self.num_environments = int(num_environments)
        self.action_steps = int(action_steps)
        self.action_dim = int(model_spec.action_dim)
        self._timeout = float(timeout_seconds)
        self._reset_round = 0
        self.startup_seconds = 0.0
        self.last_reset_seconds = 0.0
        self.last_step_seconds = 0.0
        self.shutdown_seconds = 0.0
        started = time.perf_counter()
        context = mp.get_context(ASYNC_START_METHOD)
        self._connections: list[_Connection] = []
        self._processes: list[mp.Process] = []
        common = {
            "seed": self.seed,
            "model_spec": model_spec,
            "observation_steps": observation_steps,
            "action_steps": action_steps,
            "action_spec": action_spec,
            "mode": mode,
            "gamma": gamma,
            "bootstrap_on_truncation": bootstrap_on_truncation,
            "observation_adapter": observation_adapter,
            "render_mode": render_mode,
            "diagnostic_thresholds": diagnostic_thresholds,
            "diagnostic_enabled": diagnostic_enabled,
        }
        try:
            for index in range(self.num_environments):
                parent, child = context.Pipe()
                kwargs = dict(common)
                kwargs["seed"] = self.seed + index
                process = cast(_SpawnContext, context).Process(
                    target=_worker_main,
                    args=(factory, kwargs, child),
                    name=f"multi-step-env-{index}",
                )
                process.start()
                child.close()
                self._connections.append(cast(_Connection, parent))
                self._processes.append(process)
            for index, connection in enumerate(self._connections):
                message = self._receive(connection, index)
                if message[0] != "ready":
                    raise RuntimeError(f"fleet worker {index} failed readiness: {message!r}")
        except BaseException:
            self.close()
            raise
        self.startup_seconds = time.perf_counter() - started
        self._closed = False

    def _receive(self, connection: _Connection, index: int) -> tuple[str, object]:
        """Receive one worker response with indexed timeout diagnostics."""

        if not connection.poll(self._timeout):
            raise TimeoutError(f"fleet worker {index} timed out; pid={self._processes[index].pid}.")
        message = connection.recv()
        if not isinstance(message, tuple) or len(message) != 2:
            raise RuntimeError(f"fleet worker {index} returned malformed response.")
        if message[0] == "error":
            raise RuntimeError(f"fleet worker {index} failed: {message[1]}")
        return cast(tuple[str, object], message)

    def reset_all(self, *, reset_round: int = 0) -> tuple[ObservationMapping, ...]:
        """Reset workers using ``root + index + round*N`` seeds."""

        if reset_round < 0:
            raise ValueError("reset_round must be non-negative.")
        self._reset_round = int(reset_round)
        started = time.perf_counter()
        for index, connection in enumerate(self._connections):
            connection.send(("reset", self.seed + index + reset_round * self.num_environments))
        results: list[ObservationMapping] = []
        for index, connection in enumerate(self._connections):
            message = self._receive(connection, index)
            if message[0] != "ok":
                raise RuntimeError(f"fleet worker {index} reset failed.")
            results.append(cast(ObservationMapping, message[1]))
        self.last_reset_seconds = time.perf_counter() - started
        return tuple(results)

    def step_all(self, chunks: npt.NDArray[np.float32]) -> tuple[MultiStepResult, ...]:
        """Send CPU NumPy chunks and collect one result per worker."""

        values = np.asarray(chunks)
        expected = (self.num_environments, self.action_steps, self.action_dim)
        if values.dtype != np.dtype(np.float32) or values.shape != expected:
            raise ValueError(f"fleet chunks must be float32 shape {expected}, got {values.dtype} {values.shape}.")
        started = time.perf_counter()
        for connection, chunk in zip(self._connections, values, strict=True):
            connection.send(("step", np.array(chunk, dtype=np.float32, copy=True)))
        results: list[MultiStepResult] = []
        for index, connection in enumerate(self._connections):
            message = self._receive(connection, index)
            if message[0] != "ok":
                raise RuntimeError(f"fleet worker {index} step failed.")
            results.append(cast(MultiStepResult, message[1]))
        self.last_step_seconds = time.perf_counter() - started
        return tuple(results)

    def state_dict(self) -> Mapping[str, object]:
        """Return serializable fleet coordinates without live worker state."""

        return {"schema_version": 1, "seed": self.seed, "num_environments": self.num_environments, "reset_round": self._reset_round}

    def render_all(self) -> tuple[object, ...]:
        """Request one current frame from each explicitly rendered worker."""

        for connection in self._connections:
            connection.send(("render", None))
        frames: list[object] = []
        for index, connection in enumerate(self._connections):
            message = self._receive(connection, index)
            if message[0] != "ok":
                raise RuntimeError(f"fleet worker {index} render failed.")
            frames.append(message[1])
        return tuple(frames)

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Validate and load the logical reset coordinate."""

        if state.get("schema_version") != 1 or state.get("seed") != self.seed or state.get("num_environments") != self.num_environments:
            raise ValueError("fleet state schema or dimensions are incompatible.")
        value = state.get("reset_round")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("fleet reset_round is invalid.")
        self._reset_round = value

    def close(self) -> None:
        """Close workers idempotently and report stuck PIDs."""

        if getattr(self, "_closed", False):
            return
        self._closed = True
        started = time.perf_counter()
        for connection in self._connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for index, (connection, process) in enumerate(zip(self._connections, self._processes, strict=True)):
            try:
                if connection.poll(self._timeout):
                    connection.recv()
            except (EOFError, OSError):
                pass
            process.join(timeout=self._timeout)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
                raise RuntimeError(f"fleet worker {index} did not close; pid={process.pid}.")
            connection.close()
        self._connections.clear()
        self._processes.clear()
        self.shutdown_seconds = time.perf_counter() - started

    @property
    def worker_pids(self) -> list[int]:
        """Return currently owned worker PIDs for diagnostics."""

        return [process.pid for process in self._processes if process.pid is not None]


__all__ = [
    "ASYNC_START_METHOD",
    "AsyncMultiStepEnvironmentFleet",
    "MultiStepEnvironmentFleet",
    "SyncMultiStepEnvironmentFleet",
]
