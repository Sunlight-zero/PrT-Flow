"""TorchRL 0.6 synchronous collection with canonical transition output."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

import torch
from tensordict import TensorDictBase
from torchrl.collectors import SyncDataCollector
from torchrl.envs.utils import ExplorationType

from dp_modified.envs.base import EnvironmentFactory, EnvironmentMode, SuccessSpec
from dp_modified.policy.protocols import EnvironmentPolicy
from dp_modified.rl.contracts.collection import CollectedBatch, CollectionFacts, EpisodeOutcome
from dp_modified.rl.collection.episode_statistics import EpisodeAccumulator, parse_episode_generation
from dp_modified.rl.contracts.types import validate_transition_contract
from dp_modified.rl.integrations.torchrl.environment import make_torchrl_environment
from dp_modified.rl.integrations.torchrl.policy import TorchRLPolicyCallableAdapter


class TorchRLSyncCollectorAdapter:
    """Hide TorchRL while enforcing exact warmup, seed, and boundary semantics."""

    def __init__(
        self,
        factory: EnvironmentFactory,
        policy: EnvironmentPolicy,
        *,
        frames_per_batch: int,
        total_frames: int,
        init_random_frames: int = 0,
        seed: int = 0,
        device: torch.device = torch.device("cpu"),
        storing_device: torch.device = torch.device("cpu"),
        policy_device: torch.device | None = None,
        env_device: torch.device | None = None,
        mode: EnvironmentMode = "train",
    ) -> None:
        """Build a finite collector whose constructor probe is stateless.

        Args:
            factory: Provider for independent seeded Gymnasium environments.
            policy: Environment-facing policy writing float32 actions.
            frames_per_batch: Maximum number of transitions in one yielded batch.
            total_frames: Finite transition budget for this collector.
            init_random_frames: Exact number of initial spec-random actions.
            seed: Root environment and warmup seed.
            device: TorchRL collector device.
            storing_device: Device of yielded transition storage.
            policy_device: Optional policy execution device.
            env_device: Optional environment execution device.
            mode: Training or deterministic evaluation interaction mode.
        """

        if frames_per_batch <= 0 or total_frames <= 0:
            raise ValueError("collector frames_per_batch and total_frames must be positive.")
        if init_random_frames < 0 or init_random_frames > total_frames:
            raise ValueError("init_random_frames must be in [0, total_frames].")
        self.factory = factory
        self.policy = policy
        self.frames_per_batch = frames_per_batch
        self.total_frames = total_frames
        self.init_random_frames = init_random_frames
        self.seed = int(seed)
        self.device = device
        self.storing_device = storing_device
        self.policy_device = policy_device
        self.env_device = env_device
        self.mode = mode
        self._frames_collected = 0
        self._trajectory_id = 0
        self._step_in_trajectory = 0
        self._episode_accumulator = EpisodeAccumulator()
        self._callable_policy: TorchRLPolicyCallableAdapter
        self._collector: SyncDataCollector
        self._build(total_frames=total_frames)

    def _build(self, *, total_frames: int) -> None:
        """Create the backend with probe mode enabled only during construction.

        Args:
            total_frames: Positive remaining transition budget assigned to the
                newly constructed TorchRL backend.

        Returns:
            ``None`` after TorchRL has accepted the single authoritative
            callable without making a device-local copy.
        """

        probe = make_torchrl_environment(self.factory, mode=self.mode, seed=self.seed)
        action_spec = probe.action_spec
        probe.close()
        self._callable_policy = TorchRLPolicyCallableAdapter(
            self.policy,
            deterministic=self.mode == "eval",
            action_spec=action_spec,
            random_frames=self.init_random_frames,
        )
        # Move the complete stateful callable before giving it to TorchRL. If
        # TorchRL performs the move itself, it deep-copies the module and splits
        # ownership of warmup counters, method RNG, and action queues.
        effective_policy_device = self.policy_device if self.policy_device is not None else self.device
        self._callable_policy.to(effective_policy_device)
        self._callable_policy.set_probe_mode(True)
        self._collector = SyncDataCollector(
            lambda: make_torchrl_environment(self.factory, mode=self.mode, seed=self.seed),
            self._callable_policy,
            frames_per_batch=min(self.frames_per_batch, total_frames),
            total_frames=total_frames,
            device=self.device,
            storing_device=self.storing_device,
            policy_device=self.policy_device,
            env_device=self.env_device,
            init_random_frames=0,
            split_trajs=False,
            exploration_type=ExplorationType.DETERMINISTIC,
            reset_when_done=True,
        )
        self._callable_policy.set_probe_mode(False)
        backend_policy = self._collector.policy
        if backend_policy is not self._callable_policy:
            self._collector.shutdown()
            raise RuntimeError(
                "SyncDataCollector copied the stateful collection policy; "
                "collector checkpoint state would have ambiguous ownership."
            )
        backend_policy.set_probe_mode(False)

    def __iter__(self) -> Iterator[CollectedBatch]:
        """Yield canonical batches after validating their transition fields."""

        if self._frames_collected >= self.total_frames:
            return
        for batch in self._collector:
            self._normalize_batch(batch)
            validate_transition_contract(batch)
            self._frames_collected += int(batch.batch_size[0])
            outcomes: list[EpisodeOutcome] = []
            count = int(batch.batch_size[0])
            success_defined = getattr(self.factory, "success_spec", SuccessSpec(defined=False)).defined
            for row in range(count):
                success = bool(batch.get(("next", "success"))[row].item()) if success_defined else None
                outcome = self._episode_accumulator.observe(environment_slot=0,
                    trajectory_id=int(batch.get(("collector", "trajectory_id"))[row].item()), row=row,
                    primitive_rewards=[float(batch.get(("next", "reward"))[row].item())],
                    success=success, terminated=bool(batch.get(("next", "terminated"))[row].item()),
                    truncated=bool(batch.get(("next", "truncated"))[row].item()))
                if outcome is not None:
                    outcomes.append(outcome)
            facts = CollectionFacts(torch.ones(count, dtype=torch.int64), "primitive", "environment",
                tuple(outcomes), self._episode_accumulator.drain_discarded())
            yield CollectedBatch(transitions=batch, facts=facts)

    def update_policy_weights(self) -> None:
        """Validate that collector and learner still share one policy object.

        Returns:
            ``None``. Actor parameter updates are already visible through the
            shared authoritative object, so no state-dict synchronization is
            performed that could overwrite counters, RNG, or action queues.
        """

        self._authoritative_policy()

    def state_dict(self) -> Mapping[str, object]:
        """Return backend counters and explicit seed ownership state.

        Returns:
            Versioned counters sufficient for a new-episode resume boundary.
        """

        return {
            "schema_version": 2,
            "episode_generation": self._episode_accumulator.generation,
            "seed": self.seed,
            "frames_collected": self._frames_collected,
            "trajectory_id": self._trajectory_id,
            "step_in_trajectory": self._step_in_trajectory,
            "interaction_frames": int(self._authoritative_policy().interaction_frames.item()),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Validate persisted counters without pretending to restore dynamics.

        Args:
            state: Versioned collector state produced by :meth:`state_dict`.
        """

        schema_version = state.get("schema_version", -1)
        if not isinstance(schema_version, int) or schema_version != 2:
            raise ValueError("unsupported collector state schema.")
        generation = parse_episode_generation(state)
        for name in ("seed", "frames_collected", "trajectory_id", "step_in_trajectory", "interaction_frames"):
            if not isinstance(state.get(name), int):
                raise ValueError(f"collector state field {name!r} must be an integer.")
        frames_collected = cast(int, state["frames_collected"])
        interaction_frames = cast(int, state["interaction_frames"])
        if frames_collected < 0 or frames_collected > self.total_frames:
            raise ValueError("collector frames_collected must be in [0, total_frames].")
        if interaction_frames != frames_collected:
            raise ValueError(
                "collector interaction_frames must equal frames_collected; "
                "the checkpoint does not contain authoritative collection state."
            )
        self._episode_accumulator.restore_generation(generation)
        self.seed = cast(int, state["seed"])
        self._frames_collected = frames_collected
        self._trajectory_id = cast(int, state["trajectory_id"])
        self._step_in_trajectory = cast(int, state["step_in_trajectory"])
        self._authoritative_policy().interaction_frames.fill_(interaction_frames)

    def on_resume_boundary(self, *, trajectory_id: int) -> None:
        """Rebuild a fresh collector for the remaining budget and new episode.

        Args:
            trajectory_id: Strictly newer trajectory id assigned to resumed
                environment interaction.
        """

        if trajectory_id <= self._trajectory_id:
            raise ValueError("resume trajectory_id must be strictly greater than the saved id.")
        self._episode_accumulator.discard("resume")
        remaining = self.total_frames - self._frames_collected
        self._collector.shutdown()
        self._callable_policy.on_resume_boundary()
        self._trajectory_id = trajectory_id
        self._step_in_trajectory = 0
        self._callable_policy.interaction_frames.fill_(self._frames_collected)
        if remaining > 0:
            self._build(total_frames=remaining)
            self._callable_policy.interaction_frames.fill_(self._frames_collected)

    def _authoritative_policy(self) -> TorchRLPolicyCallableAdapter:
        """Return the single callable that owns all mutable collection state.

        Returns:
            The exact adapter shared by the algorithm and TorchRL backend.

        Raises:
            RuntimeError: If a backend replacement or copy has split state
                ownership after construction.
        """

        backend_policy = self._collector.policy
        if backend_policy is not self._callable_policy:
            raise RuntimeError("collector backend no longer uses the authoritative collection policy object.")
        if backend_policy.policy is not self.policy:
            raise RuntimeError("collector backend no longer wraps the authoritative algorithm policy object.")
        return cast(TorchRLPolicyCallableAdapter, self._callable_policy)

    def shutdown(self) -> None:
        """Close TorchRL collector resources."""

        self._collector.shutdown()

    def _normalize_batch(self, batch: TensorDictBase) -> None:
        """Normalize terminal fields and assign explicit trajectory markers."""

        terminated = batch.get(("next", "terminated"))
        truncated = batch.get(("next", "truncated"))
        done = terminated | truncated
        batch.set(("next", "done"), done)
        count = int(batch.batch_size[0])
        trajectory_values: list[int] = []
        step_values: list[int] = []
        for index in range(count):
            trajectory_values.append(self._trajectory_id)
            step_values.append(self._step_in_trajectory)
            if bool(done[index].reshape(-1)[0].item()):
                self._trajectory_id += 1
                self._step_in_trajectory = 0
            else:
                self._step_in_trajectory += 1
        batch.set(("collector", "trajectory_id"), torch.tensor(trajectory_values, dtype=torch.int64, device=batch.device).reshape(count, 1))
        batch.set(("collector", "step_in_trajectory"), torch.tensor(step_values, dtype=torch.int64, device=batch.device).reshape(count, 1))
