"""Serial and batched Robomimic low-dimensional episode evaluation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import imageio.v2 as imageio
import numpy as np
import numpy.typing as npt
import torch

from dp_modified.core.types import EvalResult, ObsBatch, ProgressUpdate
from dp_modified.diagnostics.action import ActionDeltaAccumulator as _ActionDeltaAccumulator
from dp_modified.diagnostics.types import DiagnosticOptions, DiagnosticThresholds
from dp_modified.core.specs import ModelSpec, ObservationField, ObservationSpec
from dp_modified.envs.base import EnvironmentFactory
from dp_modified.envs.diagnostic_adapters import adapter_for_environment
from dp_modified.eval.base import BaseEvaluator, ProgressCallback
from dp_modified.policy.protocols import (
    EvaluationPolicy,
    SeededEvaluationPolicy,
)
from dp_modified.rl.collection import (
    AsyncMultiStepEnvironmentFleet,
    ObservationMapping,
)


@dataclass(frozen=True)
class _ContinuousActionSpec:
    """Pickle-safe continuous action shape passed to spawned evaluators."""

    shape: tuple[int, ...]


@dataclass(frozen=True)
class RobomimicLowdimEvaluatorOptions:
    """Bounded evaluation scope for the Lift lowdim task."""

    episodes: int = 1
    max_steps: int = 300
    start_seed: int = 100000
    n_vis: int = 0
    fps: int = 20
    policy_seed: int | None = None
    episode_batch_size: int = 1
    stop_on_success: bool = False

    def __post_init__(self) -> None:
        """Validate episode, step, video, and seed ranges."""

        if self.episodes <= 0 or self.max_steps <= 0:
            raise ValueError("episodes and max_steps must be positive.")
        if self.start_seed < 0:
            raise ValueError("start_seed must be non-negative.")
        if self.n_vis < 0 or self.n_vis > self.episodes:
            raise ValueError("n_vis must be between zero and episodes.")
        if self.fps <= 0:
            raise ValueError("fps must be positive.")
        if self.policy_seed is not None and self.policy_seed < 0:
            raise ValueError("policy_seed must be non-negative.")
        if self.episode_batch_size <= 0:
            raise ValueError("episode_batch_size must be positive.")
        if not isinstance(self.stop_on_success, bool):
            raise ValueError("stop_on_success must be bool.")
        if self.stop_on_success and self.episode_batch_size != 1:
            raise ValueError("stop_on_success requires serial episode evaluation.")


class RobomimicLowdimEvaluator(BaseEvaluator):
    """Run one policy in fresh serial or batched low-dimensional episodes."""

    def __init__(
        self,
        options: RobomimicLowdimEvaluatorOptions,
        *,
        environment_factory: EnvironmentFactory,
        output_dir: Path,
        device: torch.device,
        observation_steps: int,
        action_steps: int,
        observation_dim: int = 19,
        action_dim: int = 7,
        diagnostic_options: DiagnosticOptions = DiagnosticOptions(),
        diagnostic_thresholds: DiagnosticThresholds = DiagnosticThresholds(),
    ) -> None:
        """Initialize the task evaluator.

        Args:
            options: Episode count, time limit, seed schedule, and video scope.
            environment_factory: Task-owned factory for fresh Lift wrappers.
            output_dir: Run directory receiving representative videos.
            device: Device on which policy observation batches are created.
            observation_steps: History length expected by the policy.
            action_steps: Number of predicted actions executed per query.
            observation_dim: Concatenated low-dimensional state width ``D``.
            action_dim: Fixed normalized action width for this task.
        """

        if min(observation_steps, action_steps, observation_dim, action_dim) <= 0:
            raise ValueError("observation/action steps and dimensions must be positive.")
        self.options = options
        self.diagnostic_options = diagnostic_options
        self.diagnostic_thresholds = diagnostic_thresholds
        self.environment_factory = environment_factory
        self.output_dir = Path(output_dir)
        self.device = device
        self.observation_steps = observation_steps
        self.action_steps = action_steps
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.policy_seed = options.start_seed if options.policy_seed is None else options.policy_seed
        self.video_dir = self.output_dir / "media" / "videos"
        if options.n_vis > 0:
            self.video_dir.mkdir(parents=True, exist_ok=True)

    @property
    def progress_total(self) -> int:
        """Return the maximum number of simulator steps."""

        return self.options.episodes * self.options.max_steps

    def _run_task(
        self,
        *,
        policy: EvaluationPolicy,
        epoch: int | None,
        progress: ProgressCallback | None,
    ) -> EvalResult:
        """Run episode evaluation with the configured batch size."""


        if self.options.episode_batch_size > 1:
            return self._run_batched_episode_protocol(policy=policy, epoch=epoch, progress=progress)
        return self._run_episode_protocol(policy=policy, epoch=epoch, progress=progress)

    def _run_batched_episode_protocol(
        self,
        *,
        policy: EvaluationPolicy,
        epoch: int | None,
        progress: ProgressCallback | None,
    ) -> EvalResult:
        """Run episode waves with serial-equivalent action-chunk boundaries.

        Batched waves use a new policy RNG seed derived from the first episode
        seed. Completed slots continue stepping to keep the policy batch full,
        but their later transitions do not contribute to episode metrics.

        Args:
            policy: Evaluation policy accepting a `(B, To, D)` low-dimensional
                float32 state batch and returning float32 `(B, Ta, Da)` actions.
            epoch: Lifecycle coordinate used to name captured video artifacts.
            progress: Optional callback receiving one update per primitive step.

        Returns:
            Stable evaluation metrics and metadata ordered by episode seed.
            Success ends an episode after its current chunk unless
            ``stop_on_success`` requests primitive termination; termination,
            truncation, and the primitive-step budget end it immediately.
            Chunk reward sums are divided by the configured Ta, including
            partial final chunks, as in the serial episode protocol.
        """

        batch_size = self.options.episode_batch_size
        episode_seeds = [self.options.start_seed + i for i in range(self.options.episodes)]
        rewards: list[float] = []
        cumulative_rewards: list[float] = []
        successes: list[float] = []
        source_successes: list[float] = []
        chunk_rewards: list[list[float]] = []
        out_of_range_counts: list[int] = []
        steps_per_episode: list[int] = []
        wave_policy_seeds: list[int] = []
        artifacts: dict[str, Path] = {}
        action_deltas = _ActionDeltaAccumulator(self.action_dim)
        seeded_policy = policy if isinstance(policy, SeededEvaluationPolicy) else None
        model_spec = ModelSpec(
            ObservationSpec({"state": ObservationField((self.observation_dim,), "low_dim")}),
            self.action_dim,
        )
        action_spec = _ContinuousActionSpec((self.action_dim,))
        for wave_start in range(0, self.options.episodes, batch_size):
            wave_seeds = episode_seeds[wave_start : wave_start + batch_size]
            wave_policy_seed = self.policy_seed + wave_seeds[0]
            wave_policy_seeds.append(wave_policy_seed)
            if seeded_policy is not None:
                seeded_policy.begin_evaluation(wave_policy_seed)
            vector = AsyncMultiStepEnvironmentFleet(
                self.environment_factory,
                seed=wave_seeds[0],
                model_spec=model_spec,
                observation_steps=self.observation_steps,
                # Execute primitives individually to honor arbitrary evaluator
                # step caps without changing the shared fleet chunk protocol.
                action_steps=1,
                action_spec=action_spec,
                num_environments=len(wave_seeds),
                mode="eval",
                gamma=1.0,
                bootstrap_on_truncation=True,
                render_mode="rgb_array" if wave_start < self.options.n_vis else None,
                diagnostic_thresholds=self.diagnostic_thresholds,
                diagnostic_enabled=self.diagnostic_options.preset != "off",
            )
            try:
                raw_observations = vector.reset_all(reset_round=0)
                observations = _state_observation_from_mapping(_stack_observations(raw_observations))
                wave_frames: list[list[npt.NDArray[np.uint8]]] = [[] for _ in wave_seeds]
                if self.options.n_vis > wave_start:
                    initial_frames = vector.render_all()
                    for index in range(len(wave_seeds)):
                        if wave_start + index < self.options.n_vis:
                            wave_frames[index].append(_normalize_render_frame(initial_frames[index]))
                active = [True] * len(wave_seeds)
                wave_rewards = [0.0] * len(wave_seeds)
                wave_peak_rewards = [0.0] * len(wave_seeds)
                wave_cumulative = [0.0] * len(wave_seeds)
                wave_successes = [False] * len(wave_seeds)
                wave_steps = [0] * len(wave_seeds)
                wave_chunks: list[list[float]] = [[] for _ in wave_seeds]
                wave_ranges = [0] * len(wave_seeds)
                previous_actions: list[np.ndarray[Any, Any] | None] = [None] * len(wave_seeds)
                while any(active):
                    batch = ObsBatch({"state": torch.as_tensor(observations, device=self.device)})
                    output = policy.predict_action(batch)
                    action_chunk = output.action.detach().to(device="cpu", dtype=torch.float32)
                    if (
                        action_chunk.ndim != 3
                        or action_chunk.shape[0] != len(wave_seeds)
                        or action_chunk.shape[1] < self.action_steps
                        or action_chunk.shape[2] != self.action_dim
                    ):
                        raise ValueError(
                            "batched lowdim policy action must have shape "
                            f"({len(wave_seeds)}, Ta>={self.action_steps}, {self.action_dim}), "
                            f"got {tuple(action_chunk.shape)}"
                        )
                    action_chunk = action_chunk[:, :self.action_steps]
                    if not bool(torch.isfinite(action_chunk).all().item()):
                        raise FloatingPointError("batched lowdim policy emitted a non-finite action.")
                    chunk_active = active.copy()
                    chunk_reward = [0.0] * len(wave_seeds)
                    for action_index in range(self.action_steps):
                        results = vector.step_all(action_chunk[:, action_index:action_index + 1].numpy())
                        next_observations = []
                        for index, result in enumerate(results):
                            next_observations.append(
                                result.reset_observation if result.reset_observation is not None else result.next_observation
                            )
                            was_active = active[index]
                            if wave_frames[index] and was_active:
                                if result.render_frame is None:
                                    raise ValueError("rendering fleet did not return a frame for a captured episode.")
                                wave_frames[index].append(_normalize_render_frame(result.render_frame))
                            if not was_active:
                                continue
                            if result.diagnostic_initial is not None and result.diagnostic_semantics is not None and result.diagnostic_records:
                                self.diagnostic_session.begin_worker(replace(result.diagnostic_initial, episode_id=wave_seeds[index], env_id=0), result.diagnostic_semantics, result.diagnostic_capabilities, result.diagnostic_records[0].dt_s, result.diagnostic_protocol)
                            for diagnostic_record in result.diagnostic_records:
                                self.diagnostic_session.observe_record(replace(diagnostic_record, episode_id=wave_seeds[index], env_id=0, chunk_id=len(wave_chunks[index]), chunk_index=action_index, truncated=diagnostic_record.truncated or wave_steps[index] + 1 >= self.options.max_steps))
                            if result.executed_steps != 1 or result.primitive_rewards.shape != (1,):
                                raise ValueError("batched episode fleet must execute exactly one primitive per request.")
                            action = action_chunk[index, action_index].numpy()
                            previous_actions[index] = action_deltas.add_executed_action(
                                action, previous_action=previous_actions[index], starts_chunk=action_index == 0
                            )
                            wave_ranges[index] += int(np.any((action < -1.0) | (action > 1.0)))
                            reward = float(result.primitive_rewards[0])
                            wave_peak_rewards[index] = max(wave_peak_rewards[index], reward)
                            wave_cumulative[index] += reward
                            chunk_reward[index] += reward
                            wave_successes[index] = wave_successes[index] or result.success
                            wave_steps[index] += 1
                            if self.options.stop_on_success and result.success:
                                active[index] = False
                            if result.terminated or result.truncated or wave_steps[index] >= self.options.max_steps:
                                active[index] = False
                            if progress is not None:
                                progress(ProgressUpdate(advance=1, total=self.progress_total, phase="rollout", fields={"episode": wave_start + index, "seed": wave_seeds[index], "steps": wave_steps[index], "reward": wave_peak_rewards[index], "success": int(wave_successes[index])}))
                        observations = _state_observation_from_mapping(_stack_observations(next_observations))
                        if not any(active):
                            break
                    for index, was_active in enumerate(chunk_active):
                        if was_active:
                            wave_chunks[index].append(chunk_reward[index])
                            wave_rewards[index] = max(wave_chunks[index]) / self.action_steps
                            if wave_successes[index]:
                                active[index] = False
                # Completion order can differ across slots. Emit every
                # per-episode field by slot index so metadata remains aligned
                # with ``episode_seeds`` and the global result arrays.
                for index in range(len(wave_seeds)):
                    if self.diagnostic_session.rollout is not None:
                        self.diagnostic_session.end(wave_seeds[index])
                    rewards.append(wave_rewards[index])
                    cumulative_rewards.append(wave_cumulative[index])
                    successes.append(float(wave_successes[index]))
                    source_successes.append(float(wave_rewards[index] >= 1.0))
                    chunk_rewards.append(wave_chunks[index])
                    out_of_range_counts.append(wave_ranges[index])
                    steps_per_episode.append(wave_steps[index])
                    if wave_frames[index]:
                        path = self._save_video(
                            wave_frames[index],
                            episode_seed=wave_seeds[index],
                            epoch=epoch,
                            reward=wave_rewards[index],
                        )
                        artifacts[f"eval/episode_{wave_seeds[index]}"] = path
            finally:
                vector.close()
                if seeded_policy is not None:
                    seeded_policy.end_evaluation()

        metrics = {
            "eval/reward": float(np.mean(rewards)),
            "eval/success_rate": float(np.mean(successes)),
            "eval/source_success_rate": float(np.mean(source_successes)),
            "eval/best_reward": float(np.max(rewards)),
            "eval/out_of_range_action_count": int(sum(out_of_range_counts)),
            "eval/cumulative_reward": float(np.mean(cumulative_rewards)),
            "eval/episode_return": float(np.mean(cumulative_rewards)),
            "eval/benchmark_score": float(np.mean(rewards)),
            "eval/steps": int(sum(steps_per_episode)),
        }
        metrics.update(action_deltas.metrics())
        return EvalResult(
            metrics=metrics,
            artifacts=artifacts,
            metadata={
                "evaluation_protocol": "batched_episodes",
                "episode_batch_size": batch_size,
                "action_steps": self.action_steps,
                "environment_seed_scope": "construction_and_reset",
                "episode_seeds": episode_seeds,
                "wave_policy_seeds": wave_policy_seeds,
                "episode_rewards": rewards,
                "episode_cumulative_rewards": cumulative_rewards,
                "episode_successes": successes,
                "episode_source_successes": source_successes,
                "episode_source_chunk_rewards": chunk_rewards,
                "episode_out_of_range_action_counts": out_of_range_counts,
                "episode_steps": steps_per_episode,
                "policy_rng_contract": "base_policy_seed + first_episode_seed per wave",
            },
        )

    def _run_episode_protocol(
        self,
        *,
        policy: EvaluationPolicy,
        epoch: int | None,
        progress: ProgressCallback | None,
    ) -> EvalResult:
        """Run episodes with construction and reset randomness tied to each seed.

        Args:
            policy: Policy mapping float observation histories to action chunks.
            epoch: Optional checkpoint coordinate used for video filenames.
            progress: Optional callback receiving primitive-step progress.

        Returns:
            Task metrics and per-episode outcomes, with construction/reset seed
            scope recorded in metadata. Each episode has a raw-step cap.
        """

        rewards: list[float] = []
        cumulative_rewards: list[float] = []
        successes: list[float] = []
        source_successes: list[float] = []
        episode_source_chunk_rewards: list[list[float]] = []
        out_of_range_action_counts: list[int] = []
        steps_per_episode: list[int] = []
        action_deltas = _ActionDeltaAccumulator(self.action_dim)
        artifacts: dict[str, Path] = {}
        for episode_index in range(self.options.episodes):
            episode_seed = self.options.start_seed + episode_index
            save_video = episode_index < self.options.n_vis
            # Robosuite samples geometry (including Lift cube size) in its
            # constructor, before the wrapper applies the seed at reset.
            # Seed here too so preceding rollouts cannot change this scene.
            np.random.seed(episode_seed)
            environment = self.environment_factory.make(
                mode="eval",
                render_mode="rgb_array" if save_video else None,
                seed=episode_seed,
            )
            try:
                reset_result = environment.reset()
                observation, _ = _unpack_reset(reset_result)
                adapter = adapter_for_environment(environment, self.action_dim, fallback_dt_s=.05)
                self.diagnostic_session.begin(adapter, episode_seed)
                state = _state_from_observation(observation, self.observation_dim)
                history = [state]
                frames = [_render(environment)] if save_video else []
                max_reward = 0.0
                cumulative_reward = 0.0
                success = False
                episode_done = False
                chunk_rewards: list[float] = []
                steps = 0
                out_of_range_actions = 0
                previous_action: np.ndarray[Any, Any] | None = None
                while steps < self.options.max_steps and not episode_done:
                    batch = self._history_to_batch(history)
                    output = policy.predict_action(batch)
                    action_chunk = output.action.detach().to(device=self.device, dtype=torch.float32)
                    if action_chunk.ndim != 3 or action_chunk.shape[0] != 1:
                        raise ValueError(
                            "Robomimic lowdim policy action must have shape (1, Ta, Da), "
                            f"got {tuple(action_chunk.shape)}."
                        )
                    if action_chunk.shape[2] != self.action_dim or action_chunk.shape[1] < self.action_steps:
                        raise ValueError(
                            "Robomimic lowdim policy action chunk is incompatible with task contract: "
                            f"{tuple(action_chunk.shape)}."
                        )
                    chunk_reward = 0.0
                    for action_index, action_tensor in enumerate(action_chunk[0, : self.action_steps]):
                        action = action_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
                        if not np.isfinite(action).all():
                            raise FloatingPointError("Robomimic lowdim policy emitted a non-finite action.")
                        previous_action = action_deltas.add_executed_action(
                            action,
                            previous_action=previous_action,
                            starts_chunk=action_index == 0,
                        )
                        out_of_range_actions += int(bool(np.any((action < -1.0) | (action > 1.0))))
                        result = environment.step(action)
                        next_observation, reward, terminated, truncated, info = _unpack_step(result)
                        state = _state_from_observation(next_observation, self.observation_dim)
                        history.append(state)
                        history = history[-self.observation_steps :]
                        reward_value = float(reward)
                        max_reward = max(max_reward, reward_value)
                        cumulative_reward += reward_value
                        chunk_reward += reward_value
                        success = success or _extract_success(info)
                        steps += 1
                        self.diagnostic_session.observe(episode_seed, 0, action, chunk_id=len(chunk_rewards), chunk_index=action_index, reward=reward_value, success=_extract_success(info), terminated=terminated, truncated=truncated or steps >= self.options.max_steps, info=info)
                        if save_video:
                            frames.append(_render(environment))
                        if progress is not None:
                            progress(
                                ProgressUpdate(
                                    advance=1,
                                    total=self.progress_total,
                                    phase="rollout",
                                    fields={
                                        "episode": episode_index,
                                        "seed": episode_seed,
                                        "steps": steps,
                                        "reward": max_reward,
                                        "success": int(success),
                                    },
                                )
                            )
                        # Source-compatible SAC-Flow evaluation can stop on the
                        # successful primitive. The default retains the older
                        # full-chunk evaluator contract for other experiments.
                        if (
                            terminated
                            or truncated
                            or steps >= self.options.max_steps
                            or (self.options.stop_on_success and success)
                        ):
                            episode_done = True
                            break
                    chunk_rewards.append(chunk_reward)
                    if success:
                        # Task success stops only after the current source
                        # action chunk has been fully executed.
                        episode_done = True
                max_chunk_reward = max(chunk_rewards, default=0.0)
                source_reward = max_chunk_reward / self.action_steps
                rewards.append(source_reward)
                cumulative_rewards.append(cumulative_reward)
                successes.append(float(success))
                source_successes.append(float(source_reward >= 1.0))
                episode_source_chunk_rewards.append(chunk_rewards)
                out_of_range_action_counts.append(out_of_range_actions)
                steps_per_episode.append(steps)
                self.diagnostic_session.end(episode_seed)
                if frames:
                    path = self._save_video(frames, episode_seed=episode_seed, epoch=epoch, reward=source_reward)
                    artifacts[f"eval/episode_{episode_seed}"] = path
            finally:
                environment.close()

        metrics = {
                "eval/reward": float(np.mean(rewards)),
                "eval/success_rate": float(np.mean(successes)),
                "eval/source_success_rate": float(np.mean(source_successes)),
                "eval/best_reward": float(np.max(rewards)),
                "eval/out_of_range_action_count": int(sum(out_of_range_action_counts)),
                "eval/cumulative_reward": float(np.mean(cumulative_rewards)),
                "eval/episode_return": float(np.mean(cumulative_rewards)),
                "eval/benchmark_score": float(np.mean(rewards)),
                "eval/steps": int(sum(steps_per_episode)),
            }
        metrics.update(action_deltas.metrics())
        return EvalResult(
            metrics=metrics,
            artifacts=artifacts,
            metadata={
                "environment_seed_scope": "construction_and_reset",
                "episode_seeds": [self.options.start_seed + i for i in range(self.options.episodes)],
                "episode_rewards": rewards,
                "episode_cumulative_rewards": cumulative_rewards,
                "episode_successes": successes,
                "episode_source_successes": source_successes,
                "episode_source_chunk_rewards": episode_source_chunk_rewards,
                "episode_out_of_range_action_counts": out_of_range_action_counts,
                "episode_steps": steps_per_episode,
            },
        )


    def _history_to_batch(self, history: list[np.ndarray[Any, Any]]) -> ObsBatch:
        """Convert state history to the canonical ``(1, To, D)`` batch."""

        selected = history[-self.observation_steps :]
        if len(selected) < self.observation_steps:
            selected = [selected[0]] * (self.observation_steps - len(selected)) + selected
        array = np.stack(selected, axis=0).astype(np.float32, copy=False)
        return ObsBatch(data={"state": torch.as_tensor(array[None], device=self.device)})

    def _save_video(
        self,
        frames: list[npt.NDArray[np.uint8]],
        *,
        episode_seed: int,
        epoch: int | None,
        reward: float,
    ) -> Path:
        """Encode representative frames without converting arrays to Python lists.

        Args:
            frames: Ordered uint8 RGB arrays shaped ``(H,W,3)`` from ``_render``.
            episode_seed: Episode seed included in the existing artifact name.
            epoch: Optional checkpoint coordinate for the artifact name.
            reward: Task-reported reward included in the artifact name.

        Returns:
            MP4 path encoded with the configured FPS and original frame order.
            Input arrays are passed directly to imageio; no pixel transform is added.
        """

        epoch_part = "standalone" if epoch is None else f"step{epoch:08d}"
        path = self.video_dir / f"{epoch_part}_robomimic_seed{episode_seed}_reward{reward:.3f}.mp4"
        # The third-party stub requires an invariant List[ArrayLike]. Rebuild
        # only the outer list; retain the original uint8 arrays without pixel copies.
        imageio_frames: list[npt.ArrayLike] = list(frames)
        imageio.mimsave(path, imageio_frames, fps=self.options.fps)
        return path


def _stack_observations(observations: list[ObservationMapping] | tuple[ObservationMapping, ...]) -> ObservationMapping:
    """Stack singleton fleet observation mappings without flattening leaves."""

    if not observations or any(set(value) != set(observations[0]) for value in observations):
        raise ValueError("batched Robomimic evaluation observations must share their fields.")
    return {
        key: np.stack([value[key] for value in observations], axis=0).astype(np.float32, copy=False)
        for key in observations[0]
    }


def _state_observation_from_mapping(observation: ObservationMapping) -> np.ndarray[Any, Any]:
    """Extract the singleton state field from one batched vector mapping."""

    state = observation.get("state")
    if state is None:
        raise ValueError("batched Robomimic evaluation requires observation field 'state'.")
    return np.asarray(state, dtype=np.float32)


def _state_from_observation(
    observation: object,
    observation_dim: int,
) -> np.ndarray[Any, Any]:
    """Extract one normalized state vector from a Gym mapping."""

    if not isinstance(observation, Mapping) or "state" not in observation:
        raise ValueError("Robomimic lowdim observation must contain a 'state' field.")
    state = np.asarray(observation["state"], dtype=np.float32)
    if state.shape != (observation_dim,):
        raise ValueError(
            "Robomimic lowdim state has an incompatible shape: "
            f"expected {(observation_dim,)}, got {state.shape}."
        )
    if not np.isfinite(state).all():
        raise ValueError("Robomimic lowdim state must be finite.")
    return state


def _extract_success(info: Mapping[str, object]) -> bool:
    """Extract the task success flag from canonical or legacy info."""

    value = info.get("is_success", info.get("success", False))
    if isinstance(value, Mapping):
        return bool(value.get("task", any(bool(item) for item in value.values())))
    return bool(value)


def _unpack_reset(result: object) -> tuple[object, Mapping[str, object]]:
    """Accept Gymnasium two-value and legacy one-value reset results."""

    if isinstance(result, tuple) and len(result) == 2:
        observation, info = result
        return observation, info if isinstance(info, Mapping) else {}
    return result, {}


def _unpack_step(result: object) -> tuple[object, float, bool, bool, Mapping[str, object]]:
    """Accept Gymnasium five-value and legacy four-value step results."""

    if not isinstance(result, tuple) or len(result) not in {4, 5}:
        raise TypeError("Robomimic lowdim environment step must return four or five values.")
    if len(result) == 4:
        observation, reward, done, info = result
        return observation, float(reward), bool(done), False, info if isinstance(info, Mapping) else {}
    observation, reward, terminated, truncated, info = result
    return (
        observation,
        float(reward),
        bool(terminated),
        bool(truncated),
        info if isinstance(info, Mapping) else {},
    )


def _render(environment: Any) -> npt.NDArray[np.uint8]:
    """Normalize one third-party render result to the video array contract.

    Args:
        environment: Third-party environment exposing a callable RGB/RGBA render method.

    Returns:
        Uint8 ``(H,W,3)`` RGB array; alpha is removed and other dtypes are converted.
    """

    render = getattr(environment, "render", None)
    if not callable(render):
        raise ValueError("Lift video capture requested, but environment has no render method.")
    return _normalize_render_frame(render())


def _normalize_render_frame(value: object) -> npt.NDArray[np.uint8]:
    """Normalize one already-rendered RGB/RGBA value to uint8 RGB."""

    frame = np.asarray(value)
    if frame.ndim != 3 or frame.shape[-1] not in {3, 4}:
        raise ValueError(f"Lift render must be HWC RGB/RGBA, got {frame.shape}.")
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating) and frame.size and float(frame.max()) <= 1.0:
            frame = frame * 255.0
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame
