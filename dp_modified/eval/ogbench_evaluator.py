"""Gymnasium rollout evaluator for generic OGBench low-dimensional tasks."""

from __future__ import annotations

from dp_modified.core.numpy_types import NumpyArray

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import gymnasium

import imageio.v2 as imageio
import numpy as np
import torch

from dp_modified.core.types import EvalResult, ObsBatch, ProgressUpdate
from dp_modified.envs.action_chunk import ActionChunkController
from dp_modified.envs.base import EnvironmentFactory
from dp_modified.envs.diagnostic_adapters import adapter_for_environment
from dp_modified.envs.ogbench_factory import OGBenchEnvironmentFactory
from dp_modified.eval.base import BaseEvaluator, ProgressCallback
from dp_modified.policy.protocols import EvaluationPolicy, PolicyRolloutSpec, RolloutSpecifiedPolicy
from dp_modified.diagnostics.types import DiagnosticOptions


@dataclass(frozen=True)
class OGBenchEvaluatorOptions:
    """Evaluation scope: fixed seeded panel or source RNG stream plus extra videos.

    In source_stream, start_seed labels episodes only; policy_seed is replaced
    by a fresh NumPy key per run. Video episodes never enter measured metrics.
    """

    max_steps: int = 1000
    n_episodes: int = 50
    n_vis: int = 0
    start_seed: int = 0
    fps: int = 20
    policy_seed: int | None = None
    observation_key: str = "state"
    sampling_protocol: Literal["fixed_panel", "source_stream"] = "fixed_panel"

    def __post_init__(self) -> None:
        """Resolve an omitted policy seed to the explicit episode seed base."""

        if self.sampling_protocol not in {"fixed_panel", "source_stream"}:
            raise ValueError("sampling_protocol must be fixed_panel or source_stream.")

        if self.policy_seed is None:
            object.__setattr__(self, "policy_seed", self.start_seed)


class OGBenchEvaluator(BaseEvaluator):
    """Evaluate executable action chunks in one explicitly named Gym env."""

    def __init__(
        self,
        options: OGBenchEvaluatorOptions,
        *,
        environment_name: str | None = None,
        output_dir: Path,
        device: torch.device,
        env_factory: EnvironmentFactory | Callable[[], gymnasium.Env[object, object]] | None = None,
        state_shape: tuple[int, ...] = (46,),
        action_dim: int = 5,
        diagnostic_options: DiagnosticOptions = DiagnosticOptions(),
    ) -> None:
        """Initialize rollout resources without importing the environment yet.

        Args:
            options: Maximum simulator steps, episode count, video count,
                seed offset, and video FPS.
            environment_name: Exact Gymnasium environment name retained for
                the legacy callable test seam. Production task construction
                passes ``env_factory`` whose factory owns this name.
            output_dir: Run directory receiving optional videos.
            device: Device used to construct ``ObsBatch`` tensors.
            env_factory: Optional factory returning a fresh environment. A
                zero-argument callable remains accepted for existing fake
                evaluator tests; production construction uses
                ``EnvironmentFactory.make``.
            state_shape: Expected flat environment state shape ``(D,)``.
            action_dim: Expected policy/environment action width ``Da``.

        Raises:
            ValueError: If rollout dimensions or counts are invalid.
        """

        if options.max_steps <= 0 or options.n_episodes <= 0:
            raise ValueError("OGBench max_steps and n_episodes must be positive.")
        if options.n_vis < 0 or options.n_vis > options.n_episodes:
            raise ValueError("OGBench n_vis must be between zero and n_episodes.")
        if options.fps <= 0 or not options.observation_key:
            raise ValueError("OGBench fps and observation_key must be valid.")
        if options.start_seed < 0:
            raise ValueError("OGBench start_seed must be non-negative.")
        if options.policy_seed is not None and options.policy_seed < 0:
            raise ValueError("OGBench policy_seed must be non-negative.")
        if len(state_shape) != 1 or state_shape[0] <= 0 or action_dim <= 0:
            raise ValueError("OGBench evaluator requires positive flat state/action dimensions.")
        self.options = options
        self.diagnostic_options = diagnostic_options
        self.environment_name = environment_name
        self.output_dir = Path(output_dir)
        self.device = device
        self.observation_key = options.observation_key
        self._policy_seed = options.policy_seed
        self.state_shape = state_shape
        self.action_dim = int(action_dim)
        self._env_factory = env_factory
        self.video_dir = self.output_dir / "media" / "videos"
        self.video_dir.mkdir(parents=True, exist_ok=True)

    @property
    def policy_seed(self) -> int | None:
        """Return a fresh source RNG key per session, or the fixed panel key."""
        if self.options.sampling_protocol == "source_stream":
            self._policy_seed = int(np.random.randint(0, 2**32))
        return self._policy_seed

    @property
    def progress_total(self) -> int:
        """Return the configured simulator-step progress total."""

        count = self.options.n_episodes
        if self.options.sampling_protocol == "source_stream":
            count += self.options.n_vis
        return self.options.max_steps * count

    def _run_task(
        self,
        *,
        policy: EvaluationPolicy,
        epoch: int | None,
        progress: ProgressCallback | None,
    ) -> EvalResult:
        """Run seeded episodes and aggregate reward/success metrics.

        Args:
            policy: Evaluation-mode policy returning ``action=(1,Ta,5)``.
            epoch: Optional training epoch used only in video filenames.
            progress: Callback receiving exact simulator-step advances.

        Returns:
            ``EvalResult`` with summed episode rewards, OR-aggregated
            ``info["success"]`` success rate, rollout counts, and optional
            video artifact paths. Metadata records episode ids and actual step
            counts but is not consumed by the shared trainer.
        """

        if not isinstance(policy, EvaluationPolicy):
            raise TypeError("OGBench evaluation requires the EvaluationPolicy.predict_action capability.")
        if not isinstance(policy, RolloutSpecifiedPolicy):
            raise TypeError("OGBench evaluation requires a policy.rollout_spec capability.")
        rollout_spec = policy.rollout_spec
        if rollout_spec.observation_steps != 1 or rollout_spec.action_dim != self.action_dim:
            raise ValueError(
                f"OGBench evaluation requires observation_steps=1 and action_dim={self.action_dim}, got "
                f"({rollout_spec.observation_steps}, {rollout_spec.action_dim})."
            )
        rewards: list[float] = []
        successes: list[float] = []
        step_counts: list[int] = []
        artifacts: dict[str, Path] = {}
        episode_ids: list[int] = []
        source_stream = self.options.sampling_protocol == "source_stream"
        count = self.options.n_episodes + (self.options.n_vis if source_stream else 0)
        shared_env = self._create_env() if source_stream else None
        try:
            for episode_index in range(count):
                episode_id = self.options.start_seed + episode_index
                measured = episode_index < self.options.n_episodes
                env = shared_env if shared_env is not None else self._create_env()
                try:
                    reward, success, steps, video = self._run_episode(
                        env, policy, rollout_spec=rollout_spec, episode_id=episode_id,
                        save_video=(not measured) if source_stream else episode_index < self.options.n_vis,
                        epoch=epoch, progress=progress, measured=measured,
                    )
                finally:
                    if shared_env is None:
                        self._close_env(env)
                if measured:
                    episode_ids.append(episode_id)
                    rewards.append(reward)
                    successes.append(float(success))
                    step_counts.append(steps)
                if video is not None:
                    artifacts[f"ogbench/episode_{episode_id}"] = video
        finally:
            if shared_env is not None:
                self._close_env(shared_env)

        mean_reward = float(np.mean(rewards))
        success_rate = float(np.mean(successes))
        metrics: dict[str, float | int] = {
            "eval/reward": mean_reward,
            "eval/episode_return": mean_reward,
            "eval/success_rate": success_rate,
            "ogbench/reward": mean_reward,
            "ogbench/success_rate": success_rate,
            "rollout/n": len(rewards),
            "ogbench/steps": int(sum(step_counts)),
        }
        return EvalResult(
            metrics=metrics,
            artifacts=artifacts,
            metadata={
                "episode_ids": episode_ids,
                "episode_rewards": rewards,
                "episode_successes": successes,
                "episode_steps": step_counts,
                "policy_seed": self._policy_seed,
                "sampling_protocol": self.options.sampling_protocol,
                "video_episodes_excluded": self.options.n_vis if source_stream else 0,
                "observation_key": self.observation_key,
                "policy_call_count": getattr(policy, "evaluation_call_count", None),
            },
        )

    def _run_episode(
        self,
        env: gymnasium.Env[object, object],
        policy: EvaluationPolicy,
        *,
        rollout_spec: PolicyRolloutSpec,
        episode_id: int,
        save_video: bool,
        epoch: int | None,
        progress: ProgressCallback | None,
        measured: bool = True,
    ) -> tuple[float, bool, int, Path | None]:
        """Execute one episode while consuming each predicted chunk in order.

        Args:
            env: Gymnasium-like environment with ``reset`` and five-value
                ``step`` methods.
            policy: Policy whose action output has shape ``(1, Ta, 5)``.
            rollout_spec: Executable observation/action horizons and dimensions.
            episode_id: Episode identifier; also the reset seed in fixed-panel mode.
            measured: Include this episode in diagnostic statistics.
            save_video: Whether to collect ``rgb_array`` frames.
            epoch: Optional epoch used in the artifact filename.
            progress: Optional step-progress callback.

        Returns:
            ``(episode_reward, success, actual_steps, video_path)``. Reward is
            the sum of all step rewards. Source mode uses final info success;
            fixed-panel mode ORs success across steps.
        """

        raw_observation, _ = env.reset() if self.options.sampling_protocol == "source_stream" else env.reset(seed=episode_id)
        adapter = adapter_for_environment(env, self.action_dim, fallback_dt_s=float(getattr(getattr(env, "unwrapped", env), "dt", 1.0)))
        if measured:
            self.diagnostic_session.begin(adapter, episode_id)
        history = [self._state_from_observation(raw_observation)]
        source_stream = self.options.sampling_protocol == "source_stream"
        frames = self._initial_frames(env, save_video and not source_stream)
        episode_reward = 0.0
        success = False
        steps = 0
        action_queue = ActionChunkController()
        action_queue.reset()
        try:
            while steps < self.options.max_steps:
                source_action = None
                if self.options.sampling_protocol == "source_stream":
                    # The source calls its actor even when a queued action will
                    # be executed; discarding that draw still advances the RNG.
                    source_action = policy.predict_action(self._history_to_batch(history, rollout_spec.observation_steps)).action
                if not action_queue.has_next():
                    obs_batch = self._history_to_batch(history, rollout_spec.observation_steps)
                    action = source_action if source_action is not None else policy.predict_action(obs_batch).action
                    if action.dtype != torch.float32 or tuple(action.shape) != (
                        1,
                        rollout_spec.action_steps,
                        rollout_spec.action_dim,
                    ):
                        raise ValueError(
                            "OGBench policy must return executable action shape "
                            f"(1,{rollout_spec.action_steps},{rollout_spec.action_dim}) float32, "
                            f"got {action.dtype} {tuple(action.shape)}."
                        )
                    action_queue.load(action[0].detach().to(dtype=torch.float32))

                env_action = torch.clamp(action_queue.pop(), -1.0, 1.0).cpu().numpy()
                next_observation, reward, terminated, truncated, info = env.step(env_action)
                history.append(self._state_from_observation(next_observation))
                history = history[-rollout_spec.observation_steps :]
                episode_reward += float(reward)
                step_success = bool(info.get("success", False) if isinstance(info, Mapping) else False)
                success = step_success if source_stream else success or step_success
                steps += 1
                if measured:
                    self.diagnostic_session.observe(episode_id, 0, np.asarray(env_action, np.float32), chunk_id=(steps - 1) // rollout_spec.action_steps, chunk_index=(steps - 1) % rollout_spec.action_steps, reward=float(reward), success=bool(info.get("success", False)) if isinstance(info, Mapping) else False, terminated=bool(terminated), truncated=bool(truncated) or steps >= self.options.max_steps, info=info if isinstance(info, Mapping) else {})
                # Source evaluation records every third post-step frame plus
                # the final frame, without an initial reset frame.
                if save_video and (not source_stream or steps % 3 == 0 or terminated or truncated or steps >= self.options.max_steps):
                    frames.append(self._render_frame(env))
                if terminated or truncated:
                    break
        finally:
            action_queue.reset()

        self._report_progress(progress, episode_id, steps, episode_reward, success)
        if steps < self.options.max_steps:
            self._report_progress(progress, episode_id, self.options.max_steps - steps, episode_reward, success)
        video = self._save_video(frames, episode_id=episode_id, epoch=epoch, reward=episode_reward)
        if measured:
            self.diagnostic_session.end(episode_id)
        return episode_reward, success, steps, video

    def _create_env(self) -> gymnasium.Env[object, object]:
        """Create a fresh evaluation environment through the injected seam."""

        if self._env_factory is not None:
            render_mode = "rgb_array" if self.options.n_vis > 0 else None
            factory = self._env_factory
            if callable(factory):
                return factory()
            return factory.make(mode="eval", render_mode=render_mode)
        if self.environment_name is None:
            raise RuntimeError("OGBench evaluator requires an EnvironmentFactory or environment_name.")
        render_mode = "rgb_array" if self.options.n_vis > 0 else None
        return OGBenchEnvironmentFactory(self.environment_name).make(mode="eval", render_mode=render_mode)

    def _history_to_batch(self, history: list[NumpyArray], observation_steps: int) -> ObsBatch:
        """Convert state history to ``ObsBatch[observation_key]=(1,T_o,D)``."""

        if not history:
            raise ValueError("OGBench state history must contain at least one observation.")
        selected = history[-observation_steps:]
        if len(selected) < observation_steps:
            selected = [selected[0]] * (observation_steps - len(selected)) + selected
        array = np.stack(selected, axis=0).astype(np.float32, copy=False)
        return ObsBatch(data={self.observation_key: torch.as_tensor(array[None], device=self.device)})

    def _state_from_observation(self, observation: object) -> NumpyArray:
        """Extract the configured finite float32 observation vector ``(D,)``."""

        if isinstance(observation, dict):
            if self.observation_key not in observation:
                raise ValueError(
                    "OGBench environment observation mapping must contain "
                    f"{self.observation_key!r}."
                )
            observation = observation[self.observation_key]
        state = np.asarray(observation, dtype=np.float32)
        if state.shape != self.state_shape:
            raise ValueError(f"OGBench environment state must have shape {self.state_shape}, got {state.shape}.")
        if not np.all(np.isfinite(state)):
            raise ValueError("OGBench environment state must be finite.")
        return state

    @staticmethod
    def _initial_frames(env: gymnasium.Env[object, object], save_video: bool) -> list[NumpyArray]:
        """Collect the initial RGB frame when video capture is enabled."""

        return [OGBenchEvaluator._render_frame(env)] if save_video else []

    @staticmethod
    def _render_frame(env: gymnasium.Env[object, object]) -> NumpyArray:
        """Render one environment frame as an imageio-compatible array."""

        frame: object = env.render()
        if frame is None:
            raise ValueError("OGBench video capture requested, but env.render() returned None.")
        return np.asarray(frame)

    def _save_video(
        self,
        frames: list[NumpyArray],
        *,
        episode_id: int,
        epoch: int | None,
        reward: float,
    ) -> Path | None:
        """Write captured frames and return the artifact path, if enabled."""

        if not frames:
            return None
        epoch_part = "final" if epoch is None else f"epoch{epoch:04d}"
        path = self.video_dir / f"{epoch_part}_ogbench_seed{episode_id}_reward{reward:.3f}.mp4"
        imageio.mimsave(path, frames, fps=self.options.fps)  # type: ignore[arg-type]
        return path

    @staticmethod
    def _report_progress(
        progress: ProgressCallback | None,
        episode_id: int,
        advance: int,
        reward: float,
        success: bool,
    ) -> None:
        """Report positive progress with stable rollout fields."""

        if progress is not None and advance > 0:
            progress(
                ProgressUpdate(
                    advance=advance,
                    phase="rollout",
                    fields={
                        "phase": "rollout",
                        "episode_id": episode_id,
                        "reward": reward,
                        "success": int(success),
                    },
                )
            )

    @staticmethod
    def _close_env(env: gymnasium.Env[object, object]) -> None:
        """Close a Gymnasium-like environment when it exposes ``close``."""

        close = getattr(env, "close", None)
        if callable(close):
            close()
