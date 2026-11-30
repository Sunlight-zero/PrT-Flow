"""Generic single-environment RL evaluation using the neutral policy contract."""

from __future__ import annotations

from dp_modified.core.numpy_types import NumpyArray

from collections.abc import Callable
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from dp_modified.core.types import EvalResult, ObsBatch, ProgressUpdate
from dp_modified.envs.action_chunk import ActionChunkController
from dp_modified.envs.base import EnvironmentFactory
from dp_modified.policy.protocols import EvaluationPolicy
from dp_modified.rl.integrations.torchrl.environment import make_torchrl_environment
from dp_modified.diagnostics.types import DiagnosticOptions
from dp_modified.eval.diagnostic_session import EvaluationDiagnosticSession


class RLEvaluator:
    """Evaluate any actor-only policy without constructing its learner."""

    def __init__(
        self,
        factory: EnvironmentFactory,
        *,
        episodes: int,
        max_steps: int,
        start_seed: int,
        policy_seed: int | None = None,
        device: torch.device,
        output_dir: Path | None = None,
        n_vis: int = 0,
        fps: int = 20,
        diagnostic_options: DiagnosticOptions = DiagnosticOptions(),
    ) -> None:
        """Initialize deterministic episode scope and seed schedule.

        Args:
            factory: Raw environment factory owning task outcome semantics.
            episodes: Positive number of evaluation episodes.
            max_steps: Positive per-episode simulator-step limit.
            start_seed: Seed assigned to the first episode; later episodes use
                consecutive values.
            policy_seed: Explicit actor RNG seed for one complete evaluation;
                omitted values resolve to ``start_seed``.
            device: Device on which the actor consumes observation batches.
            output_dir: Optional run directory receiving MP4 rollout artifacts.
            n_vis: Number of leading episodes to render and save.
            fps: Positive frame rate used for saved MP4 files.

        Raises:
            ValueError: If the evaluation scope is not positive.
        """

        if episodes <= 0 or max_steps <= 0:
            raise ValueError("evaluation episodes and max_steps must be positive.")
        if n_vis < 0 or n_vis > episodes:
            raise ValueError("evaluation n_vis must be between zero and episodes.")
        if fps <= 0:
            raise ValueError("evaluation video fps must be positive.")
        if n_vis > 0 and output_dir is None:
            raise ValueError("evaluation output_dir is required when n_vis is positive.")
        if start_seed < 0:
            raise ValueError("evaluation start_seed must be non-negative.")
        if policy_seed is not None and policy_seed < 0:
            raise ValueError("evaluation policy_seed must be non-negative.")
        self.factory = factory
        self.episodes = episodes
        self.max_steps = max_steps
        self.start_seed = start_seed
        self.policy_seed = start_seed if policy_seed is None else int(policy_seed)
        self.device = device
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.n_vis = int(n_vis)
        self.fps = int(fps)
        self.success_defined = bool(getattr(getattr(factory, "success_spec", None), "defined", False))
        self.diagnostic_options = diagnostic_options

    @property
    def progress_total(self) -> int:
        """Return the bounded maximum evaluation simulator steps.

        Returns:
            ``episodes * max_steps``.
        """

        return self.episodes * self.max_steps

    def run(
        self,
        policy: EvaluationPolicy,
        *,
        epoch: int | None = None,
        progress: Callable[[ProgressUpdate], None] | None = None,
    ) -> EvalResult:
        """Run seeded episodes and aggregate reward plus task-defined success.

        Args:
            policy: Actor-only policy returning ``(1,Ta,Da)`` action chunks.
            epoch: Optional caller progress retained for evaluator parity; the
                generic RL evaluator does not name artifacts by epoch.
            progress: Optional callback receiving one update per simulator
                step.

        Returns:
            Common reward/success/step metrics and metadata identifying seed
            scope plus whether success is task-defined.
        """

        rewards: list[float] = []
        diagnostic_session = EvaluationDiagnosticSession(self.diagnostic_options, progress=progress)
        successes: list[float] = []
        steps: list[int] = []
        artifacts: dict[str, Path] = {}
        evaluation_policy_seed: int | None = self.policy_seed
        begin = getattr(policy, "begin_evaluation", None)
        end = getattr(policy, "end_evaluation", None)
        seed_started = False
        if callable(begin):
            begin(self.policy_seed)
            seed_started = True
        try:
            for episode_index in range(self.episodes):
                episode_seed = self.start_seed + episode_index
                save_video = episode_index < self.n_vis
                env = make_torchrl_environment(
                    self.factory,
                    mode="eval",
                    render_mode="rgb_array" if save_video else None,
                    seed=episode_seed,
                )
                action_queue = ActionChunkController()
                action_queue.reset()
                try:
                    transition = env.reset()
                    diagnostic_session.begin(env.make_diagnostic_adapter(), episode_seed)
                    frames = [self._render_frame(env)] if save_video else []
                    episode_reward = 0.0
                    success = False
                    count = 0
                    chunk_id = -1
                    chunk_index = 0
                    while count < self.max_steps:
                        if not action_queue.has_next():
                            observation = transition.get("observation")
                            obs_data = {}
                            for key, value in observation.items(include_nested=True, leaves_only=True):
                                field_name = key[-1] if isinstance(key, tuple) else str(key)
                                obs_data[field_name] = value.unsqueeze(0).unsqueeze(0).to(self.device)
                            action = policy.predict_action(ObsBatch(obs_data)).action
                            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] <= 0:
                                raise ValueError(f"evaluation policy returned invalid action shape {tuple(action.shape)}")
                            if action.dtype != torch.float32:
                                raise ValueError(f"evaluation policy action must be float32, got {action.dtype}.")
                            action_queue.load(action[0].detach().to(dtype=torch.float32))
                            chunk_id += 1
                            chunk_index = 0
                        transition = transition.to(self.device)
                        transition.set("action", action_queue.pop().to(self.device))
                        transition = env.step(transition.to(torch.device("cpu")))
                        next_td = transition.get("next")
                        if save_video:
                            frames.append(self._render_frame(env))
                        episode_reward += float(next_td.get("reward").detach().float().sum().cpu().item())
                        success_value = next_td.get("success", None)
                        if self.success_defined and success_value is not None:
                            success = success or bool(success_value.reshape(-1)[0].item())
                        count += 1
                        if progress is not None:
                            progress(ProgressUpdate(advance=1, fields={"episode": episode_index, "steps": count}))
                        terminated = bool(next_td.get("terminated").reshape(-1)[0].item())
                        truncated = bool(next_td.get("truncated").reshape(-1)[0].item())
                        diagnostic_session.observe(episode_seed, 0, transition.get("action").detach().cpu().numpy().astype(np.float32), chunk_id=chunk_id, chunk_index=chunk_index, reward=float(next_td.get("reward").detach().float().sum().cpu().item()), success=(bool(success_value.reshape(-1)[0].item()) if success_value is not None else False) if self.success_defined else None, terminated=terminated, truncated=truncated or count >= self.max_steps, info={"success": success})
                        chunk_index += 1
                        if terminated or truncated:
                            action_queue.reset()
                            break
                        transition = next_td
                    rewards.append(episode_reward)
                    successes.append(float(success) if self.success_defined else 0.0)
                    steps.append(count)
                    diagnostic_session.end(episode_seed)
                    if save_video:
                        video = self._save_video(
                            frames,
                            episode_seed=episode_seed,
                            epoch=epoch,
                            reward=episode_reward,
                        )
                        artifacts[f"rl/episode_{episode_seed}"] = video
                finally:
                    action_queue.reset()
                    env.close()
        finally:
            if seed_started and callable(end):
                end()
        return diagnostic_session.attach(EvalResult(
            metrics={
                "eval/reward": float(sum(rewards) / len(rewards)),
                "eval/episode_return": float(sum(rewards) / len(rewards)),
                "eval/success_rate": float(sum(successes) / len(successes)),
                "rl/steps": int(sum(steps)),
            },
            artifacts=artifacts,
            metadata={
                "success_defined": self.success_defined,
                "episode_seeds": [self.start_seed + index for index in range(self.episodes)],
                "episode_rewards": rewards,
                "episode_successes": successes,
                "episode_steps": steps,
                "evaluation_policy_seed": evaluation_policy_seed,
                "evaluation_call_count": getattr(policy, "evaluation_call_count", None),
                "success_note": "success undefined; metric is a fixed 0.0 placeholder."
                if not self.success_defined
                else "success extracted from task environment info",
            },
        ))

    @staticmethod
    def _render_frame(environment: object) -> NumpyArray:
        """Render one RGB frame and validate the artifact contract."""

        render = getattr(environment, "render", None)
        if not callable(render):
            raise ValueError("RL video capture requested, but the environment has no render method.")
        frame = np.asarray(render())
        if frame.ndim != 3 or frame.shape[-1] not in {3, 4}:
            raise ValueError(f"RL render must return HWC RGB/RGBA data, got shape {frame.shape}.")
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        if frame.dtype != np.uint8:
            if np.issubdtype(frame.dtype, np.floating) and frame.size and float(frame.max()) <= 1.0:
                frame = frame * 255.0
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame

    def _save_video(
        self,
        frames: list[NumpyArray],
        *,
        episode_seed: int,
        epoch: int | None,
        reward: float,
    ) -> Path:
        """Persist one rollout video below the evaluator run directory."""

        if self.output_dir is None or not frames:
            raise ValueError("RL video capture produced no output directory or frames.")
        video_dir = self.output_dir / "media" / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        epoch_part = "standalone" if epoch is None else f"step{epoch:08d}"
        path = video_dir / f"{epoch_part}_rl_seed{episode_seed}_reward{reward:.3f}.mp4"
        imageio.mimsave(path, frames, fps=self.fps)  # type: ignore[arg-type]
        return path

    def evaluate(self, policy: EvaluationPolicy) -> EvalResult:
        """Compatibility seam for direct RL evaluator callers.

        Args:
            policy: Actor-only policy evaluated by :meth:`run`.

        Returns:
            The same result as ``run(policy)``.
        """

        return self.run(policy)
