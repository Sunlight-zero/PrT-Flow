"""Task-owned raw Gymnasium factory for the supported OGBench environment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium

from dp_modified.envs.base import EnvironmentMode, RewardSpec, SuccessSpec
from dp_modified.envs.semantics import EnvironmentSemanticDescriptor


def _extract_ogbench_success(info: Mapping[str, object]) -> bool:
    """Return OGBench's explicit per-step success signal."""

    return bool(info.get("success", False))


OGBENCH_SUCCESS_SPEC = SuccessSpec(
    defined=True,
    extractor=_extract_ogbench_success,
    monitor_key="eval/success_rate",
    definition_id="ogbench.info.success:v1",
)


@dataclass(frozen=True)
class OGBenchEnvironmentFactory:
    """Create fresh OGBench environments from an explicit registered name."""

    environment_name: str
    observation_key: str = "state"
    reward_discount: float = 0.99
    bootstrap_on_truncation: bool = True
    success_spec: SuccessSpec = OGBENCH_SUCCESS_SPEC

    @property
    def reward_spec(self) -> RewardSpec:
        """Return the task-frozen primitive discount and truncation contract."""

        return RewardSpec(self.reward_discount, "environment_step", self.bootstrap_on_truncation)

    @property
    def semantic_descriptor(self) -> EnvironmentSemanticDescriptor:
        """Return registered OGBench semantics without environment reset/step.

        Args:
            None; resolves the explicitly owned environment registration.
        Returns:
            Native reward/success/time-limit and coordinate identity.
        """
        import ogbench  # noqa: F401

        return EnvironmentSemanticDescriptor(
            environment_id=f"ogbench:{self.environment_name}",
            observation_semantics=f"native-float32:{self.observation_key}:v1",
            action_semantics="native-bounded-continuous:v1", reward_definition="ogbench-native:v1",
            success_definition=self.success_spec.semantic_definition_id, termination_rule="ogbench-native:v1",
            truncation_rule="registered-time-limit:v1", chunk_terminal_rule="native-flags:v1",
            max_episode_steps=gymnasium.spec(self.environment_name).max_episode_steps,
        )

    def make(
        self,
        *,
        mode: EnvironmentMode,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> gymnasium.Env[object, object]:
        """Create one independent OGBench environment.

        Args:
            mode: Training/evaluation mode.  OGBench currently shares the
                same raw construction for both modes; it remains explicit in
                the neutral factory contract.
            render_mode: Optional Gymnasium render mode fixed at construction.
            seed: Optional seed for the first reset.

        Returns:
            A fresh Gymnasium environment registered by OGBench.
        """

        del mode
        import ogbench  # noqa: F401  # Import registers OGBench environments.

        env = gymnasium.make(self.environment_name, render_mode=render_mode, terminate_at_goal=True)
        if seed is not None:
            env.reset(seed=seed)
        return env
