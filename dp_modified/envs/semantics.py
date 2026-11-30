"""Resolved environment semantics supplied by the environment owner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Protocol, TypedDict, runtime_checkable

SemanticScalar = str | int | float | bool | None


class EnvironmentSemanticsPayload(TypedDict):
    """Finite serialized environment-owner contract, validated before narrowing."""

    environment_id: str
    observation_semantics: str
    action_semantics: str
    reward_definition: str
    success_definition: str
    termination_rule: str
    truncation_rule: str
    chunk_terminal_rule: str
    max_episode_steps: int | None
    discount_constraint: float | None
    bootstrap_constraint: bool | None
    reward_parameters: Mapping[str, SemanticScalar]
    environment_parameters: Mapping[str, SemanticScalar]
    asset_identities: Mapping[str, str]
    version: int


@dataclass(frozen=True)
class EnvironmentSemanticDescriptor:
    """Finite resolved behavior identity, independent of config/output paths.

    Reward parameters and environment parameters contain validated scalar
    values only. Content identities locate neither checkpoints nor datasets.
    Constraints describe requirements actually imposed by reward transforms;
    native rewards do not duplicate an unrelated learner discount.
    """

    environment_id: str
    observation_semantics: str
    action_semantics: str
    reward_definition: str
    success_definition: str
    termination_rule: str
    truncation_rule: str
    chunk_terminal_rule: str
    max_episode_steps: int | None
    discount_constraint: float | None = None
    bootstrap_constraint: bool | None = None
    reward_parameters: Mapping[str, SemanticScalar] = field(default_factory=dict)
    environment_parameters: Mapping[str, SemanticScalar] = field(default_factory=dict)
    asset_identities: Mapping[str, str] = field(default_factory=dict)
    version: int = 1

    def __post_init__(self) -> None:
        """Validate finite vocabulary values and scalar parameter mappings.

        Args:
            None; validates the descriptor's resolved fields.
        Returns:
            None after validation, before the descriptor is used for hashing.
        """
        if self.version != 1:
            raise ValueError("unsupported environment semantics version.")
        for name in (self.environment_id, self.observation_semantics, self.action_semantics,
                      self.reward_definition, self.success_definition, self.termination_rule,
                      self.truncation_rule, self.chunk_terminal_rule):
            if not isinstance(name, str) or not name:
                raise ValueError("environment semantic names must be nonempty strings.")
        if self.max_episode_steps is not None and (isinstance(self.max_episode_steps, bool)
                or not isinstance(self.max_episode_steps, int) or self.max_episode_steps <= 0):
            raise ValueError("environment time limit must be positive or None.")
        if self.discount_constraint is not None and (isinstance(self.discount_constraint, bool) or not math.isfinite(self.discount_constraint)
                or not 0.0 < self.discount_constraint <= 1.0):
            raise ValueError("environment discount constraint must be finite in (0,1].")
        if self.bootstrap_constraint is not None and not isinstance(self.bootstrap_constraint, bool):
            raise ValueError("environment bootstrap constraint must be bool or None.")
        for parameters in (self.reward_parameters, self.environment_parameters):
            for key, value in parameters.items():
                if not isinstance(key, str) or not isinstance(value, (str, int, float, bool, type(None))):
                    raise ValueError("environment parameters must be named scalar values.")
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError("environment parameters must be finite.")
        for asset_id, digest in self.asset_identities.items():
            if not isinstance(asset_id, str) or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("environment asset identities require named SHA256 values.")

    def mapping(self) -> EnvironmentSemanticsPayload:
        """Return canonical field data suitable for a public checkpoint envelope.

        Args:
            None; consumes this validated descriptor.
        Returns:
            Finite JSON-compatible mapping without callables or output paths.
        """
        return EnvironmentSemanticsPayload(
            environment_id=self.environment_id, observation_semantics=self.observation_semantics,
            action_semantics=self.action_semantics, reward_definition=self.reward_definition,
            success_definition=self.success_definition, termination_rule=self.termination_rule,
            truncation_rule=self.truncation_rule, chunk_terminal_rule=self.chunk_terminal_rule,
            max_episode_steps=self.max_episode_steps, discount_constraint=self.discount_constraint,
            bootstrap_constraint=self.bootstrap_constraint, reward_parameters=dict(self.reward_parameters),
            environment_parameters=dict(self.environment_parameters), asset_identities=dict(self.asset_identities),
            version=self.version,
        )

    def sha256(self) -> str:
        """Return a canonical behavior hash independent of parameter ordering.

        Args:
            None; consumes this validated descriptor.
        Returns:
            Lowercase SHA256 of sorted finite JSON field data.
        """
        return hashlib.sha256(json.dumps(self.mapping(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@runtime_checkable
class EnvironmentSemanticProvider(Protocol):
    """Environment owner capability exposing parsed actual behavior."""

    @property
    def semantic_descriptor(self) -> EnvironmentSemanticDescriptor:
        """Return train/eval reward, boundary, coordinate and source identities.

        Args:
            None; reads validated factory settings and owned source metadata.
        Returns:
            Descriptor using explicit behavior/version names, never callable repr.
        """
        ...


def parse_environment_semantics(value: object) -> EnvironmentSemanticDescriptor:
    """Deserialize the fixed current environment semantics schema.

    Args:
        value: Raw checkpoint mapping with exactly EnvironmentSemanticsPayload fields.
    Returns:
        Validated immutable descriptor; missing, unknown or malformed fields fail.
    """
    if not isinstance(value, Mapping) or set(value) != set(EnvironmentSemanticsPayload.__annotations__):
        raise ValueError("checkpoint environment_semantics has missing or unsupported fields.")
    names: dict[str, str] = {}
    for field_name in ("environment_id", "observation_semantics", "action_semantics", "reward_definition",
                       "success_definition", "termination_rule", "truncation_rule", "chunk_terminal_rule"):
        item = value[field_name]
        if not isinstance(item, str) or not item:
            raise ValueError(f"environment_semantics.{field_name} must be a nonempty string.")
        names[field_name] = item
    version = value["version"]
    limit = value["max_episode_steps"]
    discount = value["discount_constraint"]
    bootstrap = value["bootstrap_constraint"]
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("environment_semantics.version must be an integer.")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool)):
        raise ValueError("environment_semantics.max_episode_steps must be int or None.")
    if discount is not None and (not isinstance(discount, (int, float)) or isinstance(discount, bool)):
        raise ValueError("environment_semantics.discount_constraint must be numeric or None.")
    if bootstrap is not None and not isinstance(bootstrap, bool):
        raise ValueError("environment_semantics.bootstrap_constraint must be bool or None.")
    raw_assets = value["asset_identities"]
    if not isinstance(raw_assets, Mapping):
        raise ValueError("environment_semantics.asset_identities must be a mapping.")
    assets: dict[str, str] = {}
    for key, digest in raw_assets.items():
        if not isinstance(key, str) or not isinstance(digest, str):
            raise ValueError("environment asset ids and hashes must be strings.")
        assets[key] = digest
    return EnvironmentSemanticDescriptor(
        environment_id=names["environment_id"], observation_semantics=names["observation_semantics"],
        action_semantics=names["action_semantics"], reward_definition=names["reward_definition"],
        success_definition=names["success_definition"], termination_rule=names["termination_rule"],
        truncation_rule=names["truncation_rule"], chunk_terminal_rule=names["chunk_terminal_rule"],
        max_episode_steps=limit, discount_constraint=None if discount is None else float(discount),
        bootstrap_constraint=bootstrap, reward_parameters=_scalar_parameters(value["reward_parameters"]),
        environment_parameters=_scalar_parameters(value["environment_parameters"]), asset_identities=assets, version=version,
    )


def _scalar_parameters(value: object) -> dict[str, SemanticScalar]:
    """Validate a named owner parameter mapping; return finite scalar values.

    Args:
        value: Deserialized owner parameter field.
    Returns:
        String-key scalar mapping; object graphs are rejected.
    """
    if not isinstance(value, Mapping):
        raise ValueError("environment semantic parameters must be a mapping.")
    result: dict[str, SemanticScalar] = {}
    for key, item in value.items():
        if not isinstance(key, str) or (item is not None and not isinstance(item, (str, int, float, bool))):
            raise ValueError("environment semantic parameters must contain named scalar values.")
        result[key] = item
    return result


def validate_environment_constraints(factory: object, *, discount: float, bootstrap_on_truncation: bool,
                                     discount_unit: str = "environment_step") -> None:
    """Validate owner-declared mathematical constraints without task branches.

    Args:
        factory: Environment owner implementing the descriptor capability.
        discount: Algorithm's actual per-primitive-step Bellman discount.
        bootstrap_on_truncation: Algorithm's actual time-limit continuation rule.
        discount_unit: Algorithm owner's unit; constrained rewards require environment_step.
    Returns:
        None if declared constraints match; native rewards may omit them.
    """
    if not isinstance(factory, EnvironmentSemanticProvider):
        raise ValueError("environment factory requires a semantic descriptor.")
    descriptor = factory.semantic_descriptor
    if descriptor.discount_constraint is not None and (discount_unit != "environment_step"
        or abs(descriptor.discount_constraint - discount) > 1.0e-12):
        raise ValueError("environment reward/continuation contract: discount constraint does not match the algorithm.")
    if descriptor.bootstrap_constraint is not None and descriptor.bootstrap_constraint is not bootstrap_on_truncation:
        raise ValueError("environment reward/continuation contract: bootstrap constraint does not match the algorithm.")
