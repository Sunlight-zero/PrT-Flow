"""Explicit existing production metric descriptions; never filters recorded keys."""

from __future__ import annotations

from dp_modified.diagnostics.types import MetricDefinition


CORE_DEFINITIONS = (
    MetricDefinition("train/loss", "objective", "training", "batch", "episode_mean", "historical batch count", "existing training objective scalar; unchanged owner mathematics"),
    MetricDefinition("val/loss", "objective", "validation", "batch", "episode_mean", "historical batch count", "existing validation objective scalar; historical equal batch mean"),
    MetricDefinition("eval/reward", "task benchmark reward", "evaluation", "episode", "episode_mean", "task protocol episode count", "task-owned existing benchmark reward; not primitive return"),
    MetricDefinition("eval/success_rate", "1", "evaluation", "episode", "ratio", "valid protocol episodes", "original task success count/protocol episode count"),
    MetricDefinition("train/approx_kl", "nat", "training", "minibatch", "last_snapshot", "production minibatch rows", "owner PPO mean(exp(newlogp-oldlogp)-1-(newlogp-oldlogp)); macro retains committed snapshot"),
    MetricDefinition("train/clip_fraction", "1", "training", "minibatch", "last_snapshot", "production minibatch rows", "owner PPO fraction with abs(exp(newlogp-oldlogp)-1)>clip_epsilon"),
    MetricDefinition("train/policy_loss", "normalized advantage", "training", "minibatch", "last_snapshot", "production minibatch rows", "negative mean owner clipped PPO surrogate; production aggregation unchanged"),
    MetricDefinition("train/value_target_explained_variance", "1", "training", "rollout", "last_snapshot", "production target population variance", "owner 1-Var(returns-values)/Var(returns); existing zero-variance zero retained"),
    MetricDefinition("process/t_mean", "1", "training", "batch", "episode_mean", "production batch rows", "mean actual production process training time"),
)


def temporal_definitions(prefix: str, groups: tuple[str, ...] = ()) -> tuple[MetricDefinition, ...]:
    """Describe existing trajectory difference/DCT keys for finite prefix/groups.

    Args: prefix: Existing val/eval namespace. groups: Semantic group path IDs.
    Returns: Explicit owner definitions; missing short horizon retains historical 0.
    """
    result: list[MetricDefinition] = []
    for group in (None, *groups):
        namespace = prefix if group is None else prefix + "/" + group
        for label in ("first", "second", "third"):
            for source in ("prediction", "target"):
                result.append(MetricDefinition(f"{namespace}/{source}_{label}_difference_mse", "action coordinate squared", "sampling", "batch", "episode_mean", "B*(Tp-order)*Dselected", f"mean square of {label} temporal forward difference; zero if Tp<=order", missing_rule="historical zero at short horizon"))
            result.append(MetricDefinition(f"{namespace}/{label}_difference_mse_ratio", "1", "sampling", "batch", "episode_mean", "max(target difference MSE,ratio_epsilon)", "prediction difference MSE/explicitly floored target difference MSE"))
        for source in ("prediction", "target"):
            result.append(MetricDefinition(f"{namespace}/{source}_high_frequency_dct_power_fraction", "1", "sampling", "batch", "episode_mean", "total orthonormal DCT power", "sum power k>=Tp//2 / total power; Tp=1 or zero-power returns 0"))
        result.append(MetricDefinition(f"{namespace}/high_frequency_dct_power_fraction_ratio", "1", "sampling", "batch", "episode_mean", "max(target fraction,ratio_epsilon)", "prediction DCT high power fraction/floored target fraction"))
    return tuple(result)


def action_delta_definitions() -> tuple[MetricDefinition, ...]:
    """Return original lowdim delta and endpoint-switch owner catalogue."""
    result: list[MetricDefinition] = []
    for kind in ("chunk_internal", "chunk_boundary"):
        result.append(MetricDefinition(f"eval/{kind}_delta_count", "transition", "evaluation", "transition", "sum", "none", "actual adjacent executed action transitions in same episode"))
        for group in ("action", "pose", "gripper"):
            for statistic in ("mse", "abs_mean"):
                result.append(MetricDefinition(f"eval/{group}_{kind}_delta_{statistic}", "normalized action squared" if statistic == "mse" else "normalized action", "evaluation", "transition", "episode_mean", "transition count*selected action width", "original pooled coordinate mean squared/absolute executed action delta; historical no-sample zero", missing_rule="historical no-sample zero"))
    for label in ("gripper_switch_count", "gripper_internal_switch_count", "gripper_boundary_switch_count", "gripper_non_endpoint_count"):
        result.append(MetricDefinition("eval/" + label, "count", "evaluation", "transition", "sum", "none", "original configured endpoint codec switch/nonendpoint count; not hysteresis"))
    return tuple(result)
