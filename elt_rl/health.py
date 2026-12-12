"""Reward-signal health metrics (Phase 2, H6).

GRPO-style training learns nothing from a group whose rewards are all equal, and
a grader that a policy can fool shows up as "looks right live, fails on
replay". Two levels:

* :func:`group_health_metrics` is merged into every trajectory's metrics by
  ``ELTEnvGroupBuilder.compute_group_rewards``. The cookbook averages
  per-trajectory metrics over the batch, so ``health/zero_variance_group``
  becomes the fraction of groups with zero reward variance (equal group sizes),
  ``termination/<reason>`` the fraction of trajectories per stop reason and
  ``replay_mismatch`` the mean count per trajectory.
* :func:`batch_health_metrics` computes the exact per-batch numbers (including
  max reward and absolute counts) from the cookbook's ``TrajectoryGroup`` list;
  call it on the batch in the training loop and log the result (Phase 3).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

ZERO_VARIANCE_EPS = 1e-9


def group_health_metrics(rewards: Sequence[float]) -> dict[str, float]:
    if not rewards:
        return {}
    spread = max(rewards) - min(rewards)
    return {
        "health/zero_variance_group": float(spread <= ZERO_VARIANCE_EPS),
        "health/group_reward_spread": spread,
    }


def _stop_reason(traj: Any, metrics: dict[str, float]) -> str:
    reason = getattr(traj, "stop_reason", None)
    if reason:
        return str(reason)
    for k, v in metrics.items():
        if k.startswith("termination/") and v:
            return k.split("/", 1)[1]
    return "unknown"


def batch_health_metrics(trajectory_groups: Sequence[Any]) -> dict[str, float]:
    """Exact health metrics of one batch of cookbook ``TrajectoryGroup`` objects."""
    n_groups = len(trajectory_groups)
    rewards: list[float] = []
    zero_var = 0
    stops: Counter[str] = Counter()
    replay_mismatch = hidden_mismatch = 0.0
    infra_errors = 0
    for tg in trajectory_groups:
        # Phase 3: trajectories removed as infra_error (env.exclude_infra_errors).
        infra_errors += sum(
            getattr(e, "error_type", "") == "InfraError" for e in getattr(tg, "rollout_errors", [])
        )
        group_rewards = list(tg.get_total_rewards())
        rewards += group_rewards
        if group_rewards and max(group_rewards) - min(group_rewards) <= ZERO_VARIANCE_EPS:
            zero_var += 1
        for traj, m in zip(tg.trajectories_G, tg.metrics_G, strict=True):
            stops[_stop_reason(traj, m)] += 1
            replay_mismatch += m.get("replay_mismatch", 0.0)
            hidden_mismatch += m.get("hidden_mismatch", 0.0)
    out: dict[str, float] = {
        "health/n_groups": float(n_groups),
        "health/frac_zero_variance_groups": zero_var / n_groups if n_groups else 0.0,
        "health/reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
        "health/reward_max": max(rewards) if rewards else 0.0,
        "health/reward_min": min(rewards) if rewards else 0.0,
        "health/replay_mismatch_count": replay_mismatch,
        "health/hidden_mismatch_count": hidden_mismatch,
        "health/infra_error_count": float(infra_errors),
    }
    for reason, n in sorted(stops.items()):
        out[f"health/termination/{reason}"] = float(n)
    return out
