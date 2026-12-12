"""Pre-run cost guard for Tinker runs (Phase 3).

Before a run, :func:`estimate_usage` bounds the tokens the config can use and
:func:`check_budget` prices them with the table in ``configs/tinker_prices.yaml``
and refuses the run if the estimate exceeds ``max_usd`` (or if the model's price
is unknown). After a run, :func:`usage_from_groups` counts what was actually
sampled / prefilled / trained (the same counts the cookbook bills by).

The bound is deliberately pessimistic: every turn of every trajectory is assumed
to prefill a full ``max_trajectory_tokens`` context with no prompt-cache hit, to
sample ``max_tokens`` per turn (capped by the trajectory budget), and each
trajectory is trained on a full context once per optimizer step.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from tinker_cookbook.utils.cost_estimation import TokenCostRates, TokenUsage

PRICES_PATH = Path(__file__).parent / "configs" / "tinker_prices.yaml"
FREE_SUFFIX = ":free"


class BudgetExceeded(RuntimeError):
    """The estimated cost is above the allowed maximum, or unknown."""


@dataclass(frozen=True)
class ModelPrice:
    model: str
    free: bool
    context: int
    renderer: str
    rates: TokenCostRates


def load_prices(path: Path = PRICES_PATH) -> dict[str, ModelPrice]:
    data = yaml.safe_load(path.read_text())
    out = {}
    for model, e in data["models"].items():
        out[model] = ModelPrice(
            model=model,
            free=bool(e.get("free", False)),
            context=int(e["context"]),
            renderer=str(e["renderer"]),
            rates=TokenCostRates(
                prefill_usd_per_million=float(e["prefill"]),
                cached_prefill_usd_per_million=float(e["cached_prefill"]),
                sample_usd_per_million=float(e["sample"]),
                train_usd_per_million=float(e["train"]),
            ),
        )
    return out


def price_for(model: str, prices: dict[str, ModelPrice] | None = None) -> ModelPrice:
    prices = prices if prices is not None else load_prices()
    if model not in prices:
        raise BudgetExceeded(f"no price for {model!r} in {PRICES_PATH.name}: refusing to run")
    return prices[model]


@dataclass(frozen=True)
class RunShape:
    """What a run can use: ``n_trajectories`` episodes of at most ``max_turns``
    turns, ``max_tokens`` sampled per turn, ``max_trajectory_tokens`` per episode,
    ``optim_steps`` optimizer steps (0 = sampling only)."""

    n_trajectories: int
    max_turns: int
    max_tokens: int
    max_trajectory_tokens: int
    optim_steps: int = 0
    sampling_only_prompt_tokens: int = 0  # R0: one short prompt, no env

    def __post_init__(self) -> None:
        if min(self.n_trajectories, self.max_turns, self.max_tokens) < 0:
            raise ValueError("negative run shape")


def estimate_usage(shape: RunShape) -> TokenUsage:
    """Pessimistic token bound of a run (see module docstring)."""
    n, ctx = shape.n_trajectories, shape.max_trajectory_tokens
    sampled_per_traj = min(shape.max_turns * shape.max_tokens, ctx)
    prefill = n * shape.max_turns * ctx + shape.sampling_only_prompt_tokens
    trained = n * ctx * shape.optim_steps
    extra_sample = shape.max_tokens if shape.sampling_only_prompt_tokens else 0
    return TokenUsage(
        sampled=n * sampled_per_traj + extra_sample,
        prefill_cached=0,
        prefill_uncached=prefill,
        trained=trained,
    )


@dataclass(frozen=True)
class BudgetReport:
    model: str
    free: bool
    usage: TokenUsage
    usd: float
    max_usd: float

    def lines(self) -> list[str]:
        u = self.usage
        tier = "free tier" if self.free else "PAID"
        return [
            f"budget guard: model {self.model} ({tier})",
            f"  token bound: prefill {u.prefill_uncached:,} (all uncached), "
            f"sample {u.sampled:,}, train {u.trained:,}",
            f"  estimated cost: ${self.usd:.4f} (limit --max-usd {self.max_usd:.2f})",
        ]


def check_budget(
    model: str,
    shape: RunShape,
    max_usd: float,
    allow_paid: bool,
    prices: dict[str, ModelPrice] | None = None,
) -> BudgetReport:
    """Price the bound; raise :class:`BudgetExceeded` if it is above ``max_usd``,
    or if the model is paid and ``allow_paid`` is False."""
    p = price_for(model, prices)
    if not p.free and not allow_paid:
        raise BudgetExceeded(f"{model} is a paid model: pass --allow-paid to consider it")
    if shape.max_trajectory_tokens > p.context:
        raise BudgetExceeded(
            f"max_trajectory_tokens {shape.max_trajectory_tokens} > {model} context {p.context}"
        )
    usage = estimate_usage(shape)
    usd = p.rates.estimate_usd(usage)
    report = BudgetReport(model, p.free, usage, usd, max_usd)
    if usd > max_usd + 1e-12:
        raise BudgetExceeded("\n".join([*report.lines(), "  -> above the limit, not running"]))
    return report


def usage_from_groups(groups: Sequence[Any], trained_datums: Sequence[Any] = ()) -> TokenUsage:
    """Actual tokens of finished trajectory groups (+ datums sent to training),
    counted exactly as the cookbook's cost tracker does."""
    from tinker_cookbook.rl.train import rollout_usage, training_usage

    usage = rollout_usage(list(groups))
    if trained_datums:
        usage = usage + training_usage(list(trained_datums))
    return usage


def usd_for(model: str, usage: TokenUsage, prices: dict[str, ModelPrice] | None = None) -> float:
    return price_for(model, prices).rates.estimate_usd(usage)
