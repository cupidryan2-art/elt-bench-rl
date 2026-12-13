"""Phase 3: Tinker hookup and the first RL optimization step.

Three runs, each a subcommand (all toy tasks, local DuckDB + Docker, no Snowflake,
no Airbyte)::

    uv run python -m elt_rl.train r0     # connectivity: sample one short completion
    uv run python -m elt_rl.train r1     # dry rollout: 1 episode on `warmup`, no training
    uv run python -m elt_rl.train r2     # one RL step: 4 groups x 4 on warmup + 3 toy tasks
    uv run python -m elt_rl.train step   # graders: R1 then R2 (``make rl-step``)
    uv run python -m elt_rl.train offline  # R2's code path against a fake Tinker (no key)

Every run first (1) loads ``TINKER_API_KEY`` from ``.env`` (never printed),
(2) prices a pessimistic token bound with ``configs/tinker_prices.yaml`` and
aborts above ``--max-usd`` (default 0: free tier only), (3) checks the account
and the model id against the live service, and makes HTTP 402 (billing, e.g. a
$0 balance) fatal at once. Logs, transcripts and reports go to ``runs/<run>/``.

R2 runs the cookbook's ``rl.train.main`` with our :class:`ELTDatasetBuilder`.
Before any Tinker call it asserts that the effective termination policy of every
group (after the training loop's model defaults are applied) is ours, with
``zero_reward_on_limit=False`` (the Inkling default ``agentic()`` would clamp
limit-stopped trajectories to <= 0). Three small hooks into the cookbook loop
(module attributes, restored afterwards) add: the batch health metrics
(:func:`elt_rl.health.batch_health_metrics`) to the logged metrics, a record of
advantages / datums per step, and the forward-backward outputs (loss) plus proof
that ``optim_step`` returned.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import statistics
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from elt_rl import budget, tinker_setup, transcripts
from elt_rl.env import (
    OFFICIAL_TASK_PREFIX,
    RUN_STATS,
    ELTDatasetBuilder,
    ELTEnvConfig,
    ELTEnvGroupBuilder,
)
from elt_rl.health import batch_health_metrics
from elt_rl.tasks.loader import TOY_TASKS_DIR

logger = logging.getLogger("elt_rl.train")

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
PAID_FALLBACK_MODEL = "Qwen/Qwen3.5-4B"
REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
R2_TASKS = ("warmup", "bookstore", "support_tickets", "weather_stations")
RECIPE_NAME = "elt_rl_phase3"
EXIT_BILLING = 3
EXIT_BUDGET = 4


# ---------------------------------------------------------------------------
# effective termination policy (asserted before any Tinker call)
# ---------------------------------------------------------------------------


class TerminationPolicyError(AssertionError):
    """A group would be trained with limit clamping (zero_reward_on_limit=True)."""


def effective_builders(dataset: Any, model_name: str) -> list[Any]:
    """The builders the training loop will run: ``dataset`` after the cookbook
    fills in the model's default rollout strategy and termination policy, as
    ``rl.train.main`` does."""
    from tinker_cookbook.rl.rollout_presets import (
        default_rollout_config_for_model,
        default_rollout_strategy_for_model,
    )
    from tinker_cookbook.rl.rollout_settings import with_default_rollout_settings
    from tinker_cookbook.rl.rollout_strategy import FailFast

    strategy = default_rollout_strategy_for_model(model_name)
    eff = with_default_rollout_settings(
        dataset,
        strategy=None if strategy == FailFast() else strategy,
        termination=default_rollout_config_for_model(model_name).termination,
    )
    return [b for i in range(len(eff)) for b in eff.get_batch(i)]


def assert_termination_policy(builders: list[Any]) -> dict[str, Any]:
    """Every group must use our policy: zero_reward_on_limit False, and be our
    own builder (not a wrapper, which would bypass ELTEnvGroupBuilder.run)."""
    if not builders:
        raise TerminationPolicyError("no env group builders")
    for b in builders:
        if not isinstance(b, ELTEnvGroupBuilder):
            raise TerminationPolicyError(
                f"group {type(b).__name__} is wrapped by the training loop's defaults"
            )
        policy = b.termination_policy()
        if policy is None or policy.zero_reward_on_limit:
            raise TerminationPolicyError(f"{b.task_dir}: termination policy {policy} clamps")
    p = builders[0].termination_policy()
    return {
        "zero_reward_on_limit": p.zero_reward_on_limit,
        "grader_timeout_seconds": p.grader_timeout_seconds,
        "n_groups": len(builders),
    }


# ---------------------------------------------------------------------------
# hooks into the cookbook training loop
# ---------------------------------------------------------------------------


class StepRecorder:
    """What one RL step did, captured from inside ``rl.train`` (see module doc)."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.steps: list[dict[str, Any]] = []
        self.policy_checks: list[dict[str, Any]] = []

    def record_batch(self, groups: list[Any], data_D: list[Any], metrics: dict) -> None:
        from tinker_cookbook.rl.data_processing import compute_advantages

        advantages = compute_advantages(groups)
        per_group = []
        for g, adv in zip(groups, advantages, strict=True):
            rewards = list(g.get_total_rewards())
            per_group.append(
                {
                    "tags": [],
                    "rewards": rewards,
                    "reward_variance": statistics.pvariance(rewards) if rewards else 0.0,
                    "advantages": [float(a) for a in adv.tolist()],
                    "stop_reasons": [str(t.stop_reason) for t in g.trajectories_G],
                    "rollout_errors": [e.error_type for e in g.rollout_errors],
                }
            )
        n_adv = sum(len(g["advantages"]) for g in per_group)
        nonzero = sum(abs(a) > 1e-12 for g in per_group for a in g["advantages"])
        adv_tokens = 0
        for d in data_D:
            adv_t = d.loss_fn_inputs["advantages"].to_torch()
            adv_tokens += int((adv_t.abs() > 1e-12).sum().item())
        health = {k: v for k, v in metrics.items() if k.startswith(("health/", "infra_error/"))}
        self.steps.append(
            {
                "groups": per_group,
                "n_trajectories": n_adv,
                "n_nonzero_advantages": nonzero,
                "n_datums": len(data_D),
                "n_tokens_with_nonzero_advantage": adv_tokens,
                "health": health,
            }
        )
        with (self.run_dir / "health.jsonl").open("a") as f:
            f.write(json.dumps(health) + "\n")

    def record_train(self, data_D: list[Any], logprobs_D: list[Any], metrics: dict | None) -> None:
        """Called after ``_train_step_and_publish`` returned, i.e. after the final
        ``optim_step`` future resolved. Computes the importance-sampling surrogate
        loss ``-sum(exp(lp_train - lp_sample) * advantage)`` over sampled tokens."""
        loss = 0.0
        tokens = 0
        for d, lp_train in zip(data_D, logprobs_D, strict=True):
            lp_sample = d.loss_fn_inputs["logprobs"].to_torch()
            adv = d.loss_fn_inputs["advantages"].to_torch()
            mask = d.loss_fn_inputs["mask"].to_torch() if "mask" in d.loss_fn_inputs else None
            ratio = (lp_train.float() - lp_sample.float()).exp()
            term = ratio * adv.float()
            if mask is not None:
                term = term * mask.float()
                tokens += int(mask.sum().item())
            loss -= float(term.sum().item())
        step = self.steps[-1] if self.steps else {}
        step["optim_step_completed"] = True
        step["optim_step_completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        step["is_surrogate_loss"] = loss
        step["is_surrogate_loss_per_token"] = loss / tokens if tokens else 0.0
        step["optim_metrics"] = {
            k: v for k, v in (metrics or {}).items() if isinstance(v, (int, float))
        }


@contextlib.contextmanager
def training_hooks(recorder: StepRecorder):
    """Wrap three module attributes of ``tinker_cookbook.rl.train``; restored on exit."""
    from tinker_cookbook.rl import train as train_mod

    orig_prepare = train_mod.prepare_minibatch
    orig_train = train_mod._train_step_and_publish
    orig_defaults = train_mod.with_default_rollout_settings

    async def prepare_minibatch(rollout_loops_P, trajectory_groups_P, *args, **kwargs):
        data_D, metrics, usage = await orig_prepare(
            rollout_loops_P, trajectory_groups_P, *args, **kwargs
        )
        metrics.update(batch_health_metrics(trajectory_groups_P))
        metrics.update(RUN_STATS.snapshot())
        recorder.record_batch(list(trajectory_groups_P), list(data_D), metrics)
        for g, loop in zip(recorder.steps[-1]["groups"], rollout_loops_P, strict=True):
            g["tags"] = list(loop.logging_tags())
        return data_D, metrics, usage

    async def train_step_and_publish(data_D, training_client, *args, **kwargs):
        logprobs_D, publish = await orig_train(data_D, training_client, *args, **kwargs)
        recorder.record_train(list(data_D), logprobs_D, kwargs.get("metrics"))
        return logprobs_D, publish

    def with_default_rollout_settings(dataset, *args, **kwargs):
        eff = orig_defaults(dataset, *args, **kwargs)
        # The dataset the loop really trains on: assert again, on it.
        builders = [b for i in range(len(eff)) for b in eff.get_batch(i)]
        recorder.policy_checks.append(assert_termination_policy(builders))
        return eff

    train_mod.prepare_minibatch = prepare_minibatch
    train_mod._train_step_and_publish = train_step_and_publish
    train_mod.with_default_rollout_settings = with_default_rollout_settings
    try:
        yield
    finally:
        train_mod.prepare_minibatch = orig_prepare
        train_mod._train_step_and_publish = orig_train
        train_mod.with_default_rollout_settings = orig_defaults


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def run_dir_for(name: str | None, mode: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = RUNS_DIR / (name or f"{mode}-{stamp}")
    d.mkdir(parents=True, exist_ok=True)
    return d


_LOG_HANDLERS: list[logging.Handler] = []


def setup_logging(run_dir: Path) -> None:
    tinker_setup.install_secret_redaction()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in _LOG_HANDLERS:  # a second run in the same process (``step``)
        root.removeHandler(h)
        h.close()
    _LOG_HANDLERS.clear()
    fh = logging.FileHandler(run_dir / "run.log")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    _LOG_HANDLERS.extend((fh, sh))
    for noisy in ("httpx", "httpcore", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def say(msg: str) -> None:
    logger.info(msg)


async def with_billing_watch(coro: Awaitable[Any]) -> Any:
    """Run ``coro``; cancel it as soon as Tinker returns HTTP 402 anywhere."""
    task = asyncio.ensure_future(coro)
    while not task.done():
        await asyncio.wait({task}, timeout=0.5)
        if tinker_setup.BILLING_STOP.is_set() and not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
    if tinker_setup.BILLING_STOP.is_set():
        if task.done() and not task.cancelled() and task.exception() is not None:
            raise task.exception()  # type: ignore[misc]  # the BillingStop with the detail
        raise tinker_setup.BillingStop(tinker_setup.BILLING_STOP_MESSAGE)
    return task.result()


async def with_backoff(fn: Callable[[], Awaitable[Any]], tries: int = 4) -> Any:
    """Outer backoff for free-tier throttling, on top of the SDK's own retries
    (which already back off on 408/409/429/5xx). Never retries a 402."""
    import tinker

    delay = 10.0
    for attempt in range(tries):
        try:
            return await fn()
        except (tinker.RateLimitError, tinker.APIConnectionError, tinker.InternalServerError) as e:
            if attempt == tries - 1 or tinker_setup.BILLING_STOP.is_set():
                raise
            say(f"throttled / transient ({type(e).__name__}); retrying in {delay:.0f}s")
            await asyncio.sleep(delay)
            delay *= 3


async def leftover_sandboxes() -> list[str]:
    from elt_rl.sandbox.local_docker import list_sandbox_containers

    return await list_sandbox_containers()


OFFICIAL_IMAGE = "elt-rl-sandbox-official:0.1"


def is_official(name: str) -> bool:
    return name.startswith(OFFICIAL_TASK_PREFIX)


def task_dirs(names: list[str]) -> list[str]:
    """Toy task names -> folders; ``official:<task>`` is kept as is (Phase 4B:
    credentialed mode, Snowflake + Airbyte). Mixing both in one run is refused:
    the env config (warehouse, EL backend, image) is per run."""
    if any(is_official(n) for n in names) and not all(is_official(n) for n in names):
        raise SystemExit("do not mix toy and official:<task> tasks in one run")
    dirs = []
    for n in names:
        if is_official(n):
            dirs.append(n)
            continue
        d = TOY_TASKS_DIR / n
        if not (d / "config.yaml").is_file():
            raise SystemExit(f"unknown toy task {n!r}")
        dirs.append(str(d))
    return dirs


def env_config(args: argparse.Namespace, run_dir: Path) -> ELTEnvConfig:
    official = any(is_official(t) for t in (getattr(args, "tasks", None) or []))
    credentialed: dict[str, Any] = {}
    if official:  # Snowflake + Airbyte, credentialed sandbox (Phase 4B)
        credentialed = {"destination": "snowflake", "el_backend": "airbyte"}
        credentialed["image"] = OFFICIAL_IMAGE
    return ELTEnvConfig(
        **credentialed,
        max_turns=args.max_turns,
        max_generation_tokens=args.max_tokens,
        max_trajectory_tokens=args.max_trajectory_tokens,
        command_timeout=args.command_timeout,
        max_concurrent_groups=args.max_concurrent_groups,
        transcript_dir=str(run_dir / "transcripts"),
    )


def guard_and_preflight(args: argparse.Namespace, shape: budget.RunShape) -> dict[str, Any]:
    """Key, budget, live preflight. Exits on any failure (no Tinker work started)."""
    if not tinker_setup.load_api_key():
        raise SystemExit("TINKER_API_KEY not found in the environment or .env")
    tinker_setup.install_billing_stop()
    if args.model != DEFAULT_MODEL and not args.allow_paid:
        raise SystemExit(f"{args.model} is not the free tier: needs --allow-paid")
    try:
        report = budget.check_budget(args.model, shape, args.max_usd, args.allow_paid)
    except budget.BudgetExceeded as e:
        say(str(e))
        raise SystemExit(EXIT_BUDGET) from None
    for line in report.lines():
        say(line)
    pre = tinker_setup.preflight(args.model, args.renderer)
    for line in pre.lines():
        say(line)
    return {
        "budget": {
            "model": report.model,
            "free": report.free,
            "bound_tokens": report.usage.__dict__,
            "bound_usd": report.usd,
            "max_usd": report.max_usd,
        },
        "preflight": pre.__dict__,
    }


def usage_dict(usage: Any, model: str) -> dict[str, Any]:
    return {
        "tokens": dict(usage.__dict__),
        "estimated_usd": budget.usd_for(model, usage),
    }


def write_report(run_dir: Path, report: dict[str, Any]) -> Path:
    path = run_dir / "report.json"
    path.write_text(tinker_setup.redact(json.dumps(report, indent=2, default=str)))
    say(f"report: {path.relative_to(REPO_ROOT)}")
    return path


# ---------------------------------------------------------------------------
# R0: connectivity
# ---------------------------------------------------------------------------


async def run_r0(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    import tinker
    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.utils.cost_estimation import TokenUsage

    shape = budget.RunShape(
        n_trajectories=0,
        max_turns=0,
        max_tokens=args.max_tokens,
        max_trajectory_tokens=0,
        sampling_only_prompt_tokens=512,
    )
    report: dict[str, Any] = {"run": "R0", **guard_and_preflight(args, shape)}
    renderer = get_renderer(args.renderer, tokenizer_utils.get_tokenizer(args.model))
    messages = [{"role": "user", "content": "Reply with the single word: pong"}]
    prompt = renderer.build_generation_prompt(messages)
    params = tinker.SamplingParams(
        max_tokens=args.max_tokens, temperature=1.0, stop=renderer.get_stop_sequences()
    )
    service = tinker.ServiceClient()
    sampler = await service.create_sampling_client_async(base_model=args.model)

    async def sample() -> Any:
        return await sampler.sample_async(prompt=prompt, num_samples=1, sampling_params=params)

    t0 = time.monotonic()
    res = await with_backoff(sample)
    seq = res.sequences[0]
    msg, _ = renderer.parse_response(seq.tokens)
    usage = TokenUsage(sampled=len(seq.tokens), prefill_uncached=prompt.length)
    text = transcripts._text(msg.get("content"))
    say(f"R0 sample ({time.monotonic() - t0:.1f}s, {len(seq.tokens)} tokens): {text[:300]!r}")
    report.update(
        {
            "prompt_tokens": prompt.length,
            "sampled_tokens": len(seq.tokens),
            "stop_reason": str(seq.stop_reason),
            "completion": text[:2000],
            "seconds": time.monotonic() - t0,
            "usage": usage_dict(usage, args.model),
        }
    )
    return report


# ---------------------------------------------------------------------------
# R1: dry rollout (sampling only)
# ---------------------------------------------------------------------------


async def run_r1(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    import tinker
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.rollouts import do_group_rollout

    tasks = args.tasks or ["warmup"]
    shape = budget.RunShape(
        n_trajectories=len(tasks) * args.group_size,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_trajectory_tokens=args.max_trajectory_tokens,
    )
    report: dict[str, Any] = {"run": "R1", **guard_and_preflight(args, shape)}
    cfg = env_config(args, run_dir)
    builders = [
        ELTEnvGroupBuilder(d, args.group_size, args.model, args.renderer, cfg, batch_index=0)
        for d in task_dirs(tasks)
    ]
    report["termination_policy"] = assert_termination_policy(builders)
    service = tinker.ServiceClient()
    sampler = await service.create_sampling_client_async(base_model=args.model)
    policy = TinkerTokenCompleter(sampler, max_tokens=args.max_tokens, temperature=1.0)
    t0 = time.monotonic()
    groups = await asyncio.gather(*[do_group_rollout(b, policy) for b in builders])
    report["seconds"] = time.monotonic() - t0
    report["usage"] = usage_dict(budget.usage_from_groups(groups), args.model)
    report["groups"] = [
        {"task": b.task_name, "rewards": g.get_total_rewards()}
        for b, g in zip(builders, groups, strict=True)
    ]
    return report


# ---------------------------------------------------------------------------
# R2: one RL step
# ---------------------------------------------------------------------------


def r2_setup(
    args: argparse.Namespace, run_dir: Path, tasks: list[str]
) -> tuple[ELTDatasetBuilder, budget.RunShape]:
    """The dataset builder and the token bound of one RL step (R2 and offline)."""
    dataset_builder = ELTDatasetBuilder(
        model_name=args.model,
        batch_size=args.groups_per_batch,
        group_size=args.group_size,
        renderer_name=args.renderer,
        task_dirs=task_dirs(tasks),
        n_epochs=max(1, math.ceil(args.groups_per_batch * args.max_steps / len(tasks))),
        seed=args.seed,
        env=env_config(args, run_dir),
    )
    shape = budget.RunShape(
        n_trajectories=args.groups_per_batch * args.group_size * args.max_steps,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_trajectory_tokens=args.max_trajectory_tokens,
        optim_steps=1,  # every trajectory is trained on once
    )
    return dataset_builder, shape


async def check_dataset_policy(dataset_builder: ELTDatasetBuilder, model: str) -> dict[str, Any]:
    """Startup assertion on the builders the loop will run (before any Tinker call)."""
    from tinker_cookbook.rl.rollout_presets import default_rollout_config_for_model

    dataset, _ = await dataset_builder()
    info = assert_termination_policy(effective_builders(dataset, model))
    model_default = default_rollout_config_for_model(model).termination
    default_zrol = getattr(model_default, "zero_reward_on_limit", None)
    say(
        f"termination policy: ours, zero_reward_on_limit={info['zero_reward_on_limit']} "
        f"for all {info['n_groups']} groups (model default would be "
        f"zero_reward_on_limit={default_zrol})"
    )
    return {**info, "model_default_zero_reward_on_limit": default_zrol}


async def train_one_step(
    args: argparse.Namespace,
    run_dir: Path,
    dataset_builder: ELTDatasetBuilder,
    tasks: list[str],
) -> dict[str, Any]:
    """Run ``rl.train.main`` for ``args.max_steps`` step(s) with our hooks; return
    the step record, checkpoint and token usage."""
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.rl import train as train_mod
    from tinker_cookbook.utils.cost_estimation import TokenUsage

    config = train_mod.Config(
        learning_rate=args.lr,
        dataset_builder=dataset_builder,
        model_name=args.model,
        recipe_name=RECIPE_NAME,
        max_tokens=args.max_tokens,
        log_path=str(run_dir),
        renderer_name=args.renderer,
        lora_rank=args.lora_rank,
        max_steps=args.max_steps,
        eval_every=0,
        save_every=0,  # the final checkpoint is always saved by rl.train.main
        catch_group_errors=True,
        remove_constant_reward_groups=False,
        num_groups_to_log=args.groups_per_batch,
        temperature=1.0,
    )
    out: dict[str, Any] = {
        "config": {
            "learning_rate": args.lr,
            "lora_rank": args.lora_rank,
            "loss_fn": config.loss_fn,
            "groups_per_batch": args.groups_per_batch,
            "group_size": args.group_size,
            "max_steps": args.max_steps,
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            "max_trajectory_tokens": args.max_trajectory_tokens,
            "tasks": tasks,
        }
    }
    recorder = StepRecorder(run_dir)
    t0 = time.monotonic()
    with training_hooks(recorder):
        await train_mod.main(config)
    out["seconds"] = time.monotonic() - t0
    out["steps"] = recorder.steps
    out["termination_policy_checked_on_loop_dataset"] = recorder.policy_checks
    out["run_stats"] = RUN_STATS.snapshot()
    ckpt = checkpoint_utils.get_last_checkpoint(str(run_dir))
    out["checkpoint"] = ckpt.to_dict() if ckpt else None
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.is_file():
        rows = [json.loads(x) for x in metrics_path.read_text().splitlines() if x.strip()]
        out["logged_metrics"] = rows
        last = {k: v for r in rows for k, v in r.items()}
        toks = {k: v for k, v in last.items() if k.startswith("tokens/cumulative/")}
        u = TokenUsage(
            sampled=int(toks.get("tokens/cumulative/sampled", 0)),
            prefill_cached=int(toks.get("tokens/cumulative/prefill_cached", 0)),
            prefill_uncached=int(toks.get("tokens/cumulative/prefill_uncached", 0)),
            trained=int(toks.get("tokens/cumulative/trained", 0)),
        )
        out["usage"] = {
            "tokens": toks,
            "cookbook_cost_usd": last.get("cost/cumulative_usd"),
            "estimated_usd_from_price_table": budget.usd_for(args.model, u),
        }
    return out


async def run_r2(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    tasks = args.tasks or list(R2_TASKS)
    dataset_builder, shape = r2_setup(args, run_dir, tasks)
    policy = await check_dataset_policy(dataset_builder, args.model)
    report: dict[str, Any] = {"run": "R2", **guard_and_preflight(args, shape)}
    report["termination_policy"] = policy
    report.update(await train_one_step(args, run_dir, dataset_builder, tasks))
    return report


# ---------------------------------------------------------------------------
# offline: the same step against a fake Tinker service (no key, no network)
# ---------------------------------------------------------------------------


async def run_offline(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    """R2's code path with :mod:`elt_rl.fake_tinker` in place of the service."""
    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.renderers import get_renderer

    from elt_rl import fake_tinker
    from elt_rl.tasks.loader import load_task

    tasks = args.tasks or list(R2_TASKS)
    dataset_builder, shape = r2_setup(args, run_dir, tasks)
    report: dict[str, Any] = {
        "run": "offline",
        "fake_tinker": True,
        "note": (
            "OFFLINE RUN AGAINST A FAKE TINKER SERVICE. Sampling returns scripted "
            "policies encoded with the real renderer; forward_backward / optim_step / "
            "checkpoints are recorded, no model weights exist or change. Rewards, "
            "advantages, datums and health metrics come from the real cookbook loop, "
            "env, sandboxes and grader."
        ),
        "policy_mix": list(args.policies),
    }
    # Same budget guard as R2 (no preflight: nothing live is called).
    est = budget.check_budget(args.model, shape, args.max_usd, args.allow_paid)
    for line in est.lines():
        say(line)
    report["budget"] = {"model": est.model, "free": est.free, "bound_usd": est.usd}
    report["termination_policy"] = await check_dataset_policy(dataset_builder, args.model)
    renderer = get_renderer(args.renderer, tokenizer_utils.get_tokenizer(args.model))
    log = fake_tinker.CallLog()
    book = fake_tinker.ScriptBook(
        [load_task(d) for d in task_dirs(tasks)], renderer, log, mix=args.policies
    )
    with fake_tinker.patched(book, rates=budget.price_for(args.model).rates):
        report.update(await train_one_step(args, run_dir, dataset_builder, tasks))
    calls = log.summary()
    (run_dir / "fake_tinker_calls.json").write_text(json.dumps(calls, indent=2, default=str))
    report["fake_tinker_calls"] = {k: v for k, v in calls.items() if k != "forward_backward"}
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m elt_rl.train", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, help_ in (
        ("r0", "connectivity: one short completion"),
        ("r1", "dry rollout on warmup, sampling only"),
        ("r2", "one RL optimization step"),
        ("step", "graders: preflight, R1, then R2 (one command)"),
        ("offline", "R2 against a fake Tinker service: no key, no network"),
    ):
        s = sub.add_parser(mode, help=help_)
        s.add_argument("--model", default=DEFAULT_MODEL)
        s.add_argument("--renderer", default=None, help="default: the cookbook's recommended one")
        s.add_argument("--allow-paid", action="store_true", help="permit a non-free model")
        s.add_argument("--max-usd", type=float, default=None, help="0 (2.0 with --allow-paid)")
        s.add_argument("--run-name", default=None)
        s.add_argument("--max-tokens", type=int, default=64 if mode == "r0" else 4096)
        if mode == "r0":
            continue
        s.add_argument("--tasks", type=lambda v: v.split(","), default=None)
        s.add_argument("--group-size", type=int, default=1 if mode == "r1" else 4)
        s.add_argument("--max-turns", type=int, default=20)
        s.add_argument("--max-trajectory-tokens", type=int, default=48 * 1024)
        s.add_argument("--command-timeout", type=int, default=120)
        s.add_argument("--max-concurrent-groups", type=int, default=2)
        if mode == "offline":
            s.add_argument(
                "--policies",
                type=lambda v: tuple(v.split(",")),
                default=("gold", "el_only", "empty", "wrong_model"),
                help="scripted policy mix inside each group",
            )
        if mode in ("r2", "step", "offline"):
            s.add_argument("--groups-per-batch", type=int, default=4)
            s.add_argument("--max-steps", type=int, default=1)
            s.add_argument("--lr", type=float, default=1e-4)
            s.add_argument("--lora-rank", type=int, default=32)
            s.add_argument("--seed", type=int, default=0)
    return p


async def amain(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    runner = {"r0": run_r0, "r1": run_r1, "r2": run_r2, "offline": run_offline}[args.mode]
    report = await with_billing_watch(runner(args, run_dir))
    tdir = run_dir / "transcripts"
    if tdir.is_dir():
        paths = transcripts.write_best_worst(tdir, run_dir)
        if paths:
            report["best_transcript"], report["worst_transcript"] = (
                str(p.relative_to(REPO_ROOT)) for p in paths
            )
        recs = transcripts.load_records(tdir)
        report["trajectories"] = [
            {
                k: r.get(k)
                for k in (
                    "task",
                    "rollout_id",
                    "total_reward",
                    "stop_reason",
                    "turns",
                    "parse_errors",
                    "prefill_tokens",
                    "sampled_tokens",
                    "excluded",
                    "infra_error",
                )
            }
            | {"breakdown": transcripts.breakdown(r.get("metrics", {}))}
            for r in recs
        ]
    report["leftover_sandboxes"] = await leftover_sandboxes()
    return report


def run_one(args: argparse.Namespace) -> int:
    run_dir = run_dir_for(args.run_name, args.mode)
    setup_logging(run_dir)
    say(f"run dir: {run_dir.relative_to(REPO_ROOT)}; model {args.model}; renderer {args.renderer}")
    try:
        report = asyncio.run(amain(args, run_dir))
    except tinker_setup.BillingStop as e:
        say(f"STOPPED: {e}")
        write_report(run_dir, {"run": args.mode, "stopped": "billing", "message": str(e)})
        print(f"\n{tinker_setup.BILLING_HINT}\n", file=sys.stderr)
        return EXIT_BILLING
    write_report(run_dir, report)
    return 0


def run_step(args: argparse.Namespace) -> int:
    """``make rl-step``: R1 (one warmup episode, sampling only) then R2. Each run
    does its own key load, budget guard and preflight; a 402 stops both."""
    base = args.run_name or f"step-{time.strftime('%Y%m%d-%H%M%S')}"
    r1 = argparse.Namespace(**vars(args))
    r1.mode, r1.run_name, r1.group_size, r1.tasks = "r1", f"{base}/r1", 1, ["warmup"]
    rc = run_one(r1)
    if rc:
        return rc
    r2 = argparse.Namespace(**vars(args))
    r2.mode, r2.run_name = "r2", f"{base}/r2"
    return run_one(r2)


def main(argv: list[str] | None = None) -> int:
    from tinker_cookbook import model_info

    args = build_parser().parse_args(argv)
    if args.max_usd is None:
        args.max_usd = 2.0 if args.allow_paid else 0.0
    if args.renderer is None:
        args.renderer = model_info.get_recommended_renderer_name(args.model)
    if args.mode == "step":
        return run_step(args)
    return run_one(args)


if __name__ == "__main__":
    sys.exit(main())
