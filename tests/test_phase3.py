"""Phase 3 units without Tinker or Docker: budget guard, termination-policy
assertion, infra_error handling, transcripts, key loading and the 402 stop."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.types import TrajectoryGroup
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult

from elt_rl import budget, tinker_setup, transcripts
from elt_rl.env import (
    INFRA_ERROR_TYPE,
    ELTDatasetBuilder,
    ELTEnvConfig,
    ELTEnvGroupBuilder,
    exclude_infra_errors,
)
from elt_rl.sandbox.local_docker import LocalDockerSandbox, looks_like_docker_failure
from elt_rl.train import (
    DEFAULT_MODEL,
    TerminationPolicyError,
    assert_termination_policy,
    effective_builders,
)

FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
PAID = "Qwen/Qwen3.5-4B"


# --- budget guard ---------------------------------------------------------------


def test_estimate_usage_bound():
    shape = budget.RunShape(
        n_trajectories=16, max_turns=20, max_tokens=4096, max_trajectory_tokens=49152, optim_steps=1
    )
    u = budget.estimate_usage(shape)
    assert u.prefill_uncached == 16 * 20 * 49152 and u.prefill_cached == 0
    assert u.sampled == 16 * min(20 * 4096, 49152)  # capped by the trajectory budget
    assert u.trained == 16 * 49152


def test_free_model_costs_zero_and_passes_zero_limit():
    shape = budget.RunShape(16, 20, 4096, 49152, optim_steps=1)
    r = budget.check_budget(FREE, shape, max_usd=0.0, allow_paid=False)
    assert r.free and r.usd == 0.0
    assert DEFAULT_MODEL == FREE


def test_paid_model_needs_flag_and_is_priced_exactly():
    shape = budget.RunShape(1, 1, 1000, 2000, optim_steps=1)
    with pytest.raises(budget.BudgetExceeded, match="allow-paid"):
        budget.check_budget(PAID, shape, max_usd=2.0, allow_paid=False)
    r = budget.check_budget(PAID, shape, max_usd=2.0, allow_paid=True)
    # prefill 2000 * 0.10 + sample 1000 * 0.50 + train 2000 * 0.737, per 1M tokens
    assert r.usd == pytest.approx((2000 * 0.10 + 1000 * 0.50 + 2000 * 0.737) / 1e6)


def test_budget_aborts_above_limit_unknown_model_and_context():
    big = budget.RunShape(16, 20, 4096, 49152, optim_steps=1)
    with pytest.raises(budget.BudgetExceeded, match="above the limit"):
        budget.check_budget(PAID, big, max_usd=2.0, allow_paid=True)  # ~$2.5 bound
    with pytest.raises(budget.BudgetExceeded, match="no price"):
        budget.check_budget("some/Model", big, max_usd=100, allow_paid=True)
    with pytest.raises(budget.BudgetExceeded, match="context"):
        budget.check_budget(FREE, budget.RunShape(1, 1, 1, 70000), 0.0, False)


def test_price_table_free_entry_is_all_zero():
    p = budget.load_prices()[FREE]
    assert p.free and p.renderer == "tml_v0" and p.context == 65536
    r = p.rates
    assert (
        r.prefill_usd_per_million
        == r.cached_prefill_usd_per_million
        == r.sample_usd_per_million
        == r.train_usd_per_million
        == 0.0
    )


# --- termination policy assertion -------------------------------------------------


def _dataset(model: str):
    ds, _ = asyncio.run(ELTDatasetBuilder(model_name=model, batch_size=4, group_size=2)())
    return ds


@pytest.mark.parametrize("model", [FREE, PAID])
def test_effective_termination_policy_is_ours(model):
    info = assert_termination_policy(effective_builders(_dataset(model), model))
    assert info["zero_reward_on_limit"] is False and info["n_groups"] == 4


class _NoPolicyBuilder(ELTEnvGroupBuilder):
    def termination_policy(self):  # leaves it to the training loop's model default
        return None


class _ClampingBuilder(ELTEnvGroupBuilder):
    def termination_policy(self):
        return TerminationRewardPolicy(zero_reward_on_limit=True)


def test_termination_assertion_catches_model_default_and_clamping():
    from elt_rl.env import ELTDataset

    ds = ELTDataset([_NoPolicyBuilder("/x/warmup", 2, FREE)], batch_size=1)
    # The Inkling default (agentic) would wrap the builder and clamp.
    with pytest.raises(TerminationPolicyError):
        assert_termination_policy(effective_builders(ds, FREE))
    with pytest.raises(TerminationPolicyError):
        assert_termination_policy([_ClampingBuilder("/x/warmup", 2, FREE)])


def test_builder_strategy_is_explicit_without_retries():
    s = ELTEnvGroupBuilder("/x/warmup", 4, FREE).rollout_strategy()
    assert s.max_retries == 0 and s.min_successful == 2
    assert ELTEnvGroupBuilder("/x/warmup", 1, FREE).rollout_strategy().min_successful == 1


# --- infra_error exclusion --------------------------------------------------------


def _traj(reason="tool_stopped"):
    return SimpleNamespace(transitions=[], stop_reason=reason)


def _group(rewards, infra):
    return TrajectoryGroup(
        [_traj() for _ in rewards],
        list(rewards),
        [
            {"reward": r, **({"infra_error": 1.0} if bad else {})}
            for r, bad in zip(rewards, infra, strict=True)
        ],
    )


def test_exclude_infra_errors_drops_and_records():
    g = _group([0.3, 0.0, 1.0, 0.3], [False, True, False, False])
    kept = exclude_infra_errors(g, [None, "freeze: docker daemon", None, None])
    assert kept.final_rewards_G == [0.3, 1.0, 0.3]
    assert [e.error_type for e in kept.rollout_errors] == [INFRA_ERROR_TYPE]
    assert "docker daemon" in kept.rollout_errors[0].error_message
    # health recomputed on the kept trajectories
    assert kept.metrics_G[0]["health/group_reward_spread"] == pytest.approx(0.7)
    assert kept.metrics_G[0]["infra_error/excluded_in_group"] == 1.0
    # untouched when nothing is an infra error
    clean = _group([0.1, 0.2], [False, False])
    assert exclude_infra_errors(clean, [None, None]) is clean


def test_batch_health_counts_infra_errors():
    from elt_rl.health import batch_health_metrics

    kept = exclude_infra_errors(_group([0.3, 0.0, 1.0], [False, True, False]), [None, "x", None])
    flat = exclude_infra_errors(_group([0.5, 0.5], [False, False]), [None, None])
    m = batch_health_metrics([kept, flat])
    assert m["health/infra_error_count"] == 1.0
    assert m["health/frac_zero_variance_groups"] == 0.5 and m["health/reward_max"] == 1.0


def test_all_infra_errors_drop_the_group():
    with pytest.raises(AllTrajectoriesFailedError):
        exclude_infra_errors(_group([0.0, 0.0], [True, True]), ["a", "b"])


def test_builder_run_excludes_infra_and_writes_transcripts(tmp_path, monkeypatch):
    from tinker_cookbook.rl import types as rl_types

    cfg = ELTEnvConfig(transcript_dir=str(tmp_path / "t"))
    b = ELTEnvGroupBuilder("/x/warmup", 3, FREE, config=cfg, batch_index=0)
    group = _group([0.9, 0.0, 0.3], [False, False, False])
    bad = SimpleNamespace(infra_error="exec: Error response from daemon", rollout_id="r1")
    ok = SimpleNamespace(infra_error=None, rollout_id="r0")
    env = SimpleNamespace(message_env=SimpleNamespace(history=[{"role": "user", "content": "x"}]))
    b._graded = {
        id(group.trajectories_G[0]): (ok, env),
        id(group.trajectories_G[1]): (bad, env),
        id(group.trajectories_G[2]): (ok, env),
    }

    async def fake_run(self, policy):
        return group

    monkeypatch.setattr(rl_types.EnvGroupBuilder, "run", fake_run)
    kept = asyncio.run(b.run(policy=None))
    assert kept.final_rewards_G == [0.9, 0.3]
    recs = transcripts.load_records(tmp_path / "t")
    assert len(recs) == 3 and [r["excluded"] for r in recs] == [False, True, False]
    assert recs[1]["infra_error"].startswith("exec:")


class _CaptureSandbox:
    """export_tar fails a given number of times; classify_failure returns ``kind``."""

    def __init__(self, failures: int, kind: str):
        self.failures = failures
        self.kind = kind
        self.exports = 0
        self.infra_failures: list[str] = []
        self.last_export_error: str | None = None

    async def suspend(self):
        return True

    async def export_tar(self, paths, cwd, exclude=None, max_bytes=None, timeout=120):
        self.exports += 1
        if self.failures > 0:
            self.failures -= 1
            self.last_export_error = "failed: Error response from daemon"
            return None
        self.last_export_error = None
        import io
        import tarfile

        buf = io.BytesIO()
        tarfile.open(fileobj=buf, mode="w").close()
        return buf.getvalue()

    async def classify_failure(self):
        return self.kind

    async def stop(self):
        pass

    async def cleanup(self):
        pass


def _rollout(adapter, sandbox):
    from elt_rl.el_backends import LocalLoaderBackend
    from elt_rl.env import ELTRollout
    from elt_rl.tasks import load_toy_task

    task = load_toy_task("warmup")
    ns = adapter.create_namespace(f"inf_{id(sandbox)}")
    cfg = ELTEnvConfig(replay=False, hidden_replay=False)
    return ELTRollout(task, cfg, adapter, LocalLoaderBackend(adapter), ns, sandbox)


@pytest.mark.parametrize(
    "failures, kind, infra, exports",
    [
        (1, "infra", False, 4),  # first capture fails, the retry succeeds
        (4, "infra", True, 4),  # fails twice (artifacts + state each time)
        (2, "limits", False, 2),  # agent hit its limits: no retry, state missing
        (2, "healthy", False, 2),  # agent's own failure: no retry
    ],
)
def test_freeze_retries_only_infra_failures(adapter, failures, kind, infra, exports):
    sb = _CaptureSandbox(failures, kind)
    r = _rollout(adapter, sb)
    asyncio.run(r.freeze())
    assert (r.infra_error is not None) == infra and sb.exports == exports
    assert r.freeze_metrics["freeze/retried"] == float(kind == "infra")
    assert r.freeze_metrics["freeze/limit_hit"] == float(kind == "limits")
    reward, metrics = asyncio.run(r.final_grade("tool_stopped"))
    if infra:
        assert metrics["infra_error"] == 1.0 and reward == 0.0
    else:
        assert "infra_error" not in metrics


def test_docker_failure_hint():
    assert looks_like_docker_failure(126, "OCI runtime exec failed: ... resource temporarily")
    assert looks_like_docker_failure(1, "Error response from daemon: container x is not running")
    assert not looks_like_docker_failure(0, "Error response from daemon")
    assert not looks_like_docker_failure(127, "bash: dbt2: command not found")


@pytest.mark.parametrize(
    "kinds, runs, recorded",
    [
        (["infra", "infra"], 2, True),  # retried once, still failing -> infra failure
        (["infra", "healthy"], 2, False),  # retry failed but container fine: agent's
        (["limits"], 1, False),  # limits hit: not retried
        (["healthy"], 1, False),  # the agent's own command printed the text
    ],
)
def test_run_command_retries_only_infra(kinds, runs, recorded):
    sb = LocalDockerSandbox("fake", 0, 0)
    calls = {"runs": 0}
    queue = list(kinds)

    async def once(*a, **k):
        calls["runs"] += 1
        return SandboxResult(stdout="", stderr="Error response from daemon: boom", exit_code=1)

    async def classify():
        return queue.pop(0)

    sb._run_command_once = once  # type: ignore[method-assign]
    sb.classify_failure = classify  # type: ignore[method-assign]
    asyncio.run(sb.run_command("echo hi"))
    assert calls["runs"] == runs and bool(sb.infra_failures) == recorded


# --- transcripts ------------------------------------------------------------------


def test_transcript_markdown_and_best_worst(tmp_path):
    traj = SimpleNamespace(
        transitions=[
            SimpleNamespace(
                ob=SimpleNamespace(length=100), ac=SimpleNamespace(tokens=[1, 2]), metrics={}
            ),
            SimpleNamespace(
                ob=SimpleNamespace(length=150),
                ac=SimpleNamespace(tokens=[3]),
                metrics={"parse_error": 1.0},
            ),
        ],
        stop_reason="tool_stopped",
    )
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "ok"}],
            "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "ls"}'}}],
        },
        {"role": "tool", "content": "config.yaml"},
    ]
    recs = [
        transcripts.trajectory_record(
            task="warmup",
            rollout_id=f"r{i}",
            index=i,
            trajectory=traj,
            final_reward=rw,
            total_reward=rw,
            metrics={"reward": rw, "el": 1.0, "model/x/correct": 0.0, "model/x/exists": 1.0},
            messages=msgs,
            infra_error=None,
        )
        for i, rw in enumerate([0.3, 1.0])
    ]
    assert recs[0]["prefill_tokens"] == 250 and recs[0]["parse_errors"] == 1
    transcripts.write_group(tmp_path / "t", "g", recs)
    best, worst = transcripts.write_best_worst(tmp_path / "t", tmp_path)
    b = best.read_text()
    assert "r1" in b and "**tool call** `bash`" in b and "[thinking] hmm" in b
    assert "`model/x/correct`" in b and "model/x/exists" not in b
    assert "r0" in worst.read_text()


# --- key loading, redaction, billing stop -------------------------------------------


def test_load_api_key_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv(tinker_setup.KEY_NAME, raising=False)
    env = tmp_path / ".env"
    env.write_text("# comment\nOTHER=1\nexport TINKER_API_KEY='fake-key-for-tests-123'\n")
    assert tinker_setup.load_api_key(env)
    assert os.environ[tinker_setup.KEY_NAME] == "fake-key-for-tests-123"
    assert "OTHER" not in os.environ or os.environ["OTHER"] != "1"  # only the key is read


def test_missing_key_is_reported(tmp_path, monkeypatch):
    monkeypatch.delenv(tinker_setup.KEY_NAME, raising=False)
    assert not tinker_setup.load_api_key(tmp_path / "nope.env")


def test_secret_redaction(monkeypatch, caplog):
    monkeypatch.setenv(tinker_setup.KEY_NAME, "fake-secret-value-xyz")
    tinker_setup.install_secret_redaction()
    with caplog.at_level(logging.INFO):
        logging.getLogger("t").info("key is %s", "fake-secret-value-xyz")
    assert "fake-secret-value-xyz" not in caplog.text and "***" in caplog.text


def test_billing_402_is_fatal_and_sets_stop():
    from tinker.lib.internal_client_holder import InternalClientHolder

    tinker_setup.install_billing_stop()
    tinker_setup.BILLING_STOP.clear()
    try:
        fake_holder = SimpleNamespace()
        assert InternalClientHolder._should_pause_on_billing(fake_holder, 402, "balance") is False
        assert tinker_setup.BILLING_STOP.is_set()
    finally:
        tinker_setup.BILLING_STOP.clear()


def test_billing_watch_cancels_on_402():
    from elt_rl.train import with_billing_watch

    async def slow():
        await asyncio.sleep(30)

    async def go():
        async def trip():
            await asyncio.sleep(0.2)
            tinker_setup.BILLING_STOP.set()

        tripper = asyncio.ensure_future(trip())
        await with_billing_watch(slow())
        await tripper

    tinker_setup.BILLING_STOP.clear()
    try:
        with pytest.raises(tinker_setup.BillingStop):
            asyncio.run(asyncio.wait_for(go(), 5))
    finally:
        tinker_setup.BILLING_STOP.clear()


def test_gitignore_covers_secrets_and_runs():
    text = (Path(__file__).resolve().parent.parent / ".gitignore").read_text().splitlines()
    assert ".env" in text and "runs/" in text


# ---------------------------------------------------------------------------
# make rl-step: `train step` = R1 then R2; a 402 stops it with a clear message
# ---------------------------------------------------------------------------


def test_step_runs_r1_then_r2_and_stops_after_a_failed_r1(monkeypatch):
    from elt_rl import train

    seen = []

    def fake_run_one(args):
        seen.append((args.mode, args.run_name, args.group_size, args.tasks))
        return rc_by_mode[args.mode]

    monkeypatch.setattr(train, "run_one", fake_run_one)
    rc_by_mode = {"r1": 0, "r2": 0}
    assert train.main(["step", "--run-name", "s"]) == 0
    assert seen == [("r1", "s/r1", 1, ["warmup"]), ("r2", "s/r2", 4, None)]

    seen.clear()
    rc_by_mode = {"r1": train.EXIT_BILLING, "r2": 0}
    assert train.main(["step", "--run-name", "s"]) == train.EXIT_BILLING
    assert [s[0] for s in seen] == ["r1"]  # R2 never starts after a 402


def test_402_prints_the_prepaid_balance_hint(monkeypatch, tmp_path, capsys):
    from elt_rl import train

    async def billing_stop(args, run_dir):
        raise tinker_setup.BillingStop(tinker_setup.BILLING_STOP_MESSAGE)

    monkeypatch.setattr(train, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(train, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(train, "amain", billing_stop)
    monkeypatch.setattr(train, "setup_logging", lambda run_dir: None)
    rc = train.main(["r1", "--run-name", "x"])
    assert rc == train.EXIT_BILLING
    hint = (
        "Tinker free tier requires a positive prepaid balance; add credit in the console and rerun."
    )
    assert hint == tinker_setup.BILLING_HINT
    assert hint in capsys.readouterr().err
    report = (tmp_path / "x" / "report.json").read_text()
    assert '"stopped": "billing"' in report and hint in report


def test_offline_mode_is_in_the_cli():
    from elt_rl.train import build_parser

    args = build_parser().parse_args(["offline"])
    assert args.policies == ("gold", "el_only", "empty", "wrong_model")
    assert args.groups_per_batch == 4 and args.group_size == 4 and args.max_steps == 1
