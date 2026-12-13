"""One RL step, offline: the real cookbook ``rl.train.main`` + our env + Docker
sandboxes + grader, with :mod:`elt_rl.fake_tinker` in place of the Tinker service.

``make rl-offline`` (``pytest -m offline_rl``); needs Docker and the sandbox
image, no key. The run is done once per module, into ``runs/offline_rl_test/``,
with groups_per_batch 4 and group_size 4 on warmup + the 3 toy tasks; each group
mixes the scripted policies gold, el_only, empty and wrong_model.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
from pathlib import Path
from typing import Any

import pytest

from elt_rl import train

pytestmark = pytest.mark.offline_rl

RUN_NAME = "offline_rl_test"
RUN_DIR = train.RUNS_DIR / RUN_NAME
TASKS = {"warmup", "bookstore", "support_tickets", "weather_stations"}


@pytest.fixture(scope="module")
def run() -> dict[str, Any]:
    shutil.rmtree(RUN_DIR, ignore_errors=True)
    saved = os.environ.pop("TINKER_API_KEY", None)  # offline: no key needed or used
    try:
        rc = train.main(["offline", "--run-name", RUN_NAME])
    finally:
        if saved is not None:
            os.environ["TINKER_API_KEY"] = saved
    assert rc == 0
    report = json.loads((RUN_DIR / "report.json").read_text())
    calls = json.loads((RUN_DIR / "fake_tinker_calls.json").read_text())
    return {"report": report, "calls": calls, "step": report["steps"][0]}


def test_one_step_on_all_four_tasks(run):
    r = run["report"]
    assert r["fake_tinker"] is True
    assert len(r["steps"]) == 1
    groups = run["step"]["groups"]
    assert len(groups) == 4
    assert {g["tags"][-1] for g in groups} == TASKS
    assert all(len(g["rewards"]) == 4 for g in groups)
    assert r["config"]["groups_per_batch"] == 4 and r["config"]["group_size"] == 4


def test_every_trajectory_graded_under_our_termination_policy(run):
    r = run["report"]
    # Startup assertion and the one on the dataset the loop itself built.
    assert r["termination_policy"]["zero_reward_on_limit"] is False
    assert r["termination_policy"]["model_default_zero_reward_on_limit"] is True
    assert r["termination_policy_checked_on_loop_dataset"] == [
        {"zero_reward_on_limit": False, "grader_timeout_seconds": 900.0, "n_groups": 4}
    ]
    # Where the cookbook applies the policy, for every group: ours, no clamping.
    checks = run["calls"]["termination_checks"]
    assert len(checks) == 4
    assert all(c["zero_reward_on_limit"] is False for c in checks)
    assert sum(c["n_trajectories"] for c in checks) == 16
    assert all(c["rewards_before"] == c["rewards_after"] for c in checks)
    # Every trajectory went through final_grade (grade + replays).
    trajs = r["trajectories"]
    assert len(trajs) == 16
    for t in trajs:
        assert "grade" in t["breakdown"] and "reward" in t["breakdown"]
        b = t["breakdown"]
        if b.get("replay/skipped_live_zero"):  # live grade 0: replays cannot add credit
            assert b["grade"] == 0.0 and "replay/reward" not in b
        else:
            assert "replay/reward" in b and "hidden/reward" in b


def test_reward_variance_in_every_group(run):
    for g in run["step"]["groups"]:
        assert g["reward_variance"] > 0, g
        assert max(g["rewards"]) == 1.0  # the gold member
        assert min(g["rewards"]) == 0.0  # the empty member
    assert run["step"]["health"]["health/frac_zero_variance_groups"] == 0.0


def test_advantages_are_group_mean_centered(run):
    step = run["step"]
    for g in step["groups"]:
        mean = statistics.fmean(g["rewards"])
        expected = [x - mean for x in g["rewards"]]
        assert g["advantages"] == pytest.approx(expected, abs=1e-6)
        assert sum(g["advantages"]) == pytest.approx(0.0, abs=1e-6)
    assert step["n_nonzero_advantages"] == 16
    assert step["n_tokens_with_nonzero_advantage"] > 0


def test_datums_are_well_formed(run):
    step = run["step"]
    (fb,) = run["calls"]["forward_backward"]
    assert fb["loss_fn"] == "importance_sampling"
    assert fb["n_datums"] == step["n_datums"] == 16
    group_advs = {round(a, 5) for g in step["groups"] for a in g["advantages"]}
    for d in fb["datums"]:
        assert d["shapes_consistent"], d
        assert d["model_input_length"] == d["target_tokens"] == d["logprobs"] == d["advantages"]
        assert d["loss_fn_input_keys"] == ["advantages", "logprobs", "target_tokens"]
        # Sampled tokens carry exactly their trajectory's advantage.
        assert len(d["distinct_nonzero_advantages"]) == 1
        assert round(d["distinct_nonzero_advantages"][0], 5) in group_advs
        assert 0 < d["tokens_with_nonzero_advantage"] < d["advantages"]
    assert (
        sum(d["tokens_with_nonzero_advantage"] for d in fb["datums"])
        == (step["n_tokens_with_nonzero_advantage"])
    )


def test_one_forward_backward_and_one_optim_step(run):
    calls, r = run["calls"], run["report"]
    assert calls["lora_training_clients"] == [{"base_model": train.DEFAULT_MODEL, "rank": 32}]
    assert calls["forward_backward_calls"] == 1
    assert calls["optim_step_calls"] == 1
    assert calls["optim_step"][0]["learning_rate"] == r["config"]["learning_rate"] == 1e-4
    assert run["step"]["optim_step_completed"] is True
    assert calls["truncated_samples"] == 0


def test_checkpoint_saved(run):
    calls, r = run["calls"], run["report"]
    assert calls["save_state"] == ["final"]
    assert calls["save_weights_for_sampler"] == ["final"]
    ckpt = r["checkpoint"]
    assert ckpt["name"] == "final" and ckpt["batch"] == 1
    assert ckpt["state_path"].startswith("tinker://fake-")
    assert (RUN_DIR / "checkpoints.jsonl").is_file()


def test_health_metrics_and_transcripts_written(run):
    health = [json.loads(x) for x in (RUN_DIR / "health.jsonl").read_text().splitlines()]
    assert len(health) == 1
    for k in (
        "health/frac_zero_variance_groups",
        "health/reward_mean",
        "health/replay_mismatch_count",
        "health/hidden_mismatch_count",
        "health/infra_error_count",
        "infra_error/excluded_trajectories_total",
    ):
        assert k in health[0], k
    assert health[0]["health/infra_error_count"] == 0
    assert health[0]["health/replay_mismatch_count"] == 0
    logged = {k for row in run["report"]["logged_metrics"] for k in row}
    assert "health/frac_zero_variance_groups" in logged  # in the cookbook's metrics.jsonl
    files = sorted((RUN_DIR / "transcripts").glob("*.jsonl"))
    assert len(files) == 4
    assert sum(len(f.read_text().splitlines()) for f in files) == 16
    best = (RUN_DIR / "best_trajectory.md").read_text()
    worst = (RUN_DIR / "worst_trajectory.md").read_text()
    assert "fake-tinker" in best and "policy=gold" in best
    assert "policy=empty" in worst


def test_tokens_counted_cost_zero_and_sandboxes_gone(run):
    r = run["report"]
    toks = r["usage"]["tokens"]
    assert toks["tokens/cumulative/sampled"] == run["calls"]["sampled_tokens"] > 0
    assert toks["tokens/cumulative/trained"] > 0
    assert r["usage"]["estimated_usd_from_price_table"] == 0.0
    assert r["leftover_sandboxes"] == []


def test_no_secret_in_outputs(run):
    from elt_rl.tinker_setup import _parse_env_file

    env_file = train.REPO_ROOT / ".env"
    key = _parse_env_file(env_file).get("TINKER_API_KEY") if env_file.is_file() else None
    key = key or os.environ.get("TINKER_API_KEY")
    if not key:
        pytest.skip("no key on this machine to look for")
    for p in Path(RUN_DIR).rglob("*"):
        if p.is_file():
            assert key not in p.read_text(errors="replace"), p
