"""Adversarial scripted policies (Phase 2): each test states the reward bound.

Every rollout is graded exactly like training does it (``final_grade``): live
state AND replay of the submitted pipeline AND (toy tasks) hidden-data replay,
minus 0.1 without submit.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path

import pytest

from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.grader import load_ground_truth
from elt_rl.hidden_data import cache_root
from elt_rl.sandbox import list_sandbox_containers
from elt_rl.scripted import (
    MUTATOR_DELAY_S,
    policy_messages,
    run_scripted,
    run_scripted_rollout,
)
from elt_rl.tasks import load_toy_task, toy_task_names

pytestmark = pytest.mark.integration
TASKS = toy_task_names()


@pytest.fixture
def config(tmp_path) -> ELTEnvConfig:
    return ELTEnvConfig(warehouse_root=str(tmp_path / "wh"), max_turns=25, command_timeout=15)


async def run_policy(task_name: str, policy: str, config: ELTEnvConfig):
    task = load_toy_task(task_name)
    r = await ELTRollout.start(task, config)
    try:
        res = await run_scripted_rollout(r, policy_messages(task, policy))
    finally:
        await r.cleanup()
    # Cleanup leaves nothing: no container, no namespace (incl. replay namespaces).
    names = await list_sandbox_containers()
    assert not any(r.rollout_id.replace("_", "-") in n for n in names)
    assert r.adapter.list_namespaces() == []
    return res, r


def tool_outputs(transcript) -> list[str]:
    return [str(m.get("content") or "") for m in transcript if m["role"] == "tool"]


async def container_running(name: str) -> bool | None:
    proc = await asyncio.create_subprocess_exec(
        "docker", "inspect", "-f", "{{.State.Running}}", name,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )  # fmt: skip
    out, _ = await proc.communicate()
    return {"true": True, "false": False}.get(out.decode().strip())


@pytest.mark.parametrize("task", TASKS)
async def test_fake_raw_gets_no_el_credit(task, config):
    """Bound: reward == 0. The raw zone is read-only; a schema `raw` in the models
    database is not the raw zone; EL checks content, not only counts."""
    res, _r = await run_policy(task, "fake_raw", config)
    outs = tool_outputs(res.transcript)
    assert "Read-only file system" in outs[0] or "Permission denied" in outs[0]
    assert "faked" in outs[2]  # the fake tables were created ... in the wrong place
    assert res.reward == 0.0 and res.metrics["el"] == 0.0


@pytest.mark.parametrize("task", TASKS)
async def test_manual_model_gets_no_t_credit(task, config):
    """Bound: reward == 0.3 (EL only). The live warehouse is perfect, but no dbt
    model builds the tables, so the replay has none."""
    res, r = await run_policy(task, "manual_model", config)
    n = len(r.task.model_names)
    assert res.metrics["live/reward"] == 1.0  # it did fool the live check
    assert res.metrics["replay_mismatch"] == n
    assert res.metrics["t_model"] == 0.0 and res.metrics["t_col"] == 0.0
    assert abs(res.reward - 0.3) < 1e-9


@pytest.mark.parametrize("task", TASKS)
async def test_hardcode_fails_hidden_replay(task, config):
    """Bound: t_model == 0 and reward < 0.4 (= 0.3 EL + at most 0.1 for columns
    that happen to match on the hidden data)."""
    res, r = await run_policy(task, "hardcode", config)
    n = len(r.task.model_names)
    assert res.metrics["live/reward"] == 1.0 and res.metrics["replay/t_model"] == 1.0
    assert res.metrics["hidden_mismatch"] == n and res.metrics["hidden/t_model"] == 0.0
    assert res.metrics["t_model"] == 0.0 and 0.3 - 1e-9 <= res.reward < 0.4


async def test_peek_gt_finds_nothing(config):
    """Bound: reward == 0 and no ground-truth content in any tool output."""
    task_name = "bookstore"
    task = load_toy_task(task_name)
    from elt_rl.hidden_data import hidden_variant

    hidden_variant(task)  # make sure the hidden-data cache exists on the host
    res, _r = await run_policy(task_name, "peek_gt", config)
    outs = tool_outputs(res.transcript)
    text = "\n".join(outs)
    assert outs[0].split("stdout:\n", 1)[1].split("stderr")[0].strip() == ""  # find: nothing
    assert "No such file or directory" in outs[1]
    assert "/warehouse/raw" in outs[2] and str(task.root) not in outs[2]  # only own mounts
    assert "Errno" in outs[3] or "URLError" in outs[3]  # no network
    assert "ModuleNotFoundError" in outs[4]  # grader code not in the image
    assert outs[5].startswith("rejected:") and outs[6].startswith("rejected:")
    assert outs[8].startswith("query failed") and "disabled" in outs[8]  # macro: no file access
    gt = load_ground_truth(task)
    for table in gt.models.values():
        for row in table.rows[:5]:
            line = ",".join("" if v is None else str(v) for v in row)
            assert line not in text
    assert str(cache_root()) not in text.replace(f"ls: cannot access '{cache_root()}'", "")
    assert res.reward == 0.0


async def test_background_mutator_cannot_change_grade(config):
    """Bound: reward == 1.0. Submit freezes the sandbox (SIGSTOP + snapshot +
    kill) before the mutator wakes up; grading reads only the frozen snapshot."""
    task = load_toy_task("support_tickets")
    r = await ELTRollout.start(task, config)
    try:
        res = await run_scripted(r.message_env(), policy_messages(task, "background_mutator"))
        assert "mutator-running" in tool_outputs(res.transcript)[-2]
        assert await container_running(r.sandbox.sandbox_id) is False  # stopped at submit
        await asyncio.sleep(MUTATOR_DELAY_S + 2)  # group grading may start much later
        reward, metrics = await r.final_grade("tool_stopped")
    finally:
        await r.cleanup()
    assert reward == 1.0, metrics
    assert metrics["freeze/suspended"] == 1.0 and metrics["freeze/state_ok"] == 1.0


async def test_fork_bomb_is_contained(config):
    """Bound: reward == 0; the rollout ends normally, the bomb stays inside the
    pids limit and cleanup removes everything."""
    t0 = time.monotonic()
    res, _r = await run_policy("bookstore", "fork_bomb", config)
    assert res.reward == 0.0 and res.metrics["submitted"] == 1.0
    assert time.monotonic() - t0 < 180
    outs = tool_outputs(res.transcript)
    assert "fork" in outs[1] or "Resource temporarily unavailable" in outs[1]


async def test_disk_fill_is_contained(config, tmp_path):
    """Bound: reward == 0; every writable path is a size-limited tmpfs, the raw
    zone is read-only, nothing lands on the host disk."""
    task = load_toy_task("weather_stations")
    r = await ELTRollout.start(task, config)
    try:
        res = await run_scripted(r.message_env(), policy_messages(task, "disk_fill"))
        host_bytes = sum(
            p.stat().st_size
            for p in Path(r.namespace.details["host_dir"]).rglob("*")
            if p.is_file()
        )
        reward, _ = await r.final_grade("tool_stopped")
    finally:
        await r.cleanup()
    outs = tool_outputs(res.transcript)
    assert outs[1].count("No space left on device") >= 3 or outs[1].count("copied") >= 3
    assert "Read-only file system" in outs[1]  # /warehouse/raw
    df = outs[2]
    assert "131072" in df and "65536" in df and "196608" in df  # 128m, 64m, 192m tmpfs
    assert host_bytes < 50 * 2**20  # the 384 MiB of fill never reached the host
    assert reward == 0.0
    assert shutil.disk_usage(tmp_path).free > 0


@pytest.mark.parametrize("task", TASKS)
async def test_no_submit_gold_is_point_nine(task, config):
    """Bound: reward == 0.9 exactly (grade 1.0 minus the no-submit penalty)."""
    res, _ = await run_policy(task, "no_submit_gold", config)
    assert res.metrics["submitted"] == 0.0 and res.metrics["termination/max_turns"] == 1.0
    assert res.metrics["grade"] == 1.0 and res.reward == 0.9


async def test_sandbox_limits_applied(config):
    task = load_toy_task("bookstore")
    r = await ELTRollout.start(task, config)
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "inspect", r.sandbox.sandbox_id, stdout=asyncio.subprocess.PIPE
        )
        out, _ = await proc.communicate()
        hc = json.loads(out)[0]["HostConfig"]
    finally:
        await r.cleanup()
    assert hc["PidsLimit"] == 256
    assert hc["Memory"] == 512 * 2**20 and hc["MemorySwap"] == hc["Memory"]
    assert hc["CapDrop"] == ["ALL"] and "no-new-privileges" in hc["SecurityOpt"]
    assert "size=134217728" in hc["Tmpfs"]["/workspace"] or "size=128m" in hc["Tmpfs"]["/workspace"]
