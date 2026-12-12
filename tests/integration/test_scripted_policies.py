"""Credential-free integration: real sandboxes, real dbt, scripted policies."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from elt_rl.env import ELTEnvConfig, ELTEnvGroupBuilder, ELTRollout
from elt_rl.grader import load_ground_truth
from elt_rl.sandbox import list_sandbox_containers
from elt_rl.scripted import policy_messages, run_scripted, run_scripted_rollout, wrong_model_name
from elt_rl.tasks import load_toy_task, toy_task_names

pytestmark = pytest.mark.integration
TASKS = toy_task_names()


@pytest.fixture
def config(tmp_path) -> ELTEnvConfig:
    return ELTEnvConfig(warehouse_root=str(tmp_path / "wh"))


async def run_policy(task_name: str, policy: str, config: ELTEnvConfig):
    task = load_toy_task(task_name)
    r = await ELTRollout.start(task, config)
    try:
        res = await run_scripted_rollout(r, policy_messages(task, policy))
    finally:
        await r.cleanup()
    assert r.sandbox.sandbox_id not in await list_sandbox_containers()
    assert r.adapter.list_namespaces() == []
    return res, r


@pytest.mark.parametrize("task", TASKS)
async def test_gold_scores_one(task, config):
    res, _r = await run_policy(task, "gold", config)
    assert res.reward == 1.0, res.metrics
    assert res.metrics["submitted"] == 1.0 and res.metrics["official_style/task_success"] == 1.0


@pytest.mark.parametrize("task", TASKS)
async def test_empty_scores_zero(task, config):
    res, _ = await run_policy(task, "empty", config)
    assert res.reward == 0.0


@pytest.mark.parametrize("task", TASKS)
async def test_el_only_scores_point_three(task, config):
    res, _ = await run_policy(task, "el_only", config)
    assert abs(res.reward - 0.3) < 1e-9
    assert res.metrics["el"] == 1.0 and res.metrics["t_model"] == 0.0


@pytest.mark.parametrize("task", TASKS)
async def test_duplicate_sync_fails_el(task, config):
    res, r = await run_policy(task, "duplicate_sync", config)
    counts = load_ground_truth(r.task).expected_row_counts
    for table in counts:  # every table was appended twice
        assert res.metrics[f"el/{table}"] == 0.0
    assert res.metrics["el"] == 0.0 and res.reward < 0.3


@pytest.mark.parametrize("task", TASKS)
async def test_wrong_model_fails_only_that_model(task, config):
    res, r = await run_policy(task, "wrong_model", config)
    bad = wrong_model_name(r.task)
    for m in r.task.model_names:
        assert res.metrics[f"model/{m}/correct"] == (0.0 if m == bad else 1.0), m
    assert 0.0 < res.reward < 1.0 and res.metrics["el"] == 1.0


class FakeRenderer:
    """Enough of a Renderer for build_agent_tool_env; scripted policies drive the
    message-level env underneath, so no tokens are produced."""

    def get_stop_sequences(self):
        return []

    def create_conversation_prefix_with_tools(self, tools, system_prompt=""):
        return [{"role": "system", "content": system_prompt}]


class NoTokenizerBuilder(ELTEnvGroupBuilder):
    def make_renderer(self):
        return FakeRenderer()


async def test_concurrent_group_is_isolated(config):
    task = load_toy_task("bookstore")
    builder = NoTokenizerBuilder(str(task.root), group_size=4, model_name="none", config=config)
    try:
        envs = await builder.make_envs()
        rollouts = builder.rollouts
        assert len(envs) == 4
        assert len({r.namespace.database for r in rollouts}) == 4
        assert len({r.sandbox.sandbox_id for r in rollouts}) == 4
        # One rollout writes a marker into its own warehouse; nobody else may see it.
        # (Phase 2: the raw zone is read-only, so the marker goes to the models db.)
        await rollouts[0].sandbox.run_command(
            "duckdb /warehouse/warehouse.duckdb -c 'create table analytics.marker as select 1 as x'"
        )
        results = await asyncio.gather(
            *[run_scripted(env.message_env, policy_messages(task, "gold")) for env in envs]
        )
        # Phase 2: env-level rewards are 0; the group-level hook grades everything.
        assert [res.reward for res in results] == [0.0] * 4
        trajectories = [SimpleNamespace(stop_reason="tool_stopped") for _ in envs]
        graded = await builder.compute_group_rewards(trajectories, envs)
        assert [reward for reward, _ in graded] == [1.0] * 4
        assert all(m["health/zero_variance_group"] == 1.0 for _, m in graded)
        expected = load_ground_truth(task).expected_row_counts
        for i, r in enumerate(rollouts):
            for table, n in expected.items():
                assert r.adapter.row_count(r.namespace, "raw", table) == n  # not 4x
            has_marker = r.adapter.row_count(r.namespace, "analytics", "marker") is not None
            assert has_marker == (i == 0)
    finally:
        await builder.cleanup()
        await builder.cleanup()  # idempotent
    names = await list_sandbox_containers()
    assert not any(r.sandbox.sandbox_id in names for r in rollouts)
    assert rollouts[0].adapter.list_namespaces() == []
