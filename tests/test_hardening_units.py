"""Phase 2 hardening pieces that need no Docker: raw-zone content checks, dbt
manifest parsing, artifact selection, combine(), tar safety, network policy,
termination / no-submit penalty, health metrics."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from elt_rl import grader
from elt_rl.destinations.base import Mount
from elt_rl.el_backends import LocalLoaderBackend
from elt_rl.env import (
    ELTEnvConfig,
    ELTEnvGroupBuilder,
    ELTRollout,
    dbt_built_models,
    find_dbt_project,
    submitted_artifacts,
)
from elt_rl.health import batch_health_metrics, group_health_metrics
from elt_rl.sandbox.local_docker import (
    LocalDockerSandbox,
    NetworkPolicy,
    read_tar_members,
)
from elt_rl.tasks import load_toy_task
from tests.test_grader import build

GOLD_EL = "streams:\n" + "".join(
    f"  - source: {t}\n    sync_mode: overwrite\n" for t in ("books", "customers", "orders")
)


# --- H1: raw zone ----------------------------------------------------------------


def test_el_checks_content_not_only_counts(adapter):
    task = load_toy_task("bookstore")
    backend = LocalLoaderBackend(adapter)
    expected = backend.expected_fingerprints(task)
    ns = build(adapter, task, "c1")
    r = grader.grade(adapter, ns, task, el_expected=expected)
    assert r.metrics["el"] == 1.0 and r.metrics["el_content_checked_frac"] == 1.0
    # Same row count, different content: a count-only check would pass.
    con = adapter.connect_for_load(ns)
    con.execute("UPDATE raw.main.books SET price = price + 1 WHERE book_id = 1")
    con.close()
    assert adapter.row_count(ns, "raw", "books") == 8
    r = grader.grade(adapter, ns, task, el_expected=expected)
    assert r.el_tables["books"] is False and r.el_tables["orders"] is True
    assert grader.grade(adapter, ns, task).el_tables["books"] is True  # counts only


def test_fingerprint_is_order_insensitive_and_counts_duplicates(adapter):
    ns = adapter.create_namespace("fp")
    con = adapter.connect_for_load(ns)
    con.execute("CREATE TABLE raw.main.a AS SELECT range AS x FROM range(5)")
    con.execute("CREATE TABLE raw.main.b AS SELECT range AS x FROM range(5) ORDER BY x DESC")
    con.execute("CREATE TABLE raw.main.c AS SELECT x FROM (VALUES (0), (1)) t(x)")
    con.execute("CREATE TABLE raw.main.d AS SELECT x FROM (VALUES (0), (1), (1), (1)) t(x)")
    con.close()
    assert adapter.table_fingerprint(ns, "raw", "a") == adapter.table_fingerprint(ns, "raw", "b")
    # An XOR of row hashes would cancel the extra pair of 1s; the sum does not.
    fc = adapter.table_fingerprint(ns, "raw", "c")
    fd = adapter.table_fingerprint(ns, "raw", "d")
    assert fc.content_hash != fd.content_hash and fc.columns == fd.columns
    assert adapter.table_fingerprint(ns, "raw", "missing") is None


def test_raw_zone_is_replaced_atomically_and_read_only(adapter):
    task = load_toy_task("bookstore")
    ns = adapter.create_namespace("ro")
    raw = Path(ns.details["raw_database"])
    before = raw.stat().st_ino
    LocalLoaderBackend(adapter).sync(task, ns, GOLD_EL)
    assert raw.stat().st_ino != before  # new file swapped in
    assert oct(raw.stat().st_mode & 0o777) == "0o444"
    assert not list(raw.parent.glob(".*.tmp"))
    m = adapter.sandbox_mounts(ns)
    assert len(m) == 1 and m[0].read_only and m[0].container_path == "/warehouse/raw"


def test_models_schema_raw_is_not_the_raw_zone(adapter):
    """A schema named `raw` in the models database (fake_raw) never counts."""
    task = load_toy_task("bookstore")
    ns = adapter.create_namespace("fake")
    con = adapter.connect_for_load(ns)
    con.execute("CREATE SCHEMA warehouse.raw")
    con.execute("CREATE TABLE warehouse.raw.books AS SELECT range AS id FROM range(8)")
    con.close()
    assert adapter.row_count(ns, "raw", "books") is None
    assert grader.grade(adapter, ns, task).metrics["el"] == 0.0


def test_store_sandbox_state_replaces_snapshot(adapter):
    ns = adapter.create_namespace("snap")
    original = Path(ns.database).read_bytes()
    adapter.store_sandbox_state(ns, {"warehouse.duckdb": original, "warehouse.duckdb.wal": b""})
    assert Path(ns.database + ".wal").exists()
    adapter.store_sandbox_state(ns, {"warehouse.duckdb": original})
    assert not Path(ns.database + ".wal").exists()
    adapter.store_sandbox_state(ns, {})
    with pytest.raises(FileNotFoundError):
        adapter.fetch_table(ns, "analytics", "x")


def test_sql_query_sees_raw_and_models(adapter):
    task = load_toy_task("bookstore")
    ns = build(adapter, task, "sq")
    res = adapter.run_readonly_sql(ns, "select count(*) from raw.orders")
    assert res.rows == [(26,)]
    res = adapter.run_readonly_sql(ns, "select count(*) from analytics.genre_sales")
    assert res.rows[0][0] > 0
    res = adapter.run_readonly_sql(ns, "select count(*) from raw.main.books")
    assert res.rows == [(8,)]


# --- H2: replay ingredients -----------------------------------------------------


def test_find_dbt_project_and_artifacts():
    files = {
        "elt/el_config.yaml": b"x",
        "elt/dbt/dbt_project.yml": b"p",
        "elt/dbt/models/a.sql": b"select 1",
        "elt/other/dbt_project.yml": b"deeper? no, same depth",
        "elt/answers.csv": b"hardcoded",
        "elt/dbt/sub/dbt_project.yml": b"nested",
    }
    assert find_dbt_project(list(files)) == "elt/dbt"
    arts = submitted_artifacts(files, "elt/el_config.yaml")
    assert "elt/answers.csv" not in arts and "elt/other/dbt_project.yml" not in arts
    assert set(arts) >= {"elt/el_config.yaml", "elt/dbt/dbt_project.yml", "elt/dbt/models/a.sql"}
    assert find_dbt_project(["dbt/dbt_project.yml"]) is None  # outside elt/
    assert find_dbt_project(["elt/dbt_project.yml"]) == "elt"


def test_dbt_built_models_from_manifest():
    manifest = {
        "nodes": {
            "model.elt.a": {"schema": "analytics", "alias": "a", "name": "a"},
            "model.elt.b": {"schema": "analytics", "alias": "B_table", "name": "b"},
            "model.elt.c": {"schema": "analytics_x", "alias": "c", "name": "c"},
            "model.elt.d": {"schema": "analytics", "alias": "d", "name": "d"},
            "seed.elt.s": {"schema": "analytics", "alias": "s", "name": "s"},
        }
    }
    results = {
        "results": [
            {"unique_id": "model.elt.a", "status": "success"},
            {"unique_id": "model.elt.b", "status": "success"},
            {"unique_id": "model.elt.c", "status": "success"},  # wrong schema
            {"unique_id": "model.elt.d", "status": "error"},
            {"unique_id": "seed.elt.s", "status": "success"},  # not a model
        ]
    }
    built = dbt_built_models(
        json.dumps(results).encode(), json.dumps(manifest).encode(), "analytics"
    )
    assert built == {"a", "b_table"}
    assert dbt_built_models(None, None, "analytics") == set()
    assert dbt_built_models(b"not json", b"{}", "analytics") == set()


def test_grade_credits_only_dbt_built_models(adapter):
    task = load_toy_task("bookstore")
    ns = build(adapter, task, "dbt")
    r = grader.grade(adapter, ns, task, produced_models={"order_lines"})
    assert r.models["order_lines"].correct
    assert not r.models["genre_sales"].correct and not r.models["genre_sales"].exists
    assert r.metrics["models_not_built_by_dbt"] == 2.0


def test_combine_requires_every_grading_to_agree(adapter):
    task = load_toy_task("bookstore")
    good = grader.grade(adapter, build(adapter, task, "cg"), task)
    bad = grader.grade(
        adapter,
        build(adapter, task, "cb", mutate=("genre_sales", lambda s: s.replace("2)", "1)"))),
        task,
    )
    assert good.reward == 1.0 and bad.models["genre_sales"].correct is False
    both = grader.combine(good, {"replay": good, "hidden": bad})
    assert both.models["genre_sales"].correct is False and both.models["order_lines"].correct
    assert both.metrics["hidden_mismatch"] == 1.0 and both.metrics["replay_mismatch"] == 0.0
    assert both.reward == bad.reward
    assert grader.combine(good, {}).reward == 1.0


# --- H4/H5: sandbox config ------------------------------------------------------


def _tar(entries: list[tarfile.TarInfo], data: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for info in entries:
            payload = data.get(info.name, b"")
            info.size = len(payload) if info.isreg() else 0
            t.addfile(info, io.BytesIO(payload) if info.isreg() else None)
    return buf.getvalue()


def test_read_tar_members_ignores_unsafe_entries():
    ok = tarfile.TarInfo("elt/el_config.yaml")
    abs_ = tarfile.TarInfo("/etc/passwd")
    up = tarfile.TarInfo("../escape")
    link = tarfile.TarInfo("warehouse.duckdb")
    link.type, link.linkname = tarfile.SYMTYPE, "/warehouse/raw/raw.duckdb"
    data = _tar(
        [ok, abs_, up, link],
        {"elt/el_config.yaml": b"streams: []", "/etc/passwd": b"x", "../escape": b"y"},
    )
    assert read_tar_members(data) == {"elt/el_config.yaml": b"streams: []"}
    assert read_tar_members(b"garbage") == {} and read_tar_members(None) == {}


def test_network_policy_hook():
    assert NetworkPolicy().docker_args() == ["--network", "none"]
    with pytest.raises(ValueError):
        NetworkPolicy(mode="none", allow_hosts=("x.snowflakecomputing.com",)).docker_args()
    with pytest.raises(ValueError, match="never allowed"):
        NetworkPolicy(mode="allowlist", allow_hosts=("huggingface.co",)).docker_args()
    # Phase 4: the allowlist is enforced by a per-sandbox gateway (internal network +
    # proxy), started by LocalDockerSandbox.create, not by static docker args.
    with pytest.raises(RuntimeError, match="EgressGateway"):
        NetworkPolicy(mode="allowlist", allow_hosts=("x.snowflakecomputing.com",)).docker_args()
    spec = NetworkPolicy(mode="allowlist", allow_hosts=("x.snowflakecomputing.com",)).egress_spec()
    assert spec.allow == ("x.snowflakecomputing.com:443",)
    assert "huggingface.co" in spec.proxy_env()["DENY"]
    cfg = ELTEnvConfig(network_mode="allowlist", egress_allowlist=("x.snowflakecomputing.com",))
    assert cfg.network_policy().allow_hosts == ("x.snowflakecomputing.com",)


def test_writable_host_mount_is_refused(tmp_path):
    with pytest.raises(ValueError, match="writable host mount"):
        asyncio.run(
            LocalDockerSandbox.create("x1", mounts=[Mount(tmp_path, "/data", read_only=False)])
        )


# --- D1: termination and penalty ------------------------------------------------


class FrozenSandbox:
    """Enough of LocalDockerSandbox for final_grade without Docker: the host copy
    of the models database plays the sandbox's /warehouse."""

    sandbox_id = "fake"

    def __init__(self, ns):
        self.ns = ns
        self.calls: list[str] = []
        self.infra_failures: list[str] = []
        self.last_export_error: str | None = None

    async def classify_failure(self):
        self.calls.append("classify")
        return "healthy"

    async def suspend(self):
        self.calls.append("suspend")
        return True

    async def export_tar(self, paths, cwd, exclude=None, max_bytes=None, timeout=120):
        self.calls.append(f"export:{cwd}")
        if cwd != "/warehouse":
            return _tar([], {})
        db = Path(self.ns.database)
        info = tarfile.TarInfo("warehouse.duckdb")
        return _tar([info], {"warehouse.duckdb": db.read_bytes()})

    async def stop(self):
        self.calls.append("stop")

    async def cleanup(self):
        self.calls.append("cleanup")


def make_rollout(adapter, rid, submitted):
    task = load_toy_task("bookstore")
    ns = build(adapter, task, rid)
    cfg = ELTEnvConfig(replay=False, hidden_replay=False)
    r = ELTRollout(task, cfg, adapter, LocalLoaderBackend(adapter), ns, FrozenSandbox(ns))
    r.tools.stats.submitted = submitted
    return r


@pytest.mark.parametrize(
    "submitted, stop, expected",
    [(True, "tool_stopped", 1.0), (False, "max_turns", 0.9), (False, "parse_error", 0.9)],
)
def test_final_grade_penalizes_missing_submit(adapter, submitted, stop, expected):
    r = make_rollout(adapter, f"p_{stop}", submitted)
    reward, metrics = asyncio.run(r.final_grade(stop))
    assert reward == expected and metrics["grade"] == 1.0
    assert metrics[f"termination/{stop}"] == 1.0
    assert metrics["penalty/no_submit"] == (0.0 if submitted else 0.1)
    # Frozen before grading: suspend -> export -> stop, exactly once.
    assert r.sandbox.calls[0] == "suspend" and r.sandbox.calls.index("stop") > 1
    asyncio.run(r.freeze())
    assert r.sandbox.calls.count("stop") == 1


def test_group_rewards_grade_every_trajectory(adapter):
    builder = ELTEnvGroupBuilder("/x/bookstore", 2, "m", config=ELTEnvConfig())
    a = make_rollout(adapter, "ga", submitted=True)
    b = make_rollout(adapter, "gb", submitted=False)
    envs = [object(), object()]
    builder._rollouts = [a, b]
    builder._env_rollout = {id(envs[0]): a, id(envs[1]): b}
    trajs = [SimpleNamespace(stop_reason="tool_stopped"), SimpleNamespace(stop_reason=None)]
    out = asyncio.run(builder.compute_group_rewards(trajs, envs))
    assert [r for r, _ in out] == [1.0, 0.9]
    assert all(m["health/zero_variance_group"] == 0.0 for _, m in out)
    policy = builder.termination_policy()
    assert policy.zero_reward_on_limit is False and policy.grader_timeout_seconds == 900.0


def test_env_level_rewards_are_zero():
    cfg = ELTEnvConfig()
    assert cfg.failed_parse_reward == 0.0 and cfg.context_overflow_reward == 0.0
    pe = cfg.rollout_config().parse_errors
    assert pe.penalty_per_error == 0.0 and pe.terminal_reward == 0.0


# --- H6: health -----------------------------------------------------------------


def test_group_health_metrics():
    assert group_health_metrics([0.3, 0.3, 0.3])["health/zero_variance_group"] == 1.0
    m = group_health_metrics([0.0, 1.0])
    assert m["health/zero_variance_group"] == 0.0 and m["health/group_reward_spread"] == 1.0


def test_batch_health_metrics():
    def group(rewards, stops, mismatch):
        return SimpleNamespace(
            get_total_rewards=lambda: rewards,
            trajectories_G=[SimpleNamespace(stop_reason=s) for s in stops],
            metrics_G=[{"replay_mismatch": x} for x in mismatch],
        )

    m = batch_health_metrics(
        [
            group([1.0, 1.0], ["tool_stopped", "tool_stopped"], [0, 0]),
            group([0.3, 0.9], ["tool_stopped", "max_turns"], [2, 0]),
        ]
    )
    assert m["health/frac_zero_variance_groups"] == 0.5
    assert m["health/reward_max"] == 1.0 and m["health/reward_mean"] == pytest.approx(0.8)
    assert m["health/termination/tool_stopped"] == 3.0 and m["health/termination/max_turns"] == 1.0
    assert m["health/replay_mismatch_count"] == 2.0
