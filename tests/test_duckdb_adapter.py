from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from elt_rl.destinations import DuckDBAdapter, SnowflakeAdapter
from elt_rl.destinations.base import check_rollout_id


def test_namespace_lifecycle(adapter: DuckDBAdapter):
    ns = adapter.create_namespace("r1")
    assert Path(ns.database).is_file()
    assert adapter.list_namespaces() == ["r1"]
    assert adapter.list_tables(ns, "raw") == [] and adapter.list_tables(ns, "analytics") == []
    with pytest.raises(FileExistsError):
        adapter.create_namespace("r1")
    adapter.drop_namespace(ns)
    adapter.drop_namespace(ns)  # idempotent
    assert adapter.list_namespaces() == []


def test_namespaces_are_isolated(adapter: DuckDBAdapter):
    a, b = adapter.create_namespace("ra"), adapter.create_namespace("rb")
    con = adapter.connect_for_load(a)
    con.execute("CREATE TABLE raw.Orders AS SELECT range AS id FROM range(5)")
    con.close()
    assert adapter.row_count(a, "raw", "orders") == 5  # case-insensitive lookup
    assert adapter.row_count(b, "raw", "orders") is None
    assert a.database != b.database
    assert adapter.sandbox_mounts(a)[0].host_path != adapter.sandbox_mounts(b)[0].host_path


def test_fetch_table_and_missing(adapter: DuckDBAdapter):
    ns = adapter.create_namespace("r2")
    con = adapter.connect_for_load(ns)
    con.execute("CREATE TABLE analytics.m AS SELECT 1 AS a, 'x' AS b, NULL::INT AS c")
    con.close()
    t = adapter.fetch_table(ns, "analytics", "M")
    assert t.columns == ["a", "b", "c"] and t.rows == [(1, "x", None)]
    assert adapter.fetch_table(ns, "analytics", "nope") is None


def test_missing_file_is_not_recreated(adapter: DuckDBAdapter):
    ns = adapter.create_namespace("r3")
    Path(ns.database).unlink()
    with pytest.raises(FileNotFoundError):
        adapter.row_count(ns, "analytics", "x")
    assert not Path(ns.database).exists()
    # Phase 2: the raw zone is a separate file the agent cannot delete.
    assert adapter.row_count(ns, "raw", "x") is None


def test_dbt_profile_and_config(adapter: DuckDBAdapter):
    ns = adapter.create_namespace("r4")
    prof = adapter.dbt_profile_for(ns)["elt"]["outputs"]["dev"]
    assert prof["type"] == "duckdb" and prof["path"] == "/warehouse/warehouse.duckdb"
    assert prof["schema"] == "analytics"
    cfg = adapter.render_task_config({"flat_files": [], "duckdb": {"config": {}}}, ns)
    assert cfg["duckdb"]["config"]["raw_schema"] == "raw"
    yaml.safe_dump(cfg)


def test_rollout_id_validation(adapter: DuckDBAdapter):
    for bad in ["../x", "A", "x y", "", "a" * 64]:
        with pytest.raises(ValueError):
            check_rollout_id(bad)
        with pytest.raises(ValueError):
            adapter.create_namespace(bad)


def test_snowflake_needs_its_config(tmp_path):
    # Phase 4A replaced the stub: without config/snowflake.yaml it explains what is missing.
    from elt_rl.destinations.snowflake_adapter import SnowflakeConfigError, SnowflakeSettings

    with pytest.raises(SnowflakeConfigError, match="not found"):
        SnowflakeAdapter(SnowflakeSettings.load(tmp_path / "snowflake.yaml"))
