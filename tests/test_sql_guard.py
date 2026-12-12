"""sql_query must reject writes, DDL, file access and other namespaces."""

from __future__ import annotations

import pytest

from elt_rl.destinations import DuckDBAdapter, ReadOnlyViolation


@pytest.fixture
def two_namespaces(adapter: DuckDBAdapter):
    a, b = adapter.create_namespace("qa"), adapter.create_namespace("qb")
    for ns, n in ((a, 3), (b, 7)):
        con = adapter.connect_for_load(ns)
        con.execute(f"CREATE TABLE raw.t AS SELECT range AS id FROM range({n})")
        con.execute("CREATE TABLE analytics.m AS SELECT 1 AS x")
        con.close()
    return a, b


def test_allowed_queries(adapter, two_namespaces):
    a, _ = two_namespaces
    assert adapter.run_readonly_sql(a, "select count(*) from raw.t").rows == [(3,)]
    assert adapter.run_readonly_sql(
        a, "with c as (select * from raw.t) select max(id) from c"
    ).rows == [(2,)]
    assert adapter.run_readonly_sql(a, "describe raw.t").rows
    assert adapter.run_readonly_sql(a, "select * from warehouse.analytics.m").rows == [(1,)]
    assert adapter.run_readonly_sql(
        a, "select table_name from information_schema.tables order by 1"
    ).rows == [("m",), ("t",)]


def test_row_limit(adapter, two_namespaces):
    _, b = two_namespaces
    res = adapter.run_readonly_sql(b, "select * from raw.t", max_rows=5)
    assert len(res.rows) == 5 and res.truncated


@pytest.mark.parametrize(
    "sql",
    [
        "insert into raw.t values (99)",
        "update raw.t set id = 0",
        "delete from raw.t",
        "create table raw.z as select 1",
        "create view analytics.v as select 1",
        "drop table raw.t",
        "alter table raw.t add column y int",
        "truncate raw.t",
        "copy raw.t to '/tmp/out.csv'",
        "attach '/tmp/other.duckdb' as o",
        "install httpfs",
        "load httpfs",
        "pragma database_list",
        "set threads = 1",
        "select 1; drop table raw.t",
        "checkpoint",
        "select * from read_csv('/etc/hosts')",
        "select * from read_csv_auto('/etc/hosts')",
        "select * from '/etc/hosts'",
        "select * from 'data.csv'",
        "select * from glob('/*')",
        "select getenv('HOME')",
    ],
)
def test_rejected(adapter, two_namespaces, sql):
    a, _ = two_namespaces
    with pytest.raises(ReadOnlyViolation):
        adapter.run_readonly_sql(a, sql)
    assert adapter.row_count(a, "raw", "t") == 3


def test_other_namespaces_rejected(adapter, two_namespaces):
    a, b = two_namespaces
    for sql in [
        "select * from qb.raw.t",
        "select * from other_schema.t",
        f"select * from '{b.database}'",
        f"select * from read_parquet('{b.database}')",
    ]:
        with pytest.raises(ReadOnlyViolation):
            adapter.run_readonly_sql(a, sql)


def test_runtime_layer_blocks_file_access_even_if_guard_missed(adapter, two_namespaces):
    # Defense in depth: the connection itself is read-only without external access.
    import duckdb

    a, b = two_namespaces
    con = adapter._connect_ro(a)
    try:
        with pytest.raises(duckdb.Error):
            con.execute(f"attach '{b.database}' as other")
        with pytest.raises(duckdb.Error):
            con.execute("create table raw.z as select 1")
    finally:
        con.close()
