"""Hidden-data variants (H3): deterministic, same schema, really different."""

from __future__ import annotations

import duckdb
import pytest

from elt_rl import grader, hidden_data
from elt_rl.el_backends.local_loader import source_reader
from elt_rl.tasks import load_toy_task, toy_task_names


def describe(task, table) -> list[tuple[str, str]]:
    reader, path = source_reader(task, table)
    con = duckdb.connect()
    try:
        return [
            (r[0], r[1]) for r in con.execute(f"DESCRIBE SELECT * FROM {reader}", [path]).fetchall()
        ]
    finally:
        con.close()


@pytest.mark.parametrize("name", toy_task_names())
def test_variant_keeps_schema_and_changes_data(name, tmp_path):
    task = load_toy_task(name)
    v = hidden_data.hidden_variant(task, tmp_path)
    assert v.task.source_data_dir != task.source_data_dir
    for t in task.source_tables:
        assert describe(v.task, t) == describe(task, t), t.name  # same columns and types
        orig = task.source_file(t).read_text().splitlines()
        new = v.task.source_file(t).read_text().splitlines()
        assert orig[0] == new[0] or t.format != "csv"  # same header
        assert set(orig) != set(new)
    # Rows were both removed and added somewhere.
    visible = grader.load_ground_truth(task).expected_row_counts
    assert v.ground_truth.expected_row_counts.keys() == visible.keys()
    # Every model's hidden answer differs from the visible one (else hardcoding passes).
    vis = grader.load_ground_truth(task)
    for m, table in v.ground_truth.models.items():
        assert table.rows, m
        assert not grader.compare_model(m, vis.models[m], table).correct, m


@pytest.mark.parametrize("name", toy_task_names())
def test_rows_added_and_removed(name, tmp_path):
    task = load_toy_task(name)
    v = hidden_data.hidden_variant(task, tmp_path)
    for t in task.source_tables:
        orig = hidden_data._read_table(task.source_file(t), t.name, t.format or "csv")
        new = hidden_data._read_table(v.task.source_file(t), t.name, t.format or "csv")
        key = hidden_data._key_column(orig)
        if key is None:
            continue
        old_keys = {str(r[key]) for r in orig.rows}
        new_keys = {str(r[key]) for r in new.rows}
        assert old_keys - new_keys and new_keys - old_keys, t.name


def test_deterministic_and_cached(tmp_path):
    task = load_toy_task("bookstore")
    a = hidden_data.hidden_variant(task, tmp_path / "a")
    b = hidden_data.hidden_variant(task, tmp_path / "b")
    assert a.seed == b.seed
    for t in task.source_tables:
        assert a.task.source_file(t).read_bytes() == b.task.source_file(t).read_bytes()
    done = a.path / "DONE"
    mtime = done.stat().st_mtime_ns
    again = hidden_data.hidden_variant(task, tmp_path / "a")
    assert again.path == a.path and done.stat().st_mtime_ns == mtime  # served from cache


@pytest.mark.parametrize("name", toy_task_names())
def test_host_gold_run_reproduces_visible_ground_truth(name):
    """The host-side gold runner (used for hidden ground truth) agrees with the
    ground truth built by real dbt in the sandbox (scripts/build_ground_truth.py)."""
    task = load_toy_task(name)
    models, counts = hidden_data.run_gold_host(task)
    gt = grader.load_ground_truth(task)
    assert counts == gt.expected_row_counts
    for m, table in models.items():
        assert grader.compare_model(m, gt.models[m], table).correct, m


def test_model_order_follows_refs():
    models = {"c": "{{ ref('b') }}", "b": "{{ ref('a') }}", "a": "select 1"}
    assert hidden_data.model_order(models) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        hidden_data.model_order({"x": "{{ ref('y') }}", "y": "{{ ref('x') }}"})


def test_official_style_task_has_no_hidden_variant(tmp_path):
    from dataclasses import replace

    task = replace(load_toy_task("bookstore"), private_dir=None)
    assert not hidden_data.has_gold(task)
    with pytest.raises(ValueError):
        hidden_data.hidden_variant(task, tmp_path)
