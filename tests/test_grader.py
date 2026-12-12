"""End-to-end grader on host-built warehouses (no Docker): gold SQL run on the host."""

from __future__ import annotations

import re

import pytest

from elt_rl.el_backends import LocalLoaderBackend
from elt_rl.grader import RewardWeights, grade
from elt_rl.tasks import load_toy_task, toy_task_names


def build(adapter, task, rid, models=True, mutate=None):
    ns = adapter.create_namespace(rid)
    LocalLoaderBackend(adapter).sync(
        task, ns, (task.private_dir / "gold" / "el_config.yaml").read_text()
    )
    if models:
        con = adapter.connect_for_load(ns)
        order = [
            "order_lines",
            "genre_sales",
            "customer_summary",
            "daily_readings",
            "station_stats",
            "ticket_facts",
            "agent_performance",
            "team_summary",
            "completed_sales",
        ]
        for m in [m for m in order if m in task.model_names]:
            sql = (task.private_dir / "gold" / "models" / f"{m}.sql").read_text()
            sql = re.sub(r"\{\{\s*ref\('(\w+)'\)\s*\}\}", r"analytics.\1", sql)
            if mutate and m == mutate[0]:
                sql = mutate[1](sql)
            con.execute(f"CREATE TABLE analytics.{m} AS {sql}")
        con.close()
    return ns


@pytest.mark.parametrize("name", toy_task_names())
def test_gold_scores_one(adapter, name):
    task = load_toy_task(name)
    r = grade(adapter, build(adapter, task, f"g_{name}"), task)
    assert r.reward == pytest.approx(1.0) and r.metrics["official_style/task_success"] == 1.0


def test_empty_and_el_only(adapter):
    task = load_toy_task("bookstore")
    assert grade(adapter, adapter.create_namespace("e"), task).reward == 0.0
    r = grade(adapter, build(adapter, task, "el", models=False), task)
    assert abs(r.reward - 0.3) < 1e-9 and r.metrics["el"] == 1.0


def test_weights_configurable(adapter):
    task = load_toy_task("bookstore")
    ns = build(adapter, task, "w", models=False)
    assert grade(adapter, ns, task, weights=RewardWeights(el=1.0, model=0.0, col=0.0)).reward == 1.0


def test_extra_row_fails_model(adapter):
    task = load_toy_task("weather_stations")
    ns = build(
        adapter, task, "xr",
        mutate=("station_stats", lambda s: f"{s} union all select * from ({s}) limit 1"),
    )  # fmt: skip
    r = grade(adapter, ns, task)
    assert r.models["station_stats"].correct is False
    assert r.models["daily_readings"].correct is True
    assert 0 < r.reward < 1


def test_agent_deleting_warehouse_keeps_only_el(adapter, tmp_path):
    from pathlib import Path

    task = load_toy_task("bookstore")
    ns = build(adapter, task, "del")
    Path(ns.database).unlink()
    r = grade(adapter, ns, task)
    # Phase 2: deleting the models database loses every model, but the raw zone is
    # a separate read-only file, so the EL credit stays (was 0.0 in Phase 1).
    assert abs(r.reward - 0.3) < 1e-9 and r.metrics["warehouse_missing"] == 1.0
