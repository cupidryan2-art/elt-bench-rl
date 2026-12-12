"""Independent checks of the toy ground truth, computed in pure Python from the
source files (not through the gold SQL that produced it)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict

import pytest

from elt_rl.grader import load_ground_truth
from elt_rl.tasks import load_toy_task, toy_task_names


def read_source(task, name):
    path = task.root / "source_data"
    for ext in ("csv", "jsonl"):
        p = path / f"{name}.{ext}"
        if p.exists():
            if ext == "csv":
                return list(csv.DictReader(p.open()))
            return [json.loads(line) for line in p.open()]
    raise FileNotFoundError(name)


@pytest.mark.parametrize("name", toy_task_names())
def test_expected_row_counts_match_files(name):
    task = load_toy_task(name)
    gt = load_ground_truth(task)
    assert gt.expected_row_counts == {
        s.name: len(read_source(task, s.name)) for s in task.source_tables
    }
    assert set(gt.models) == set(task.model_names)


def test_bookstore_genre_sales_by_hand():
    task = load_toy_task("bookstore")
    books = {int(b["book_id"]): b for b in read_source(task, "books")}
    rev, qty = defaultdict(float), defaultdict(int)
    for o in read_source(task, "orders"):
        b = books[o["book_id"]]
        r = round(o["quantity"] * float(b["price"]) * (1 - (o["discount"] or 0)), 2)
        rev[b["genre"]] += r
        qty[b["genre"]] = max(qty[b["genre"]], o["quantity"])
    gt = load_ground_truth(task).models["genre_sales"]
    rows = {r[0]: dict(zip(gt.columns, r, strict=True)) for r in gt.rows}
    for genre, total in rev.items():
        assert float(rows[genre]["total_revenue"]) == pytest.approx(round(total, 2), abs=1e-9)
        assert rows[genre]["has_bulk_order"] == ("true" if qty[genre] >= 5 else "false")
    assert {r["has_bulk_order"] for r in rows.values()} == {"true", "false"}


def test_toy_tasks_cover_required_cases():
    kinds = set()
    for name in toy_task_names():
        gt = load_ground_truth(load_toy_task(name))
        for t in gt.models.values():
            for j, _ in enumerate(t.columns):
                vals = [r[j] for r in t.rows]
                if None in vals:
                    kinds.add("null")
                if set(vals) <= {"true", "false"}:
                    kinds.add("bool")
    assert {"null", "bool"} <= kinds
