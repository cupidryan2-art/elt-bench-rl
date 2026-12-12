from __future__ import annotations

import pytest

from elt_rl.tasks import load_official_task, load_task, load_toy_task, toy_task_names
from tests.conftest import OFFICIAL_REPO

TOY = ["bookstore", "support_tickets", "warmup", "weather_stations"]
PHASE1_TOY = ["bookstore", "support_tickets", "weather_stations"]


def test_toy_task_names():
    assert toy_task_names() == TOY


def test_warmup_task_shape():
    """Phase 3 warm-up: deliberately small (1-2 csv sources, one model, no ref)."""
    t = load_toy_task("warmup")
    assert 1 <= len(t.source_tables) <= 2 and all(s.format == "csv" for s in t.source_tables)
    assert t.model_names == ["completed_sales"]
    assert (t.private_dir / "ground_truth" / "completed_sales.csv").is_file()


@pytest.mark.parametrize("name", PHASE1_TOY)
def test_toy_task_shape(name):
    t = load_toy_task(name)
    assert t.kind == "toy"
    assert 2 <= len(t.source_tables) <= 4
    assert all(
        s.source_type == "flat_files" and s.format in ("csv", "jsonl") for s in t.source_tables
    )
    assert 2 <= len(t.model_names) <= 3
    assert {f"schemas/{s.name}.csv" for s in t.source_tables} <= set(t.schema_files)
    for s in t.source_tables:
        assert t.source_file(s).is_file()
    # Gold models: at least one model refs another.
    gold = t.private_dir / "gold" / "models"
    assert any("ref(" in p.read_text() for p in gold.glob("*.sql"))


@pytest.mark.parametrize("name", TOY)
def test_private_and_sources_never_agent_visible(name):
    t = load_toy_task(name)
    files = t.agent_visible_files()
    assert "config.yaml" in files and "data_model.yaml" in files
    for rel in files:
        assert "_private" not in rel and "source_data" not in rel
    gt_dir = t.private_dir / "ground_truth"
    for csv in gt_dir.glob("*.csv"):
        body = csv.read_text().strip().splitlines()[1:]
        for text in files.values():
            assert not any(line in text for line in body if len(line) > 12)


def test_loader_same_format_as_official_inputs(tmp_path):
    # An assembled official-style bundle (inputs/<task>/) loads through load_task.
    d = tmp_path / "mini"
    (d / "schemas").mkdir(parents=True)
    (d / "documentation").mkdir()
    (d / "elt").mkdir()
    (d / "config.yaml").write_text(
        "custom_api:\n  config:\n    sync_mode: full_refresh_append\n    tables: [cars]\n"
        "flat_files:\n- format: csv\n  path: https://example.invalid/x\n"
        "  sync_mode: full_refresh_append\n  table: train\n"
    )
    (d / "data_model.yaml").write_text("models:\n  - name: trains\n    columns:\n      - name: a\n")
    (d / "schemas" / "cars.csv").write_text("column_name,column_description\nid,x\n")
    (d / "elt" / "main.tf").write_text("terraform {}\n")
    t = load_task(d)
    assert t.kind == "official" and [s.name for s in t.source_tables] == ["cars", "train"]
    assert "elt/main.tf" in t.agent_visible_files() and t.model_names == ["trains"]


def test_invalid_data_model_yaml_kept_as_text(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "config.yaml").write_text("{}\n")
    (d / "data_model.yaml").write_text("models:\n  - name: x\n   bad: [indent\n")
    t = load_task(d)
    assert t.data_models is None and t.agent_visible_files()["data_model.yaml"].startswith("models")


@pytest.mark.skipif(not (OFFICIAL_REPO / "elt-bench").is_dir(), reason="refs/ELT-Bench not cloned")
def test_official_trains_bundle():
    t = load_official_task(OFFICIAL_REPO, "trains")
    assert t.kind == "official"
    assert [(s.name, s.source_type) for s in t.source_tables] == [
        ("cars", "custom_api"),
        ("train", "flat_files"),
    ]
    assert t.model_names == ["trains"]
    cols = [c.name for c in t.data_models[0].columns]
    assert cols[0] == "train_id" and len(cols) == 7
    files = t.agent_visible_files()
    assert {"schemas/cars.csv", "schemas/train.csv", "elt/main.tf"} <= set(files)
    assert any(k.startswith("documentation/") for k in files)
