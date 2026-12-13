from __future__ import annotations

import pytest

from elt_rl.destinations import DuckDBAdapter
from elt_rl.el_backends import AirbyteBackend, ELConfigError, LocalLoaderBackend
from elt_rl.tasks import load_toy_task

BOOKSTORE_COUNTS = {"books": 8, "customers": 6, "orders": 26}


def cfg(mode: str, tables=("books", "customers", "orders")) -> str:
    return "streams:\n" + "".join(f"  - source: {t}\n    sync_mode: {mode}\n" for t in tables)


def counts(adapter, ns):
    return {t: adapter.row_count(ns, "raw", t) for t in BOOKSTORE_COUNTS}


def test_overwrite_is_idempotent(adapter: DuckDBAdapter):
    task, ns = load_toy_task("bookstore"), adapter.create_namespace("ow")
    backend = LocalLoaderBackend(adapter)
    backend.sync(task, ns, cfg("overwrite"))
    report = backend.sync(task, ns, cfg("overwrite"))
    assert counts(adapter, ns) == BOOKSTORE_COUNTS
    assert all(s.rows_in_table == s.rows_loaded for s in report.streams)


def test_append_twice_duplicates_rows(adapter: DuckDBAdapter):
    task, ns = load_toy_task("bookstore"), adapter.create_namespace("ap")
    backend = LocalLoaderBackend(adapter)
    backend.sync(task, ns, cfg("append"))
    assert counts(adapter, ns) == BOOKSTORE_COUNTS
    report = backend.sync(task, ns, cfg("append"))
    assert counts(adapter, ns) == {k: 2 * v for k, v in BOOKSTORE_COUNTS.items()}
    assert [s.rows_in_table for s in report.streams] == [16, 12, 52]


def test_types_and_destination_rename(adapter: DuckDBAdapter):
    task, ns = load_toy_task("bookstore"), adapter.create_namespace("ty")
    LocalLoaderBackend(adapter).sync(
        task,
        ns,
        "streams:\n  - source: customers\n    destination_table: cust\n    sync_mode: overwrite\n",
    )
    t = adapter.fetch_table(ns, "raw", "cust")
    assert t is not None and isinstance(t.rows[0][3], bool)  # is_member -> BOOLEAN
    assert adapter.row_count(ns, "raw", "customers") is None


@pytest.mark.parametrize(
    "text, msg",
    [
        ("not: [valid", "YAML"),
        ("streams: []", "non-empty"),
        ("streams:\n  - source: nope\n    sync_mode: overwrite\n", "unknown source"),
        ("streams:\n  - source: books\n    sync_mode: upsert\n", "sync_mode"),
        (
            "streams:\n  - source: books\n    sync_mode: overwrite\n    path: /etc/passwd\n",
            "unknown keys",
        ),
        (
            "streams:\n  - source: books\n    destination_table: x;drop\n"
            "    sync_mode: overwrite\n",
            "invalid destination_table",
        ),
        (cfg("overwrite", ("books", "books")), "used twice"),
    ],
)
def test_invalid_configs(adapter: DuckDBAdapter, text: str, msg: str):
    task, ns = load_toy_task("bookstore"), adapter.create_namespace("bad")
    with pytest.raises(ELConfigError, match=msg):
        LocalLoaderBackend(adapter).sync(task, ns, text)
    assert adapter.list_tables(ns, "raw") == []


def test_airbyte_backend_needs_no_service_to_construct(adapter: DuckDBAdapter):
    # Phase 4: implemented (tests/test_airbyte_backend.py); constructing it does not
    # contact Airbyte, and its EL artifacts are the Terraform files in elt/.
    b = AirbyteBackend(adapter)
    assert b.sync_input == "elt/terraform.tfstate"
    assert b.is_config_artifact("elt/main.tf") and not b.is_config_artifact("elt/terraform.tfstate")
