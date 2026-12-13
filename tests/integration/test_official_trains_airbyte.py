"""Official task `trains` through the real Airbyte 1.5.1 into a local Postgres (A3 + A6).

Marker ``airbyte``: needs the local Airbyte (abctl), the fetched `trains` data and the
source services (``make official-setup``); skipped otherwise. Run: ``make airbyte-test``.
About 2 minutes (Airbyte sync jobs).
"""

from __future__ import annotations

import argparse
import asyncio
import urllib.request

import pytest

pytestmark = pytest.mark.airbyte


def _ready() -> str | None:
    try:
        urllib.request.urlopen("http://localhost:8000/api/public/v1/health", timeout=5)
        urllib.request.urlopen("http://127.0.0.1:5005/trains/cars?limit=1&offset=0", timeout=5)
    except OSError as e:
        return f"Airbyte or elt-api not reachable ({e})"
    try:
        from elt_rl.official.tasks import airbyte_definitions, load_official_task_with_data

        airbyte_definitions()
        load_official_task_with_data("trains")
    except (FileNotFoundError, OSError) as e:
        return str(e)
    return None


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    why = _ready()
    if why:
        pytest.skip(why)
    from elt_rl.official.validate import main

    args = argparse.Namespace(
        task="trains",
        out=tmp_path_factory.mktemp("v") / "r.json",
        job_timeout=900,
        tf_timeout=900,
        duplicate_sync=True,
    )
    return asyncio.run(main(args))


def test_terraform_creates_resources_through_the_proxy(report):
    assert report["terraform_exit"] == 0, report["terraform_tail"]
    assert "Resources: 5 added" in report["terraform_tail"]
    assert all(d["event"] == "allow" for d in report["proxy_decisions"])


def test_el_counts_and_content(report):
    for table, n in {"cars": 63, "train": 20}.items():
        el = report["el_check"][table]
        assert el["rows"] == el["expected_rows"] == n
        assert el["fingerprint_match"], table


def test_gold_matches_ground_truth(report):
    g = report["grade"]
    assert report["dbt_exit"] == 0
    assert g["reward"] == 1.0
    assert g["models"]["trains"]["correct"]
    assert all(g["models"]["trains"]["columns"].values())


def test_duplicate_sync_is_visible(report):
    assert report["after_second_sync"]["cars"]["rows"] == 126
    assert report["after_second_sync"]["train"]["rows"] == 40
    assert not any(report["grade_after_second_sync"].values())


def test_cleanup_leaves_nothing(report):
    assert report["airbyte_resources_deleted"] == 5
    left = report["leftovers"]
    assert left["airbyte"] == {"connections": [], "sources": [], "destinations": []}
    assert left["namespaces"] == [] and left["containers"] == [] and left["networks"] == []
