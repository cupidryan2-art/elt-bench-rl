"""AirbyteBackend and the normalized fingerprint, against a fake Airbyte client."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from elt_rl.destinations.base import Namespace
from elt_rl.destinations.fingerprint import (
    expected_fingerprint_from_csv,
    normalized_fingerprint,
)
from elt_rl.el_backends.airbyte import (
    AirbyteBackend,
    connections_in_tfstate,
    name_prefix,
    resource_ids_in_tfstate,
)
from elt_rl.el_backends.airbyte_api import AirbyteError
from elt_rl.el_backends.base import ELConfigError
from elt_rl.env import submitted_artifacts
from elt_rl.tasks.loader import SourceTable, TaskBundle

NS = Namespace("trains_abc", "elt_rl", "r_trains_abc", "r_trains_abc")
PREFIX = name_prefix(NS)


def tfstate(*conns: tuple[str, str]) -> str:
    return json.dumps(
        {
            "resources": [
                {
                    "mode": "managed",
                    "type": "airbyte_source_custom",
                    "instances": [{"attributes": {"source_id": "s1"}}],
                },
                {
                    "mode": "managed",
                    "type": "airbyte_destination_snowflake",
                    "instances": [{"attributes": {"destination_id": "d1"}}],
                },
                *[
                    {
                        "mode": "managed",
                        "type": "airbyte_connection",
                        "instances": [{"attributes": {"connection_id": cid, "name": n}}],
                    }
                    for cid, n in conns
                ],
            ]
        }
    )


class FakeClient:
    def __init__(self):
        self.res = {
            "connections": {
                "c1": {"connectionId": "c1", "name": PREFIX + "cars",
                       "configurations": {"streams": [{"name": "cars"}]}},
                "c2": {"connectionId": "c2", "name": "other_rollout_cars"},
            },
            "sources": {"s1": {"sourceId": "s1", "name": PREFIX + "cars_api"},
                        "s9": {"sourceId": "s9", "name": "keep_me"}},
            "destinations": {"d1": {"destinationId": "d1", "name": "renamed_by_agent"}},
        }  # fmt: skip
        self.calls: list[tuple] = []
        self.next_job = 1

    def get(self, kind, rid):
        return self.res[kind].get(rid)

    def wait_idle(self, cid, timeout):
        self.calls.append(("wait_idle", cid))

    def start_sync(self, cid):
        self.calls.append(("start_sync", cid))
        self.next_job += 1
        return {"jobId": self.next_job - 1}

    def wait_job(self, job_id, timeout):
        self.calls.append(("wait_job", job_id))
        return {"status": "succeeded", "rowsSynced": 63}

    def jobs_for(self, cid):
        return [{"jobId": 7, "status": "running"}] if cid == "c1" else []

    def public(self, method, path, body=None, secret=False):
        self.calls.append((method, path))

    def connections(self):
        return list(self.res["connections"].values())

    def sources(self):
        return list(self.res["sources"].values())

    def destinations(self):
        return list(self.res["destinations"].values())

    def delete(self, kind, rid):
        self.calls.append(("delete", kind, rid))
        return self.res[kind].pop(rid, None) is not None


class CountingAdapter:
    def row_count(self, ns, schema, table):
        return 63


@pytest.fixture
def backend():
    return AirbyteBackend(CountingAdapter(), client=FakeClient())  # type: ignore[arg-type]


def task(tmp_path: Path | None = None) -> TaskBundle:
    return TaskBundle(
        name="trains",
        kind="official",
        config={},
        config_text="",
        data_model_text="",
        data_models=None,
        source_tables=(
            SourceTable("cars", "custom_api"),
            SourceTable("train", "flat_files", path="https://x"),
        ),
        source_data_dir=tmp_path,
    )


def test_tfstate_parsing():
    text = tfstate(("c1", "x"))
    assert [c["connection_id"] for c in connections_in_tfstate(text)] == ["c1"]
    ids = resource_ids_in_tfstate(text)
    assert ids == {"sources": {"s1"}, "destinations": {"d1"}, "connections": {"c1"}}
    with pytest.raises(ELConfigError):
        connections_in_tfstate("not json")
    assert resource_ids_in_tfstate("garbage") == {
        "sources": set(),
        "destinations": set(),
        "connections": set(),
    }


def test_sync_runs_one_job_per_owned_connection(backend):
    report = backend.sync(task(), NS, tfstate(("c1", "x")))
    calls = backend.client.calls
    # Waits for a job the agent may have started, then exactly one new job.
    assert calls == [("wait_idle", "c1"), ("start_sync", "c1"), ("wait_job", 1)]
    assert "cars" in report.summary() and "63 rows" in report.summary()


class JobsClient(FakeClient):
    """Several owned connections; optionally a job wait that fails."""

    def __init__(self, fail_job: int | None = None):
        super().__init__()
        self.fail_job = fail_job
        for cid in ("a", "b", "c"):
            self.res["connections"][cid] = {"connectionId": cid, "name": PREFIX + cid}

    def wait_job(self, job_id, timeout):
        if job_id == self.fail_job:
            self.calls.append(("wait_job", job_id))
            raise AirbyteError("job did not finish")
        return super().wait_job(job_id, timeout)


@pytest.mark.parametrize(
    "concurrency,expected",
    [
        (1, "start a, wait 1, start b, wait 2, start c, wait 3"),
        (2, "start a, start b, wait 1, wait 2, start c, wait 3"),
    ],
)
def test_job_concurrency(concurrency, expected):
    client = JobsClient()
    backend = AirbyteBackend(CountingAdapter(), client=client, job_concurrency=concurrency)
    results = backend.sync_connections(NS, ["a", "b", "c"])
    calls = [f"{c[0].split('_')[0]} {c[1]}" for c in client.calls if c[0] != "wait_idle"]
    assert ", ".join(calls) == expected
    assert [r.connection_id for r in results] == ["a", "b", "c"]
    assert all(r.status == "succeeded" for r in results)


def test_a_connection_listed_twice_is_never_started_twice_at_once():
    client = JobsClient()
    AirbyteBackend(CountingAdapter(), client=client).sync_connections(NS, ["a", "a"])
    calls = [c[0] for c in client.calls if c[0] != "wait_idle"]
    assert calls == ["start_sync", "wait_job", "start_sync", "wait_job"]


def test_failed_sync_cancels_the_jobs_it_started():
    client = JobsClient(fail_job=1)
    backend = AirbyteBackend(CountingAdapter(), client=client)
    with pytest.raises(AirbyteError):
        backend.sync_connections(NS, ["a", "b", "c"])
    assert ("DELETE", "/jobs/1") in client.calls and ("DELETE", "/jobs/2") in client.calls
    assert ("start_sync", "c") not in client.calls


def test_sync_refuses_foreign_or_missing_connections(backend):
    with pytest.raises(ELConfigError, match="not named with"):
        backend.sync(task(), NS, tfstate(("c2", "x")))
    with pytest.raises(ELConfigError, match="no longer exists"):
        backend.sync(task(), NS, tfstate(("c404", "x")))
    with pytest.raises(ELConfigError, match="terraform apply"):
        backend.sync(task(), NS, json.dumps({"resources": []}))
    assert not any(c[0] == "start_sync" for c in backend.client.calls)


def test_cleanup_deletes_prefix_and_state_ids(backend):
    n = backend.cleanup_namespace(NS, tfstate(("c1", "x")))
    deleted = [c[1:] for c in backend.client.calls if c[0] == "delete"]
    assert ("connections", "c1") in deleted and ("sources", "s1") in deleted
    # A destination renamed by the agent is still found through the tfstate.
    assert ("destinations", "d1") in deleted
    assert ("connections", "c2") not in deleted and ("sources", "s9") not in deleted
    assert ("DELETE", "/jobs/7") in backend.client.calls, "running jobs are cancelled first"
    assert n == 3
    assert backend.cleanup_namespace(NS, None) == 0, "idempotent"


def test_config_artifacts_are_terraform_files_only(backend):
    files = {
        "elt/main.tf": b"a",
        "elt/vars.tfvars": b"b",
        "elt/.terraform.lock.hcl": b"c",
        "elt/terraform.tfstate": b"state",
        "elt/sub/x.tf": b"nested",
        "elt/dbt/dbt_project.yml": b"name: x",
        "elt/dbt/models/m.sql": b"select 1",
        "notes.txt": b"x",
    }
    kept = submitted_artifacts(files, backend.is_config_artifact)
    assert set(kept) == {
        "elt/main.tf",
        "elt/vars.tfvars",
        "elt/.terraform.lock.hcl",
        "elt/dbt/dbt_project.yml",
        "elt/dbt/models/m.sql",
    }


def test_expected_fingerprints_from_fetched_files(tmp_path, backend):
    (tmp_path / "api").mkdir()
    (tmp_path / "files").mkdir()
    (tmp_path / "api" / "cars.csv").write_text("id,len\n1,short\n2,long\n")
    (tmp_path / "files" / "train.csv").write_text("id,direction\n1,east\n")
    fps = backend.expected_fingerprints(task(tmp_path))
    assert set(fps) == {"cars", "train"} and fps["cars"].rows == 2
    assert backend.expected_fingerprints(task(None)) is None
    (tmp_path / "files" / "train.csv").unlink()
    assert backend.expected_fingerprints(task(tmp_path)) is None, "missing source: counts only"


def test_normalized_fingerprint_matches_across_warehouse_types(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("id,direction,code\n1,east,\n2,west,x\n")
    expected = expected_fingerprint_from_csv(p)
    # Postgres numeric(38,9) + Airbyte metadata columns, other column order and case.
    pg = normalized_fingerprint(
        ["DIRECTION", "_airbyte_raw_id", "ID", "code", "_airbyte_meta"],
        [("west", "u1", Decimal("2.000000000"), "x", "{}"), ("east", "u2", Decimal("1"), None, "")],
    )
    # Snowflake FLOAT.
    sf = normalized_fingerprint(
        ["ID", "DIRECTION", "CODE"], [(2.0, "west", "x"), (1.0, "east", None)]
    )
    assert expected == pg == sf
    assert expected.columns == ("code", "direction", "id")


def test_normalized_fingerprint_sees_duplicates_and_changes():
    base = normalized_fingerprint(["a"], [(1,), (2,)])
    assert normalized_fingerprint(["a"], [(2,), (1,)]) == base
    assert normalized_fingerprint(["a"], [(1,), (2,), (1,), (2,)]) != base
    assert normalized_fingerprint(["a"], [(1,), (3,)]) != base
    assert normalized_fingerprint(["a"], [("1",), ("2",)]) != base, "text '1' is not number 1"
    assert normalized_fingerprint(["a"], [("East",)]) != normalized_fingerprint(["a"], [("east",)])
