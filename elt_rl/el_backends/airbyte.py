"""Airbyte EL backend for official ELT-Bench tasks (Phase 4).

The agent configures Airbyte the official way: Terraform files in ``/workspace/elt``
(provider ``airbytehq/airbyte`` 0.6.5, baked into the credentialed sandbox image,
E:setup/main.tf) applied with ``terraform apply`` from inside the sandbox, and syncs
triggered through the Airbyte API (``curl .../api/public/v1/jobs``, E:documentation/
trigger_job.md) or with the ``run_sync`` tool. Everything the sandbox sends to Airbyte
passes the egress proxy's ``AirbyteGuard`` (:mod:`elt_rl.sandbox.egress_proxy`): the
real Airbyte credentials are injected there and never enter the sandbox, and only
resources named with the rollout's prefix can be created, read, changed, deleted
or synced.

Per rollout:

* **Name prefix** ``rl_<rollout_id>_`` for every source / destination / connection
  (:meth:`name_prefix`); the rollout id is unique, so prefixes never collide.
* ``run_sync`` -> :meth:`sync` with the rollout's ``elt/terraform.tfstate``: the
  ``airbyte_connection`` resources in it (owned ones only) are synced one by one; the
  backend waits for a job already running on a connection, then starts a new job, so
  each ``run_sync`` is exactly one more sync per connection. With
  ``full_refresh_append`` (the official default) a second sync appends every row
  again: duplicate syncs stay visible, as in ELT-Bench.
* :meth:`cleanup_namespace` at episode end (and after replays): deletes the
  connections, then the sources and destinations whose names carry the prefix,
  plus any id listed in the captured tfstate. Idempotent.
* :meth:`expected_fingerprints`: normalized content fingerprints of the fetched
  source files (:mod:`elt_rl.destinations.fingerprint`), so the grader checks raw
  content, not only row counts (reward-hacking loophole #1).

The backend's own client uses the real Airbyte API directly (host side).
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from elt_rl.destinations.base import DestinationAdapter, Fingerprint, Namespace
from elt_rl.destinations.fingerprint import expected_fingerprint_from_csv
from elt_rl.el_backends.airbyte_api import AirbyteClient, AirbyteError
from elt_rl.el_backends.base import ELConfigError, ExtractLoadBackend, StreamResult, SyncReport
from elt_rl.tasks.loader import TaskBundle

logger = logging.getLogger(__name__)

TFSTATE_PATH = "elt/terraform.tfstate"
NAME_PREFIX_ROOT = "rl_"


def name_prefix(namespace: Namespace) -> str:
    return f"{NAME_PREFIX_ROOT}{namespace.rollout_id}_"


def connections_in_tfstate(text: str) -> list[dict[str, Any]]:
    """``airbyte_connection`` instances of a Terraform state (attributes dicts)."""
    try:
        state = json.loads(text)
    except ValueError as e:
        raise ELConfigError(f"terraform.tfstate is not valid JSON: {e}") from e
    out = []
    for res in state.get("resources") or []:
        if res.get("type") != "airbyte_connection" or res.get("mode") == "data":
            continue
        for inst in res.get("instances") or []:
            attrs = inst.get("attributes") or {}
            if attrs.get("connection_id"):
                out.append(attrs)
    return out


def resource_ids_in_tfstate(text: str) -> dict[str, set[str]]:
    """Ids of Airbyte sources / destinations / connections in a Terraform state."""
    ids: dict[str, set[str]] = {"sources": set(), "destinations": set(), "connections": set()}
    try:
        state = json.loads(text)
    except ValueError:
        return ids
    for res in state.get("resources") or []:
        rtype = str(res.get("type", ""))
        for inst in res.get("instances") or []:
            a = inst.get("attributes") or {}
            if rtype.startswith("airbyte_source_") and a.get("source_id"):
                ids["sources"].add(a["source_id"])
            elif rtype.startswith("airbyte_destination_") and a.get("destination_id"):
                ids["destinations"].add(a["destination_id"])
            elif rtype == "airbyte_connection" and a.get("connection_id"):
                ids["connections"].add(a["connection_id"])
    return ids


@dataclass
class ConnectionSync:
    connection_id: str
    name: str
    job_id: int | None = None
    status: str = "not started"
    rows_synced: int = 0
    streams: list[str] = field(default_factory=list)
    seconds: float = 0.0


class AirbyteBackend(ExtractLoadBackend):
    name = "airbyte"
    # What the agent writes (Terraform); the sync input is the state it produces.
    config_path = "elt/main.tf"
    sync_input_path = TFSTATE_PATH

    def __init__(
        self,
        adapter: DestinationAdapter,
        client: AirbyteClient | None = None,
        job_timeout_s: float = 900.0,
    ):
        super().__init__(adapter)
        self._client = client
        self.job_timeout_s = job_timeout_s

    @property
    def client(self) -> AirbyteClient:
        if self._client is None:
            self._client = AirbyteClient()
        return self._client

    # --- artifacts -----------------------------------------------------------------
    def is_config_artifact(self, name: str) -> bool:
        """Terraform files directly in ``elt/`` (``*.tf``, ``*.tfvars``, the lock file);
        never state files or ``.terraform/`` (provider symlinks)."""
        if not name.startswith("elt/") or name.count("/") != 1:
            return False
        base = name[len("elt/") :]
        return base.endswith((".tf", ".tfvars")) or base == ".terraform.lock.hcl"

    # --- sync ------------------------------------------------------------------------
    def owned(self, namespace: Namespace, name: str | None) -> bool:
        return bool(name) and str(name).startswith(name_prefix(namespace))

    def sync(self, task: TaskBundle, namespace: Namespace, config_text: str) -> SyncReport:
        """Sync every owned connection in ``config_text`` (the rollout's tfstate)."""
        conns = connections_in_tfstate(config_text)
        if not conns:
            raise ELConfigError(
                "no airbyte_connection in elt/terraform.tfstate: run `terraform apply` in "
                "/workspace/elt first"
            )
        ids = []
        for a in conns:
            live = self.client.get("connections", a["connection_id"])
            if live is None:
                raise ELConfigError(f"connection {a['connection_id']} no longer exists")
            if not self.owned(namespace, live.get("name")):
                raise ELConfigError(
                    f"connection {a['connection_id']} is not named with {name_prefix(namespace)!r}"
                )
            ids.append(a["connection_id"])
        results = self.sync_connections(namespace, ids)
        failed = [r for r in results if r.status != "succeeded"]
        report = self._report(namespace, results)
        if failed:
            raise ELConfigError(
                "sync failed for "
                + ", ".join(f"{r.name} (job {r.job_id}: {r.status})" for r in failed)
                + "\n"
                + report.summary()
            )
        return report

    def sync_connections(
        self, namespace: Namespace, connection_ids: Iterable[str]
    ) -> list[ConnectionSync]:
        out = []
        for cid in connection_ids:
            conn = self.client.get("connections", cid) or {}
            r = ConnectionSync(cid, str(conn.get("name", "")))
            r.streams = [
                s.get("name", "") for s in (conn.get("configurations") or {}).get("streams") or []
            ]
            t0 = time.monotonic()
            # One more sync per call: wait for a job the agent may have started itself.
            self.client.wait_idle(cid, timeout=self.job_timeout_s)
            job = self.client.start_sync(cid)
            r.job_id = int(job["jobId"])
            done = self.client.wait_job(r.job_id, timeout=self.job_timeout_s)
            r.status = str(done.get("status"))
            r.rows_synced = int(done.get("rowsSynced") or 0)
            r.seconds = time.monotonic() - t0
            out.append(r)
        return out

    def _report(self, namespace: Namespace, results: list[ConnectionSync]) -> SyncReport:
        report = SyncReport()
        for r in results:
            for stream in r.streams or ["?"]:
                try:
                    n = self.adapter.row_count(namespace, namespace.raw_schema, stream)
                except Exception:
                    n = None
                report.streams.append(
                    StreamResult(
                        source=f"{r.name} (job {r.job_id}, {r.status})",
                        destination_table=stream,
                        sync_mode="airbyte",
                        rows_loaded=r.rows_synced,
                        rows_in_table=-1 if n is None else n,
                    )
                )
        return report

    # --- host-built resources (tests, gold rollouts) -----------------------------------
    def create_destination(self, namespace: Namespace, suffix: str = "dest") -> str:
        definition, cfg = self.adapter.airbyte_destination(namespace)
        d = self.client.create_destination(name_prefix(namespace) + suffix, definition, cfg)
        return d["destinationId"]

    # --- cleanup ---------------------------------------------------------------------------
    def cleanup_namespace(self, namespace: Namespace, tfstate_text: str | None = None) -> int:
        """Delete the rollout's Airbyte resources (prefix + ids in its tfstate)."""
        prefix = name_prefix(namespace)
        extra = resource_ids_in_tfstate(tfstate_text) if tfstate_text else None
        return self.delete_matching(lambda name: name.startswith(prefix), extra)

    def delete_matching(self, match, extra_ids: dict[str, set[str]] | None = None) -> int:
        n = 0
        c = self.client
        for kind, key, lister in (
            ("connections", "connectionId", c.connections),
            ("sources", "sourceId", c.sources),
            ("destinations", "destinationId", c.destinations),
        ):
            ids = {x[key] for x in lister() if match(str(x.get("name", "")))}
            ids |= (extra_ids or {}).get(kind, set())
            for rid in sorted(ids):
                try:
                    if kind == "connections":
                        self._cancel_jobs(rid)
                    n += int(c.delete(kind, rid))
                except AirbyteError as e:
                    logger.warning("deleting %s %s failed: %s", kind, rid, e)
        return n

    def _cancel_jobs(self, connection_id: str) -> None:
        for j in self.client.jobs_for(connection_id):
            if j.get("status") in ("pending", "running"):
                with contextlib.suppress(AirbyteError):
                    self.client.public("DELETE", f"/jobs/{j['jobId']}")

    def leftovers(self, prefix: str = NAME_PREFIX_ROOT) -> dict[str, list[str]]:
        c = self.client
        return {
            "connections": [x["name"] for x in c.connections() if x["name"].startswith(prefix)],
            "sources": [x["name"] for x in c.sources() if x["name"].startswith(prefix)],
            "destinations": [x["name"] for x in c.destinations() if x["name"].startswith(prefix)],
        }

    # --- expected content ------------------------------------------------------------------
    def expected_fingerprints(self, task: TaskBundle) -> dict[str, Fingerprint] | None:
        """Normalized fingerprints of the fetched source files (``elt_rl.official.fetch``
        layout: ``sources/api/<table>.csv``, ``sources/files/<table>.csv``)."""
        if task.source_data_dir is None:
            return None
        out = {}
        for t in task.source_tables:
            sub = {"custom_api": "api", "flat_files": "files"}.get(t.source_type)
            path = Path(task.source_data_dir) / sub / f"{t.name}.csv" if sub else None
            if path is None or not path.is_file():
                return None  # a source we cannot reproduce: counts only
            out[t.name] = expected_fingerprint_from_csv(path)
        return out
