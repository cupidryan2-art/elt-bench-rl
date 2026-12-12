"""Credential-free EL backend: loads local CSV / JSONL source files.

The agent writes ``/workspace/elt/el_config.yaml``::

    streams:
      - source: orders              # a table from config.yaml flat_files
        destination_table: orders   # optional, default = source
        sync_mode: overwrite        # overwrite | append

and calls ``run_sync``. ``append`` behaves like Airbyte's full_refresh_append:
syncing twice loads every row twice, so duplicate-sync mistakes are visible in
the raw row counts.

Source files are read on the host; they are never mounted into the sandbox.
"""

from __future__ import annotations

import re

import yaml

from elt_rl.destinations.base import DestinationAdapter, Namespace
from elt_rl.el_backends.base import (
    ELConfigError,
    ExtractLoadBackend,
    StreamResult,
    SyncReport,
)
from elt_rl.tasks.loader import TaskBundle

SYNC_MODES = ("overwrite", "append")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def parse_el_config(text: str, task: TaskBundle) -> list[dict[str, str]]:
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ELConfigError(f"EL config is not valid YAML: {e}") from e
    if not isinstance(doc, dict) or not isinstance(doc.get("streams"), list) or not doc["streams"]:
        raise ELConfigError("EL config must be a mapping with a non-empty 'streams' list")
    known = {t.name.lower(): t.name for t in task.source_tables}
    streams = []
    seen_dest: set[str] = set()
    for i, s in enumerate(doc["streams"]):
        if not isinstance(s, dict):
            raise ELConfigError(f"streams[{i}] must be a mapping")
        unknown_keys = set(s) - {"source", "destination_table", "sync_mode"}
        if unknown_keys:
            raise ELConfigError(f"streams[{i}]: unknown keys {sorted(unknown_keys)}")
        src = str(s.get("source", ""))
        if src.lower() not in known:
            raise ELConfigError(
                f"streams[{i}]: unknown source {src!r}; available: {sorted(known.values())}"
            )
        dest = str(s.get("destination_table") or known[src.lower()])
        if not _IDENT.match(dest):
            raise ELConfigError(f"streams[{i}]: invalid destination_table {dest!r}")
        mode = str(s.get("sync_mode", ""))
        if mode not in SYNC_MODES:
            raise ELConfigError(f"streams[{i}]: sync_mode must be one of {SYNC_MODES}")
        if dest.lower() in seen_dest:
            raise ELConfigError(f"streams[{i}]: destination_table {dest!r} used twice")
        seen_dest.add(dest.lower())
        streams.append({"source": known[src.lower()], "destination_table": dest, "sync_mode": mode})
    return streams


class LocalLoaderBackend(ExtractLoadBackend):
    name = "local_loader"

    def __init__(self, adapter: DestinationAdapter):
        if adapter.sql_dialect != "duckdb":
            raise NotImplementedError("LocalLoaderBackend currently loads through DuckDB only")
        super().__init__(adapter)

    def sync(self, task: TaskBundle, namespace: Namespace, config_text: str) -> SyncReport:
        streams = parse_el_config(config_text, task)
        tables = {t.name: t for t in task.source_tables}
        report = SyncReport()
        con = self.adapter.connect_for_load(namespace)
        try:
            schema = namespace.raw_schema
            for s in streams:
                table = tables[s["source"]]
                path = str(task.source_file(table))
                fmt = (table.format or path.rsplit(".", 1)[-1]).lower()
                if fmt == "csv":
                    reader = "read_csv(?, header = true, auto_detect = true)"
                elif fmt in ("jsonl", "ndjson", "json"):
                    reader = "read_json(?, format = 'newline_delimited')"
                else:
                    raise ELConfigError(f"source {table.name}: unsupported format {fmt!r}")
                dest = f'"{schema}"."{s["destination_table"]}"'
                exists = con.execute(
                    "SELECT count(*) FROM information_schema.tables "
                    "WHERE table_schema = ? AND table_name = ?",
                    [schema, s["destination_table"]],
                ).fetchone()[0]
                n_src = con.execute(f"SELECT count(*) FROM {reader}", [path]).fetchone()[0]
                if s["sync_mode"] == "overwrite" or not exists:
                    con.execute(f"CREATE OR REPLACE TABLE {dest} AS SELECT * FROM {reader}", [path])
                else:
                    con.execute(f"INSERT INTO {dest} BY NAME SELECT * FROM {reader}", [path])
                n_table = con.execute(f"SELECT count(*) FROM {dest}").fetchone()[0]
                report.streams.append(
                    StreamResult(
                        source=s["source"],
                        destination_table=s["destination_table"],
                        sync_mode=s["sync_mode"],
                        rows_loaded=n_src,
                        rows_in_table=n_table,
                    )
                )
            con.execute("CHECKPOINT")
        finally:
            con.close()
        return report
