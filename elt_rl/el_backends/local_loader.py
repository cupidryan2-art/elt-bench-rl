"""Credential-free EL backend: loads local CSV / JSONL source files.

The agent writes ``/workspace/elt/el_config.yaml``::

    streams:
      - source: orders              # a table from config.yaml flat_files
        destination_table: orders   # optional, default = source
        sync_mode: overwrite        # overwrite | append

and calls ``run_sync``. ``append`` behaves like Airbyte's full_refresh_append:
syncing twice loads every row twice, so duplicate-sync mistakes are visible in
the raw row counts.

Source files are read on the host; they are never mounted into the sandbox. The
load goes through ``adapter.load_session`` (copy-on-write of ``raw.duckdb``): the
EL backend is the only writer of the raw zone.
"""

from __future__ import annotations

import hashlib
import json
import re

import duckdb
import yaml

from elt_rl.destinations.base import DestinationAdapter, Fingerprint, Namespace
from elt_rl.destinations.duckdb_adapter import fingerprint_relation
from elt_rl.el_backends.base import (
    ELConfigError,
    ExtractLoadBackend,
    StreamResult,
    SyncReport,
)
from elt_rl.el_cache import ELResultCache, file_sha256
from elt_rl.tasks.loader import TaskBundle

SYNC_MODES = ("overwrite", "append")
# Bump when sync() changes what it writes.
CACHE_KEY_VERSION = 1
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


def source_reader(task: TaskBundle, table) -> tuple[str, str]:
    """(DuckDB relation SQL with one ``?`` parameter, host path) for a source table."""
    path = str(task.source_file(table))
    fmt = (table.format or path.rsplit(".", 1)[-1]).lower()
    if fmt == "csv":
        return "read_csv(?, header = true, auto_detect = true)", path
    if fmt in ("jsonl", "ndjson", "json"):
        return "read_json(?, format = 'newline_delimited')", path
    raise ELConfigError(f"source {table.name}: unsupported format {fmt!r}")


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
        with self.adapter.load_session(namespace) as con:
            for s in streams:
                reader, path = source_reader(task, tables[s["source"]])
                name = s["destination_table"]
                dest = f'raw.main."{name}"'
                exists = con.execute(
                    "SELECT count(*) FROM information_schema.tables "
                    "WHERE table_catalog = 'raw' AND table_schema = 'main' AND table_name = ?",
                    [name],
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
                        destination_table=name,
                        sync_mode=s["sync_mode"],
                        rows_loaded=n_src,
                        rows_in_table=n_table,
                    )
                )
        return report

    def replay_cache_key(self, task: TaskBundle, config_text: str) -> str:
        """Identity of one load into an empty raw zone: what :meth:`sync` reads.

        Raises ELConfigError on an invalid config, like :meth:`sync`. Stream order
        is normalized (destination tables are unique, so streams are independent);
        everything else, including the case of names and the sync mode, is kept.
        """
        streams = parse_el_config(config_text, task)
        sources = []
        for t in sorted(task.source_tables, key=lambda t: t.name):
            reader, path = source_reader(task, t)
            sources.append([t.name, reader, file_sha256(path)])
        doc = {
            "version": CACHE_KEY_VERSION,
            "loader": self.name,
            "duckdb": duckdb.__version__,
            "streams": sorted(streams, key=lambda s: s["destination_table"].lower()),
            "sources": sources,
        }
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()

    def replay_sync(
        self,
        task: TaskBundle,
        namespace: Namespace,
        config_text: str,
        cache: ELResultCache | None = None,
    ) -> bool:
        adapter = self.adapter
        # A cached result is a whole raw zone: only valid for an empty one.
        if cache is None or adapter.list_tables(namespace, namespace.raw_schema):
            self.sync(task, namespace, config_text)
            return False
        key = self.replay_cache_key(task, config_text)
        hit = cache.lookup(key)
        if hit is not None:
            adapter.replace_raw(namespace, hit)
            return True
        self.sync(task, namespace, config_text)
        # Do not keep a result if a source file changed while it was being read.
        if self.replay_cache_key(task, config_text) == key:
            cache.store(key, namespace.details["raw_database"])
        return False

    def expected_fingerprints(self, task: TaskBundle) -> dict[str, Fingerprint] | None:
        """What each raw table must contain after one correct sync: the source file
        read with the same reader, fingerprinted in a scratch in-memory database."""
        if task.source_data_dir is None:
            return None
        con = duckdb.connect()
        try:
            out = {}
            for t in task.source_tables:
                reader, path = source_reader(task, t)
                out[t.name] = fingerprint_relation(con, reader, [path])
            return out
        finally:
            con.close()
