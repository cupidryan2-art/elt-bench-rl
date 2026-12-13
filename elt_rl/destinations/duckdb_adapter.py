"""DuckDB destination: two database files per rollout.

Layout on the host::

    <root>/<rollout_id>/raw/raw.duckdb            # raw zone: written only by the EL backend
    <root>/<rollout_id>/models/warehouse.duckdb   # host copy of the models database

Inside the sandbox::

    /warehouse/raw/raw.duckdb      read-only bind mount of <root>/<rollout_id>/raw/
    /warehouse/warehouse.duckdb    models database (schema ``analytics``) in a
                                   size-limited tmpfs; dbt attaches the raw
                                   database read-only under the catalog ``raw``

Raw-zone integrity (Phase 2, H1): the agent cannot write the raw database at all
(read-only mount, and the host replaces the file atomically on every sync). The
models database is never on a writable host mount either: it lives in the
sandbox's tmpfs (so it cannot fill the host disk) and the host pulls snapshots
of it (``store_sandbox_state``) before ``sql_query`` and at the end of the
episode, when the sandbox is frozen. The grader reads raw tables only from
``raw.duckdb`` (catalog ``raw``, schema ``main``), so a schema named ``raw``
that the agent creates in its models database never counts.

Agent-facing names: raw tables are ``raw.<table>`` and models
``analytics.<model>`` both in dbt and in ``sql_query``.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb

from elt_rl.destinations.base import (
    DestinationAdapter,
    Fingerprint,
    Mount,
    Namespace,
    QueryResult,
    TableData,
    check_rollout_id,
)
from elt_rl.destinations.sql_guard import check_readonly_sql

MODELS_FILENAME = "warehouse.duckdb"
RAW_FILENAME = "raw.duckdb"
SANDBOX_WAREHOUSE_DIR = "/warehouse"
SANDBOX_RAW_DIR = "/warehouse/raw"
RAW_SCHEMA = "raw"  # logical name the agent uses (= the raw catalog)
RAW_CATALOG = "raw"
RAW_DB_SCHEMA = "main"  # schema inside raw.duckdb
MODELS_SCHEMA = "analytics"
MODELS_CATALOG = Path(MODELS_FILENAME).stem  # "warehouse"
_MARKER = ".elt_rl_namespace"


def default_root() -> Path:
    env = os.environ.get("ELT_RL_WAREHOUSE_ROOT")
    return Path(env) if env else Path(tempfile.gettempdir()) / "elt_rl_warehouses"


def fingerprint_relation(
    con: duckdb.DuckDBPyConnection, relation: str, params: list[Any] | None = None
) -> Fingerprint:
    """Fingerprint of ``SELECT * FROM <relation>``: count, multiset row hash, columns.

    The per-row hash is DuckDB's ``hash`` of the row struct; summing (not XOR-ing)
    keeps duplicate rows visible. Host-side only: both sides of a comparison are
    computed by the same DuckDB version.
    """
    cols = con.execute(f"DESCRIBE SELECT * FROM {relation}", params or []).fetchall()
    n, h = con.execute(
        f"SELECT count(*), coalesce(sum(hash(t)), 0)::VARCHAR FROM (SELECT * FROM {relation}) t",
        params or [],
    ).fetchone()
    return Fingerprint(
        rows=int(n), content_hash=str(h), columns=tuple(f"{c[0].lower()}:{c[1]}" for c in cols)
    )


class DuckDBAdapter(DestinationAdapter):
    name = "duckdb"
    sql_dialect = "duckdb"

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else default_root()
        self.root.mkdir(parents=True, exist_ok=True)

    # --- namespace lifecycle -------------------------------------------------
    def namespace_for(self, rollout_id: str) -> Namespace:
        check_rollout_id(rollout_id)
        host_dir = self.root / rollout_id
        return Namespace(
            rollout_id=rollout_id,
            database=str(host_dir / "models" / MODELS_FILENAME),
            raw_schema=RAW_SCHEMA,
            models_schema=MODELS_SCHEMA,
            details={
                "host_dir": str(host_dir),
                "raw_dir": str(host_dir / "raw"),
                "raw_database": str(host_dir / "raw" / RAW_FILENAME),
                "models_dir": str(host_dir / "models"),
                "sandbox_path": f"{SANDBOX_WAREHOUSE_DIR}/{MODELS_FILENAME}",
                "sandbox_raw_path": f"{SANDBOX_RAW_DIR}/{RAW_FILENAME}",
                "catalog": MODELS_CATALOG,
                "raw_catalog": RAW_CATALOG,
            },
        )

    def create_namespace(self, rollout_id: str) -> Namespace:
        ns = self.namespace_for(rollout_id)
        host_dir = Path(ns.details["host_dir"])
        if host_dir.exists():
            raise FileExistsError(f"namespace {rollout_id} already exists")
        host_dir.mkdir(parents=True)
        (host_dir / _MARKER).write_text(rollout_id)
        Path(ns.details["raw_dir"]).mkdir()
        Path(ns.details["models_dir"]).mkdir()
        duckdb.connect(ns.details["raw_database"]).close()
        Path(ns.details["raw_database"]).chmod(0o444)
        con = duckdb.connect(ns.database)
        try:
            con.execute(f"CREATE SCHEMA {MODELS_SCHEMA}")
        finally:
            con.close()
        return ns

    def drop_namespace(self, namespace: Namespace) -> None:
        host_dir = Path(namespace.details["host_dir"])
        if host_dir.exists():
            shutil.rmtree(host_dir, ignore_errors=True)

    def list_namespaces(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / _MARKER).exists())

    # --- connections ---------------------------------------------------------
    @staticmethod
    def _open_ro(path: str) -> duckdb.DuckDBPyConnection:
        # Never create a database as a side effect (the agent may have deleted it).
        if not Path(path).is_file():
            raise FileNotFoundError(f"warehouse file missing: {path}")
        # Opening read-only fails if a WAL is pending; replay it on the host copy first.
        try:
            return duckdb.connect(path, read_only=True)
        except duckdb.Error:
            con = duckdb.connect(path)
            con.execute("CHECKPOINT")
            con.close()
            return duckdb.connect(path, read_only=True)

    @staticmethod
    def _lock_down(con: duckdb.DuckDBPyConnection) -> None:
        # Views written by the agent run on the host when read: no file access.
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")

    def _connect_raw_ro(self, namespace: Namespace) -> duckdb.DuckDBPyConnection:
        con = self._open_ro(namespace.details["raw_database"])
        self._lock_down(con)
        return con

    def _connect_ro(self, namespace: Namespace) -> duckdb.DuckDBPyConnection:
        """Models snapshot with the raw database attached as ``raw``, read-only."""
        con = self._open_ro(namespace.database)
        try:
            raw = namespace.details["raw_database"]
            con.execute(f"ATTACH '{raw}' AS {RAW_CATALOG} (READ_ONLY)")
            self._lock_down(con)
        except BaseException:
            con.close()
            raise
        return con

    def connect_for_load(self, namespace: Namespace) -> duckdb.DuckDBPyConnection:
        """Trusted host connection to the host copy of the models database with the
        raw database attached read-write as ``raw`` (tests, host-side gold runs)."""
        raw = Path(namespace.details["raw_database"])
        raw.chmod(0o644)
        con = duckdb.connect(namespace.database)
        con.execute(f"ATTACH '{raw}' AS {RAW_CATALOG}")
        return con

    @contextlib.contextmanager
    def load_session(self, namespace: Namespace) -> Iterator[duckdb.DuckDBPyConnection]:
        """Copy-on-write session on the raw database for the EL backend.

        Works on a private copy and atomically replaces ``raw.duckdb`` on success,
        so a process in the sandbox that holds the old file open never blocks a
        sync nor sees a half-written database. Tables are ``raw.main.<table>``.
        """
        raw = Path(namespace.details["raw_database"])
        tmp = raw.with_name(f".{RAW_FILENAME}.{uuid.uuid4().hex[:8]}.tmp")
        shutil.copyfile(raw, tmp)
        tmp.chmod(0o644)
        con = duckdb.connect()
        try:
            con.execute(f"ATTACH '{tmp}' AS {RAW_CATALOG}")
            yield con
            con.execute(f"CHECKPOINT {RAW_CATALOG}")
            con.execute(f"DETACH {RAW_CATALOG}")
            con.close()
            tmp.chmod(0o444)
            os.replace(tmp, raw)
        finally:
            con.close()  # idempotent
            tmp.unlink(missing_ok=True)
            Path(f"{tmp}.wal").unlink(missing_ok=True)

    def replace_raw(self, namespace: Namespace, source: Path) -> None:
        """Make the raw database a private copy of ``source`` (EL cache hit), with
        the same atomic replace and permissions as :meth:`load_session`."""
        raw = Path(namespace.details["raw_database"])
        tmp = raw.with_name(f".{RAW_FILENAME}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            shutil.copyfile(source, tmp)
            tmp.chmod(0o444)
            os.replace(tmp, raw)
        finally:
            tmp.unlink(missing_ok=True)

    # --- inspection ----------------------------------------------------------
    def _is_raw(self, namespace: Namespace, schema: str) -> bool:
        return schema.lower() == namespace.raw_schema.lower()

    def _connect_for_schema(self, namespace: Namespace, schema: str):
        if self._is_raw(namespace, schema):
            return self._connect_raw_ro(namespace), RAW_DB_SCHEMA
        return self._connect_ro(namespace), schema

    @staticmethod
    def _resolve_table(
        con: duckdb.DuckDBPyConnection, schema: str, table: str
    ) -> tuple[str, str] | None:
        rows = con.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE lower(table_schema) = lower(?) AND lower(table_name) = lower(?) "
            "AND table_catalog = current_database()",
            [schema, table],
        ).fetchall()
        if not rows:
            return None
        exact = [r for r in rows if r[1] == table]
        return exact[0] if exact else rows[0]

    def list_tables(self, namespace: Namespace, schema: str) -> list[str]:
        con, db_schema = self._connect_for_schema(namespace, schema)
        try:
            return sorted(
                r[0]
                for r in con.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE lower(table_schema) = lower(?) AND table_catalog = current_database()",
                    [db_schema],
                ).fetchall()
            )
        finally:
            con.close()

    def row_count(self, namespace: Namespace, schema: str, table: str) -> int | None:
        con, db_schema = self._connect_for_schema(namespace, schema)
        try:
            resolved = self._resolve_table(con, db_schema, table)
            if resolved is None:
                return None
            s, t = resolved
            return con.execute(f'SELECT count(*) FROM "{s}"."{t}"').fetchone()[0]
        finally:
            con.close()

    def fetch_table(self, namespace: Namespace, schema: str, table: str) -> TableData | None:
        con, db_schema = self._connect_for_schema(namespace, schema)
        try:
            resolved = self._resolve_table(con, db_schema, table)
            if resolved is None:
                return None
            s, t = resolved
            cur = con.execute(f'SELECT * FROM "{s}"."{t}"')
            cols = [d[0] for d in cur.description]
            return TableData(columns=cols, rows=cur.fetchall())
        finally:
            con.close()

    def table_fingerprint(
        self, namespace: Namespace, schema: str, table: str
    ) -> Fingerprint | None:
        con, db_schema = self._connect_for_schema(namespace, schema)
        try:
            resolved = self._resolve_table(con, db_schema, table)
            if resolved is None:
                return None
            s, t = resolved
            return fingerprint_relation(con, f'"{s}"."{t}"')
        finally:
            con.close()

    # --- sandbox state (models database in the sandbox tmpfs) ---------------
    def sandbox_state_dir(self, namespace: Namespace) -> str | None:
        return SANDBOX_WAREHOUSE_DIR

    def sandbox_state_names(self, namespace: Namespace) -> list[str]:
        return [MODELS_FILENAME, f"{MODELS_FILENAME}.wal"]

    def initial_sandbox_state(self, namespace: Namespace) -> dict[str, bytes]:
        return {MODELS_FILENAME: Path(namespace.database).read_bytes()}

    def store_sandbox_state(self, namespace: Namespace, files: dict[str, bytes]) -> None:
        models_dir = Path(namespace.details["models_dir"])
        for name in self.sandbox_state_names(namespace):
            dest = models_dir / name
            if name in files:
                tmp = dest.with_name(f".{name}.tmp")
                tmp.write_bytes(files[name])
                os.replace(tmp, dest)
            else:
                dest.unlink(missing_ok=True)

    # --- agent-facing --------------------------------------------------------
    def run_readonly_sql(
        self, namespace: Namespace, sql: str, max_rows: int = 50, timeout_s: float = 30.0
    ) -> QueryResult:
        check_readonly_sql(
            sql,
            dialect=self.sql_dialect,
            allowed_schemas=[
                namespace.raw_schema,
                namespace.models_schema,
                RAW_DB_SCHEMA,
                "information_schema",
                "pg_catalog",
            ],
            allowed_catalogs=[MODELS_CATALOG, RAW_CATALOG, "system", "temp"],
        )
        con = self._connect_ro(namespace)
        timer = threading.Timer(timeout_s, con.interrupt)
        timer.start()
        try:
            cur = con.execute(sql)
            if cur.description is None:
                return QueryResult(columns=[], rows=[])
            cols = [d[0] for d in cur.description]
            rows = cur.fetchmany(max_rows + 1)
            return QueryResult(columns=cols, rows=rows[:max_rows], truncated=len(rows) > max_rows)
        finally:
            timer.cancel()
            con.close()

    def dbt_profile_for(self, namespace: Namespace) -> dict[str, Any]:
        return {
            "elt": {
                "target": "dev",
                "outputs": {
                    "dev": {
                        "type": "duckdb",
                        "path": namespace.details["sandbox_path"],
                        "schema": namespace.models_schema,
                        "threads": 1,
                        "attach": [
                            {
                                "path": namespace.details["sandbox_raw_path"],
                                "alias": RAW_CATALOG,
                                "read_only": True,
                            }
                        ],
                    }
                },
            }
        }

    def render_task_config(self, config: dict[str, Any], namespace: Namespace) -> dict[str, Any]:
        out = dict(config)
        out["duckdb"] = {
            "config": {
                "database": namespace.details["sandbox_path"],
                "raw_database": namespace.details["sandbox_raw_path"],
                "raw_schema": namespace.raw_schema,
                "models_schema": namespace.models_schema,
            }
        }
        return out

    def sandbox_mounts(self, namespace: Namespace) -> list[Mount]:
        return [Mount(Path(namespace.details["raw_dir"]), SANDBOX_RAW_DIR, read_only=True)]
