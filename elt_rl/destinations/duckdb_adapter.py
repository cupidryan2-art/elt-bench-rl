"""DuckDB destination: one database file per rollout.

Layout on the host::

    <root>/<rollout_id>/warehouse.duckdb      # raw + analytics schemas

The folder ``<root>/<rollout_id>/`` is bind-mounted into that rollout's sandbox
at ``/warehouse`` (and nothing else is), so dbt inside the sandbox writes to the
rollout's own file. Host-side code (EL backend, sql_query, grader) opens the
same file with short-lived connections; tools run sequentially, so the host and
the sandbox never hold the file at the same time during a rollout.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import duckdb

from elt_rl.destinations.base import (
    DestinationAdapter,
    Mount,
    Namespace,
    QueryResult,
    TableData,
    check_rollout_id,
)
from elt_rl.destinations.sql_guard import check_readonly_sql

DB_FILENAME = "warehouse.duckdb"
SANDBOX_WAREHOUSE_DIR = "/warehouse"
RAW_SCHEMA = "raw"
MODELS_SCHEMA = "analytics"
_MARKER = ".elt_rl_namespace"


def default_root() -> Path:
    env = os.environ.get("ELT_RL_WAREHOUSE_ROOT")
    return Path(env) if env else Path(tempfile.gettempdir()) / "elt_rl_warehouses"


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
            database=str(host_dir / DB_FILENAME),
            raw_schema=RAW_SCHEMA,
            models_schema=MODELS_SCHEMA,
            details={
                "host_dir": str(host_dir),
                "sandbox_path": f"{SANDBOX_WAREHOUSE_DIR}/{DB_FILENAME}",
                "catalog": Path(DB_FILENAME).stem,
            },
        )

    def create_namespace(self, rollout_id: str) -> Namespace:
        ns = self.namespace_for(rollout_id)
        host_dir = Path(ns.details["host_dir"])
        if host_dir.exists():
            raise FileExistsError(f"namespace {rollout_id} already exists")
        host_dir.mkdir(parents=True)
        # World-writable so the sandbox user (any uid) can create the WAL file next
        # to the database; the folder is private to this rollout anyway.
        host_dir.chmod(0o777)
        (host_dir / _MARKER).write_text(rollout_id)
        con = duckdb.connect(ns.database)
        try:
            con.execute(f"CREATE SCHEMA {RAW_SCHEMA}")
            con.execute(f"CREATE SCHEMA {MODELS_SCHEMA}")
        finally:
            con.close()
        Path(ns.database).chmod(0o666)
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
    def _connect_ro(self, namespace: Namespace) -> duckdb.DuckDBPyConnection:
        # Never create a database as a side effect (the agent may have deleted it).
        if not Path(namespace.database).is_file():
            raise FileNotFoundError(f"warehouse file missing: {namespace.database}")
        # Opening read-only fails if a WAL is pending; fall back to a normal
        # open (replays the WAL) and then lock down external access.
        try:
            return duckdb.connect(
                namespace.database, read_only=True, config={"enable_external_access": False}
            )
        except duckdb.Error:
            con = duckdb.connect(namespace.database)
            con.execute("CHECKPOINT")
            con.close()
            return duckdb.connect(
                namespace.database, read_only=True, config={"enable_external_access": False}
            )

    def connect_for_load(self, namespace: Namespace) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(namespace.database)

    # --- inspection ----------------------------------------------------------
    def _resolve_table(
        self, con: duckdb.DuckDBPyConnection, schema: str, table: str
    ) -> tuple[str, str] | None:
        rows = con.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE lower(table_schema) = lower(?) AND lower(table_name) = lower(?)",
            [schema, table],
        ).fetchall()
        if not rows:
            return None
        exact = [r for r in rows if r[1] == table]
        return exact[0] if exact else rows[0]

    def list_tables(self, namespace: Namespace, schema: str) -> list[str]:
        con = self._connect_ro(namespace)
        try:
            return sorted(
                r[0]
                for r in con.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE lower(table_schema) = lower(?)",
                    [schema],
                ).fetchall()
            )
        finally:
            con.close()

    def row_count(self, namespace: Namespace, schema: str, table: str) -> int | None:
        con = self._connect_ro(namespace)
        try:
            resolved = self._resolve_table(con, schema, table)
            if resolved is None:
                return None
            s, t = resolved
            return con.execute(f'SELECT count(*) FROM "{s}"."{t}"').fetchone()[0]
        finally:
            con.close()

    def fetch_table(self, namespace: Namespace, schema: str, table: str) -> TableData | None:
        con = self._connect_ro(namespace)
        try:
            resolved = self._resolve_table(con, schema, table)
            if resolved is None:
                return None
            s, t = resolved
            cur = con.execute(f'SELECT * FROM "{s}"."{t}"')
            cols = [d[0] for d in cur.description]
            return TableData(columns=cols, rows=cur.fetchall())
        finally:
            con.close()

    # --- agent-facing --------------------------------------------------------
    def run_readonly_sql(
        self, namespace: Namespace, sql: str, max_rows: int = 50, timeout_s: float = 30.0
    ) -> QueryResult:
        catalog = namespace.details["catalog"]
        check_readonly_sql(
            sql,
            dialect=self.sql_dialect,
            allowed_schemas=[
                namespace.raw_schema,
                namespace.models_schema,
                "information_schema",
                "main",
                "pg_catalog",
            ],
            allowed_catalogs=[catalog, "system", "temp"],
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
                    }
                },
            }
        }

    def render_task_config(self, config: dict[str, Any], namespace: Namespace) -> dict[str, Any]:
        out = dict(config)
        out["duckdb"] = {
            "config": {
                "database": namespace.details["sandbox_path"],
                "raw_schema": namespace.raw_schema,
                "models_schema": namespace.models_schema,
            }
        }
        return out

    def sandbox_mounts(self, namespace: Namespace) -> list[Mount]:
        return [Mount(Path(namespace.details["host_dir"]), SANDBOX_WAREHOUSE_DIR, read_only=False)]
