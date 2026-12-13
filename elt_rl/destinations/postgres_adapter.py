"""Local Postgres destination: the credential-free stand-in for Snowflake (Phase 4A).

Used to validate the Airbyte backend and the official-task gold solution without a
cloud account. It is a *test* destination: the agent never gets it in an RL run
(Postgres is not reachable through the HTTP egress proxy).

Namespace = one schema per rollout, ``r_<rollout_id>``, holding raw and model tables
(the official ELT-Bench layout: one ``<db>.<task>`` schema with both), plus
``r_<rollout_id>_ab``, which Airbyte uses for its own raw records
(``raw_data_schema`` of the destination). Dropping the namespace drops both.

Connections come from ``elt_rl.official.services.pg_credentials()`` (password in
``secrets/local_postgres.json``). ``sql_query`` runs the sqlglot guard, then the
statement in a READ ONLY transaction with ``statement_timeout`` and
``search_path`` set to the namespace.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from typing import Any

import psycopg
from psycopg import sql

from elt_rl.destinations.base import (
    DestinationAdapter,
    Fingerprint,
    Namespace,
    QueryResult,
    TableData,
    check_rollout_id,
)
from elt_rl.destinations.fingerprint import normalized_fingerprint
from elt_rl.destinations.sql_guard import check_readonly_sql

PREFIX = "r_"
AIRBYTE_SUFFIX = "_ab"
_NS_RE = re.compile(rf"^{PREFIX}([a-z0-9][a-z0-9_]*)$")


class PostgresAdapter(DestinationAdapter):
    name = "postgres"
    sql_dialect = "postgres"

    def __init__(self, credentials: dict[str, Any] | None = None):
        if credentials is None:
            from elt_rl.official.services import pg_credentials

            credentials = pg_credentials()
        self.creds = credentials

    # --- connections -----------------------------------------------------------
    def _connect(self, autocommit: bool = True) -> psycopg.Connection:
        c = self.creds
        return psycopg.connect(
            host=c["host"],
            port=c["port"],
            dbname=c["database"],
            user=c["username"],
            password=c["password"],
            autocommit=autocommit,
            connect_timeout=10,
        )

    @contextlib.contextmanager
    def _cursor(self) -> Iterator[psycopg.Cursor]:
        with self._connect() as con, con.cursor() as cur:
            yield cur

    # --- namespaces ------------------------------------------------------------------
    def namespace_for(self, rollout_id: str) -> Namespace:
        check_rollout_id(rollout_id)
        schema = f"{PREFIX}{rollout_id}"
        return Namespace(
            rollout_id=rollout_id,
            database=self.creds["database"],
            raw_schema=schema,
            models_schema=schema,
            details={"airbyte_schema": schema + AIRBYTE_SUFFIX},
        )

    def create_namespace(self, rollout_id: str) -> Namespace:
        ns = self.namespace_for(rollout_id)
        with self._cursor() as cur:
            cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(ns.raw_schema)))
        return ns

    def drop_namespace(self, namespace: Namespace) -> None:
        with self._cursor() as cur:
            for s in (namespace.raw_schema, namespace.details["airbyte_schema"]):
                cur.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(s)))

    def list_namespaces(self) -> list[str]:
        with self._cursor() as cur:
            cur.execute("SELECT schema_name FROM information_schema.schemata")
            names = [r[0] for r in cur.fetchall()]
        return sorted(
            m.group(1) for n in names if (m := _NS_RE.match(n)) and not n.endswith(AIRBYTE_SUFFIX)
        )

    # --- inspection --------------------------------------------------------------------
    def _resolve(self, cur: psycopg.Cursor, schema: str, table: str) -> str | None:
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = %s AND lower(table_name) = lower(%s) ORDER BY table_name",
            [schema, table],
        )
        row = cur.fetchone()
        return row[0] if row else None

    def list_tables(self, namespace: Namespace, schema: str) -> list[str]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = %s "
                "ORDER BY 1",
                [schema],
            )
            return [r[0] for r in cur.fetchall()]

    def row_count(self, namespace: Namespace, schema: str, table: str) -> int | None:
        with self._cursor() as cur:
            name = self._resolve(cur, schema, table)
            if name is None:
                return None
            cur.execute(
                sql.SQL("SELECT count(*) FROM {}.{}").format(
                    sql.Identifier(schema), sql.Identifier(name)
                )
            )
            return int(cur.fetchone()[0])

    def fetch_table(self, namespace: Namespace, schema: str, table: str) -> TableData | None:
        with self._cursor() as cur:
            name = self._resolve(cur, schema, table)
            if name is None:
                return None
            cur.execute(
                sql.SQL("SELECT * FROM {}.{}").format(sql.Identifier(schema), sql.Identifier(name))
            )
            cols = [d.name for d in cur.description or []]
            return TableData(columns=cols, rows=[tuple(r) for r in cur.fetchall()])

    def table_fingerprint(
        self, namespace: Namespace, schema: str, table: str
    ) -> Fingerprint | None:
        data = self.fetch_table(namespace, schema, table)
        return None if data is None else normalized_fingerprint(data.columns, data.rows)

    # --- agent-facing ------------------------------------------------------------------
    def run_readonly_sql(
        self, namespace: Namespace, sql_text: str, max_rows: int = 50, timeout_s: float = 30.0
    ) -> QueryResult:
        check_readonly_sql(sql_text, dialect="postgres", allowed_schemas=[namespace.raw_schema])
        with self._connect(autocommit=False) as con, con.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(
                sql.SQL("SET LOCAL statement_timeout = {}").format(
                    sql.Literal(int(timeout_s * 1000))
                )
            )
            cur.execute(
                sql.SQL("SET LOCAL search_path = {}").format(sql.Identifier(namespace.raw_schema))
            )
            cur.execute(sql_text)  # type: ignore[arg-type]
            cols = [d.name for d in cur.description or []]
            rows = cur.fetchmany(max_rows + 1)
            con.rollback()
        return QueryResult(cols, [tuple(r) for r in rows[:max_rows]], len(rows) > max_rows)

    def dbt_profile_for(self, namespace: Namespace) -> dict[str, Any]:
        c = self.creds
        return {
            "elt": {
                "target": "dev",
                "outputs": {
                    "dev": {
                        "type": "postgres",
                        "host": c["host_in_docker"],
                        "port": c["port_in_docker"],
                        "user": c["username"],
                        "password": c["password"],
                        "dbname": c["database"],
                        "schema": namespace.models_schema,
                        "threads": 1,
                    }
                },
            }
        }

    def render_task_config(self, config: dict[str, Any], namespace: Namespace) -> dict[str, Any]:
        out = {k: v for k, v in config.items() if k not in ("snowflake", "duckdb")}
        out["postgres_destination"] = {
            "config": {"database": namespace.database, "schema": namespace.raw_schema}
        }
        return out

    def airbyte_destination(self, namespace: Namespace) -> tuple[str, dict[str, Any]]:
        from elt_rl.el_backends.airbyte_api import POSTGRES_DESTINATION_DEFINITION

        c = self.creds
        return POSTGRES_DESTINATION_DEFINITION, {
            "host": c["host_in_docker"],
            "port": c["port_in_docker"],
            "database": c["database"],
            "schema": namespace.raw_schema,
            "raw_data_schema": namespace.details["airbyte_schema"],
            "username": c["username"],
            "password": c["password"],
            "ssl_mode": {"mode": "disable"},
        }

    def connect_for_load(self, namespace: Namespace) -> psycopg.Connection:
        return self._connect()
