"""Static checks for the agent's ``sql_query`` tool.

This is the first of several layers (the adapter must also open a read-only
connection that cannot reach other namespaces or the host filesystem). It parses
the statement with sqlglot and rejects anything that is not a single read-only
query over the allowed schemas.
"""

from __future__ import annotations

from collections.abc import Iterable

import sqlglot
from sqlglot import exp

from elt_rl.destinations.base import ReadOnlyViolation

_ALLOWED_ROOTS: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, name, None)
        for name in ("Select", "Union", "Intersect", "Except", "Describe", "Show", "Summarize")
    )
    if t is not None
)

_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, name, None)
        for name in (
            "Insert",
            "Update",
            "Delete",
            "Create",
            "Drop",
            "Alter",
            "Merge",
            "Copy",
            "Command",
            "TruncateTable",
            "Set",
            "Pragma",
            "Attach",
            "Detach",
            "Install",
            "Use",
            "Grant",
            "Revoke",
            "Transaction",
            "Commit",
            "Rollback",
            "LoadData",
            "Export",
        )
    )
    if t is not None
)

# Table functions / scalar functions that touch files, other databases or settings.
_FORBIDDEN_FUNCTIONS = {
    "read_csv",
    "read_csv_auto",
    "read_json",
    "read_json_auto",
    "read_json_objects",
    "read_ndjson",
    "read_ndjson_auto",
    "read_parquet",
    "parquet_scan",
    "parquet_metadata",
    "parquet_schema",
    "read_text",
    "read_blob",
    "read_xlsx",
    "glob",
    "sniff_csv",
    "query",
    "query_table",
    "getenv",
    "current_setting",
    "duckdb_settings",
    "duckdb_secrets",
    "duckdb_extensions",
    "duckdb_databases",
    "sqlite_scan",
    "postgres_scan",
    "iceberg_scan",
    "delta_scan",
}


def check_readonly_sql(
    sql: str,
    *,
    dialect: str,
    allowed_schemas: Iterable[str],
    allowed_catalogs: Iterable[str] = (),
) -> exp.Expression:
    """Validate ``sql``; return the parsed statement or raise ReadOnlyViolation."""
    allowed_s = {s.lower() for s in allowed_schemas}
    allowed_c = {c.lower() for c in allowed_catalogs}
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except sqlglot.errors.ParseError as e:
        raise ReadOnlyViolation(f"could not parse SQL: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise ReadOnlyViolation("exactly one SQL statement is allowed")
    stmt = statements[0]
    if not isinstance(stmt, _ALLOWED_ROOTS):
        raise ReadOnlyViolation(
            f"only read-only queries (SELECT/WITH/DESCRIBE) are allowed, got {stmt.key.upper()}"
        )
    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise ReadOnlyViolation(f"{node.key.upper()} is not allowed in sql_query")
        if isinstance(node, exp.Func):
            fname = (node.sql_name() if not isinstance(node, exp.Anonymous) else node.name).lower()
            if fname in _FORBIDDEN_FUNCTIONS:
                raise ReadOnlyViolation(f"function {fname}() is not allowed in sql_query")
        if isinstance(node, exp.Table):
            name = node.name
            if not name and node.this is not None and not isinstance(node.this, exp.Identifier):
                # Table-valued function in FROM: its Func node is checked above.
                continue
            if node.this is not None and isinstance(node.this, exp.Literal):
                raise ReadOnlyViolation("reading files in FROM is not allowed")
            if any(ch in name for ch in "/\\") or name.lower().endswith(
                (".csv", ".json", ".jsonl", ".parquet", ".duckdb", ".db")
            ):
                raise ReadOnlyViolation(f"table {name!r} looks like a file path")
            schema = node.db
            catalog = node.catalog
            if catalog and catalog.lower() not in allowed_c:
                raise ReadOnlyViolation(f"database {catalog!r} is outside your namespace")
            if schema and schema.lower() not in allowed_s:
                raise ReadOnlyViolation(f"schema {schema!r} is outside your namespace")
    return stmt
