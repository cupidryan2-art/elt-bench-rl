"""Destination (warehouse) adapter interface.

Everything warehouse-specific lives behind :class:`DestinationAdapter`; the env,
tools, EL backends and grader only talk to this interface. Adding a warehouse
means implementing one subclass (see README "How to add a new warehouse").
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_ROLLOUT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,62}$")


def check_rollout_id(rollout_id: str) -> str:
    """Rollout ids end up in schema names, paths and container names: keep them boring."""
    if not _ROLLOUT_ID_RE.match(rollout_id):
        raise ValueError(f"invalid rollout id {rollout_id!r} (want [a-z0-9_], max 63 chars)")
    return rollout_id


@dataclass(frozen=True)
class Mount:
    """A host path the sandbox must mount for the agent to reach its namespace."""

    host_path: Path
    container_path: str
    read_only: bool = False


@dataclass(frozen=True)
class Namespace:
    """One rollout's private slice of the warehouse.

    ``raw_schema`` receives EL output, ``models_schema`` receives dbt models.
    Nothing in a namespace is shared with another rollout.
    """

    rollout_id: str
    database: str
    raw_schema: str
    models_schema: str
    # Adapter-specific details (e.g. DuckDB host file path, sandbox path).
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TableData:
    columns: list[str]
    rows: list[tuple[Any, ...]]


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool = False


class ReadOnlyViolation(ValueError):
    """Raised when a sql_query statement is not a read-only query on the namespace."""


class DestinationAdapter(ABC):
    """Abstract warehouse adapter. One instance may serve many rollouts."""

    name: str = "abstract"
    sql_dialect: str = "ansi"

    # --- namespace lifecycle -------------------------------------------------
    @abstractmethod
    def create_namespace(self, rollout_id: str) -> Namespace:
        """Create an empty raw + models schema owned by ``rollout_id``."""

    @abstractmethod
    def drop_namespace(self, namespace: Namespace) -> None:
        """Delete everything in the namespace. Must be idempotent."""

    @abstractmethod
    def list_namespaces(self) -> list[str]:
        """Rollout ids of namespaces that currently exist (leak checks)."""

    def cleanup(self) -> None:
        """Drop every namespace this adapter can see. Idempotent."""
        for rid in self.list_namespaces():
            self.drop_namespace(self.namespace_for(rid))

    @abstractmethod
    def namespace_for(self, rollout_id: str) -> Namespace:
        """Rebuild the Namespace handle of an existing rollout id."""

    # --- inspection (host side, trusted) ------------------------------------
    @abstractmethod
    def list_tables(self, namespace: Namespace, schema: str) -> list[str]: ...

    @abstractmethod
    def row_count(self, namespace: Namespace, schema: str, table: str) -> int | None:
        """Row count, or None if the table does not exist (case-insensitive name)."""

    @abstractmethod
    def fetch_table(self, namespace: Namespace, schema: str, table: str) -> TableData | None:
        """All rows of a table, or None if it does not exist (case-insensitive name)."""

    # --- agent-facing --------------------------------------------------------
    @abstractmethod
    def run_readonly_sql(
        self, namespace: Namespace, sql: str, max_rows: int = 50, timeout_s: float = 30.0
    ) -> QueryResult:
        """Run one read-only statement restricted to ``namespace``.

        Must raise :class:`ReadOnlyViolation` for writes, DDL, multiple statements
        and references outside the namespace.
        """

    @abstractmethod
    def dbt_profile_for(self, namespace: Namespace) -> dict[str, Any]:
        """profiles.yml content (profile ``elt``) that writes models to the namespace."""

    @abstractmethod
    def render_task_config(self, config: dict[str, Any], namespace: Namespace) -> dict[str, Any]:
        """Return config.yaml with the destination block pointed at the namespace."""

    def sandbox_mounts(self, namespace: Namespace) -> list[Mount]:
        """Host paths the sandbox needs (DuckDB: the rollout's database folder)."""
        return []

    # --- write path used by EL backends --------------------------------------
    @abstractmethod
    def connect_for_load(self, namespace: Namespace) -> Any:
        """A writable connection to the namespace for an EL backend (host side)."""
