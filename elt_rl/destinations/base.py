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


@dataclass(frozen=True)
class Fingerprint:
    """Order-insensitive content summary of a table: row count, a multiset hash of
    its rows (sum of per-row hashes, so duplicates count) and its column signature."""

    rows: int
    content_hash: str
    columns: tuple[str, ...]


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
        """Host paths the sandbox needs. Must be read-only: the sandbox never gets a
        writable host path (DuckDB: the rollout's raw database folder, read-only)."""
        return []

    def sandbox_files(self, namespace: Namespace) -> dict[str, bytes]:
        """Extra files written into /workspace when the sandbox starts (paths relative
        to /workspace), e.g. a warehouse key file. Never captured as artifacts."""
        return {}

    def egress_hosts(self) -> tuple[str, ...]:
        """host:port the sandbox must reach in credentialed mode (cloud warehouses)."""
        return ()

    # --- warehouse state that lives inside the sandbox -----------------------
    # A local warehouse whose models database is written by dbt inside the sandbox
    # keeps that database in a size-limited tmpfs of the sandbox (not on a host
    # mount), and the host works on snapshots pulled with these hooks. Cloud
    # warehouses return None / {} and need none of this.
    def sandbox_state_dir(self, namespace: Namespace) -> str | None:
        """Sandbox folder (a tmpfs) holding the agent-writable warehouse files."""
        return None

    def sandbox_state_names(self, namespace: Namespace) -> list[str]:
        """File names in :meth:`sandbox_state_dir` that make up the warehouse state."""
        return []

    def initial_sandbox_state(self, namespace: Namespace) -> dict[str, bytes]:
        """Files to put into :meth:`sandbox_state_dir` when the sandbox starts."""
        return {}

    def store_sandbox_state(self, namespace: Namespace, files: dict[str, bytes]) -> None:
        """Store a snapshot pulled from the sandbox (names missing from ``files`` are
        removed on the host). The grader and sql_query read the snapshot."""
        return None

    # --- content checks -------------------------------------------------------
    def table_fingerprint(
        self, namespace: Namespace, schema: str, table: str
    ) -> Fingerprint | None:
        """Content fingerprint of a table, or None if it does not exist.

        Raises NotImplementedError when the warehouse has no fingerprint support;
        the grader then falls back to row counts.
        """
        raise NotImplementedError

    # --- Airbyte destination (credentialed / official mode) -------------------
    def airbyte_destination(self, namespace: Namespace) -> tuple[str, dict[str, Any]]:
        """(Airbyte destination definition id, configuration) that loads into the
        namespace's raw schema. Used by the Airbyte backend for host-built
        destinations (tests, gold rollouts) and to check what the agent configured."""
        raise NotImplementedError(f"{self.name} has no Airbyte destination")

    # --- write path used by EL backends --------------------------------------
    @abstractmethod
    def connect_for_load(self, namespace: Namespace) -> Any:
        """A writable host connection to the namespace (raw and models)."""

    def load_session(self, namespace: Namespace) -> Any:
        """Context manager yielding a writable connection for an EL backend.
        Default: :meth:`connect_for_load`, closed on exit."""
        import contextlib

        @contextlib.contextmanager
        def _session():
            con = self.connect_for_load(namespace)
            try:
                yield con
            finally:
                con.close()

        return _session()
