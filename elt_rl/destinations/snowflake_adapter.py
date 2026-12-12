"""Snowflake destination (Phase 4 stub).

Not implemented in Phase 1: Phase 1 is credential-free. Every method raises
NotImplementedError; the docstrings say what Phase 4 must build.
"""

from __future__ import annotations

from typing import Any

from elt_rl.destinations.base import DestinationAdapter, Namespace, QueryResult, TableData

_MSG = "SnowflakeAdapter is a Phase 4 stub (credentialed rollouts)"


class SnowflakeAdapter(DestinationAdapter):
    """Snowflake adapter for the official ELT-Bench evaluation path.

    Phase 4 plan:

    * Credentials come from the host environment (never from the task bundle).
      Separate the host admin role (creates / drops schemas, grades) from the
      agent role (``AIRBYTE_ROLE``-like, limited to its own schemas).
    * A namespace is a pair of schemas in the task database, e.g.
      ``<TASK>.R_<ROLLOUT_ID>_RAW`` and ``<TASK>.R_<ROLLOUT_ID>_MODELS`` (upper case;
      Snowflake folds unquoted identifiers). The official evaluator expects
      one schema ``<db>.<task>`` holding both raw and model tables; the official
      score path must therefore either point the evaluator at our schemas or
      copy/alias them (see docs/phase0_recon.md B3/B4).
    * ``sandbox_mounts`` returns nothing; instead the agent gets a dbt profile
      with the agent role's credentials and network egress to Snowflake only.
    """

    name = "snowflake"
    sql_dialect = "snowflake"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(_MSG)

    def create_namespace(self, rollout_id: str) -> Namespace:
        """CREATE SCHEMA for raw and models, GRANT them to the agent role."""
        raise NotImplementedError(_MSG)

    def drop_namespace(self, namespace: Namespace) -> None:
        """DROP SCHEMA ... CASCADE for both schemas (idempotent: IF EXISTS)."""
        raise NotImplementedError(_MSG)

    def list_namespaces(self) -> list[str]:
        """SHOW SCHEMAS LIKE 'R\\_%' and parse rollout ids (for leak checks)."""
        raise NotImplementedError(_MSG)

    def namespace_for(self, rollout_id: str) -> Namespace:
        raise NotImplementedError(_MSG)

    def list_tables(self, namespace: Namespace, schema: str) -> list[str]:
        """information_schema.tables in the namespace schema (case-folded)."""
        raise NotImplementedError(_MSG)

    def row_count(self, namespace: Namespace, schema: str, table: str) -> int | None:
        """SELECT COUNT(*) with quoted, upper-cased identifiers; None if missing."""
        raise NotImplementedError(_MSG)

    def fetch_table(self, namespace: Namespace, schema: str, table: str) -> TableData | None:
        """Fetch all rows via the admin connection (cursor.fetch_pandas_all or fetchall)."""
        raise NotImplementedError(_MSG)

    def run_readonly_sql(
        self, namespace: Namespace, sql: str, max_rows: int = 50, timeout_s: float = 30.0
    ) -> QueryResult:
        """check_readonly_sql(dialect='snowflake') + a read-only role scoped to the
        namespace + STATEMENT_TIMEOUT_IN_SECONDS."""
        raise NotImplementedError(_MSG)

    def dbt_profile_for(self, namespace: Namespace) -> dict[str, Any]:
        """dbt-snowflake profile ``elt`` targeting the models schema with the agent role."""
        raise NotImplementedError(_MSG)

    def render_task_config(self, config: dict[str, Any], namespace: Namespace) -> dict[str, Any]:
        """Rewrite config.yaml's snowflake block: database / schema = namespace raw schema
        (mirrors the official runner, E:agents/claude_agent/run.py:L459-L474)."""
        raise NotImplementedError(_MSG)

    def connect_for_load(self, namespace: Namespace) -> Any:
        """Not used with Airbyte (Airbyte writes directly); needed only for local loads."""
        raise NotImplementedError(_MSG)
