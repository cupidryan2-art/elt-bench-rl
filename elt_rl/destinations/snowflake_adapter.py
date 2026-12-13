"""Snowflake destination (Phase 4, credentialed rollouts).

Layout (mirrors the official ELT-Bench layout ``<database>.<task>``, one schema
holding raw and model tables):

* one DATABASE per rollout, ``ELTRL_<ROLLOUT_ID>`` (upper case: Snowflake folds
  unquoted identifiers), so dropping the namespace is a single
  ``DROP DATABASE IF EXISTS`` that also removes Airbyte's ``AIRBYTE_INTERNAL``
  schema inside it;
* one SCHEMA inside it, the task name in upper case (``TRAINS``), which is both
  ``raw_schema`` and ``models_schema``.

Authentication is key-pair only, for a ``TYPE = SERVICE`` user (service users
cannot log in with a password and are not subject to MFA). The same user and key
are used by the host (create / drop / grade), by dbt-snowflake in the sandbox
(``private_key_path``) and by the Airbyte Snowflake destination
(``credentials.private_key``). Settings live in ``config/snowflake.yaml``
(gitignored; template ``config/snowflake.example.yaml``) and the private key in
``secrets/snowflake_rsa_key.p8`` (gitignored, mode 600).

Residual risk (documented in docs/reward_hacking.md): the agent holds the key of a
role that can create and drop ``ELTRL_*`` databases, so it could touch another
rollout's database. The egress proxy limits *where* it can connect, not *what* the
role can do there; a per-rollout role/user is the upgrade path.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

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

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "snowflake.yaml"
SANDBOX_KEY_PATH = "/workspace/.snowflake/rsa_key.p8"
_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-.]*$")
_IDENT_RE = re.compile(r"^[A-Z][A-Z0-9_$]*$")
_ROLLOUT_SUFFIX = re.compile(r"_[0-9a-f]{10}(?:_[a-z0-9_]*)?$")
PLACEHOLDER_ACCOUNT = "FILL_ME-IN"
REVOCATION_MODES = ("ENABLED", "ADVISORY", "DISABLED")


class SnowflakeConfigError(RuntimeError):
    """config/snowflake.yaml or the private key is missing or incomplete."""


@dataclass(frozen=True)
class SnowflakeSettings:
    account: str  # account identifier, ORGNAME-ACCOUNTNAME
    user: str = "ELT_RL_SVC"
    role: str = "ELT_RL_ROLE"
    warehouse: str = "ELT_RL_WH"
    private_key_path: Path = REPO_ROOT / "secrets" / "snowflake_rsa_key.p8"
    database_prefix: str = "ELTRL_"
    # Extra host:port the credentialed sandbox may reach besides the account host:
    # the CRL distribution points of the certificate chains (port 80) and the stage
    # host large query results are downloaded from (port 443). Account / region
    # specific: `python -m elt_rl.official snowflake-egress` discovers them.
    extra_egress_hosts: tuple[str, ...] = field(default_factory=tuple)
    # Certificate revocation checks (connector 5.x: CRLs; dbt `revocation_check_mode`):
    # ENABLED fails closed, ADVISORY fails open, DISABLED skips them.
    revocation_check_mode: str = "ENABLED"
    login_timeout_s: int = 30

    def __post_init__(self) -> None:
        if not self.account or self.account == PLACEHOLDER_ACCOUNT:
            raise SnowflakeConfigError(
                "config/snowflake.yaml: fill in `account` (Snowsight > account menu > "
                "View account details > Account identifier)"
            )
        if not _ACCOUNT_RE.match(self.account) or ".snowflakecomputing" in self.account:
            raise SnowflakeConfigError(
                f"account {self.account!r}: give the identifier (ORGNAME-ACCOUNTNAME), not a URL"
            )
        for name in ("user", "role", "warehouse"):
            if not _IDENT_RE.match(getattr(self, name)):
                value = getattr(self, name)
                raise SnowflakeConfigError(f"{name} {value!r}: want an upper-case identifier")
        if not _IDENT_RE.match(self.database_prefix.rstrip("_") or "X"):
            raise SnowflakeConfigError(f"bad database_prefix {self.database_prefix!r}")
        if self.revocation_check_mode not in REVOCATION_MODES:
            raise SnowflakeConfigError(
                f"revocation_check_mode {self.revocation_check_mode!r}: want one of "
                f"{', '.join(REVOCATION_MODES)}"
            )
        for entry in self.extra_egress_hosts:
            host, _, port = str(entry).rpartition(":")
            if not host or not port.isdigit():
                raise SnowflakeConfigError(f"extra_egress_hosts entry {entry!r}: want host:port")

    @property
    def host(self) -> str:
        """Account URL host. Underscores in the account name become hyphens in URLs."""
        return f"{self.account.lower().replace('_', '-')}.snowflakecomputing.com"

    @classmethod
    def load(cls, path: Path | None = None) -> SnowflakeSettings:
        path = Path(path or DEFAULT_CONFIG)
        if not path.is_file():
            raise SnowflakeConfigError(
                f"{path} not found (copy config/snowflake.example.yaml and fill in `account`)"
            )
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise SnowflakeConfigError(f"{path}: expected a mapping")
        known = {
            "account",
            "user",
            "role",
            "warehouse",
            "private_key_path",
            "database_prefix",
            "extra_egress_hosts",
            "revocation_check_mode",
            "login_timeout_s",
        }
        unknown = set(raw) - known
        if unknown:
            raise SnowflakeConfigError(f"{path}: unknown keys {sorted(unknown)}")
        kwargs: dict[str, Any] = {k: v for k, v in raw.items() if v is not None}
        if "account" in kwargs:
            kwargs["account"] = str(kwargs["account"]).strip()
        if "private_key_path" in kwargs:
            p = Path(kwargs["private_key_path"]).expanduser()
            kwargs["private_key_path"] = p if p.is_absolute() else REPO_ROOT / p
        if "extra_egress_hosts" in kwargs:
            kwargs["extra_egress_hosts"] = tuple(str(h) for h in kwargs["extra_egress_hosts"])
        if "revocation_check_mode" in kwargs:
            kwargs["revocation_check_mode"] = str(kwargs["revocation_check_mode"]).upper()
        return cls(**kwargs)

    def private_key_pem(self) -> bytes:
        if not self.private_key_path.is_file():
            raise SnowflakeConfigError(f"private key {self.private_key_path} not found")
        return self.private_key_path.read_bytes()

    def private_key_der(self) -> bytes:
        """PKCS#8 DER bytes, the form snowflake-connector-python takes as ``private_key``."""
        from cryptography.hazmat.primitives import serialization

        key = serialization.load_pem_private_key(self.private_key_pem(), password=None)
        return key.private_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )


def _q(ident: str) -> str:
    """Quote an identifier (always upper case here, so quoting keeps it as is)."""
    return '"' + ident.replace('"', '""') + '"'


def schema_for_rollout(rollout_id: str) -> str:
    """Task schema from a rollout id ``<task stem>_<10 hex>[_<suffix>]``
    (env.new_rollout_id; replays append a suffix)."""
    stem = _ROLLOUT_SUFFIX.sub("", rollout_id)
    return (stem or "ELT").upper()


class SnowflakeAdapter(DestinationAdapter):
    name = "snowflake"
    sql_dialect = "snowflake"

    def __init__(
        self,
        settings: SnowflakeSettings | None = None,
        *,
        schema: str | None = None,
        connect: Any = None,
    ) -> None:
        """``schema`` fixes the task schema (default: derived from the rollout id);
        ``connect`` replaces ``snowflake.connector.connect`` (tests)."""
        self.settings = settings or SnowflakeSettings.load()
        self._schema = schema.upper() if schema else None
        self._connect_fn = connect

    # --- connections -------------------------------------------------------------
    def _connect(self, database: str | None = None, schema: str | None = None) -> Any:
        s = self.settings
        connect = self._connect_fn
        if connect is None:
            import snowflake.connector

            connect = snowflake.connector.connect
        kwargs: dict[str, Any] = {
            "account": s.account,
            "user": s.user,
            "role": s.role,
            "warehouse": s.warehouse,
            "private_key": s.private_key_der(),
            "login_timeout": s.login_timeout_s,
            "client_session_keep_alive": False,
            "application": "elt_rl",
            "crl_check_mode": s.revocation_check_mode,
            # No cloud-metadata probes (169.254.169.254 etc.): key-pair auth needs none.
            "platform_detection_timeout_seconds": 0.0,
            "enable_server_session_keep_alive_auto_detection": False,
        }
        if database:
            kwargs["database"] = database
        if schema:
            kwargs["schema"] = schema
        return connect(**kwargs)

    @contextlib.contextmanager
    def _cursor(self, database: str | None = None, schema: str | None = None) -> Iterator[Any]:
        con = self._connect(database, schema)
        try:
            cur = con.cursor()
            try:
                yield cur
            finally:
                cur.close()
        finally:
            con.close()

    # --- namespaces ----------------------------------------------------------------
    def namespace_for(self, rollout_id: str) -> Namespace:
        check_rollout_id(rollout_id)
        database = f"{self.settings.database_prefix}{rollout_id.upper()}"
        schema = self._schema or schema_for_rollout(rollout_id)
        return Namespace(
            rollout_id=rollout_id,
            database=database,
            raw_schema=schema,
            models_schema=schema,
            details={"account": self.settings.account},
        )

    def create_namespace(self, rollout_id: str) -> Namespace:
        ns = self.namespace_for(rollout_id)
        with self._cursor() as cur:
            cur.execute(f"CREATE DATABASE {_q(ns.database)}")
            cur.execute(f"CREATE SCHEMA {_q(ns.database)}.{_q(ns.raw_schema)}")
        return ns

    def drop_namespace(self, namespace: Namespace) -> None:
        if not namespace.database.startswith(self.settings.database_prefix):
            raise ValueError(f"refusing to drop {namespace.database}: not an rl database")
        with self._cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS {_q(namespace.database)}")

    def list_namespaces(self) -> list[str]:
        prefix = self.settings.database_prefix
        with self._cursor() as cur:
            cur.execute(f"SHOW DATABASES STARTS WITH '{prefix}'")
            cols = [d[0].lower() for d in cur.description or []]
            idx = cols.index("name") if "name" in cols else 1
            names = [r[idx] for r in cur.fetchall()]
        out = []
        for n in names:
            rid = n[len(prefix) :].lower()
            if n.startswith(prefix) and rid:
                with contextlib.suppress(ValueError):
                    out.append(check_rollout_id(rid))
        return sorted(out)

    # --- inspection -------------------------------------------------------------------
    def _resolve(self, cur: Any, namespace: Namespace, schema: str, table: str) -> str | None:
        cur.execute(
            f"SELECT table_name FROM {_q(namespace.database)}.information_schema.tables "
            "WHERE table_schema = %s AND lower(table_name) = lower(%s) ORDER BY table_name",
            (schema, table),
        )
        row = cur.fetchone()
        return row[0] if row else None

    def list_tables(self, namespace: Namespace, schema: str) -> list[str]:
        with self._cursor() as cur:
            cur.execute(
                f"SELECT table_name FROM {_q(namespace.database)}.information_schema.tables "
                "WHERE table_schema = %s ORDER BY 1",
                (schema,),
            )
            return [r[0] for r in cur.fetchall()]

    def row_count(self, namespace: Namespace, schema: str, table: str) -> int | None:
        with self._cursor() as cur:
            name = self._resolve(cur, namespace, schema, table)
            if name is None:
                return None
            cur.execute(f"SELECT COUNT(*) FROM {_q(namespace.database)}.{_q(schema)}.{_q(name)}")
            return int(cur.fetchone()[0])

    def fetch_table(self, namespace: Namespace, schema: str, table: str) -> TableData | None:
        with self._cursor() as cur:
            name = self._resolve(cur, namespace, schema, table)
            if name is None:
                return None
            cur.execute(f"SELECT * FROM {_q(namespace.database)}.{_q(schema)}.{_q(name)}")
            cols = [d[0] for d in cur.description or []]
            return TableData(columns=cols, rows=[tuple(r) for r in cur.fetchall()])

    def table_fingerprint(
        self, namespace: Namespace, schema: str, table: str
    ) -> Fingerprint | None:
        data = self.fetch_table(namespace, schema, table)
        return None if data is None else normalized_fingerprint(data.columns, data.rows)

    # --- agent-facing ---------------------------------------------------------------
    def run_readonly_sql(
        self, namespace: Namespace, sql: str, max_rows: int = 50, timeout_s: float = 30.0
    ) -> QueryResult:
        """sqlglot guard (one read-only statement, only this rollout's database and
        schema), then the statement in a session pinned to the namespace with a
        statement timeout. The connector itself refuses multi-statement text
        (MULTI_STATEMENT_COUNT defaults to 1), a second layer behind the guard."""
        check_readonly_sql(
            sql,
            dialect="snowflake",
            allowed_schemas=[namespace.raw_schema, "information_schema"],
            allowed_catalogs=[namespace.database],
        )
        with self._cursor(namespace.database, namespace.raw_schema) as cur:
            cur.execute(
                f"ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = {max(1, int(timeout_s))}"
            )
            cur.execute(sql)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(max_rows + 1)
        return QueryResult(cols, [tuple(r) for r in rows[:max_rows]], len(rows) > max_rows)

    def dbt_profile_for(self, namespace: Namespace) -> dict[str, Any]:
        s = self.settings
        return {
            "elt": {
                "target": "dev",
                "outputs": {
                    "dev": {
                        "type": "snowflake",
                        "account": s.account,
                        "user": s.user,
                        "role": s.role,
                        "warehouse": s.warehouse,
                        "database": namespace.database,
                        "schema": namespace.models_schema,
                        "private_key_path": SANDBOX_KEY_PATH,
                        "threads": 1,
                        "client_session_keep_alive": False,
                        "revocation_check_mode": s.revocation_check_mode,
                    }
                },
            }
        }

    def render_task_config(self, config: dict[str, Any], namespace: Namespace) -> dict[str, Any]:
        """Point config.yaml's snowflake block at the namespace (as the official runner
        does) and swap the password for key-pair fields."""
        s = self.settings
        out = {k: v for k, v in config.items() if k not in ("duckdb", "postgres_destination")}
        out["snowflake"] = {
            "config": {
                "account": s.account,
                "host": s.host,
                "database": namespace.database,
                "schema": namespace.raw_schema,
                "role": s.role,
                "warehouse": s.warehouse,
                "username": s.user,
                "private_key_path": SANDBOX_KEY_PATH,
            }
        }
        return out

    def sandbox_files(self, namespace: Namespace) -> dict[str, bytes]:
        return {SANDBOX_KEY_PATH.removeprefix("/workspace/"): self.settings.private_key_pem()}

    def egress_hosts(self) -> tuple[str, ...]:
        return (f"{self.settings.host}:443", *self.settings.extra_egress_hosts)

    def airbyte_destination(self, namespace: Namespace) -> tuple[str, dict[str, Any]]:
        from elt_rl.el_backends.airbyte_api import SNOWFLAKE_DESTINATION_DEFINITION

        s = self.settings
        return SNOWFLAKE_DESTINATION_DEFINITION, {
            "host": s.host,
            "role": s.role,
            "warehouse": s.warehouse,
            "database": namespace.database,
            "schema": namespace.raw_schema,
            "username": s.user,
            "credentials": {
                "auth_type": "Key Pair Authentication",
                "private_key": s.private_key_pem().decode(),
            },
        }

    def connect_for_load(self, namespace: Namespace) -> Any:
        """Not used by Airbyte (it writes directly); kept for host-side loads/tests."""
        return self._connect(namespace.database, namespace.raw_schema)
