"""SnowflakeAdapter against a fake connector (no credentials, no network)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from elt_rl.destinations.base import ReadOnlyViolation
from elt_rl.destinations.snowflake_adapter import (
    SANDBOX_KEY_PATH,
    SnowflakeAdapter,
    SnowflakeConfigError,
    SnowflakeSettings,
    schema_for_rollout,
)
from elt_rl.env import ARTIFACT_EXCLUDES, submitted_artifacts


@pytest.fixture(scope="module")
def key_file(tmp_path_factory) -> Path:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    p = tmp_path_factory.mktemp("sf") / "rsa_key.p8"
    p.write_bytes(pem)
    return p


class FakeCursor:
    def __init__(self, con: FakeConnection):
        self.con = con
        self.description: list[tuple[str, ...]] | None = None
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: Any = None) -> FakeCursor:
        self.con.log.append((sql, params))
        self.description, self._rows = self.con.answer(sql, params)
        return self

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def fetchmany(self, n: int):
        return list(self._rows[:n])

    def close(self) -> None:
        pass


class FakeConnection:
    def __init__(self, kwargs: dict[str, Any], tables: dict[tuple[str, str], Any], log: list):
        self.kwargs = kwargs
        self.tables = tables
        self.log = log
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def close(self) -> None:
        self.closed = True

    def answer(self, sql: str, params: Any):
        s = sql.strip().upper()
        if s.startswith("SHOW DATABASES"):
            return [("created_on",), ("name",)], [
                ("t", "ELTRL_TRAINS_0123456789"),
                ("t", "ELTRL_BAD-NAME"),
                ("t", "ELTRL_"),
            ]
        if "INFORMATION_SCHEMA.TABLES" in s:
            schema = params[0]
            names = sorted(t for (sc, t) in self.tables if sc == schema)
            if len(params) > 1:
                names = [n for n in names if n.lower() == params[1].lower()]
            return [("TABLE_NAME",)], [(n,) for n in names]
        if s.startswith("SELECT COUNT(*)"):
            key = self._key(sql)
            return [("COUNT(*)",)], [(len(self.tables[key][1]),)]
        if s.startswith("SELECT * FROM"):
            cols, rows = self.tables[self._key(sql)]
            return [(c,) for c in cols], rows
        if s.startswith("SELECT"):
            return [("X",)], [(i,) for i in range(100)]
        return None, []

    @staticmethod
    def _key(sql: str) -> tuple[str, str]:
        parts = sql.split("FROM", 1)[1].strip().split(".")
        return parts[1].strip('"'), parts[2].strip('"')


@pytest.fixture
def fake(key_file):
    log: list = []
    conns: list[FakeConnection] = []
    tables = {
        ("TRAINS", "CARS"): (
            ["ID", "LEN", "_AIRBYTE_RAW_ID", "_AIRBYTE_EXTRACTED_AT"],
            [(Decimal("1"), "short", "a", "t"), (Decimal("2"), "long", "b", "t")],
        )
    }

    def connect(**kwargs):
        c = FakeConnection(kwargs, tables, log)
        conns.append(c)
        return c

    settings = SnowflakeSettings(account="MYORG-MYACCT", private_key_path=key_file)
    return SnowflakeAdapter(settings, connect=connect), log, conns


def test_settings_validation(tmp_path, key_file):
    with pytest.raises(SnowflakeConfigError, match="fill in"):
        SnowflakeSettings(account="FILL_ME-IN")
    with pytest.raises(SnowflakeConfigError, match="not a URL"):
        SnowflakeSettings(account="myorg-acct.snowflakecomputing.com")
    with pytest.raises(SnowflakeConfigError, match="upper-case"):
        SnowflakeSettings(account="A-B", role="lower")
    with pytest.raises(SnowflakeConfigError, match="not found"):
        SnowflakeSettings.load(tmp_path / "missing.yaml")
    cfg = tmp_path / "snowflake.yaml"
    cfg.write_text(yaml.safe_dump({"account": "MYORG-MY_ACCT", "private_key_path": str(key_file)}))
    s = SnowflakeSettings.load(cfg)
    assert s.host == "myorg-my-acct.snowflakecomputing.com"
    assert s.private_key_der().startswith(b"0\x82")  # DER SEQUENCE
    cfg.write_text(yaml.safe_dump({"account": "A-B", "password": "x"}))
    with pytest.raises(SnowflakeConfigError, match="unknown keys"):
        SnowflakeSettings.load(cfg)


def test_namespace_layout(fake):
    adapter, log, conns = fake
    assert schema_for_rollout("trains_0123456789") == "TRAINS"
    assert schema_for_rollout("trains_0123456789_replay") == "TRAINS"
    assert schema_for_rollout("app_store_abcdef0123") == "APP_STORE"
    ns = adapter.create_namespace("trains_0123456789")
    assert ns.database == "ELTRL_TRAINS_0123456789"
    assert ns.raw_schema == ns.models_schema == "TRAINS"
    assert [sql for sql, _ in log] == [
        'CREATE DATABASE "ELTRL_TRAINS_0123456789"',
        'CREATE SCHEMA "ELTRL_TRAINS_0123456789"."TRAINS"',
    ]
    kw = conns[0].kwargs
    assert kw["account"] == "MYORG-MYACCT" and kw["user"] == "ELT_RL_SVC"
    assert isinstance(kw["private_key"], bytes) and "password" not in kw
    assert all(c.closed for c in conns)
    adapter.drop_namespace(ns)
    assert log[-1][0] == 'DROP DATABASE IF EXISTS "ELTRL_TRAINS_0123456789"'
    assert adapter.list_namespaces() == ["trains_0123456789"]
    with pytest.raises(ValueError):
        adapter.namespace_for("Bad Id")
    other = ns.__class__("x", "PROD_DB", "S", "S")
    with pytest.raises(ValueError, match="refusing"):
        adapter.drop_namespace(other)


def test_inspection_and_fingerprint(fake):
    adapter, _, _ = fake
    ns = adapter.namespace_for("trains_0123456789")
    assert adapter.list_tables(ns, "TRAINS") == ["CARS"]
    assert adapter.row_count(ns, "TRAINS", "cars") == 2
    assert adapter.row_count(ns, "TRAINS", "missing") is None
    data = adapter.fetch_table(ns, "TRAINS", "Cars")
    assert data is not None and data.columns[:2] == ["ID", "LEN"]
    fp = adapter.table_fingerprint(ns, "TRAINS", "cars")
    assert fp is not None and fp.rows == 2 and fp.columns == ("id", "len")


def test_readonly_sql(fake):
    adapter, log, conns = fake
    ns = adapter.namespace_for("trains_0123456789")
    res = adapter.run_readonly_sql(ns, "select x from cars", max_rows=5, timeout_s=7)
    assert len(res.rows) == 5 and res.truncated
    assert conns[-1].kwargs["database"] == ns.database
    assert conns[-1].kwargs["schema"] == "TRAINS"
    assert "STATEMENT_TIMEOUT_IN_SECONDS = 7" in log[-2][0]
    n = len(log)
    for bad in (
        "drop table cars",
        "select 1; select 2",
        "select * from OTHER_DB.TRAINS.cars",
        "select * from ELTRL_TRAINS_0123456789.OTHER.cars",
        "create table t as select 1",
        "insert into cars values (1)",
    ):
        with pytest.raises(ReadOnlyViolation):
            adapter.run_readonly_sql(ns, bad)
    assert len(log) == n  # rejected before any connection
    adapter.run_readonly_sql(ns, "select x from ELTRL_TRAINS_0123456789.TRAINS.cars")


def test_profile_config_and_airbyte(fake, key_file):
    adapter, _, _ = fake
    ns = adapter.namespace_for("trains_0123456789")
    out = adapter.dbt_profile_for(ns)["elt"]["outputs"]["dev"]
    assert out["type"] == "snowflake" and out["private_key_path"] == SANDBOX_KEY_PATH
    assert out["database"] == ns.database and out["schema"] == "TRAINS"
    assert "password" not in out
    official = {
        "snowflake": {"config": {"database": "trains", "password": "Snowflake@123"}},
        "duckdb": {"x": 1},
        "flat_files": [],
    }
    cfg = adapter.render_task_config(official, ns)
    sf = cfg["snowflake"]["config"]
    assert "password" not in sf and "duckdb" not in cfg
    assert sf["database"] == ns.database and sf["schema"] == "TRAINS"
    assert sf["host"] == "myorg-myacct.snowflakecomputing.com"
    files = adapter.sandbox_files(ns)
    assert files == {".snowflake/rsa_key.p8": key_file.read_bytes()}
    assert adapter.egress_hosts() == ("myorg-myacct.snowflakecomputing.com:443",)
    defn, conf = adapter.airbyte_destination(ns)
    assert defn == "424892c4-daac-4491-b35d-c6688ba547ba"
    assert conf["credentials"]["auth_type"] == "Key Pair Authentication"
    assert conf["credentials"]["private_key"].startswith("-----BEGIN PRIVATE KEY-----")
    assert conf["database"] == ns.database and conf["schema"] == "TRAINS"


def test_key_file_never_an_artifact():
    assert ".snowflake" in ARTIFACT_EXCLUDES
    files = {
        ".snowflake/rsa_key.p8": b"k",
        "elt/main.tf": b"tf",
        "elt/dbt/dbt_project.yml": b"p",
        ".dbt/profiles.yml": b"x",
    }
    kept = set(submitted_artifacts(files, "elt/main.tf"))
    assert kept == {"elt/main.tf", "elt/dbt/dbt_project.yml"}


def test_keygen_sql_and_gold_terraform(fake):
    from elt_rl.official import snowflake_keygen as kg
    from elt_rl.official.gold import render_terraform, terraform_values

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    sql = kg.render_sql(pub, credit_quota=5)
    body = kg.public_key_body(pub)
    assert f"RSA_PUBLIC_KEY = '{body}'" in sql and "-----" not in body
    assert kg.public_key_fingerprint(pub).startswith("SHA256:") and "{{" not in sql
    for needle in (
        "TYPE = SERVICE",
        "WAREHOUSE_SIZE = XSMALL",
        "AUTO_SUSPEND = 60",
        "AUTO_RESUME = TRUE",
        "CREDIT_QUOTA = 5",
        "ON 100 PERCENT DO SUSPEND",
        "GRANT CREATE DATABASE ON ACCOUNT TO ROLE ELT_RL_ROLE",
    ):
        assert needle in sql
    assert "PASSWORD" not in sql.upper().replace("NO PASSWORD", "")

    adapter, _, _ = fake
    ns = adapter.namespace_for("trains_0123456789")
    config = adapter.render_task_config(
        {
            "Airbyte": {
                "config": {
                    "server_url": "http://a/",
                    "username": "agent",
                    "password": "p",
                    "workspace_id": "w",
                    "name_prefix": "rl_x_",
                    "snowflake_definition_id": "424892c4-daac-4491-b35d-c6688ba547ba",
                }
            },
            "flat_files": [{"table": "train", "path": "https://example.invalid/t.csv"}],
            "snowflake": {"config": {"password": "x"}},
        },
        ns,
    )
    tf = render_terraform("trains", terraform_values(config, {}), "snowflake")
    dest = tf["elt/destination_snowflake.tf"]
    assert f'database  = "{ns.database}"' in dest
    assert f'file("{SANDBOX_KEY_PATH}")' in dest
    assert "elt/destination_postgres.tf" not in tf
