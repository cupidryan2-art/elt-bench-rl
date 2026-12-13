"""Phase 4B units: replay of Airbyte Terraform in a fresh namespace, Snowflake
revocation / egress settings, the credentialed network policy, official scripted
policies and official task loading. No Docker, no network, no credentials."""

from __future__ import annotations

import json

import pytest
import yaml

from elt_rl.destinations.base import Namespace
from elt_rl.destinations.snowflake_adapter import (
    SnowflakeAdapter,
    SnowflakeConfigError,
    SnowflakeSettings,
)
from elt_rl.el_backends.airbyte import (
    AirbyteBackend,
    name_prefix,
    namespace_substitutions,
    rewrite_for_namespace,
)
from elt_rl.el_backends.local_loader import LocalLoaderBackend
from elt_rl.env import OFFICIAL_TASK_PREFIX, ELTEnvConfig, ELTEnvGroupBuilder

RID = "trains_0123456789"


def _bundle(config):
    from elt_rl.tasks.loader import TaskBundle

    return TaskBundle(
        name="trains",
        kind="official",
        config=config,
        config_text=yaml.safe_dump(config),
        data_model_text="",
        data_models=None,
        source_tables=(),
    )


@pytest.fixture
def key_file(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    p = tmp_path / "k.p8"
    p.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return p


@pytest.fixture
def adapter(key_file):
    return SnowflakeAdapter(SnowflakeSettings(account="MYORG-MYACCT", private_key_path=key_file))


TF = """
resource "airbyte_destination_snowflake" "dest" {
  name = "rl_trains_0123456789_snowflake"
  configuration = {
    database  = "ELTRL_TRAINS_0123456789"
    schema    = "TRAINS"
    host      = "myorg-myacct.snowflakecomputing.com"
  }
}
locals { p = "rl_trains_0123456789_" }
resource "airbyte_connection" "cars" { name = "${local.p}cars" }
# lower-case spelling, and an unrelated identifier that merely contains the id
# eltrl_trains_0123456789 / xeltrl_trains_0123456789_other
"""


def test_namespace_substitutions_snowflake(adapter):
    old = adapter.namespace_for(RID)
    new = adapter.namespace_for(f"{RID}_rp")
    pairs = dict(namespace_substitutions(old, new))
    assert pairs["rl_trains_0123456789_"] == "rl_trains_0123456789_rp_"
    assert pairs["ELTRL_TRAINS_0123456789"] == "ELTRL_TRAINS_0123456789_RP"
    assert "TRAINS" not in pairs  # the task schema is the same in both


def test_rewrite_moves_prefix_and_database_only(adapter):
    old = adapter.namespace_for(RID)
    new = adapter.namespace_for(f"{RID}_rp")
    out = rewrite_for_namespace(TF, namespace_substitutions(old, new))
    assert '"rl_trains_0123456789_rp_snowflake"' in out
    assert 'database  = "ELTRL_TRAINS_0123456789_RP"' in out
    assert 'p = "rl_trains_0123456789_rp_"' in out
    assert 'schema    = "TRAINS"' in out
    assert "# eltrl_trains_0123456789_rp /" in out  # case kept
    assert "xeltrl_trains_0123456789_other" in out  # not a whole identifier
    assert "myorg-myacct.snowflakecomputing.com" in out


def test_replay_files_rewrite_terraform_only(adapter):
    old = adapter.namespace_for(RID)
    new = adapter.namespace_for(f"{RID}_rp")
    backend = AirbyteBackend(adapter, client=object())
    sql = b"select * from {{ source('raw', 'cars') }} -- rl_trains_0123456789_"
    arts = {"elt/main.tf": TF.encode(), "elt/dbt/models/m.sql": sql}
    out = backend.replay_files(arts, old, new)
    assert b"ELTRL_TRAINS_0123456789_RP" in out["elt/main.tf"]
    assert out["elt/dbt/models/m.sql"] == sql
    assert backend.has_el_config(arts) and not backend.has_el_config({"elt/x.sql": b""})
    assert backend.replay_apply_command and "terraform apply" in backend.replay_apply_command
    assert backend.replay_needs_task_files


def test_local_loader_replay_hooks_unchanged(tmp_path):
    from elt_rl.destinations.duckdb_adapter import DuckDBAdapter

    b = LocalLoaderBackend(DuckDBAdapter(tmp_path))
    ns = Namespace("a_0123456789", "x", "raw", "analytics")
    arts = {"elt/el_config.yaml": b"streams: []"}
    assert b.replay_files(arts, ns, ns) == arts
    assert b.replay_apply_command is None and not b.replay_needs_task_files
    assert b.has_el_config(arts)


def test_revocation_mode_and_extra_hosts(tmp_path, key_file):
    s = SnowflakeSettings(
        account="MYORG-MYACCT",
        private_key_path=key_file,
        extra_egress_hosts=("crl3.digicert.com:80", "stage.s3.example.com:443"),
    )
    a = SnowflakeAdapter(s)
    assert a.egress_hosts() == (
        "myorg-myacct.snowflakecomputing.com:443",
        "crl3.digicert.com:80",
        "stage.s3.example.com:443",
    )
    ns = a.namespace_for(RID)
    out = a.dbt_profile_for(ns)["elt"]["outputs"]["dev"]
    assert out["revocation_check_mode"] == "ENABLED"
    with pytest.raises(SnowflakeConfigError, match="revocation_check_mode"):
        SnowflakeSettings(account="A-B", private_key_path=key_file, revocation_check_mode="ON")
    with pytest.raises(SnowflakeConfigError, match="host:port"):
        SnowflakeSettings(account="A-B", private_key_path=key_file, extra_egress_hosts=("x",))
    cfg = tmp_path / "s.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "account": "A-B",
                "private_key_path": str(key_file),
                "revocation_check_mode": "advisory",
                "extra_egress_hosts": ["crl4.digicert.com:80"],
            }
        )
    )
    loaded = SnowflakeSettings.load(cfg)
    assert loaded.revocation_check_mode == "ADVISORY"
    assert loaded.extra_egress_hosts == ("crl4.digicert.com:80",)


def test_host_connection_checks_revocation_without_metadata_probes(key_file):
    seen = {}

    class Con:
        def close(self):
            pass

    def connect(**kw):
        seen.update(kw)
        return Con()

    a = SnowflakeAdapter(
        SnowflakeSettings(account="A-B", private_key_path=key_file), connect=connect
    )
    a._connect()
    assert seen["crl_check_mode"] == "ENABLED"
    assert seen["platform_detection_timeout_seconds"] == 0.0


def test_credentialed_policy(adapter):
    from elt_rl.el_backends.airbyte_api import AirbyteCredentials
    from elt_rl.official.tasks import credentialed_policy, render_airbyte_config

    defs = {
        "workspace_id": "ws",
        "custom_api": {"id": "cust"},
        "destination_snowflake": {"id": "sf-def"},
        "destination_postgres": {"id": "pg-def"},
    }
    task = _bundle({"flat_files": [{"table": "train", "path": "https://example.com/t.csv"}]})
    ns = adapter.namespace_for(RID)
    pol = credentialed_policy(task, adapter, ns, defs, AirbyteCredentials("u", "user", "pw"))
    assert pol.mode == "allowlist"
    assert pol.allow_hosts == adapter.egress_hosts()
    assert "bridge" in pol.upstream_networks
    ab = pol.airbyte
    assert ab.name_prefix == name_prefix(ns)
    assert ab.destination_definitions == ("sf-def",)
    assert ab.source_definitions[0] == "cust"
    assert ab.source_urls == ("https://example.com/t.csv",)
    assert "pw" not in json.dumps(ab.env()["AIRBYTE_PREFIX"])
    cfg = render_airbyte_config(task, adapter, ns, defs)
    assert cfg["Airbyte"]["config"]["snowflake_definition_id"] == "sf-def"
    assert cfg["Airbyte"]["config"]["password"] == "set-by-egress-proxy"


def test_official_scripted_policies(adapter):
    from elt_rl.official import gold
    from elt_rl.scripted import official_policy_messages

    if not gold.has_official_gold("trains"):
        pytest.skip("no trains gold")
    ns = adapter.namespace_for(RID)
    cfg = {
        "Airbyte": {
            "config": {
                "server_url": "http://a/api/public/v1/",
                "username": "agent",
                "password": "set-by-egress-proxy",
                "workspace_id": "ws",
                "name_prefix": name_prefix(ns),
                "custom_api_definition_id": "cust",
                "snowflake_definition_id": "sf-def",
            }
        },
        "flat_files": [{"table": "train", "path": "https://example.com/t.csv"}],
    }
    cfg = {**cfg, **adapter.render_task_config({}, ns)}
    task = _bundle(cfg)

    def names(policy):
        msgs = official_policy_messages(task, cfg, policy)
        return [m["tool_calls"][0].function.name for m in msgs], msgs

    seq, msgs = names("gold")
    assert seq[-1] == "submit" and seq.count("run_sync") == 1 and "sql_query" in seq
    written = {
        json.loads(m["tool_calls"][0].function.arguments)["path"]
        for m in msgs
        if m["tool_calls"][0].function.name == "write_file"
    }
    assert "elt/destination_snowflake.tf" in written and "elt/dbt/models/trains.sql" in written
    assert "elt/destination_postgres.tf" not in written
    args = [json.loads(m["tool_calls"][0].function.arguments) for m in msgs]
    tf = next(a["content"] for a in args if a.get("path") == "elt/destination_snowflake.tf")
    assert ns.database in tf and "BEGIN PRIVATE KEY" not in tf
    assert names("duplicate_sync")[0].count("run_sync") == 2
    assert names("empty")[0] == ["submit"]
    with pytest.raises(ValueError):
        names("hardcode")


def test_official_task_dirs_in_group_builder():
    b = ELTEnvGroupBuilder(f"{OFFICIAL_TASK_PREFIX}trains", 2, "m", config=ELTEnvConfig())
    assert b.task_name == "trains" and b.logging_tags() == ["elt", "trains"]
    assert ELTEnvConfig(el_backend="airbyte").credentialed
    assert not ELTEnvConfig().credentialed


def test_train_cli_accepts_official_tasks_alone():
    import argparse

    from elt_rl import train

    assert train.task_dirs(["official:trains"]) == ["official:trains"]
    with pytest.raises(SystemExit, match="do not mix"):
        train.task_dirs(["warmup", "official:trains"])
    args = argparse.Namespace(
        tasks=["official:trains"], max_turns=30, max_tokens=4096,
        max_trajectory_tokens=48 * 1024, command_timeout=600, max_concurrent_groups=1,
    )  # fmt: skip
    cfg = train.env_config(args, __import__("pathlib").Path("/tmp/x"))
    assert cfg.destination == "snowflake" and cfg.el_backend == "airbyte"
    assert cfg.image == train.OFFICIAL_IMAGE and cfg.credentialed
    args.tasks = ["warmup"]
    assert train.env_config(args, __import__("pathlib").Path("/tmp/x")).destination == "duckdb"
