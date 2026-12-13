"""Live Snowflake checks (part B). Marked ``snowflake``; skipped without
config/snowflake.yaml + secrets/snowflake_rsa_key.p8. Uses a throwaway rollout id
and always drops its database."""

from __future__ import annotations

import uuid

import pytest

pytestmark = pytest.mark.snowflake


@pytest.fixture(scope="module")
def adapter():
    from elt_rl.destinations.snowflake_adapter import (
        SnowflakeAdapter,
        SnowflakeConfigError,
        SnowflakeSettings,
    )

    try:
        settings = SnowflakeSettings.load()
        settings.private_key_pem()
    except SnowflakeConfigError as e:
        pytest.skip(f"no Snowflake credentials: {e}")
    return SnowflakeAdapter(settings)


def test_namespace_roundtrip(adapter):
    from elt_rl.destinations.base import ReadOnlyViolation

    rid = f"sftest_{uuid.uuid4().hex[:10]}"
    ns = adapter.create_namespace(rid)
    try:
        assert rid in adapter.list_namespaces()
        assert adapter.list_tables(ns, ns.raw_schema) == []
        with adapter._cursor(ns.database, ns.raw_schema) as cur:
            cur.execute("CREATE TABLE CARS (ID FLOAT, LEN TEXT)")
            cur.execute("INSERT INTO CARS VALUES (1, 'short'), (2, 'long')")
        assert adapter.row_count(ns, ns.raw_schema, "cars") == 2
        fp = adapter.table_fingerprint(ns, ns.raw_schema, "cars")
        assert fp is not None and fp.rows == 2
        res = adapter.run_readonly_sql(ns, "select count(*) as n from cars")
        assert res.rows[0][0] == 2
        with pytest.raises(ReadOnlyViolation):
            adapter.run_readonly_sql(ns, "drop table cars")
    finally:
        adapter.drop_namespace(ns)
    assert rid not in adapter.list_namespaces()


def test_sandbox_reaches_snowflake_only_through_the_proxy(adapter):
    """Phase 4B (B1): from a credentialed sandbox, through the egress proxy and the
    configured allowlist only, the service user logs in with certificate revocation
    checks (ENABLED = fail closed) and downloads a result large enough to come in
    chunks from the result stage; huggingface.co, hf.co and other sites stay
    refused, and cloud-metadata endpoints are never allowed."""
    import asyncio

    from elt_rl.official import snowflake_egress as se

    res = asyncio.run(se.probe_once(adapter, adapter.egress_hosts()))
    probe = res["probe"]
    assert "error" not in probe, probe.get("error")
    assert probe["login"] == [adapter.settings.user, adapter.settings.role]
    assert probe["large_result_rows"] == se.PROBE_ROWS
    assert not [h for h in res["denied"] if se.addable(h)], res["denied"]
    assert not any(h.split(":")[0] in se.NEVER_ALLOW for h in res["allowed"])
    neg = asyncio.run(se.probe_once(adapter, adapter.egress_hosts(), negative=True))
    assert neg["probe"]["blocked"] and all(neg["probe"]["blocked"].values())
