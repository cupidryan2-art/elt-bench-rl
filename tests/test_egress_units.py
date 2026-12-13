"""Egress proxy rules and the Airbyte API guard (no Docker, no network)."""

from __future__ import annotations

import json
import ssl

import pytest

from elt_rl.sandbox.egress import EGRESS_DENYLIST, AirbytePolicy, EgressSpec
from elt_rl.sandbox.egress_proxy import AirbyteGuard, GuardError, Rules, sni_from_client_hello

PREFIX = "rl_trains_abc123_"


def client_hello(server_name: str) -> bytes:
    ctx = ssl.create_default_context()
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    obj = ctx.wrap_bio(incoming, outgoing, server_hostname=server_name)
    with pytest.raises(ssl.SSLWantReadError):
        obj.do_handshake()
    return outgoing.read()


def test_rules_allowlist_and_denylist():
    r = Rules(["acct.snowflakecomputing.com:443", "*.example.org:443", "hf.co:443"], ["hf.co"])
    assert r.allowed("acct.snowflakecomputing.com", 443)
    assert r.allowed("ACCT.snowflakecomputing.com.", 443)
    assert not r.allowed("acct.snowflakecomputing.com", 80)
    assert not r.allowed("other.snowflakecomputing.com", 443)
    assert r.allowed("a.example.org", 443) and not r.allowed("example.org", 443)
    assert not r.allowed("evilexample.org", 443)
    assert not r.allowed("hf.co", 443), "the denylist wins over the allowlist"
    assert not r.allowed("huggingface.co", 443)


def test_spec_refuses_ground_truth_hosts():
    for host in EGRESS_DENYLIST:
        with pytest.raises(ValueError, match="never allowed"):
            EgressSpec(allow=(f"{host}:443",))
    with pytest.raises(ValueError, match="host:port"):
        EgressSpec(allow=("acct.snowflakecomputing.com",))
    spec = EgressSpec(
        allow=("acct.snowflakecomputing.com:443",),
        airbyte=AirbytePolicy(endpoint="airbyte:80", name_prefix=PREFIX, auth_header="Basic x"),
    )
    env = spec.proxy_env()
    assert env["ALLOW"] == "acct.snowflakecomputing.com:443,airbyte:80"
    assert "huggingface.co" in env["DENY"] and env["AIRBYTE_PREFIX"] == PREFIX


def test_sni_parser():
    assert sni_from_client_hello(client_hello("acct.snowflakecomputing.com")) == (
        "acct.snowflakecomputing.com"
    )
    assert sni_from_client_hello(b"GET / HTTP/1.1\r\n") is None
    assert sni_from_client_hello(b"\x16\x03\x01\x00") is None


class FakeAirbyte(AirbyteGuard):
    """AirbyteGuard whose upstream is a dict of resources (no network)."""

    def __init__(self, **kw):
        super().__init__(("airbyte", 80), "Basic real", PREFIX, **kw)
        self.store = {
            "sources/11111111-1111-1111-1111-111111111111": {"name": PREFIX + "cars"},
            "sources/22222222-2222-2222-2222-222222222222": {"name": "rl_other_rollout_cars"},
            "destinations/33333333-3333-3333-3333-333333333333": {"name": PREFIX + "dest"},
            "connections/44444444-4444-4444-4444-444444444444": {"name": PREFIX + "cars"},
            "connections/55555555-5555-5555-5555-555555555555": {"name": "someone_else"},
        }
        self.sent: list[tuple[str, str, dict]] = []

    def send(self, method, path, headers, body):
        self.sent.append((method, path, dict(headers)))
        key = path.removeprefix("/api/public/v1/")
        if key in self.store:
            return 200, [], json.dumps(self.store[key]).encode()
        if key.startswith("sources"):
            data = [{"name": v["name"]} for k, v in self.store.items() if k.startswith("sources")]
            return 200, [], json.dumps({"data": data, "next": "x"}).encode()
        return 404, [], b"{}"


def guard(**kw) -> FakeAirbyte:
    kw.setdefault("source_definitions", ["def-custom", "def-file"])
    kw.setdefault("destination_definitions", ["def-snowflake"])
    kw.setdefault("source_urls", ["https://drive.google.com/uc?id=abc"])
    return FakeAirbyte(**kw)


def body(**doc) -> bytes:
    return json.dumps(doc).encode()


def test_guard_only_public_api():
    g = guard()
    for path in ("/api/v1/sources/list", "/", "/api/v1/connector_builder_projects/list"):
        with pytest.raises(GuardError) as e:
            g.check("POST", path, body())
        assert e.value.status == 403
    g.check("GET", "/api/public/v1/workspaces", None)
    g.check("GET", "/api/public/v1/health", None)


def test_guard_creates_need_prefix_and_allowed_connectors():
    g = guard()
    g.check("POST", "/api/public/v1/sources", body(name=PREFIX + "cars", definitionId="def-custom"))
    with pytest.raises(GuardError, match="must start with"):
        g.check("POST", "/api/public/v1/sources", body(name="cars", definitionId="def-custom"))
    with pytest.raises(GuardError, match="not allowed"):
        g.check("POST", "/api/public/v1/sources", body(name=PREFIX + "x", definitionId="def-pg"))
    hf = "https://huggingface.co/datasets/tttjjj/elt_bench/resolve/main/gt_snowflake/x.csv"
    with pytest.raises(GuardError, match="flat file urls"):
        g.check(
            "POST",
            "/api/public/v1/sources",
            body(name=PREFIX + "gt", definitionId="def-file", configuration={"url": hf}),
        )
    with pytest.raises(GuardError, match="destination connector"):
        g.check("POST", "/api/public/v1/destinations", body(name=PREFIX + "d", definitionId="z"))


def test_guard_ownership_of_existing_resources():
    g = guard()
    g.check("GET", "/api/public/v1/sources/11111111-1111-1111-1111-111111111111", None)
    with pytest.raises(GuardError, match="does not belong"):
        g.check("GET", "/api/public/v1/sources/22222222-2222-2222-2222-222222222222", None)
    with pytest.raises(GuardError, match="does not belong"):
        g.check("DELETE", "/api/public/v1/sources/22222222-2222-2222-2222-222222222222", None)
    with pytest.raises(GuardError, match="does not belong"):
        g.check(
            "POST",
            "/api/public/v1/connections",
            body(
                name=PREFIX + "c",
                sourceId="22222222-2222-2222-2222-222222222222",
                destinationId="33333333-3333-3333-3333-333333333333",
            ),
        )
    g.check(
        "POST",
        "/api/public/v1/jobs",
        body(jobType="sync", connectionId="44444444-4444-4444-4444-444444444444"),
    )
    with pytest.raises(GuardError, match="this rollout's connections"):
        g.check(
            "POST",
            "/api/public/v1/jobs",
            body(jobType="sync", connectionId="55555555-5555-5555-5555-555555555555"),
        )


def test_guard_filters_lists_and_injects_credentials():
    g = guard()
    headers = {"Authorization": "Basic agent"}
    status, _, data = g.send("GET", "/api/public/v1/sources", headers, None)
    filtered = json.loads(g.filter_response("GET", "/api/public/v1/sources", status, data))
    assert [x["name"] for x in filtered["data"]] == [PREFIX + "cars"]
    assert "next" not in filtered


def test_guard_send_replaces_authorization(monkeypatch):
    captured = {}

    class Conn:
        def __init__(self, *a, **k):
            pass

        def request(self, method, path, body=None, headers=None):
            captured.update(headers)

        def getresponse(self):
            class R:
                status = 200

                def read(self):
                    return b"{}"

                def getheaders(self):
                    return []

            return R()

        def close(self):
            pass

    import elt_rl.sandbox.egress_proxy as ep

    monkeypatch.setattr(ep.http.client, "HTTPConnection", Conn)
    AirbyteGuard(("airbyte", 80), "Basic real", PREFIX, [], [], []).send(
        "GET", "/api/public/v1/workspaces", {"Authorization": "Basic agent-guess"}, None
    )
    assert captured["Authorization"] == "Basic real"


def test_plain_http_forward_pins_host_header(monkeypatch):
    """Plain HTTP to an allowlisted host (CRL distribution points) is forwarded with
    that host as ``Host``: a sandbox cannot ask the host's CDN for another site
    (domain fronting)."""
    captured = {}

    class Conn:
        def __init__(self, host, port, timeout=None):
            captured["connect"] = (host, port)

        def request(self, method, path, body=None, headers=None):
            captured.update(headers)

        def getresponse(self):
            class R:
                status = 200

                def read(self):
                    return b"crl"

                def getheaders(self):
                    return []

            return R()

        def close(self):
            pass

    import elt_rl.sandbox.egress_proxy as ep

    monkeypatch.setattr(ep.http.client, "HTTPConnection", Conn)
    ep.Handler._forward("GET", "crl3.digicert.com", 80, "/x.crl", {"Host": "evil.example"}, None)
    assert captured["Host"] == "crl3.digicert.com"
    assert captured["connect"] == ("crl3.digicert.com", 80)
    ep.Handler._forward("GET", "h.example", 8080, "/", {"host": "evil.example"}, None)
    assert captured["Host"] == "h.example:8080" and "host" not in captured
    assert ep.PLAIN_HTTP_METHODS == ("GET", "HEAD")
