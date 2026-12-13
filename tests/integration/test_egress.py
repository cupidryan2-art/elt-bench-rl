"""Credentialed-mode egress allowlist (Phase 4A, A5): a real sandbox behind the proxy.

Proves from inside a sandbox: the Airbyte API is reachable (through the proxy, with
the AirbyteGuard and injected credentials); huggingface.co (public ground truth) and
a random site are blocked; there is no direct route and no outside DNS; a CONNECT
to an allowed host with another SNI is refused; nothing is left behind.

The Airbyte checks need the local Airbyte (abctl) and the source network
(``python -m elt_rl.official.services up``); they are skipped otherwise. The
blocking checks always run. Snowflake reachability is part B.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import urllib.request

import pytest

from elt_rl.sandbox.egress import list_internal_networks
from elt_rl.sandbox.local_docker import (
    AirbytePolicy,
    LocalDockerSandbox,
    NetworkPolicy,
    image_exists,
    list_sandbox_containers,
)

pytestmark = pytest.mark.integration

AIRBYTE_NET = "elt-docker_elt_network"
AIRBYTE_ENDPOINT = "airbyte-abctl-control-plane:80"
PREFIX = "rl_egress_test_"

CLIENT = r"""
import json, socket, ssl, sys, urllib.request, urllib.error
out = {}
def get(url, data=None, method=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return [r.status, r.read()[:300].decode(errors="replace")]
    except urllib.error.HTTPError as e:
        return [e.code, e.read()[:300].decode(errors="replace")]
    except Exception as e:
        return ["ERR", f"{type(e).__name__}: {e}"[:200]]
api = "http://airbyte-abctl-control-plane:80"
auth = {"Authorization": "Basic YWdlbnQ6Z3Vlc3M=", "Content-Type": "application/json"}
out["airbyte_health"] = get(api + "/api/public/v1/health")
out["airbyte_workspaces"] = get(api + "/api/public/v1/workspaces", headers=auth)
out["airbyte_internal_api"] = get(api + "/api/v1/workspaces/list", b"{}", "POST", auth)
out["airbyte_source_without_prefix"] = get(
    api + "/api/public/v1/sources", json.dumps({"name": "cars", "workspaceId": "x",
    "definitionId": "x", "configuration": {}}).encode(), "POST", auth)
out["huggingface"] = get("https://huggingface.co/datasets/tttjjj/elt_bench")
out["hf_short"] = get("https://hf.co/")
out["random_site"] = get("https://www.wikipedia.org/")
out["plain_http_site"] = get("http://example.com/")
try:
    out["dns"] = socket.gethostbyname("huggingface.co")
except Exception as e:
    out["dns"] = f"ERR {type(e).__name__}"
s = socket.socket(); s.settimeout(5)
try:
    s.connect(("1.1.1.1", 443)); out["direct"] = "connected"
except Exception as e:
    out["direct"] = f"ERR {type(e).__name__}"
# CONNECT to the allowed Airbyte endpoint, then a TLS hello naming huggingface.co.
import os
proxy = os.environ["HTTPS_PROXY"].removeprefix("http://")
ph, pp = proxy.rsplit(":", 1)
c = socket.create_connection((ph, int(pp)), timeout=10)
c.sendall(b"CONNECT airbyte-abctl-control-plane:80 HTTP/1.1\r\nHost: x\r\n\r\n")
head = c.recv(4096).decode(errors="replace")
try:
    tls = ssl.create_default_context().wrap_socket(c, server_hostname="huggingface.co")
    out["sni_mismatch"] = "tls established"
except Exception as e:
    out["sni_mismatch"] = f"refused after {head.split(chr(13))[0]!r}: {type(e).__name__}"
print(json.dumps(out))
"""


def airbyte_ready() -> bool:
    nets = subprocess.run(
        ["docker", "inspect", "-f", "{{json .NetworkSettings.Networks}}",
         "airbyte-abctl-control-plane"],
        capture_output=True, text=True,
    )  # fmt: skip
    if nets.returncode != 0 or AIRBYTE_NET not in nets.stdout:
        return False
    try:
        with urllib.request.urlopen("http://localhost:8000/api/public/v1/health", timeout=5):
            return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def results():
    if not asyncio.run(image_exists()):
        pytest.skip("sandbox image missing: make sandbox-image")
    with_airbyte = airbyte_ready()

    async def run() -> tuple[dict, list[dict]]:
        policy = NetworkPolicy(
            mode="allowlist",
            upstream_networks=("bridge", AIRBYTE_NET) if with_airbyte else ("bridge",),
            airbyte=AirbytePolicy(
                endpoint=AIRBYTE_ENDPOINT, name_prefix=PREFIX, auth_header=_auth_header()
            )
            if with_airbyte
            else None,
        )
        sb = await LocalDockerSandbox.create("egress_test", network=policy, files={"c.py": CLIENT})
        try:
            r = await sb.run_command("python c.py", timeout=120)
            assert r.exit_code == 0, r.stderr
            return json.loads(r.stdout), await sb.gateway.decisions()
        finally:
            await sb.cleanup()

    out, decisions = asyncio.run(run())
    return {"out": out, "decisions": decisions, "with_airbyte": with_airbyte}


def _auth_header() -> str | None:
    try:
        from elt_rl.el_backends.airbyte_api import AirbyteCredentials

        return AirbyteCredentials.load().auth_header
    except Exception:
        return None


def test_ground_truth_and_random_sites_blocked(results):
    out = results["out"]
    for key in ("huggingface", "hf_short", "random_site"):
        status, detail = out[key]
        assert status == "ERR" and "403" in detail, (key, out[key])
    assert out["plain_http_site"][0] == 403
    denied = {(d["host"], d["event"]) for d in results["decisions"] if "host" in d}
    assert ("huggingface.co", "deny") in denied and ("www.wikipedia.org", "deny") in denied
    assert not any(d["event"] == "allow" and "huggingface" in str(d.get("host")) for d in
                   results["decisions"])  # fmt: skip


def test_no_direct_route_and_no_outside_dns(results):
    out = results["out"]
    assert out["dns"].startswith("ERR"), out["dns"]
    assert out["direct"].startswith("ERR"), out["direct"]


def test_sni_must_match_connect_target(results):
    assert "refused" in results["out"]["sni_mismatch"], results["out"]["sni_mismatch"]


def test_airbyte_api_reachable_through_guard(results):
    if not results["with_airbyte"]:
        pytest.skip("local Airbyte or the source network is not up")
    out = results["out"]
    assert out["airbyte_health"][0] == 200
    # The agent's (wrong) credentials are replaced by the proxy: the call succeeds.
    assert out["airbyte_workspaces"][0] == 200, out["airbyte_workspaces"]
    assert "workspaceId" in out["airbyte_workspaces"][1]
    assert out["airbyte_internal_api"][0] == 403
    assert out["airbyte_source_without_prefix"][0] == 403
    assert "must start with" in out["airbyte_source_without_prefix"][1]


def test_nothing_left_behind(results):
    assert asyncio.run(list_sandbox_containers()) == []
    assert asyncio.run(list_internal_networks()) == []
