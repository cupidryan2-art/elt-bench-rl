"""Discover and check the egress a credentialed sandbox needs for Snowflake.

``python -m elt_rl.official snowflake-egress [--write]``

A fixed probe (never agent code) runs inside a credentialed-mode sandbox (image
``elt-rl-sandbox-official``, internal network + allowlisting proxy, the same setup a
rollout gets) and does what dbt and an agent may do:

1. key-pair login as the service user with certificate revocation checks in the
   configured mode (``revocation_check_mode``, default ENABLED = fail closed);
2. a query whose result is large enough to be served in chunks from the account's
   result stage (cloud storage, not the account host).

The proxy logs every refused ``host:port``. Refused hosts on port 80 (CRL
distribution points) and 443 (the stage) are added to the allowlist and the probe
runs again, until it passes or ``--rounds`` is exhausted. Cloud-metadata endpoints
(the connector's platform detection) are never added. ``--write`` stores the result
as ``extra_egress_hosts`` in config/snowflake.yaml. Finally the probe checks that
huggingface.co, hf.co and a random site are still refused.

Prints no secret: only user / role names, host names, counts and timings. The
account host is shown as ``<account host>``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from elt_rl.destinations.snowflake_adapter import (
    DEFAULT_CONFIG,
    SnowflakeAdapter,
    SnowflakeSettings,
)
from elt_rl.sandbox.local_docker import LocalDockerSandbox, NetworkPolicy

OFFICIAL_IMAGE = "elt-rl-sandbox-official:0.1"
NEVER_ALLOW = ("169.254.169.254", "metadata.google.internal", "metadata.azure.com")
PROBE_ROWS = 200_000  # ~15 MB: several result chunks from the stage

PROBE = r"""
import json, sys, time, urllib.request, urllib.error, warnings
warnings.filterwarnings("ignore")
cfg = json.load(open("/workspace/probe_cfg.json"))
out = {}
def blocked(url):
    try:
        urllib.request.urlopen(url, timeout=15)
        return False
    except urllib.error.HTTPError as e:
        return e.code == 403
    except Exception:
        return True
if cfg.get("negative"):
    out["blocked"] = {u: blocked(u) for u in cfg["negative"]}
    print(json.dumps(out)); sys.exit(0)
import snowflake.connector
from cryptography.hazmat.primitives import serialization as ser
key = ser.load_pem_private_key(open(cfg["key_path"], "rb").read(), None)
der = key.private_bytes(ser.Encoding.DER, ser.PrivateFormat.PKCS8, ser.NoEncryption())
t = time.monotonic()
try:
    con = snowflake.connector.connect(
        account=cfg["account"], user=cfg["user"], role=cfg["role"],
        warehouse=cfg["warehouse"], private_key=der, login_timeout=60,
        crl_check_mode=cfg["mode"], platform_detection_timeout_seconds=0.0,
        enable_server_session_keep_alive_auto_detection=False)
    cur = con.cursor()
    cur.execute("select current_user(), current_role()")
    out["login"] = [str(x) for x in cur.fetchone()]
    out["login_s"] = round(time.monotonic() - t, 2)
    t = time.monotonic()
    cur.execute("select seq4() as i, randstr(64, random()) as s "
                f"from table(generator(rowcount => {cfg['rows']}))")
    n = 0
    while True:
        b = cur.fetchmany(20000)
        if not b:
            break
        n += len(b)
    out["large_result_rows"] = n
    out["large_result_s"] = round(time.monotonic() - t, 2)
    con.close()
except Exception as e:
    out["error"] = (type(e).__name__ + ": " + str(e).split("(request_id")[0])[:300]
print(json.dumps(out))
"""

NEGATIVE_URLS = (
    "https://huggingface.co/datasets/tttjjj/elt_bench",
    "https://hf.co/",
    "https://www.wikipedia.org/",
    "http://example.com/",
)


def _mask(host: str, settings: SnowflakeSettings) -> str:
    return "<account host>" if host == settings.host else host


def _masked(counts: dict[str, int], settings: SnowflakeSettings) -> dict[str, int]:
    out = {}
    for key, n in counts.items():
        host, _, port = key.rpartition(":")
        out[f"{_mask(host, settings)}:{port}"] = n
    return out


async def probe_once(
    adapter: SnowflakeAdapter, allow: tuple[str, ...], *, negative: bool = False
) -> dict[str, Any]:
    """One probe in a fresh credentialed sandbox. Returns the probe output, the
    proxy's allow / deny decisions (host:port -> count) and timings."""
    s = adapter.settings
    ns = adapter.namespace_for("egressprobe_0000000000")
    key_rel = next(iter(adapter.sandbox_files(ns)))
    cfg = {
        "account": s.account,
        "user": s.user,
        "role": s.role,
        "warehouse": s.warehouse,
        "mode": s.revocation_check_mode,
        "rows": PROBE_ROWS,
        "key_path": f"/workspace/{key_rel}",
        "negative": list(NEGATIVE_URLS) if negative else [],
    }
    files: dict[str, str | bytes] = dict(adapter.sandbox_files(ns))
    files["probe_cfg.json"] = json.dumps(cfg)
    files["probe.py"] = PROBE
    t0 = time.monotonic()
    sb = await LocalDockerSandbox.create(
        "egressprobe",
        image=OFFICIAL_IMAGE,
        network=NetworkPolicy(mode="allowlist", allow_hosts=allow),
        files=files,
    )
    try:
        start_s = time.monotonic() - t0
        r = await sb.run_command("python -I /workspace/probe.py", timeout=300)
        try:
            out = json.loads((r.stdout or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            out = {"error": f"probe exit {r.exit_code}: {(r.stderr or '')[-300:]}"}
        allowed: dict[str, int] = {}
        denied: dict[str, int] = {}
        for e in await sb.gateway.decisions():
            if e.get("event") not in ("allow", "deny"):
                continue
            key = f"{e.get('host')}:{e.get('port')}"
            bucket = allowed if e["event"] == "allow" else denied
            bucket[key] = bucket.get(key, 0) + 1
    finally:
        await sb.cleanup()
    return {"probe": out, "allowed": allowed, "denied": denied, "sandbox_start_s": start_s}


def addable(entry: str) -> bool:
    host, _, port = entry.rpartition(":")
    return port in ("80", "443") and host not in NEVER_ALLOW and not host[:1].isdigit()


async def discover(adapter: SnowflakeAdapter, rounds: int = 5) -> dict[str, Any]:
    s = adapter.settings
    base = f"{s.host}:443"
    extra: list[str] = []
    history = []
    result: dict[str, Any] = {}
    for i in range(rounds):
        result = await probe_once(adapter, (base, *extra))
        new = [h for h in result["denied"] if addable(h) and h not in extra]
        history.append(
            {
                "round": i + 1,
                "allowlist_size": 1 + len(extra),
                "probe": result["probe"],
                "denied": _masked(result["denied"], s),
            }
        )
        if "error" not in result["probe"] and not new:
            break
        if not new:
            break  # failing for a reason the allowlist cannot fix
        extra += new
    neg = await probe_once(adapter, (base, *extra), negative=True)
    return {
        "revocation_check_mode": s.revocation_check_mode,
        "extra_egress_hosts": extra,
        "ok": "error" not in result["probe"],
        "final_probe": result["probe"],
        "rounds": history,
        "still_blocked": neg["probe"].get("blocked"),
        "never_allowed_seen": sorted(
            {k for k in result["denied"] if not addable(k)}  # metadata probes etc.
        ),
    }


def write_config(hosts: list[str], path: Path = DEFAULT_CONFIG) -> None:
    """Set ``extra_egress_hosts`` in config/snowflake.yaml, keeping the other keys
    (comments are rewritten as a short header)."""
    raw = yaml.safe_load(path.read_text()) or {}
    raw["extra_egress_hosts"] = list(hosts)
    header = (
        "# elt-bench-rl Snowflake settings (gitignored). extra_egress_hosts were found by\n"
        "# `python -m elt_rl.official snowflake-egress --write`.\n"
    )
    path.write_text(header + yaml.safe_dump(raw, sort_keys=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m elt_rl.official snowflake-egress")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--write", action="store_true", help="store the hosts in config")
    p.add_argument("--check", action="store_true", help="only probe the configured allowlist")
    p.add_argument("--out", type=Path, default=None, help="also write the report here")
    a = p.parse_args(argv)
    settings = SnowflakeSettings.load()
    adapter = SnowflakeAdapter(settings)
    if a.check:
        res = asyncio.run(probe_once(adapter, adapter.egress_hosts()))
        neg = asyncio.run(probe_once(adapter, adapter.egress_hosts(), negative=True))
        rep = {
            "probe": res["probe"],
            "allowed": _masked(res["allowed"], settings),
            "denied": _masked(res["denied"], settings),
            "still_blocked": neg["probe"].get("blocked"),
        }
        ok = "error" not in res["probe"] and all((rep["still_blocked"] or {}).values())
    else:
        rep = asyncio.run(discover(adapter, a.rounds))
        ok = rep["ok"] and all((rep["still_blocked"] or {}).values())
        if a.write and rep["ok"]:
            write_config(rep["extra_egress_hosts"])
    text = json.dumps(rep, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
