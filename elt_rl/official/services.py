"""Source services for ONE official task (an adaptation of E:setup/elt_setup.sh).

The official setup starts four source containers for all 100 tasks (Postgres, Mongo,
LocalStack, REST API) and loads 4.5 GB. Here only the source kinds the task uses are
started, with only that task's data:

* ``custom_api`` -> ``elt-api``: the official ``rest_api/app.py`` (mounted read-only
  from the pinned ELT-Bench checkout) in a pinned image, serving only
  ``data/<task>/`` (mounted read-only). Same container name, network and port as the
  official compose file, so the official connector manifest (``url_base:
  http://elt-api:5005``) works unchanged.
* ``flat_files``: nothing to start (Airbyte downloads the public URL itself).
* postgres / mongodb / aws_s3: not needed by ``trains``; not implemented here.

Plus an optional local Postgres (``elt-rl-pgdest``) used as a temporary, credential-free
Airbyte destination to validate the Airbyte backend and the gold solution. Its port is
published on 127.0.0.1 only (OrbStack exposes published ports to the LAN otherwise).

Like the official script, the Airbyte node container is connected to the network so
Airbyte's pods can reach ``elt-api`` and ``elt-rl-pgdest`` by name.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from elt_rl.official.fetch import REPO_ROOT, task_dir
from elt_rl.tasks.loader import load_official_task

NETWORK = "elt-docker_elt_network"  # name the official compose project creates
AIRBYTE_NODE = "airbyte-abctl-control-plane"
API_CONTAINER = "elt-api"
API_IMAGE = "elt-rl-api:0.1"
API_HOST_PORT = 5005
PG_CONTAINER = "elt-rl-pgdest"
PG_IMAGE = "postgres:16"
PG_HOST_PORT = 55432
PG_DB = "elt_rl"
PG_USER = "elt_rl"
SECRETS_DIR = REPO_ROOT / "secrets"
PG_SECRET = SECRETS_DIR / "local_postgres.json"
DEFAULT_ELT_BENCH = REPO_ROOT / "refs" / "ELT-Bench"
LABEL = "elt-rl.service"


def sh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, check=check)


def _running(name: str) -> bool:
    r = sh("docker", "inspect", "-f", "{{.State.Running}}", name, check=False)
    return r.returncode == 0 and r.stdout.strip() == "true"


def ensure_network() -> None:
    if sh("docker", "network", "inspect", NETWORK, check=False).returncode != 0:
        sh("docker", "network", "create", "--label", f"{LABEL}=1", NETWORK)


def connect_airbyte() -> bool:
    """Connect the Airbyte node container to the source network (idempotent)."""
    if not _running(AIRBYTE_NODE):
        return False
    r = sh("docker", "network", "connect", NETWORK, AIRBYTE_NODE, check=False)
    return r.returncode == 0 or "already exists" in r.stderr


def start_api(task: str, elt_bench: Path) -> None:
    app = (elt_bench / "elt-docker" / "rest_api" / "app.py").resolve()
    data = (task_dir(task) / "sources" / "api").resolve()
    if not app.is_file():
        raise SystemExit(f"missing {app} (pinned ELT-Bench checkout)")
    if not data.is_dir():
        raise SystemExit(f"missing {data}: run `python -m elt_rl.official fetch {task}` first")
    sh("docker", "rm", "-f", API_CONTAINER, check=False)
    sh(
        "docker", "run", "-d", "--name", API_CONTAINER, "--label", f"{LABEL}=1",
        "--network", NETWORK, "-p", f"127.0.0.1:{API_HOST_PORT}:5005",
        "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL",
        "--memory", "256m", "--pids-limit", "128",
        "--mount", f"type=bind,source={app},target=/app/app.py,readonly",
        "--mount", f"type=bind,source={data},target=/app/data/{task},readonly",
        API_IMAGE,
    )  # fmt: skip


def pg_credentials() -> dict:
    if not PG_SECRET.exists():
        SECRETS_DIR.mkdir(mode=0o700, exist_ok=True)
        PG_SECRET.write_text(json.dumps({"password": secrets.token_urlsafe(18)}))
        PG_SECRET.chmod(0o600)
    pw = json.loads(PG_SECRET.read_text())["password"]
    return {
        "host_in_docker": PG_CONTAINER,
        "port_in_docker": 5432,
        "host": "127.0.0.1",
        "port": PG_HOST_PORT,
        "database": PG_DB,
        "username": PG_USER,
        "password": pw,
    }


def start_pg_dest() -> None:
    if _running(PG_CONTAINER):
        return
    creds = pg_credentials()
    sh("docker", "rm", "-f", PG_CONTAINER, check=False)
    sh(
        "docker", "run", "-d", "--name", PG_CONTAINER, "--label", f"{LABEL}=1",
        "--network", NETWORK, "-p", f"127.0.0.1:{PG_HOST_PORT}:5432",
        "--memory", "512m", "--shm-size", "128m",
        "-e", f"POSTGRES_USER={PG_USER}", "-e", f"POSTGRES_DB={PG_DB}",
        "-e", f"POSTGRES_PASSWORD={creds['password']}",
        PG_IMAGE,
    )  # fmt: skip
    for _ in range(60):
        r = sh("docker", "exec", PG_CONTAINER, "pg_isready", "-U", PG_USER, "-d", PG_DB,
               check=False)  # fmt: skip
        if r.returncode == 0:
            time.sleep(1)
            return
        time.sleep(1)
    raise SystemExit("local Postgres destination did not become ready")


def api_rows(task: str, table: str, base: str = f"http://127.0.0.1:{API_HOST_PORT}") -> list:
    """Read a whole table from the REST API the way the connector pages it."""
    rows, offset, page = [], 0, 9973  # page size of the official manifest
    while True:
        url = f"{base}/{task}/{table}?limit={page}&offset={offset}"
        with urllib.request.urlopen(url, timeout=30) as r:
            batch = json.loads(r.read())
        rows += batch
        if len(batch) < page:
            return rows
        offset += page


def wait_api(task: str, table: str, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            api_rows(task, table)
            return
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(1)


def up(task: str, elt_bench: Path, with_pg: bool) -> dict:
    bundle = load_official_task(elt_bench, task)
    kinds = {t.source_type for t in bundle.source_tables}
    unsupported = kinds - {"custom_api", "flat_files"}
    if unsupported:
        raise SystemExit(f"{task} needs {sorted(unsupported)}: not implemented (trains only)")
    ensure_network()
    status: dict = {"task": task, "network": NETWORK}
    api_tables = [t.name for t in bundle.source_tables if t.source_type == "custom_api"]
    if api_tables:
        start_api(task, elt_bench)
        for t in api_tables:
            wait_api(task, t)
        status["api_rows"] = {t: len(api_rows(task, t)) for t in api_tables}
    if with_pg:
        start_pg_dest()
        status["postgres_destination"] = f"{PG_CONTAINER}:5432 (host 127.0.0.1:{PG_HOST_PORT})"
    status["airbyte_connected"] = connect_airbyte()
    return status


def down(with_pg: bool) -> None:
    sh("docker", "rm", "-f", API_CONTAINER, check=False)
    if with_pg:
        sh("docker", "rm", "-f", "-v", PG_CONTAINER, check=False)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=["up", "down", "status"])
    p.add_argument("--task", default="trains")
    p.add_argument("--elt-bench", type=Path, default=DEFAULT_ELT_BENCH)
    p.add_argument("--with-postgres-destination", action="store_true")
    a = p.parse_args(argv)
    if a.action == "up":
        print(json.dumps(up(a.task, a.elt_bench, a.with_postgres_destination), indent=2))
    elif a.action == "down":
        down(a.with_postgres_destination)
    else:
        for name in (API_CONTAINER, PG_CONTAINER, AIRBYTE_NODE):
            print(f"{name}: {'running' if _running(name) else 'not running'}")


if __name__ == "__main__":
    sys.exit(main())
