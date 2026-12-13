"""Small host-side client for a local Airbyte (abctl) instance.

Only the host uses it (the env, the backend, setup scripts); the agent talks to
Airbyte through the egress proxy's :class:`~elt_rl.sandbox.egress_proxy.AirbyteGuard`.
Credentials come from ``secrets/airbyte.json`` (written from ``abctl local
credentials``; gitignored, mode 600) or ``AIRBYTE_URL`` / ``AIRBYTE_USERNAME`` /
``AIRBYTE_PASSWORD``. Error messages never include response bodies of requests that
carry secrets (Airbyte echoes configurations).
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRETS_FILE = REPO_ROOT / "secrets" / "airbyte.json"

# Connector definition ids in Airbyte 1.5.1 (the official configs use the same ids:
# E:elt-bench/snowflake/trains/config.yaml).
FILE_SOURCE_DEFINITION = "778daa7c-feaf-4db6-96f3-70fd645acc77"
SNOWFLAKE_DESTINATION_DEFINITION = "424892c4-daac-4491-b35d-c6688ba547ba"
POSTGRES_DESTINATION_DEFINITION = "25c5221d-dce2-4163-ade9-739ef790f503"

TERMINAL_JOB_STATES = {"succeeded", "failed", "cancelled", "incomplete"}
# Seconds between job status requests to the local Airbyte (docs/efficiency.md).
JOB_POLL_S = 1.0


class AirbyteError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class AirbyteCredentials:
    url: str
    username: str
    password: str

    @property
    def auth_header(self) -> str:
        token = base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
        return f"Basic {token}"

    @classmethod
    def load(cls, path: Path | None = None) -> AirbyteCredentials:
        env_user, env_pw = os.environ.get("AIRBYTE_USERNAME"), os.environ.get("AIRBYTE_PASSWORD")
        url = os.environ.get("AIRBYTE_URL")
        if env_user and env_pw:
            return cls(url or "http://localhost:8000", env_user, env_pw)
        p = path or SECRETS_FILE
        if not p.exists():
            raise AirbyteError(
                f"no Airbyte credentials: {p} missing (write it from `abctl local credentials`) "
                "and AIRBYTE_USERNAME / AIRBYTE_PASSWORD unset"
            )
        d = json.loads(p.read_text())
        return cls(url or d.get("url", "http://localhost:8000"), d["email"], d["password"])


class AirbyteClient:
    def __init__(
        self,
        creds: AirbyteCredentials | None = None,
        timeout: float = 120.0,
        poll_s: float = JOB_POLL_S,
    ):
        self.creds = creds or AirbyteCredentials.load()
        self.timeout = timeout
        self.poll_s = poll_s
        self._workspace_id: str | None = None

    # --- transport ---------------------------------------------------------------
    def request(self, method: str, path: str, body: Any = None, secret: bool = False) -> Any:
        url = self.creds.url.rstrip("/") + path
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", self.creds.auth_header)
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            detail = "" if secret else e.read()[:500].decode(errors="replace")
            raise AirbyteError(f"{method} {path}: HTTP {e.code} {detail}".strip(), e.code) from None
        except urllib.error.URLError as e:
            raise AirbyteError(f"cannot reach Airbyte at {self.creds.url}: {e.reason}") from None
        return json.loads(raw) if raw else None

    def public(self, method: str, path: str, body: Any = None, secret: bool = False) -> Any:
        return self.request(method, "/api/public/v1" + path, body, secret)

    def config(self, endpoint: str, body: Any) -> Any:
        """Internal config API (``/api/v1``), used only for Connector Builder publishing."""
        return self.request("POST", "/api/v1/" + endpoint, body, secret=True)

    # --- workspace / listing ----------------------------------------------------------
    def health(self) -> bool:
        try:
            self.request("GET", "/api/public/v1/health")
            return True
        except AirbyteError:
            return False

    @property
    def workspace_id(self) -> str:
        if self._workspace_id is None:
            ws = self.public("GET", "/workspaces")["data"]
            if len(ws) != 1:
                raise AirbyteError(f"expected one workspace, found {len(ws)}")
            self._workspace_id = ws[0]["workspaceId"]
        return self._workspace_id

    def _list(self, kind: str) -> list[dict]:
        out, offset = [], 0
        while True:
            page = self.public(
                "GET", f"/{kind}?workspaceIds={self.workspace_id}&limit=100&offset={offset}"
            )
            data = page.get("data") or []
            out += data
            if len(data) < 100:
                return out
            offset += 100

    def sources(self) -> list[dict]:
        return self._list("sources")

    def destinations(self) -> list[dict]:
        return self._list("destinations")

    def connections(self) -> list[dict]:
        return self._list("connections")

    # --- resources --------------------------------------------------------------------
    def create_source(self, name: str, definition_id: str, configuration: dict) -> dict:
        return self.public(
            "POST",
            "/sources",
            {
                "name": name,
                "workspaceId": self.workspace_id,
                "definitionId": definition_id,
                "configuration": configuration,
            },
            secret=True,
        )

    def create_destination(self, name: str, definition_id: str, configuration: dict) -> dict:
        return self.public(
            "POST",
            "/destinations",
            {
                "name": name,
                "workspaceId": self.workspace_id,
                "definitionId": definition_id,
                "configuration": configuration,
            },
            secret=True,
        )

    def create_connection(
        self,
        name: str,
        source_id: str,
        destination_id: str,
        streams: list[dict],
        namespace_definition: str = "destination",
    ) -> dict:
        return self.public(
            "POST",
            "/connections",
            {
                "name": name,
                "sourceId": source_id,
                "destinationId": destination_id,
                "namespaceDefinition": namespace_definition,
                "configurations": {"streams": streams},
                "schedule": {"scheduleType": "manual"},
            },
        )

    def get(self, kind: str, rid: str) -> dict | None:
        try:
            return self.public("GET", f"/{kind}/{rid}", secret=True)
        except AirbyteError as e:
            if e.status == 404:
                return None
            raise

    def delete(self, kind: str, rid: str) -> bool:
        try:
            self.public("DELETE", f"/{kind}/{rid}")
            return True
        except AirbyteError as e:
            if e.status == 404:
                return False
            raise

    # --- jobs ---------------------------------------------------------------------------
    def start_sync(self, connection_id: str) -> dict:
        return self.public("POST", "/jobs", {"jobType": "sync", "connectionId": connection_id})

    def job(self, job_id: int) -> dict:
        return self.public("GET", f"/jobs/{job_id}")

    def jobs_for(self, connection_id: str) -> list[dict]:
        return self.public("GET", f"/jobs?connectionId={connection_id}&limit=100").get("data") or []

    def wait_job(self, job_id: int, timeout: float = 900.0) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            j = self.job(job_id)
            if j.get("status") in TERMINAL_JOB_STATES:
                return j
            if time.monotonic() > deadline:
                with contextlib.suppress(AirbyteError):
                    self.public("DELETE", f"/jobs/{job_id}")
                raise AirbyteError(f"job {job_id} did not finish within {timeout:.0f}s")
            time.sleep(self.poll_s)

    def wait_idle(self, connection_id: str, timeout: float = 900.0) -> None:
        """Wait until no job of the connection is pending / running."""
        deadline = time.monotonic() + timeout
        while any(j.get("status") not in TERMINAL_JOB_STATES for j in self.jobs_for(connection_id)):
            if time.monotonic() > deadline:
                raise AirbyteError(f"connection {connection_id} still busy after {timeout:.0f}s")
            time.sleep(self.poll_s)
