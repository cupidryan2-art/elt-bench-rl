"""Default-deny egress proxy for credentialed-mode sandboxes (one per rollout).

Runs in its own container (stdlib only), attached to the rollout's ``--internal``
Docker network (where the sandbox lives) and to the networks it may forward to.
The sandbox has no other route out: its only network is internal, and its DNS
cannot resolve outside names. Clients reach the proxy through ``HTTP(S)_PROXY``.

Rules (all configured by environment variables, set by the host):

``ALLOW``          comma-separated ``host:port`` entries the sandbox may reach;
                   ``*.example.com:443`` matches sub-domains only.
``DENY``           comma-separated domain suffixes that are refused even when an
                   ``ALLOW`` entry matches (``huggingface.co``, ``hf.co``: the official
                   ground truth is public there).
``AIRBYTE``        ``host:port`` of the Airbyte API. Plain-HTTP requests to it go
                   through :class:`AirbyteGuard` (the API is HTTP inside Docker, so
                   the proxy can read requests; HTTPS is tunnelled, never decrypted).
``AIRBYTE_AUTH``   ``Authorization`` header value injected on Airbyte requests; the
                   agent's own credentials are dropped, so the real Airbyte password
                   never enters the sandbox.
``AIRBYTE_PREFIX`` every source / destination / connection the agent creates,
                   changes, reads by id or deletes must have a name starting with it.
``AIRBYTE_SOURCE_DEFINITIONS`` / ``AIRBYTE_DESTINATION_DEFINITIONS``
                   allowed connector definition ids (empty = any).
``AIRBYTE_SOURCE_URLS`` allowed ``configuration.url`` values (file sources).

Plain HTTP to an allowlisted host that is not Airbyte (CRL distribution points) is
limited to GET / HEAD and forwarded with ``Host`` set to that host.

HTTPS: ``CONNECT host:port`` is checked against the rules, then the TLS
ClientHello's SNI must name the same host (fails closed without SNI). Every
decision is logged as one JSON line on stdout (no request bodies, no headers).
"""

from __future__ import annotations

import http.client
import json
import os
import re
import select
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MAX_BODY = 4 * 1024 * 1024
# Plain HTTP to allowlisted hosts other than Airbyte (CRL distribution points): reads only.
PLAIN_HTTP_METHODS = ("GET", "HEAD")
IO_TIMEOUT = 60
TUNNEL_IDLE = 300
HTTP_TIMEOUT = 600
_HOP = {
    "connection",
    "proxy-connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "proxy-authorization",
    "proxy-authenticate",
}
_LOG_LOCK = threading.Lock()


def log(**event: object) -> None:
    with _LOG_LOCK:
        sys.stdout.write(json.dumps(event, sort_keys=True) + "\n")
        sys.stdout.flush()


def _split(v: str | None) -> list[str]:
    return [x.strip() for x in (v or "").split(",") if x.strip()]


def parse_endpoint(entry: str) -> tuple[str, int]:
    host, _, port = entry.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"bad endpoint {entry!r} (want host:port)")
    return host.lower().rstrip("."), int(port)


class Rules:
    def __init__(self, allow: list[str], deny: list[str]):
        self.allow = [parse_endpoint(e) for e in allow]
        self.deny = [d.lower().lstrip(".") for d in deny]

    def denied_domain(self, host: str) -> bool:
        h = host.lower().rstrip(".")
        return any(h == d or h.endswith("." + d) for d in self.deny)

    def allowed(self, host: str, port: int) -> bool:
        h = host.lower().rstrip(".")
        if self.denied_domain(h):
            return False
        for ah, ap in self.allow:
            if ap != port:
                continue
            if ah.startswith("*."):
                if h.endswith(ah[1:]) and h != ah[2:]:
                    return True
            elif h == ah:
                return True
        return False


def sni_from_client_hello(data: bytes) -> str | None:
    """Server name of a TLS ClientHello record, or None if absent / unparsable."""
    try:
        if len(data) < 5 or data[0] != 0x16:
            return None
        p = 5
        if data[p] != 0x01:  # handshake type: client_hello
            return None
        p += 4 + 2 + 32  # handshake header, version, random
        p += 1 + data[p]  # session id
        p += 2 + int.from_bytes(data[p : p + 2], "big")  # cipher suites
        p += 1 + data[p]  # compression methods
        end = p + 2 + int.from_bytes(data[p : p + 2], "big")
        p += 2
        while p + 4 <= end:
            etype = int.from_bytes(data[p : p + 2], "big")
            elen = int.from_bytes(data[p + 2 : p + 4], "big")
            if etype == 0:  # server_name
                q = p + 4 + 2
                if data[q] == 0:
                    n = int.from_bytes(data[q + 1 : q + 3], "big")
                    return data[q + 3 : q + 3 + n].decode("ascii").lower()
            p += 4 + elen
    except (IndexError, UnicodeDecodeError):
        return None
    return None


class GuardError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


_RESOURCE_RE = re.compile(
    r"^/api/public/v1/(sources|destinations|connections)(?:/([0-9a-fA-F-]{36}))?/?$"
)


class AirbyteGuard:
    """HTTP-level policy for the Airbyte public API (``/api/public/v1`` only).

    * Only the public API; the internal config API (``/api/v1``) and the UI are refused.
    * Creates / updates must name the resource with :attr:`prefix`, and use an allowed
      connector definition (and, for file sources, an allowed URL).
    * Reads by id, updates, deletes and sync jobs need an owned resource: its stored
      name (looked up with the real credentials) must start with the prefix.
    * Lists of sources / destinations / connections are filtered to owned resources.
    """

    def __init__(
        self,
        upstream: tuple[str, int],
        auth: str | None,
        prefix: str,
        source_definitions: list[str],
        destination_definitions: list[str],
        source_urls: list[str],
    ):
        self.upstream = upstream
        self.auth = auth
        self.prefix = prefix
        self.source_definitions = {d.lower() for d in source_definitions}
        self.destination_definitions = {d.lower() for d in destination_definitions}
        self.source_urls = set(source_urls)

    # --- upstream -----------------------------------------------------------------
    def send(
        self, method: str, path: str, headers: dict[str, str], body: bytes | None
    ) -> tuple[int, list[tuple[str, str]], bytes]:
        conn = http.client.HTTPConnection(*self.upstream, timeout=HTTP_TIMEOUT)
        try:
            h = {k: v for k, v in headers.items() if k.lower() not in _HOP | {"authorization"}}
            if self.auth:
                h["Authorization"] = self.auth
            h["Host"] = f"{self.upstream[0]}:{self.upstream[1]}"
            conn.request(method, path, body=body, headers=h)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, resp.getheaders(), data
        finally:
            conn.close()

    def _owned(self, kind: str, rid: str) -> bool:
        status, _, data = self.send("GET", f"/api/public/v1/{kind}/{rid}", {}, None)
        if status != 200:
            return False
        try:
            return str(json.loads(data).get("name", "")).startswith(self.prefix)
        except ValueError:
            return False

    # --- policy -------------------------------------------------------------------
    def check(self, method: str, path: str, body: bytes | None) -> None:
        """Raise GuardError if the request is not allowed (before forwarding)."""
        if not path.startswith("/api/public/v1/") and path.rstrip("/") != "/api/public/v1":
            raise GuardError(403, "only the Airbyte public API (/api/public/v1) is allowed")
        bare = path.split("?", 1)[0]
        doc = None
        if body:
            try:
                doc = json.loads(body)
            except ValueError as e:
                raise GuardError(400, "request body must be JSON") from e
        m = _RESOURCE_RE.match(bare)
        if m:
            kind, rid = m.group(1), m.group(2)
            if rid:
                if not self._owned(kind, rid):
                    raise GuardError(403, f"{kind}/{rid} does not belong to this rollout")
                if method in ("PATCH", "PUT"):
                    self._check_body(kind, doc, require_name=False)
            elif method == "POST":
                self._check_body(kind, doc, require_name=True)
            elif method != "GET":
                raise GuardError(405, f"{method} {bare} is not allowed")
            return
        if bare.rstrip("/") == "/api/public/v1/jobs":
            if method == "POST":
                cid = str((doc or {}).get("connectionId", ""))
                if not cid or not self._owned("connections", cid):
                    raise GuardError(403, "jobs can only be started for this rollout's connections")
            elif method != "GET":
                raise GuardError(405, f"{method} {bare} is not allowed")
            return
        if re.match(r"^/api/public/v1/jobs/\d+/?$", bare):
            if method not in ("GET", "DELETE"):
                raise GuardError(405, f"{method} {bare} is not allowed")
            if method == "DELETE":
                status, _, data = self.send("GET", bare, {}, None)
                cid = json.loads(data).get("connectionId", "") if status == 200 else ""
                if not cid or not self._owned("connections", cid):
                    raise GuardError(403, "only this rollout's jobs can be cancelled")
            return
        if method == "GET" and re.match(r"^/api/public/v1/(workspaces|streams|health)", bare):
            return
        raise GuardError(403, f"{method} {bare} is not allowed by the rollout's Airbyte policy")

    def _check_body(self, kind: str, doc: object, require_name: bool) -> None:
        if not isinstance(doc, dict):
            raise GuardError(400, "request body must be a JSON object")
        name = doc.get("name")
        if (require_name or name is not None) and not str(name or "").startswith(self.prefix):
            raise GuardError(403, f"{kind} names must start with {self.prefix!r}")
        cfg = doc.get("configuration") if isinstance(doc.get("configuration"), dict) else {}
        if kind == "sources":
            d = str(doc.get("definitionId") or "").lower()
            if self.source_definitions and d not in self.source_definitions:
                stype = str(cfg.get("sourceType", "")).lower()
                raise GuardError(
                    403,
                    f"source connector {d or stype or '?'} is not allowed for this task "
                    "(set definition_id to one from config.yaml)",
                )
            url = cfg.get("url")
            if url is not None and self.source_urls and url not in self.source_urls:
                raise GuardError(403, "file source url must be one of the task's flat file urls")
        if kind == "destinations":
            d = str(doc.get("definitionId") or "").lower()
            if self.destination_definitions and d not in self.destination_definitions:
                raise GuardError(403, "destination connector is not allowed for this task")
        if kind == "connections":
            for key in ("sourceId", "destinationId"):
                rid = doc.get(key)
                if rid is not None:
                    owner = "sources" if key == "sourceId" else "destinations"
                    if not self._owned(owner, str(rid)):
                        raise GuardError(403, f"{key} does not belong to this rollout")

    def filter_response(self, method: str, path: str, status: int, data: bytes) -> bytes:
        bare = path.split("?", 1)[0].rstrip("/")
        if method != "GET" or status != 200:
            return data
        if bare.split("/")[-1] not in ("sources", "destinations", "connections"):
            return data
        try:
            doc = json.loads(data)
            doc["data"] = [
                x for x in doc.get("data") or [] if str(x.get("name", "")).startswith(self.prefix)
            ]
            doc.pop("next", None)
            doc.pop("previous", None)
            return json.dumps(doc).encode()
        except (ValueError, AttributeError):
            return b'{"data": []}'


class Handler(BaseHTTPRequestHandler):
    server_version = "elt-egress"
    protocol_version = "HTTP/1.1"
    rules: Rules
    guard: AirbyteGuard | None = None

    def log_message(self, *args: object) -> None:  # decisions are logged by log()
        return

    def _deny(self, host: str, port: int, why: str, status: int = 403) -> None:
        log(event="deny", host=host, port=port, method=self.command, reason=why)
        body = f"egress proxy: {why}\n".encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    # --- HTTPS tunnels ------------------------------------------------------------
    def do_CONNECT(self) -> None:
        try:
            host, port = parse_endpoint(self.path)
        except ValueError:
            return self._deny(self.path, 0, "bad CONNECT target", 400)
        if not self.rules.allowed(host, port):
            return self._deny(host, port, "destination not in allowlist")
        try:
            upstream = socket.create_connection((host, port), timeout=IO_TIMEOUT)
        except OSError as e:
            return self._deny(host, port, f"upstream unreachable: {e.__class__.__name__}", 502)
        self.send_response(200, "Connection established")
        self.end_headers()
        client = self.connection
        client.settimeout(IO_TIMEOUT)
        try:
            hello = client.recv(65536)
        except OSError:
            upstream.close()
            return
        sni = sni_from_client_hello(hello)
        if sni != host:
            log(event="deny", host=host, port=port, method="CONNECT", reason=f"sni {sni!r}")
            upstream.close()
            self.close_connection = True
            return
        log(event="allow", host=host, port=port, method="CONNECT")
        upstream.sendall(hello)
        self._pipe(client, upstream)
        self.close_connection = True

    @staticmethod
    def _pipe(a: socket.socket, b: socket.socket) -> None:
        socks = [a, b]
        try:
            while True:
                r, _, _ = select.select(socks, [], [], TUNNEL_IDLE)
                if not r:
                    return
                for s in r:
                    data = s.recv(65536)
                    if not data:
                        return
                    (b if s is a else a).sendall(data)
        except OSError:
            return
        finally:
            b.close()

    # --- plain HTTP -------------------------------------------------------------------
    def _http(self) -> None:
        url = urlsplit(self.path)
        if url.scheme != "http" or not url.hostname:
            return self._deny(self.path[:100], 0, "absolute http:// URL required", 400)
        host, port = url.hostname.lower(), url.port or 80
        if not self.rules.allowed(host, port):
            return self._deny(host, port, "destination not in allowlist")
        length = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("Transfer-Encoding") or length > MAX_BODY:
            return self._deny(host, port, "chunked or oversized request body", 413)
        body = self.rfile.read(length) if length else None
        path = url.path or "/"
        if url.query:
            path += "?" + url.query
        headers = {k: v for k, v in self.headers.items()}
        guard = self.guard if self.guard and (host, port) == self.guard.upstream else None
        try:
            if guard is not None:
                guard.check(self.command, path, body)
                status, rheaders, data = guard.send(self.command, path, headers, body)
                data = guard.filter_response(self.command, path, status, data)
            elif self.command not in PLAIN_HTTP_METHODS:
                return self._deny(host, port, f"plain HTTP {self.command} is not allowed", 405)
            else:
                status, rheaders, data = self._forward(
                    self.command, host, port, path, headers, body
                )
        except GuardError as e:
            return self._deny(host, port, e.message, e.status)
        except OSError as e:
            return self._deny(host, port, f"upstream error: {e.__class__.__name__}", 502)
        log(
            event="allow",
            host=host,
            port=port,
            method=self.command,
            status=status,
            path=path.split("?", 1)[0][:200],
        )
        self.send_response(status)
        for k, v in rheaders:
            if k.lower() not in _HOP | {"content-length"}:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _forward(
        method: str, host: str, port: int, path: str, headers: dict[str, str], body: bytes | None
    ) -> tuple[int, list[tuple[str, str]], bytes]:
        conn = http.client.HTTPConnection(host, port, timeout=HTTP_TIMEOUT)
        try:
            h = {k: v for k, v in headers.items() if k.lower() not in _HOP | {"host"}}
            # The allowlisted host, not the client's: no domain fronting through a CDN.
            h["Host"] = host if port == 80 else f"{host}:{port}"
            conn.request(method, path, body=body, headers=h)
            resp = conn.getresponse()
            return resp.status, resp.getheaders(), resp.read()
        finally:
            conn.close()

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = _http


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def build_handler(env: dict[str, str]) -> type[Handler]:
    rules = Rules(_split(env.get("ALLOW")), _split(env.get("DENY")))
    guard = None
    if env.get("AIRBYTE"):
        guard = AirbyteGuard(
            parse_endpoint(env["AIRBYTE"]),
            env.get("AIRBYTE_AUTH") or None,
            env.get("AIRBYTE_PREFIX", ""),
            _split(env.get("AIRBYTE_SOURCE_DEFINITIONS")),
            _split(env.get("AIRBYTE_DESTINATION_DEFINITIONS")),
            _split(env.get("AIRBYTE_SOURCE_URLS")),
        )
        if not guard.prefix:
            raise SystemExit("AIRBYTE_PREFIX is required with AIRBYTE")
    return type("ConfiguredHandler", (Handler,), {"rules": rules, "guard": guard})


def main() -> None:
    env = dict(os.environ)
    handler = build_handler(env)
    port = int(env.get("PORT", "3128"))
    server = Server(("0.0.0.0", port), handler)
    log(event="listening", port=port, allow=env.get("ALLOW", ""), airbyte=env.get("AIRBYTE", ""))
    server.serve_forever()


if __name__ == "__main__":
    main()
