"""Credentialed-mode egress: an internal Docker network + an allowlisting proxy sidecar.

Per rollout sandbox:

* ``elt-int-<id>``: a Docker network created with ``--internal`` (no route to the
  host or the internet). The sandbox is attached to it only, with ``--dns
  127.0.0.1`` so outside names do not resolve (no DNS lookups leave the sandbox;
  Docker's embedded DNS still answers container names on the internal network).
* ``elt-pxy-<id>``: a proxy container (:mod:`elt_rl.sandbox.egress_proxy`, stdlib
  only, mounted read-only) on the internal network plus the ``upstream_networks``
  (Docker's ``bridge`` for the internet, the network Airbyte is reachable on). It
  forwards only to the allowlist and refuses :data:`EGRESS_DENYLIST` always.
* The sandbox gets ``HTTP(S)_PROXY`` (both spellings; curl reads lower case) set to
  the proxy's IP on the internal network.

The proxy is not reachable by anything but the internal network, runs with a
read-only root filesystem, no capabilities and small memory / pids limits, and
logs one JSON line per decision (``docker logs``), never bodies or headers.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

PROXY_SCRIPT = Path(__file__).resolve().parent / "egress_proxy.py"
PROXY_PORT = 3128
LABEL = "elt-rl.sandbox"
NETWORK_LABEL = "elt-rl.network"

# Domains that must never be reachable from a credentialed-mode sandbox: the
# official ELT-Bench ground truth is a public Hugging Face dataset.
EGRESS_DENYLIST = ("huggingface.co", "hf.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co")


def is_denied(host: str) -> bool:
    h = host.lower().rstrip(".").split(":", 1)[0]
    return any(h == d or h.endswith("." + d) for d in EGRESS_DENYLIST)


@dataclass(frozen=True)
class AirbytePolicy:
    """What the agent may do through the Airbyte API (see ``egress_proxy.AirbyteGuard``)."""

    endpoint: str  # host:port as seen from the proxy, e.g. airbyte-abctl-control-plane:80
    name_prefix: str
    auth_header: str | None = None  # injected; the agent's credentials are dropped
    source_definitions: tuple[str, ...] = ()
    destination_definitions: tuple[str, ...] = ()
    source_urls: tuple[str, ...] = ()

    def env(self) -> dict[str, str]:
        return {
            "AIRBYTE": self.endpoint,
            "AIRBYTE_PREFIX": self.name_prefix,
            "AIRBYTE_AUTH": self.auth_header or "",
            "AIRBYTE_SOURCE_DEFINITIONS": ",".join(self.source_definitions),
            "AIRBYTE_DESTINATION_DEFINITIONS": ",".join(self.destination_definitions),
            "AIRBYTE_SOURCE_URLS": ",".join(self.source_urls),
        }


@dataclass(frozen=True)
class EgressSpec:
    """Allowlist (``host:port`` entries, ``*.suffix:port`` for sub-domains), upstream
    Docker networks the proxy joins, and the optional Airbyte API policy."""

    allow: tuple[str, ...]
    upstream_networks: tuple[str, ...] = ("bridge",)
    airbyte: AirbytePolicy | None = None
    image: str | None = None  # defaults to the sandbox image (it has python)

    def __post_init__(self) -> None:
        bad = [h for h in self.allow if is_denied(h)]
        if bad:
            raise ValueError(f"egress to {bad} is never allowed (public ground truth)")
        for entry in self.allow:
            host, _, port = entry.rpartition(":")
            if not host or not port.isdigit():
                raise ValueError(f"allowlist entry {entry!r} must be host:port")

    def proxy_env(self) -> dict[str, str]:
        allow = list(self.allow)
        if self.airbyte and self.airbyte.endpoint not in allow:
            allow.append(self.airbyte.endpoint)
        env = {"ALLOW": ",".join(allow), "DENY": ",".join(EGRESS_DENYLIST)}
        if self.airbyte:
            env.update(self.airbyte.env())
        return env


async def _docker(*args: str, timeout: float = 60.0) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        "docker",
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


@dataclass
class EgressGateway:
    """The internal network + proxy of one sandbox. Create with :meth:`start`."""

    key: str
    network: str
    proxy: str
    proxy_ip: str
    spec: EgressSpec
    _closed: bool = field(default=False, repr=False)

    @property
    def proxy_url(self) -> str:
        return f"http://{self.proxy_ip}:{PROXY_PORT}"

    def sandbox_env(self) -> dict[str, str]:
        url = self.proxy_url
        env = {}
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env[k] = url
        env["NO_PROXY"] = env["no_proxy"] = ""
        return env

    def sandbox_docker_args(self) -> list[str]:
        args = ["--network", self.network, "--dns", "127.0.0.1"]
        for k, v in self.sandbox_env().items():
            args += ["--env", f"{k}={v}"]
        return args

    @classmethod
    async def start(cls, key: str, spec: EgressSpec, image: str) -> EgressGateway:
        key = key.replace("_", "-")
        network, proxy = f"elt-int-{key}", f"elt-pxy-{key}"
        code, _, err = await _docker(
            "network", "create", "--internal", "--label", f"{NETWORK_LABEL}=1", network
        )
        if code != 0:
            raise RuntimeError(f"creating network {network} failed: {err.strip()}")
        gw = cls(key=key, network=network, proxy=proxy, proxy_ip="", spec=spec)
        try:
            env_args: list[str] = []
            for k, v in spec.proxy_env().items():
                env_args += ["--env", f"{k}={v}"]
            code, _, err = await _docker(
                "run", "-d", "--name", proxy,
                "--label", f"{LABEL}=1", "--label", "elt-rl.role=egress-proxy",
                "--network", network,
                "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", "65534:65534", "--memory", "96m", "--memory-swap", "96m",
                "--pids-limit", "128", "--cpus", "0.5",
                "--mount",
                f"type=bind,source={PROXY_SCRIPT},target=/proxy/egress_proxy.py,readonly",
                *env_args,
                spec.image or image,
                "python", "-I", "-u", "/proxy/egress_proxy.py",
            )  # fmt: skip
            if code != 0:
                raise RuntimeError(f"starting proxy {proxy} failed: {err.strip()}")
            for net in spec.upstream_networks:
                code, _, err = await _docker("network", "connect", net, proxy)
                if code != 0:
                    raise RuntimeError(f"connecting {proxy} to {net} failed: {err.strip()}")
            code, out, err = await _docker("inspect", proxy)
            if code != 0:
                raise RuntimeError(f"inspecting {proxy} failed: {err.strip()}")
            nets = json.loads(out)[0]["NetworkSettings"]["Networks"]
            gw.proxy_ip = nets[network]["IPAddress"]
            await gw._wait_ready()
        except BaseException:
            await gw.cleanup()
            raise
        return gw

    async def _wait_ready(self, timeout: float = 20.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            _, out, _ = await _docker("logs", self.proxy)
            if '"event": "listening"' in out:
                return
            await asyncio.sleep(0.2)
        raise RuntimeError(f"proxy {self.proxy} did not start: {out[-500:]}")

    async def decisions(self) -> list[dict]:
        """The proxy's JSON log lines (allow / deny decisions)."""
        _, out, _ = await _docker("logs", self.proxy)
        events = []
        for line in out.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        return events

    async def cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        for args in (("rm", "-f", "-v", self.proxy), ("network", "rm", self.network)):
            try:
                code, _, err = await _docker(*args, timeout=60)
                if code != 0 and "No such" not in err and "not found" not in err:
                    logger.warning("egress cleanup %s failed: %s", args, err.strip())
            except Exception as e:  # cleanup must not raise
                logger.warning("egress cleanup %s failed: %s", args, e)


async def list_internal_networks() -> list[str]:
    code, out, _ = await _docker(
        "network", "ls", "--filter", f"label={NETWORK_LABEL}=1", "--format", "{{.Name}}"
    )
    return [n for n in out.splitlines() if n.strip()] if code == 0 else []
