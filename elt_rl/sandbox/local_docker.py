"""Local Docker implementation of tinker-cookbook's ``SandboxInterface``.

One container per rollout:

* ``--network none`` (local mode; see :class:`NetworkPolicy`); CPU / memory /
  pids limits; all capabilities dropped; ``no-new-privileges``; read-only root
  filesystem.
* Writable space is only size-limited tmpfs inside the container:
  ``/workspace`` (task files, copied in with ``tar``; never a bind mount of the
  task folder, so ``_private/`` and ``source_data/`` cannot leak), ``/tmp`` and
  ``/warehouse`` (the agent-writable warehouse state, e.g. DuckDB models db).
  Nothing the agent writes can land on the host disk.
* The only bind mounts are the ones the destination adapter asks for, and they
  must be read-only (DuckDB: the rollout's raw database folder).
* Commands run as the host user's uid/gid with an in-container ``timeout``
  (``-k`` escalates to SIGKILL; the whole process group is signalled);
  stdout/stderr are capped while streaming.

Freezing (:meth:`suspend`, then :meth:`export_tar`, then :meth:`stop`): SIGSTOP
every sandbox process, copy out what the grader needs, then kill the container.
``cleanup()`` force-removes the container and is idempotent.

Infrastructure errors (Phase 3): when a ``docker exec`` fails at the Docker
level, :meth:`classify_failure` decides whose fault it is. If a trivial probe
exec still works, the container is healthy and the failure is the command's own
(the agent's). Otherwise, evidence that the sandbox hit its pids / memory / disk
limit or that its PID 1 died (the agent can kill it) means the agent caused it.
Only what is left is an infrastructure error: :meth:`run_command` retries it
once and records a second failure in :attr:`infra_failures`.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import shlex
import tarfile
import time
from dataclasses import dataclass, field

from tinker_cookbook.sandbox.sandbox_interface import SandboxResult, SandboxTerminatedError

from elt_rl.destinations.base import Mount
from elt_rl.sandbox.egress import (  # noqa: F401  (re-exported)
    EGRESS_DENYLIST,
    AirbytePolicy,
    EgressGateway,
    EgressSpec,
)
from elt_rl.truncation import CappedBuffer

logger = logging.getLogger(__name__)

DEFAULT_IMAGE = os.environ.get("ELT_RL_SANDBOX_IMAGE", "elt-rl-sandbox:0.1")
LABEL = "elt-rl.sandbox"
WORKDIR = "/workspace"
DEFAULT_MAX_OUTPUT_BYTES = 128 * 1024


# Phase 2 D3: max(512 MiB, 2 x measured peak of a gold rollout); see docs/design_notes.md.
DEFAULT_MEMORY = "512m"
MAX_EXPORT_BYTES = 300 * 1024 * 1024


@dataclass(frozen=True)
class SandboxLimits:
    cpus: float = 1.0
    memory: str = DEFAULT_MEMORY
    pids: int = 256
    # The tmpfs sizes add up to less than ``memory`` (tmpfs pages are charged to
    # the container's memory cgroup), so filling them hits ENOSPC, not the OOM killer.
    workspace_size: str = "128m"
    tmp_size: str = "64m"
    state_size: str = "192m"


@dataclass(frozen=True)
class NetworkPolicy:
    """Sandbox network access.

    ``mode="none"`` (local, credential-free mode): no network interface at all.
    ``mode="allowlist"`` (credentialed mode, Phase 4): the sandbox sits on its own
    ``--internal`` network whose only way out is an allowlisting proxy sidecar
    (:mod:`elt_rl.sandbox.egress`). ``allow_hosts`` are ``host:port`` entries
    (``host`` alone means port 443); :data:`EGRESS_DENYLIST` stays blocked even if
    listed. ``airbyte`` adds the Airbyte API with its per-rollout policy.
    """

    mode: str = "none"
    allow_hosts: tuple[str, ...] = field(default_factory=tuple)
    upstream_networks: tuple[str, ...] = ("bridge",)
    airbyte: AirbytePolicy | None = None

    def egress_spec(self) -> EgressSpec:
        allow = tuple(h if ":" in h else f"{h}:443" for h in self.allow_hosts)
        return EgressSpec(
            allow=allow, upstream_networks=self.upstream_networks, airbyte=self.airbyte
        )

    def docker_args(self) -> list[str]:
        """Static ``docker run`` network args (``mode="none"`` only; the allowlist
        needs a gateway started per sandbox, see :meth:`LocalDockerSandbox.create`)."""
        if self.mode == "none":
            if self.allow_hosts or self.airbyte:
                raise ValueError("allow_hosts / airbyte need mode='allowlist'")
            return ["--network", "none"]
        if self.mode == "allowlist":
            self.egress_spec()  # validates; refuses EGRESS_DENYLIST
            raise RuntimeError("mode='allowlist' needs an EgressGateway (use create())")
        raise ValueError(f"unknown network mode {self.mode!r}")


# stderr of the docker CLI itself (not of the command it runs) when an exec fails.
DOCKER_FAILURE_RE = re.compile(
    r"Error response from daemon|OCI runtime|Cannot connect to the Docker daemon"
    r"|is not running|No such container|failed to create (?:shim|task)"
    r"|resource temporarily unavailable|cannot allocate memory",
    re.IGNORECASE,
)


def looks_like_docker_failure(exit_code: int, stderr: str) -> bool:
    """Whether a failed exec *may* have failed at the Docker level. Only a hint:
    the agent's own command can print anything, so callers confirm with
    :meth:`LocalDockerSandbox.classify_failure` (a probe exec)."""
    return exit_code != 0 and bool(DOCKER_FAILURE_RE.search(stderr or ""))


@dataclass(frozen=True)
class LimitEvidence:
    """Whether the sandbox hit a resource limit or lost its PID 1 (agent-caused)."""

    oom_killed: bool = False
    container_exited: bool = False
    pids_at_limit: bool = False
    memory_near_limit: bool = False
    disk_full: bool = False
    detail: str = ""

    @property
    def hit(self) -> bool:
        return (
            self.oom_killed
            or self.container_exited
            or self.pids_at_limit
            or self.memory_near_limit
            or self.disk_full
        )


async def _docker(
    *args: str, stdin: bytes | None = None, timeout: float = 60.0
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        "docker",
        *args,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


def _tar_files(files: dict[str, str | bytes], uid: int, gid: int) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        dirs: set[str] = set()
        for rel in sorted(files):
            parts = rel.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                dirs.add("/".join(parts[:i]))
        for d in sorted(dirs):
            info = tarfile.TarInfo(d)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.uid, info.gid = uid, gid
            info.mtime = int(time.time())
            tar.addfile(info)
        for rel, content in sorted(files.items()):
            data = content.encode() if isinstance(content, str) else content
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            info.mode = 0o644
            info.uid, info.gid = uid, gid
            info.mtime = int(time.time())
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class LocalDockerSandbox:
    """A per-rollout Docker container implementing ``SandboxInterface``."""

    def __init__(
        self, container_name: str, uid: int, gid: int, limits: SandboxLimits | None = None
    ):
        self._name = container_name
        self._uid = uid
        self._gid = gid
        self._limits = limits or SandboxLimits()
        self._closed = False
        self._stopped = False
        # Credentialed mode: the internal network + egress proxy of this sandbox.
        self.gateway: EgressGateway | None = None
        # Infrastructure failures that survived one retry (see module docstring).
        self.infra_failures: list[str] = []
        # Why the last export_tar returned None: "too_big", "timeout" or "failed: ...".
        self.last_export_error: str | None = None

    @property
    def sandbox_id(self) -> str:
        return self._name

    @classmethod
    async def create(
        cls,
        rollout_id: str,
        *,
        image: str = DEFAULT_IMAGE,
        mounts: list[Mount] | None = None,
        files: dict[str, str | bytes] | None = None,
        limits: SandboxLimits | None = None,
        network: NetworkPolicy | None = None,
        state_dir: str | None = None,
        state_files: dict[str, bytes] | None = None,
        startup_timeout: float = 60.0,
    ) -> LocalDockerSandbox:
        """Start the container. ``state_dir`` (e.g. ``/warehouse``) becomes a
        size-limited tmpfs pre-filled with ``state_files``."""
        limits = limits or SandboxLimits()
        network = network or NetworkPolicy()
        for m in mounts or []:
            if not m.read_only:
                raise ValueError(f"writable host mount refused: {m.host_path}")
        uid, gid = os.getuid(), os.getgid()
        name = f"elt-sbx-{rollout_id}".replace("_", "-")
        gateway: EgressGateway | None = None
        if network.mode == "allowlist":
            gateway = await EgressGateway.start(rollout_id, network.egress_spec(), image)
            network_args = gateway.sandbox_docker_args()
        else:
            network_args = network.docker_args()
        args = [
            "run",
            "-d",
            "--name",
            name,
            "--label",
            f"{LABEL}=1",
            "--label",
            f"elt-rl.rollout={rollout_id}",
            *network_args,
            "--cpus",
            str(limits.cpus),
            "--memory",
            limits.memory,
            "--memory-swap",
            limits.memory,
            "--pids-limit",
            str(limits.pids),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,exec,size={limits.tmp_size},mode=1777",
            "--tmpfs",
            f"{WORKDIR}:rw,exec,size={limits.workspace_size},uid={uid},gid={gid},mode=0755",
            "--user",
            f"{uid}:{gid}",
            "--env",
            f"HOME={WORKDIR}",
            "--workdir",
            WORKDIR,
        ]
        if state_dir:
            args += [
                "--tmpfs",
                f"{state_dir}:rw,exec,size={limits.state_size},uid={uid},gid={gid},mode=0755",
            ]
        for m in mounts or []:
            args += [
                "--mount",
                f"type=bind,source={m.host_path},target={m.container_path},readonly",
            ]
        args += [image, "sleep", "infinity"]
        try:
            code, _out, err = await _docker(*args, timeout=startup_timeout)
        except BaseException:
            if gateway is not None:
                await gateway.cleanup()
            raise
        if code != 0:
            # The name may be taken by a half-created container; remove it.
            await _docker("rm", "-f", name, timeout=30)
            if gateway is not None:
                await gateway.cleanup()
            raise RuntimeError(f"docker run failed for {name}: {err.strip()}")
        sandbox = cls(name, uid, gid, limits)
        sandbox.gateway = gateway
        try:
            if files:
                await sandbox.put_files(files)
            if state_dir and state_files:
                await sandbox.put_files(state_files, dest=state_dir)
        except BaseException:
            await sandbox.cleanup()
            raise
        return sandbox

    async def put_files(self, files: dict[str, str | bytes], dest: str = WORKDIR) -> None:
        await self.put_tar(_tar_files(files, self._uid, self._gid), dest)

    async def put_tar(self, data: bytes, dest: str = WORKDIR) -> None:
        """Extract a tar archive *inside* the sandbox (never on the host)."""
        code, _, err = await _docker(
            "exec", "-i", self._name, "tar", "-x", "-C", dest, stdin=data, timeout=60
        )
        if code != 0:
            raise RuntimeError(f"copying files into {self._name} failed: {err.strip()}")

    def _check_open(self) -> None:
        if self._closed:
            raise SandboxTerminatedError(f"sandbox {self._name} was cleaned up")

    async def send_heartbeat(self, timeout: int = 30) -> None:
        return None

    async def run_command(
        self,
        command: str,
        workdir: str | None = None,
        timeout: int = 60,
        max_output_bytes: int | None = None,
    ) -> SandboxResult:
        """Run ``command``; a Docker-level failure that is neither the agent's nor
        a limit hit is retried once, and recorded in :attr:`infra_failures` if
        it fails again."""
        self._check_open()
        res = await self._run_command_once(command, workdir, timeout, max_output_bytes)
        if not looks_like_docker_failure(res.exit_code, res.stderr):
            return res
        kind = await self.classify_failure()
        res.metrics["failure_kind"] = {"healthy": 0.0, "limits": 1.0, "infra": 2.0}[kind]
        if kind != "infra":
            return res
        logger.warning("%s: exec failed at the Docker level, retrying once", self._name)
        res = await self._run_command_once(command, workdir, timeout, max_output_bytes)
        if (
            looks_like_docker_failure(res.exit_code, res.stderr)
            and await self.classify_failure() == "infra"
        ):
            self.infra_failures.append(f"exec: {res.stderr.strip()[:300]}")
        return res

    async def _run_command_once(
        self,
        command: str,
        workdir: str | None,
        timeout: int,
        max_output_bytes: int | None,
    ) -> SandboxResult:
        cap = max_output_bytes or DEFAULT_MAX_OUTPUT_BYTES
        args = ["exec", "-i", "-w", workdir or WORKDIR, self._name]
        # In-container timeout so the process really dies; -k escalates to SIGKILL.
        args += ["timeout", "-k", "5", str(int(timeout)), "bash", "-c", command]
        start = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            "docker",
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_buf, err_buf = CappedBuffer(cap), CappedBuffer(cap)

        async def pump(stream: asyncio.StreamReader, buf: CappedBuffer) -> None:
            while chunk := await stream.read(65536):
                buf.feed(chunk)

        assert proc.stdout is not None and proc.stderr is not None
        timed_out = False
        try:
            await asyncio.wait_for(
                asyncio.gather(pump(proc.stdout, out_buf), pump(proc.stderr, err_buf), proc.wait()),
                timeout=timeout + 15,
            )
        except TimeoutError:
            timed_out = True
            proc.kill()
            await proc.wait()
        code = proc.returncode if proc.returncode is not None else -1
        if code == 124 or timed_out:
            timed_out = True
            code = 124
        stderr = err_buf.text()
        if timed_out:
            stderr += f"\n[command timed out after {timeout}s]"
        return SandboxResult(
            stdout=out_buf.text(),
            stderr=stderr,
            exit_code=code,
            metrics={
                "duration_s": time.monotonic() - start,
                "timed_out": float(timed_out),
                "stdout_bytes": float(out_buf.total),
                "stderr_bytes": float(err_buf.total),
            },
        )

    async def read_file(
        self, path: str, max_bytes: int | None = None, timeout: int = 60
    ) -> SandboxResult:
        self._check_open()
        q = shlex.quote(path)
        cmd = f"head -c {int(max_bytes)} -- {q}" if max_bytes else f"cat -- {q}"
        return await self.run_command(cmd, timeout=timeout, max_output_bytes=max_bytes)

    async def write_file(
        self, path: str, content: str | bytes, executable: bool = False, timeout: int = 60
    ) -> SandboxResult:
        self._check_open()
        data = content.encode() if isinstance(content, str) else content
        q = shlex.quote(path)
        script = f'mkdir -p "$(dirname -- {q})" && cat > {q}'
        if executable:
            script += f" && chmod +x {q}"
        try:
            code, out, err = await _docker(
                "exec", "-i", "-w", WORKDIR, self._name, "sh", "-c", script,
                stdin=data, timeout=timeout,
            )  # fmt: skip
        except TimeoutError:
            return SandboxResult(stdout="", stderr="write timed out", exit_code=124)
        return SandboxResult(stdout=out, stderr=err, exit_code=code)

    async def suspend(self) -> bool:
        """SIGSTOP every process of the sandbox user (except PID 1) so nothing can
        change state any more; files stay readable for :meth:`export_tar`.
        Returns False if the signal could not be sent (e.g. pids exhausted)."""
        if self._closed:
            return False
        try:
            code, _, _ = await _docker(
                "exec", self._name, "sh", "-c", "kill -STOP -1 2>/dev/null; exit 0", timeout=30
            )
        except TimeoutError:
            return False
        return code == 0

    async def export_tar(
        self,
        paths: list[str],
        cwd: str,
        exclude: list[str] | None = None,
        max_bytes: int = MAX_EXPORT_BYTES,
        timeout: float = 120.0,
    ) -> bytes | None:
        """``tar -c`` of ``paths`` (relative to ``cwd``) from inside the sandbox.

        Missing paths are skipped. Returns None if tar fails or the archive is
        larger than ``max_bytes``. The archive is untrusted: callers read members
        in memory (regular files only) and never extract it on the host.
        """
        self.last_export_error = None
        if self._closed:
            self.last_export_error = "failed: sandbox closed"
            return None
        quoted = " ".join(shlex.quote(p) for p in paths)
        excl = " ".join(f"--exclude={shlex.quote(e)}" for e in exclude or [])
        script = "\n".join(
            [
                f"cd {shlex.quote(cwd)} || exit 3",
                "set --",
                f"for p in {quoted}; do",
                '  if [ -e "$p" ] || [ -L "$p" ]; then set -- "$@" "$p"; fi',
                "done",
                'if [ "$#" -eq 0 ]; then exec tar -c -T /dev/null; fi',
                f'exec tar -c --one-file-system {excl} -- "$@"',
            ]
        )
        proc = await asyncio.create_subprocess_exec(
            "docker", "exec", self._name, "sh", "-c", script,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
        assert proc.stdout is not None
        chunks: list[bytes] = []
        size = 0
        too_big = False

        async def read_all() -> None:
            nonlocal size, too_big
            while chunk := await proc.stdout.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    too_big = True
                    proc.kill()
                    return
                chunks.append(chunk)
            await proc.wait()

        assert proc.stderr is not None
        err_task = asyncio.ensure_future(proc.stderr.read(65536))
        try:
            await asyncio.wait_for(read_all(), timeout=timeout)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            err_task.cancel()
            self.last_export_error = "timeout"
            return None
        await proc.wait()
        err = (await err_task).decode(errors="replace")
        if too_big:
            self.last_export_error = "too_big"
            return None
        if proc.returncode != 0:
            self.last_export_error = f"failed: {err.strip()[:300]}"
            return None
        return b"".join(chunks)

    # --- failure classification (Phase 3 infra errors) ---------------------------
    async def probe(self, timeout: float = 20.0) -> bool:
        """A trivial exec: True if the container can still run a new process."""
        if self._closed:
            return False
        try:
            code, _, _ = await _docker("exec", self._name, "true", timeout=timeout)
        except TimeoutError:
            return False
        return code == 0

    async def limit_evidence(self) -> LimitEvidence:
        """Host-side evidence (``docker inspect`` / ``docker stats``, plus cgroup
        and ``df`` if an exec still works) that the sandbox hit a limit."""
        details: list[str] = []
        oom = exited = pids_hit = mem_hit = disk_hit = False
        try:
            code, out, _ = await _docker(
                "inspect", "--format", "{{json .State}}", self._name, timeout=30
            )
            if code == 0:
                state = json.loads(out)
                oom = bool(state.get("OOMKilled"))
                exited = not state.get("Running", False) and not self._stopped
                details.append(f"state={state.get('Status')} exit={state.get('ExitCode')}")
        except (TimeoutError, ValueError) as e:
            details.append(f"inspect failed: {e}")
        try:
            code, out, _ = await _docker(
                "stats", "--no-stream", "--format", "{{.PIDs}} {{.MemPerc}}", self._name,
                timeout=30,
            )  # fmt: skip
            if code == 0 and out.split():
                pids_s, mem_s = [*out.split(), "0%"][:2]
                pids = int(pids_s) if pids_s.isdigit() else 0
                mem = float(mem_s.rstrip("%") or 0)
                pids_hit = pids >= 0.9 * self._limits.pids
                mem_hit = mem >= 90.0
                details.append(f"pids={pids} mem={mem}%")
        except TimeoutError:
            details.append("stats timed out")
        try:
            script = (
                "cat /sys/fs/cgroup/pids.events /sys/fs/cgroup/memory.events 2>/dev/null; "
                "df -P /workspace /tmp /warehouse 2>/dev/null | tail -n +2"
            )
            code, out, _ = await _docker("exec", self._name, "sh", "-c", script, timeout=20)
            if code == 0:
                for line in out.splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 0:
                        if parts[0] == "max":  # pids.events: fork refused at the limit
                            pids_hit = True
                        if parts[0] in ("oom", "oom_kill"):
                            oom = True
                    if (
                        len(parts) >= 5
                        and parts[4].endswith("%")
                        and int(parts[4].rstrip("%") or 0) >= 95
                    ):
                        disk_hit = True
                        details.append(f"disk {parts[5] if len(parts) > 5 else ''} full")
        except TimeoutError:
            pass
        return LimitEvidence(
            oom_killed=oom,
            container_exited=exited,
            pids_at_limit=pids_hit,
            memory_near_limit=mem_hit,
            disk_full=disk_hit,
            detail="; ".join(details),
        )

    async def classify_failure(self) -> str:
        """Whose fault is a failed exec: ``"healthy"`` (the container still runs
        new processes, so the failure was the command's own), ``"limits"`` (the
        sandbox hit a limit or its PID 1 died: agent-caused) or ``"infra"``."""
        if await self.probe():
            return "healthy"
        ev = await self.limit_evidence()
        if ev.hit:
            logger.info("%s: limit evidence: %s", self._name, ev)
            return "limits"
        logger.warning("%s: Docker-level failure without limit evidence (%s)", self._name, ev)
        return "infra"

    async def memory_peak_bytes(self) -> int | None:
        """Peak memory of the container's cgroup (cgroup v2 ``memory.peak``)."""
        try:
            code, out, _ = await _docker(
                "exec", self._name, "cat", "/sys/fs/cgroup/memory.peak", timeout=30
            )
        except TimeoutError:
            return None
        return int(out.strip()) if code == 0 and out.strip().isdigit() else None

    async def stop(self) -> None:
        """Kill every process in the sandbox (the container stays until cleanup)."""
        if self._closed:
            return
        self._stopped = True
        await _docker("kill", self._name, timeout=30)

    async def cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            code, _, err = await _docker("rm", "-f", "-v", self._name, timeout=60)
            if code != 0 and "No such container" not in err:
                logger.warning("removing sandbox %s failed: %s", self._name, err.strip())
        except Exception as e:  # cleanup must not raise
            logger.warning("removing sandbox %s failed: %s", self._name, e)
        if self.gateway is not None:
            await self.gateway.cleanup()


async def list_sandbox_containers() -> list[str]:
    """Names of all sandbox containers (running or not) created by this package."""
    code, out, _ = await _docker(
        "ps", "-a", "--filter", f"label={LABEL}=1", "--format", "{{.Names}}"
    )
    return [line for line in out.splitlines() if line.strip()] if code == 0 else []


async def image_exists(image: str = DEFAULT_IMAGE) -> bool:
    try:
        code, _, _ = await _docker("image", "inspect", image, timeout=30)
    except (FileNotFoundError, TimeoutError):
        return False
    return code == 0


def read_tar_members(data: bytes | None, names: list[str] | None = None) -> dict[str, bytes]:
    """Regular-file members of an (untrusted) tar archive, read in memory.

    Symlinks, devices, absolute and ``..`` paths are ignored; ``names`` filters
    by exact member name (``./`` prefix stripped).
    """
    out: dict[str, bytes] = {}
    if not data:
        return out
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            for m in tar:
                name = m.name.removeprefix("./")
                if not m.isreg() or name.startswith("/") or ".." in name.split("/"):
                    continue
                if names is not None and name not in names:
                    continue
                f = tar.extractfile(m)
                if f is not None:
                    out[name] = f.read()
    except tarfile.TarError:
        return {}
    return out
