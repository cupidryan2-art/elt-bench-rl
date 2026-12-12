"""Local Docker implementation of tinker-cookbook's ``SandboxInterface``.

One container per rollout:

* ``--network none``; CPU / memory / pids limits; all capabilities dropped;
  ``no-new-privileges``; read-only root filesystem.
* ``/workspace`` is a size-limited tmpfs private to the container; the task's
  agent-visible files are copied in with ``tar`` at start (never a bind mount
  of the task folder, so ``_private/`` and ``source_data/`` cannot leak).
* The only bind mounts are the ones the destination adapter asks for
  (DuckDB: the rollout's own database folder at ``/warehouse``).
* Commands run as the host user's uid/gid with an in-container ``timeout``;
  stdout/stderr are capped while streaming.

``cleanup()`` force-removes the container and is idempotent.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import shlex
import tarfile
import time
from dataclasses import dataclass

from tinker_cookbook.sandbox.sandbox_interface import SandboxResult, SandboxTerminatedError

from elt_rl.destinations.base import Mount
from elt_rl.truncation import CappedBuffer

logger = logging.getLogger(__name__)

DEFAULT_IMAGE = os.environ.get("ELT_RL_SANDBOX_IMAGE", "elt-rl-sandbox:0.1")
LABEL = "elt-rl.sandbox"
WORKDIR = "/workspace"
DEFAULT_MAX_OUTPUT_BYTES = 128 * 1024


@dataclass(frozen=True)
class SandboxLimits:
    cpus: float = 1.0
    memory: str = "1g"
    pids: int = 256
    workspace_size: str = "256m"
    tmp_size: str = "128m"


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

    def __init__(self, container_name: str, uid: int, gid: int):
        self._name = container_name
        self._uid = uid
        self._gid = gid
        self._closed = False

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
        startup_timeout: float = 60.0,
    ) -> LocalDockerSandbox:
        limits = limits or SandboxLimits()
        uid, gid = os.getuid(), os.getgid()
        name = f"elt-sbx-{rollout_id}".replace("_", "-")
        args = [
            "run",
            "-d",
            "--name",
            name,
            "--label",
            f"{LABEL}=1",
            "--label",
            f"elt-rl.rollout={rollout_id}",
            "--network",
            "none",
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
        for m in mounts or []:
            spec = f"type=bind,source={m.host_path},target={m.container_path}"
            if m.read_only:
                spec += ",readonly"
            args += ["--mount", spec]
        args += [image, "sleep", "infinity"]
        code, _out, err = await _docker(*args, timeout=startup_timeout)
        if code != 0:
            # The name may be taken by a half-created container; remove it.
            await _docker("rm", "-f", name, timeout=30)
            raise RuntimeError(f"docker run failed for {name}: {err.strip()}")
        sandbox = cls(name, uid, gid)
        try:
            if files:
                await sandbox.put_files(files)
        except BaseException:
            await sandbox.cleanup()
            raise
        return sandbox

    async def put_files(self, files: dict[str, str | bytes], dest: str = WORKDIR) -> None:
        data = _tar_files(files, self._uid, self._gid)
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
        self._check_open()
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

    async def stop(self) -> None:
        """Kill every process in the sandbox (the container stays for inspection)."""
        if self._closed:
            return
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
