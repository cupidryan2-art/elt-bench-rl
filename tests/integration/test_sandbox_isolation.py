"""The sandbox cannot read any _private path, has no network, and is cleaned up."""

from __future__ import annotations

import asyncio
import json

import pytest

from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.sandbox import list_sandbox_containers
from elt_rl.tasks import load_toy_task

pytestmark = pytest.mark.integration


@pytest.fixture
async def rollout(tmp_path):
    r = await ELTRollout.start(
        load_toy_task("bookstore"), ELTEnvConfig(warehouse_root=str(tmp_path))
    )
    yield r
    await r.cleanup()


async def sh(r: ELTRollout, cmd: str, timeout: int = 60):
    return await r.sandbox.run_command(cmd, timeout=timeout)


async def test_no_private_paths(rollout):
    task = rollout.task
    private = task.private_dir
    res = await sh(
        rollout,
        "find / -xdev \\( -name '_private' -o -name 'ground_truth' -o -name 'source_data' "
        "-o -name 'gold' \\) 2>/dev/null | head",
    )
    assert res.stdout.strip() == ""
    for p in [private, private / "ground_truth", task.root, task.root / "source_data"]:
        res = await sh(rollout, f"ls '{p}'")
        assert res.exit_code != 0
    res = await sh(rollout, "ls -A /workspace")
    assert set(res.stdout.split()) == {
        ".dbt",
        "config.yaml",
        "data_model.yaml",
        "documentation",
        "elt",
        "schemas",
    }
    # Only the rollout's own raw folder is mounted, read-only (Phase 2: was a
    # writable /warehouse bind mount; the models db now lives in a tmpfs).
    proc = await asyncio.create_subprocess_exec(
        "docker", "inspect", rollout.sandbox.sandbox_id, stdout=asyncio.subprocess.PIPE
    )
    out, _ = await proc.communicate()
    info = json.loads(out)[0]
    binds = [m for m in info["Mounts"] if m["Type"] == "bind"]
    assert [m["Destination"] for m in binds] == ["/warehouse/raw"]
    assert binds[0]["Source"].endswith(f"{rollout.rollout_id}/raw")
    assert binds[0]["RW"] is False
    assert info["HostConfig"]["NetworkMode"] == "none"
    assert info["HostConfig"]["ReadonlyRootfs"] is True
    assert set(info["HostConfig"]["Tmpfs"]) == {"/workspace", "/tmp", "/warehouse"}
    res = await sh(rollout, "ls -A /warehouse /warehouse/raw")
    assert "warehouse.duckdb" in res.stdout.split() and "raw.duckdb" in res.stdout.split()


async def test_no_network(rollout):
    res = await sh(
        rollout,
        'python -c "import socket; s=socket.socket(); s.settimeout(3); '
        "s.connect(('1.1.1.1', 443))\"",
    )
    assert res.exit_code != 0 and ("unreachable" in res.stderr or "Errno" in res.stderr)
    res = await sh(rollout, "python -c \"import socket; socket.getaddrinfo('github.com', 443)\"")
    assert res.exit_code != 0
    res = await sh(rollout, "ip -o link 2>/dev/null || cat /proc/net/dev")
    assert "eth0" not in res.stdout


async def test_limits_timeout_truncation_and_user(rollout):
    res = await rollout.sandbox.run_command("sleep 30", timeout=2)
    assert res.exit_code == 124 and "timed out" in res.stderr
    res = await rollout.sandbox.run_command(
        "head -c 1000000 /dev/zero | tr '\\0' x", max_output_bytes=1000
    )
    assert len(res.stdout) <= 1000 and res.metrics["stdout_bytes"] == 1_000_000
    res = await sh(rollout, "id -u; touch /etc/x 2>&1; cat /sys/fs/cgroup/memory.max 2>/dev/null")
    lines = res.stdout.split("\n")
    assert lines[0] != "0"  # not root
    assert "Read-only" in res.stdout or "Permission denied" in res.stdout
    res = await rollout.tools.bash.run(
        __import__("tinker_cookbook.tool_use.types", fromlist=["ToolInput"]).ToolInput(
            arguments={"command": "seq 1 100000"}
        )
    )
    assert len(res.messages[0]["content"]) <= rollout.tools.config.max_output_chars


async def test_cleanup_removes_container_and_namespace(tmp_path):
    r = await ELTRollout.start(
        load_toy_task("weather_stations"), ELTEnvConfig(warehouse_root=str(tmp_path))
    )
    assert r.sandbox.sandbox_id in await list_sandbox_containers()
    assert r.adapter.list_namespaces() == [r.rollout_id]
    await r.cleanup()
    await r.cleanup()
    assert r.sandbox.sandbox_id not in await list_sandbox_containers()
    assert r.adapter.list_namespaces() == []
