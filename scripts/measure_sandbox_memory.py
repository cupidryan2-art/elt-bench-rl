"""Measure the peak memory of a gold rollout's sandbox (Phase 2, D3).

For each toy task: start a rollout, drive the gold policy up to (not including)
``submit``, and sample ``docker stats`` for the container meanwhile; then read
the cgroup v2 ``memory.peak`` of the container (exact peak since start). The
memory limit default is max(512 MiB, 2 x the largest peak).

    uv run python scripts/measure_sandbox_memory.py [--repeat 3]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re

from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.scripted import policy_messages
from elt_rl.tasks import load_toy_task, toy_task_names

_UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "kB": 1000, "MB": 1000**2}


def _parse_mem(text: str) -> int | None:
    m = re.match(r"\s*([\d.]+)\s*([KMG]i?B|B|kB|MB)", text)
    return int(float(m.group(1)) * _UNITS.get(m.group(2), 1)) if m else None


async def sample_stats(name: str, out: list[int], stop: asyncio.Event) -> None:
    while not stop.is_set():
        proc = await asyncio.create_subprocess_exec(
            "docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        stdout, _ = await proc.communicate()
        v = _parse_mem(stdout.decode().split("/")[0])
        if v is not None:
            out.append(v)


async def measure(task_name: str) -> dict:
    task = load_toy_task(task_name)
    # Measure without the limit we are about to choose.
    r = await ELTRollout.start(task, ELTEnvConfig(sandbox_memory="2g"))
    samples: list[int] = []
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_stats(r.sandbox.sandbox_id, samples, stop))
    try:
        env = r.message_env()
        await env.initial_observation()
        msgs = policy_messages(task, "gold")
        assert msgs[-1]["tool_calls"][0].function.name == "submit"
        for msg in msgs[:-1]:
            await env.step(msg)
        peak = await r.sandbox.memory_peak_bytes()
    finally:
        stop.set()
        await sampler
        await r.cleanup()
    return {
        "task": task_name,
        "cgroup_memory_peak_mib": round((peak or 0) / 2**20, 1),
        "docker_stats_max_mib": round(max(samples, default=0) / 2**20, 1),
        "docker_stats_samples": len(samples),
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    rows = []
    for _ in range(args.repeat):
        for t in toy_task_names():
            row = await measure(t)
            rows.append(row)
            print(json.dumps(row))
    peak = max(r["cgroup_memory_peak_mib"] for r in rows)
    print(json.dumps({"max_peak_mib": peak, "suggested_limit_mib": max(512, 2 * peak)}))


if __name__ == "__main__":
    asyncio.run(main())
