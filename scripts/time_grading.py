"""Grading time per rollout: live only vs live + replay vs live + replay + hidden.

Runs the gold policy on each toy task and times ``ELTRollout.final_grade`` (the
group-level grading: freeze is already done at submit). The hidden-data variant
is built once per task before timing (cached); its cold build time is reported
separately.

    uv run python scripts/time_grading.py [--repeat 3]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path

from elt_rl import hidden_data
from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.scripted import policy_messages, run_scripted
from elt_rl.tasks import load_toy_task, toy_task_names

MODES = {
    "live": {"replay": False, "hidden_replay": False},
    "live+replay": {"replay": True, "hidden_replay": False},
    "live+replay+hidden": {"replay": True, "hidden_replay": True},
}


async def time_one(task_name: str, mode: str) -> tuple[float, float]:
    task = load_toy_task(task_name)
    r = await ELTRollout.start(task, ELTEnvConfig(**MODES[mode]))
    try:
        await run_scripted(r.message_env(), policy_messages(task, "gold"))
        t0 = time.monotonic()
        reward, _ = await r.final_grade("tool_stopped")
        return time.monotonic() - t0, reward
    finally:
        await r.cleanup()


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    for t in toy_task_names():
        t0 = time.monotonic()
        hidden_data.hidden_variant(load_toy_task(t), Path(tempfile.mkdtemp()))
        cold = time.monotonic() - t0
        hidden_data.hidden_variant(load_toy_task(t))  # warm the default cache
        row: dict[str, object] = {"task": t, "hidden_variant_cold_build_s": round(cold, 3)}
        for mode in MODES:
            times = []
            for _ in range(args.repeat):
                dt, reward = await time_one(t, mode)
                assert reward == 1.0, (t, mode, reward)
                times.append(dt)
            row[f"{mode}_s"] = round(statistics.mean(times), 2)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
