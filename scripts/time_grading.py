"""Grading time per rollout: live only vs live + replay vs live + replay + hidden.

Runs the gold policy on each toy task and times ``ELTRollout.final_grade`` (the
group-level grading: freeze is already done at submit). The hidden-data variant
is built once per task before timing (cached); its cold build time is reported
separately.

Also prints the replay's stage breakdown, the grading of a zero-grade rollout
(``empty`` policy) with and without skipping its replays, the same grading with
the EL cache
(``el_cache``, warm: the measured rollouts hit), and the cost of one EL load
against a cache hit for a generated source of ``--large-rows`` rows.

    uv run python scripts/time_grading.py [--repeat 3] [--large-rows 1000000]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from elt_rl import hidden_data
from elt_rl.destinations import DuckDBAdapter
from elt_rl.el_backends.local_loader import LocalLoaderBackend
from elt_rl.el_cache import ELResultCache
from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.scripted import policy_messages, run_scripted
from elt_rl.tasks import load_toy_task, toy_task_names

MODES = {
    "live": {"replay": False, "hidden_replay": False},
    "live+replay": {"replay": True, "hidden_replay": False},
    "live+replay+hidden": {"replay": True, "hidden_replay": True},
    "live+replay+hidden, el_cache": {"replay": True, "hidden_replay": True, "el_cache": True},
}
STAGES = ("namespace", "sandbox", "el_sync", "dbt", "grade", "cleanup")


async def time_one(
    task_name: str, mode: str, policy: str = "gold", **settings: bool
) -> tuple[float, float, dict[str, float]]:
    task = load_toy_task(task_name)
    r = await ELTRollout.start(task, ELTEnvConfig(**MODES[mode], **settings))
    try:
        await run_scripted(r.message_env(), policy_messages(task, policy))
        t0 = time.monotonic()
        reward, metrics = await r.final_grade("tool_stopped")
        return time.monotonic() - t0, reward, metrics
    finally:
        await r.cleanup()


def time_large_load(rows: int) -> dict[str, float]:
    """One load of a ``rows``-row CSV into a fresh raw zone vs a cache hit (which
    includes hashing the source for the key and the cached file before use)."""
    task = load_toy_task("warmup")
    root = Path(tempfile.mkdtemp())
    (table,) = task.source_tables
    header, *body = task.source_file(table).read_text().splitlines()
    big = task.with_source_root(root)
    path = big.source_file(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(header + "\n")
        for i in range(rows):
            f.write(body[i % len(body)] + "\n")
    config = f"streams: [{{source: {table.name}, sync_mode: overwrite}}]"
    backend = LocalLoaderBackend(DuckDBAdapter(root / "warehouses"))
    cache = ELResultCache(root / "cache")
    out: dict[str, float] = {"rows": rows}
    for label in ("load_s", "cache_hit_s"):
        ns = backend.adapter.create_namespace(label)
        t0 = time.monotonic()
        hit = backend.replay_sync(big, ns, config, cache)
        out[label] = round(time.monotonic() - t0, 3)
        assert hit == (label == "cache_hit_s")
        assert backend.adapter.row_count(ns, ns.raw_schema, table.name) == rows
    shutil.rmtree(root)
    return out


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--large-rows", type=int, default=1_000_000)
    args = ap.parse_args()
    for t in toy_task_names():
        t0 = time.monotonic()
        hidden_data.hidden_variant(load_toy_task(t), Path(tempfile.mkdtemp()))
        cold = time.monotonic() - t0
        hidden_data.hidden_variant(load_toy_task(t))  # warm the default cache
        row: dict[str, object] = {"task": t, "hidden_variant_cold_build_s": round(cold, 3)}
        for mode in MODES:
            if "el_cache" in mode:
                await time_one(t, mode)  # fill the cache; not measured
            runs = [await time_one(t, mode) for _ in range(args.repeat)]
            assert all(reward == 1.0 for _, reward, _ in runs), (t, mode)
            row[f"{mode}_s"] = round(statistics.mean(dt for dt, _, _ in runs), 2)
            if MODES[mode]["hidden_replay"]:
                metrics = [m for _, _, m in runs]
                row[f"{mode}: replay stages_s"] = {
                    k: round(statistics.mean(m[f"replay/time_{k}_s"] for m in metrics), 3)
                    for k in STAGES
                }
        for skip in (False, True):
            runs = [
                await time_one(t, "live+replay+hidden", "empty", skip_replay_when_live_zero=skip)
                for _ in range(args.repeat)
            ]
            assert all(reward == 0.0 for _, reward, _ in runs), (t, skip)
            label = "zero grade, replays skipped" if skip else "zero grade, replayed"
            row[f"{label}_s"] = round(statistics.mean(dt for dt, _, _ in runs), 2)
        print(json.dumps(row), flush=True)
    print(json.dumps({"large source": time_large_load(args.large_rows)}))


if __name__ == "__main__":
    asyncio.run(main())
