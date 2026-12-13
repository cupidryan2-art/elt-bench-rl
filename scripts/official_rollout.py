"""Credentialed rollout on an official ELT-Bench task (Phase 4B, criterion 2).

    uv run python scripts/official_rollout.py --policy gold --official-eval
    uv run python scripts/official_rollout.py --policy empty,duplicate_sync

The full env path, with a scripted (no-LLM) policy: ``ELTRollout.start`` (a fresh
Snowflake database ``ELTRL_<ROLLOUT_ID>``, a credentialed sandbox behind the egress
proxy with the rollout's AirbyteGuard), the message-level env and its tools
(bash / write_file / run_sync / sql_query / submit), freeze at submit, then
``final_grade``: live grade + replay (the submitted Terraform re-applied under a
fresh prefix and database, synced through Airbyte, ``dbt run``, graded). With
``--official-eval`` the official ELT-Bench evaluator (stage 1 + 2) is run on the
live database before cleanup. Then cleanup and leftover checks (Snowflake
databases, Airbyte resources, containers, networks).

Writes ``<out>/<policy>.json`` per policy (default ``runs/phase4b/``). Prints no
secret and no ground-truth value.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

from elt_rl.env import ELTEnvConfig, ELTRollout, render_config
from elt_rl.official.tasks import load_official_task_with_data
from elt_rl.scripted import OFFICIAL_POLICIES, official_policy_messages, stop_reason_of

OFFICIAL_IMAGE = "elt-rl-sandbox-official:0.1"
REPORT_KEYS = (
    "reward", "grade", "el", "t_model", "t_col", "live/reward", "replay/reward",
    "replay_mismatch", "official_style/task_success", "official_style/stage1_success",
    "official_style/models_passed_frac", "replay/el", "replay/t_model", "live/el",
    "live/t_model",
    "penalty/no_submit", "hidden_replay/ran", "hidden_replay/skipped",
)  # fmt: skip


def _tool_names(msg: dict) -> str:
    return ",".join(tc.function.name for tc in msg.get("tool_calls") or []) or "text"


def _docker_ids(*args: str) -> list[str]:
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    return r.stdout.split()


async def run_policy(task_name: str, policy: str, args: argparse.Namespace) -> dict:
    task = load_official_task_with_data(task_name)
    config = ELTEnvConfig(
        destination="snowflake",
        el_backend="airbyte",
        image=OFFICIAL_IMAGE,
        command_timeout=900,
        max_turns=40,
        max_tool_calls=60,
        replay=not args.no_replay,
    )
    report: dict = {"task": task_name, "policy": policy, "destination": "snowflake",
                    "el_backend": "airbyte 1.5.1"}  # fmt: skip
    timings: dict[str, float] = {}
    t_all = time.monotonic()
    t = time.monotonic()
    rollout = await ELTRollout.start(task, config)
    timings["start (namespace + sandbox + egress proxy)"] = time.monotonic() - t
    report["rollout_id"] = "<rollout id>"
    official = None
    try:
        cfg = render_config(config, task, rollout.adapter, rollout.namespace)
        messages = official_policy_messages(task, cfg, policy)
        env = rollout.message_env()
        await env.initial_observation()
        steps = []
        metrics: dict[str, float] = {}
        for msg in [*messages, {"role": "assistant", "content": "done"}]:
            t = time.monotonic()
            step = await env.step(msg)
            dt = time.monotonic() - t
            metrics.update(step.metrics)
            label = _tool_names(msg)
            if label == "bash":
                cmd = json.loads(msg["tool_calls"][0].function.arguments)["command"]
                label = "bash: " + ("terraform apply" if "terraform" in cmd else
                                    "dbt run" if "dbt run" in cmd else "explore")  # fmt: skip
            out = env.history[-1].get("content") if env.history else ""
            tail = str(out)[-200:] if label != "write_file" else ""
            steps.append({"step": label, "seconds": round(dt, 2), "output_tail": tail})
            if step.episode_done:
                break
        report["turns"] = len(steps)
        report["termination"] = stop_reason_of(metrics) or "unknown"
        report["steps"] = [s for s in steps if s["step"] != "write_file"]
        report["files_written"] = sum(s["step"] == "write_file" for s in steps)
        for s in steps:
            key = f"episode/{s['step']}"
            timings[key] = timings.get(key, 0.0) + s["seconds"]
        t = time.monotonic()
        reward, fm = await rollout.final_grade(report["termination"])
        timings["final_grade (live + replay)"] = time.monotonic() - t
        report["reward"] = reward
        report["breakdown"] = {k: fm[k] for k in REPORT_KEYS if k in fm}
        g = rollout.last_grade
        report["el_tables"] = dict(g.el_tables) if g else {}
        report["models"] = (
            {n: {"correct": m.correct, "columns": dict(m.columns)} for n, m in g.models.items()}
            if g
            else {}
        )
        report["breakdown"].update({k: fm[k] for k in fm if k.startswith(("el/", "model/"))})
        report["grading_times"] = {k: round(v, 2) for k, v in fm.items()
                                   if k.startswith(("time/", "replay/time"))}  # fmt: skip
        report["replay"] = {k: v for k, v in fm.items()
                            if k.startswith("replay/") and "time" not in k}  # fmt: skip
        report["freeze"] = {k: v for k, v in fm.items() if k.startswith("freeze/")}
        report["tool_counts"] = {k: v for k, v in fm.items() if k.startswith("tools/")}
        if args.official_eval and policy == "gold":
            from elt_rl.official.official_eval import run_official_eval

            gt_csv = task.private_dir / "ground_truth" / f"{task_name}.csv"
            t = time.monotonic()
            try:
                official = run_official_eval(
                    rollout.adapter.settings,
                    rollout.namespace,
                    task_name,
                    gt_csv,
                    Path(args.out) / "official_eval_work",
                    Path(args.eval_venv),
                )
            except Exception as e:  # keep the rollout's report
                official = {"error": f"{type(e).__name__}: {e}"[:500]}
            timings["official eval (stage 1 + 2)"] = time.monotonic() - t
            report["official_eval"] = official
    finally:
        t = time.monotonic()
        await rollout.cleanup()
        timings["cleanup (sandbox, Airbyte, database)"] = time.monotonic() - t
    timings["total"] = time.monotonic() - t_all
    report["timings_s"] = {k: round(v, 2) for k, v in timings.items()}
    from elt_rl.el_backends.airbyte import AirbyteBackend

    report["leftovers"] = {
        "snowflake_databases": rollout.adapter.list_namespaces(),
        "airbyte": AirbyteBackend(rollout.adapter).leftovers(),
        "containers": _docker_ids("ps", "-aq", "--filter", "label=elt-rl.sandbox=1"),
        "networks": _docker_ids("network", "ls", "-q", "--filter", "label=elt-rl.network=1"),
    }
    return report


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="trains")
    ap.add_argument("--policy", default="gold", help=f"comma list of {OFFICIAL_POLICIES}")
    ap.add_argument("--official-eval", action="store_true")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--out", default="runs/phase4b")
    ap.add_argument("--eval-venv", default="runs/official_eval_venv")
    args = ap.parse_args()
    ok = True
    for policy in args.policy.split(","):
        rep = await run_policy(args.task, policy, args)
        path = Path(args.out) / f"{args.task}_{policy}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rep, indent=2, default=str) + "\n")
        brief = {k: rep.get(k) for k in ("policy", "reward", "termination", "breakdown",
                                         "el_tables", "timings_s", "leftovers")}  # fmt: skip
        if "official_eval" in rep:
            oe = rep["official_eval"]
            keys = ("stage1_results_log", "stage2", "task_success", "time_s", "versions")
            brief["official"] = {k: oe.get(k) for k in keys}
        print(json.dumps(brief, indent=2, default=str))
        left = rep["leftovers"]
        ok &= not any(left["airbyte"].values()) and not left["snowflake_databases"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
