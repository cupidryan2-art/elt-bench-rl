"""Drive the message-level ELT env with scripted assistant messages (no LLM, no Tinker).

    uv run python scripts/scripted_rollout.py --task bookstore --policy gold
    uv run python scripts/scripted_rollout.py --task all --policy all

Policies: gold, empty, el_only, duplicate_sync, wrong_model.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.scripted import POLICIES, policy_messages, run_scripted
from elt_rl.tasks import load_toy_task, toy_task_names


async def run_one(task_name: str, policy: str, config: ELTEnvConfig, verbose: bool) -> dict:
    task = load_toy_task(task_name)
    r = await ELTRollout.start(task, config)
    try:
        res = await run_scripted(r.message_env(), policy_messages(task, policy))
    finally:
        await r.cleanup()
    if verbose:
        for m in res.transcript:
            content = m.get("content") or ""
            calls = [
                f"{tc.function.name}({tc.function.arguments[:80]})"
                for tc in m.get("tool_calls") or []
            ]
            print(f"  [{m['role']}] {str(content)[:200]!r} {calls}")
    keys = ["reward", "el", "t_model", "t_col", "official_style/task_success"]
    summary = {k: round(res.metrics.get(k, float("nan")), 6) for k in keys}
    return {"task": task_name, "policy": policy, "turns": res.turns, **summary}


async def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", default="bookstore", help="toy task name or 'all'")
    ap.add_argument("--policy", default="gold", help=f"one of {POLICIES} or 'all'")
    ap.add_argument("--verbose", action="store_true", help="print the transcript")
    args = ap.parse_args()
    tasks = toy_task_names() if args.task == "all" else [args.task]
    policies = list(POLICIES) if args.policy == "all" else [args.policy]
    config = ELTEnvConfig()
    for t in tasks:
        for p in policies:
            print(json.dumps(await run_one(t, p, config, args.verbose)))


if __name__ == "__main__":
    asyncio.run(main())
