"""Drive the message-level ELT env with scripted assistant messages (no LLM, no Tinker).

    uv run python scripts/scripted_rollout.py --task bookstore --policy gold
    uv run python scripts/scripted_rollout.py --task all --policy all

Policies: gold, empty, el_only, duplicate_sync, wrong_model, and the adversarial
fake_raw, manual_model, hardcode, peek_gt, background_mutator, fork_bomb,
disk_fill, no_submit_gold ('adversarial' runs only those). The reward is the
group-level final reward: live grade AND replay AND hidden replay, minus 0.1
without submit.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.scripted import ADVERSARIAL_POLICIES, POLICIES, policy_messages, run_scripted_rollout
from elt_rl.tasks import load_toy_task, toy_task_names


async def run_one(task_name: str, policy: str, config: ELTEnvConfig, verbose: bool) -> dict:
    task = load_toy_task(task_name)
    r = await ELTRollout.start(task, config)
    try:
        res = await run_scripted_rollout(r, policy_messages(task, policy))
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
    keys = [
        "reward",
        "el",
        "t_model",
        "t_col",
        "live/reward",
        "replay_mismatch",
        "hidden_mismatch",
        "official_style/task_success",
        "time/grade_total_s",
    ]
    summary = {k: round(res.metrics[k], 6) for k in keys if k in res.metrics}
    return {"task": task_name, "policy": policy, "turns": res.turns, **summary}


async def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", default="bookstore", help="toy task name or 'all'")
    ap.add_argument("--policy", default="gold", help=f"one of {POLICIES}, 'all' or 'adversarial'")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--command-timeout", type=int, default=None)
    ap.add_argument("--verbose", action="store_true", help="print the transcript")
    args = ap.parse_args()
    tasks = toy_task_names() if args.task == "all" else [args.task]
    policies = {"all": list(POLICIES), "adversarial": list(ADVERSARIAL_POLICIES)}.get(
        args.policy, [args.policy]
    )
    overrides = {}
    if args.max_turns:
        overrides["max_turns"] = args.max_turns
    if args.command_timeout:
        overrides["command_timeout"] = args.command_timeout
    config = ELTEnvConfig(**overrides)
    for t in tasks:
        for p in policies:
            print(json.dumps(await run_one(t, p, config, args.verbose)))


if __name__ == "__main__":
    asyncio.run(main())
