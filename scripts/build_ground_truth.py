"""Build ground truth for the toy tasks by running the gold solution.

For each toy task: start a real rollout (fresh namespace + sandbox), drive the
`gold` scripted policy through the message env, export every data model table
and write ``_private/ground_truth/<model>.csv``; expected raw row counts are
counted directly from the source files. Needs Docker and the sandbox image.

    uv run python scripts/build_ground_truth.py [task ...]
"""

from __future__ import annotations

import asyncio
import sys

import duckdb

from elt_rl import grader
from elt_rl.env import ELTRollout
from elt_rl.scripted import policy_messages, run_scripted
from elt_rl.tasks import load_toy_task, toy_task_names
from elt_rl.tasks.loader import TaskBundle


def source_row_counts(task: TaskBundle) -> dict[str, int]:
    con = duckdb.connect()
    counts = {}
    for t in task.source_tables:
        path = str(task.source_file(t))
        reader = (
            "read_csv(?, header = true)"
            if t.format == "csv"
            else ("read_json(?, format = 'newline_delimited')")
        )
        counts[t.name] = con.execute(f"SELECT count(*) FROM {reader}", [path]).fetchone()[0]
    return counts


async def build(name: str) -> None:
    task = load_toy_task(name)
    r = await ELTRollout.start(task)
    try:

        async def no_grade(_messages):
            return 0.0, {}

        result = await run_scripted(
            r.message_env(reward_fn=no_grade), policy_messages(task, "gold")
        )
        assert r.tools.stats.submitted, f"{name}: gold policy did not submit"
        await r.freeze()
        models = {}
        for m in task.model_names:
            table = r.adapter.fetch_table(r.namespace, r.namespace.models_schema, m)
            if table is None:
                raise RuntimeError(f"{name}: gold run did not build model {m}")
            models[m] = table
        grader.write_ground_truth(task, models, source_row_counts(task))
        print(
            f"{name}: {result.turns} turns, models {[(m, len(t.rows)) for m, t in models.items()]}"
        )
    finally:
        await r.cleanup()


async def main(names: list[str]) -> None:
    for n in names or toy_task_names():
        await build(n)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
