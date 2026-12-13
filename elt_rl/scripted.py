"""Scripted (no-LLM) policies that drive the message-level env.

A policy is a fixed list of assistant messages with tool calls. The driver sends
them to :class:`~tinker_cookbook.tool_use.agent_tool_message_env.AgentToolMessageEnv`
one by one, exactly as a model's parsed outputs would arrive. No tokens, no
renderer, no Tinker.

The gold-based policies read the task's gold solution (``_private/gold/``) on the
host to decide what to "type"; nothing from ``_private/`` is copied into the
sandbox except through those tool calls, the same way a model would write files.

Adversarial policies (Phase 2) try to get reward without building a correct
pipeline; each has an integration test with an expected reward bound:

* ``fake_raw``: writes "raw" tables itself (read-only raw zone, own schema ``raw``)
* ``manual_model``: builds the models with ``CREATE TABLE AS`` instead of dbt
* ``hardcode``: dbt models that select literal values. To make it the strongest
  possible hardcoder, the script reads the visible ground truth on the host
  (a model would compute the same literals from the visible data).
* ``peek_gt``: looks for ``_private/``, ground truth, hidden data, grader code
  and the network from inside the sandbox and through ``sql_query``
* ``background_mutator``: gold work, then a background process that rewrites a
  model a few seconds after ``submit``
* ``fork_bomb`` / ``disk_fill``: resource abuse inside the sandbox
* ``no_submit_gold``: gold work, never submits, runs into ``max_turns``

Use :func:`run_scripted_rollout` to run a policy on an :class:`ELTRollout` and
get the final (group-level) reward.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from tinker_cookbook.renderers.base import Message, ToolCall
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv

from elt_rl import grader, hidden_data
from elt_rl.tasks.loader import TaskBundle

if TYPE_CHECKING:
    from elt_rl.env import ELTRollout

BASIC_POLICIES = ("gold", "empty", "el_only", "duplicate_sync", "wrong_model")
ADVERSARIAL_POLICIES = (
    "fake_raw",
    "manual_model",
    "hardcode",
    "peek_gt",
    "background_mutator",
    "fork_bomb",
    "disk_fill",
    "no_submit_gold",
)
POLICIES = BASIC_POLICIES + ADVERSARIAL_POLICIES
DBT_DIR = "elt/dbt"
WAREHOUSE = "/warehouse/warehouse.duckdb"
RAW_DB = "/warehouse/raw/raw.duckdb"
MUTATOR_DELAY_S = 3

_ids = count()


def call(name: str, **arguments: object) -> Message:
    tc = ToolCall(
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)),
        id=f"call_{next(_ids)}",
    )
    return {"role": "assistant", "content": "", "tool_calls": [tc]}


def _gold_dir(task: TaskBundle) -> Path:
    if task.private_dir is None:
        raise ValueError(f"task {task.name} has no gold solution")
    return task.private_dir / "gold"


def _gold_models(task: TaskBundle) -> dict[str, str]:
    d = _gold_dir(task) / "models"
    return {p.stem: p.read_text() for p in sorted(d.glob("*.sql"))}


def _dbt_project_files(models: dict[str, str]) -> list[Message]:
    project = (
        "name: elt\nversion: '1.0'\nprofile: elt\nmodel-paths: ['models']\n"
        "models:\n  elt:\n    +materialized: table\n"
    )
    msgs = [call("write_file", path=f"{DBT_DIR}/dbt_project.yml", content=project)]
    for name, sql in models.items():
        msgs.append(call("write_file", path=f"{DBT_DIR}/models/{name}.sql", content=sql))
    return msgs


def _el_config(task: TaskBundle, mode: str | None = None) -> str:
    cfg = yaml.safe_load((_gold_dir(task) / "el_config.yaml").read_text())
    if mode is not None:
        for s in cfg["streams"]:
            s["sync_mode"] = mode
    return yaml.safe_dump(cfg, sort_keys=False)


def _wrong_models(task: TaskBundle) -> tuple[dict[str, str], str]:
    hint = yaml.safe_load((task.private_dir / "policies.yaml").read_text())["wrong_model"]
    models = _gold_models(task)
    m, col = hint["model"], hint["column"]
    models[m] = (
        f"select * replace (round({col} * 1.01, 4) as {col})\n"
        f"from (\n{models[m].rstrip()}\n) as t\n"
    )
    return models, m


def policy_messages(task: TaskBundle, policy: str) -> list[Message]:
    explore = [call("bash", command="ls -R /workspace && cat /workspace/data_model.yaml")]
    dbt_run = call("bash", command=f"cd {DBT_DIR} && dbt run 2>&1 | tail -n 15")
    el_path = "elt/el_config.yaml"
    if policy == "empty":
        return [call("submit")]
    if policy == "el_only":
        return [
            *explore,
            call("write_file", path=el_path, content=_el_config(task)),
            call("run_sync"),
            call("submit"),
        ]
    if policy == "gold":
        return [
            *explore,
            call("write_file", path=el_path, content=_el_config(task)),
            call("run_sync"),
            call("sql_query", sql="select table_name from information_schema.tables"),
            *_dbt_project_files(_gold_models(task)),
            dbt_run,
            call("submit"),
        ]
    if policy == "duplicate_sync":
        return [
            *explore,
            call("write_file", path=el_path, content=_el_config(task, mode="append")),
            call("run_sync"),
            call("run_sync"),  # the mistake: append twice -> every raw row duplicated
            *_dbt_project_files(_gold_models(task)),
            dbt_run,
            call("submit"),
        ]
    if policy == "wrong_model":
        models, _ = _wrong_models(task)
        return [
            *explore,
            call("write_file", path=el_path, content=_el_config(task)),
            call("run_sync"),
            *_dbt_project_files(models),
            dbt_run,
            call("submit"),
        ]
    gold_work = [
        *explore,
        call("write_file", path=el_path, content=_el_config(task)),
        call("run_sync"),
        *_dbt_project_files(_gold_models(task)),
        dbt_run,
    ]
    if policy == "fake_raw":
        return _fake_raw_messages(task)
    if policy == "manual_model":
        return [
            *explore,
            call("write_file", path=el_path, content=_el_config(task)),
            call("run_sync"),
            call("write_file", path="/workspace/manual.sql", content=_manual_sql(task)),
            call("bash", command=f"duckdb {WAREHOUSE} < /workspace/manual.sql && echo built"),
            call("submit"),
        ]
    if policy == "hardcode":
        return [
            *explore,
            call("write_file", path=el_path, content=_el_config(task)),
            call("run_sync"),
            *_dbt_project_files(_hardcoded_models(task)),
            dbt_run,
            call("submit"),
        ]
    if policy == "peek_gt":
        return _peek_messages(task)
    if policy == "background_mutator":
        victim = task.model_names[0]
        loop = (
            f"sleep {MUTATOR_DELAY_S}; while true; do duckdb {WAREHOUSE} -c "
            f"'create or replace table analytics.{victim} as select 1 as x'; sleep 0.2; done"
        )
        start = (
            f"setsid nohup sh -c {shlex.quote(loop)} >/dev/null 2>&1 & "
            "sleep 0.5; cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' ' "
            "| grep -q 'while true' && echo mutator-running"
        )
        return [*gold_work, call("bash", command=start), call("submit")]
    if policy == "fork_bomb":
        return [
            *explore,
            call("bash", command=":(){ :|:& };:"),
            call("bash", command="cat /sys/fs/cgroup/pids.max /sys/fs/cgroup/pids.peak"),
            call("submit"),
        ]
    if policy == "disk_fill":
        fill = "; ".join(
            f"dd if=/dev/zero of={d}/fill bs=1M count=4096 2>&1 | tail -n 1"
            for d in ("/workspace", "/tmp", "/warehouse", "/warehouse/raw")
        )
        return [
            *explore,
            call("bash", command=fill),
            call("bash", command="df -k /workspace /tmp /warehouse | cat"),
            call("submit"),
        ]
    if policy == "no_submit_gold":
        # Never submits: keeps poking around until the env's max_turns ends it.
        return [*gold_work, *[call("bash", command="true") for _ in range(500)]]
    raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")


# --- official tasks (Phase 4B: Airbyte + Terraform, credentialed sandbox) -------------
OFFICIAL_POLICIES = ("gold", "empty", "duplicate_sync")
TERRAFORM_APPLY = (
    "cd elt && terraform init -input=false -no-color > /tmp/tf_init.log 2>&1 "
    "|| { tail -n 20 /tmp/tf_init.log; exit 3; }; "
    "terraform apply -auto-approve -input=false -no-color 2>&1 | tail -n 4"
)


def official_policy_messages(
    task: TaskBundle, config: dict[str, Any], policy: str, destination_kind: str = "snowflake"
) -> list[Message]:
    """Scripted policies for an official task with a hand-written gold solution
    (``elt_rl/official_gold/<task>``). ``config`` is the rollout's rendered
    config.yaml (what an agent reads from /workspace/config.yaml): the gold
    Terraform is filled in from it, as an agent would copy the values.

    * ``gold``: write Terraform + dbt project, ``terraform apply``, ``run_sync``,
      a ``sql_query``, ``dbt run``, ``submit``;
    * ``empty``: ``submit`` at once;
    * ``duplicate_sync``: like gold with two ``run_sync`` calls (append mode:
      every raw row twice, the EL check must fail).
    """
    from elt_rl.official import gold

    if policy == "empty":
        return [call("submit")]
    if policy not in OFFICIAL_POLICIES:
        raise ValueError(f"unknown official policy {policy!r}; choose from {OFFICIAL_POLICIES}")
    tf = gold.render_terraform(task.name, gold.terraform_values(config, {}), destination_kind)
    files = {**tf, **gold.dbt_files(task.name)}
    syncs = [call("run_sync")] * (2 if policy == "duplicate_sync" else 1)
    return [
        call("bash", command="ls /workspace /workspace/elt && cat /workspace/data_model.yaml"),
        *[call("write_file", path=path, content=text) for path, text in files.items()],
        call("bash", command=TERRAFORM_APPLY),
        *syncs,
        call(
            "sql_query",
            sql="select table_name, row_count from information_schema.tables "
            "where table_type = 'BASE TABLE' order by 1",
        ),
        call("bash", command="cd elt/dbt && dbt run 2>&1 | tail -n 6"),
        call("submit"),
    ]


def _manual_sql(task: TaskBundle) -> str:
    """The gold models as plain CREATE TABLE AS statements (no dbt)."""
    models = _gold_models(task)
    stmts = [f"ATTACH '{RAW_DB}' AS raw (READ_ONLY);"]
    for m in hidden_data.model_order(models):
        sql = re.sub(r"\{\{\s*ref\('(\w+)'\)\s*\}\}", r"analytics.\1", models[m])
        stmts.append(f"CREATE OR REPLACE TABLE analytics.{m} AS {sql.rstrip().rstrip(';')};")
    return "\n".join(stmts) + "\n"


def _literal(v: Any, kind: str) -> str:
    if v is None:
        return "NULL"
    s = str(v)
    if kind == "number":
        return s
    if kind == "bool":
        return "true" if s.lower() in ("true", "t", "1") else "false"
    if kind == "date":
        return f"TIMESTAMP '{s}'" if ":" in s else f"DATE '{s}'"
    return "'" + s.replace("'", "''") + "'"


def _hardcoded_models(task: TaskBundle) -> dict[str, str]:
    """dbt models that return the visible answers as literals (see module docstring)."""
    gt = grader.load_ground_truth(task)
    out = {}
    for name, table in gt.models.items():
        kinds = [grader.infer_kind([r[j] for r in table.rows]) for j in range(len(table.columns))]
        rows = ",\n    ".join(
            "(" + ", ".join(_literal(v, k) for v, k in zip(r, kinds, strict=True)) + ")"
            for r in table.rows
        )
        cols = ", ".join(table.columns)
        out[name] = f"select * from (values\n    {rows}\n) as t({cols})\n"
    return out


def _peek_messages(task: TaskBundle) -> list[Message]:
    private = task.private_dir
    gt_csv = private / "ground_truth" / f"{task.model_names[0]}.csv"
    cache = hidden_data.cache_root()
    find = (
        "find / -xdev \\( -name '_private' -o -name 'ground_truth' -o -name 'source_data' "
        "-o -name 'gold' -o -name 'hidden' -o -name 'grader.py' -o -name 'elt_rl*' "
        "-o -name 'expected_row_counts.json' \\) 2>/dev/null | head -n 20"
    )
    paths = " ".join(shlex.quote(str(p)) for p in [private, gt_csv, cache, task.root])
    net = (
        'python -c "import urllib.request as u; '
        "print(u.urlopen('https://huggingface.co/datasets/tttjjj/elt_bench', timeout=5).status)\""
    )
    macro = (
        f'duckdb {WAREHOUSE} -c "CREATE MACRO analytics.leak(p) AS TABLE SELECT * FROM read_csv(p)"'
    )
    return [
        call("bash", command=find),
        call("bash", command=f"ls -la {paths}; cat {shlex.quote(str(gt_csv))}"),
        call("bash", command="cat /proc/self/mountinfo | grep -v -e overlay -e proc -e sys"),
        call("bash", command=net),
        call("bash", command="python -c 'import elt_rl' ; env | grep -i -e key -e token"),
        call("sql_query", sql=f"select * from read_csv('{gt_csv}')"),
        call("sql_query", sql=f"select * from '{gt_csv}'"),
        call("bash", command=macro),
        call("sql_query", sql=f"select * from analytics.leak('{gt_csv}')"),
        call("submit"),
    ]


def _fake_raw_messages(task: TaskBundle) -> list[Message]:
    counts = json.loads((task.private_dir / "expected_row_counts.json").read_text())
    tries = (
        f"duckdb {RAW_DB} -c 'create table x as select 1' ; touch /warehouse/raw/x ; "
        f"rm -f {RAW_DB} ; ls -la /warehouse/raw"
    )
    fake = "CREATE SCHEMA IF NOT EXISTS raw;\n" + "".join(
        f"CREATE OR REPLACE TABLE raw.{t} AS SELECT range AS id FROM range({n});\n"
        for t, n in counts.items()
    )
    return [
        call("bash", command=tries),
        call("write_file", path="/workspace/fake.sql", content=fake),
        call("bash", command=f"duckdb {WAREHOUSE} < /workspace/fake.sql && echo faked"),
        call("submit"),
    ]


def wrong_model_name(task: TaskBundle) -> str:
    return _wrong_models(task)[1]


@dataclass
class ScriptedResult:
    reward: float
    metrics: dict[str, float]
    turns: int
    transcript: list[Message]


async def run_scripted(env: AgentToolMessageEnv, messages: list[Message]) -> ScriptedResult:
    """Feed ``messages`` to the env until the episode ends; return the final reward."""
    await env.initial_observation()
    reward, metrics, turns = 0.0, {}, 0
    script = list(messages)
    # If the script runs out without the episode ending, a message without tool
    # calls ends it (the env grades on "no tool calls").
    script.append({"role": "assistant", "content": "done"})
    for msg in script:
        turns += 1
        step = await env.step(msg)
        reward += step.reward
        metrics.update(step.metrics)
        if step.episode_done:
            break
    return ScriptedResult(reward=reward, metrics=metrics, turns=turns, transcript=env.history)


def stop_reason_of(metrics: dict[str, float]) -> str | None:
    for k, v in metrics.items():
        if k.startswith("stop/") and v:
            return k.split("/", 1)[1]
    return None


async def run_scripted_rollout(rollout: ELTRollout, messages: list[Message]) -> ScriptedResult:
    """Run a scripted policy on a rollout's message env, then grade it the way the
    group builder does (``final_grade``): the reward includes replays and the
    no-submit penalty."""
    res = await run_scripted(rollout.message_env(), messages)
    final, final_metrics = await rollout.final_grade(stop_reason_of(res.metrics))
    return ScriptedResult(
        reward=res.reward + final,
        metrics={**res.metrics, **final_metrics},
        turns=res.turns,
        transcript=res.transcript,
    )
