"""Scripted (no-LLM) policies that drive the message-level env.

A policy is a fixed list of assistant messages with tool calls. The driver sends
them to :class:`~tinker_cookbook.tool_use.agent_tool_message_env.AgentToolMessageEnv`
one by one, exactly as a model's parsed outputs would arrive. No tokens, no
renderer, no Tinker.

The gold-based policies read the task's gold solution (``_private/gold/``) on the
host to decide what to "type"; nothing from ``_private/`` is copied into the
sandbox except through those tool calls, the same way a model would write files.
Ground truth (``_private/ground_truth/``) is never read here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import yaml
from tinker_cookbook.renderers.base import Message, ToolCall
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv

from elt_rl.tasks.loader import TaskBundle

POLICIES = ("gold", "empty", "el_only", "duplicate_sync", "wrong_model")
DBT_DIR = "elt/dbt"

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
    raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")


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
