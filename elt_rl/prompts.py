"""Prompts for ELT rollouts.

The prompt describes the task, the files, the tools and the rules. It never
contains or mentions any reference answer: the agent is graded only on the
warehouse state it leaves behind.
"""

from __future__ import annotations

from tinker_cookbook.renderers.base import Message, Renderer
from tinker_cookbook.tool_use.types import Tool

from elt_rl.destinations.base import DestinationAdapter, Namespace
from elt_rl.el_backends.base import ExtractLoadBackend
from elt_rl.tasks.loader import TaskBundle

SYSTEM_PROMPT = """\
You are a data engineer building an ELT pipeline. You work alone in a sandboxed \
Linux machine without network access, using the tools you are given.

Your task has two parts:
1. Extract-load: load every source table listed in /workspace/config.yaml into \
the raw schema `{raw_schema}` of your {warehouse} warehouse, exactly once each.
2. Transform: build every data model described in /workspace/data_model.yaml as a \
table or view in the schema `{models_schema}`, using dbt. Each model must have \
the model's name and all its listed columns, with one row per record as described.

Files in /workspace:
- config.yaml: the sources and the destination warehouse.
- data_model.yaml: the data models to build.
- schemas/<table>.csv: column descriptions of each source table.
- documentation/: how the extract-load backend and the warehouse work. Read it first.
- elt/: your working folder. The extract-load config goes in /workspace/{el_config_path}.

Tools:
- bash: run a shell command in /workspace (dbt and the duckdb CLI are installed).
- read_file / write_file: read or write a text file.
- run_sync: run the extract-load sync described by /workspace/{el_config_path}.
- sql_query: run one read-only SQL query against your warehouse.
- submit: finish the task.

Rules:
- Your result is checked after you submit: the contents of the raw tables and of \
every data model. Your pipeline is also re-run from scratch: run_sync with \
/workspace/{el_config_path}, then `dbt run` in your dbt project, which must live \
under /workspace/elt/ (only the EL config and the dbt project are kept). It may \
also be re-run on a different version of the source data with the same schema, \
so do not hardcode values. Only tables built by your dbt models count.
- Raw tables can only be written by run_sync.
- Follow the column descriptions exactly (rounding, NULL handling, boolean values).
- Do not load a source more than once into the same table unless you overwrite it.
- Tool outputs are truncated; prefer targeted commands.
- Call submit when you are done. You have a limited number of turns."""

USER_PROMPT = """\
Task `{task}`. Sources: {sources}. Data models to build: {models}.
Start by reading /workspace/documentation/ and /workspace/data_model.yaml."""


def system_prompt(
    adapter: DestinationAdapter, namespace: Namespace, backend: ExtractLoadBackend
) -> str:
    return SYSTEM_PROMPT.format(
        raw_schema=namespace.raw_schema,
        models_schema=namespace.models_schema,
        warehouse=adapter.name,
        el_config_path=backend.config_path,
    )


def user_prompt(task: TaskBundle) -> str:
    models = ", ".join(task.model_names) if task.data_models is not None else "see data_model.yaml"
    sources = ", ".join(t.name for t in task.source_tables)
    return USER_PROMPT.format(task=task.name, sources=sources, models=models)


def initial_messages(
    task: TaskBundle,
    adapter: DestinationAdapter,
    namespace: Namespace,
    backend: ExtractLoadBackend,
    tools: list[Tool],
    renderer: Renderer | None = None,
) -> list[Message]:
    """System + user messages. With a renderer, tool schemas go in the renderer's
    tool-aware prefix (as cookbook recipes do)."""
    sys = system_prompt(adapter, namespace, backend)
    user: Message = {"role": "user", "content": user_prompt(task)}
    if renderer is None:
        return [{"role": "system", "content": sys}, user]
    prefix = renderer.create_conversation_prefix_with_tools(
        tools=[t.to_spec() for t in tools], system_prompt=sys
    )
    return [*prefix, user]
