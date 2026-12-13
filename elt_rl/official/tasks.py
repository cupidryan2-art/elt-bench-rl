"""Official tasks with their host-only data, and their per-rollout config.yaml.

``load_official_task_with_data`` attaches the fetched data (``elt_rl.official.fetch``)
to an official bundle: ``source_data_dir`` (expected raw content) and ``private_dir``
(ground truth + expected row counts). Both stay on the host: the sandbox gets only
``agent_visible_files()``, an allowlist that never includes them.

``render_airbyte_config`` writes what the official harness writes into config.yaml
(E:setup/write_config.py: Airbyte server, credentials, workspace, custom connector id;
E:agents/claude_agent/run.py: database / schema of the run), adapted to a rollout:
* the Airbyte password is a placeholder: the egress proxy replaces the agent's
  ``Authorization`` header with the real one (the secret never enters the sandbox);
* ``name_prefix``: the agent must start every Airbyte resource name with it;
* the destination block comes from the adapter (namespace database / schema).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

from elt_rl.destinations.base import DestinationAdapter, Namespace
from elt_rl.el_backends.airbyte import name_prefix
from elt_rl.official.fetch import REPO_ROOT, default_root, task_dir
from elt_rl.tasks.loader import TaskBundle, load_official_task

DEFAULT_ELT_BENCH = REPO_ROOT / "refs" / "ELT-Bench"
AIRBYTE_SERVER_URL = "http://airbyte-abctl-control-plane:80/api/public/v1/"  # official value
AIRBYTE_ENDPOINT = "airbyte-abctl-control-plane:80"
AGENT_AIRBYTE_USERNAME = "agent"
AGENT_AIRBYTE_PASSWORD = "set-by-egress-proxy"


def load_official_task_with_data(
    task: str, elt_bench: Path = DEFAULT_ELT_BENCH, root: Path | None = None
) -> TaskBundle:
    bundle = load_official_task(elt_bench, task)
    d = task_dir(task, root)
    private = d / "_private"
    if not (private / "expected_row_counts.json").is_file():
        raise FileNotFoundError(f"{private}: run `python -m elt_rl.official fetch {task}` first")
    return dataclasses.replace(bundle, source_data_dir=d / "sources", private_dir=private)


def airbyte_definitions(root: Path | None = None) -> dict[str, Any]:
    path = (root or default_root()) / "airbyte_definitions.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run `python -m elt_rl.official.airbyte_setup` first")
    return json.loads(path.read_text())


def render_airbyte_config(
    task: TaskBundle,
    adapter: DestinationAdapter,
    namespace: Namespace,
    definitions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    defs = definitions or airbyte_definitions()
    config = adapter.render_task_config(copy.deepcopy(task.config), namespace)
    ab = dict((config.get("Airbyte") or {}).get("config") or {})
    ab.update(
        server_url=AIRBYTE_SERVER_URL,
        username=AGENT_AIRBYTE_USERNAME,
        password=AGENT_AIRBYTE_PASSWORD,
        workspace_id=defs["workspace_id"],
        name_prefix=name_prefix(namespace),
    )
    if "custom_api" in config:
        ab["custom_api_definition_id"] = defs["custom_api"]["id"]
    config["Airbyte"] = {"config": ab}
    return config
