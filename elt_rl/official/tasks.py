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

``credentialed_policy`` is the network policy of a credentialed sandbox for one
rollout (episode or replay): the adapter's egress hosts plus the Airbyte API behind
the per-rollout ``AirbyteGuard`` (name prefix, allowed connector definitions, the
task's own flat-file URLs, injected credentials).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

from elt_rl.destinations.base import DestinationAdapter, Namespace
from elt_rl.el_backends.airbyte import name_prefix
from elt_rl.el_backends.airbyte_api import FILE_SOURCE_DEFINITION, AirbyteCredentials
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
    if "snowflake" in config and "destination_snowflake" in defs:
        ab["snowflake_definition_id"] = defs["destination_snowflake"]["id"]
    config["Airbyte"] = {"config": ab}
    return config


def credentialed_policy(
    task: TaskBundle,
    adapter: DestinationAdapter,
    namespace: Namespace,
    definitions: dict[str, Any] | None = None,
    credentials: AirbyteCredentials | None = None,
):
    """NetworkPolicy of a credentialed sandbox of ``namespace`` (see module docstring)."""
    from elt_rl.official.services import NETWORK
    from elt_rl.sandbox.local_docker import AirbytePolicy, NetworkPolicy

    defs = definitions or airbyte_definitions()
    creds = credentials or AirbyteCredentials.load()
    allow = tuple(adapter.egress_hosts())
    sources = [FILE_SOURCE_DEFINITION]
    if "custom_api" in defs:
        sources.insert(0, defs["custom_api"]["id"])
    dest_definition = {"snowflake": "destination_snowflake", "postgres": "destination_postgres"}
    dest = defs.get(dest_definition.get(adapter.name, ""), {}).get("id")
    if not dest:  # an empty list would let the guard accept any destination connector
        raise ValueError(f"no Airbyte destination definition for adapter {adapter.name!r}")
    return NetworkPolicy(
        mode="allowlist",
        allow_hosts=allow,
        # Airbyte is reachable on the sources network; cloud warehouses need the internet.
        upstream_networks=(NETWORK, "bridge") if allow else (NETWORK,),
        airbyte=AirbytePolicy(
            endpoint=AIRBYTE_ENDPOINT,
            name_prefix=name_prefix(namespace),
            auth_header=creds.auth_header,
            source_definitions=tuple(sources),
            destination_definitions=(dest,),
            source_urls=tuple(f["path"] for f in task.config.get("flat_files") or []),
        ),
    )
