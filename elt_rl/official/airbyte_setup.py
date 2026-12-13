"""Publish the custom REST-API source connector for selected official tasks.

SPDX-License-Identifier: CC-BY-SA-4.0. Unlike the rest of this repository (MIT), this
file is under CC BY-SA 4.0 because it is adapted from ELT-Bench
(https://github.com/uiuc-kang-lab/ELT-Bench, by its authors, CC BY-SA 4.0).

Adapted from E:setup/setup_airbyte.py, which imports the whole manifest
(E:setup/elt_snowflake.yaml, 193 streams for 86 tasks) as one Connector Builder
project. Here the manifest is cut down to the streams of the chosen tasks, with the
check stream set to one of them: Airbyte runs the source's check before every sync,
and the official check stream (``alias``) needs data we do not load. Stream
definitions, schemas and ``url_base`` are copied unchanged.

The published definition id and the ids of the built-in connectors the tasks use are
written to ``data/official/airbyte_definitions.json`` (not secret).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

from elt_rl.el_backends.airbyte_api import (
    FILE_SOURCE_DEFINITION,
    POSTGRES_DESTINATION_DEFINITION,
    SNOWFLAKE_DESTINATION_DEFINITION,
    AirbyteClient,
    AirbyteError,
)
from elt_rl.official.fetch import default_root
from elt_rl.tasks.loader import load_official_task

DEFAULT_ELT_BENCH = Path(__file__).resolve().parents[2] / "refs" / "ELT-Bench"


def task_streams(elt_bench: Path, tasks: list[str]) -> list[tuple[str, str]]:
    """(task, stream) pairs of the tasks' custom_api tables."""
    out = []
    for t in tasks:
        bundle = load_official_task(elt_bench, t)
        out += [(t, s.name) for s in bundle.source_tables if s.source_type == "custom_api"]
    return out


def trimmed_manifest(full: dict, tasks: list[str], streams: list[tuple[str, str]]) -> dict:
    """Keep only the stream definitions whose path is ``/<task>/<stream>``."""
    defs = full["definitions"]["streams"]
    keep: dict[str, dict] = {}
    for task, stream in streams:
        hits = [
            k
            for k, d in defs.items()
            if d["retriever"]["requester"].get("path") == f"/{task}/{stream}"
        ]
        if len(hits) != 1:
            raise SystemExit(f"/{task}/{stream}: expected one stream definition, found {hits}")
        keep[hits[0]] = copy.deepcopy(defs[hits[0]])
    m = {
        "version": full["version"],
        "type": full["type"],
        "check": {"type": "CheckStream", "stream_names": [next(iter(keep))]},
        "definitions": {
            "streams": keep,
            "base_requester": copy.deepcopy(full["definitions"]["base_requester"]),
        },
        "streams": [{"$ref": f"#/definitions/streams/{k}"} for k in keep],
        "spec": copy.deepcopy(full["spec"]),
        "schemas": {k: copy.deepcopy(full["schemas"][k]) for k in keep},
    }
    m["metadata"] = {"autoImportSchema": dict.fromkeys(keep, True)}
    return m


def publish(client: AirbyteClient, manifest: dict, name: str) -> str:
    """Publish (or reuse an identical published) Builder project; return its definition id."""
    scope = {"workspaceId": client.workspace_id}
    projects = client.config("connector_builder_projects/list", scope)["projects"]
    same = [p for p in projects if p["name"] == name]
    if same and same[0].get("sourceDefinitionId"):
        p = same[0]
        current = client.config(
            "connector_builder_projects/get_with_manifest",
            {**scope, "builderProjectId": p["builderProjectId"],
             "version": p["activeDeclarativeManifestVersion"]},
        )["declarativeManifest"]["manifest"]  # fmt: skip
        if current != manifest:
            raise SystemExit(f"published connector {name!r} differs from the trimmed manifest")
        return p["sourceDefinitionId"]
    client.config("connector_builder_projects/get_base_image", {"manifest": manifest})
    details = {"name": name, "draftManifest": manifest}
    if same:
        pid = same[0]["builderProjectId"]
        client.config("connector_builder_projects/update",
                      {**scope, "builderProjectId": pid, "builderProject": details})  # fmt: skip
    else:
        pid = client.config(
            "connector_builder_projects/create", {**scope, "builderProject": details}
        )["builderProjectId"]
    return client.config(
        "connector_builder_projects/publish",
        {
            **scope,
            "builderProjectId": pid,
            "name": name,
            "initialDeclarativeManifest": {
                "description": "ELT Bench connector (single-task subset)",
                "version": 1,
                "manifest": manifest,
                "spec": {"connectionSpecification": manifest["spec"]["connection_specification"]},
            },
        },
    )["sourceDefinitionId"]


def check_definitions(client: AirbyteClient) -> dict[str, dict]:
    """Versions of the built-in connectors we rely on (raises if one is missing)."""
    scope = {"workspaceId": client.workspace_id}
    srcs = client.config("source_definitions/list_for_workspace", scope)["sourceDefinitions"]
    dsts = client.config("destination_definitions/list_for_workspace", scope)[
        "destinationDefinitions"
    ]
    found = {}
    for kind, defs, did in (
        ("source_file", srcs, FILE_SOURCE_DEFINITION),
        ("destination_snowflake", dsts, SNOWFLAKE_DESTINATION_DEFINITION),
        ("destination_postgres", dsts, POSTGRES_DESTINATION_DEFINITION),
    ):
        key = "sourceDefinitionId" if kind.startswith("source") else "destinationDefinitionId"
        hit = [d for d in defs if d[key] == did]
        if not hit:
            raise AirbyteError(f"{kind} definition {did} not in this Airbyte")
        found[kind] = {
            "id": did,
            "image": f"{hit[0]['dockerRepository']}:{hit[0]['dockerImageTag']}",
        }
    return found


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tasks", nargs="+", default=["trains"])
    p.add_argument("--elt-bench", type=Path, default=DEFAULT_ELT_BENCH)
    p.add_argument("--name", default=None)
    a = p.parse_args(argv)
    full = yaml.safe_load((a.elt_bench / "setup" / "elt_snowflake.yaml").read_text())
    streams = task_streams(a.elt_bench, a.tasks)
    manifest = trimmed_manifest(full, a.tasks, streams)
    client = AirbyteClient()
    name = a.name or f"Elt Snowflake ({'+'.join(a.tasks)})"
    did = publish(client, manifest, name)
    out = {
        "workspace_id": client.workspace_id,
        "custom_api": {"name": name, "id": did, "streams": [s for _, s in streams],
                       "tasks": a.tasks, "cdk_version": manifest["version"]},
        **check_definitions(client),
    }  # fmt: skip
    path = default_root() / "airbyte_definitions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
