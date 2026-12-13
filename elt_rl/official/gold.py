"""Gold solutions of official tasks (hand-written, ``elt_rl/official_gold/<task>/``).

``render_terraform`` fills the ``{{KEY}}`` placeholders of the Terraform templates
from a rollout's config.yaml (what a model would copy from config.yaml into its
``main.tf``) and returns ``{"elt/<file>.tf": text}``; ``dbt_files`` returns the dbt
project as ``{"elt/dbt/...": text}``. Both are what the scripted gold policy writes
into ``/workspace``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

GOLD_ROOT = Path(__file__).resolve().parents[1] / "official_gold"
_PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def gold_dir(task: str) -> Path:
    d = GOLD_ROOT / task
    if not d.is_dir():
        raise FileNotFoundError(f"no gold solution for official task {task!r}")
    return d


def has_official_gold(task: str) -> bool:
    return (GOLD_ROOT / task / "dbt" / "dbt_project.yml").is_file()


def terraform_values(config: dict[str, Any], destination: dict[str, Any]) -> dict[str, str]:
    """Placeholder values from a rendered config.yaml plus destination-specific values."""
    ab = config["Airbyte"]["config"]
    values = {
        "SERVER_URL": ab["server_url"],
        "AIRBYTE_USERNAME": ab["username"],
        "AIRBYTE_PASSWORD": ab["password"],
        "WORKSPACE_ID": ab["workspace_id"],
        "PREFIX": ab["name_prefix"],
        "CUSTOM_API_DEFINITION_ID": ab.get("custom_api_definition_id", ""),
        "FILES_DEFINITION_ID": ab.get("files_definition_id", ""),
    }
    for f in config.get("flat_files") or []:
        values[f"{f['table'].upper()}_URL"] = f["path"]
    sf = (config.get("snowflake") or {}).get("config") or {}
    if "host" in sf:  # rendered by SnowflakeAdapter.render_task_config (key-pair fields)
        values.update(
            {
                "SNOWFLAKE_DEFINITION_ID": ab.get("snowflake_definition_id", ""),
                "SNOWFLAKE_HOST": sf["host"],
                "SNOWFLAKE_ROLE": sf["role"],
                "SNOWFLAKE_WAREHOUSE": sf["warehouse"],
                "SNOWFLAKE_DATABASE": sf["database"],
                "SNOWFLAKE_SCHEMA": sf["schema"],
                "SNOWFLAKE_USER": sf["username"],
                "SNOWFLAKE_PRIVATE_KEY_PATH": sf["private_key_path"],
            }
        )
    values.update({k: str(v) for k, v in destination.items()})
    return values


def render(text: str, values: dict[str, str]) -> str:
    def sub(m: re.Match) -> str:
        if m.group(1) not in values:
            raise KeyError(f"no value for placeholder {m.group(1)}")
        return values[m.group(1)]

    return _PLACEHOLDER.sub(sub, text)


def render_terraform(task: str, values: dict[str, str], destination_kind: str) -> dict[str, str]:
    tdir = gold_dir(task) / "terraform"
    values = {**values, "DESTINATION_KIND": destination_kind}
    out = {}
    for p in sorted(tdir.glob("*.tf.tmpl")):
        wanted = f"destination_{destination_kind}.tf.tmpl"
        if p.name.startswith("destination_") and p.name != wanted:
            continue
        out[f"elt/{p.name[: -len('.tmpl')]}"] = render(p.read_text(), values)
    return out


def dbt_files(task: str, project_dir: str = "elt/dbt") -> dict[str, str]:
    ddir = gold_dir(task) / "dbt"
    return {
        f"{project_dir}/{p.relative_to(ddir).as_posix()}": p.read_text()
        for p in sorted(ddir.rglob("*"))
        if p.is_file()
    }
