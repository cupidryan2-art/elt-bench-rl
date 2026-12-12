"""Loader for the ELT-Bench task bundle format.

An ELT-Bench task bundle (what the agent sees in ``/workspace``) is::

    config.yaml          sources + destination connection info
    data_model.yaml      target models and their columns (free text descriptions)
    schemas/<table>.csv  column descriptions of each source table
    documentation/*.md   connector / tool documentation
    elt/                 agent's working folder (official: elt/main.tf)

The same loader handles three layouts:

* an assembled bundle folder (official ``inputs/<task>/`` or one of our toy tasks);
* the official ELT-Bench repository layout, where ``config.yaml`` and
  ``data_model.yaml`` live in ``elt-bench/<warehouse>/<task>/``, source schemas in
  ``elt-bench/schemas/<task>/`` and documentation in ``documentation/``
  (see :func:`load_official_task`);
* toy tasks additionally have host-only folders ``source_data/`` (the "suppliers")
  and ``_private/`` (gold solution + ground truth). Neither is ever part of
  :meth:`TaskBundle.agent_visible_files`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

PRIVATE_DIR_NAME = "_private"
SOURCE_DATA_DIR_NAME = "source_data"

# config.yaml keys that describe sources (ELT-Bench uses these five).
SOURCE_KEYS = ("postgres", "mongodb", "custom_api", "flat_files", "aws_s3")


@dataclass(frozen=True)
class SourceTable:
    """One source table the agent must extract and load."""

    name: str
    source_type: str
    sync_mode: str | None = None
    path: str | None = None
    format: str | None = None


@dataclass(frozen=True)
class ModelColumn:
    name: str
    description: str = ""


@dataclass(frozen=True)
class DataModelSpec:
    name: str
    description: str = ""
    columns: tuple[ModelColumn, ...] = ()


@dataclass(frozen=True)
class TaskBundle:
    """A loaded task. Paths under ``private_dir`` / ``source_data_dir`` are host-only."""

    name: str
    kind: str  # "toy" | "official"
    config: dict[str, Any]
    config_text: str
    data_model_text: str
    # None when data_model.yaml is not valid YAML (happens in the official repo);
    # the raw text is still given to the agent.
    data_models: tuple[DataModelSpec, ...] | None
    source_tables: tuple[SourceTable, ...]
    schema_files: dict[str, str] = field(default_factory=dict)
    documentation_files: dict[str, str] = field(default_factory=dict)
    extra_files: dict[str, str] = field(default_factory=dict)
    root: Path | None = None
    source_data_dir: Path | None = None
    private_dir: Path | None = None
    # Host folder that relative source paths are resolved against instead of
    # ``root`` (hidden-data replay points it at a perturbed copy of the sources).
    source_root: Path | None = None

    @property
    def model_names(self) -> list[str]:
        return [m.name for m in self.data_models or ()]

    def agent_visible_files(self, config_text: str | None = None) -> dict[str, str]:
        """Files copied into the sandbox workdir (relative path -> text).

        This is an explicit allowlist: ``_private/`` and ``source_data/`` are never
        included. ``config_text`` lets the env substitute a per-rollout config.yaml.
        """
        files = {
            "config.yaml": self.config_text if config_text is None else config_text,
            "data_model.yaml": self.data_model_text,
        }
        files.update(self.schema_files)
        files.update(self.documentation_files)
        files.update(self.extra_files)
        for rel in files:
            assert PRIVATE_DIR_NAME not in Path(rel).parts, rel
            assert SOURCE_DATA_DIR_NAME not in Path(rel).parts, rel
        return files

    def source_file(self, table: SourceTable) -> Path:
        """Host path of a local (toy) source file."""
        if self.source_data_dir is None or table.path is None:
            raise ValueError(f"task {self.name}: source {table.name} has no local file")
        base = self.source_root or self.root
        path = (base / table.path) if base else Path(table.path)
        return path.resolve()

    def with_source_root(self, source_root: Path) -> TaskBundle:
        """The same task reading its source files from ``source_root/<table.path>``."""
        root = Path(source_root)
        return replace(self, source_root=root, source_data_dir=root / SOURCE_DATA_DIR_NAME)


def parse_source_tables(config: dict[str, Any]) -> tuple[SourceTable, ...]:
    tables: list[SourceTable] = []
    for key in SOURCE_KEYS:
        block = config.get(key)
        if not block:
            continue
        if key == "flat_files":
            for entry in block:
                tables.append(
                    SourceTable(
                        name=entry["table"],
                        source_type=key,
                        sync_mode=entry.get("sync_mode"),
                        path=entry.get("path"),
                        format=entry.get("format"),
                    )
                )
        elif key == "aws_s3":
            for entry in block.get("data") or []:
                tables.append(
                    SourceTable(
                        name=entry["table"],
                        source_type=key,
                        sync_mode=entry.get("sync_mode"),
                        path=entry.get("path"),
                    )
                )
        else:
            cfg = block.get("config") or {}
            for name in cfg.get("tables") or []:
                tables.append(
                    SourceTable(name=name, source_type=key, sync_mode=cfg.get("sync_mode"))
                )
    return tuple(tables)


def parse_data_models(text: str) -> tuple[DataModelSpec, ...] | None:
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    if not isinstance(doc, dict):
        return None
    models = []
    for m in doc.get("models") or []:
        cols = tuple(
            ModelColumn(name=c["name"], description=str(c.get("description") or ""))
            for c in m.get("columns") or []
        )
        models.append(
            DataModelSpec(name=m["name"], description=str(m.get("description") or ""), columns=cols)
        )
    return tuple(models)


def _read_dir(root: Path, sub: str, pattern: str = "*") -> dict[str, str]:
    d = root / sub
    if not d.is_dir():
        return {}
    return {
        f"{sub}/{p.relative_to(d).as_posix()}": p.read_text()
        for p in sorted(d.rglob(pattern))
        if p.is_file()
    }


def load_task(path: str | Path) -> TaskBundle:
    """Load an assembled bundle folder (toy task or official ``inputs/<task>``)."""
    root = Path(path).resolve()
    config_text = (root / "config.yaml").read_text()
    data_model_text = (root / "data_model.yaml").read_text()
    config = yaml.safe_load(config_text) or {}
    private = root / PRIVATE_DIR_NAME
    source_data = root / SOURCE_DATA_DIR_NAME
    is_toy = private.is_dir() or source_data.is_dir()
    extra: dict[str, str] = {}
    if not is_toy:
        for rel in ("elt/main.tf", "check_job_status.py"):
            if (root / rel).is_file():
                extra[rel] = (root / rel).read_text()
    else:
        extra.update(_read_dir(root, "elt"))
    return TaskBundle(
        name=root.name,
        kind="toy" if is_toy else "official",
        config=config,
        config_text=config_text,
        data_model_text=data_model_text,
        data_models=parse_data_models(data_model_text),
        source_tables=parse_source_tables(config),
        schema_files=_read_dir(root, "schemas"),
        documentation_files=_read_dir(root, "documentation"),
        extra_files=extra,
        root=root,
        source_data_dir=source_data if source_data.is_dir() else None,
        private_dir=private if private.is_dir() else None,
    )


def load_official_task(
    repo_root: str | Path, task: str, warehouse: str = "snowflake"
) -> TaskBundle:
    """Assemble a task from the official ELT-Bench repository layout.

    Mirrors what ``setup/write_config.py`` copies into ``inputs/<task>/``, minus
    credentials (filled in later by the destination adapter).
    """
    repo = Path(repo_root).resolve()
    task_dir = repo / "elt-bench" / warehouse / task
    config_text = (task_dir / "config.yaml").read_text()
    data_model_text = (task_dir / "data_model.yaml").read_text()
    config = yaml.safe_load(config_text) or {}
    schemas = {
        f"schemas/{p.name}": p.read_text()
        for p in sorted((repo / "elt-bench" / "schemas" / task).glob("*.csv"))
    }
    docs = {
        f"documentation/{p.name}": p.read_text()
        for p in sorted((repo / "documentation").glob("*.md"))
    }
    extra: dict[str, str] = {}
    main_tf = repo / "setup" / "main.tf"
    if main_tf.is_file():
        extra["elt/main.tf"] = main_tf.read_text()
    check = repo / "setup" / "check_job_status.py"
    if check.is_file():
        extra["check_job_status.py"] = check.read_text()
    return TaskBundle(
        name=task,
        kind="official",
        config=config,
        config_text=config_text,
        data_model_text=data_model_text,
        data_models=parse_data_models(data_model_text),
        source_tables=parse_source_tables(config),
        schema_files=schemas,
        documentation_files=docs,
        extra_files=extra,
        root=task_dir,
    )


TOY_TASKS_DIR = Path(__file__).resolve().parent.parent / "toy_tasks"


def toy_task_names() -> list[str]:
    return sorted(
        p.name for p in TOY_TASKS_DIR.iterdir() if p.is_dir() and (p / "config.yaml").is_file()
    )


def load_toy_task(name: str) -> TaskBundle:
    return load_task(TOY_TASKS_DIR / name)
