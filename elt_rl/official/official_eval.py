"""Run ELT-Bench's own evaluator (stage 1 + stage 2) against one rollout's database.

The official scripts are copied **unchanged** from ``refs/ELT-Bench/evaluation``
(``eva_stage1.py``, ``eva_stage2.py``, ``db_connectors.py``, ``table.json``,
``sort_key.json``, ``sql/<task>/``) into a scratch folder, and run there (they
read ``./agent_results``, ``./sql`` and ``./sort_key.json`` relative to the working
directory) with their own pinned dependencies (``numpy<2``, pandas, the Snowflake
connector) in a separate virtualenv, as the official harness would:

* stage 1: ``eva_stage1.py --db_type snowflake --database <ELTRL_...> --only <task>``
  (raw tables exist with the expected row counts -> ``results.log``);
* stage 2: ``eva_stage2.py --database <ELTRL_...> --gt_folder <scratch gt>``
  (model tables vs the ground-truth CSVs, rule ``typed``; ``stage2.json``).

Credentials: the connector kwargs JSON holds the account, user, role, warehouse and
the *path* of the private key (``private_key_file``, ``authenticator
SNOWFLAKE_JWT``), never the key. The ground truth is copied into the scratch folder
for the run and deleted afterwards; only file-level results are returned
(``results.log`` lines, ``stage2.json``, which names columns but holds no values).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from elt_rl.destinations.base import Namespace
from elt_rl.destinations.snowflake_adapter import SnowflakeSettings
from elt_rl.official.fetch import REPO_ROOT

EVAL_SRC = REPO_ROOT / "refs" / "ELT-Bench" / "evaluation"
EVAL_FILES = ("eva_stage1.py", "eva_stage2.py", "db_connectors.py", "table.json", "sort_key.json")
# The official requirements.txt minus the Databricks / Redshift drivers we do not use.
EVAL_REQUIREMENTS = ("numpy<2", "pandas", "snowflake-connector-python")
FOLDER = "rollout"


def ensure_venv(venv: Path) -> Path:
    """A virtualenv with the evaluator's dependencies (created once)."""
    python = venv / "bin" / "python"
    if not python.is_file():
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(venv)], check=True)
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", str(python), *EVAL_REQUIREMENTS],
            check=True,
        )
    return python


def _versions(python: Path) -> dict[str, str]:
    code = (
        "import json, numpy, pandas, snowflake.connector as s;"
        "print(json.dumps({'numpy': numpy.__version__, 'pandas': pandas.__version__,"
        " 'snowflake-connector-python': s.__version__}))"
    )
    r = subprocess.run([str(python), "-c", code], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {}


def run_official_eval(
    settings: SnowflakeSettings,
    namespace: Namespace,
    task: str,
    ground_truth_csv: Path,
    workdir: Path,
    venv: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    workdir, venv = workdir.resolve(), venv.resolve()  # the scripts run with cwd=workdir
    python = ensure_venv(venv)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    for name in EVAL_FILES:
        shutil.copy2(EVAL_SRC / name, workdir / name)
    if (EVAL_SRC / "sql" / task).is_dir():
        shutil.copytree(EVAL_SRC / "sql" / task, workdir / "sql" / task)
    gt_dir = workdir / "gt" / task
    gt_dir.mkdir(parents=True)
    shutil.copy2(ground_truth_csv, gt_dir / ground_truth_csv.name)  # never displayed
    cred = {
        "account": settings.account,
        "user": settings.user,
        "role": settings.role,
        "warehouse": settings.warehouse,
        "authenticator": "SNOWFLAKE_JWT",
        "private_key_file": str(settings.private_key_path),
    }
    (workdir / "credential.json").write_text(json.dumps(cred))
    common = ["--db_type", "snowflake", "--database", namespace.database]
    common += ["--credential", "credential.json"]
    out: dict[str, Any] = {"versions": _versions(python), "database": "<rollout database>"}
    try:
        s1 = subprocess.run(
            [str(python), "eva_stage1.py", "--folder", FOLDER, "--only", task, *common],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=600,
        )
        out["stage1_exit"] = s1.returncode
        log = workdir / "agent_results" / FOLDER / "results.log"
        out["stage1_results_log"] = log.read_text().splitlines() if log.is_file() else []
        if s1.returncode != 0:
            out["stage1_stderr_tail"] = s1.stderr[-1500:]
        s2 = subprocess.run(
            [str(python), "eva_stage2.py", "--folder", FOLDER, "--gt_folder", str(gt_dir.parent),
             *common],
            cwd=workdir, capture_output=True, text=True, timeout=600,
        )  # fmt: skip
        out["stage2_exit"] = s2.returncode
        if s2.returncode != 0:
            out["stage2_stderr_tail"] = s2.stderr[-1500:]
        res = workdir / "agent_results" / FOLDER / "stage2.json"
        out["stage2"] = json.loads(res.read_text()) if res.is_file() else None
        stage1_ok = any(line.startswith(f"Success: {task} ") for line in out["stage1_results_log"])
        tables = (out["stage2"] or {}).get(task, {})
        out["stage1_success"] = stage1_ok
        out["stage2_success"] = bool(tables) and all(t.get("match") for t in tables.values())
        out["task_success"] = stage1_ok and out["stage2_success"]
    finally:
        # Ground truth and the fetched model table leave the scratch folder.
        shutil.rmtree(workdir / "gt", ignore_errors=True)
        shutil.rmtree(workdir / "agent_results" / FOLDER / task, ignore_errors=True)
        (workdir / "credential.json").unlink(missing_ok=True)
        out["time_s"] = round(time.monotonic() - t0, 1)
    return out
