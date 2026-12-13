"""End-to-end check of an official task's gold pipeline through Airbyte.

Phase 4A: credential-free, with a local Postgres standing in for Snowflake
(``--destination postgres``, the default). Phase 4B: ``--destination snowflake``
loads into a per-rollout Snowflake database with the key-pair service user (the
Airbyte destination and dbt use the same key), and dbt runs inside the credentialed
sandbox through the egress proxy instead of a validation container.

The steps (Postgres wording):

1. a rollout namespace (schema ``r_<id>``) in the local Postgres destination;
2. a credentialed-mode sandbox (image ``elt-rl-sandbox-official``) on an internal
   network whose only way out is the egress proxy (Airbyte API only, with the
   per-rollout AirbyteGuard; real Airbyte credentials injected by the proxy);
3. inside it: the gold Terraform (``terraform init`` offline + ``terraform apply``)
   creates the sources, the destination and the connections in Airbyte;
4. the host backend syncs the connections in the state (``run_sync`` semantics);
   row counts and normalized content fingerprints are compared with the fetched
   sources; optionally a second sync shows the duplicate (append) behaviour;
5. the gold dbt project runs in a validation container on the source network
   (dbt-postgres needs a direct TCP connection; the HTTP proxy cannot carry it);
6. our grader grades the namespace against the downloaded ground truth;
7. everything is cleaned up (Airbyte resources, namespace, sandbox, proxy, network).

Writes a JSON report (default ``runs/phase4a/validate_trains.json``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
import uuid
from pathlib import Path

import yaml

from elt_rl import grader
from elt_rl.destinations.postgres_adapter import PostgresAdapter
from elt_rl.el_backends.airbyte import JOB_CONCURRENCY, AirbyteBackend, name_prefix
from elt_rl.el_backends.airbyte_api import (
    JOB_POLL_S,
    POSTGRES_DESTINATION_DEFINITION,
    AirbyteCredentials,
)
from elt_rl.official import gold
from elt_rl.official.services import NETWORK, pg_credentials
from elt_rl.official.tasks import (
    airbyte_definitions,
    credentialed_policy,
    load_official_task_with_data,
    render_airbyte_config,
)
from elt_rl.sandbox.local_docker import LocalDockerSandbox, read_tar_members

OFFICIAL_IMAGE = "elt-rl-sandbox-official:0.1"


def dbt_run_in_validation_container(files: dict[str, str], profile: dict) -> tuple[int, str]:
    """Run ``dbt run`` for the gold project in a throwaway container on the source
    network (validation harness only; never used for agent sandboxes)."""
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="elt_rl_dbt_"))
    try:
        for rel, text in files.items():
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        (tmp / ".dbt").mkdir()
        (tmp / ".dbt" / "profiles.yml").write_text(yaml.safe_dump(profile))
        r = subprocess.run(
            ["docker", "run", "--rm", "--network", NETWORK, "--user", "65534:65534",
             "-e", "HOME=/tmp", "-e", "DBT_SEND_ANONYMOUS_USAGE_STATS=false",
             "--mount", f"type=bind,source={tmp},target=/src,readonly",
             "--tmpfs", "/work:rw,exec,size=64m,mode=1777",
             OFFICIAL_IMAGE, "bash", "-c",
             "cp -r /src/elt /work/ && cd /work/elt/dbt && "
             "dbt run --profiles-dir /src/.dbt --target-path /work/target --log-path /work/logs"],
            capture_output=True, text=True, timeout=600,
        )  # fmt: skip
        return r.returncode, (r.stdout + r.stderr)[-3000:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _docker_ids(*args: str) -> list[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True).stdout.split()


def _adapter(destination: str, task: str):
    if destination == "snowflake":
        from elt_rl.destinations.snowflake_adapter import SnowflakeAdapter

        return SnowflakeAdapter(schema=task)
    return PostgresAdapter()


async def main(args: argparse.Namespace) -> dict:
    t_start = time.monotonic()
    dest_kind = getattr(args, "destination", "postgres")
    report: dict = {
        "task": args.task,
        "destination": "snowflake" if dest_kind == "snowflake" else "postgres (local)",
    }
    task = load_official_task_with_data(args.task)
    adapter = _adapter(dest_kind, args.task)
    concurrency = getattr(args, "job_concurrency", JOB_CONCURRENCY)
    backend = AirbyteBackend(adapter, job_timeout_s=args.job_timeout, job_concurrency=concurrency)
    backend.client.poll_s = getattr(args, "poll", JOB_POLL_S)
    report.update(job_concurrency=concurrency, poll_s=backend.client.poll_s)
    defs = airbyte_definitions()
    rid = f"{args.task}_{uuid.uuid4().hex[:10]}"
    t0 = time.monotonic()
    ns = adapter.create_namespace(rid)
    report["time/create_namespace_s"] = round(time.monotonic() - t0, 1)
    prefix = name_prefix(ns)
    report.update(rollout_id=rid, name_prefix=prefix, namespace=f"{ns.database}.{ns.raw_schema}")
    config = render_airbyte_config(task, adapter, ns, defs)
    policy = credentialed_policy(task, adapter, ns, defs, AirbyteCredentials.load())
    if dest_kind == "snowflake":
        dest_values: dict = {}
    else:
        pg = pg_credentials()
        dest_values = {
            "POSTGRES_DEFINITION_ID": POSTGRES_DESTINATION_DEFINITION,
            "PG_HOST": pg["host_in_docker"],
            "PG_PORT": pg["port_in_docker"],
            "PG_DATABASE": pg["database"],
            "PG_SCHEMA": ns.raw_schema,
            "PG_RAW_DATA_SCHEMA": ns.details["airbyte_schema"],
            "PG_USER": pg["username"],
            "PG_PASSWORD": pg["password"],
        }
    tf_files = gold.render_terraform(
        args.task, gold.terraform_values(config, dest_values), dest_kind
    )
    files: dict[str, str | bytes] = {
        **task.agent_visible_files(config_text=yaml.safe_dump(config, sort_keys=False)),
        **tf_files,
        **adapter.sandbox_files(ns),
    }
    if dest_kind == "snowflake":
        # dbt-snowflake runs in the sandbox itself, through the egress proxy.
        files.update(gold.dbt_files(args.task))
        files[".dbt/profiles.yml"] = yaml.safe_dump(adapter.dbt_profile_for(ns), sort_keys=False)
    sandbox = None
    tfstate = None
    try:
        t0 = time.monotonic()
        sandbox = await LocalDockerSandbox.create(
            rid, image=OFFICIAL_IMAGE, network=policy, files=files
        )
        report["time/sandbox_start_s"] = round(time.monotonic() - t0, 1)
        t0 = time.monotonic()
        r = await sandbox.run_command(
            "cd elt && { terraform init -input=false -no-color > /tmp/init.log 2>&1 "
            "|| { tail -20 /tmp/init.log; exit 3; }; } && "
            "terraform apply -auto-approve -input=false -no-color 2>&1",
            timeout=args.tf_timeout,
            max_output_bytes=200_000,
        )
        report["time/terraform_apply_s"] = round(time.monotonic() - t0, 1)
        report["terraform_exit"] = r.exit_code
        report["terraform_tail"] = (r.stdout + r.stderr)[-1500:]
        state = read_tar_members(
            await sandbox.export_tar(["elt/terraform.tfstate"], cwd="/workspace")
        )
        tfstate = state.get("elt/terraform.tfstate", b"").decode()
        report["proxy_decisions"] = [
            {k: e.get(k) for k in ("event", "method", "host", "path", "status", "reason")}
            for e in await sandbox.gateway.decisions()
            if e.get("event") != "listening"
        ][-40:]
        if r.exit_code != 0:
            raise RuntimeError("terraform apply failed:\n" + report["terraform_tail"])

        # 4. EL through Airbyte (the run_sync path), then checks.
        t0 = time.monotonic()
        sync = backend.sync(task, ns, tfstate)
        report["time/sync_s"] = round(time.monotonic() - t0, 1)
        report["sync_summary"] = sync.summary()
        gt = grader.load_ground_truth(task)
        expected_fp = backend.expected_fingerprints(task) or {}
        el = {}
        for table, n_expected in gt.expected_row_counts.items():
            fp = adapter.table_fingerprint(ns, ns.raw_schema, table)
            el[table] = {
                "rows": None if fp is None else fp.rows,
                "expected_rows": n_expected,
                "fingerprint_match": fp == expected_fp.get(table),
                "columns": None if fp is None else list(fp.columns),
            }
        report["el_check"] = el

        # 5. + 6. gold dbt models, then grading.
        t0 = time.monotonic()
        if dest_kind == "snowflake":
            r = await sandbox.run_command(
                "cd elt/dbt && dbt run --profiles-dir /workspace/.dbt 2>&1",
                timeout=600,
                max_output_bytes=200_000,
            )
            code, log = r.exit_code, (r.stdout + r.stderr)[-3000:]
        else:
            code, log = dbt_run_in_validation_container(
                gold.dbt_files(args.task), adapter.dbt_profile_for(ns)
            )
        report["time/dbt_run_s"] = round(time.monotonic() - t0, 1)
        report["dbt_exit"] = code
        if code != 0:
            report["dbt_log_tail"] = log
        t0 = time.monotonic()
        result = grader.grade(adapter, ns, task, gt, el_expected=expected_fp, produced_models=None)
        report["grade"] = {
            "reward": result.reward,
            "el_tables": result.el_tables,
            "models": {
                name: {
                    "correct": m.correct,
                    "row_count_match": m.row_count_match,
                    "columns": m.columns,
                    "missing_columns": m.missing_columns,
                }
                for name, m in result.models.items()
            },
            "official_style/task_success": result.metrics.get("official_style/task_success"),
        }
        report["time/grade_s"] = round(time.monotonic() - t0, 1)

        # Duplicate-sync behaviour: one more sync appends every row again.
        if args.duplicate_sync:
            backend.sync(task, ns, tfstate)
            dup = {}
            for table in gt.expected_row_counts:
                fp = adapter.table_fingerprint(ns, ns.raw_schema, table)
                dup[table] = {
                    "rows": None if fp is None else fp.rows,
                    "fingerprint_match": fp == expected_fp.get(table),
                }
            report["after_second_sync"] = dup
            report["grade_after_second_sync"] = grader.grade(
                adapter, ns, task, gt, el_expected=expected_fp
            ).el_tables
    finally:
        t0 = time.monotonic()
        if sandbox is not None:
            await sandbox.cleanup()
        report["airbyte_resources_deleted"] = backend.cleanup_namespace(ns, tfstate)
        adapter.drop_namespace(ns)
        report["time/cleanup_s"] = round(time.monotonic() - t0, 1)
        report["leftovers"] = {
            "airbyte": backend.leftovers(prefix),
            "namespaces": [n for n in adapter.list_namespaces() if n == rid],
            "containers": _docker_ids("ps", "-aq", "--filter", "label=elt-rl.sandbox=1"),
            "networks": _docker_ids("network", "ls", "-q", "--filter", "label=elt-rl.network=1"),
        }
        report["time/total_s"] = round(time.monotonic() - t_start, 1)
    return report


def cli(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", default="trains")
    p.add_argument("--destination", choices=("postgres", "snowflake"), default="postgres")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--job-timeout", type=float, default=900)
    p.add_argument("--tf-timeout", type=int, default=900)
    p.add_argument("--duplicate-sync", action="store_true")
    p.add_argument("--job-concurrency", type=int, default=JOB_CONCURRENCY)
    p.add_argument("--poll", type=float, default=JOB_POLL_S, help="seconds between job polls")
    a = p.parse_args(argv)
    if a.out is None:
        phase = "phase4b" if a.destination == "snowflake" else "phase4a"
        a.out = Path(f"runs/{phase}/validate_{a.task}_{a.destination}.json")
    rep = asyncio.run(main(a))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "proxy_decisions"}, indent=2,
                     default=str))  # fmt: skip


if __name__ == "__main__":
    cli()
