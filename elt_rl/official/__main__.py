"""``python -m elt_rl.official <command>``: single-task setup for official ELT-Bench tasks.

* ``fetch <task>``: download only that task's source data and ground truth
  (``elt_rl.official.fetch``), verify row counts and stage-1 column stats.
* ``up <task>`` / ``down``: start / stop its source services (``elt_rl.official.services``).
* ``airbyte-setup <task>...``: publish the trimmed custom connector
  (``elt_rl.official.airbyte_setup``).
* ``snowflake-keygen``: key pair in secrets/, setup/snowflake_setup.sql and
  config/snowflake.yaml (``elt_rl.official.snowflake_keygen``).
* ``snowflake-egress [--write|--check]``: find / check the extra hosts a credentialed
  sandbox needs for Snowflake (``elt_rl.official.snowflake_egress``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from elt_rl.official import airbyte_setup, services
from elt_rl.official.fetch import fetch_task, stage1_stats_mismatches, task_dir
from elt_rl.official.tasks import DEFAULT_ELT_BENCH
from elt_rl.tasks.loader import load_official_task


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m elt_rl.official", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("task")
    f.add_argument("--elt-bench", type=Path, default=DEFAULT_ELT_BENCH)
    f.add_argument("--no-ground-truth", action="store_true")
    u = sub.add_parser("up")
    u.add_argument("task")
    u.add_argument("--with-postgres-destination", action="store_true")
    d = sub.add_parser("down")
    d.add_argument("--with-postgres-destination", action="store_true")
    a = sub.add_parser("airbyte-setup")
    a.add_argument("tasks", nargs="+")
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["snowflake-keygen"]:
        from elt_rl.official import snowflake_keygen

        return snowflake_keygen.main(argv[1:])
    if argv[:1] == ["snowflake-egress"]:
        from elt_rl.official import snowflake_egress

        return snowflake_egress.main(argv[1:])
    sub.add_parser("snowflake-keygen", help="key pair, setup SQL, config template")
    sub.add_parser("snowflake-egress", help="discover / check Snowflake egress hosts")
    args = p.parse_args(argv)
    if args.cmd == "fetch":
        bundle = load_official_task(args.elt_bench, args.task)
        rep = fetch_task(bundle, args.elt_bench, with_ground_truth=not args.no_ground_truth)
        problems = []
        src = task_dir(args.task) / "sources"
        for t in bundle.source_tables:
            sub_dir = {"custom_api": "api", "flat_files": "files"}[t.source_type]
            problems += stage1_stats_mismatches(
                args.elt_bench, args.task, t.name, src / sub_dir / f"{t.name}.csv"
            )
        print(json.dumps({"row_counts": rep.row_counts, "bytes_downloaded": rep.bytes_downloaded,
                          "stage1_stats_mismatches": problems}, indent=2))  # fmt: skip
        return 1 if problems else 0
    if args.cmd == "up":
        print(json.dumps(services.up(args.task, DEFAULT_ELT_BENCH, args.with_postgres_destination),
                         indent=2))  # fmt: skip
        return 0
    if args.cmd == "down":
        services.down(args.with_postgres_destination)
        return 0
    airbyte_setup.main(["--tasks", *args.tasks])
    return 0


if __name__ == "__main__":
    sys.exit(main())
