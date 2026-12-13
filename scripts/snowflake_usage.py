"""Snowflake usage of the service user, and how to get the billed credits.

    uv run python scripts/snowflake_usage.py [--hours 48] [--out runs/phase4b/usage.json]

**The authoritative number is `ACCOUNT_USAGE` metering, run by an administrator**;
the query is printed (ACCOUNT_USAGE lags by up to ~3 hours). `ELT_RL_ROLE` cannot
read it (needs ACCOUNTADMIN or MONITOR USAGE, which an agent-held key should not
have).

From the service user's own query history (`INFORMATION_SCHEMA.QUERY_HISTORY_BY_USER`,
which includes the queries Airbyte's Snowflake destination ran with the same user)
the script reports query counts and cloud-services credits. It estimates compute
credits only for a **classic** warehouse, which bills for the time it is up:

* queries that used `ELT_RL_WH` are merged into running sessions: a query that
  starts within `AUTO_SUSPEND` (60 s) of the previous one's end keeps the warehouse
  up; a session is billed from its first start to its last end + 60 s, at least
  60 s (Snowflake's minimum per resume);
* X-SMALL = 1 credit per hour.

An **adaptive** warehouse (Snowflake Adaptive Compute, size `ADAPTIVE`) bills per
query and costs nothing while idle, so warehouse uptime says nothing about its
credits: no compute estimate is printed for it.
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import timedelta
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

CREDITS_PER_HOUR = {"X-Small": 1, "Small": 2, "Medium": 4, "Large": 8}
AUTO_SUSPEND_S = 60
ADMIN_QUERY = """-- as ACCOUNTADMIN (ACCOUNT_USAGE lags up to ~3 h):
SELECT DATE_TRUNC('hour', start_time) AS hour, SUM(credits_used) AS credits,
       SUM(credits_used_compute) AS compute, SUM(credits_used_cloud_services) AS cloud
FROM SNOWFLAKE.ACCOUNT_USAGE.WAREHOUSE_METERING_HISTORY
WHERE warehouse_name = 'ELT_RL_WH' GROUP BY 1 ORDER BY 1;
-- or, without the lag:
SELECT * FROM TABLE(INFORMATION_SCHEMA.WAREHOUSE_METERING_HISTORY(
  DATEADD('day', -2, CURRENT_TIMESTAMP()), CURRENT_TIMESTAMP(), 'ELT_RL_WH'));"""


def main() -> int:
    from elt_rl.destinations.snowflake_adapter import SnowflakeAdapter

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hours", type=int, default=48)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    adapter = SnowflakeAdapter()
    s = adapter.settings
    with adapter._cursor() as cur:
        cur.execute(
            "SELECT start_time, end_time, warehouse_name, warehouse_size, "
            "credits_used_cloud_services, execution_status "
            "FROM TABLE(SNOWFLAKE.INFORMATION_SCHEMA.QUERY_HISTORY_BY_USER("
            "USER_NAME => %s, "
            "END_TIME_RANGE_START => DATEADD('hour', %s, CURRENT_TIMESTAMP()), "
            "RESULT_LIMIT => 10000)) ORDER BY start_time",
            (s.user, -a.hours),
        )
        rows = cur.fetchall()
    on_wh = [r for r in rows if r[2] == s.warehouse and r[3]]
    sessions: list[list] = []
    for start, end, _, size, _, _ in on_wh:
        if sessions and start <= sessions[-1][1] + timedelta(seconds=AUTO_SUSPEND_S):
            sessions[-1][1] = max(sessions[-1][1], end)
        else:
            sessions.append([start, end, size])
    sizes = sorted({r[3] for r in on_wh})
    cloud = float(sum(r[4] or 0 for r in rows))
    report = {
        "window_hours": a.hours,
        "queries_total": len(rows),
        "queries_on_warehouse": len(on_wh),
        "failed_queries": sum(1 for r in rows if r[5] != "SUCCESS"),
        "warehouse_sizes_seen": sizes,
        "cloud_services_credits_reported": round(cloud, 6),
        "first_query": str(rows[0][0]) if rows else None,
        # a running query (this one) reports an epoch end time
        "last_query": str(max((r[1] for r in rows if r[1].year > 2000), default=None)),
        "admin_query": ADMIN_QUERY,
    }
    if "ADAPTIVE" in sizes:
        report["note"] = (
            "adaptive warehouse: billed per query, so no estimate from warehouse uptime; "
            "billed credits: run admin_query as an administrator"
        )
    else:
        billed_s = sum(max(60.0, (e - b).total_seconds() + AUTO_SUSPEND_S) for b, e, _ in sessions)
        rate = max((CREDITS_PER_HOUR.get(sz, 1) for sz in sizes), default=1)
        report["running_sessions"] = len(sessions)
        report["estimated_running_seconds"] = round(billed_s, 1)
        report["estimated_compute_credits"] = round(billed_s / 3600 * rate, 4)
        report["note"] = (
            "upper-bound estimate for a classic warehouse, from query history; "
            "billed credits: run admin_query as an administrator"
        )
    text = json.dumps(report, indent=2, default=str)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
