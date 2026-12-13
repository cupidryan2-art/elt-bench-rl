"""Estimate the Snowflake credits this project used, as the service user.

    uv run python scripts/snowflake_usage.py [--hours 48] [--out runs/phase4b/usage.json]

`ELT_RL_ROLE` cannot read `SNOWFLAKE.ACCOUNT_USAGE` or the
`WAREHOUSE_METERING_HISTORY` table function (both need ACCOUNTADMIN or MONITOR
USAGE, which an agent-held key should not have). So this script reconstructs the
warehouse's running time from the service user's own query history
(`INFORMATION_SCHEMA.QUERY_HISTORY_BY_USER`: every query of `ELT_RL_SVC`, including
the ones Airbyte's Snowflake destination ran with the same user):

* queries that used `ELT_RL_WH` are merged into running sessions: a query that
  starts within `AUTO_SUSPEND` (60 s) of the previous one's end keeps the warehouse
  up; a session is billed from its first start to its last end + 60 s, at least
  60 s (Snowflake's minimum per resume);
* X-SMALL = 1 credit per hour; plus the cloud-services credits the history reports
  (billed only above 10 % of the day's compute).

That is an upper-bound estimate. The billed number, for the ACCOUNTADMIN, is
printed as a query at the end (ACCOUNT_USAGE lags by up to ~3 hours).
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
    billed_s = sum(max(60.0, (e - b).total_seconds() + AUTO_SUSPEND_S) for b, e, _ in sessions)
    sizes = sorted({sz for *_, sz in sessions})
    rate = max((CREDITS_PER_HOUR.get(sz, 1) for sz in sizes), default=1)
    cloud = float(sum(r[4] or 0 for r in rows))
    report = {
        "window_hours": a.hours,
        "queries_total": len(rows),
        "queries_on_warehouse": len(on_wh),
        "failed_queries": sum(1 for r in rows if r[5] != "SUCCESS"),
        "warehouse_sizes_seen": sizes,
        "running_sessions": len(sessions),
        "estimated_running_seconds": round(billed_s, 1),
        "estimated_compute_credits": round(billed_s / 3600 * rate, 4),
        "cloud_services_credits_reported": round(cloud, 6),
        "first_query": str(rows[0][0]) if rows else None,
        # a running query (this one) reports an epoch end time
        "last_query": str(max((r[1] for r in rows if r[1].year > 2000), default=None)),
        "note": (
            "upper-bound estimate from query history at 1 credit/hour (X-SMALL rate; "
            "an ADAPTIVE warehouse is billed by Snowflake differently); billed numbers: "
            "see admin_query"
        ),
        "admin_query": ADMIN_QUERY,
    }
    text = json.dumps(report, indent=2, default=str)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
