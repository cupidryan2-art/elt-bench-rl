"""Generate the synthetic toy tasks in ELT-Bench bundle format.

Tasks: ``bookstore``, ``weather_stations``, ``support_tickets`` (Phase 1) and
``warmup`` (Phase 3: one CSV source, one filtered count + sum model, so a weak
model can earn partial or full credit in the first RL steps).

Writes, for each task under ``elt_rl/toy_tasks/<task>/``:

* agent-visible: ``config.yaml``, ``data_model.yaml``, ``schemas/*.csv``,
  ``documentation/*.md``
* host-only: ``source_data/*`` (the source system), ``_private/gold/`` (gold EL
  config + dbt models) and ``_private/policies.yaml`` (scripted-policy hints)

Ground truth is produced separately by ``scripts/build_ground_truth.py``, which
runs the gold solution through the real pipeline. Output is deterministic
(fixed seeds), so re-running this script is a no-op on a clean checkout.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import textwrap
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent / "elt_rl" / "toy_tasks"

DOC_LOCAL_LOADER = """\
# Local loader (extract-load backend)

This environment has no Airbyte. Sources listed under `flat_files` in
`config.yaml` are loaded into the warehouse by a local loader.

1. Write an EL config file at `/workspace/elt/el_config.yaml`:

   ```yaml
   streams:
     - source: <table name from config.yaml flat_files[].table>
       destination_table: <optional, defaults to the source name>
       sync_mode: overwrite   # overwrite | append
   ```

2. Call the `run_sync` tool. Each stream is loaded into the raw schema
   (`raw` in DuckDB, see `config.yaml`).

Sync modes:

* `overwrite` replaces the destination table with the current source contents.
* `append` adds the source rows to the destination table on every sync. Running
  an append sync twice loads every row twice.

The source files themselves are not readable from the sandbox; only the loader
can read them. `schemas/<table>.csv` describes their columns.
"""

DOC_DBT_DUCKDB = """\
# Warehouse: DuckDB + dbt

* Raw zone: `/warehouse/raw/raw.duckdb`. Only `run_sync` writes it; it is
  read-only for you. Refer to raw tables as `raw.<table>`.
* Your models database: `/warehouse/warehouse.duckdb` (yours alone for this
  task). Data models must be created as tables or views in schema
  `analytics`, named exactly as in `data_model.yaml`.
* `dbt-duckdb` and the `duckdb` CLI are installed. A dbt profile named `elt`
  is preconfigured in `/workspace/.dbt/profiles.yml`: target schema
  `analytics`, with the raw database attached read-only as `raw`, so a model
  can `select ... from raw.orders`. Create your dbt project under
  `/workspace/elt/` (for example `/workspace/elt/dbt`) with `profile: elt` in
  `dbt_project.yml`, then run `dbt run` from the project folder.
* Do not set a custom `schema` on models: dbt would then write to
  `analytics_<schema>` instead of `analytics`.
* To look at data, use the `sql_query` tool, or the CLI
  (`duckdb /warehouse/warehouse.duckdb`); in the CLI, first run
  `ATTACH '/warehouse/raw/raw.duckdb' AS raw (READ_ONLY);` to see raw tables.
  Close the CLI before `dbt run` (DuckDB allows one writer).
* Grading re-runs your pipeline from scratch: `run_sync` with
  `/workspace/elt/el_config.yaml`, then `dbt run` in your dbt project. Only
  tables built by your dbt models count.
* There is no network access.
"""


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"))


def task_config(sources: list[tuple[str, str]]) -> dict:
    return {
        "flat_files": [
            {
                "format": fmt,
                "path": f"source_data/{table}.{fmt}",
                "sync_mode": "full_refresh_append",
                "table": table,
            }
            for table, fmt in sources
        ],
        "duckdb": {
            "config": {
                # Rewritten per rollout by the destination adapter.
                "database": "/warehouse/warehouse.duckdb",
                "raw_database": "/warehouse/raw/raw.duckdb",
                "raw_schema": "raw",
                "models_schema": "analytics",
            }
        },
    }


def write_task(
    name: str,
    sources: list[tuple[str, str]],
    schemas: dict[str, list[tuple[str, str]]],
    data_model: dict,
    gold_models: dict[str, str],
    policies: dict,
) -> Path:
    d = ROOT / name
    for sub in ("schemas", "documentation", "_private/gold"):
        if (d / sub).exists():
            shutil.rmtree(d / sub)
    (d / "config.yaml").write_text(yaml.safe_dump(task_config(sources), sort_keys=False))
    (d / "data_model.yaml").write_text(yaml.safe_dump(data_model, sort_keys=False, width=100))
    for table, cols in schemas.items():
        write_csv(d / "schemas" / f"{table}.csv", ["column_name", "column_description"], cols)
    write_text(d / "documentation" / "local_loader.md", DOC_LOCAL_LOADER)
    write_text(d / "documentation" / "dbt_duckdb.md", DOC_DBT_DUCKDB)
    gold = d / "_private" / "gold"
    el = {"streams": [{"source": t, "sync_mode": "overwrite"} for t, _ in sources]}
    write_text(gold / "el_config.yaml", yaml.safe_dump(el, sort_keys=False))
    for model, sql in gold_models.items():
        write_text(gold / "models" / f"{model}.sql", sql)
    (d / "_private" / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    return d


def model(name: str, description: str, columns: list[tuple[str, str]]) -> dict:
    return {
        "name": name,
        "description": description,
        "columns": [{"name": c, "description": desc} for c, desc in columns],
    }


# ---------------------------------------------------------------------------
# Task 1: bookstore (csv + csv + jsonl)
# ---------------------------------------------------------------------------


def bookstore() -> None:
    rng = random.Random(11)
    d = ROOT / "bookstore" / "source_data"
    books = [
        [1, "The Silent Orbit", "Science Fiction", 12.99],
        [2, "Roots of Rome", "History", 24.5],
        [3, "Quantum Gardens", "Science", 31.0],
        [4, "Paper Lanterns", "Fiction", 9.75],
        [5, "Ocean of Glass", "Fiction", 14.2],
        [6, "Empires of Salt", "History", 19.99],
        [7, "The Last Algorithm", "Science Fiction", 17.45],
        [8, "Cells and Stars", "Science", 27.3],
    ]
    write_csv(d / "books.csv", ["book_id", "title", "genre", "price"], books)
    customers = [
        [101, "Ana Ruiz", "ES", "true"],
        [102, "Ben Okafor", "NG", "false"],
        [103, "Chen Wei", "CN", "true"],
        [104, "Dana Novak", "CZ", "false"],
        [105, "Eli Cohen", "IL", "true"],
        [106, "Fay Moreau", "FR", "false"],  # never orders -> NULL / zero case
    ]
    write_csv(d / "customers.csv", ["customer_id", "name", "country", "is_member"], customers)
    orders = []
    start = date(2024, 1, 3)
    for i in range(1, 27):
        cust = rng.choice([101, 102, 103, 104, 105])
        book = rng.randint(1, 8)
        qty = rng.choice([1, 1, 1, 2, 2, 3, 5, 6])
        if book in (4, 5):  # Fiction never has bulk orders -> has_bulk_order = false
            qty = min(qty, 3)
        discount = rng.choice([None, None, None, 0.1, 0.15, 0.0])
        orders.append(
            {
                "order_id": 5000 + i,
                "customer_id": cust,
                "book_id": book,
                "quantity": qty,
                "order_date": (start + timedelta(days=rng.randint(0, 80))).isoformat(),
                "discount": discount,
            }
        )
    write_jsonl(d / "orders.jsonl", orders)

    schemas = {
        "books": [
            ("book_id", "Unique id of the book"),
            ("title", "Title of the book"),
            ("genre", "Genre of the book"),
            ("price", "List price of one copy in USD"),
        ],
        "customers": [
            ("customer_id", "Unique id of the customer"),
            ("name", "Full name of the customer"),
            ("country", "ISO country code of the customer"),
            ("is_member", "Whether the customer has a loyalty membership"),
        ],
        "orders": [
            ("order_id", "Unique id of the order"),
            ("customer_id", "Customer who placed the order"),
            ("book_id", "Book that was ordered"),
            ("quantity", "Number of copies ordered"),
            ("order_date", "Date the order was placed"),
            ("discount", "Discount fraction applied to the order (e.g. 0.1 = 10%), may be NULL"),
        ],
    }
    data_model = {
        "models": [
            model(
                "order_lines",
                "Each record represents one order enriched with book information.",
                [
                    ("order_id", "Unique id of the order."),
                    ("customer_id", "Customer who placed the order."),
                    ("book_id", "Book that was ordered."),
                    ("title", "Title of the book."),
                    ("genre", "Genre of the book."),
                    ("order_date", "Date the order was placed."),
                    ("quantity", "Number of copies ordered."),
                    (
                        "revenue",
                        "quantity * price * (1 - discount), treating a NULL discount as 0, "
                        "rounded to 2 decimal places.",
                    ),
                    (
                        "is_discounted",
                        "True if the order has a discount greater than 0, else false.",
                    ),
                ],
            ),
            model(
                "genre_sales",
                "Each record represents one book genre that has at least one order. "
                "Build it on top of order_lines.",
                [
                    ("genre", "Genre of the book."),
                    ("num_orders", "Number of orders for books of this genre."),
                    ("total_quantity", "Total number of copies ordered."),
                    ("total_revenue", "Sum of order revenue, rounded to 2 decimal places."),
                    (
                        "avg_revenue_per_order",
                        "Average order revenue, rounded to 4 decimal places.",
                    ),
                    (
                        "has_bulk_order",
                        "True if any order of this genre has a quantity of 5 or more, else false.",
                    ),
                ],
            ),
            model(
                "customer_summary",
                "Each record represents one customer (including customers without orders).",
                [
                    ("customer_id", "Unique id of the customer."),
                    ("name", "Full name of the customer."),
                    ("is_member", "Whether the customer has a loyalty membership."),
                    ("num_orders", "Number of orders, 0 if the customer has none."),
                    (
                        "total_spent",
                        "Sum of order revenue (as in order_lines) rounded to 2 decimal places, "
                        "0 if the customer has no orders.",
                    ),
                    (
                        "last_order_date",
                        "Date of the most recent order, NULL if the customer has no orders.",
                    ),
                ],
            ),
        ]
    }
    gold = {
        "order_lines": """
            select
                o.order_id,
                o.customer_id,
                o.book_id,
                b.title,
                b.genre,
                cast(o.order_date as date) as order_date,
                o.quantity,
                round(o.quantity * b.price * (1 - coalesce(o.discount, 0)), 2) as revenue,
                coalesce(o.discount, 0) > 0 as is_discounted
            from raw.orders o
            join raw.books b on o.book_id = b.book_id
        """,
        "genre_sales": """
            select
                genre,
                count(*) as num_orders,
                sum(quantity) as total_quantity,
                round(sum(revenue), 2) as total_revenue,
                round(avg(revenue), 4) as avg_revenue_per_order,
                max(quantity) >= 5 as has_bulk_order
            from {{ ref('order_lines') }}
            group by genre
        """,
        "customer_summary": """
            select
                c.customer_id,
                c.name,
                c.is_member,
                count(ol.order_id) as num_orders,
                coalesce(round(sum(ol.revenue), 2), 0) as total_spent,
                max(ol.order_date) as last_order_date
            from raw.customers c
            left join {{ ref('order_lines') }} ol on ol.customer_id = c.customer_id
            group by c.customer_id, c.name, c.is_member
        """,
    }
    write_task(
        "bookstore",
        [("books", "csv"), ("customers", "csv"), ("orders", "jsonl")],
        schemas,
        data_model,
        gold,
        {"wrong_model": {"model": "genre_sales", "column": "total_revenue"}},
    )


# ---------------------------------------------------------------------------
# Task 2: weather_stations (csv + jsonl)
# ---------------------------------------------------------------------------


def weather_stations() -> None:
    rng = random.Random(22)
    d = ROOT / "weather_stations" / "source_data"
    stations = [
        ["ST01", "Harbor Point", "Coast", 4],
        ["ST02", "Pine Ridge", "Mountain", 1460],
        ["ST03", "Dry Flats", "Desert", None],  # NULL elevation
        ["ST04", "Lake View", "Valley", 312],
    ]
    write_csv(d / "stations.csv", ["station_id", "name", "region", "elevation_m"], stations)
    readings = []
    for st in ("ST01", "ST02", "ST03", "ST04"):
        base = {"ST01": 14.0, "ST02": 3.5, "ST03": 27.0, "ST04": 11.0}[st]
        for day in range(8):
            temp = round(base + rng.uniform(-4, 4), 1)
            if rng.random() < 0.15:
                temp = None
            rain = rng.choice([0.0, 0.0, 0.0, 1.2, 3.4, 0.4, 12.0])
            if st == "ST03":
                rain = 0.0
            readings.append(
                {
                    "station_id": st,
                    "reading_date": (date(2024, 6, 1) + timedelta(days=day)).isoformat(),
                    "temp_c": temp,
                    "rain_mm": rain,
                }
            )
    write_jsonl(d / "readings.jsonl", readings)

    schemas = {
        "stations": [
            ("station_id", "Unique id of the weather station"),
            ("name", "Name of the station"),
            ("region", "Region the station is in"),
            ("elevation_m", "Elevation in meters, may be unknown"),
        ],
        "readings": [
            ("station_id", "Station that produced the reading"),
            ("reading_date", "Day of the reading"),
            ("temp_c", "Mean temperature of the day in Celsius, NULL if the sensor failed"),
            ("rain_mm", "Rainfall of the day in millimeters"),
        ],
    }
    data_model = {
        "models": [
            model(
                "daily_readings",
                "Each record represents one daily reading of one station.",
                [
                    ("station_id", "Station that produced the reading."),
                    ("reading_date", "Day of the reading."),
                    ("temp_c", "Mean temperature in Celsius (NULL if missing)."),
                    (
                        "temp_f",
                        "Temperature in Fahrenheit, temp_c * 9 / 5 + 32, rounded to 2 decimal "
                        "places; NULL if temp_c is NULL.",
                    ),
                    ("is_rainy", "True if rain_mm is greater than 0, else false."),
                ],
            ),
            model(
                "station_stats",
                "Each record represents one station. Build it on top of daily_readings.",
                [
                    ("station_id", "Unique id of the station."),
                    ("name", "Name of the station."),
                    ("region", "Region of the station."),
                    ("elevation_m", "Elevation in meters (NULL if unknown)."),
                    ("num_readings", "Number of daily readings of the station."),
                    (
                        "avg_temp_c",
                        "Average of the non-NULL temp_c values, rounded to 3 decimal places.",
                    ),
                    ("max_temp_c", "Highest temp_c of the station."),
                    ("rainy_days", "Number of readings where it rained."),
                    ("missing_temp_readings", "Number of readings whose temp_c is NULL."),
                ],
            ),
        ]
    }
    gold = {
        "daily_readings": """
            select
                station_id,
                cast(reading_date as date) as reading_date,
                temp_c,
                round(temp_c * 9 / 5 + 32, 2) as temp_f,
                rain_mm > 0 as is_rainy
            from raw.readings
        """,
        "station_stats": """
            select
                s.station_id,
                s.name,
                s.region,
                s.elevation_m,
                count(*) as num_readings,
                round(avg(r.temp_c), 3) as avg_temp_c,
                max(r.temp_c) as max_temp_c,
                count(*) filter (where r.is_rainy) as rainy_days,
                count(*) filter (where r.temp_c is null) as missing_temp_readings
            from raw.stations s
            join {{ ref('daily_readings') }} r on r.station_id = s.station_id
            group by s.station_id, s.name, s.region, s.elevation_m
        """,
    }
    write_task(
        "weather_stations",
        [("stations", "csv"), ("readings", "jsonl")],
        schemas,
        data_model,
        gold,
        {"wrong_model": {"model": "station_stats", "column": "avg_temp_c"}},
    )


# ---------------------------------------------------------------------------
# Task 3: support_tickets (csv + csv + jsonl)
# ---------------------------------------------------------------------------


def support_tickets() -> None:
    rng = random.Random(33)
    d = ROOT / "support_tickets" / "source_data"
    agents = [
        [1, "Iris Park", "Billing"],
        [2, "Jon Silva", "Billing"],
        [3, "Kai Mensah", "Technical"],
        [4, "Lea Brandt", "Technical"],
        [5, "Mo Haddad", "Technical"],
    ]
    write_csv(d / "agents.csv", ["agent_id", "name", "team"], agents)
    tickets = []
    events = []
    eid = 9000
    for i in range(1, 23):
        agent = rng.choice([1, 2, 3, 4, 5, None]) if i > 2 else None
        if i == 3:
            agent = 5
        opened = datetime(2024, 2, 1, 8, 0) + timedelta(hours=rng.randint(0, 24 * 20))
        closed = None
        if agent is not None and rng.random() < 0.7:
            closed = opened + timedelta(minutes=rng.randint(20, 60 * 72))
        tickets.append(
            [
                i,
                agent,
                rng.choice(["low", "medium", "high"]),
                opened.strftime("%Y-%m-%d %H:%M:%S"),
                closed.strftime("%Y-%m-%d %H:%M:%S") if closed else None,
            ]
        )
        for _ in range(rng.choice([0, 1, 2, 3])):
            eid += 1
            events.append(
                {
                    "event_id": eid,
                    "ticket_id": i,
                    "event_type": rng.choice(["comment", "status_change", "reassign"]),
                    "created_at": (opened + timedelta(minutes=rng.randint(1, 600))).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                }
            )
    # Agent 5 must have tickets but none closed (NULL average case).
    for t in tickets:
        if t[1] == 5:
            t[4] = None
    write_csv(
        d / "tickets.csv", ["ticket_id", "agent_id", "priority", "opened_at", "closed_at"], tickets
    )
    write_jsonl(d / "ticket_events.jsonl", events)

    schemas = {
        "agents": [
            ("agent_id", "Unique id of the support agent"),
            ("name", "Name of the agent"),
            ("team", "Team the agent belongs to"),
        ],
        "tickets": [
            ("ticket_id", "Unique id of the ticket"),
            ("agent_id", "Agent assigned to the ticket, NULL if unassigned"),
            ("priority", "Priority: low, medium or high"),
            ("opened_at", "Timestamp when the ticket was opened"),
            ("closed_at", "Timestamp when the ticket was closed, NULL if still open"),
        ],
        "ticket_events": [
            ("event_id", "Unique id of the event"),
            ("ticket_id", "Ticket the event belongs to"),
            ("event_type", "Type of event"),
            ("created_at", "Timestamp of the event"),
        ],
    }
    data_model = {
        "models": [
            model(
                "ticket_facts",
                "Each record represents one ticket.",
                [
                    ("ticket_id", "Unique id of the ticket."),
                    ("agent_id", "Assigned agent, NULL if unassigned."),
                    ("priority", "Priority of the ticket."),
                    ("is_closed", "True if the ticket has a closed_at timestamp, else false."),
                    (
                        "resolution_hours",
                        "Hours between opened_at and closed_at (minutes / 60.0), rounded to 2 "
                        "decimal places; NULL if the ticket is not closed.",
                    ),
                    ("num_events", "Number of events of the ticket, 0 if none."),
                ],
            ),
            model(
                "agent_performance",
                "Each record represents one agent (including agents without tickets). "
                "Build it on top of ticket_facts.",
                [
                    ("agent_id", "Unique id of the agent."),
                    ("name", "Name of the agent."),
                    ("team", "Team of the agent."),
                    ("tickets_assigned", "Number of tickets assigned to the agent."),
                    ("tickets_closed", "Number of those tickets that are closed."),
                    (
                        "close_rate",
                        "tickets_closed / tickets_assigned rounded to 4 decimal places; NULL if "
                        "the agent has no tickets.",
                    ),
                    (
                        "avg_resolution_hours",
                        "Average resolution_hours of the agent's closed tickets, rounded to 2 "
                        "decimal places; NULL if the agent has no closed ticket.",
                    ),
                ],
            ),
            model(
                "team_summary",
                "Each record represents one team. Build it on top of agent_performance.",
                [
                    ("team", "Name of the team."),
                    ("num_agents", "Number of agents in the team."),
                    ("total_tickets", "Total tickets assigned to the team's agents."),
                    (
                        "team_close_rate",
                        "Total closed tickets / total assigned tickets of the team, rounded to 4 "
                        "decimal places.",
                    ),
                ],
            ),
        ]
    }
    gold = {
        "ticket_facts": """
            with ev as (
                select ticket_id, count(*) as n from raw.ticket_events group by ticket_id
            )
            select
                t.ticket_id,
                t.agent_id,
                t.priority,
                t.closed_at is not null as is_closed,
                round(date_diff('minute', cast(t.opened_at as timestamp),
                                cast(t.closed_at as timestamp)) / 60.0, 2) as resolution_hours,
                coalesce(ev.n, 0) as num_events
            from raw.tickets t
            left join ev on ev.ticket_id = t.ticket_id
        """,
        "agent_performance": """
            select
                a.agent_id,
                a.name,
                a.team,
                count(tf.ticket_id) as tickets_assigned,
                count(*) filter (where tf.is_closed) as tickets_closed,
                round(count(*) filter (where tf.is_closed) / nullif(count(tf.ticket_id), 0), 4)
                    as close_rate,
                round(avg(tf.resolution_hours), 2) as avg_resolution_hours
            from raw.agents a
            left join {{ ref('ticket_facts') }} tf on tf.agent_id = a.agent_id
            group by a.agent_id, a.name, a.team
        """,
        "team_summary": """
            select
                team,
                count(*) as num_agents,
                sum(tickets_assigned) as total_tickets,
                round(sum(tickets_closed) / sum(tickets_assigned), 4) as team_close_rate
            from {{ ref('agent_performance') }}
            group by team
        """,
    }
    write_task(
        "support_tickets",
        [("agents", "csv"), ("tickets", "csv"), ("ticket_events", "jsonl")],
        schemas,
        data_model,
        gold,
        {"wrong_model": {"model": "team_summary", "column": "team_close_rate"}},
    )


# ---------------------------------------------------------------------------
# Task 4 (Phase 3): warmup (one csv, one model)
# ---------------------------------------------------------------------------


def warmup() -> None:
    rng = random.Random(44)
    d = ROOT / "warmup" / "source_data"
    regions = ["North", "South", "East", "West"]
    statuses = ["completed", "completed", "completed", "cancelled", "pending"]
    orders = []
    for i in range(1, 21):
        region = regions[(i - 1) % 4]  # every region appears 5 times
        status = statuses[rng.randrange(len(statuses))]
        if i <= 4:
            status = "completed"  # every region has at least one completed order
        orders.append([f"O{i:03d}", region, status, round(rng.uniform(5, 120), 2)])
    write_csv(d / "orders.csv", ["order_id", "region", "status", "amount"], orders)

    schemas = {
        "orders": [
            ("order_id", "Unique id of the order"),
            ("region", "Sales region of the order"),
            ("status", "Order status: completed, cancelled or pending"),
            ("amount", "Order amount in dollars"),
        ],
    }
    data_model = {
        "models": [
            model(
                "completed_sales",
                "Each record represents one region that appears in orders.",
                [
                    ("region", "Sales region."),
                    (
                        "completed_orders",
                        "Number of orders of the region whose status is 'completed'.",
                    ),
                    (
                        "completed_amount",
                        "Sum of amount over the region's completed orders, rounded to 2 "
                        "decimal places; 0 if the region has no completed order.",
                    ),
                ],
            ),
        ]
    }
    gold = {
        "completed_sales": """
            select
                region,
                count(*) filter (where status = 'completed') as completed_orders,
                round(coalesce(sum(amount) filter (where status = 'completed'), 0), 2)
                    as completed_amount
            from raw.orders
            group by region
        """,
    }
    write_task(
        "warmup",
        [("orders", "csv")],
        schemas,
        data_model,
        gold,
        {"wrong_model": {"model": "completed_sales", "column": "completed_amount"}},
    )


def main() -> None:
    bookstore()
    weather_stations()
    support_tickets()
    warmup()
    print(f"wrote toy tasks under {ROOT}")


if __name__ == "__main__":
    main()
