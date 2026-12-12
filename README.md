# elt-bench-rl

A Tinker RLVR recipe for [ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), built on
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) (pinned to
`024e8db6`). An LLM agent gets an ELT-Bench task (sources, target data models), loads the
sources into a warehouse, builds the models with dbt inside a sandbox, and is rewarded by
executing checks against the final warehouse state.

Phase 1 (this state) is the reusable core plus a **credential-free** local mode: DuckDB as
the warehouse, a small local loader instead of Airbyte, scripted (no-LLM) policies. No
Tinker calls, no API keys.

Background and repo findings: [docs/phase0_recon.md](docs/phase0_recon.md). Decisions:
[docs/design_notes.md](docs/design_notes.md).

## Architecture

```
                  host (trusted)                              │  sandbox container (one per rollout)
                                                              │  --network none, read-only rootfs,
 tasks/loader ──► TaskBundle ─ agent_visible_files() ──tar──► │  /workspace (tmpfs): config.yaml,
   (toy or official bundle;     (allowlist: never              │    data_model.yaml, schemas/, documentation/,
    _private/ + source_data/     _private/, source_data/)      │    elt/, .dbt/profiles.yml
    stay on host)                                              │
                                                              │  /warehouse  ◄── bind mount of this
 env.ELTRollout ── create_namespace ──► DestinationAdapter ───┼──  rollout's namespace only
   │                                     (DuckDBAdapter:      │    (DuckDB: <root>/<rollout_id>/warehouse.duckdb,
   │                                      one file / rollout,  │     schemas raw + analytics)
   │                                      schemas raw/analytics)
   │                                                          │
   ├─ tools.ELTTools ──── bash / read_file / write_file ──────┼──► docker exec (timeout, output cap)
   │                 ──── run_sync ──► ExtractLoadBackend      │
   │                                   (LocalLoaderBackend:   │
   │                                    reads elt/el_config.yaml from sandbox,
   │                                    loads source_data/ into raw schema on host)
   │                 ──── sql_query ─► adapter.run_readonly_sql (sqlglot guard +
   │                                    read-only, no-file-access connection)
   │                 ──── submit (ends episode)
   │
   └─ reward_fn: freeze sandbox (docker kill) ──► grader.grade(adapter, namespace, task)
                                                  reads _private/ground_truth (host only)
                                                  -> (reward, metrics)

 env.ELTEnvGroupBuilder: G isolated ELTRollouts per task -> cookbook build_agent_tool_env
 env.ELTDatasetBuilder:  batches of builders (chz-configurable)
 scripts/scripted_rollout.py: drives the message-level env with scripted messages
```

Package layout (`elt_rl/`): `tasks/` (bundle loader), `toy_tasks/` (3 synthetic tasks),
`destinations/` (adapter interface, DuckDB, Snowflake stub, SQL guard), `el_backends/`
(interface, local loader, Airbyte stub), `sandbox/` (Dockerfile + `LocalDockerSandbox`),
`tools.py`, `grader.py`, `prompts.py`, `env.py`, `scripted.py`.

Reward: `0.3 * EL + 0.6 * T_model + 0.1 * T_col` (configurable), where EL = fraction of
source tables with the right raw row count, T_model = fraction of models fully correct,
T_col = fraction of ground-truth columns correct. Normalization rules are in
[elt_rl/grader.py](elt_rl/grader.py); they are stricter than the official evaluator.

## Quickstart: credential-free integration test

Needs Docker (OrbStack works), [uv](https://docs.astral.sh/uv/) and `make`. No credentials.

```bash
git clone <this repo> elt-bench-rl && cd elt-bench-rl
```

```bash
uv sync
```

```bash
make integration
```

`make integration` builds the sandbox image (`make sandbox-image`) and runs
`pytest -m integration`. To watch single rollouts:

```bash
uv run python scripts/scripted_rollout.py --task all --policy all
```

Other targets: `make test` (unit tests, no Docker), `make lint` (ruff + format check),
`make ground-truth` (rebuild toy ground truth by running the gold solutions),
`make clean-sandboxes` (remove containers left by a crashed run).

## How to add a new warehouse

Implement `elt_rl.destinations.base.DestinationAdapter` and register it in
`elt_rl.env.make_adapter`:

| method | what it must do |
|---|---|
| `create_namespace(rollout_id)` / `drop_namespace(ns)` | private raw + models schema per rollout; drop is idempotent |
| `namespace_for(rollout_id)`, `list_namespaces()` | rebuild handles; list live namespaces (leak checks, `cleanup()`) |
| `list_tables`, `row_count`, `fetch_table` | host-side inspection used by the grader (case-insensitive names; `None` if missing) |
| `run_readonly_sql(ns, sql, max_rows, timeout_s)` | agent `sql_query`: call `check_readonly_sql(dialect=...)`, then run on a read-only, namespace-scoped connection |
| `dbt_profile_for(ns)` | `profiles.yml` content for profile `elt` writing to the models schema |
| `render_task_config(config, ns)` | point config.yaml's destination block at the namespace |
| `sandbox_mounts(ns)` | host paths the sandbox needs (DuckDB: its database folder; cloud warehouses: none) |
| `connect_for_load(ns)` | writable host connection for local EL backends |

Also set `name` and `sql_dialect` (a sqlglot dialect). `SnowflakeAdapter` is the stub with
the Phase 4 plan in its docstrings; the EL side has the same pattern
(`ExtractLoadBackend`, `AirbyteBackend` stub).

## Status of the grading criteria

| criterion | status |
|---|---|
| 1. credential-free local integration test | **done**: `make integration` (DuckDB + local loader + Docker sandbox, scripted policies) |
| 2. credentialed rollout on an official ELT-Bench task | not started (Phase 4: `SnowflakeAdapter`, `AirbyteBackend`, task `trains`); the loader already reads the official `trains` bundle |
| 3. one Tinker RL step with execution-derived rewards | not started (Phase 3); `ELTDatasetBuilder` / `ELTEnvGroupBuilder` are the entry points for `tinker_cookbook.rl.train` |
