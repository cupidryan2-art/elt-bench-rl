# elt-bench-rl

A Tinker RLVR recipe for [ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), built on
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) (pinned to
`024e8db6`). An LLM agent gets an ELT-Bench task (sources, target data models), loads the
sources into a warehouse, builds the models with dbt inside a sandbox, and is rewarded by
executing checks against the final warehouse state.

Phase 1 built the reusable core plus a **credential-free** local mode: DuckDB as the
warehouse, a small local loader instead of Airbyte, scripted (no-LLM) policies. Phase 2
(this state) hardens the reward against hacking: read-only raw zone with content checks,
replay of the submitted pipeline, replay on hidden perturbed data, freeze-on-submit,
grading of every trajectory however it ended, and adversarial scripted policies that
prove each defense. Phase 3 hooks the environment to Tinker (`elt_rl/train.py`: budget
guard, termination-policy assertion, health metrics, transcripts, infra-error
handling, a `warmup` toy task); its live runs are blocked by a Tinker billing error
(HTTP 402) so far: see [docs/rl_run.md](docs/rl_run.md).

Background and repo findings: [docs/phase0_recon.md](docs/phase0_recon.md). Decisions:
[docs/design_notes.md](docs/design_notes.md). Loopholes and defenses:
[docs/reward_hacking.md](docs/reward_hacking.md).

## Architecture

```
                  host (trusted)                              │  sandbox container (one per rollout)
                                                              │  --network none, read-only rootfs, 512 MiB,
 tasks/loader ──► TaskBundle ─ agent_visible_files() ──tar──► │  pids 256; writable space = tmpfs only:
   (toy or official bundle;     (allowlist: never              │  /workspace (128m): config.yaml, data_model.yaml,
    _private/ + source_data/     _private/, source_data/)      │    schemas/, documentation/, elt/, .dbt/profiles.yml
    stay on host)                                              │  /warehouse (192m): warehouse.duckdb (models,
                                                              │    schema analytics), written by dbt
 env.ELTRollout ── create_namespace ──► DestinationAdapter ───┼─► /warehouse/raw: READ-ONLY bind mount of
   │                                     (DuckDBAdapter:      │    <root>/<rollout_id>/raw/raw.duckdb
   │                                      raw/raw.duckdb +    │    (dbt attaches it read-only as `raw`)
   │                                      models/ snapshot)   │
   ├─ tools.ELTTools ──── bash / read_file / write_file ──────┼──► docker exec (timeout, output cap)
   │                 ──── run_sync ──► ExtractLoadBackend      │
   │                                   (LocalLoaderBackend: copy-on-write of raw.duckdb,
   │                                    the only writer of the raw zone)
   │                 ──── sql_query ─► pull snapshot of /warehouse ─► adapter.run_readonly_sql
   │                                   (sqlglot guard + read-only, no-file-access connection)
   │                 ──── submit ────► freeze: SIGSTOP all, copy out elt/ + warehouse, docker kill
   │
   └─ episode end (any reason) ─► freeze (idempotent)

 env.ELTEnvGroupBuilder.compute_group_rewards  (every trajectory, however it ended)
   └─ ELTRollout.final_grade:
        live     grader.grade(frozen snapshot)            EL = count + content fingerprint
        replay   fresh namespace + sandbox, only elt/el_config.yaml + dbt project:
                 run_sync, dbt run; credit only for models dbt built (run_results + manifest)
        hidden   same replay on perturbed source data (hidden_data: toy tasks only,
                 ground truth = gold solution run host-side, cached)
        reward = combine(live AND replay AND hidden) - 0.1 if no submit
   termination_policy(): no clamping (D1)
 env.ELTDatasetBuilder:  batches of builders (chz-configurable)
 scripts/scripted_rollout.py: drives the message-level env with scripted messages
```

Package layout (`elt_rl/`): `tasks/` (bundle loader), `toy_tasks/` (4 synthetic tasks),
`destinations/` (adapter interface, DuckDB, Snowflake stub, SQL guard), `el_backends/`
(interface, local loader, Airbyte stub), `sandbox/` (Dockerfile + `LocalDockerSandbox`),
`tools.py`, `grader.py`, `hidden_data.py`, `health.py`, `prompts.py`, `env.py`,
`scripted.py`; Phase 3: `train.py` (CLI for R0–R2), `budget.py` +
`configs/tinker_prices.yaml` (cost guard), `tinker_setup.py` (key from `.env`, 402 stop,
preflight), `transcripts.py`.

Reward: `0.3 * EL + 0.6 * T_model + 0.1 * T_col` (configurable), where EL = fraction of
source tables whose raw table has the right content (row count + content fingerprint),
T_model = fraction of models fully correct, T_col = fraction of ground-truth columns
correct. Each credit must hold in the live state, the replay and (toy tasks) the hidden
replay. Episodes that end without `submit` get the grade minus 0.1. Normalization rules
are in [elt_rl/grader.py](elt_rl/grader.py); they are stricter than the official evaluator.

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
`pytest -m integration` (46 tests, about 3 minutes: every rollout is also replayed). To watch
single rollouts, including the adversarial policies:

```bash
uv run python scripts/scripted_rollout.py --task all --policy all --max-turns 25 --command-timeout 15
```

Measurements: `scripts/measure_sandbox_memory.py` (peak memory of a gold rollout's
sandbox) and `scripts/time_grading.py` (grading time: live / + replay / + hidden).

Other targets: `make test` (unit tests, no Docker), `make lint` (ruff + format check),
`make ground-truth` (rebuild toy ground truth by running the gold solutions),
`make clean-sandboxes` (remove containers left by a crashed run).

## Phase 3: running the RL step (needs a Tinker key)

Put `TINKER_API_KEY=...` in `.env` (gitignored; nothing else is read from it, and the
key is never printed or logged). Default model: the free tier
`thinkingmachines/Inkling-2-Mini:peft:65536:free` (renderer `tml_v0`); a paid model
needs `--allow-paid` and passes the same budget guard (`--max-usd`, default 0).

```bash
uv run python -m elt_rl.train r0
```

```bash
uv run python -m elt_rl.train r1 --tasks warmup
```

```bash
uv run python -m elt_rl.train r2
```

Each run writes `runs/<run>/` (gitignored): `run.log`, `report.json`, the cookbook's
`metrics.jsonl` / `checkpoints.jsonl`, `health.jsonl`, `transcripts/*.jsonl`,
`best_trajectory.md`, `worst_trajectory.md`. HTTP 402 from Tinker (e.g. a $0 balance)
stops a run at once (exit code 3). `make tinker-test` runs the live checks (skipped
without a key); `make test` and `make integration` never need the key.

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
| `sandbox_mounts(ns)` | host paths the sandbox needs, read-only only (DuckDB: its raw folder; cloud warehouses: none) |
| `sandbox_state_dir` / `sandbox_state_names` / `initial_sandbox_state` / `store_sandbox_state` | warehouse files that live in a sandbox tmpfs and are snapshotted to the host (DuckDB models db; cloud warehouses: none) |
| `table_fingerprint(ns, schema, table)` | order-insensitive content fingerprint for the EL check (`NotImplementedError` = counts only) |
| `connect_for_load(ns)` / `load_session(ns)` | writable host connection / EL session (DuckDB: copy-on-write of the raw db) |

Also set `name` and `sql_dialect` (a sqlglot dialect). `SnowflakeAdapter` is the stub with
the Phase 4 plan in its docstrings; the EL side has the same pattern
(`ExtractLoadBackend`, `AirbyteBackend` stub).

## Status of the grading criteria

| criterion | status |
|---|---|
| 1. credential-free local integration test | **done**: `make integration` (DuckDB + local loader + Docker sandbox, scripted policies); Phase 2 added replay + hidden-data grading and 8 adversarial policies with reward bounds ([docs/reward_hacking.md](docs/reward_hacking.md)) |
| 2. credentialed rollout on an official ELT-Bench task | not started (Phase 4: `SnowflakeAdapter`, `AirbyteBackend`, task `trains`); the loader already reads the official `trains` bundle |
| 3. one Tinker RL step with execution-derived rewards | **implemented, not yet run**: `python -m elt_rl.train r2` runs the cookbook's `rl.train.main` with our dataset, rewards from `compute_group_rewards` (live + replay + hidden grading), our termination policy (asserted), health metrics in the training log, transcripts. The live run stopped at the preflight: Tinker returned HTTP 402 (the free tier needs a positive prepaid balance), so no step was taken; cost $0. Details and reproduce commands: [docs/rl_run.md](docs/rl_run.md) |
