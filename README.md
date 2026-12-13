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
handling, a `warmup` toy task). The RL step is verified offline against a fake Tinker
service (`make rl-offline`), and graders can run it live with one command (`make rl-step`).
See [docs/rl_run.md](docs/rl_run.md).

Phase 4 targets criterion (2): a credentialed rollout on the official ELT-Bench task
`trains`, with Snowflake as the warehouse and Airbyte 1.5.1 as the EL backend. Part A
(this state) built and validated everything that needs no Snowflake credentials:
`AirbyteBackend` (Terraform in the agent's workdir + syncs through the Airbyte API),
`SnowflakeAdapter` (key-pair service user; tested with mocks), an egress allowlist for
credentialed sandboxes (internal Docker network + allowlisting proxy), the `trains`
sources, and a hand-written gold solution that scores 1.0 through Airbyte into a local
Postgres stand-in. Part B (the live Snowflake run) waits for credentials; see
[Official task `trains`](#official-task-trains-airbyte--snowflake-phase-4).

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
`destinations/` (adapter interface, DuckDB, Snowflake, local Postgres test destination,
SQL guard, normalized fingerprint), `el_backends/` (interface, local loader, Airbyte +
API client), `sandbox/` (Dockerfiles + `LocalDockerSandbox` + egress gateway/proxy),
`tools.py`, `grader.py`, `hidden_data.py`, `health.py`, `prompts.py`, `env.py`,
`scripted.py`; Phase 3: `train.py` (CLI for R0–R2, `step`, `offline`), `budget.py` +
`configs/tinker_prices.yaml` (cost guard), `tinker_setup.py` (key from `.env`, 402 stop,
preflight), `transcripts.py`, `fake_tinker.py` (fake service for the offline run);
Phase 4: `official/` (single-task fetch, source services, Airbyte connector setup,
validation, Snowflake keygen) and `official_gold/trains/` (gold Terraform + dbt).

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

## Reproducing criterion (3): one Tinker RL step

**Live (graders, needs a Tinker key):** put `TINKER_API_KEY=...` in `.env` (gitignored;
nothing else is read from it, and the key is never printed or logged), then:

```bash
make rl-step
```

`make rl-step` runs the preflight, then R1 (one `warmup` episode, sampling only), then
R2: one RL step with 4 groups × 4 trajectories on `warmup` + the 3 toy tasks, exactly
one `forward_backward` + `optim_step`, and the final checkpoint save.

* Model: the free tier `thinkingmachines/Inkling-2-Mini:peft:65536:free` (renderer `tml_v0`).
* **Expected cost: $0.00**, provided the account has a positive prepaid balance.
* Expected runtime: about 5–20 minutes. This is an estimate: free-tier throughput was
  not measured.
* Output: `runs/step-<time>/r1/` and `runs/step-<time>/r2/`. R2 writes `report.json`
  (per-group rewards, variance, advantages, loss, proof of `optim_step`, the checkpoint
  path, tokens and USD), `metrics.jsonl` with our `health/*` metrics, `health.jsonl`,
  `checkpoints.jsonl`, `transcripts/*.jsonl`, `best_trajectory.md` and
  `worst_trajectory.md`.
* If Tinker returns HTTP 402, the run stops at once (exit code 3) and prints: `Tinker free tier
  requires a positive prepaid balance; add credit in the console and rerun.`
* A paid model needs `--allow-paid` and passes the same budget guard (`--max-usd`,
  default 0).

**Offline (no key, no network, about 30 s):**

```bash
make rl-offline
```

This runs the same R2 code path against a fake Tinker service (`elt_rl/fake_tinker.py`).
The cookbook loop, our env, the Docker sandboxes and the grader are real; sampling returns
scripted policies (gold, el_only, empty, wrong_model in each group) encoded with the real
renderer. The test checks the rewards, the variance in every group, the group-mean
advantages, the datum shapes, one `forward_backward`, one `optim_step`, the checkpoint
save, the health metrics and the transcripts. A sample output is committed in
[docs/examples/offline_rl_step/](docs/examples/offline_rl_step/README.md) (fake-Tinker
results, labeled as such).

| verified offline | not verified live (reason: free tier needs a prepaid balance; minimum $10, not paid) |
|---|---|
| cookbook loop + env + sandboxes + grader for one step; termination policy (`zero_reward_on_limit=False`) on every group; advantages, datums, 1 × `forward_backward`, 1 × `optim_step`, checkpoint save; `tml_v0` encode / parse of tool calls; health metrics, transcripts; budget guard, 402 stop | model availability on the service; what the real model emits and whether it parses; the service accepting our training and checkpoint requests; throughput and rate limits; the rewards a real model gets |

Details, the separate R0 / R1 / R2 commands and the full status table:
[docs/rl_run.md](docs/rl_run.md). `make tinker-test` runs the live checks (skipped
without a key). `make test`, `make integration` and `make rl-offline` never need the key.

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
| `sandbox_files(ns)` / `egress_hosts()` | files written into `/workspace` at start (never artifacts; Snowflake: the key file) / `host:port` the credentialed sandbox may reach |
| `airbyte_destination(ns)` | Airbyte destination definition id + configuration loading into the namespace (Airbyte backend) |
| `connect_for_load(ns)` / `load_session(ns)` | writable host connection / EL session (DuckDB: copy-on-write of the raw db) |

Also set `name` and `sql_dialect` (a sqlglot dialect). `PostgresAdapter` is the shortest
complete example of a server warehouse, `SnowflakeAdapter` of a cloud one. The EL side has
the same pattern (`ExtractLoadBackend`: `LocalLoaderBackend`, `AirbyteBackend`).

## Official task `trains` (Airbyte + Snowflake, Phase 4)

Part A needs Docker with about 5 GiB of free RAM for Airbyte, about 25 GiB of free disk,
[abctl](https://docs.airbyte.com/platform/using-airbyte/getting-started/oss-quickstart)
0.30.x and no credentials. Airbyte is pinned to the version ELT-Bench expects:

```bash
abctl local install --chart-version 1.5.1 --no-browser
```

Then build the images, fetch only `trains` (≈ 95 KB through HTTP range reads of
ELT-Bench's Google Drive zip, plus its ground truth from Hugging Face into the host-only
`data/official/trains/_private/`), start its two sources and a local Postgres test
destination, and publish the trimmed custom connector:

```bash
make official-setup
```

```bash
uv run python scripts/validate_official_trains.py --duplicate-sync
```

The validation runs the gold solution the way an agent would: `terraform apply` inside a
credentialed sandbox (egress through the allowlisting proxy only), syncs through the
Airbyte API, `dbt run`, our grader, an optional second sync (EL must fail), then deletes
every Airbyte resource with the rollout's prefix and the namespace. Last result:
EL 2/2 tables (count + fingerprint), `trains` model 7/7 columns, reward 1.0, no leftovers,
117 s ([elt_rl/official_gold/trains/README.md](elt_rl/official_gold/trains/README.md)).

Tests: `make airbyte-test` (Airbyte + sources, 5 tests), `pytest -m integration
tests/integration/test_egress.py` (egress allowlist), `make snowflake-test` (skipped
without credentials). Stop the services with `make official-down` and
`docker stop airbyte-abctl-control-plane` (or `abctl local uninstall`).

Snowflake (part B): `make snowflake-keygen` writes an RSA key pair to `secrets/`
(gitignored, never printed), `setup/snowflake_setup.sql` (role, X-SMALL warehouse with
`AUTO_SUSPEND = 60`, a resource monitor, a `TYPE = SERVICE` user with the public key,
`CREATE DATABASE` grant) and `config/snowflake.yaml`, where only `account` is filled in.

## Status of the grading criteria

| criterion | status |
|---|---|
| 1. credential-free local integration test | **done**: `make integration` (DuckDB + local loader + Docker sandbox, scripted policies); Phase 2 added replay + hidden-data grading and 8 adversarial policies with reward bounds ([docs/reward_hacking.md](docs/reward_hacking.md)) |
| 2. credentialed rollout on an official ELT-Bench task | **part A done, part B pending.** Done without credentials: Airbyte 1.5.1, `AirbyteBackend`, egress allowlist, `trains` sources, `SnowflakeAdapter` (mock-tested), gold solution validated through Airbyte → local Postgres + dbt (reward 1.0, 7/7 columns). Pending: Snowflake account, live `SnowflakeAdapter` tests, Airbyte replay in the env, scripted gold rollout and one model rollout on Snowflake |
| 3. one Tinker RL step with execution-derived rewards | **implemented; verified offline, not run live**. `make rl-step` (graders, own key) runs the cookbook's `rl.train.main` with our dataset: rewards from `compute_group_rewards` (live + replay + hidden grading), our termination policy (asserted), health metrics in the training log, transcripts, one `optim_step`, a checkpoint. `make rl-offline` runs that same path against a fake Tinker service and checks every step of it ([example output](docs/examples/offline_rl_step/README.md)). We did not run it live: the free tier needs a positive prepaid balance (minimum top-up $10), which we chose not to pay; our only live call got HTTP 402 and cost $0. Details: [docs/rl_run.md](docs/rl_run.md) |
