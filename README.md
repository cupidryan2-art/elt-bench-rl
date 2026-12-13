# elt-bench-rl

[ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench) as a reinforcement-learning
environment on [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)
(pinned to `024e8db6`). An LLM agent gets a task (source tables, data models described in
words), loads the sources into a warehouse, builds the models with dbt inside a sandbox,
and is rewarded by executing checks against the final warehouse state: the raw content,
every model, and a re-run of only what it submitted. It runs without any credentials
(DuckDB, a local loader, scripted policies) and, for the official task `trains`, with
Snowflake and Airbyte 1.5.1.

## Status of the grading criteria

| criterion | status | evidence | command |
|---|---|---|---|
| 1. credential-free local integration test | **done**: real sandboxes, dbt and grader on 4 toy tasks, with adversarial policies | [tests/integration/](tests/integration/), [reward_hacking.md](docs/reward_hacking.md) | `make integration` |
| 2. credentialed rollout on an official ELT-Bench task | **done with a scripted policy**: `trains` on Snowflake through Airbyte, reward 1.0, ELT-Bench's own evaluator passes stage 1 and 2. No model rollout was run; hidden-data replay is skipped on official tasks | [official_trains_rollout/](docs/examples/official_trains_rollout/README.md) | `make official-rollout` (your Snowflake account, [steps](#reproducing-criterion-2-a-credentialed-rollout-on-trains)) |
| 3. one Tinker RL step with execution-derived rewards | **implemented, verified offline only** (fake Tinker service). Not run live: the free tier needs a $10 prepaid balance; our one live call got HTTP 402 | [offline_rl_step/](docs/examples/offline_rl_step/README.md), [rl_run.md](docs/rl_run.md) | `make rl-offline` (no key); `make rl-step` (your key) |

Open risk for criterion 2: in credentialed mode the sandbox holds a Snowflake key shared
by all rollouts ([reward_hacking.md](docs/reward_hacking.md) row 17), so run those
rollouts one at a time.

**Benchmark hygiene.** [elt_rl/official_gold/trains/](elt_rl/official_gold/trains/README.md)
is a hand-written reference solution for one benchmark task, used only to test the
environment. Exclude `trains` from any held-out evaluation of models trained with this
repository.

## Quickstart: credential-free test

Needs Docker (OrbStack works), [uv](https://docs.astral.sh/uv/), `git` and `make`, and
network access for the first build. No accounts or keys.

```bash
git clone https://github.com/cupidryan2-art/elt-bench-rl.git
```

```bash
cd elt-bench-rl
```

```bash
uv sync
```

```bash
make integration
```

Expected: `55 passed, 1 skipped` (the skipped test needs a local Airbyte). From a fresh
clone this took 9 minutes on our laptop while other programs were running, and under 4
minutes in an existing checkout.

## Documentation

| document | what is in it |
|---|---|
| [docs/design_doc.md](docs/design_doc.md) | the design in about four pages: start here |
| [docs/efficiency.md](docs/efficiency.md) | where rollout time goes and what was made faster |
| [docs/reward_hacking.md](docs/reward_hacking.md) | loopholes, defenses, tests and remaining risks |
| [docs/rl_run.md](docs/rl_run.md) | the Tinker RL step: how to run it, what is verified |
| [docs/examples/](docs/examples/) | recorded evidence: the `trains` rollout and the offline RL step |
| [docs/design_notes.md](docs/design_notes.md) | every decision with its reason |
| [docs/phase0_recon.md](docs/phase0_recon.md) | what was found in ELT-Bench and the cookbook before building |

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

Package layout (`elt_rl/`):

| path | content |
|---|---|
| `tasks/`, `toy_tasks/` | bundle loader; 4 synthetic tasks in ELT-Bench format |
| `destinations/` | adapter interface, DuckDB, Snowflake, a Postgres test destination, SQL guard, fingerprint |
| `el_backends/`, `el_cache.py` | interface, local loader, Airbyte + API client; replay-only EL cache |
| `sandbox/` | Dockerfiles, `LocalDockerSandbox`, egress gateway and proxy |
| `env.py`, `tools.py`, `prompts.py`, `scripted.py` | cookbook env, the six tools, prompts, scripted policies |
| `grader.py`, `hidden_data.py`, `health.py` | execution-based reward, perturbed data, health metrics |
| `train.py`, `budget.py`, `tinker_setup.py`, `transcripts.py`, `fake_tinker.py` | RL step CLI, cost guard, key and 402 stop, transcripts, fake Tinker |
| `official/`, `official_gold/trains/` | official task setup, egress discovery, official evaluator runner; gold Terraform + dbt |

In credentialed mode (`el_backend = "airbyte"`, `destination = "snowflake"`) the sandbox
is on an internal Docker network whose only way out is an allowlisting proxy (Snowflake
account host, its CRL and result-stage hosts, the guarded Airbyte API); it holds the
service user's key, and the replay re-applies the submitted Terraform under a fresh
name prefix and database instead of `el_config.yaml`.

Reward: `0.3 * EL + 0.6 * T_model + 0.1 * T_col` (configurable), where EL = fraction of
source tables whose raw table has the right content (row count + content fingerprint),
T_model = fraction of models fully correct, T_col = fraction of ground-truth columns
correct. Each credit must hold in the live state, the replay and (toy tasks) the hidden
replay. Episodes that end without `submit` get the grade minus 0.1. Normalization rules
are in [elt_rl/grader.py](elt_rl/grader.py); they are stricter than the official evaluator. When the live
grade is 0 the replays are skipped, because they can only remove credit.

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

## Reproducing criterion (2): a credentialed rollout on `trains`

You need: Docker with ~5 GiB free RAM for Airbyte and ~25 GiB disk, `uv`, `make`,
[abctl](https://docs.airbyte.com/platform/using-airbyte/getting-started/oss-quickstart)
0.30.x, and a Snowflake account where you can run SQL as `ACCOUNTADMIN` (a trial
account works). No password is stored anywhere: the env logs in as a key-pair
`TYPE = SERVICE` user that the setup SQL creates.

1. Airbyte at the version ELT-Bench pins (once, ~10 min):

   ```bash
   abctl local install --chart-version 1.5.1 --no-browser
   ```

   then store its credentials (`abctl local credentials`) in `secrets/airbyte.json`
   as `{"url": "http://localhost:8000", "email": "...", "password": "..."}`.

2. Your own key pair and setup SQL (prints only the public key's fingerprint):

   ```bash
   make snowflake-keygen
   ```

3. In Snowsight, open a SQL worksheet as `ACCOUNTADMIN`, paste the generated
   `setup/snowflake_setup.sql` and click **Run all**. It creates only `ELT_RL_ROLE`,
   the X-SMALL warehouse `ELT_RL_WH` (`AUTO_SUSPEND = 60`), the resource monitor
   `ELT_RL_MONITOR` (5 credits/month) and the service user `ELT_RL_SVC`. Either a classic
   X-SMALL warehouse or an adaptive one works (on accounts where `ELT_RL_WH` comes out as
   `ADAPTIVE`, it bills per query and costs nothing while idle). Check that
   `DESC USER ELT_RL_SVC` shows the `RSA_PUBLIC_KEY_FP` printed in step 2.

4. Put your account identifier (`ORGNAME-ACCOUNTNAME`, last row of the setup SQL's
   output) into `config/snowflake.yaml` as `account:`. Nothing else.

5. One command for the rest:

   ```bash
   make official-rollout
   ```

   It fetches only `trains` (~95 KB + its ground truth, host-only), starts its two
   sources, publishes the custom connector, finds the extra egress hosts your
   account needs (`make snowflake-egress`: CRL distribution points and the result
   stage for your cloud / region, written to `config/snowflake.yaml`), runs the
   scripted gold rollout through the full env with ELT-Bench's own evaluator on the
   final state, and cleans up. If `TINKER_API_KEY` is in `.env`, it then runs one
   model rollout (R1, sampling only) on `trains` with the free-tier model
   (`make official-agent-rollout`).

Expected: reward 1.0, official stage 1 and stage 2 pass, no `ELTRL_*` database and
no `rl_*` Airbyte resource left. Output: `runs/phase4b/trains_gold.json`. Runtime
about 10 minutes after the Airbyte install (the gold rollout itself ≈ 5 min, three
quarters of it Airbyte jobs, measured before the sync was made concurrent;
[efficiency.md](docs/efficiency.md)). Snowflake cost is small (one task of 83 rows); the
billed number is `ACCOUNT_USAGE` metering, run by an administrator
(`scripts/snowflake_usage.py` prints the query).

Optional checks: `make snowflake-test` (live adapter + sandbox-through-proxy test),
`uv run python scripts/official_rollout.py --policy empty,duplicate_sync` (negative
controls), `uv run python scripts/validate_official_trains.py --destination snowflake`
(Airbyte → Snowflake EL + gold dbt without the env). Stop everything with
`make official-down` and `docker stop airbyte-abctl-control-plane`; afterwards you may
`DROP USER ELT_RL_SVC; DROP WAREHOUSE ELT_RL_WH; DROP ROLE ELT_RL_ROLE;
DROP RESOURCE MONITOR ELT_RL_MONITOR;` as `ACCOUNTADMIN`.

## Official task `trains` (Airbyte + Snowflake)

The Airbyte part (no credentials, a local Postgres as the warehouse) needs Docker with
about 5 GiB of free RAM for Airbyte, about 25 GiB of free disk,
[abctl](https://docs.airbyte.com/platform/using-airbyte/getting-started/oss-quickstart)
0.30.x. Airbyte is pinned to the version ELT-Bench expects:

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

Snowflake: see the next section. `make snowflake-keygen` writes an RSA key pair to
`secrets/` (gitignored, never printed), `setup/snowflake_setup.sql` and
`config/snowflake.yaml`.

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

## Other targets

`make test` (unit tests, no Docker), `make lint` (ruff + format check), `make ground-truth`
(rebuild toy ground truth by running the gold solutions), `make clean-sandboxes` (remove
containers left by a crashed run). Scripted policies one by one, including the
adversarial ones:

```bash
uv run python scripts/scripted_rollout.py --task all --policy all --max-turns 25 --command-timeout 15
```

Measurements: `scripts/measure_sandbox_memory.py` (peak sandbox memory) and
`scripts/time_grading.py` (grading time by stage, with and without the EL cache).

## Licenses

The code in this repository is MIT ([LICENSE](LICENSE)), with one exception:
[elt_rl/official/airbyte_setup.py](elt_rl/official/airbyte_setup.py) is adapted from an
ELT-Bench setup script and stays under CC BY-SA 4.0. ELT-Bench is published under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); its data, ground truth,
sources and evaluator are **downloaded or copied from your own checkout at setup time and
are not redistributed here**. Short quotations of ELT-Bench files (in
[docs/phase0_recon.md](docs/phase0_recon.md),
[elt_rl/official_gold/trains/](elt_rl/official_gold/trains/README.md) and the recorded
`trains` reports under [docs/examples/](docs/examples/)) remain under CC BY-SA 4.0. tinker-cookbook (Apache-2.0) is installed as a dependency.
