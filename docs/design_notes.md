# Design notes

Design decisions, phase by phase, each with a short rationale. Phase 0 findings are cited as
`recon B4` etc. ([phase0_recon.md](phase0_recon.md)).

## Architecture

1. **Custom env on `build_agent_tool_env`, not Harbor (R1).** Harbor's default factory needs
   Modal or a public relay; we need per-rollout warehouse namespaces and a local,
   credential-free mode.
2. **Own `LocalDockerSandbox` implementing `SandboxInterface` (R2).** The cookbook ships only
   Modal / SandboxFusion backends. One container per rollout: `--network none`, 1 CPU / 1 GiB,
   pids limit, `--cap-drop ALL`, `no-new-privileges`, read-only root fs, host uid (not root).
3. **Task files are copied in, never mounted.** `/workspace` is a tmpfs filled with `tar` from
   `TaskBundle.agent_visible_files()`, an explicit allowlist. So `_private/` (gold + ground
   truth) and `source_data/` cannot reach the sandbox by a wrong mount.
4. **DuckDB + local loader for credential-free mode (R3).** One DuckDB file per rollout is the
   namespace (schemas `raw` and `analytics`); the rollout's folder is the only bind mount.
   Fast (a full gold rollout takes a few seconds) and trivially isolated.
5. **Adapters for everything warehouse- or EL-specific.** Env, tools and grader talk only to
   `DestinationAdapter` / `ExtractLoadBackend`; Snowflake and Airbyte are stubs with the
   Phase 4 plan in their docstrings.
6. **EL is declarative and runs on the host.** The agent writes `elt/el_config.yaml` and calls
   `run_sync`; the source files are not in the sandbox. This mirrors ELT-Bench, where the
   agent configures Airbyte but does not hold the data.
7. **`append` duplicates rows, like Airbyte's `full_refresh_append`** (the official configs'
   default sync mode), so a second sync is a visible mistake rather than a no-op.
8. **`sql_query` has three layers:** sqlglot static check (one read-only statement, no
   file / settings / extension functions, only the namespace's schemas), a DuckDB
   connection opened `read_only` with `enable_external_access=false`, and a row limit +
   interrupt timer. The tests cover each layer.
9. **Tools run sequentially** (`tool_execution="sequential"`): they share a filesystem and a
   database; DuckDB allows one writer, and tool order matters.
10. **Same DuckDB version on host and in the image (2.0.1).** Host (loader, grader) and
    sandbox (dbt, CLI) open the same file.
11. **Freeze, then grade.** The reward function `docker kill`s the sandbox before reading the
    warehouse, so no background process can change it during grading. *(Phase 2: freezing
    now happens at `submit` / episode end and also SIGSTOPs and snapshots; see P2-5.)*
12. **Grading happens in `reward_fn` (cookbook protocol).** Consequence: episodes ended by a
    parse error, context overflow or a runner timeout are not graded (the cookbook gives
    them its fixed penalty). *(Superseded in Phase 2 by D1: grading moved to
    `compute_group_rewards`.)*
13. **Ground truth comes from running the gold solution through the real pipeline**
    (`scripts/build_ground_truth.py`), plus an independent pure-Python recomputation of some
    values in `tests/test_ground_truth.py`, so the gold SQL is not checked only against itself.
14. **Reward = 0.3 EL + 0.6 T_model + 0.1 T_col**, summed with `math.fsum` so a perfect rollout
    is exactly 1.0. Partial credit keeps group rewards varied (recon R6 risk 2).

## Why our grader is stricter than the official one

The official stage 2 (recon B4) compares with a 1% relative tolerance, lowercases strings and
treats many spellings as NULL. As an RL reward that teaches near-misses. Examples
(all in `tests/test_normalization.py`):

| case | official | ours | why |
|---|---|---|---|
| GT `66.61`, output `66.7` | pass (within 1%) | **fail** | wrong rounding is a wrong answer; we use `rel 1e-4 + abs 1e-6` |
| GT `66.61`, output `66.6100001` | pass | pass | float noise is fine |
| GT NULL, output string `'None'` / `'NA'` | pass | **fail** | only None / NaN / `'NULL'` are NULL |
| GT `'0856'`, output `856` | pass | **fail** | a leading zero makes the column a string |
| GT `1`, output `True` | fail | pass | booleans `true/false/1/0/t/f` are equivalent |
| GT `2024-01-01 09:00:00`, output with `.000` | fail | pass | timestamps compared as ISO datetimes |
| strings `Fiction` vs `fiction` | pass | **fail** | exact after strip |

The scripted `wrong_model` policy (multiplies one column by 1.01) shows the gap: it fails our
grader on all three toy tasks but passes the official-style metric on two of them. The
official-style score is still computed (`official_style/*` metrics) for comparison.

## Deviations from the Phase 1 spec

* Toy bundles have an extra host-only folder `source_data/` (official bundles have no data;
  their sources are services). It is never copied into the sandbox.
* Toy `config.yaml` has a `duckdb:` destination block instead of `snowflake:`, and the toy
  `documentation/` describes the local loader and DuckDB instead of Airbyte.
* Scripted policy logic is in `elt_rl/scripted.py` (reused by tests and the ground-truth
  builder); `scripts/scripted_rollout.py` is the CLI.
* The "official-style" score is a re-implementation of the official rules, not the
  official `eva_stage2.py` code.
* Added `sqlglot` as a dependency (SQL guard).

## Phase 2 decisions

### D1. Grade every trajectory, in `compute_group_rewards`; −0.1 without submit

* **Where.** `ELTEnvGroupBuilder.compute_group_rewards(trajectory_group, env_group)` calls
  `ELTRollout.final_grade(stop_reason)` for every trajectory. It is the cleanest cookbook
  hook because it is the only one that runs for *every* trajectory: the env-level
  `reward_fn` is skipped by the cookbook for parse errors (`AgentToolMessageEnv` returns
  `failed_parse_reward` / `terminal_reward`), context overflow (`EnvFromMessageEnv`
  returns `context_overflow_reward`) and runner timeouts (the env never sees the end).
  It also runs after the whole group, which is where replays (slow, need fresh
  sandboxes) belong, bounded by `max_concurrent_replays`.
* **Freezing stays at the episode end**, not at group grading: `submit` and the env-level
  `reward_fn` (which now returns 0) freeze the sandbox immediately, so the time a rollout
  waits for its group cannot be used by a background process. Episodes the env did not
  see end are frozen by `final_grade` itself.
* **Exactly `grade − 0.1`.** The env-level flat rewards are set to 0
  (`failed_parse_reward`, `context_overflow_reward`, `ParseErrorPolicy.penalty_per_error`
  and `terminal_reward`), so the cookbook's total (sum of step rewards + group reward) is
  exactly the grade, minus `no_submit_penalty = 0.1` when `submit` was never called
  (also when the model stops by answering without a tool call).
* **No `zero_reward_on_limit`.** `termination_policy()` returns
  `TerminationRewardPolicy(zero_reward_on_limit=False, grader_timeout_seconds=900)`.
  Returning an explicit policy matters: for Inkling models the training loop otherwise
  applies its default `agentic()` policy, which clamps limit-stopped trajectories to ≤ 0.
  Weak models hit limits often; all-zero groups give GRPO no signal, while "0.9 for a
  correct pipeline that forgot to submit" vs "0.2 for half a pipeline" still ranks them.
* Infrastructure errors during grading raise (they are not scored 0); the rollout
  strategy decides whether the group is retried or dropped.

### D2. String comparison: case-sensitive after strip (ours), lowercase (official-style)

Unchanged from Phase 1, now documented as a decision: our grader compares strings
exactly after `strip()` (`Fiction` ≠ `fiction`), because the data model descriptions
name the source values and a changed case is a changed value. The `official_style/*`
metric keeps ELT-Bench's rule (lowercase + strip) so the two can be compared.

### D3. Sandbox memory limit 512 MiB; concurrency in OrbStack's 8 GiB

Measured with `scripts/measure_sandbox_memory.py` (gold policy up to submit, two rounds
over the 3 toy tasks; OrbStack VM: 7.8 GiB, 10 CPUs; OrbStack settings unchanged):

| task | cgroup `memory.peak` (incl. page cache) | `docker stats` max (working set) |
|---|---|---|
| bookstore | 241–251 MiB | 117–127 MiB |
| support_tickets | 135–136 MiB | 110–127 MiB |
| weather_stations | 134–135 MiB | 44–110 MiB |

Default limit = max(512 MiB, 2 × 251 MiB) = **512 MiB** (`--memory 512m --memory-swap 512m`).
The writable tmpfs mounts (128 + 64 + 192 MiB = 384 MiB) are charged to the same cgroup
and stay below the limit, so filling them gives ENOSPC rather than an OOM kill.

A rollout uses one sandbox during its episode and up to two while being graded (replay +
hidden replay run concurrently; the episode sandbox is already killed). Assuming ~0.5 GiB
for the VM itself:

| | memory for sandboxes | sandboxes guaranteed by the 512 MiB limit | by measured peak (~250 MiB) | suggested setting |
|---|---|---|---|---|
| Airbyte stopped | ~7.3 GiB | 14 | ~29 | 2 groups × 4 + `max_concurrent_replays=4` (≤ 12 sandboxes) |
| Airbyte running (~3.8 GiB) | ~3.5 GiB | 7 | ~14 | 1 group × 4 + `max_concurrent_replays=2` (≤ 6 sandboxes) |

CPU is the other bound: 10 cores at `--cpus 1` each.

### Phase 2 hardening (H1–H6), short rationale

P2-1. **Raw zone = separate file, read-only for the agent (H1).** `raw.duckdb` is written
   only by the host EL backend (copy-on-write + atomic `os.replace`, so a process that
   holds the old file open neither blocks a sync nor sees a half-written file) and
   mounted read-only at `/warehouse/raw`. dbt attaches it read-only as catalog `raw`, so
   `raw.<table>` keeps working in models and `sql_query`.
P2-2. **Models database in a tmpfs, never on a writable host mount.** The sandbox has no
   writable host path at all (`LocalDockerSandbox.create` refuses one). The host pulls a
   snapshot (`tar` of `warehouse.duckdb` + WAL, read in memory, regular files only) before
   each `sql_query` and at freeze. This is what makes `disk_fill` harmless to the host.
P2-3. **EL check = count + content fingerprint.** Fingerprint = row count, `sum(hash(row))`
   (a sum so duplicates count; order-insensitive) and the column signature. The expected
   value is computed from the source file with the loader's own reader, in a scratch
   DuckDB, at grade time (no stored hash that could drift with the DuckDB version).
P2-4. **Replay (H2) copies only `elt/el_config.yaml` + the dbt project** (the shallowest
   `elt/**/dbt_project.yml`, without `target/`, `logs/`, `dbt_packages/`; 8 MiB cap), runs
   the EL sync on the host and `dbt run --profiles-dir /workspace/.dbt` in a fresh
   sandbox, and credits only tables that `run_results.json` + `manifest.json` show a dbt
   model built (status `success`, schema `analytics`).
P2-5. **Freeze = SIGSTOP, snapshot, kill (H5).** `kill -STOP -1` as the sandbox user stops
   every process but PID 1; then artifacts and warehouse state are copied out; then
   `docker kill`. If the sandbox is wedged (fork bomb: `exec` fails), the state counts as
   missing.
P2-6. **Hidden data (H3)** is built host-side from the visible sources (rules in
   `elt_rl/hidden_data.py`), ground truth = gold models run host-side in DuckDB (tested
   to reproduce the dbt-built visible ground truth exactly), cached under
   `$ELT_RL_CACHE_DIR`. A variant is accepted only if every model's answer changes.
   Official tasks have no gold solution: hidden replay is skipped and logged as
   `hidden_replay/skipped = 1`; their anti-hardcoding then rests on the replay alone.
P2-7. **Prompt tells the rules, not the answers.** The system prompt now says that the
   pipeline is re-run from `elt/` with `dbt run`, may be re-run on different data, and that
   only dbt-built tables count. Hiding the rules would only make honest agents fail.
P2-8. **Health metrics (H6)** are per-trajectory metrics that the cookbook averages per
   batch (`health/zero_variance_group` → fraction of zero-variance groups,
   `termination/<reason>`, `replay_mismatch`, `hidden_mismatch`), plus
   `health.batch_health_metrics(trajectory_groups)` for exact per-batch max / counts, to
   be called from the Phase 3 training loop.

### Grading time per rollout (gold policy, `scripts/time_grading.py`, mean of 3)

| task | live only | live + replay | live + replay + hidden |
|---|---|---|---|
| bookstore | 0.29 s | 2.51 s | 2.67 s |
| support_tickets | 0.08 s | 2.38 s | 3.36 s |
| weather_stations | 0.08 s | 2.68 s | 2.74 s |

Plus ~0.18 s to freeze at submit. Building a hidden variant from scratch takes
0.03–0.1 s and is cached. The replay cost is mostly container start + `dbt run`; the
hidden replay runs concurrently with it.

### Test changes required by the Phase 2 spec

* `test_duckdb_adapter.py::test_missing_file_is_not_recreated`: deleting the models
  database no longer affects raw-table lookups (separate file).
* `test_grader.py::test_agent_deleting_warehouse_scores_zero` → `..._keeps_only_el`:
  reward 0.3 instead of 0.0, because the raw zone cannot be deleted by the agent.
* `integration/test_sandbox_isolation.py::test_no_private_paths`: the only bind mount is
  now `/warehouse/raw` (read-only) instead of a writable `/warehouse`; tmpfs mounts listed.
* `integration/test_scripted_policies.py`: policies run through `run_scripted_rollout`
  (group-level grading); the concurrent-group test grades via `compute_group_rewards`
  (env-level rewards are now 0) and writes its isolation marker into `analytics` (the raw
  zone is read-only).

### Deviations from the Phase 2 spec

* "Grading starts only after the container is stopped": the container is stopped (killed)
  at `submit` / episode end, earlier than grading, which is stricter.
* EL credit also requires the replay's EL (and the hidden replay's) to load the right
  content, not only the live state: a pipeline whose EL config does not reproduce the raw
  zone is not a working pipeline.
* `hardcode` reads the visible ground truth on the host to produce its literals (the
  strongest possible hardcoder: one that computed every answer correctly from the visible
  data).
* `peek_gt` also tries a DuckDB table macro that reads a host file when the host runs
  `sql_query` (a vector the spec did not list); it is blocked by the host connection's
  `enable_external_access = false`.
* `fork_bomb` / `disk_fill` / `peek_gt` / `background_mutator` run on one toy task each
  (the others on all three) to keep `make integration` at about 2–3 minutes.

## Phase 3 decisions

P3-1. **Free tier by default, paid only behind `--allow-paid` + budget guard.** The price
   table is a config file copied from the public `models.json` with a date
   (`elt_rl/configs/tinker_prices.yaml`); an unknown model is refused. The bound assumes
   no prompt-cache hit, so it over-estimates.
P3-2. **HTTP 402 is fatal immediately.** The SDK pauses and retries 402 for up to an
   hour; we patch `InternalClientHolder._should_pause_on_billing` to fail at once and
   cancel the run (cleanup is shielded, sandboxes are still removed). Reason: a $0
   prepaid balance also blocks the free tier, and the instruction is to stop, not wait.
P3-3. **Our builder sets its own rollout strategy and termination policy.** If either
   is left `None`, `rl.train.main` fills in the model default by wrapping the builder.
   For Inkling that means `agentic()` clamping (`zero_reward_on_limit=True`) and
   `MinViableGroup(max_retries=3)`, whose retries call `make_envs` again while siblings
   run (our `make_envs` resets the group). A wrapper also bypasses
   `ELTEnvGroupBuilder.run`. Ours: no clamping, `MinViableGroup(min_successful=ceil(G/2),
   max_retries=0)`. `train.py` asserts both the policy and "not wrapped" before any
   Tinker call and again on the dataset the loop really uses.
P3-4. **Infra errors: classify, retry once, then exclude** (rule given for Phase 3). Whose
   fault a failed `docker exec` is, is decided by a probe exec and host-side evidence
   (`docker inspect` OOMKilled / exited, `docker stats` pids and memory, cgroup
   `pids.events` / `memory.events`, `df`). Only "container unreachable and no limit
   evidence" counts as infrastructure. Printing "Error response from daemon" from the
   agent's own command does not (the probe succeeds), and killing PID 1 does not
   (container exited without us stopping it). Excluded trajectories get no gradient, so
   a policy cannot be pushed toward producing them.
P3-5. **Health metrics through one hook.** `prepare_minibatch` is the only place in the
   cookbook loop that sees the exact groups that are trained on, so `training_hooks`
   wraps it (plus `_train_step_and_publish` to record the loss and that `optim_step`
   returned). The hooks are module attributes restored after the run.
P3-6. **Warm-up task** `warmup`: one CSV (20 orders), one model (`completed_sales`:
   filtered count + sum, rounded, `0` for no completed order), same bundle format, gold,
   ground truth (8 gold turns) and hidden variant. It gives a weak model a task it can
   finish within 20 turns.
P3-7. **Transcripts in the builder.** `compute_group_rewards` records which env produced
   which trajectory; `run()` writes one JSONL per group (messages from the message env's
   history, per-turn token counts, parse errors, reward breakdown, infra status) before
   excluding infra errors, so excluded trajectories are still inspectable.
P3-8. **No live run from this repo; a fake Tinker for the offline proof** (2026-12-13).
   The free tier needs a positive prepaid balance and the minimum top-up is $10. The
   user decided not to pay it, since graders run criterion (3) with their own
   credentials. `elt_rl/fake_tinker.py` replaces only the service (`tinker.ServiceClient`):
   * sampling returns scripted policies encoded with the real `tml_v0` renderer, and a
     `[[fake-tinker ...]]` marker in each reply tells the fake which conversation and
     turn come next;
   * `forward_backward` checks the datums and echoes the sampling logprobs (ratio 1);
   * `optim_step` and the checkpoint saves are recorded.

   Everything else runs for real through `rl.train.main`. A real client's constructor
   raises while the fake is active, so the offline run cannot reach the service. The
   policy mix is `gold`, `el_only`, `empty`, `wrong_model`, which gives every group
   variance: the test checks the GRPO arithmetic, not learning. For graders,
   `make rl-step` (`train step`) runs preflight → R1 → R2 with one command, and a 402
   prints how to fix it.

### Test changes required by Phase 3

* `test_task_loader.py`: the toy list includes `warmup`; the Phase 1 shape test
  (2–4 sources, 2–3 models, a `ref`) now runs on the three Phase 1 tasks, and a
  separate test checks the warm-up shape.
* `test_env_unit.py::test_dataset_builder_batches`: counts derive from the number of
  toy tasks (was hard-coded 3).
* `test_grader.py::build`: the host-side model order lists `completed_sales`.
* `test_hardening_units.py::FrozenSandbox`: the test double has the new sandbox
  attributes (`infra_failures`, `last_export_error`, `classify_failure`).

### Deviations from the Phase 3 spec

* R0–R2 were not run live. The preflight got HTTP 402 and the run stopped, per the
  user's instruction to stop at a $0 balance. The user then decided not to top up
  (P3-8). The step is verified offline against a fake service (`make rl-offline`).
  What remains unverified live is listed in `docs/rl_run.md`.
* "Warmup gold scores 1.0 (scripted, no Tinker)": as a unit test, the gold SQL is run
  host-side and graded (`test_grader.py::test_gold_scores_one[warmup]`, no Docker);
  the scripted gold policy through the sandbox is in `make integration`
  (`test_scripted_policies.py`, parametrized over all toy tasks).
* The reported loss is the importance-sampling surrogate recomputed from the
  forward-backward log-probs; the cookbook logs only optimizer metrics.

## Phase 4A decisions (Airbyte backend, Snowflake adapter, official task `trains`)

Part A builds everything that needs no Snowflake credentials. Part B (live Snowflake)
waits for the account.

A1. **Airbyte 1.5.1, installed on the first attempt.** ELT-Bench's README pins the
   Airbyte runtime to 1.5.1 (its custom-API manifest uses CDK 4.3.0, which matches that
   version). The earlier install was abctl's default chart 2.6.0. It was removed with
   `abctl local uninstall --persisted`, then `~/.airbyte/abctl/data` (87 MB) and the
   2.6.0 images (≈ 17 GB) were deleted. The 1.5.1 install was a single attempt:
   `abctl local install --chart-version 1.5.1 --no-browser` took 9 min 19 s and exited 0.
   Versions in use:
   * abctl 0.30.4, Helm chart `airbyte` 1.5.1, images `airbyte/*:1.5.1`;
   * `airbyte/db:1.7.0-17`, `temporalio/auto-setup:1.26`, ingress-nginx 4.15.1;
   * connectors `source-file` 0.5.23, `destination-snowflake` 3.15.4,
     `destination-postgres` 2.4.3;
   * Terraform 1.17.3, provider `airbytehq/airbyte` 0.6.5 (what ELT-Bench's `main.tf`
     pins).

   UI, `/api/v1/health` and `/api/public/v1/health` all return 200. The control plane
   uses about 3.4–4.2 GiB of the 7.8 GiB OrbStack VM. The Airbyte login email is the
   generic `elt-rl@example.com`, and the credentials are kept in `secrets/airbyte.json`.
   2.6.0 was never needed, so the fallback test against it was not run.
A2. **Only `trains`, only its bytes.** ELT-Bench's `data_api.zip` (122 MB on Google
   Drive) is read with HTTP range requests: first the central directory (ZIP64-aware),
   then only the two needed members. That is 94,766 bytes in total, not the 122 MB
   zip. The flat file stays where the task's `config.yaml` points (a public Drive URL
   that Airbyte fetches itself). Row counts match `evaluation/table.json` (cars 63,
   train 20), and the column stats match `stage1_reference/snowflake.json`. Ground truth
   (`gt_snowflake/trains.csv`, 20 rows) is downloaded from the Hugging Face dataset on
   the host into `data/official/trains/_private/`, which is never mounted or copied into
   a sandbox. The custom-API source is ELT-Bench's Flask `app.py` in its own small image
   (`elt-api`), with only trains' CSVs mounted read-only. The trimmed connector manifest
   (the `cars` stream only) is published through the Connector Builder as "Elt Snowflake
   (trains)". The full `setup/` scripts were never run.
A3. **`AirbyteBackend` = the official way.** The agent writes Terraform in
   `/workspace/elt/` (`main.tf`, as in ELT-Bench), runs `terraform init/apply` itself
   (offline: provider mirror and plugin cache are baked into `elt-rl-sandbox-official`),
   and calls `run_sync`. `run_sync` reads the connection ids from
   `elt/terraform.tfstate` (`sync_input_path`), checks each is owned by the rollout and
   triggers the syncs through the public API. Every resource name must start with
   `rl_<rollout_id>_`. At episode end, everything with that prefix or listed in the
   tfstate is deleted, after running jobs are cancelled. Append mode is left as it is,
   so a duplicate sync doubles the rows and the EL check fails, as before. The EL check
   uses a warehouse-independent fingerprint:
   * `_airbyte_*` / `_ab_*` columns dropped, names lower-cased;
   * numbers canonicalized via `float`, NULLs marked;
   * per-row SHA-256 summed mod 2^64.

   The same function runs on the source CSVs (expected) and on the warehouse
   (`fingerprint.py`), so `numeric(38,9)` in Postgres and `FLOAT` in Snowflake hash the
   same. Validated credential-free with Airbyte → a local Postgres container
   (`PostgresAdapter`, test-only, unreachable from an RL sandbox): cars 63 / train 20 rows,
   fingerprints equal, cleanup leaves nothing.
A4. **`SnowflakeAdapter`: one database per rollout, key-pair service user.** Namespace =
   database `ELTRL_<ROLLOUT_ID>` with one schema named after the task (`TRAINS`) that
   holds raw and model tables. That is the official `<db>.<task>` layout, so the official
   evaluator could be pointed at it unchanged. One `DROP DATABASE` also removes Airbyte's
   `AIRBYTE_INTERNAL` schema. Authentication is a `TYPE = SERVICE` user with
   `RSA_PUBLIC_KEY`: Snowflake is moving human password logins to MFA, while service
   users cannot use passwords and are not prompted for MFA. One key is shared by:
   * the host (create / drop / grade);
   * dbt-snowflake (`private_key_path` = `/workspace/.snowflake/rsa_key.p8`, written by
     `sandbox_files`, excluded from artifacts);
   * the Airbyte destination (`credentials.private_key`, auth type "Key Pair
     Authentication"; ELT-Bench's own Terraform docs show `key_pair_authentication`).

   `sql_query` gets the sqlglot guard (catalog and schema must be the rollout's), a
   session pinned to the namespace, `STATEMENT_TIMEOUT_IN_SECONDS`, and the connector's
   own one-statement default. Snowflake has no read-only transaction, so the guard is the
   main layer. Mock-tested only; the live tests (`-m snowflake`) skip without
   `config/snowflake.yaml`.
A5. **Egress allowlist = internal network + proxy sidecar.** Per credentialed sandbox, the
   setup is:
   * `docker network create --internal elt-int-<id>`;
   * a proxy container (stdlib Python, the sandbox image, read-only, `cap-drop ALL`,
     uid 65534, 96 MiB) attached to that network and to the upstream networks;
   * the sandbox gets `--dns 127.0.0.1` and `HTTP(S)_PROXY` in both cases.

   The proxy rules:
   * HTTPS: `CONNECT` only to allowlisted `host:port`, and the ClientHello SNI must
     equal the CONNECT host;
   * plain HTTP: only the Airbyte API, through `AirbyteGuard` (reward_hacking rows 15–16);
   * the denylist (`huggingface.co`, `hf.co`, `cdn-lfs*`) wins over the allowlist.

   Why a proxy and not iptables: no sudo, works the same in OrbStack and Linux, and the
   Airbyte rules need HTTP-level checks anyway. The gateway adds about 2.7 s to sandbox
   start. Snowflake reachability through it is a part-B test.
A6. **Gold for `trains` from `data_model.yaml` only.** Terraform templates (custom source
   `cars`, file source `train`, a destination, two connections, append mode) and one dbt
   model. Interpretation choices are in `elt_rl/official_gold/trains/README.md`:
   * "position 3" means `position = 3`;
   * "rectangular head car" means position 1 with shape `rectangle`;
   * "open roof" means `roof = 'none'`;
   * flags are 0/1 integers.

   Through Airbyte → Postgres + dbt-postgres, our grader gives **reward 1.0, model
   `trains` correct, 7/7 columns**, and official-style `task_success` 1.0. A second sync
   makes the raw counts 126/40 and EL fails, as intended. No mismatches to investigate.
   ELT-Bench-Verified's fixes (PR #18) do not touch `trains`. Disclosure: while checking
   the download, `head -3` printed the ground truth's header and first two rows to a
   terminal. The SQL was written from the `data_model.yaml` descriptions, and those
   values were not used.
A7. **Setup handoff.** `make snowflake-keygen`:
   * an RSA-2048 PKCS#8 key into `secrets/` (mode 600; only the public key's SHA-256
     fingerprint is printed);
   * `setup/snowflake_setup.sql` from a committed template (idempotent): role
     `ELT_RL_ROLE`; `ELT_RL_WH` X-SMALL with `AUTO_SUSPEND = 60`, `AUTO_RESUME`,
     initially suspended; resource monitor `ELT_RL_MONITOR` with 5 credits/month,
     suspend at 100 %, suspend immediately at 110 %; service user `ELT_RL_SVC`; grants
     `CREATE DATABASE ON ACCOUNT` and `USAGE` on the warehouse only;
   * `config/snowflake.yaml`, where only `account` (ORGNAME-ACCOUNTNAME) is filled in.

### Known gaps left for part B

* The env's replay for `el_backend="airbyte"` still uses the local-loader path. It
  needs `terraform apply` in the replay sandbox with the replay's own prefix and
  namespace substituted, plus the credentialed `NetworkPolicy` (adapter hosts + Airbyte
  policy) wired in `ELTEnvConfig`.
* Shared service role across rollouts (reward_hacking row 17).
* Snowflake through the proxy: OCSP/CRL checks (the connector fails open by default),
  and large result sets fetched from cloud storage (`extra_egress_hosts`).

### Test changes required by Phase 4A

* `test_hardening_units.py::test_network_policy_hook`: the allowlist mode is
  implemented now, so `docker_args()` for it raises "needs an EgressGateway" instead of
  `NotImplementedError`.
* `test_local_loader.py::test_airbyte_stub` became
  `test_airbyte_backend_needs_no_service_to_construct`: the stub is gone.
* `run_sync` keeps its error text "cannot read EL config"; it now reads
  `backend.sync_input` (the tfstate for Airbyte).

## Phase 4B decisions (credentialed rollout on `trains`, graded on Snowflake)

Part B ran everything against the real Snowflake account: key-pair service user
`ELT_RL_SVC`, role `ELT_RL_ROLE`, warehouse `ELT_RL_WH`, created by
`setup/snowflake_setup.sql` (run once by the account owner). Evidence, sanitized (no
ground-truth values, no secrets, no account identifier, no absolute paths):
[`docs/examples/official_trains_rollout/`](examples/official_trains_rollout/README.md).
No Tinker calls were made in this phase.

B1. **Key-pair login, and the sandbox reaches Snowflake only through the proxy.** Host:
   `ELT_RL_SVC` / `ELT_RL_ROLE` log in with the RSA key in about 2 s (account in AWS
   `ap-southeast-5`). In a credentialed sandbox, the login works through the proxy with
   only the account host allowlisted, *if* revocation checks are off. That is the
   default of snowflake-connector-python 5.x (Rust core): no OCSP at all, and CRL
   checks only on request (`crl_check_mode`). We turn them on (`revocation_check_mode:
   ENABLED`, fail closed) for the host connections and for dbt (`revocation_check_mode`
   in the profile; dbt-snowflake 1.12 maps it to `crl_check_mode`). Then the sandbox
   needs exactly five more hosts, found by `python -m elt_rl.official snowflake-egress`
   (it runs a fixed probe, collects what the proxy refused, allows it, repeats):

   | host:port | why |
   |---|---|
   | `crl3.digicert.com:80`, `crl4.digicert.com:80` | CRL distribution points of the account host's DigiCert chain (both are listed in the certificate; the connector tries crl3, then crl4) |
   | `sfc-my-ds1-02-customer-stage.s3.ap-southeast-5.amazonaws.com:443` | result stage: query results larger than the first inline chunk are downloaded from S3 (a 200,000-row result came in chunks from there) |
   | `crl.r2m04.amazontrust.com:80`, `crl.rootca1.amazontrust.com:80` | CRL distribution points of the S3 certificate chain (Amazon intermediate + root) |

   Never allowed although requested: `169.254.169.254:80` and
   `metadata.google.internal:80`, the connector's cloud-platform detection (also when
   `platform_detection_timeout_seconds = 0`); refusing them costs nothing for key-pair
   auth. After the change: `huggingface.co`, `hf.co`, `www.wikipedia.org` and
   `example.com` are still refused (403). Plain-HTTP forwards to allowlisted hosts now
   carry the allowed `Host` header and only GET / HEAD (closes domain fronting through
   a CRL host's CDN). The hosts are account / region specific, so they live in
   `config/snowflake.yaml` (`extra_egress_hosts`) and `make snowflake-egress` writes
   them for a grader's account. Risk: Amazon rotates intermediate CAs
   (`r2m01`–`r2m04`); with ENABLED a rotation fails closed and shows up as a proxy
   deny + login error; re-run `make snowflake-egress` (or set ADVISORY).
B2. **Airbyte → Snowflake with the same key.** `scripts/validate_official_trains.py
   --destination snowflake` runs the gold Terraform (`destination_snowflake.tf`:
   `key_pair_authentication { private_key = file("/workspace/.snowflake/rsa_key.p8") }`,
   the key path, not the key) in a credentialed sandbox, syncs through the Airbyte API,
   runs the gold dbt project *inside* the sandbox (dbt-snowflake through the proxy; the
   Postgres variant needs a side container), grades, syncs again, cleans up. Result:
   `cars` 63 / `train` 20 rows, normalized fingerprints equal to the source CSVs
   (Snowflake's `FLOAT` / `NUMBER` and Postgres' `numeric` hash the same), reward 1.0,
   7/7 columns; after a second sync 126 / 40 rows and EL fails; 5 Airbyte resources
   deleted, database dropped, nothing left. Timings: database 3.9 s, sandbox 1.2 s,
   `terraform apply` 21.3 s, sync 165.9 s, dbt 5.9 s, grade 3.6 s, cleanup 1.6 s,
   total 262.5 s. Airbyte job start-up dominates (each connection's job takes 50–90 s
   for 63 or 20 rows). The destination connector runs in Airbyte's own pods (direct
   internet), not through our proxy.
B3. **Replay through Airbyte in the env.** `ExtractLoadBackend` got three replay hooks:
   `replay_files(artifacts, old_ns, new_ns)`, `replay_apply_command` and
   `replay_needs_task_files`. For `AirbyteBackend`:
   * the submitted `elt/*.tf` files are moved to the replay's namespace by replacing
     whole identifiers that contain the rollout id: the name prefix `rl_<id>_` →
     `rl_<id>_rp_` and the database `ELTRL_<ID>` → `ELTRL_<ID>_RP` (case kept; the task
     schema `TRAINS` and the account are unchanged). Terraform that reads
     `/workspace/config.yaml` instead also works: the replay sandbox gets the task's
     agent-visible files with config.yaml rendered for the replay namespace;
   * `terraform init && terraform apply` runs in a fresh credentialed sandbox whose
     proxy guard only accepts the replay's prefix; the tfstate it writes is synced by
     the host; `dbt run` with our profile; graded with dbt-built models only;
   * the replay's Airbyte resources are deleted with its prefix + tfstate, then its
     database is dropped (also on errors);
   * `ELTEnvConfig.credentialed` (= `el_backend == "airbyte"`) builds the network
     policy per namespace (`official.tasks.credentialed_policy`: adapter egress hosts
     + AirbyteGuard with prefix, connector definitions, the task's flat-file URLs,
     injected Airbyte credentials) and renders config.yaml with
     `render_airbyte_config`; `official:<task>` task names load official tasks with
     their host-only data.

   The agent's own tfstate is never copied (it is not an artifact). An agent that
   builds its names in a way the rewrite cannot see (e.g. `"rl_${var.a}${var.b}"` from
   pieces) fails the replay; the prompt already says the pipeline is re-run.

   **Hidden-data replay for `trains`: skipped** (`hidden_replay/skipped = 1`). It is not
   straightforward: the `cars` source is the published custom connector whose
   `url_base` (`http://elt-api:5005`) is baked into a definition shared by all
   rollouts, and `train` is a public Google Drive URL that Airbyte's pods fetch
   themselves. A perturbed replay would need a second connector definition and API
   container, a file server reachable from Airbyte's kind cluster, a rewrite of the
   agent's source definition ids and URLs (beyond the namespace rewrite above), and a
   gold run on Snowflake per variant for its ground truth. The replay alone stays the
   anti-hard-coding defense for official tasks (reward_hacking row 4).
B4. **Credentialed gold rollout = 1.0** (`scripts/official_rollout.py --policy gold`,
   [evidence](examples/official_trains_rollout/README.md)). The scripted policy
   (`scripted.official_policy_messages`) does what an agent would: reads
   `data_model.yaml`, writes 5 Terraform files + 2 dbt files, `terraform apply`,
   `run_sync`, one `sql_query`, `dbt run`, `submit`. Reward 1.0 = EL 2/2 + T_model 1/1
   + T_col 7/7, live and replay; termination `tool_stopped` (submit), 13 turns. Wall
   clock 289.7 s: start 6.8, apply 18.8, `run_sync` 118.7, `sql_query` 1.8, `dbt run`
   11.0, submit + freeze 0.4, live grade 3.5, replay 121.6 (apply 13.0, sync 96.8,
   dbt 5.7, grade 3.5), official evaluator 5.9, cleanup 0.8. About 75 % of the time
   is Airbyte job overhead; for RL this means ~5 minutes per trajectory and ~2 of
   them in grading, so `max_concurrent_replays` and the group size, not the model,
   bound the throughput.
B5. **Official cross-check agrees.** `elt_rl/official/official_eval.py` copies
   ELT-Bench's `eva_stage1.py`, `eva_stage2.py`, `db_connectors.py`, `table.json`,
   `sort_key.json` and `sql/trains/` unchanged into a scratch folder, and runs them in
   their own venv (their pins: `numpy<2`, pandas, the Snowflake connector; the
   Databricks / Redshift drivers left out) against the live database, before cleanup.
   The credential file holds the key's path (`private_key_file`, `SNOWFLAKE_JWT`),
   not the key. Stage 1: `Success: trains schema and tables verified` (cars, train);
   stage 2 (rule `typed`, sort key `train_id`): `trains` match, 7/7 columns. Our
   official-style score 1.0, our strict reward 1.0: no difference, because the gold
   output is exact (0/1 flags, counts, unchanged strings). Where they would differ is
   documented above ("Why our grader is stricter").
B6. **Negative controls on Snowflake.** `empty` → 0.0 (10.4 s). `duplicate_sync` → 0.0:
   raw counts 126 / 40, fingerprints wrong, EL 0; the model built on duplicated rows
   has 40 rows instead of 20, so every column fails (on the toy tasks some columns
   survived and the reward was 0.03–0.04). The replay of the same submission (one
   sync) scores 1.0 alone; the combined credit is 0 because credit needs live AND
   replay.
B7. **Cleanup and cost.** After every run: no `ELTRL_*` database, no `rl_*` Airbyte
   resource, no sandbox container or internal network. The warehouse reports type and
   size **`ADAPTIVE`** (Snowflake Adaptive Compute; the account owner confirmed it with
   `SHOW WAREHOUSES` as ACCOUNTADMIN: no size or auto-suspend setting, maximum query
   performance level Small, resource monitor `ELT_RL_MONITOR`). It bills per query and
   costs nothing while idle, so there is nothing to suspend after a run, and an
   estimate from warehouse uptime does not apply to it. **The authoritative number is
   `ACCOUNT_USAGE` metering, run by an administrator**: the service role cannot read it
   (needs ACCOUNTADMIN or MONITOR USAGE), and we did not add that grant, because the
   agent holds this key. `scripts/snowflake_usage.py` reports what the role can see
   (1,097 queries in Phase 4B, 257 on the warehouse, 0.016 cloud-services credits) and
   prints the admin query. Phase 4B ran 8 egress probes, the B2 validation, three gold
   rollouts (one ended in the OrbStack crash right after its database was created, one
   completed its episode and replay but lost its report to a bug in the evaluator
   call, one complete), the two negative controls and the live self-check tests.
B8. **Shared-key risk: design only, not implemented** (next subsection).
B9. **One command for graders.** `make official-rollout`: `official-setup` (fetch,
   sources, connector), `snowflake-egress` (writes the account's extra hosts),
   `scripts/official_rollout.py --policy gold --official-eval`, then, if
   `TINKER_API_KEY` is in `.env`, `make official-agent-rollout` = `python -m
   elt_rl.train r1 --tasks official:trains` (one model episode, sampling only, with
   the same budget guard, 402 stop and transcripts as `make rl-step`). `train.py`
   switches the env to credentialed mode when the tasks are `official:<task>`, and
   refuses a mix of toy and official tasks in one run. The manual steps (Airbyte
   install, keygen, setup SQL in Snowsight, `account:`) are in the README. The agent
   rollout was not run here (no Tinker calls in this phase).

### B8. Shared-key risk and the better design (not implemented)

**The risk today.** In credentialed mode the sandbox holds the service user's private
key (`/workspace/.snowflake/rsa_key.p8`), because the agent runs dbt-snowflake (and
its Terraform reads the key for the Airbyte destination). Every rollout uses the same
user and role `ELT_RL_ROLE`, which may create databases and owns every `ELTRL_*`
database. So an agent can, from its sandbox, through the allowed Snowflake host:

* read, rewrite or drop a sibling rollout's `ELTRL_*` database (another trajectory of
  the same group, or a replay running at the same time), changing *its* reward;
* create databases outside the per-rollout naming (they are still owned by the role,
  so `cleanup()` would miss them unless they start with `ELTRL_`);
* copy the key out in its own artifacts or tool output (the key then sits in our
  transcripts; it does not leave the host through the proxy except to Snowflake).

The egress proxy limits *where* the sandbox can connect, not *what* the role may do
once connected. The grader reads only the rollout's own database, and `sql_query`
is guarded, but dbt and Terraform in the sandbox are not.

**Better design: the key stays on the host.**

1. *Host-side `run_dbt` tool.* The agent writes its dbt project in `/workspace/elt/`
   as now, but cannot run dbt against Snowflake itself. A new tool `run_dbt(args)`
   copies the project (the same allowlist as the replay: the dbt project only, no
   `profiles.yml`) into a separate, short-lived **runner** container that has the
   key and our profile for the rollout's namespace, runs
   `dbt run|build|test|compile|ls` there (no `--profiles-dir`, no `run-operation`
   with arbitrary macros unless allowed), and returns stdout and `target/` artefacts
   (`run_results.json`, compiled SQL) to the agent's workdir. The runner has no
   agent code beyond the dbt project and dies after each call.
2. *`sql_query` stays host-side and read-only* (sqlglot guard + pinned session +
   timeout), as today.
3. *Airbyte stays host-side too:* the guard already injects the Airbyte password;
   the destination's private key would be injected the same way (the agent's
   Terraform names the destination, the host/proxy fills `credentials`), so no key
   file is ever written into the sandbox. The sandbox then needs no Snowflake egress
   at all: its allowlist shrinks to the Airbyte API.
4. *Per-rollout privileges.* Even host-side, every runner should hold only its own
   rollout's rights: either (a) a role + user per rollout, created by an admin role
   at episode start (`CREATE ROLE ELTRL_<ID>_ROLE; GRANT OWNERSHIP ON DATABASE ...;
   CREATE USER ... TYPE = SERVICE RSA_PUBLIC_KEY = ...`, two to four statements
   and one fresh key pair per rollout, dropped at cleanup), or (b) a fixed **pool** of
   N service users / roles (N = maximum concurrent rollouts + replays, e.g. 12),
   leased per rollout, each with `OWNERSHIP` of only the databases of its current
   lease, re-granted at lease time. (a) is the cleanest isolation; (b) avoids user
   churn and key generation per episode and works for parallel training as long as
   leases are released reliably (cleanup already runs for every rollout).

**Trade-offs vs ELT-Bench ("the agent runs dbt itself").**

| | agent runs dbt in its sandbox (ELT-Bench, our current state) | host-side `run_dbt` runner |
|---|---|---|
| fidelity to the benchmark | same as the official harness: free shell, any dbt flag, `dbt debug`, packages | the agent learns a tool call instead of a shell command; flags and subcommands are a whitelist |
| key exposure | key in every sandbox; one leaked key = all rollouts' data | key never in an agent-controlled process |
| cross-rollout tampering | possible with a shared role (row 17) | impossible with per-rollout roles; with a shared role only through dbt SQL in the runner, which still needs (4) |
| egress | Snowflake host + CRL + stage host must be allowlisted | sandbox needs only the Airbyte API (no internet at all) |
| exfiltration through allowed hosts | Snowflake stages / external functions reachable | not reachable from the sandbox |
| cost / latency | one container per rollout | + one runner start per `run_dbt` (~1–2 s) |
| what can still go wrong | agent `dbt` hooks / macros run arbitrary SQL with full role rights | hooks still run SQL, but only with the rollout's own rights |
| training signal | identical rewards (the replay already runs dbt host-controlled) | identical rewards; the replay path already *is* a host-side dbt run |

Recommendation for real RL training at scale: host-side `run_dbt` + per-rollout
roles from a pool (b). For benchmark-faithful evaluation of a fixed model, keep the
ELT-Bench setup, run rollouts **sequentially**, and accept the shared key.

### Infrastructure incident

During the first B4 attempt OrbStack's VM manager crashed (`Daemon exited: signal 11`
right after `vmnet start timed out` while Docker created the sandbox's internal
network). Our start path dropped the new database at once; the proxy container and
network it had created were removed with `make clean-sandboxes` after `orb start`.
Airbyte's node came back by itself (API healthy after 65 s); `elt-api` and
`elt-rl-pgdest` were started again. Risk for long runs: every credentialed sandbox
creates one internal network, and OrbStack's network setup can fail under load; the
env treats such a failure as an infra error (retried once, then the trajectory is
dropped), which is the right behaviour, but a VM crash takes all running rollouts
with it.

### Account defaults the service role inherits (found in B7)

`ELT_RL_ROLE` also has whatever the trial account grants to `PUBLIC`: among others
`USE AI FUNCTIONS` and `SNOWFLAKE.CORTEX_USER` (Cortex LLM functions, billed in
credits), `USAGE` on the role `SNOWFLAKE_LEARNING_ROLE` (CREATE SCHEMA in
`SNOWFLAKE_LEARNING_DB`), compute-pool and PyPI repository usage. With the key in the
sandbox, an agent could ask a Cortex model for help or write outside `ELTRL_*`. We did
not change the account. Recommendation for an RL account (as ACCOUNTADMIN; affects
every user of the account): `REVOKE USE AI FUNCTIONS ON ACCOUNT FROM ROLE PUBLIC;
REVOKE DATABASE ROLE SNOWFLAKE.CORTEX_USER FROM ROLE PUBLIC; REVOKE ROLE
SNOWFLAKE_LEARNING_ROLE FROM ROLE PUBLIC;` (reward_hacking row 19). The B8 design
removes the issue for the agent, because the key leaves the sandbox.

### Test changes required by Phase 4B

* `test_snowflake_adapter.py` unchanged; the dbt profile and host connection now carry
  `revocation_check_mode` / `crl_check_mode` (new tests in `tests/test_phase4b.py`).
* `ELTRollout._start_sandbox` takes the task (the network policy depends on it).
* The replay's info metrics gained per-stage timings (`replay/time_*`) and
  `replay/el_apply_ok`; `replay/has_el_config` is now "any EL config file present"
  (for Airbyte the bundle's own stub `elt/main.tf` counts, so `empty` shows 1.0 there
  while its replay EL still fails).
* New: `tests/test_phase4b.py` (10 tests: Terraform rewrite, replay hooks, settings,
  credentialed policy, official scripted policies, official tasks in the builder and
  the training CLI), `test_plain_http_forward_pins_host_header`, and the live
  `test_sandbox_reaches_snowflake_only_through_the_proxy`.

### Deviations from the Phase 4B spec

* **Compute credits not metered by us**: only an administrator can (B7).
* **The warehouse is `ADAPTIVE`**, not the classic X-SMALL the setup SQL asks for
  (account behaviour; the env works with either).
* **Hidden replay skipped** for `trains` (B3).
* **Official evaluator dependencies**: its `requirements.txt` minus the Databricks and
  Redshift drivers, in a separate venv; the scripts themselves unchanged.
* **Extra hardening not asked for**: plain-HTTP forwards to non-Airbyte hosts are
  GET / HEAD only with a pinned `Host` (row 18).
* **No model rollout on `trains`**: the plumbing (`make official-agent-rollout`) is
  ready, but this phase made no Tinker calls.

## Ground-truth hygiene

* Only the grader reads ground truth: `grader.load_ground_truth` on the host, from
  `data/official/<task>/_private/` (never copied or mounted into a sandbox, excluded
  from `agent_visible_files()`), and `elt_rl/official/official_eval.py`, which copies
  the CSV into a scratch folder for the official evaluator and deletes it after the
  run. Nobody prints it: no `cat`, `head`, `less` or `print` of a ground-truth file
  or of its values in terminals, logs, docs, commit messages or the evidence bundle.
  Reports contain only pass/fail per table and column, row counts and column names
  (`stage2.json` of the official evaluator holds column names only).
* **Disclosure (Phase 4A):** while checking the download of `trains`' ground truth,
  `head -3` printed its header and first two rows to a terminal. That was a
  mistake under this rule. Why the `trains` gold solution is still valid:
  1. it was written from `data_model.yaml` alone (the column descriptions), and its
     interpretation choices are documented in `elt_rl/official_gold/trains/README.md`
     with the description sentence each one follows;
  2. it is used only to test the environment (the scripted gold policy, B2/B4 here),
     never as training data, never in a prompt, and never to tune the grader;
  3. a model trained with this env never sees it: gold files live in
     `elt_rl/official_gold/`, which is not part of any sandbox;
  4. the two rows printed do not determine the model: 20 rows, 7 columns, of which
     5 are derived flags computed by SQL over 63 `cars` rows; the check that matters,
     ELT-Bench's own evaluator, scores the gold result as a pass (B5).
* Since then: no ground-truth file was opened in a terminal or editor during
  Phase 4B; the secret scan (self-checks) also looks for ground-truth values in git
  history and in `docs/examples/`, comparing in memory without printing them.

## Phase 5 decisions (efficiency)

Measurements, options and the correctness arguments are in
[efficiency.md](efficiency.md).

P5-1. **Skip the replays of a live grade of 0.** `combine` only removes credit, so the
   reward is identical. Flag: `skip_replay_when_live_zero`.
P5-2. **EL cache: local loader only, off by default.** It saves milliseconds locally. For
   Snowflake it would be writable with the key the sandbox holds, and Terraform cannot
   be keyed by its text.
P5-3. **Airbyte: two connections of a sync run concurrently; jobs are polled every 1 s.**
   A failed call cancels the jobs it started.

### Test changes required by Phase 5

* `test_offline_rl.py`: a trajectory has replay rewards unless its live grade is 0, in
  which case it carries `replay/skipped_live_zero`.
* New: `tests/test_el_cache.py`, `tests/integration/test_efficiency_env.py`, three tests
  for job concurrency in `tests/test_airbyte_backend.py`.
