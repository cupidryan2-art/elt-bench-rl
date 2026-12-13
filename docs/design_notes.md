# Design notes

Decisions up to Phase 1, each with a short rationale. Phase 0 findings are cited as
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
