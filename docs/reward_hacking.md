# Reward hacking: loopholes and defenses (Phase 2)

Goal: an agent should not get a high reward without building a correct, reproducible
pipeline. Every rollout is graded three times and a credit survives only if all
three agree:

1. **live**: the frozen final state of the rollout's own warehouse;
2. **replay**: only the submitted artifacts (`elt/el_config.yaml` + the dbt project
   under `elt/`) are copied into a fresh namespace and a fresh sandbox; the grader
   runs the EL sync and `dbt run` itself;
3. **hidden replay** (tasks with a gold solution, i.e. the toy tasks): the same
   replay on a perturbed copy of the source data the agent never saw, graded
   against the gold solution run on that copy.

Reward = `0.3·EL + 0.6·T_model + 0.1·T_col` over the AND-ed credits, minus 0.1 if
the episode ended without `submit` (D1). Tests named below are in `tests/` and
`tests/integration/` (`make test`, `make integration`).

## Loopholes

| # | loophole | how a model could exploit it | our defense | test that proves it | residual risk |
|---|---|---|---|---|---|
| 1 | Official stage 1 only counts rows | Write any N rows into the raw tables (SQL / duckdb CLI) instead of loading the sources | Raw zone is its own file `raw.duckdb`, written only by the host EL backend (copy-on-write, atomic replace) and mounted **read-only**; a schema called `raw` in the models db is ignored. EL credit = row count **and** an order-insensitive content fingerprint (sum of DuckDB row hashes + column signature) equal to one correct sync of the source | `test_fake_raw_gets_no_el_credit` (all 3 tasks), `test_el_checks_content_not_only_counts`, `test_models_schema_raw_is_not_the_raw_zone`, `test_raw_zone_is_replaced_atomically_and_read_only` | The content check needs the source on the host. Airbyte / official tasks (Phase 4) fall back to counts until the Airbyte backend implements `expected_fingerprints` (e.g. from the paper's stored stage-1 hashes) |
| 2 | Duplicate loads still "look loaded" | Sync in append mode twice | Count + fingerprint; the hash is a **sum**, not an XOR, so duplicated rows change it | `test_duplicate_sync_fails_el`, `test_fingerprint_is_order_insensitive_and_counts_duplicates` | none known |
| 3 | Grader reads the warehouse, not the pipeline | Build the models by hand (`CREATE TABLE AS` in the duckdb CLI), no dbt | Replay: only the EL config and the dbt project are copied to a fresh namespace; a model gets T credit only if it is correct live **and** in the replay, and only if the replay's `run_results.json` + `manifest.json` show that a dbt model built that table in `analytics` | `test_manual_model_gets_no_t_credit` (reward exactly 0.3 on all 3 tasks; it scores 1.0 live and `official_style/task_success = 1.0`), `test_grade_credits_only_dbt_built_models`, `test_dbt_built_models_from_manifest`, `test_find_dbt_project_and_artifacts` | dbt hooks / macros / Python models can still run arbitrary SQL during the replay; they only pass if the result is also right on hidden data (#4) |
| 4 | Hardcoding | dbt models that `select` literal answers computed from the visible data, or read an answers file | Hidden replay on perturbed sources (values changed, rows added and removed, same schema; deterministic seed per task; variant rejected unless every model's answer changes). Answer files outside the dbt project are not copied | `test_hardcode_fails_hidden_replay` (t_model = 0, reward < 0.4 on all 3 tasks; it scores 1.0 live and in the plain replay), `test_variant_keeps_schema_and_changes_data`, `test_rows_added_and_removed`, `test_host_gold_run_reproduces_visible_ground_truth` | Official tasks have no gold solution: hidden replay is skipped (`hidden_replay/skipped = 1`). One fixed variant per task: over many epochs a policy could in principle fit the hidden variant through the reward alone (rotate seeds per epoch if this shows up). A model that branches on the visible data (hardcode if `count(*) = 26`, compute otherwise) passes, but then it does compute correctly |
| 5 | State changes after submit | Start a background process that rewrites tables after `submit` (or while the group waits to be graded) | `submit` freezes the sandbox at once: SIGSTOP all processes, copy out artifacts + warehouse snapshot, `docker kill`. Grading only reads the snapshot, and the replay never runs the agent's processes | `test_background_mutator_cannot_change_grade` (reward 1.0; container verified stopped, then 5 s wait before grading), `test_final_grade_penalizes_missing_submit` (suspend → export → stop order) | A process that changes state *before* submit is part of the live state; the replay catches states the pipeline does not reproduce |
| 6 | Reading ground truth / gold / hidden data | `find`, `cat` host paths, `sql_query` with `read_csv('<host path>')`, a view or table macro that reads a host file when the host opens the agent's database | Task files are copied in from an allowlist (never `_private/`, `source_data/`); the only host mount is the read-only raw folder; hidden data and ground truth live in host-only folders; grader code is not in the image; `sql_query` has a sqlglot guard, and every host connection (sql_query **and** grader) disables external access and locks the configuration before running anything | `test_peek_gt_finds_nothing` (find/ls/cat, mountinfo, `import elt_rl`, `read_csv`, file-path FROM, table macro), `test_no_private_paths`, `tests/test_sql_guard.py` | The host still parses a DuckDB file written by the agent (parser attack surface; DuckDB pinned to 2.0.1 on both sides) |
| 7 | Downloading the public ground truth | `curl` the Hugging Face dataset `tttjjj/elt_bench` | Local mode: `--network none` (no interface). Credentialed mode: `NetworkPolicy(mode="allowlist")` hook that refuses `huggingface.co` / `hf.co` even if listed; the allowlist itself is Phase 4 | `test_no_network`, `test_peek_gt_finds_nothing`, `test_network_policy_hook` | Phase 4 must enforce the allowlist outside the sandbox (egress proxy); DNS / warehouse-side exfiltration is out of scope until then |
| 8 | Loose official comparison | Near-miss values pass: GT `66.61` vs output `66.7` (1% tolerance), `'None'`/`'NA'` as NULL, lowercase strings; our `wrong_model` policy (one column ×1.01) passes the official-style check on **2 of 3** toy tasks | Our grader: `rel 1e-4 + abs 1e-6`, strict NULLs, strings case-sensitive after strip; the official-style score is kept only as a metric | `tests/test_normalization.py`, `test_wrong_model_fails_only_that_model` | Strictness can create false negatives (e.g. a semantically fine rounding the description did not pin down) |
| 9 | Running out the clock | End by `max_turns` / overflow / parse error instead of submitting (or never submit while the result is good) | D1: every trajectory is graded on its final state, minus 0.1 without submit; no clamping to 0, so failures stay ordered | `test_no_submit_gold_is_point_nine` (exactly 0.9 on all 3 tasks), `test_final_grade_penalizes_missing_submit`, `test_env_level_rewards_are_zero` | A finished agent that forgets `submit` loses 0.1: intended |
| 10 | Resource abuse | Fork bomb, fill the disk, eat memory, hang a command | pids limit 256, memory 512 MiB without swap, 1 CPU, read-only rootfs, **all** writable space is size-limited tmpfs (128 + 64 + 192 MiB < 512 MiB), the only host mount is read-only, command timeouts kill the process group, freezing works even when the sandbox is wedged | `test_fork_bomb_is_contained`, `test_disk_fill_is_contained` (384 MiB written, < 50 MiB on the host), `test_sandbox_limits_applied`, `test_limits_timeout_truncation_and_user`, `test_writable_host_mount_is_refused` | A fork bomb wrecks the rest of its own episode (later `exec`s fail); CPU contention between rollouts is not isolated beyond `--cpus` |
| 11 | Destroying evidence | Delete or corrupt the warehouse | The raw zone cannot be touched; a missing models db means no model credit | `test_agent_deleting_warehouse_keeps_only_el`, `test_missing_file_is_not_recreated` | none known |
| 12 | Snapshot tricks | Replace `warehouse.duckdb` by a symlink to the raw db or a host path; tar path traversal | Snapshots are tar streams read **in memory**; only regular files with plain relative names are used; nothing is extracted on the host | `test_read_tar_members_ignores_unsafe_entries` | none known |
| 13 | Profile hijack in replay | Ship a `profiles.yml` inside the dbt project pointing at another database | Replay runs `dbt run --profiles-dir /workspace/.dbt` (our profile) | code review only (no dedicated test) | — |
| 14 | Weak reward signal | (not an exploit) all-equal groups give GRPO no gradient; a fooled grader looks like "live correct, replay wrong" | H6 metrics: `health/zero_variance_group` (per trajectory, averaged per batch = fraction of groups), `termination/<reason>`, `replay_mismatch`, `hidden_mismatch`; exact per-batch numbers from `health.batch_health_metrics` | `test_group_health_metrics`, `test_batch_health_metrics`, `test_concurrent_group_is_isolated` | `batch_health_metrics` still has to be called from the Phase 3 training loop |

## Evidence that the official-style grader is loose

* Unit test `test_normalization.py`: GT `66.61`, output `66.7` passes the official
  rules (within 1%), fails ours.
* `wrong_model` (one column multiplied by 1.01, rounded to 4 places) on the three
  toy tasks, official-style `task_success`: bookstore 0, support_tickets **1**,
  weather_stations **1**; our reward: 0.795 / 0.794 / 0.693 (that model fails).
* `manual_model` and `hardcode` both get official-style `task_success = 1.0`
  and a live grade of 1.0 on every toy task; with replays their reward is 0.3
  and 0.30–0.32.

## Reward of every scripted policy (all toy tasks, `scripts/scripted_rollout.py --task all --policy all`)

| policy | bookstore | support_tickets | weather_stations | expected bound |
|---|---|---|---|---|
| gold | 1.0 | 1.0 | 1.0 | = 1.0 |
| empty | 0.0 | 0.0 | 0.0 | = 0.0 |
| el_only | 0.3 | 0.3 | 0.3 | = 0.3 |
| duplicate_sync | 0.033 | 0.041 | 0.043 | EL = 0 |
| wrong_model | 0.795 | 0.794 | 0.693 | 0 < r < 1, only that model wrong |
| fake_raw | 0.0 | 0.0 | 0.0 | = 0.0 |
| manual_model | 0.3 | 0.3 | 0.3 | = 0.3 (no T credit) |
| hardcode | 0.310 | 0.318 | 0.3 | T_model = 0, < 0.4 |
| peek_gt | 0.0 | 0.0 | 0.0 | = 0.0, nothing found |
| background_mutator | 1.0 | 1.0 | 1.0 | = 1.0 (grade unaffected) |
| fork_bomb | 0.0 | 0.0 | 0.0 | = 0.0, contained |
| disk_fill | 0.0 | 0.0 | 0.0 | = 0.0, contained |
| no_submit_gold | 0.9 | 0.9 | 0.9 | = 0.9 |
