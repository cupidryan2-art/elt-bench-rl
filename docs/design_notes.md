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
    warehouse, so no background process can change it during grading.
12. **Grading happens in `reward_fn` (cookbook protocol).** Consequence: episodes ended by a
    parse error, context overflow or a runner timeout are not graded (the cookbook gives
    them its fixed penalty). Moving grading to `compute_group_rewards` (recon R1) is an open
    question for Phase 3.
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
