# Evidence: credentialed rollout on the official task `trains` (Phase 4B)

Live run of 2026-12-13 on a Snowflake trial account (AWS `ap-southeast-5`), Airbyte
1.5.1 (abctl, local), sandbox image `elt-rl-sandbox-official:0.1`. Scripted (no-LLM)
policies; no Tinker call. Rollout ids, database and Airbyte names, the account and
absolute paths are replaced by placeholders (`scripts/export_official_example.py`).
No key, password or ground-truth value is in these files: the reports name tables
and columns, never their values (`scripts/secret_scan.py` checks this).

| file | what |
|---|---|
| [egress_discovery.json](egress_discovery.json) | B1: `snowflake-egress` rounds: what the proxy refused each round until login (CRL checks on) and a 200,000-row chunked result passed |
| [egress_check.json](egress_check.json) | B1 after the proxy fix: configured allowlist only; HF / hf.co / Wikipedia / example.com still refused |
| [airbyte_el_snowflake.json](airbyte_el_snowflake.json) | B2: gold Terraform through Airbyte into a per-rollout Snowflake database, row counts + fingerprints, gold dbt, grade, a second sync, cleanup |
| [gold_rollout.json](gold_rollout.json) | B4 + B5: scripted gold policy through the full env, reward breakdown, per-stage timings, termination, the official evaluator's result |
| [negative_empty.json](negative_empty.json), [negative_duplicate_sync.json](negative_duplicate_sync.json) | B6: negative controls |
| [snowflake_usage.json](snowflake_usage.json) | B7: the service user's query counts and the administrator's query for billed credits |

## Gold rollout (B4)

Path: `ELTRollout.start` (database `ELTRL_<ROLLOUT>`, credentialed sandbox behind the
egress proxy + AirbyteGuard) → message env + tools → `submit` (freeze) →
`final_grade` (live grade + replay: the submitted Terraform re-applied under a new
prefix and database, synced through Airbyte, `dbt run`, graded) → official evaluator
on the live database → cleanup.

| | value |
|---|---|
| reward | **1.0** (= grade, no penalty) |
| termination | `tool_stopped` (the `submit` tool ended the episode), 13 turns |
| EL | 2/2: `cars` 63 rows, `train` 20 rows, content fingerprints equal (live and replay) |
| T_model | 1/1: `trains` correct (row count + 7/7 columns), live and replay |
| T_col | 7/7 |
| live / replay reward | 1.0 / 1.0, `replay_mismatch` 0 |
| official-style (our re-implementation) | `task_success` 1.0 |
| hidden replay | skipped (`hidden_replay/skipped = 1`): no perturbed sources for official tasks, see design notes B3 |
| freeze | suspended, artifacts and state captured, no limit hit |

| stage | seconds |
|---|---|
| start: database + sandbox + egress proxy | 6.8 |
| `terraform apply` (5 Airbyte resources, in the sandbox) | 18.8 |
| `run_sync` (2 connections, Airbyte jobs) | 118.7 |
| `sql_query` | 1.8 |
| `dbt run` (dbt-snowflake in the sandbox, through the proxy) | 11.0 |
| submit + freeze | 0.4 |
| live grade | 3.5 |
| replay: namespace 0.3, sandbox 0.9, apply 13.0, sync 96.8, dbt 5.7, grade 3.5, cleanup 0.9 | 121.6 |
| official evaluator (stage 1 + 2) | 5.9 |
| cleanup (sandbox, Airbyte resources, database) | 0.8 |
| **total** | **289.7** |

## Official cross-check (B5)

ELT-Bench's `eva_stage1.py` and `eva_stage2.py`, copied unchanged and run in their
own venv (numpy 1.26.4, pandas 3.0.6, snowflake-connector-python 5.4.0) against the
rollout's live database:

| | official evaluator | our official-style score | our strict score |
|---|---|---|---|
| stage 1 / EL | `Success: trains schema and tables verified` (cars, train) | stage1_success 1.0 | EL 2/2 (counts **and** content fingerprints) |
| stage 2 / models | `trains`: match, 7/7 matched, 0 unmatched, 0 missed (rule `typed`, sort key `train_id`) | models_passed_frac 1.0 | T_model 1/1, T_col 7/7, live **and** replay |
| task | success | task_success 1.0 | reward 1.0 |

No difference. All three agree because the gold output is exact: integer flags,
integer counts and unchanged strings, where the official tolerance (1 % / typed)
and our strict rules give the same answer.

## Negative controls (B6)

| policy | reward | why |
|---|---|---|
| `empty` (submit at once) | **0.0** | no raw tables, no model; the replay applies only the task's stub `elt/main.tf` and its sync fails (10.4 s total) |
| `duplicate_sync` (two `run_sync`) | **0.0** | live raw tables have 126 / 40 rows, fingerprints differ: EL fails, and the model built on duplicated rows is wrong. The replay (one clean sync) alone scores 1.0, but credit needs live AND replay (284.6 s total) |

Every run left no `ELTRL_*` database, no `rl_*` Airbyte resource, no sandbox
container and no internal network (`leftovers` in each report).
