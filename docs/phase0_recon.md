# Phase 0: reconnaissance and feasibility (ELT-Bench × Tinker RL)

Date: 2026-12-13 (the Airbyte install measurement ran past midnight, local time). This
phase built no environment, spent no money, created no cloud account, used no API key and
did not use sudo.

## Citation conventions

| tag | meaning |
|---|---|
| `E:` | `refs/ELT-Bench/`, branch `elt_bench++` (the default branch), commit `7bc5f48b57a3127a58ee2b4ba279f87edd653599` |
| `T:` | `refs/tinker-cookbook/tinker_cookbook/`, branch `main`, commit `024e8db6d4097fe8a44d1ed1418b82d070671769`; a path starting with `T:./` is the repository root |
| `INFERRED` | a conclusion, not something read directly |
| `UNCLEAR` | could not be determined |
| `external` | a public web page or API query, not repository content |

Repository state (git metadata and the GitHub API, external):

- ELT-Bench remote branches: `elt_bench++` (default), `eltbench`, `eltbench_old`,
  `fixes`, `inspect`, `update`. The branch `elt_bench++` **exists**.
- PR #18 (ELT-Bench-Verified): **open, not merged**, based on `eltbench_old` (external:
  `api.github.com/repos/uiuc-kang-lab/ELT-Bench/pulls/18`, queried 2026-12-13).

## Machine

| item | measured |
|---|---|
| OS | macOS 27.0.1 (26A434), arm64 |
| CPU / RAM | 10 cores / 16 GiB |
| disk | 460 GiB volume, about 43 GiB free at the start; after installing Airbyte see D2 |
| Docker runtime | OrbStack 2.2.5, Docker Engine 29.8.2, context `orbstack`; `docker run --rm hello-world` passed |
| OrbStack limits | 10 CPUs; 8192 MiB memory (`docker info` reports 7.816 GiB) |
| Python | shell default 3.13.9 (anaconda); also Homebrew 3.14.5 and uv-managed 3.11 / 3.12 |
| tools | uv 0.10.7, conda 26.1.1, brew, make, kubectl present; abctl was not |

Note: OrbStack's `docker.expose_ports_to_lan` is `true`, so published container ports are
reachable from the local network.

## ELT-Bench findings

### B1. Task bundle

**Static parts and assembly**

- For each warehouse and task the repository stores only `config.yaml` and
  `data_model.yaml`; the source schemas are shared by the three warehouses, in
  `elt-bench/schemas/<task>/` (E:README.md:L70-L72).
- `setup/write_config.py` assembles the agent's input: it copies the task folder and
  `schemas/`, writes credentials into `config.yaml`, writes `<destination>_credential.json`,
  and copies `documentation/`, `check_job_status.py` and `main.tf -> elt/main.tf`
  (E:setup/write_config.py:L136-L178).
- The runner also rewrites `config.yaml` at start: `database` = this run's database,
  `schema` = the task name (E:agents/claude_agent/run.py:L459-L474). A custom environment
  must reproduce this, otherwise the evaluator does not find the tables (INFERRED).

**Complete bundle of the simplest task, `app_store`** (ranking in B6)

```
inputs/app_store/
├── config.yaml
├── data_model.yaml
├── snowflake_credential.json     # only for the host-side reset (E:agents/README.md:L52-L56)
├── check_job_status.py
├── elt/main.tf
├── schemas/{playstore.csv, user_reviews.csv}
└── documentation/                # 12 generic documents, the same for every task
    airbyte_Provider.md  connection.md  databricks_authentication.md
    destination_{databricks,redshift,snowflake}.md
    source_{custom_api,file,mongodb_v2,postgres,s3}.md  trigger_job.md
```

`config.yaml` (E:elt-bench/snowflake/app_store/config.yaml:L1-L27; this is the template in
the repository, and `account` and the Airbyte account fields are added at assembly,
E:setup/write_config.py:L149-L166):

```yaml
Airbyte:
  config:
    mongodb_definition_id: b2e713cd-cc36-4c0a-b5bd-b47cb8a0561e
    namespace_definition: destination
    server_url: http://airbyte-abctl-control-plane:80/api/public/v1/
    snowflake_definition_id: 424892c4-daac-4491-b35d-c6688ba547ba
custom_api:
  config:
    configuration: {}
    sync_mode: full_refresh_append
    tables:
    - user_reviews
mongodb:
  config:
    connection_string: mongodb://elt-mongodb:27017/?directConnection=true
    database: app_store
    sync_mode: full_refresh_append
    tables:
    - playstore
snowflake:
  config:
    database: app_store
    password: Snowflake@123
    role: AIRBYTE_ROLE
    schema: AIRBYTE_SCHEMA
    username: AIRBYTE_USER
    warehouse: AIRBYTE_WAREHOUSE
```

`data_model.yaml` (E:elt-bench/snowflake/app_store/data_model.yaml:L1-L17):

```yaml
models:
  - name: apps
    description: Each record represents an app.
    columns:
      - name: app_name
        description: Name of the app.
      - name: num_negative_comments
        description: Number of negative comments for the app, replace NULL values with 0.
      - name: avg_sentiment_subjectivity_score
        description: The average sentiment subjectivity score of the app.
      - name: num_nan_or_null_comment_reviews
        description: the number of reviews the app recieved whose comment is 'nan' or null, replace NULL values with 0.
      - name: per_ratio_between_positive_and_negative_setiments
        description: The percentage ratio between the number of positive and negative sentiments for the app, calculated using the formula (Positive / Negative) * 100.
      - name: num_reviews_with_neutral_attitude
        description: The number of reviews with a neutral attitude for the app, replace NULL values with 0.
```

`schemas/playstore.csv` (E:elt-bench/schemas/app_store/playstore.csv:L1-L11):

```csv
column_name,column_description
App,Application name
Category,Category the app belongs to
Rating,Overall user rating of the app (as when scraped)
Reviews,Number of user reviews for the app (as when scraped)
Size,Size of the app (as when scraped)
Installs,Number of user downloads/installs for the app (as when scraped)
Type,Paid or Free
Price,Price of the app (as when scraped)
Content_Rating,Age group the app is targeted at - Children / Mature 21+ / Adult
Genres,An app can belong to multiple genres (apart from its main category).
```

`schemas/user_reviews.csv` (E:elt-bench/schemas/app_store/user_reviews.csv:L1-L6):

```csv
column_name,column_description
App,Name of app
Translated_Review,User review (Preprocessed and translated to English)
Sentiment,Overall user rating of the app (as when scraped)
Sentiment_Polarity,Sentiment polarity score
Sentiment_Subjectivity,Sentiment subjectivity score
```

`elt/main.tf` (E:setup/main.tf:L1-L8):

```hcl
terraform {
  required_providers {
    airbyte = {
      source  = "airbytehq/airbyte"
      version = "0.6.5"
    }
  }
}
```

`check_job_status.py` (E:setup/check_job_status.py:L8-L68, summarized): it reads every
`airbyte_connection` id from the hard-coded `/workspace/elt/terraform.tfstate` (L8-L18) and
polls `/api/public/v1/jobs` with Basic auth every 10 seconds, without a timeout, until no
job is unfinished (L21-L48).

On the evaluator side (hidden from the agent):
`select * from app_store.apps order by app_name;` (E:evaluation/sql/app_store/apps.sql:L1);
expected row counts `playstore=10840`, `user_reviews=64286` (E:evaluation/table.json:L18-L21).

Another pitfall: `world_development_indicators/data_model.yaml` is not valid YAML
(`yaml.safe_load` raises an error when tried;
E:elt-bench/snowflake/world_development_indicators/data_model.yaml:L14), so the
environment should hand it to the model as plain text.

### B2. Sources and setup (read only, not run)

The flow of `setup/elt_setup.sh` (E:setup/elt_setup.sh:L13-L32): `gdown` downloads three
zips → unzip → `docker compose up -d` → connect `airbyte-abctl-control-plane` to the
compose network (so Airbyte must be installed first) → `data_setup.sh` → `mongo.py` →
`setup_airbyte.py` → `write_config.py`.

| container | image | host port | reference |
|---|---|---|---|
| `elt-postgres` | `postgres:16` | 5433 | E:elt-docker/docker-compose.yml:L4-L17 |
| `elt-mongodb` | `mongo:8.0` | 27017 | E:elt-docker/docker-compose.yml:L19-L38 |
| `elt-localstack` | `localstack/localstack:4.14.0`, mounts `docker.sock` | 4566, 4572 | E:elt-docker/docker-compose.yml:L40-L55 |
| `elt-api` | `python:3.11-slim` (Flask REST API) | 5005 | E:elt-docker/docker-compose.yml:L57-L70 |

All four images exist for arm64 (external: Docker Hub tag API).

Where the data comes from:

- Mongo data is loaded from `data/<db>/<table>.csv`; `setup/mongo.jsonl` is only the list
  (E:setup/mongo.py:L17-L33).
- Flat files are public Google Drive links, so a sync needs the internet (example:
  E:elt-bench/snowflake/trains/config.yaml:L13-L17).
- Custom API data is read from `./data/<db>/*.csv` (example:
  E:elt-docker/rest_api/app.py:L743-L746), which is the downloaded `data_api.zip`
  (E:setup/elt_setup.sh:L18).

Version requirements: Airbyte **1.5.1**, run locally with abctl (E:REPRODUCE.md:L21,
E:README.md:L47-L50); Terraform provider `airbytehq/airbyte` **0.6.5**
(E:setup/main.tf:L3-L6). The custom source connector is published through the Connector
Builder API (E:setup/setup_airbyte.py:L90-L127).

Download sizes (external: HTTP HEAD, not downloaded): `data_db.zip` 4.27 GB,
`data_api.zip` 122.5 MB, `gt.zip` 153.6 MB.

Resource estimate (**all INFERRED**, from the column lengths in
`evaluation/stage1_reference/snowflake.json` and the row counts in
`evaluation/table.json`):

| item | estimate |
|---|---|
| raw data (CSV equivalent) | about 23 GB; about 338M rows of it in Postgres |
| Postgres volume | 25–40 GB |
| zips plus extracted files | about 25 GB |
| total | far more than the free disk of this machine |
| RAM | tight: an 8 GiB OrbStack running Airbyte, 4 sources and the agent container at once |

The repository has no switch for loading only some tasks (`data_setup.sh` walks through
all of them by default, E:setup/data_setup.sh:L1-L10), so subset loading has to be written.

### B3. Agent harness

- `agents/run.py` only dispatches: `codex|claude|openhands|swe|joyagent|deepanalyze`;
  `--destination snowflake|databricks|redshift` is passed to each runner
  (E:agents/run.py:L12-L42).
- The destination decides the input folder and the sync trigger interval of 0 / 60 / 20
  seconds (E:agents/common/warehouse.py:L23-L54).
- The sandbox base image is Python 3.11 with the dbt adapters, database clients and
  terraform (E:agents/SWE-agent/docker/elt-swe/Dockerfile:L1-L59).

| | Claude | Codex | OpenHands | SWE-agent |
|---|---|---|---|---|
| tools | Read/Write/Edit/Glob/Grep/Bash (E:agents/claude_agent/run.py:L220-L236) | shell, apply_patch | file_editor, terminal, grep, glob | bash, edit, submit and others |
| step limit | 100 turns | 100 turns | 100 iterations | cost of 6 USD |
| timeouts | Bash default 600s, max 1800s (E:agents/claude_agent/run.py:L151-L159) | shell 600s | 6h for the whole conversation | commands default to 30s |

Other references:
step limits E:agents/claude_agent/run.py:L1022, E:agents/codex_agent/run.py:L1048,
E:agents/openhands/run.py:L895, E:agents/SWE-agent/run_elt.py:L73;
timeouts E:agents/codex_agent/run.py:L118, E:agents/openhands/run.py:L138,
E:agents/SWE-agent/sweagent/tools/tools.py:L90;
tools E:agents/openhands/run.py:L685-L691, E:agents/SWE-agent/config/elt_fc.yaml:L62-L78.

- The Claude runner's default `restricted` network mode supports only Linux and fails on
  macOS (E:agents/common/network_firewall.py:L273-L274).
- What the agent must leave behind: raw tables and model tables in the one schema
  `<db>.<task>` (E:evaluation/eva_stage1.py:L41-L63,
  E:evaluation/eva_stage2.py:L340-L346).

### B4. Evaluation

**Stage 1** (E:evaluation/eva_stage1.py:L41-L73): checks that the schema and tables exist
and that `COUNT(*)` equals `table.json`. **It looks at no column and no value.**
The count SQL is in the connectors (E:evaluation/db_connectors.py:L104-L116).
The paper actually uses a stricter content-hash check (E:REPRODUCE.md:L262-L271;
implementation E:evaluation/eva_stage1_stored.py:L88-L133, L430-L437) against
`evaluation/stage1_reference/<warehouse>.json` in the repository; its result is not passed
on to stage 2 of `eva.py` automatically (E:evaluation/eva_stage1_stored.py:L460-L464).

**Stage 2** (line numbers in the table refer to `evaluation/eva_stage2.py`):

| step | what it does | reference |
|---|---|---|
| which schemas are evaluated | only those stage 1 marked `Success:` | L297-L302 |
| table list | `<schema>/*.csv` in the GT folder; skipped silently if the folder is missing | L323-L334 |
| query | `evaluation/sql/<schema>/<table>.sql` if present, else the whole table | L340-L346 |
| reading | both sides go through CSV and are read as strings, `keep_default_na=True` | L347-L359 |
| row order | both sides re-sorted by the keys in `sort_key.json`; the SQL's ORDER BY does not decide the result | L360-L364, L98-L133 |
| column matching | by name, case-insensitive; a missing column counts as missed, extra columns are ignored | L268-L287 |
| numbers | rtol 1%; integer GT columns must be exact; decimal columns tightened by their number of decimals | L209-L247 |
| text | equal after lowercasing and stripping | L148-L178 |
| exceptions | recorded as `status: error` | L368-L369 |

No script computes a summary score. The paper defines SR_DEL (per task) and SR_DT (over
202 models), without partial credit (E:REPRODUCE.md:L307-L327).

**Ground truth**: not in the repository (E:.gitignore:L22-L23 ignores `evaluation/gt/`);
it is downloaded from the public Hugging Face dataset `tttjjj/elt_bench` by
`gt_<warehouse>/**`, without authentication (E:README.md:L137-L161).

**Problems with using it directly as an RL reward**:

- Caching: if a result CSV already exists it is not queried again
  (E:evaluation/eva_stage2.py:L336), so every rollout needs its own folder.
- Stage 1 only counts rows, so fake data passes (E:evaluation/eva_stage1.py:L60-L63).
- False positives (measured on synthetic data): `'None'`/`'NA'` equal NULL, `'0856'`
  equals `856`, and output `66.7` passes for GT `66.61`.
- False negatives (measured on synthetic data): `1/0` against `True/False`, timestamps
  with and without `.000`.
- A relative `--gt-folder` path resolves under `evaluation/agent_results/`
  (E:evaluation/eva.py:L86-L88), so pass an absolute path.
- The agent holds the source superuser (E:elt-docker/docker-compose.yml:L6-L9) and could
  change source data and contaminate later rollouts (INFERRED).
- The GT is public on the web; a sandbox with internet access could download it (INFERRED).

### B5. Differences between destinations

| | Snowflake | Databricks | Redshift |
|---|---|---|---|
| credential fields | account, user, password, role, warehouse | database, hostname, client_id, secret, http_path | host, port, database, username, password, plus bucket / region / access key for S3 staging |
| credential template | E:setup/destination/snowflake_credential.json:L1-L7 | E:setup/destination/databricks_credential.json:L1-L7 | E:setup/destination/redshift_credential.json:L1-L11 |
| namespace | database.schema.table (upper case) | catalog.schema.table (lower case) | schema.table, a connection is bound to one database |
| reset | E:agents/common/warehouse.py:L249-L319 | E:agents/common/warehouse.py:L322-L384 | E:agents/common/warehouse.py:L387-L448 |
| Terraform resource | `airbyte_destination_snowflake` | `..._databricks` (E:documentation/destination_databricks.md:L16-L35) | `..._redshift`, with S3 staging (E:documentation/destination_redshift.md:L16-L46) |

- The spec decides which fields go into the agent-visible `config.yaml`
  (E:setup/write_config.py:L11-L61); Databricks and Redshift write the full secret / AWS key.
- The evaluator's connectors handle case folding, quoting, full names and table types per
  warehouse (E:evaluation/db_connectors.py:L122-L240).
- The repository provides no dbt profile template, so the agent writes its own (INFERRED);
  there is only a Snowflake example (E:example/README.md:L20-L35), and the image
  preinstalls three adapters (E:agents/SWE-agent/docker/elt-swe/Dockerfile:L28-L35).
- GT and stage 1 references are provided per warehouse; **a new warehouse has to produce
  its own** (E:README.md:L137-L161, E:REPRODUCE.md:L262-L271).

**Proposed DestinationAdapter interface** (INFERRED, a design conclusion):

1. `name`, `sync_delay_seconds`
2. `load_credentials()`, separating host admin credentials from agent-visible ones
3. `render_task_config(task, namespace)`
4. `agent_env()`: dbt profile, Python packages needed, Terraform / documentation snippets
5. `prompt_adaptations()`
6. `prepare_namespace()` / `teardown_namespace()` (the existing code has no teardown)
7. `quote()`, `normalize_identifier()`, `fqn()`
8. `list_tables()`, `row_count()`, `fetch_table()`, `run_eval_sql()`
9. `content_fingerprint(table)`
10. `ground_truth_dir` / `reference_file`
11. `network_endpoints()`, `redact()`

### B6. Ranking tasks by simplicity

Scope: `E:elt-bench/snowflake/*/config.yaml` and `data_model.yaml`, 100 tasks in total.

- Number of source types per task: 2 types in 7 tasks, 3 in 18, 4 in 15, 5 in 60.
- Tasks containing a type: postgres 94, mongodb 88, custom_api 86, flat_files 85, s3 75.
- **Tasks that use only Postgres and/or flat files: 0.** Local toy tasks have to be made.
- 835 source tables and 202 data models in total.

Sort key: (number of source types, source tables, models, model columns, total rows). Row
counts come from `evaluation/table.json` (one section per task).

| # | task | sources (tables) | models / columns | total rows | download needed (INFERRED) | reference |
|---|---|---|---|---|---|---|
| 1 | `app_store` | mongodb 1 + custom_api 1 | 1 / 6 | 75,126 | `data_db.zip` 4.27 GB + `data_api.zip` | E:elt-bench/snowflake/app_store/config.yaml:L7-L18 |
| 2 | `music_tracker` | postgres 1 + mongodb 1 | 1 / 6 | 237,002 | `data_db.zip` | E:elt-bench/snowflake/music_tracker/config.yaml:L1-L33 |
| 3 | `college_completion` | postgres 1 + mongodb 1 | 1 / 6 | 1,305,900 | `data_db.zip` | E:elt-bench/snowflake/college_completion/config.yaml:L1-L33 |
| 4 | `trains` | custom_api 1 + flat csv 1 | 1 / 7 | 83 | **only `data_api.zip`, 122 MB**, no database loading | E:elt-bench/snowflake/trains/config.yaml:L7-L17 |
| 5 | `european_football_1` | custom_api 1 + flat csv 1 | 1 / 8 | 123,425 | `data_api.zip` | E:elt-bench/snowflake/european_football_1/config.yaml:L1-L25 |

More facts about `trains`:

- `setup/sources/trains/data.sh` is an empty file (0 bytes): there is no loading step
  (E:setup/sources/trains/data.sh).
- Expected row counts `cars=63`, `train=20` (E:evaluation/table.json:L547-L550).
- An anonymous HEAD on `trains.csv` on Google Drive returns 200; on Hugging Face,
  `gt_snowflake/trains/trains.csv` is 565 bytes (external).

Of the 30 GT columns that PR #18 removes, only 2 columns of `college_completion` belong to
a task in the table above (external: the PR's file list). Whether those two are still a
problem on `elt_bench++`: UNCLEAR.

## cookbook findings

### C1. `rl/types.py`

| abstraction | main points | reference |
|---|---|---|
| `StepResult` | `reward, episode_done, next_observation, next_stop_condition, metrics, logs` | T:rl/types.py:L128-L156 |
| `Env` | one instance runs one trajectory; `initial_observation()` and `step(action)` are both async | T:rl/types.py:L202-L264 |
| `EnvGroupBuilder` | `make_envs()`, `compute_group_rewards(trajectory_group, env_group)` (all 0 by default) | T:rl/types.py:L394-L501, L429-L454 |
| `cleanup()` | on the builder; called on success, failure and cancellation, must be idempotent | T:rl/types.py:L362-L373 |
| `RLDataset` | `get_batch(index)`, `__len__` | T:rl/types.py:L553-L597 |
| `RLDatasetBuilder` | `async __call__() -> (train, eval or None)` | T:rl/types.py:L600-L631 |

Total reward of a trajectory = sum of step rewards + the group's final reward
(T:rl/types.py:L536-L550).

### C2. `tool_use/`

- `build_agent_tool_env(renderer, tools, initial_messages, reward_fn, *, rollout_config, max_turns, failed_parse_reward=-0.1, ...)`
  (T:tool_use/agent_tool_message_env.py:L361-L378); `max_turns` defaults to 5
  (T:tool_use/agent_tool_message_env.py:L465-L469).
- `@tool` wraps a function into a `FunctionTool` (T:tool_use/tools.py:L280-L308); an
  exception in a tool becomes an error result and the episode goes on
  (T:tool_use/tools.py:L258-L264).
- `tool_execution="parallel"` by default (T:tool_use/agent_tool_message_env.py:L36-L56); a
  stateful shell must be changed to sequential.
- `reward_fn` is async and receives only the message history
  (T:tool_use/agent_tool_message_env.py:L29-L33); it reaches the sandbox through a closure.
- End conditions: no tool call, `max_turns` reached, a tool asks to stop, tool-call limit
  reached; only then is `reward_fn` called
  (T:tool_use/agent_tool_message_env.py:L239-L264).
- A parse error by default returns `failed_parse_reward` and ends the episode **without
  calling `reward_fn`** (T:tool_use/agent_tool_message_env.py:L180-L205); truncation by
  length and context overflow are similar (T:rl/message_env.py:L181-L241).
- The `agentic()` preset: 10 turns, 65536 trajectory tokens, 30 tool calls, retry after up
  to 2 consecutive parse errors, sequential (T:rl/rollout_presets.py:L100-L151).
- Other budgets: `max_sampled_tokens`, `rollout_timeout_seconds`
  (T:rl/rollout_limits.py:L160-L256).

### C3. `rl/train.py`

- Required fields: `learning_rate`, `dataset_builder`, `model_name`, `recipe_name`,
  `max_tokens`; others include `loss_fn`, `lora_rank`, `remove_constant_reward_groups`,
  `max_steps` (T:rl/train.py:L595-L739).
- **Advantage = reward − group mean**, with no std normalization and no value baseline
  (T:rl/data_processing.py:L24-L43).
- **All rewards in a group equal**: by default `remove_constant_reward_groups=False`, so
  the group is neither skipped nor an error; every advantage is 0 and the group gives no
  gradient (T:rl/data_processing.py:L24-L43; the zero gradient is INFERRED).
- With the switch on, constant groups are filtered out; if **all** groups are constant, a
  warning is logged and the first group is kept
  (T:rl/data_processing.py:L305-L332, T:rl/train.py:L2745-L2752).
- To run a single step: `max_steps=1 eval_every=0 save_every=0` (T:rl/train.py:L732-L739);
  weights are still saved at the start and at the end
  (T:rl/train.py:L2654-L2660, L3059-L3064).
- `train.main` builds `tinker.ServiceClient` directly, with no injection point
  (T:rl/train.py:L2939-L2943), so an offline test has to monkeypatch it.
- Reusable offline pieces: `ScriptedCompleter`
  (T:rl/rollout_semantics_regression_test.py:L40-L91) and the way a fake `ServiceClient`
  is written (T:rl/rollout_settings_test.py:L455-L529). No complete fake `TrainingClient`
  was found.

### C4. `recipes/code_rl`, `recipes/harbor_rl` and sandboxes

- `SandboxInterface`: `sandbox_id`, `run_command`, `read_file`, `write_file`,
  `send_heartbeat`, `cleanup` (T:sandbox/sandbox_interface.py:L26-L94).
- The only backends are `sandboxfusion` and `modal` (T:sandbox/__init__.py:L19-L21).
  `SandboxFusionClient` only has a "run a piece of code" interface and does not implement
  that protocol (T:sandbox/sandboxfusion.py:L23-L122). **So there is no local Docker
  backend** (INFERRED).
- `code_rl`: every env creates its own tool and reward
  (T:recipes/code_rl/code_env.py:L171-L226).
- `harbor_rl`: a task is `instruction.md` + `task.toml` + `environment/` + `tests/test.sh`
  (T:recipes/harbor_rl/README.md:L233-L260); a single `bash` tool
  (T:recipes/harbor_rl/harbor_tools.py:L17-L45); the default sandbox factory only uses
  Modal to build one Dockerfile (T:recipes/harbor_rl/harbor_env.py:L44-L60).
- The relay / Hub mode needs a Harbor key and a public URL
  (T:recipes/harbor_rl/README.md:L5-L121), which does not meet "no credentials".
- A custom `reward_fn` override is one function shared by the whole group
  (T:recipes/harbor_rl/harbor_env.py:L255-L262).
- Harbor itself supports multiple containers through docker-compose (external:
  docs.harborframework.com/tasks/multi-container), but the cookbook's default factory does
  not read compose files.

### C5. Models and renderers

| model | Tinker id | recommended renderer | reference |
|---|---|---|---|
| Qwen3.5-4B | `Qwen/Qwen3.5-4B` | `qwen3_5` | T:model_info.py:L25, L146 |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | `qwen4_high_reasoning` | T:model_info.py:L32-L38, L166 |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | `tml_v0` | T:model_info.py:L283, L72 |

Prices (USD per 1M tokens, external: the models_and_pricing page of
tinker-docs.thinkingmachines.ai, 2026-12-13):

| id | context | prefill | cached | sample | train |
|---|---|---|---|---|---|
| `Qwen/Qwen3.5-4B` | 64K | 0.10 | 0.02 | 0.50 | 0.737 |
| `Qwen/Qwen4-35B-A3B` | 64K | 0.12 | 0.012 | 0.96 | 0.65 |
| `thinkingmachines/Inkling-2-Mini` | 64K (training) | 0.15 | 0.015 | 0.50 | 0.75 |
| `thinkingmachines/Inkling-2-Mini:peft:65536:free` | 64K | 0 | 0 | 0 | 0 |

The free tier is rate limited and still needs an API key. All three models support tool
calling (at the level of the renderer code; nothing was actually generated).

### C6. `recipes/rl_basic.py`

- The default model is `Qwen/Qwen3.5-9B-Base` (T:recipes/rl_basic.py:L11), **retired on
  2026-12-14** (external: the model-deprecations page of tinker-docs), so it must be
  overridden with `model_name=`.
- Defaults `batch_size=128, group_size=16, max_tokens=256`
  (T:recipes/rl_basic.py:L14-L34): about 2048 trajectories per step, a cost of the order
  of 1 USD (INFERRED).
- Python ≥ 3.11 (T:./pyproject.toml:L10); needs the extra `math-rl`
  (T:./pyproject.toml:L59-L63).
- Environment variables: `TINKER_API_KEY` is required (T:./README.md:L22-L31);
  `WANDB_API_KEY` only when wandb is on.
- Install (outside refs): `uv pip install 'tinker-cookbook[math-rl]'`.
- Command (not run): `python -m tinker_cookbook.recipes.rl_basic model_name=Qwen/Qwen3.5-4B max_steps=1 save_every=0`
- Whether nested overrides such as `dataset_builder.batch_size=...` take effect: UNCLEAR.
  To shrink the run, use the flat parameters of `recipes/math_rl/train.py`
  (T:recipes/math_rl/train.py:L20-L80).

## Spike results

### D1. dbt + DuckDB: passed

One command (it deletes `.venv` and the database and rebuilds every time):

```bash
make -C ~/Developer/coding/elt-bench-rl/spikes/dbt_duckdb spike
```

Contents: 2 seed CSVs, model A `customer_orders`, model B `region_revenue` (`ref` of A),
4 schema tests plus 1 singular test comparing against expected values row by row.

Versions: Python 3.12.12, dbt-core 1.12.8, dbt-duckdb 1.11.1, duckdb 2.0.1. Dependencies
are locked in `spikes/dbt_duckdb/requirements.txt`.
Result: seed 2/2, run 2/2, test 5/5, all PASS.

| step | cold cache | warm cache |
|---|---|---|
| install | 3.31s | 4.53s |
| seed (includes dbt's first start) | 3.94s | 4.38s |
| run | 2.19s | 2.19s |
| test | 2.05s | 2.01s |

"Cold cache" means an empty uv package cache; the difference between the two runs is
within network and disk noise (INFERRED). A later rebuild while Airbyte was running also
passed everything, but seed / run / test took 7.9 / 4.9 / 4.9 seconds (about twice as
slow, presumably from CPU contention, INFERRED). The whole run takes between ten and thirty
seconds, which suits a credential-free integration test.

### D2. Airbyte (abctl): installed successfully

Prerequisite check (from the official quickstart: 4+ CPUs and at least 8 GB of memory
suggested; `--low-resource-mode` is only needed below 4 CPUs; the document gives no disk
requirement. External:
docs.airbyte.com/platform/using-airbyte/getting-started/oss-quickstart): Docker running,
about 43 GiB of free disk (≥ 30 GB), OrbStack with 10 CPUs / 8 GiB. The conditions were
met and **low-resource mode was not used**. Port 8000 was free beforehand.

Commands run (`DO_NOT_TRACK=1` turns telemetry off):

```bash
brew install airbytehq/tap/abctl
```

```bash
abctl local install --no-browser
```

| item | measured |
|---|---|
| abctl | 0.30.4 (brew also installs go 1.27.5) |
| Airbyte | Helm chart 2.6.0 / app 2.6.0 (the latest by default), ingress-nginx chart 4.15.1 |
| duration of `abctl local install` | 548 seconds (9 min 8 s), exit code 0; no runtime-related error on OrbStack |
| memory | the control plane container used about 2.8 GiB during the install and 3.7–3.8 GiB idle afterwards (limit 7.816 GiB) |
| disk | free space 42.1 → 27.9 GiB (about -14 GiB); Docker images +8.8 GB, volumes +5.5 GB |
| restarts during start-up | workload-launcher twice, worker once, all Running afterwards (presumably dependencies not ready yet, INFERRED) |

API checks:

| request | result |
|---|---|
| `GET http://localhost:8000/` | 200 (UI HTML) |
| `GET /api/v1/health` | 200, `{"available":true}` |
| `GET /api/public/v1/health` | 200 |
| `GET /api/public/v1/destinations` (no authentication) | 401, as expected |

Destination connectors (a read-only query of the local instance's `actor_definition`
table; nothing was configured and no account used; 54 destinations and 597 sources):

| connector | version | support level |
|---|---|---|
| Snowflake `airbyte/destination-snowflake` | 5.2.7 | certified |
| Postgres `airbyte/destination-postgres` | 3.0.27 | certified |
| DuckDB `airbyte/destination-duckdb` | 0.6.1 | community |
| Redshift `airbyte/destination-redshift` | 4.0.17 | certified |
| Databricks `airbyte/destination-databricks` | 4.0.9 | certified |

"Available" only means listed in the connector catalog: no image was pulled and no sync
was run.

**Version gap with ELT-Bench**: the repository requires 1.5.1 (E:REPRODUCE.md:L21) and
2.6.0 was installed. The official Helm index has chart 1.5.1 with appVersion 1.5.1
(external: airbytehq.github.io/helm-charts/index.yaml). Whether
`abctl local install --chart-version 1.5.1` works: UNCLEAR, not tried. The behavior on
1.5.1 of the connector versions pinned by ELT-Bench was not verified either.

State at the end of Phase 0: Airbyte was **still running**, bound to `0.0.0.0:8000`
(reachable from the local network, login required).

Pause it (data is kept):

```bash
docker stop airbyte-abctl-control-plane
```

Remove it completely (including data, cannot be undone):

```bash
abctl local uninstall --persisted
```

## Open questions (at the end of Phase 0)

1. **Which warehouse for credentialed rollouts?** The official evaluator supports only
   Snowflake / Databricks / Redshift (E:evaluation/db_connectors.py:L7,
   E:evaluation/eva.py:L26-L27). Suggested: Snowflake (the most complete documentation in
   the repository). The project owner has to open the account.
2. **Which version is scored against?** The default branch `elt_bench++`, or the unmerged
   ELT-Bench-Verified (PR #18)? Suggested: the default branch.
3. **Tinker API key and budget.** Suggested: approve a small cap first (for example 20 USD).
4. **Is a custom loader instead of Airbyte acceptable in the credential-free integration
   test?** This is the key assumption of R3.
5. **Airbyte version**: replace the installed version with 1.5.1 before credentialed
   rollouts?
6. **Resources**: raise OrbStack memory from 8 GiB to 10–12 GiB?

## Recommendations

**R1. Env architecture: a custom `EnvGroupBuilder` + `build_agent_tool_env`, not the
Harbor format.**
Reason: we need one shared Airbyte, isolation per rollout and local testing without
credentials, while harbor_rl by default uses a single Dockerfile on Modal or a relay that
needs a public network (T:recipes/harbor_rl/harbor_env.py:L44-L60). Grade in
`compute_group_rewards`, so that trajectories ending in a parse error or running too long
are also graded on the final warehouse state (T:rl/types.py:L429-L454).

**R2. Sandbox backend: write a local Docker implementation of `SandboxInterface` (one
container per rollout, on OrbStack).**
Reason: the existing backends are only Modal in the cloud and SandboxFusion, which does
not fit the interface (T:sandbox/__init__.py:L19-L21). The container does not mount
`docker.sock`; the grader and the GT stay outside the container.

**R3. Use DuckDB as the local warehouse and a small Python loader, not Airbyte, for local
EL.**
Reason: D1 shows it runs in seconds and that one file per rollout is enough isolation,
while Airbyte takes several GiB of memory and more than ten GB of disk (see D2). The
loader and Airbyte sit behind the same EL interface, with a Postgres adapter as the next
extension.

**R4. Use the official task `trains` for the credentialed rollout.**
Reason: 83 rows and 1 model, only the 122 MB `data_api.zip` to download and no database
loading step; `app_store` has the simplest structure but needs the 4.27 GB `data_db.zip`.
The cost: it depends on a custom connector and a Google Drive link; the fallback is
`european_football_1`.

**R5. First RL step with `Qwen/Qwen4-35B-A3B` (renderer `qwen4_high_reasoning`) and small
groups.**
Reason: equal rewards within a group give no gradient, and multi-turn tool use needs a
capable enough model to produce both high and low rewards (the capability comparison is
INFERRED); its training price is even below that of the 4B model. `Qwen/Qwen3.5-4B` can be
used for smoke debugging.

**R6. Three main risks and their answers**

| risk | answer |
|---|---|
| 1. The official grader cannot be used directly as a reward (row counts only, caching, false positives and negatives, can be gamed) | write our own grader wrapper: reuse `check_corretness`, one folder per rollout, content hash in stage 1, infrastructure errors recorded separately and not scored 0 |
| 2. Equal rewards in a group give zero gradient, making criterion (3) an empty exercise | partial credit (per table and per matching column); monitor `by_group/frac_mixed` (T:rl/metric_util.py:L39-L59); first check on toy tasks that rewards vary |
| 3. Airbyte and resources: abctl installs a different version than the required 1.5.1 by default, and memory and disk are tight | pin the chart version on the credentialed path; load only the selected tasks; local tests do not depend on Airbyte at all |
