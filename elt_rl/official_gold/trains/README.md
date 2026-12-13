# Gold solution for the official task `trains` (hand-written)

**This is a hand-written reference solution for one benchmark task, used only to test the
environment. Exclude `trains` from any held-out evaluation of models trained with this
repository.**

Written from `data_model.yaml`, `schemas/*.csv` and `config.yaml` only; no ground-truth
values were read or copied. Host-only: never copied into a sandbox except by the
scripted gold policy, and never part of any task bundle.

* `terraform/*.tf.tmpl`: what a model would write into `/workspace/elt/` (official way:
  provider `airbytehq/airbyte` 0.6.5, E:setup/main.tf). `{{KEY}}` placeholders are filled
  from the rollout's `config.yaml` by `elt_rl.official.gold.render_terraform`.
  `destination_snowflake.tf.tmpl` is the real destination; `destination_postgres.tf.tmpl`
  exists only for the credential-free validation on a local Postgres.
* `dbt/`: the dbt project (`profile: elt`), raw tables read with `source('raw', ...)`
  from the target schema (official layout: raw and model tables in one schema).

Interpretation choices (see docs/design_notes.md, Phase 4A, A6):

| column | rule |
|---|---|
| `run_east_and_has_less_than_4_cars` | `direction = 'east'` and fewer than 4 cars (a train without cars has 0) |
| `has_more_than_2_long_cars` | more than 2 cars with `len = 'long'` |
| `has_double_sided_cars_in_3rd_position` | a car with `position = 3` and `sides = 'double'` |
| `has_rectangular_shaped_head_cars` | the head car (`position = 1`) has `shape = 'rectangle'` |
| `number_of_open_roof_car` | cars with `roof = 'none'` (no roof = open), 0 if none |

Results: through Airbyte into a local Postgres (Phase 4A) and into Snowflake (Phase 4B,
`validate --destination snowflake` and the scripted gold rollout through the full env)
the solution scores 1.0; ELT-Bench's own evaluator passes stage 1 and stage 2 on the
Snowflake result. Evidence: `docs/examples/official_trains_rollout/`. Use: environment
testing only (scripted gold policy), never training data or prompts; see
docs/design_notes.md, "Ground-truth hygiene".
