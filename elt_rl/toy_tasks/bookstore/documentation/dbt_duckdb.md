# Warehouse: DuckDB + dbt

* Warehouse file: `/warehouse/warehouse.duckdb` (yours alone for this task).
* Raw tables loaded by `run_sync` live in schema `raw`.
* Data models must be created as tables or views in schema `analytics`,
  named exactly as in `data_model.yaml`.
* `dbt-duckdb` and the `duckdb` CLI are installed. A dbt profile named `elt`
  is preconfigured in `/workspace/.dbt/profiles.yml` (target schema
  `analytics`). Create your dbt project (for example in `/workspace/elt/dbt`)
  with `profile: elt` in `dbt_project.yml`, then run `dbt run` from the
  project folder.
* Do not set a custom `schema` on models: dbt would then write to
  `analytics_<schema>` instead of `analytics`.
* There is no network access.
