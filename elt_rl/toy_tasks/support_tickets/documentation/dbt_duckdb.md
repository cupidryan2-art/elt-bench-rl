# Warehouse: DuckDB + dbt

* Raw zone: `/warehouse/raw/raw.duckdb`. Only `run_sync` writes it; it is
  read-only for you. Refer to raw tables as `raw.<table>`.
* Your models database: `/warehouse/warehouse.duckdb` (yours alone for this
  task). Data models must be created as tables or views in schema
  `analytics`, named exactly as in `data_model.yaml`.
* `dbt-duckdb` and the `duckdb` CLI are installed. A dbt profile named `elt`
  is preconfigured in `/workspace/.dbt/profiles.yml`: target schema
  `analytics`, with the raw database attached read-only as `raw`, so a model
  can `select ... from raw.orders`. Create your dbt project under
  `/workspace/elt/` (for example `/workspace/elt/dbt`) with `profile: elt` in
  `dbt_project.yml`, then run `dbt run` from the project folder.
* Do not set a custom `schema` on models: dbt would then write to
  `analytics_<schema>` instead of `analytics`.
* To look at data, use the `sql_query` tool, or the CLI
  (`duckdb /warehouse/warehouse.duckdb`); in the CLI, first run
  `ATTACH '/warehouse/raw/raw.duckdb' AS raw (READ_ONLY);` to see raw tables.
  Close the CLI before `dbt run` (DuckDB allows one writer).
* Grading re-runs your pipeline from scratch: `run_sync` with
  `/workspace/elt/el_config.yaml`, then `dbt run` in your dbt project. Only
  tables built by your dbt models count.
* There is no network access.
