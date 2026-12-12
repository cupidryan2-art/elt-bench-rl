# Local loader (extract-load backend)

This environment has no Airbyte. Sources listed under `flat_files` in
`config.yaml` are loaded into the warehouse by a local loader.

1. Write an EL config file at `/workspace/elt/el_config.yaml`:

   ```yaml
   streams:
     - source: <table name from config.yaml flat_files[].table>
       destination_table: <optional, defaults to the source name>
       sync_mode: overwrite   # overwrite | append
   ```

2. Call the `run_sync` tool. Each stream is loaded into the raw schema
   (`raw` in DuckDB, see `config.yaml`).

Sync modes:

* `overwrite` replaces the destination table with the current source contents.
* `append` adds the source rows to the destination table on every sync. Running
  an append sync twice loads every row twice.

The source files themselves are not readable from the sandbox; only the loader
can read them. `schemas/<table>.csv` describes their columns.
