# Measurements behind docs/efficiency.md (2026-12-13)

| file | what |
|---|---|
| [airbyte_postgres_ab.json](airbyte_postgres_ab.json) | six alternating runs of the gold `trains` pipeline through Airbyte into the local Postgres, sequential 3 s polling ("before") vs concurrent 1 s polling ("after") |
| [trains_gold_after.json](trains_gold_after.json) | one gold rollout on Snowflake with the new code; compare with [the Phase 4B run](../official_trains_rollout/gold_rollout.json). Ids and the account are placeholders |
| [time_grading.jsonl](time_grading.jsonl) | `uv run python scripts/time_grading.py` on the toy tasks, Airbyte stopped |

No ground-truth value and no secret is in these files.
