# Training efficiency (Step 5)

Where the time of a rollout goes, what was made faster, and what was left alone. All
times are wall clock on one laptop (10 cores, 16 GB, OrbStack VM of 8 GiB). Model
generation time is **not** in any number here: rollouts were driven by scripted policies,
and no live Tinker call was made.

## Where the time goes

**Official task `trains`, Snowflake + Airbyte** (Phase 4B gold rollout,
[gold_rollout.json](examples/official_trains_rollout/gold_rollout.json)): 289.7 s.

| stage | episode (s) | replay (s) |
|---|---|---|
| namespace + sandbox + egress proxy | 6.8 | 1.1 |
| `terraform apply` | 18.8 | 13.0 |
| **Airbyte sync jobs** | **118.7** | **96.8** |
| `dbt run` | 11.0 | 5.7 |
| grade | 3.5 (live) | 3.5 |
| `sql_query`, submit, cleanup, other | 3.0 | 1.5 |
| official evaluator (not part of training) | 5.9 | |

The two syncs are 215.5 s of 289.7 s (74%). Grading as a whole is 125 s, almost all of
it the replay.

**Local toy tasks, DuckDB** (`uv run python scripts/time_grading.py`, means of 3 runs):

| task | grade: live only | + replay | + hidden replay | with EL cache | replay's `dbt run` | replay's load |
|---|---|---|---|---|---|---|
| bookstore | 0.10 s | 2.62 s | 4.57 s | 4.64 s | 3.46 s | 0.026 s |
| support_tickets | 0.10 s | 2.75 s | 3.65 s | 3.49 s | 2.79 s | 0.026 s |
| warmup | 0.04 s | 2.37 s | 3.40 s | 3.89 s | 2.68 s | 0.020 s |
| weather_stations | 0.07 s | 2.55 s | 3.10 s | 3.13 s | 2.42 s | 0.019 s |

Raw output: [time_grading.jsonl](examples/efficiency/time_grading.jsonl). Differences of up
to about a second between columns are noise from starting containers and dbt; the cache
column is not reliably different from the one before it.

The replay is container start plus `dbt run`; the load is about 20 ms.

## Bottlenecks

1. **Airbyte job start-up.** A job takes 50 to 90 s for 63 or 20 rows, and one rollout
   runs four (two connections, synced in the episode and again in the replay).
2. **Grading repeats the pipeline.** The replay is what makes the reward hard to fake, and
   it costs about as much as the episode itself in scripted runs.
3. **`dbt run` in a fresh container** (local mode): most of the 2 to 4 s of grading.
4. **Memory** bounds how many rollouts run at once (below).

## Options, ranked by speedup against risk

"Risk" means: could it change a reward or open a way to cheat?

| # | option | expected gain | what could break | status |
|---|---|---|---|---|
| 1 | Skip the replays when the live grade is 0 | the whole replay of a failed rollout: up to 125 s on `trains`, 0.6 s or more on toy tasks. How often training rollouts grade 0 is not known | nothing in the reward: credits are AND-ed, so a replay only removes credit. Such trajectories have no replay metrics | **implemented**, on by default |
| 2 | Run the connections of one sync concurrently | measured with #3: 3 to 39 s per sync, mean 20% | the same jobs run, at the same time; more memory inside Airbyte; on failure a job could keep running (we cancel them) | **implemented**, `airbyte_job_concurrency = 2` |
| 3 | Poll Airbyte jobs every 1 s instead of 3 s | about 1 s per job (estimate) | nothing; slightly more requests to the local API | **implemented** |
| 4 | Cache EL results for replays, keyed on config + source data | local: about 20 ms per replay. Airbyte: up to the replay's sync, ~97 s of ~122 s | a wrong key or a writable cache would give credit to a pipeline that does not work | **implemented for the local loader only**, off by default |
| 5 | Start the next rollouts while a group is still being graded | up to the grading share of a group's time (125 of 290 s on `trains`; smaller once model sampling is included) | more sandboxes and Airbyte jobs at once than the memory budget allows; needs a change around the cookbook's group `run` | not implemented |
| 6 | T-only curriculum: start from a cloned, pre-loaded raw zone | the episode's EL (138 of 290 s) and the replay's | it is a different task: the agent no longer does EL, the reward weights and prompt must change, and the raw zone must still come from a grader-run load and stay read-only | not implemented |
| 7 | Warm pool of unused sandboxes | container start: about 0.2 to 0.3 s local, 1 to 7 s credentialed | a container must never be reused; mounts and network policy are fixed per namespace at creation, so a pool needs a different isolation design | not implemented |
| 8 | Raise the concurrency limits | throughput, up to the memory bound | out-of-memory kills would look like agent failures or infrastructure errors | not changed (below) |

## What was implemented

### 1. No replay for a live grade of 0

[env.py](../elt_rl/env.py), `skip_replay_when_live_zero`. `grader.combine` keeps a credit
only if the live grade and every replay agree, and all weights are non-negative, so a
live reward of exactly 0 is the final grade whatever a replay would say. The metric
`replay/skipped_live_zero` records it.

Tests: `test_a_live_grade_of_zero_cannot_be_raised_by_a_replay`,
`test_skipping_replays_of_a_zero_grade_keeps_the_reward` (`empty`, `fake_raw`, `peek_gt`
with the flag on and off), `test_a_partial_grade_is_still_replayed`.

Measured on the toy tasks with the `empty` policy, grading takes 0.61 to 0.73 s with
the replays and 0.03 to 0.08 s without ([time_grading.jsonl](examples/efficiency/time_grading.jsonl)).
`empty` is the cheapest case (it has no dbt project to run). The larger case is on
record: in Phase 4B the `duplicate_sync` rollout on `trains` had a live grade of 0 and
still spent 125.4 s replaying
([negative_duplicate_sync.json](examples/official_trains_rollout/negative_duplicate_sync.json)).

### 2 and 3. Airbyte: concurrent connections, 1 s polling

[airbyte.py](../elt_rl/el_backends/airbyte.py) starts up to `job_concurrency` jobs, then
waits for them. Each call still runs exactly one new sync per connection, and a
connection listed twice is still synced twice, one after the other. A call that raises
cancels the jobs it started.

Measured credential-free through the real Airbyte into the local Postgres
(`scripts/validate_official_trains.py`, gold Terraform for `trains`, alternating
`--job-concurrency 1 --poll 3` and `--job-concurrency 2 --poll 1`):

| pair | before: sync (s) | after: sync (s) | difference |
|---|---|---|---|
| 1 (cold) | 116.4 | 77.5 | −38.9 |
| 2 | 91.2 | 75.4 | −15.8 |
| 3 | 75.9 | 72.8 | −3.1 |
| mean | 94.5 | 75.2 | −19.3 (−20%) |

All six runs: reward 1.0 and no Airbyte resource left.

**The gain is real but modest, and far from halving.** Airbyte's job records show the two
jobs starting in the same second, but each runs longer when they share the 8 GiB VM
(40 to 58 s alone in pairs 2 and 3, 72 to 75 s for the slower of two together). The
sequential runs also sped up from pair to pair (116 → 91 → 76 s), so warm-up explains
part of the first difference. Treat it as a few seconds to tens of seconds per sync. A
machine with more memory might gain more; that was not measured. The 1 s polling is
included in "after" and was not measured on its own.

**On Snowflake**, one gold rollout with the new code against the recorded Phase 4B one
([after](examples/efficiency/trains_gold_after.json),
[before](examples/official_trains_rollout/gold_rollout.json)), one run each:

| stage (s) | before | after |
|---|---|---|
| `run_sync` in the episode | 118.7 | 79.6 |
| replay: sync | 96.8 | 70.0 |
| replay: whole | 121.6 | 91.6 |
| `terraform apply` in the episode (unchanged code) | 18.8 | 13.5 |
| `dbt run` in the episode (unchanged code) | 11.0 | 5.8 |
| rollout, without the official evaluator | 283.8 | 202.2 |

Reward 1.0 (live and replay), both raw tables match their fingerprints, nothing left
behind. **Do not read the 29% as the effect of the change**: stages whose code did not
change were faster too, so the second session was faster overall, and there is one run on
each side. The interleaved Postgres runs above are the better estimate.

### 4. EL cache for replays

[el_cache.py](../elt_rl/el_cache.py), `ELTEnvConfig(el_cache=True)`. Why a hit cannot
change a grade:

* only the grader's own replay sync stores entries, from a fresh, empty raw zone; the
  agent's `run_sync` neither reads nor writes the cache;
* the key is the SHA-256 of the validated streams (source, destination table, sync mode),
  every source file's bytes, name and format, and the loader and DuckDB versions;
* the cache is a private host folder that no sandbox mounts, its index is in memory, an
  entry's file is re-hashed before use, and entries last one process;
* the grader still compares the restored tables with fingerprints computed from the
  source files.

Tests ([test_el_cache.py](../tests/test_el_cache.py),
[test_efficiency_env.py](../tests/integration/test_efficiency_env.py)): a different
config never hits (each kind of difference in turn, and every config over two sources);
other source data never hits (the hidden variant, one changed byte); a hit equals a
fresh load; planted or altered files are not used; rewards with and without the cache are
equal for `gold`, `duplicate_sync`, `manual_model`, `hardcode` and `fake_raw`.

**It is off by default because it saves almost nothing here**: the toy sync takes about
20 ms. On a generated 1-million-row CSV a load took 0.21 s and a hit 0.03 s, still small
next to `dbt run`.

**Why not for Airbyte and Snowflake**, where it would matter:

* *The cache would be writable by the agent.* A zero-copy `CLONE` source would be a
  database owned by the service role, whose key the sandbox holds
  ([reward_hacking.md](reward_hacking.md) row 17). An agent could plant a correct result
  under the key of a broken config.
* *The config is Terraform, which cannot be keyed by its text*: the result depends on
  files it reads and values computed at apply time. A key would have to come from the
  resources Airbyte actually created, and its API masks secrets, so two configs with
  different passwords would look the same.

It becomes worth doing after the key leaves the sandbox
([design_notes.md](design_notes.md), B8): the cache database owned by a role no sandbox
has, and the key taken from the applied Terraform state.

## Concurrency and memory

Defaults: 2 groups of 4 at once, 4 replays at once, sandbox limit 512 MiB, measured peak
about 250 MiB ([design_notes.md](design_notes.md), D3). With Airbyte stopped, 12
sandboxes fit even at the limit. With Airbyte running (about 3.8 GiB) only 7 fit at the
limit, so on an 8 GiB VM use `group_size` 4, `max_concurrent_groups=1` and
`max_concurrent_replays=2`. Credentialed live runs so far ran one rollout at a time, which
the shared Snowflake key also calls for.

`airbyte_job_concurrency=2` is per sync call: N rollouts syncing together ask Airbyte for
up to 2N jobs. Set it to 1 on a machine that cannot hold them. This was measured with one
rollout only.
