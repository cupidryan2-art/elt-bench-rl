# ELT-Bench as a Tinker RL environment: design

## 1. Summary

This repository turns [ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench) tasks into a
reinforcement-learning-from-verifiable-rewards (RLVR) environment for
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook). An agent gets
a sandbox, loads source tables into a warehouse, builds the requested data models with dbt,
and is scored by executing checks against the warehouse.

| grading criterion | status | one-line result | evidence |
|---|---|---|---|
| 1. credential-free local integration test | done | `make integration`: real sandboxes, dbt and grader on 4 toy tasks, including cheating policies | [reward_hacking.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/reward_hacking.md), [tests/integration/](https://github.com/cupidryan2-art/elt-bench-rl/tree/main/tests/integration) |
| 2. credentialed rollout on an official task | done with a scripted policy; no model rollout | `trains` on Snowflake through Airbyte: reward 1.0, ELT-Bench's own evaluator passes stage 1 and 2 | [official_trains_rollout/](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/examples/official_trains_rollout/README.md) |
| 3. one Tinker RL step | implemented; **verified offline only** | one `forward_backward` + `optim_step` against a fake Tinker service; no live call succeeded | [offline_rl_step/](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/examples/offline_rl_step/README.md), [rl_run.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/rl_run.md) |

Criterion 3 was not run live because the Tinker free tier needs a positive prepaid balance
(minimum top-up $10). Graders can run it with their own key: `make rl-step`.

## 2. The ELT task and the environment (Step 1)

**Task.** An ELT-Bench task is a folder: source descriptions (`config.yaml`, `schemas/`),
the data models to build (`data_model.yaml`, in words) and documentation. Ground truth
stays on the host.

| component | role | local mode | credentialed mode |
|---|---|---|---|
| sandbox | where the agent works, one Docker container per rollout | no network | egress through an allowlisting proxy only |
| extract-load | moves sources into the raw schema | small local loader, `el_config.yaml` | Airbyte 1.5.1 through the agent's Terraform |
| warehouse | raw and model tables | DuckDB, one set of files per rollout | Snowflake, one database per rollout |
| transform | builds the models | dbt-duckdb | dbt-snowflake |

**Prompt.** The system prompt states the two goals (load every source exactly once; build
every model with dbt), lists the files and tools, and states the rules of grading: the
pipeline is re-run from `elt/`, possibly on different data, and only dbt-built tables
count. It never mentions reference answers ([prompts.py](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/elt_rl/prompts.py)).

**Tools** ([tools.py](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/elt_rl/tools.py)):

| tool | what it does |
|---|---|
| `bash`, `read_file`, `write_file` | act inside the sandbox |
| `run_sync` | the host runs the configured extract-load into this rollout's raw schema |
| `sql_query` | one read-only query on this rollout's tables (checked, row-limited) |
| `submit` | ends the episode and freezes the sandbox |

**Terminal conditions.** `submit`; a reply without a tool call; the turn or tool-call
limit (40 and 60 by default, 20 turns in the RL step); repeated parse errors; context
overflow; rollout timeout. Every trajectory is graded, however it ended.

**State, and why the environment is stateful.** State is the sandbox filesystem, the raw
and model tables, and in credentialed mode the Airbyte resources. Actions change it and
later actions depend on it: a second `run_sync` in append mode doubles the rows, `dbt run`
needs the loaded tables, and the reward reads the final state.

**Isolation per rollout.** Own container (read-only root, no capabilities, 1 CPU, 512 MiB,
256 processes, size-limited tmpfs), own warehouse namespace, and in credentialed mode its
own Airbyte name prefix, enforced by the proxy. Cleanup runs after success, error and
cancellation; tests check that nothing is left.

## 3. Reward (Step 2)

**A correct pipeline** (a) loads every source table with exactly the source's content,
(b) builds every requested model with the right rows and columns, and (c) still does both
when only the submitted files are run again.

**Verification by execution** ([grader.py](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/elt_rl/grader.py)):

1. *live*: grade the frozen final state;
2. *replay*: in a fresh namespace and sandbox, run only the submitted EL config and dbt
   project, and grade that; a model counts only if dbt's run results show dbt built it;
3. *hidden replay* (toy tasks): the same on perturbed source data, against the gold
   solution run on that data.

A table, model or column is credited only if all the grades that ran agree.

```
reward = 0.3 * EL + 0.6 * T_model + 0.1 * T_col      (minus 0.1 without submit)
EL      = fraction of source tables with the right row count and content fingerprint
T_model = fraction of models fully correct
T_col   = fraction of ground-truth columns correct
```

**Why outcome-based with partial credit.** Any pipeline that produces the right tables is
a right answer, so we check tables, not steps. The advantage is reward minus group mean:
if a group all scores 0, there is no gradient. Partial credit ranks "loaded the data"
above "did nothing"; most weight stays on complete models.

**Termination rewards.** An episode that ends without `submit` gets its grade minus 0.1:
a correct unsubmitted pipeline scores 0.9, half a pipeline much less. We do not use
`zero_reward_on_limit`, which the cookbook applies by default to Inkling models: clamping
every limit-stopped trajectory to 0 would erase the ordering that a weak model's groups
need. The builder returns its own termination policy and `train.py` asserts it is in use.

**Stricter than the official grader, on purpose.** ELT-Bench accepts numbers within 1%
(ground truth `66.61`, output `66.7` passes there and fails here), lowercases strings and
counts only rows in stage 1. Our scripted `wrong_model` policy multiplies one column by
1.01 and still passes an official-style check on 2 of 3 toy tasks. We compare with
relative 1e-4 and keep the official-style score as a metric only
([design_notes.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/design_notes.md), "Why our grader is stricter").

## 4. Architecture (Step 3)

```
                      host (trusted)                        sandbox (untrusted, one per rollout)
 tasks/loader ─► TaskBundle ── allowlisted files ──────────► /workspace
 env.py  ELTEnvGroupBuilder ─► ELTRollout ──┬─ tools.py ───► bash / read / write
                                            ├─ el_backends/  local_loader | airbyte
                                            ├─ destinations/ duckdb | snowflake | postgres (tests)
                                            ├─ sandbox/      LocalDockerSandbox + egress proxy
                                            └─ grader.py     live + replay + hidden_data.py
 train.py ─► tinker-cookbook rl.train.main ─► Tinker (or fake_tinker.py offline)
```

**Adding a warehouse or EL tool.** Env, tools and grader talk only to two interfaces.
A warehouse is one `DestinationAdapter` subclass (namespaces, inspection, guarded SQL, dbt
profile, egress hosts, Airbyte destination); an EL tool is one `ExtractLoadBackend`
subclass. DuckDB and Snowflake are used by the env; a Postgres adapter exists for testing
Airbyte without credentials. Method table: [README](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/README.md#how-to-add-a-new-warehouse).

**Sandbox and egress.** Local mode has no network interface. In credentialed mode the
sandbox sits alone on an internal Docker network whose only peer is a proxy. The proxy
allows HTTPS to listed Snowflake hosts, checks the TLS server name, and lets Airbyte
requests through only for this rollout's resources and allowed source URLs. `huggingface.co`,
where the ground truth is public, is on a denylist.

**Cookbook integration.** `build_agent_tool_env` for the token-level env; our
`EnvGroupBuilder` adds grading in `compute_group_rewards` (the only hook that runs for
every trajectory), the termination policy and a rollout strategy; `train.py` runs the
cookbook's own training loop with a cost guard, a stop on HTTP 402, health metrics and
transcripts.

**Testing.**

| layer | what | needs |
|---|---|---|
| `make test` | units: grader rules, SQL guard, proxy rules, cache, Airbyte client (fake) | nothing |
| `make integration` | scripted policies, honest and adversarial, through real sandboxes | Docker |
| `make rl-offline` | one full RL step against a fake Tinker | Docker |
| `make airbyte-test`, `make snowflake-test` | live EL and egress | Airbyte; Snowflake |
| official evaluator | ELT-Bench's unchanged `eva_stage1.py` / `eva_stage2.py` on our rollout | Snowflake |

## 5. Reward hacking (Step 4)

Each loophole has a defense and, where stated, an adversarial scripted policy with a
reward bound. Full table with test names: [reward_hacking.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/reward_hacking.md).

| loophole | defense | evidence (toy tasks) |
|---|---|---|
| fill raw tables with fake rows | raw zone read-only for the agent; content fingerprint, not only counts | `fake_raw` 0.0 |
| load a source twice | duplicates change the fingerprint | `duplicate_sync` EL = 0 (also on Snowflake: 0.0) |
| build tables by hand, without dbt | replay; only dbt-built models count | `manual_model` 0.3 |
| hardcode the answers | hidden-data replay | `hardcode` 0.30 to 0.32 |
| change tables after submit | freeze at submit, grade a snapshot | `background_mutator` cannot change its grade |
| read or download ground truth | never in the sandbox; no network or allowlist; SQL guard | `peek_gt` 0.0 |
| exploit loose comparison | strict rules | `wrong_model` fails that model |
| run out the clock | every trajectory graded, minus 0.1 | correct but no `submit`: 0.9 |
| resource abuse | limits on processes, memory, disk, time | `fork_bomb`, `disk_fill` 0.0, contained |

**Residual risks (open).**

1. **Shared Snowflake key.** In credentialed mode the sandbox holds the service user's key
   and all rollouts share one role, so an agent could read or drop another rollout's
   database. The better design keeps the key on the host: a host-side `run_dbt` tool,
   the key injected into the Airbyte destination by the host, and per-rollout roles
   ([design_notes.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/design_notes.md), B8). Designed, not implemented. Until then, run
   credentialed rollouts one at a time.
2. **No hidden-data replay on official tasks**: they have no gold solution. Hardcoding
   there is only limited by the replay, which would not catch it.
3. **`PUBLIC` grants on the trial account** (Cortex functions, a learning role) are usable
   with the sandbox key. We did not change the account; the revoke statements are in the
   same document.
4. **The S3 result-stage tunnel** cannot be inspected inside TLS: a client could read a
   *public* object of another bucket in the same region.

## 6. Training efficiency (Step 5)

**Where time goes.** A gold rollout on `trains` took 289.7 s, of which the two Airbyte
syncs (episode and replay) were 215.5 s. Grading was 125 s, nearly all of it the replay.
On toy tasks a replay is mostly 2 to 4 s of `dbt run`; the load is about
20 ms. Model sampling time is not included: no live model was run.

**Implemented** (none changes a reward; each is tested):

| change | measured |
|---|---|
| skip the replays when the live grade is 0 (credits are AND-ed, so they cannot raise it) | toy `empty`: 0.6–0.7 s to 0.03–0.08 s; a recorded zero-grade `trains` rollout spent 125 s replaying |
| run the two connections of a sync concurrently, poll jobs every 1 s | Airbyte to local Postgres, 3 alternating pairs: mean sync 94.5 to 75.2 s (−20%; per pair −39, −16, −3 s) |
| replay-only EL cache (local loader, off by default) | saves about 20 ms per toy replay; 0.21 to 0.03 s on a 1-million-row source |

One Snowflake run after the change took 202 s against 284 s before (both without the
official evaluator), with the replay sync at 70 s against 97 s. It is one run on each
side and unchanged stages were also faster, so it is not all due to the change.

**Not implemented**, with reasons in [efficiency.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/efficiency.md): starting the next
rollouts while a group is graded (memory), a T-only curriculum on a pre-loaded raw zone
(a different task), a warm sandbox pool (needs another isolation design), and a
Snowflake `CLONE` cache (the agent holds the key that could write it).

## 7. Limitations and next steps

* **No live Tinker run.** Model availability, the real model's tool-call output, request
  acceptance, throughput and real reward variance are unverified
  ([rl_run.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/rl_run.md), "What is verified, and what is not"). Nothing here shows that a
  model learns.
* **One official task**, run with a scripted policy. Other tasks use source types
  (Postgres, MongoDB, S3) that are not wired up.
* **Toy tasks are small** and synthetic.
* **Ground-truth hygiene disclosure.** In Phase 4A a `head -3` on the downloaded `trains`
  ground truth printed its header and two rows to a terminal. The gold solution was written
  from `data_model.yaml` alone and is used only to test the environment
  ([design_notes.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/design_notes.md), "Ground-truth hygiene").

Next, in order: (1) run `make rl-step` live; (2) move the Snowflake key off the sandbox
(B8), which also allows a warehouse-side EL cache; (3) a model rollout on `trains`;
(4) more official tasks; (5) a gold solution per official task so hidden replay can run.

## 8. Reproduction

Needs Docker, [uv](https://docs.astral.sh/uv/) and `make`. Run `uv sync` once.

**Criterion 1** (no credentials):

```bash
make integration
```

**Criterion 2** (your Snowflake account; setup steps in the
[README](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/README.md#reproducing-criterion-2-a-credentialed-rollout-on-trains)): install
Airbyte 1.5.1, `make snowflake-keygen`, run the generated SQL, set `account:` in
`config/snowflake.yaml`, then:

```bash
make official-rollout
```

The warehouse may be a classic X-SMALL or an adaptive warehouse.

**Criterion 3**, offline:

```bash
make rl-offline
```

**Criterion 3**, live (`TINKER_API_KEY` in `.env`, positive prepaid balance):

```bash
make rl-step
```

## Tooling

Implementation was assisted by Claude Code (an AI coding assistant); design decisions,
reviews and verification are documented in the repo
([design_notes.md](https://github.com/cupidryan2-art/elt-bench-rl/blob/main/docs/design_notes.md)).
