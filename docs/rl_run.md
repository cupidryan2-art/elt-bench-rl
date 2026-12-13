# Phase 3: Tinker hookup and the first RL step

Status (2026-12-13): **the RL step is implemented and verified offline against a fake
Tinker service; it has not run against the live service.** Our account returned HTTP 402
at the first preflight: the free tier needs a positive prepaid balance, and the minimum
top-up is $10. We decided not to top up, because graders run criterion (3) with their
own Tinker credentials. So the repo ships:

* `make rl-step`: one command for graders, which runs the live path (preflight → R1 →
  R2) on the free Inkling 2 Mini tier;
* `make rl-offline`: the same R2 code path against a fake Tinker, end to end, with no
  key and no network, plus a committed example of its output
  ([docs/examples/offline_rl_step/](examples/offline_rl_step/README.md)).

Live tokens used by this project: 0. Cost: $0.00.

## Reproducing criterion (3)

### Live, for graders: one command

Prerequisites: Docker running (OrbStack or Docker Desktop; we test with 8 GiB),
[uv](https://docs.astral.sh/uv/), `make`, `uv sync` done, and a Tinker key in `.env`:

```bash
echo 'TINKER_API_KEY=...' >> .env
```

```bash
make rl-step
```

This builds the sandbox image and runs `python -m elt_rl.train step`, which does:

1. **Preflight**: reads only `TINKER_API_KEY` from `.env` (never printed; `***` in logs),
   runs the budget guard, checks that the account is accessible, that the model id is
   in the service's `supported_models` and that the renderer is the recommended one.
2. **R1**: one episode of `warmup`, sampling only (no training). Output: `runs/step-<time>/r1/`.
3. **R2**: one RL step: 4 groups × 4 trajectories on `warmup`, `bookstore`,
   `support_tickets`, `weather_stations`, exactly one `forward_backward` + `optim_step`,
   then the final checkpoint save. Output: `runs/step-<time>/r2/`.

Each part does its own preflight and budget guard. If R1 fails, R2 does not start.

* **Expected cost: $0.00** on the free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`,
  all prices $0), provided the account has a positive prepaid balance. The guard's
  pessimistic bound for R2 is 15.7M prefill + 0.79M sampled + 0.79M trained tokens;
  every count is priced at $0. A paid model is refused unless `--allow-paid`, and even
  then the run aborts above `--max-usd` (2.0 by default).
* **Expected runtime: about 5–20 minutes** (an estimate). Offline, the same step takes
  about 30 s with instant scripted replies. Live, the time depends on free-tier
  sampling throughput and rate limits, which we could not measure.
* **On HTTP 402** the run stops at once (exit code 3, nothing retried) and prints:
  `Tinker free tier requires a positive prepaid balance; add credit in the console and rerun.`
  Other exit codes: 0 ok, 4 budget guard refused.

What the outputs look like: `runs/step-<time>/r2/` has the same files as the offline
example ([docs/examples/offline_rl_step/](examples/offline_rl_step/README.md)), without
`fake_tinker_calls.json`:

* `report.json`, where `steps[0]` is the step record. It holds the rewards, variance
  and advantages of each group, `n_nonzero_advantages`, `n_datums`, the
  importance-sampling surrogate loss, `optim_step_completed`, and the optimizer metrics.
  The file also has `checkpoint` (the `tinker://` paths), `usage` (token counts and
  USD), `termination_policy`, and a per-trajectory reward breakdown;
* `metrics.jsonl` (the cookbook's metrics, with our `health/*` keys) and `health.jsonl`;
* `checkpoints.jsonl`, `transcripts/*.jsonl`, `best_trajectory.md`, `worst_trajectory.md`.

Each run can also be started on its own:

```bash
uv run python -m elt_rl.train r1 --tasks warmup
```

```bash
uv run python -m elt_rl.train r2
```

### Offline, no key: `make rl-offline`

```bash
make rl-offline
```

This runs `pytest -m offline_rl` (with `TINKER_API_KEY` unset) in about 30 s. The test
runs `python -m elt_rl.train offline`, which is R2's code path with
`elt_rl/fake_tinker.py` in place of the Tinker service. Output goes to
`runs/offline_rl_test/`. To refresh the committed example from it:

```bash
make rl-offline-example
```

What is real in the offline run:

* the cookbook's `rl.train.main` and `do_sync_training`: rollouts, the GRPO advantages
  (reward − group mean), datum assembly, the train-step call sequence, and the
  checkpoint manager;
* our dataset, env, termination policy, Docker sandboxes, the grader, the replays on
  the submitted pipeline and on hidden perturbed data, health metrics, and transcripts;
* the `tml_v0` renderer and the Inkling tokenizer, which encode and parse every turn.

What is fake:

* **Sampling.** The fake returns scripted policies from `elt_rl/scripted.py`, in this
  mix for every group: `gold`, `el_only`, `empty`, `wrong_model`. Each reply is encoded
  into tokens with the real renderer, and its text starts with a
  `[[fake-tinker traj=N policy=P turn=K]]` marker, which is how the fake finds the next
  turn of the same conversation. Logprobs are a constant −0.1.
* **Training.** `forward_backward` checks and records every datum, and returns the
  sampling logprobs, so the importance ratio is 1. `optim_step` records the Adam
  parameters. No weights exist and none change.
* **Checkpoints.** `save_state` and `save_weights_for_sampler` return
  `tinker://fake-offline-run/...` paths.
* While the offline run is active, constructing a real Tinker client raises an error,
  so the run cannot reach the service even if a key is set.

`tests/test_offline_rl.py` asserts on that run:

* Every group went through our termination policy (`zero_reward_on_limit=False`) where
  the cookbook applies it, and nothing was clamped.
* Every trajectory went through `final_grade`, including the replay and the hidden
  replay.
* Every group has reward variance > 0.
* The advantages equal reward − group mean, and all 16 are non-zero.
* All 16 datums are well formed: input length = target tokens = logprobs = advantages,
  and each sampled token carries exactly its trajectory's advantage.
* `forward_backward` and `optim_step` were each called exactly once, with lr 1e-4 and a
  LoRA rank 32 client.
* The final checkpoint was saved (`save_state("final")`, `save_weights_for_sampler("final")`,
  and `checkpoints.jsonl`).
* The health metrics are in `metrics.jsonl` and `health.jsonl`.
* The transcripts and the best / worst markdown were written.
* The token counts match, the cost is $0, no sandbox is left behind, and no key appears
  in any output.

`tests/test_fake_tinker.py` unit-tests the fake itself: the marker round-trip through
the real renderer, the policy mix, truncation at `max_tokens`, the datum checks, and the
block on live clients.

### What is verified, and what is not

| item | status | how |
|---|---|---|
| Cookbook loop + our env + sandboxes + grader for one step (rewards, variance, advantages, datums, 1 × `forward_backward`, 1 × `optim_step`, checkpoint save) | **verified offline** | `make rl-offline`, against the fake |
| Termination policy is ours (`zero_reward_on_limit=False`) on the dataset the loop really runs, and applied to every group | **verified offline** | startup assertion + `training_hooks` + the fake's record of `_apply_zero_reward_on_limit` |
| `tml_v0` encode / parse of tool-call turns (the renderer and tokenizer run locally) | **verified offline** | every turn of the offline run; `test_fake_tinker.py` |
| Health metrics in the training log, transcripts, best / worst markdown | **verified offline** | the offline run's `metrics.jsonl`, `health.jsonl`, `transcripts/` |
| Budget guard, 402 → immediate stop + hint, `step` = R1 then R2 | **verified offline** | unit tests in `tests/test_phase3.py` |
| Model availability on the service (`supported_models`, served context, trainable flag) | **not verified live** | preflight code exists; our account got 402 before reaching it |
| Live renderer round-trip: what the real model emits, and whether `tml_v0` parses it into tool calls | **not verified live** | no live sample was taken (billing minimum) |
| Real `forward_backward` / `optim_step` / `save_state` on the service (request shapes accepted, LoRA client creation) | **not verified live** | same reason; the fake mirrors the SDK's signatures and return types |
| Throughput, rate limits, wall time on the free tier | **not verified live** | same reason |
| The rewards a real model gets (whether groups have variance with a real policy) | **not verified live** | same reason; with a weak model all 4 members of a group may score 0 |

The reason for every "not verified live" row is the same: the free tier needs a positive
prepaid balance, the minimum top-up is $10, and we chose not to pay it.

## Offline run results (FAKE Tinker: scripted policies, not a model)

From `make rl-offline` (2026-12-13), committed as
[docs/examples/offline_rl_step/](examples/offline_rl_step/README.md). **These numbers
come from a fake Tinker service with scripted policies. They show that the plumbing
works, not how any model learns.**

| task | gold | el_only | empty | wrong_model | variance | advantages (gold / el_only / empty / wrong_model) |
|---|---|---|---|---|---|---|
| warmup | 1.000 | 0.300 | 0.000 | 0.367 | 0.1325 | +0.583 / −0.117 / −0.417 / −0.050 |
| bookstore | 1.000 | 0.300 | 0.000 | 0.795 | 0.1562 | +0.476 / −0.224 / −0.524 / +0.271 |
| support_tickets | 1.000 | 0.300 | 0.000 | 0.794 | 0.1561 | +0.476 / −0.224 / −0.524 / +0.271 |
| weather_stations | 1.000 | 0.300 | 0.000 | 0.693 | 0.1443 | +0.502 / −0.198 / −0.498 / +0.195 |

* 16 trajectories, 16 non-zero advantages, 16 datums; 8,718 sampled tokens carry a
  non-zero advantage. Mean reward 0.491. Zero-variance groups: 0%. Replay and hidden
  mismatches: 0. Infra errors: 0.
* `forward_backward`: 1 call (16 datums, `importance_sampling`, all shapes consistent).
  `optim_step`: 1 call (Adam lr 1e-4, β 0.9 / 0.95). The importance-sampling surrogate
  loss is −2363.9 (−0.271 per sampled token). The ratio is 1 by construction, so this
  is −Σ advantage, which only checks the plumbing.
* Checkpoint: `tinker://fake-offline-run/weights/final` (state) and
  `.../sampler_weights/final`, in `checkpoints.jsonl` as batch 1.
* Tokens (the cookbook's counters): 8,718 sampled, 193,912 prefill, 40,168 trained.
  Price table: $0.00.
* Wall time: 25 s for the step (sampling with 2 groups at a time, grading, replays,
  training call, checkpoint); about 30 s for the whole `make rl-offline`.

## Model, renderer, free tier: how they were verified

| check | source | result |
|---|---|---|
| free model id | public pricing table `tinker-docs.thinkingmachines.ai/tinker/models.json` (2026-12-13) | `thinkingmachines/Inkling-2-Mini:peft:65536:free`, 64K context, prefill / cached / sample / train all `$0.00`, note: 64K limit, rate limited, needs a positive prepaid balance |
| paid fallback | same table | `Qwen/Qwen3.5-4B`: $0.10 / $0.02 / $0.50 / $0.737 per 1M tokens |
| renderer | pinned cookbook `024e8db6`, `model_info.get_recommended_renderer_name` (offline) | free id → `tml_v0` (the `thinkingmachines/Inkling` prefix rule). `TmlV0Renderer` builds with the model's tokenizer, which is compiled into the `tml_renderers` wheel (no download), and round-trips tool calls (offline run) |
| model default rollout settings | pinned cookbook, `rollout_presets` (offline) | Inkling (also the free id): `MinViableGroup(max_retries=3)` and `agentic()` termination with `zero_reward_on_limit=True` → we override both (below) |
| checkpoint storage | `administration/checkpoint-storage-pricing` | free up to 100 GB or 100 checkpoints per organization |
| served by the service | `RestClient().get_server_capabilities()` (live, in `preflight`) | **not reached**: the accessibility check before it returned 402 |

The price table the budget guard uses is `elt_rl/configs/tinker_prices.yaml` (copied from
the public JSON, with the date).

## What every live run does first

1. **Key**: `tinker_setup.load_api_key()` reads only `TINKER_API_KEY` from `.env`. A
   log-record factory replaces the key with `***` in every log line, and `report.json`
   is redacted the same way.
2. **Budget guard** (`elt_rl/budget.py`): computes a pessimistic token bound and prices
   it from the table. The bound assumes every turn prefills a full
   `max_trajectory_tokens` context with no cache hit, `max_tokens` are sampled per turn
   (capped by the trajectory budget), and each trajectory is trained on once. The run
   aborts if:
   * the cost is above `--max-usd` (default 0; 2.0 with `--allow-paid`);
   * the model is paid and `--allow-paid` is not set;
   * the model's price is unknown;
   * `max_trajectory_tokens` exceeds the model's context.

   R2 bound: prefill 15,728,640, sample 786,432, train 786,432 tokens → $0 on the free
   tier. The same shape on `Qwen/Qwen3.5-4B` would cost about $2.55, so it is refused
   even with `--allow-paid`.
3. **402 is fatal at once.** By default the SDK treats 402 as "pause and retry for up to
   an hour". `tinker_setup.install_billing_stop()` makes it raise immediately and sets a
   flag. The CLI checks the flag every 0.5 s, cancels the run, and prints the hint
   above. Sandbox cleanup is shielded, so the containers are still removed.
4. **Preflight** (live): the account is accessible, the model id is in
   `supported_models` (with the served context length and the trainable / sampleable
   flags), and the renderer is the recommended one.
5. **Free-tier throttling**: the SDK retries 408/409/429/5xx with exponential backoff.
   The CLI adds an outer 3-try backoff (10 s, 30 s, 90 s) for R0, and
   `--max-concurrent-groups` (default 2) limits how many groups sample at once.

## R2 config

| setting | value | why |
|---|---|---|
| model / renderer | free Inkling 2 Mini / `tml_v0` | $0 |
| tasks | `warmup`, `bookstore`, `support_tickets`, `weather_stations` | the warm-up task makes some reward signal more likely |
| groups per batch × group size | 4 × 4 | 16 trajectories, one batch |
| max turns / max tokens per generation | 20 / 4096 | |
| trajectory token cap | 49,152 | < 64K context minus one generation |
| optimizer steps | 1 (`max_steps=1`) | |
| LoRA rank / LR | 32 / 1e-4 | the cookbook's LoRA LR for this model is 5.4e-4; about 0.2× of it is conservative |
| loss | `importance_sampling` (cookbook default for sync RL) | |
| termination | ours: `zero_reward_on_limit=False`, asserted at startup and on the dataset the loop really uses | the Inkling default `agentic()` would clamp limit-stopped trajectories to ≤ 0 |
| rollout strategy | ours: `MinViableGroup(min_successful=ceil(G/2), max_retries=0)` | the Inkling default retries by calling `make_envs` again while siblings still run. Ours also keeps the builder unwrapped, so `ELTEnvGroupBuilder.run` (infra filtering, transcripts) is used |
| checkpoint | `save_every=0`; `rl.train.main` always saves the final checkpoint (state + sampler) | storage is free |
| concurrency | 2 groups at a time (≤ 8 episode sandboxes + 4 replays) | Phase 2 D3 memory budget |

## Health metrics wired into training logging

`elt_rl.train.training_hooks` wraps `rl.train.prepare_minibatch`, so each step's logged
metrics (`metrics.jsonl`) also carry `health.batch_health_metrics(groups)`:

* `health/frac_zero_variance_groups`
* `health/reward_mean`, `health/reward_max`, `health/reward_min`
* `health/termination/<reason>` counts
* `health/replay_mismatch_count`, `health/hidden_mismatch_count`
* `health/infra_error_count` (from the groups' `RolloutError("InfraError")`)
* the process totals `infra_error/excluded_trajectories_total` and
  `infra_error/dropped_groups_total`

They are also appended to `runs/<run>/health.jsonl`. In the offline run all are present.
The termination count is 16 × `tool_stopped`, every mismatch and infra count is 0, and
0% of the groups have zero variance.

## Infra errors (decided rule)

`LocalDockerSandbox.classify_failure()` classifies a Docker-level failure of
`docker exec`, the freeze snapshot or a replay:

* **The agent's own failure.** A probe exec still works, so the failure came from the
  command itself.
* **The agent hit a limit.** `docker inspect`, `docker stats`, the cgroup events or `df`
  show OOM, pids or disk at the limit, or the container exited without us stopping it.
  The grade stays as is (fork bomb, disk fill → 0).
* **Anything else** is retried once. If it fails again, the trajectory is marked
  `infra_error`:
  * `ELTEnvGroupBuilder.run` removes it from the group (no reward, no gradient);
  * it records a `RolloutError("InfraError", ...)`;
  * it recomputes the group health and counts the trajectory;
  * a group with no trajectory left is dropped (`AllTrajectoriesFailedError`).

Unit tests in `tests/test_phase3.py` cover each branch.

## Limitations

* No live number exists. The live-only risks are in the table above: model
  availability, the real model's tool-call output, the service accepting our requests,
  and throughput.
* The fake service mirrors the SDK's method names, signatures and return types at the
  pinned versions (`tinker` 0.43, cookbook `024e8db6`). It cannot catch a
  server-side rejection.
* The loss reported for R2 is the importance-sampling surrogate recomputed from the
  forward-backward log-probs (`−Σ ratio · advantage` over sampled tokens); the cookbook
  itself only logs the optimizer's metrics. Offline the ratio is 1.
* `training_hooks` patches three module attributes of the pinned cookbook
  (`prepare_minibatch`, `_train_step_and_publish`, `with_default_rollout_settings`).
  The fake patches `tinker.ServiceClient`, `rl.train.fetch_model_pricing` and
  `rl.rollouts._apply_zero_reward_on_limit`. A cookbook upgrade must re-check all of
  them; the offline test will fail if one moves.
* Trajectories excluded as `infra_error` do not count in the cookbook's token totals,
  because their groups no longer contain them. Their tokens are in the transcripts.
* The budget bound is deliberately loose (no prompt-cache discount).
