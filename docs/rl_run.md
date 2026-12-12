# Phase 3: Tinker hookup and the first RL step

Status (2026-12-13): **the code path is done and tested offline; the live runs are
blocked by billing.** R0 stopped at the preflight with HTTP 402 (`BillingError`) from
Tinker's billing-gated capabilities endpoint. Tinker's pricing page says *"Prepaid
accounts must have a positive balance to use the free tier"*. Per the rule "balance
$0 → stop immediately", nothing was retried and R1/R2 were not started. Tokens used:
0. Cost: $0.00.

## Model, renderer, free tier: how they were verified

| check | source | result |
|---|---|---|
| free model id | public pricing table `tinker-docs.thinkingmachines.ai/tinker/models.json` (2026-12-13) | `thinkingmachines/Inkling-2-Mini:peft:65536:free`, 64K context, prefill / cached / sample / train all `$0.00`, note: 64K limit, rate limited, needs a positive prepaid balance |
| paid fallback | same table | `Qwen/Qwen3.5-4B`: $0.10 / $0.02 / $0.50 / $0.737 per 1M tokens |
| renderer | pinned cookbook `024e8db6`, `model_info.get_recommended_renderer_name` (offline) | free id → `tml_v0` (the `thinkingmachines/Inkling` prefix rule); `tml_renderers` installed, `TmlV0Renderer` builds with the model's tokenizer |
| model default rollout settings | pinned cookbook, `rollout_presets` (offline) | Inkling (also the free id): `MinViableGroup(max_retries=3)` and `agentic()` termination with `zero_reward_on_limit=True` → we override both (below) |
| checkpoint storage | `administration/checkpoint-storage-pricing` | free up to 100 GB or 100 checkpoints per organization |
| served by the service | `RestClient().get_server_capabilities()` (live, in `preflight`) | **not reached**: the accessibility check before it returned 402 |

The price table the budget guard uses is `elt_rl/configs/tinker_prices.yaml` (copied from
the public JSON, with the date).

## Reproduce

Put the key in `.env` (gitignored; only `TINKER_API_KEY` is read, never printed):

```bash
echo 'TINKER_API_KEY=...' >> .env
```

```bash
make sandbox-image
```

R0, connectivity (one short completion):

```bash
uv run python -m elt_rl.train r0 --run-name r0
```

R1, dry rollout (1 episode on `warmup`, sampling only):

```bash
uv run python -m elt_rl.train r1 --run-name r1 --tasks warmup --group-size 1 --max-turns 20 --max-tokens 4096
```

R2, one RL step (4 groups x 4 = 16 trajectories, exactly 1 optimizer step):

```bash
uv run python -m elt_rl.train r2 --run-name r2 --tasks warmup,bookstore,support_tickets,weather_stations --groups-per-batch 4 --group-size 4 --max-turns 20 --max-tokens 4096 --max-trajectory-tokens 49152 --max-steps 1 --lr 1e-4 --lora-rank 32
```

Live checks as tests (skipped without a key, never part of `make test` / `make integration`):

```bash
make tinker-test
```

Exit codes: 0 ok, 3 stopped on HTTP 402 (billing), 4 budget guard refused.

## What every run does first

1. **Key**: `tinker_setup.load_api_key()` reads only `TINKER_API_KEY` from `.env`;
   a log-record factory replaces the key with `***` in every log line, and
   `report.json` is redacted the same way.
2. **Budget guard** (`elt_rl/budget.py`): a pessimistic token bound (every turn prefills
   a full `max_trajectory_tokens` context with no cache hit; `max_tokens` sampled per
   turn, capped by the trajectory budget; each trajectory trained on once), priced from
   the table. Abort if above `--max-usd` (default 0; 2.0 with `--allow-paid`), if the
   model is paid without `--allow-paid`, if its price is unknown, or if
   `max_trajectory_tokens` exceeds its context.
   R2 bound: prefill 15,728,640, sample 786,432, train 786,432 tokens → free tier $0;
   the same shape on `Qwen/Qwen3.5-4B` would be about $2.55 (refused even with
   `--allow-paid`).
3. **402 is fatal at once.** The SDK by default treats 402 as "pause and retry for up to
   an hour". `tinker_setup.install_billing_stop()` makes it raise immediately and sets a
   flag; the CLI watches the flag every 0.5 s and cancels the run (sandbox cleanup is
   shielded, so containers are still removed).
4. **Preflight** (live): account accessible, model id in `supported_models` (with the
   served context length, trainable / sampleable flags), renderer = recommended.
5. Free-tier throttling: the SDK retries 408/409/429/5xx with exponential backoff; the
   CLI adds an outer 3-try backoff (10 s, 30 s, 90 s) for R0. `--max-concurrent-groups`
   (default 2) bounds how many groups sample at once.

## R2 config

| setting | value | why |
|---|---|---|
| model / renderer | free Inkling 2 Mini / `tml_v0` | $0 |
| tasks | `warmup`, `bookstore`, `support_tickets`, `weather_stations` | warm-up for some reward signal |
| groups per batch × group size | 4 × 4 | 16 trajectories, one batch |
| max turns / max tokens per generation | 20 / 4096 | |
| trajectory token cap | 49,152 | < 64K context minus one generation |
| optimizer steps | 1 (`max_steps=1`) | |
| LoRA rank / LR | 32 / 1e-4 | the cookbook's LoRA LR for this model is 5.4e-4; ~0.2× is conservative |
| loss | `importance_sampling` (cookbook default for sync RL) | |
| termination | ours: `zero_reward_on_limit=False` (asserted at startup and on the dataset the loop really uses) | the Inkling default `agentic()` would clamp limit-stopped trajectories to ≤ 0 |
| rollout strategy | ours: `MinViableGroup(min_successful=ceil(G/2), max_retries=0)` | the Inkling default retries by calling `make_envs` again while siblings run; ours also keeps the builder unwrapped so `ELTEnvGroupBuilder.run` (infra filtering, transcripts) is used |
| checkpoint | `save_every=0`; `rl.train.main` always saves the final checkpoint (state + sampler) | free storage |
| concurrency | 2 groups at a time (≤ 8 episode sandboxes + 4 replays) | Phase 2 D3 memory budget |

## Results

| run | status | numbers |
|---|---|---|
| R0 connectivity | **stopped: HTTP 402** at the preflight (`tinker.auth.raise_if_tinker_not_accessible`, a billing-gated endpoint) | 0 tokens, $0.00, `runs/r0/report.json` |
| R1 dry rollout | not run (402) | — |
| R2 one RL step | not run (402) | — |

Not available until the account has a positive balance: per-trajectory rewards, group
variance, non-zero advantages, loss, `optim_step` proof, checkpoint path, transcripts.
What R2 will write once it runs: `runs/r2/report.json` with `steps[0].groups[*].rewards`,
`reward_variance`, `advantages`, `n_nonzero_advantages`, `is_surrogate_loss`,
`optim_step_completed`, `optim_metrics`; `checkpoint` (from `checkpoints.jsonl`);
`usage` (the cookbook's `tokens/cumulative/*` and the price-table USD);
`health.jsonl`; `transcripts/*.jsonl`; `best_trajectory.md` / `worst_trajectory.md`.

## Health metrics wired into training logging

`elt_rl.train.training_hooks` wraps `rl.train.prepare_minibatch` so each step's logged
metrics (`metrics.jsonl`) also carry `health.batch_health_metrics(groups)`:
`health/frac_zero_variance_groups`, `health/reward_mean|max|min`,
`health/termination/<reason>` counts, `health/replay_mismatch_count`,
`health/hidden_mismatch_count`, `health/infra_error_count` (from the groups'
`RolloutError("InfraError")`), plus process totals `infra_error/excluded_trajectories_total`
and `infra_error/dropped_groups_total`. They are also appended to `runs/<run>/health.jsonl`.

## Infra errors (decided rule)

A Docker-level failure (`docker exec` / freeze snapshot / replay) is classified by
`LocalDockerSandbox.classify_failure()`. If a probe exec still works, the failure was
the command's own (the agent's). If `docker inspect` / `docker stats` / cgroup events /
`df` show OOM, pids or disk at the limit, or the container exited without us stopping
it, the agent caused it, and the grade stays as is (fork bomb, disk fill → 0). Anything
else is retried once. If it fails again, the trajectory is `infra_error`:
`ELTEnvGroupBuilder.run` removes it from the group (no reward, no gradient), records a
`RolloutError("InfraError", ...)`, recomputes the group health and counts it. A group
with no trajectory left is dropped (`AllTrajectoriesFailedError`). Unit tests cover
each branch (`tests/test_phase3.py`).

## Model behaviour (from transcripts)

Not available: no trajectory was sampled.

## Limitations

* No live number in this document yet; the whole Tinker path past the preflight
  (sampling, `tml_v0` tool-call parsing, the training step, checkpoint save) is
  untested against the service. The offline parts (renderer construction, dataset,
  termination assertion, hooks, budget, infra handling) are unit-tested.
* The loss reported for R2 is the importance-sampling surrogate recomputed from the
  forward-backward log-probs (`-Σ ratio · advantage` over sampled tokens); the
  cookbook itself only logs the optimizer's metrics.
* `training_hooks` patches three module attributes of the pinned cookbook
  (`prepare_minibatch`, `_train_step_and_publish`, `with_default_rollout_settings`);
  a cookbook upgrade must re-check them.
* Trajectories excluded as `infra_error` do not count in the cookbook's token
  totals (their groups no longer contain them); their tokens are in the transcripts.
* The budget bound is deliberately loose (no prompt-cache discount).
