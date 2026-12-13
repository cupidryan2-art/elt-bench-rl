# Example run: one RL step against a FAKE Tinker service

**These are offline results from `make rl-offline`, not from the Tinker service.**
Sampling returned scripted policies (gold, el_only, empty, wrong_model in every
group), encoded with the real `tml_v0` renderer; `forward_backward`, `optim_step`
and the checkpoint saves were recorded by the fake, and no model weights exist or
changed. Everything else is real: the cookbook's `rl.train.main`, our env, Docker
sandboxes, the grader and the hidden-data replays.

Model id (as configured): `thinkingmachines/Inkling-2-Mini:peft:65536:free`, LoRA rank 32, learning rate 0.0001, loss `importance_sampling`, groups_per_batch 4, group_size 4, wall time 25 s.

| task | rewards (group of 4) | variance | advantages (reward - group mean) |
|---|---|---|---|
| weather_stations | 0.000, 0.300, 0.693, 1.000 | 0.1443 | -0.498, -0.198, +0.195, +0.502 |
| bookstore | 0.000, 0.300, 1.000, 0.795 | 0.1562 | -0.524, -0.224, +0.476, +0.271 |
| warmup | 0.000, 0.300, 0.367, 1.000 | 0.1325 | -0.417, -0.117, -0.050, +0.583 |
| support_tickets | 0.000, 0.300, 0.794, 1.000 | 0.1561 | -0.524, -0.224, +0.271, +0.476 |

Reward (and turns) per scripted policy, read from the transcripts' markers:

| task | gold | el_only | empty | wrong_model |
|---|---|---|---|---|
| bookstore | 1.000 (10 turns) | 0.300 (4 turns) | 0.000 (1 turns) | 0.795 (9 turns) |
| support_tickets | 1.000 (10 turns) | 0.300 (4 turns) | 0.000 (1 turns) | 0.794 (9 turns) |
| warmup | 1.000 (8 turns) | 0.300 (4 turns) | 0.000 (1 turns) | 0.367 (7 turns) |
| weather_stations | 1.000 (9 turns) | 0.300 (4 turns) | 0.000 (1 turns) | 0.693 (8 turns) |

* trajectories: 16, non-zero advantages: 16, datums: 16, sampled tokens with a non-zero advantage: 8718
* mean reward 0.491; zero-variance groups: 0%; replay / hidden mismatches: 0 / 0; infra errors: 0
* `forward_backward` calls: 1 (16 datums, all shapes consistent: True); `optim_step` calls: 1 (Adam lr 0.0001); `save_state`: ['final']
* checkpoint: `tinker://fake-offline-run/weights/final` (a fake path)
* tokens: sampled 8718, prefill 193912, trained 40168; price-table cost on the free tier: $0.00

Files: `report.json` (our report; `steps[0]` is the step record), `metrics.jsonl`
(the cookbook's logged metrics, with our `health/*` keys), `health.jsonl`,
`checkpoints.jsonl`, `fake_tinker_calls.json` (every call the loop made to the
fake service, with per-datum shape checks), `best_trajectory.md`,
`worst_trajectory.md`, `transcripts/warmup_group.jsonl` (the warmup group's 4
trajectories). Each scripted reply starts with a `[[fake-tinker ...]]` marker.
