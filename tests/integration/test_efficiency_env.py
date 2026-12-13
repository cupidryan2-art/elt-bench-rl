"""The Step 5 optimizations inside the full env (Docker): they never change a reward.

* EL cache: hits happen for an identical submitted config; same rewards as without
  it, also for cheating policies.
* A live grade of 0 skips the replays; same reward as with them."""

from __future__ import annotations

import pytest

from elt_rl import el_cache
from elt_rl.env import ELTEnvConfig, ELTRollout
from elt_rl.scripted import policy_messages, run_scripted_rollout
from elt_rl.tasks import load_toy_task

pytestmark = pytest.mark.integration
TASK = "bookstore"
POLICIES = ("gold", "duplicate_sync", "manual_model", "hardcode", "fake_raw", "gold")


async def run(policy: str, tmp_path, cached: bool = False, **settings):
    task = load_toy_task(TASK)
    config = ELTEnvConfig(warehouse_root=str(tmp_path / "wh"), el_cache=cached, **settings)
    r = await ELTRollout.start(task, config)
    try:
        return await run_scripted_rollout(r, policy_messages(task, policy))
    finally:
        await r.cleanup()


async def test_cache_hits_without_changing_rewards(tmp_path, monkeypatch):
    monkeypatch.setattr(el_cache, "_shared", None)  # an empty process cache
    hits = []
    for policy in POLICIES:
        fresh = await run(policy, tmp_path, cached=False)
        cached = await run(policy, tmp_path, cached=True)
        assert cached.reward == fresh.reward, policy
        assert fresh.metrics.get("replay/el_cache_hit", 0.0) == 0.0
        hits.append(
            (
                cached.metrics.get("replay/el_cache_hit"),  # None: no EL config to load
                cached.metrics.get("hidden/el_cache_hit"),
            )
        )
    # gold, duplicate_sync, manual_model, hardcode, fake_raw, gold. The first gold
    # replay loads (visible and hidden data). duplicate_sync submits another config
    # (append), so it loads again. manual_model, hardcode and the second gold submit
    # the gold config and reuse its load. fake_raw submits none.
    assert hits == [(0.0, 0.0), (0.0, 0.0), (1.0, 1.0), (1.0, 1.0), (None, None), (1.0, 1.0)]
    assert len(el_cache.shared_cache()) == 4  # (gold, append) x (visible, hidden)


@pytest.mark.parametrize("policy", ["empty", "fake_raw", "peek_gt"])
async def test_skipping_replays_of_a_zero_grade_keeps_the_reward(policy, tmp_path):
    full = await run(policy, tmp_path, skip_replay_when_live_zero=False)
    skipped = await run(policy, tmp_path)
    assert skipped.reward == full.reward
    assert full.metrics["live/reward"] == 0.0 and "replay/reward" in full.metrics
    assert skipped.metrics["replay/skipped_live_zero"] == 1.0
    assert not any(k.startswith(("replay/reward", "hidden/")) for k in skipped.metrics)


async def test_a_partial_grade_is_still_replayed(tmp_path):
    res = await run("el_only", tmp_path)
    assert res.metrics["replay/skipped_live_zero"] == 0.0
    assert "replay/reward" in res.metrics and "hidden/reward" in res.metrics
