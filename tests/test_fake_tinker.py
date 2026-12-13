"""Unit tests for :mod:`elt_rl.fake_tinker` (no Docker, no key, no network)."""

from __future__ import annotations

import pytest
import tinker
import torch

from elt_rl import fake_tinker
from elt_rl.tasks.loader import load_toy_task
from elt_rl.train import DEFAULT_MODEL


@pytest.fixture(scope="module")
def renderer():
    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.renderers import get_renderer

    return get_renderer("tml_v0", tokenizer_utils.get_tokenizer(DEFAULT_MODEL))


@pytest.fixture
def book(renderer):
    tasks = [load_toy_task("warmup"), load_toy_task("bookstore")]
    return fake_tinker.ScriptBook(tasks, renderer, fake_tinker.CallLog())


def _first_prompt(renderer, task: str):
    return renderer.build_generation_prompt(
        [
            {"role": "system", "content": "You are a data engineer."},
            {"role": "user", "content": f"Task `{task}`. Sources: x. Data models to build: y."},
        ]
    )


def test_group_members_get_the_policy_mix_in_order(book, renderer):
    prompt = _first_prompt(renderer, "warmup").to_ints()
    policies = [fake_tinker.MARKER_RE.search(book.reply(prompt)["content"])[2] for _ in range(5)]
    assert policies == ["gold", "el_only", "empty", "wrong_model", "gold"]
    assert {t["task"] for t in book.log.trajectories.values()} == {"warmup"}


def test_reply_round_trips_through_the_real_renderer(book, renderer):
    convo = [
        {"role": "system", "content": "You are a data engineer."},
        {"role": "user", "content": "Task `bookstore`. Sources: x. Data models to build: y."},
    ]
    seen = []
    for turn in range(3):
        prompt = renderer.build_generation_prompt(convo)
        msg = book.reply(prompt.to_ints())
        tokens = book.completion_tokens(msg)
        assert tokens[-1] in renderer.get_stop_sequences()
        parsed, _ = renderer.parse_response(tokens)
        marker = fake_tinker.MARKER_RE.search(parsed["content"])
        assert marker is not None and int(marker[3]) == turn  # turn counter advances
        seen.append(parsed["tool_calls"][0].function.name)
        convo.append(parsed)
        convo.append(
            {
                "role": "tool",
                "content": "ok",
                "tool_call_id": parsed["tool_calls"][0].id,
                "name": parsed["tool_calls"][0].function.name,
            }
        )
    assert seen == ["bash", "write_file", "run_sync"]  # the gold script's first turns


def test_exhausted_script_ends_with_a_plain_message(book, renderer):
    prompt = _first_prompt(renderer, "warmup").to_ints()
    book.reply(prompt), book.reply(prompt)  # gold, el_only
    empty = book.reply(prompt)  # 3rd member is `empty`: one `submit`, then nothing
    assert "policy=empty" in empty["content"]
    traj = int(fake_tinker.MARKER_RE.search(empty["content"])[1])
    nxt = book.reply(book.tokenizer.encode(empty["content"]))
    assert int(fake_tinker.MARKER_RE.search(nxt["content"])[1]) == traj
    assert "tool_calls" not in nxt


def test_unknown_task_is_an_error(book, renderer):
    with pytest.raises(ValueError, match="no known"):
        book.reply(_first_prompt(renderer, "nope").to_ints())


def test_sampling_truncates_at_max_tokens(book, renderer):
    client = fake_tinker.FakeSamplingClient(book, book.log, "w0")
    params = tinker.SamplingParams(max_tokens=5, stop=renderer.get_stop_sequences())
    res = client.sample(_first_prompt(renderer, "warmup"), 1, params).result()
    seq = res.sequences[0]
    assert len(seq.tokens) == 5 and seq.stop_reason == "length"
    assert seq.logprobs == [fake_tinker.FAKE_LOGPROB] * 5
    assert book.log.truncated_samples == 1 and book.log.sample_calls == 1


def _datum(n: int, sampled: int, adv: float, mismatch: bool = False) -> tinker.Datum:
    advs = [0.0] * (n - sampled) + [adv] * sampled
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(list(range(n))),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.arange(n)),
            "logprobs": tinker.TensorData.from_torch(torch.full((n,), -0.1)),
            "advantages": tinker.TensorData.from_torch(
                torch.tensor(advs[:-1] if mismatch else advs)
            ),
        },
    )


def test_forward_backward_records_datum_shapes_and_echoes_logprobs(book):
    client = fake_tinker.FakeTrainingClient(book, book.log, DEFAULT_MODEL, 32)
    out = client.forward_backward([_datum(10, 4, 0.5), _datum(6, 2, -0.25, mismatch=True)], "x")
    res = out.result()
    assert res.loss_fn_outputs[0]["logprobs"].to_torch().tolist() == pytest.approx([-0.1] * 10)
    (rec,) = book.log.forward_backward
    a, b = rec["datums"]
    assert a["shapes_consistent"] and a["tokens_with_nonzero_advantage"] == 4
    assert a["distinct_nonzero_advantages"] == [0.5]
    assert not b["shapes_consistent"]  # advantages one short
    assert rec["fake_loss_sum"] == pytest.approx(-(4 * 0.5) + 1 * 0.25)
    client.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
    assert book.log.optim_step[0]["learning_rate"] == 1e-4


def test_checkpoint_paths_are_fake_and_recorded(book):
    client = fake_tinker.FakeTrainingClient(book, book.log, DEFAULT_MODEL, 32)
    assert client.save_state("final").result().path == "tinker://fake-offline-run/weights/final"
    assert client.save_weights_for_sampler("final").result().path.endswith("/sampler_weights/final")
    assert book.log.save_state == ["final"] and book.log.save_weights_for_sampler == ["final"]


def test_patched_swaps_the_service_blocks_live_clients_and_restores(book):
    from tinker.lib.internal_client_holder import InternalClientHolder
    from tinker_cookbook.rl import rollouts
    from tinker_cookbook.rl import train as train_mod

    before = (tinker.ServiceClient, InternalClientHolder.__init__, train_mod.fetch_model_pricing)
    apply_before = rollouts._apply_zero_reward_on_limit
    with fake_tinker.patched(book, rates="RATES"):
        with tinker.ServiceClient(base_url=None) as svc:
            assert isinstance(svc, fake_tinker.FakeServiceClient)
        assert train_mod.fetch_model_pricing(DEFAULT_MODEL) == "RATES"
        with pytest.raises(fake_tinker.LiveTinkerCallError):
            InternalClientHolder()
    assert (tinker.ServiceClient, InternalClientHolder.__init__) == before[:2]
    assert train_mod.fetch_model_pricing is before[2]
    assert rollouts._apply_zero_reward_on_limit is apply_before
