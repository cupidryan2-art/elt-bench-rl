"""A fake Tinker service for an offline run of the real RL training loop.

Only the Tinker *service* is faked. Everything else is real: the cookbook's
``rl.train.main`` (rollouts, advantages, datum assembly, the train step, the
checkpoint manager), our :class:`~elt_rl.env.ELTEnvGroupBuilder`, Docker
sandboxes, the grader and hidden-data replays, and the ``tml_v0`` renderer
and tokenizer of ``thinkingmachines/Inkling-2-Mini``.

What the fake does instead of a model:

* **Sampling** returns scripted assistant messages (the policies of
  :mod:`elt_rl.scripted`), encoded into tokens with the real renderer, so the
  env parses them exactly as it would parse a model's output. Each group gets
  a mix of policies (default: gold, el_only, empty, wrong_model), so the
  rewards in a group differ. Every reply starts with a marker
  ``[[fake-tinker traj=N policy=P turn=K]]`` in its text part; the next
  prompt of the same conversation contains it, which is how the fake knows
  which script and turn come next. Logprobs are a constant (-0.1 per token).
* **Training** checks and records what ``forward_backward`` receives (datum
  shapes, advantages) and returns the sampling logprobs as the training
  logprobs (on-policy, importance ratio 1). ``optim_step`` records the Adam
  parameters. No weights exist or change.
* **Checkpoints** return ``tinker://fake-.../...`` paths and record the calls.

While :func:`patched` is active, constructing a real Tinker client raises, so
an offline run cannot reach the live service even with a key in the
environment.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import re
import threading
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from elt_rl.scripted import policy_messages
from elt_rl.tasks.loader import TaskBundle

DEFAULT_MIX = ("gold", "el_only", "empty", "wrong_model")
MARKER = "[[fake-tinker traj={traj} policy={policy} turn={turn}]]"
MARKER_RE = re.compile(r"\[\[fake-tinker traj=(\d+) policy=(\w+) turn=(\d+)\]\]")
TASK_RE = re.compile(r"Task `([^`]+)`")
FAKE_LOGPROB = -0.1
FAKE_RUN_ID = "fake-offline-run"


class LiveTinkerCallError(RuntimeError):
    """Something tried to construct a real Tinker client during an offline run."""


class FakeFuture:
    """Stands in for ``tinker.APIFuture``: awaitable, and has ``.result()``."""

    def __init__(self, value: Any):
        self._value = value

    def result(self, timeout: float | None = None) -> Any:
        return self._value

    def __await__(self):
        async def _value() -> Any:
            return self._value

        return _value().__await__()


# ---------------------------------------------------------------------------
# call log
# ---------------------------------------------------------------------------


@dataclass
class CallLog:
    """Everything the training loop asked the fake service to do."""

    lora_clients: list[dict[str, Any]] = field(default_factory=list)
    sample_calls: int = 0
    sampled_tokens: int = 0
    truncated_samples: int = 0
    forward_backward: list[dict[str, Any]] = field(default_factory=list)
    optim_step: list[dict[str, Any]] = field(default_factory=list)
    save_state: list[str] = field(default_factory=list)
    save_weights_for_sampler: list[str] = field(default_factory=list)
    save_weights_and_get_sampling_client: int = 0
    create_sampling_client: list[str] = field(default_factory=list)
    trajectories: dict[int, dict[str, Any]] = field(default_factory=dict)
    termination_checks: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "lora_training_clients": self.lora_clients,
            "sample_calls": self.sample_calls,
            "sampled_tokens": self.sampled_tokens,
            "truncated_samples": self.truncated_samples,
            "forward_backward_calls": len(self.forward_backward),
            "forward_backward": self.forward_backward,
            "optim_step_calls": len(self.optim_step),
            "optim_step": self.optim_step,
            "save_state": self.save_state,
            "save_weights_for_sampler": self.save_weights_for_sampler,
            "save_weights_and_get_sampling_client_calls": self.save_weights_and_get_sampling_client,
            "create_sampling_client": self.create_sampling_client,
            "scripted_trajectories": [
                {"traj": k, **v} for k, v in sorted(self.trajectories.items())
            ],
            "termination_checks": self.termination_checks,
        }


# ---------------------------------------------------------------------------
# scripted sampling
# ---------------------------------------------------------------------------


class ScriptBook:
    """Decides the scripted reply to a prompt (see module doc)."""

    def __init__(
        self,
        tasks: Sequence[TaskBundle],
        renderer: Any,
        log: CallLog,
        mix: Sequence[str] = DEFAULT_MIX,
    ):
        self.tasks = {t.name: t for t in tasks}
        self.renderer = renderer
        self.tokenizer = renderer.tokenizer
        self.log = log
        self.mix = tuple(mix)
        self._ids = itertools.count()
        self._per_task: dict[str, int] = defaultdict(int)
        self._scripts: dict[int, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _start(self, text: str) -> tuple[int, str, str]:
        names = [n for n in TASK_RE.findall(text) if n in self.tasks]
        if not names:
            raise ValueError("fake Tinker: no known `Task <name>` in a first-turn prompt")
        task = names[-1]
        with self._lock:
            policy = self.mix[self._per_task[task] % len(self.mix)]
            self._per_task[task] += 1
            traj = next(self._ids)
        self._scripts[traj] = policy_messages(self.tasks[task], policy)
        self.log.trajectories[traj] = {"task": task, "policy": policy, "turns": 0}
        return traj, task, policy

    def reply(self, prompt_tokens: list[int]) -> dict[str, Any]:
        """The assistant message to sample next for this prompt."""
        text = self.tokenizer.decode(prompt_tokens)
        marks = MARKER_RE.findall(text)
        if marks:
            traj_s, policy, turn_s = marks[-1]
            traj, turn = int(traj_s), int(turn_s) + 1
        else:
            traj, _, policy = self._start(text)
            turn = 0
        script = self._scripts[traj]
        self.log.trajectories[traj]["turns"] = turn + 1
        msg = copy.deepcopy(script[turn]) if turn < len(script) else None
        if msg is None:  # script exhausted: a plain message ends the episode
            msg = {"role": "assistant", "content": "done"}
        marker = MARKER.format(traj=traj, policy=policy, turn=turn)
        body = msg.get("content") or ""
        msg["content"] = f"{marker} {body}".strip()
        return msg

    def completion_tokens(self, msg: dict[str, Any]) -> list[int]:
        """The tokens a model would sample to produce ``msg`` (stop token included)."""
        model_input, weights = self.renderer.build_supervised_example(
            [{"role": "user", "content": "."}, msg]
        )
        tokens = model_input.to_ints()
        return [t for t, w in zip(tokens, weights.tolist(), strict=True) if w > 0]


class FakeSamplingClient:
    def __init__(self, book: ScriptBook, log: CallLog, weights: str):
        self.book = book
        self.log = log
        self.weights = weights
        self._seq = itertools.count()

    def _sample(self, prompt: Any, num_samples: int, sampling_params: Any) -> Any:
        import tinker

        sequences = []
        for _ in range(num_samples):
            msg = self.book.reply(prompt.to_ints())
            tokens = self.book.completion_tokens(msg)
            stop_reason = "stop"
            max_tokens = getattr(sampling_params, "max_tokens", None)
            if max_tokens is not None and len(tokens) > max_tokens:
                tokens = tokens[:max_tokens]
                stop_reason = "length"
                self.log.truncated_samples += 1
            self.log.sample_calls += 1
            self.log.sampled_tokens += len(tokens)
            sequences.append(
                tinker.SampledSequence(
                    stop_reason=stop_reason,
                    sequence_id=f"{self.weights}/seq-{next(self._seq)}",
                    _tokens_list=tokens,
                    _logprobs_list=[FAKE_LOGPROB] * len(tokens),
                )
            )
        return tinker.SampleResponse(sequences=sequences)

    def sample(self, prompt: Any, num_samples: int, sampling_params: Any, **_: Any) -> FakeFuture:
        return FakeFuture(self._sample(prompt, num_samples, sampling_params))

    async def sample_async(
        self, prompt: Any, num_samples: int, sampling_params: Any, **_: Any
    ) -> Any:
        return self._sample(prompt, num_samples, sampling_params)

    def get_tokenizer(self) -> Any:
        return self.book.tokenizer


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def _floats(td: Any) -> list[float]:
    return [float(x) for x in td.to_torch().flatten().tolist()]


def datum_summary(d: Any) -> dict[str, Any]:
    """Shape facts about one datum as ``forward_backward`` receives it."""
    ins = d.loss_fn_inputs
    adv = _floats(ins["advantages"])
    lp = _floats(ins["logprobs"])
    target = ins["target_tokens"].to_torch().flatten().tolist()
    nonzero = sorted({round(a, 9) for a in adv if abs(a) > 1e-12})
    return {
        "model_input_length": d.model_input.length,
        "target_tokens": len(target),
        "logprobs": len(lp),
        "advantages": len(adv),
        "loss_fn_input_keys": sorted(ins),
        "tokens_with_nonzero_advantage": sum(abs(a) > 1e-12 for a in adv),
        "distinct_nonzero_advantages": nonzero,
        "shapes_consistent": d.model_input.length == len(target) == len(lp) == len(adv),
    }


class FakeTrainingClient:
    def __init__(self, book: ScriptBook, log: CallLog, base_model: str, rank: int):
        self.book = book
        self.log = log
        self.base_model = base_model
        self.rank = rank
        self._saves = itertools.count()

    def forward_backward(
        self, data: list[Any], loss_fn: str, loss_fn_config: Any = None
    ) -> FakeFuture:
        import tinker

        outputs, summaries, loss = [], [], 0.0
        for d in data:
            summaries.append(datum_summary(d))
            lp = d.loss_fn_inputs["logprobs"]
            # On-policy: training logprobs == sampling logprobs, ratio 1, so the
            # importance-sampling loss is -sum(advantage) over sampled tokens.
            loss -= sum(_floats(d.loss_fn_inputs["advantages"]))
            outputs.append({"logprobs": tinker.TensorData.from_torch(lp.to_torch().clone())})
        self.log.forward_backward.append(
            {
                "loss_fn": loss_fn,
                "loss_fn_config": loss_fn_config,
                "n_datums": len(data),
                "datums": summaries,
                "fake_loss_sum": loss,
            }
        )
        return FakeFuture(
            tinker.ForwardBackwardOutput(
                loss_fn_output_type=str(loss_fn),
                loss_fn_outputs=outputs,
                metrics={"loss:sum": loss},
            )
        )

    async def forward_backward_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self.forward_backward(*args, **kwargs)

    def optim_step(self, adam_params: Any) -> FakeFuture:
        import tinker

        params = {
            k: getattr(adam_params, k)
            for k in ("learning_rate", "beta1", "beta2", "eps")
            if hasattr(adam_params, k)
        }
        self.log.optim_step.append(params)
        return FakeFuture(tinker.OptimStepResponse(metrics={"fake/optim_steps": 1.0}))

    async def optim_step_async(self, adam_params: Any) -> Any:
        return await self.optim_step(adam_params)

    def _path(self, kind: str, name: str | None) -> str:
        return f"tinker://{FAKE_RUN_ID}/{kind}/{name or f'auto-{next(self._saves)}'}"

    def save_state(self, name: str, ttl_seconds: int | None = None, **_: Any) -> FakeFuture:
        import tinker

        self.log.save_state.append(name)
        return FakeFuture(tinker.types.SaveWeightsResponse(path=self._path("weights", name)))

    def save_weights_for_sampler(
        self, name: str, ttl_seconds: int | None = None, **_: Any
    ) -> FakeFuture:
        import tinker

        self.log.save_weights_for_sampler.append(name)
        path = self._path("sampler_weights", name)
        return FakeFuture(tinker.types.SaveWeightsForSamplerResponse(path=path))

    def save_weights_and_get_sampling_client(self, name: str | None = None, **_: Any) -> FakeFuture:
        self.log.save_weights_and_get_sampling_client += 1
        path = self._path("sampler_weights", name)
        return FakeFuture(FakeSamplingClient(self.book, self.log, path))

    def create_sampling_client(self, model_path: str, **_: Any) -> FakeFuture:
        self.log.create_sampling_client.append(model_path)
        return FakeFuture(FakeSamplingClient(self.book, self.log, model_path))

    def get_tokenizer(self) -> Any:
        return self.book.tokenizer


class FakeServiceClient:
    def __init__(self, book: ScriptBook, log: CallLog, **_: Any):
        self.book = book
        self.log = log

    def __enter__(self) -> FakeServiceClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def close(self) -> None:
        return None

    def create_lora_training_client(
        self, base_model: str, rank: int = 32, **kwargs: Any
    ) -> FakeFuture:
        self.log.lora_clients.append({"base_model": base_model, "rank": rank})
        return FakeFuture(FakeTrainingClient(self.book, self.log, base_model, rank))

    def create_sampling_client(self, base_model: str | None = None, **_: Any) -> FakeFuture:
        self.log.create_sampling_client.append(f"base:{base_model}")
        return FakeFuture(FakeSamplingClient(self.book, self.log, f"base:{base_model}"))

    def create_rest_client(self) -> Any:
        raise NotImplementedError("fake Tinker has no REST client")


# ---------------------------------------------------------------------------
# patching
# ---------------------------------------------------------------------------


def _refuse_live(*_: Any, **__: Any) -> None:
    raise LiveTinkerCallError("a real Tinker client was constructed during an offline run")


@contextlib.contextmanager
def patched(book: ScriptBook, rates: Any = None) -> Iterator[CallLog]:
    """Swap the Tinker service for the fake while the block runs.

    Patches ``tinker.ServiceClient`` (what ``rl.train.main`` constructs), the
    cookbook's price fetch (``rates`` instead of a download), and records every
    group's termination policy where the cookbook applies it. A real client's
    constructor raises :class:`LiveTinkerCallError` meanwhile."""
    import tinker
    from tinker.lib import internal_client_holder
    from tinker_cookbook.rl import rollouts
    from tinker_cookbook.rl import train as train_mod

    log = book.log
    orig_service = tinker.ServiceClient
    orig_holder_init = internal_client_holder.InternalClientHolder.__init__
    orig_pricing = train_mod.fetch_model_pricing
    orig_apply = rollouts._apply_zero_reward_on_limit

    def apply_zero_reward_on_limit(termination, trajectories, rewards_G, metrics_G):
        log.termination_checks.append(
            {
                "zero_reward_on_limit": termination.zero_reward_on_limit,
                "n_trajectories": len(trajectories),
                "stop_reasons": [str(t.stop_reason) for t in trajectories],
                "rewards_before": list(rewards_G),
            }
        )
        orig_apply(termination, trajectories, rewards_G, metrics_G)
        log.termination_checks[-1]["rewards_after"] = list(rewards_G)

    tinker.ServiceClient = lambda *a, **k: FakeServiceClient(book, log)  # type: ignore[assignment,misc]
    internal_client_holder.InternalClientHolder.__init__ = _refuse_live  # type: ignore[method-assign]
    train_mod.fetch_model_pricing = lambda *a, **k: rates
    rollouts._apply_zero_reward_on_limit = apply_zero_reward_on_limit
    try:
        yield log
    finally:
        tinker.ServiceClient = orig_service  # type: ignore[misc]
        internal_client_holder.InternalClientHolder.__init__ = orig_holder_init  # type: ignore[method-assign]
        train_mod.fetch_model_pricing = orig_pricing
        rollouts._apply_zero_reward_on_limit = orig_apply
