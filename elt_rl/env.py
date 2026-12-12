"""ELT environment wired to tinker-cookbook.

* :class:`ELTRollout` owns everything of one rollout: a fresh namespace, a fresh
  sandbox, the tools and the reward function. ``cleanup()`` is idempotent and
  removes both the sandbox and the namespace.
* :class:`ELTEnvGroupBuilder` builds ``group_size`` fully isolated rollouts of one
  task (an :class:`~tinker_cookbook.rl.types.EnvGroupBuilder`); the cookbook calls
  its ``cleanup()`` after the group, also on error / cancellation.
* :class:`ELTDataset` / :class:`ELTDatasetBuilder` produce batches of builders.

Grading: the reward function stops the sandbox ("freeze"), then grades the
warehouse on the host (``elt_rl.grader``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import uuid
from collections.abc import Sequence
from pathlib import Path

import chz
import yaml
from tinker_cookbook.renderers.base import Message, Renderer
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy, RolloutLimits
from tinker_cookbook.rl.rollout_presets import RolloutConfig
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.tool_use import build_agent_tool_env
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv, RewardFn

from elt_rl import grader
from elt_rl.destinations.base import DestinationAdapter, Namespace
from elt_rl.destinations.duckdb_adapter import DuckDBAdapter
from elt_rl.el_backends.base import ExtractLoadBackend
from elt_rl.el_backends.local_loader import LocalLoaderBackend
from elt_rl.prompts import initial_messages
from elt_rl.sandbox.local_docker import DEFAULT_IMAGE, LocalDockerSandbox, SandboxLimits
from elt_rl.tasks.loader import TOY_TASKS_DIR, TaskBundle, load_task
from elt_rl.tools import ELTTools, ToolConfig

logger = logging.getLogger(__name__)


@chz.chz
class ELTEnvConfig:
    """Per-rollout settings (flat, so it is chz-configurable and picklable)."""

    destination: str = "duckdb"
    el_backend: str = "local_loader"
    warehouse_root: str | None = None
    image: str = DEFAULT_IMAGE
    # Episode budgets.
    max_turns: int = 40
    max_tool_calls: int = 60
    max_trajectory_tokens: int = 48 * 1024
    max_generation_tokens: int | None = 4096
    failed_parse_reward: float = -0.1
    context_overflow_reward: float = -0.1
    max_consecutive_parse_errors: int = 2
    # Tools.
    command_timeout: int = 120
    max_output_chars: int = 8000
    sql_max_rows: int = 50
    # Sandbox limits.
    sandbox_cpus: float = 1.0
    sandbox_memory: str = "1g"
    # Reward weights.
    w_el: float = 0.3
    w_model: float = 0.6
    w_col: float = 0.1

    def weights(self) -> grader.RewardWeights:
        return grader.RewardWeights(el=self.w_el, model=self.w_model, col=self.w_col)

    def tool_config(self) -> ToolConfig:
        return ToolConfig(
            max_output_chars=self.max_output_chars,
            command_timeout=self.command_timeout,
            sql_max_rows=self.sql_max_rows,
        )

    def rollout_config(self) -> RolloutConfig:
        return RolloutConfig(
            limits=RolloutLimits(
                max_turns=self.max_turns,
                max_tool_calls=self.max_tool_calls,
                max_trajectory_tokens=self.max_trajectory_tokens,
            ),
            parse_errors=ParseErrorPolicy(max_consecutive=self.max_consecutive_parse_errors),
            # Tools share a filesystem and a database: keep the model's call order.
            tool_execution="sequential",
        )


def make_adapter(config: ELTEnvConfig) -> DestinationAdapter:
    if config.destination == "duckdb":
        return DuckDBAdapter(config.warehouse_root)
    if config.destination == "snowflake":
        from elt_rl.destinations.snowflake_adapter import SnowflakeAdapter

        return SnowflakeAdapter()
    raise ValueError(f"unknown destination {config.destination!r}")


def make_backend(config: ELTEnvConfig, adapter: DestinationAdapter) -> ExtractLoadBackend:
    if config.el_backend == "local_loader":
        return LocalLoaderBackend(adapter)
    if config.el_backend == "airbyte":
        from elt_rl.el_backends.airbyte import AirbyteBackend

        return AirbyteBackend(adapter)
    raise ValueError(f"unknown EL backend {config.el_backend!r}")


def new_rollout_id(task_name: str) -> str:
    stem = "".join(ch if ch.isalnum() else "_" for ch in task_name.lower())[:40]
    return f"{stem}_{uuid.uuid4().hex[:10]}"


class ELTRollout:
    """One rollout: namespace + sandbox + tools + reward function."""

    def __init__(
        self,
        task: TaskBundle,
        config: ELTEnvConfig,
        adapter: DestinationAdapter,
        backend: ExtractLoadBackend,
        namespace: Namespace,
        sandbox: LocalDockerSandbox,
    ):
        self.task = task
        self.config = config
        self.adapter = adapter
        self.backend = backend
        self.namespace = namespace
        self.sandbox = sandbox
        self.tools = ELTTools(sandbox, adapter, namespace, backend, task, config.tool_config())
        self.last_grade: grader.GradeResult | None = None
        self._frozen = False
        self._cleaned = False

    @property
    def rollout_id(self) -> str:
        return self.namespace.rollout_id

    @classmethod
    async def start(
        cls,
        task: TaskBundle,
        config: ELTEnvConfig | None = None,
        adapter: DestinationAdapter | None = None,
        rollout_id: str | None = None,
    ) -> ELTRollout:
        config = config or ELTEnvConfig()
        adapter = adapter or make_adapter(config)
        backend = make_backend(config, adapter)
        rollout_id = rollout_id or new_rollout_id(task.name)
        namespace = await asyncio.to_thread(adapter.create_namespace, rollout_id)
        try:
            rendered = adapter.render_task_config(task.config, namespace)
            files: dict[str, str | bytes] = dict(
                task.agent_visible_files(config_text=yaml.safe_dump(rendered, sort_keys=False))
            )
            files[".dbt/profiles.yml"] = yaml.safe_dump(
                adapter.dbt_profile_for(namespace), sort_keys=False
            )
            files.setdefault("elt/.keep", "")
            sandbox = await LocalDockerSandbox.create(
                rollout_id,
                image=config.image,
                mounts=adapter.sandbox_mounts(namespace),
                files=files,
                limits=SandboxLimits(cpus=config.sandbox_cpus, memory=config.sandbox_memory),
            )
        except BaseException:
            await asyncio.to_thread(adapter.drop_namespace, namespace)
            raise
        return cls(task, config, adapter, backend, namespace, sandbox)

    # --- reward ---------------------------------------------------------------
    async def freeze(self) -> None:
        """Stop every process in the sandbox so the warehouse can't change while grading."""
        if not self._frozen:
            self._frozen = True
            await self.sandbox.stop()

    async def grade(self) -> grader.GradeResult:
        await self.freeze()
        result = await asyncio.to_thread(
            grader.grade, self.adapter, self.namespace, self.task, None, self.config.weights()
        )
        self.last_grade = result
        return result

    async def reward_fn(self, messages: list[Message]) -> tuple[float, dict[str, float]]:
        """cookbook RewardFn protocol: grade the final warehouse state (messages unused)."""
        result = await self.grade()
        metrics = dict(result.metrics)
        metrics.update(self.tools.stats.as_metrics())
        return result.reward, metrics

    # --- envs -----------------------------------------------------------------
    def initial_messages(self, renderer: Renderer | None = None) -> list[Message]:
        return initial_messages(
            self.task, self.adapter, self.namespace, self.backend, self.tools.all(), renderer
        )

    def message_env(self, reward_fn: RewardFn | None = None) -> AgentToolMessageEnv:
        """Message-level env (no renderer / tokens): used by scripted rollouts."""
        return AgentToolMessageEnv(
            tools=self.tools.all(),
            initial_messages=self.initial_messages(),
            max_turns=self.config.max_turns,
            reward_fn=reward_fn or self.reward_fn,
            failed_parse_reward=self.config.failed_parse_reward,
            max_tool_calls=self.config.max_tool_calls,
            tool_execution="sequential",
        )

    def token_env(self, renderer: Renderer) -> EnvFromMessageEnv:
        """Token-level env for RL training, via cookbook's build_agent_tool_env."""
        return build_agent_tool_env(
            renderer=renderer,
            tools=self.tools.all(),
            initial_messages=self.initial_messages(renderer),
            reward_fn=self.reward_fn,
            rollout_config=self.config.rollout_config(),
            failed_parse_reward=self.config.failed_parse_reward,
            max_trajectory_tokens=self.config.max_trajectory_tokens,
            max_generation_tokens=self.config.max_generation_tokens,
            context_overflow_reward=self.config.context_overflow_reward,
        )

    # --- cleanup --------------------------------------------------------------
    async def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        try:
            await self.sandbox.cleanup()
        finally:
            await asyncio.to_thread(self.adapter.drop_namespace, self.namespace)

    async def __aenter__(self) -> ELTRollout:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.cleanup()


async def start_rollouts(
    task: TaskBundle, n: int, config: ELTEnvConfig, adapter: DestinationAdapter
) -> list[ELTRollout]:
    """Start ``n`` isolated rollouts concurrently; on any failure, clean up all of them."""
    results = await asyncio.gather(
        *[ELTRollout.start(task, config, adapter) for _ in range(n)], return_exceptions=True
    )
    rollouts = [r for r in results if isinstance(r, ELTRollout)]
    errors = [r for r in results if isinstance(r, BaseException)]
    if errors:
        await asyncio.gather(*[r.cleanup() for r in rollouts], return_exceptions=True)
        raise errors[0]
    return rollouts


class ELTEnvGroupBuilder(EnvGroupBuilder):
    """``group_size`` isolated rollouts of one task.

    Picklable: holds only the task path, names and the chz config; adapters,
    sandboxes and the renderer are created in :meth:`make_envs`.
    """

    def __init__(
        self,
        task_dir: str,
        group_size: int,
        model_name: str,
        renderer_name: str | None = None,
        config: ELTEnvConfig | None = None,
    ):
        self.task_dir = task_dir
        self.group_size = group_size
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.config = config or ELTEnvConfig()
        self._rollouts: list[ELTRollout] = []

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_rollouts"] = []
        return state

    def make_renderer(self) -> Renderer:
        from tinker_cookbook import model_info, tokenizer_utils
        from tinker_cookbook.renderers import get_renderer

        name = self.renderer_name or model_info.get_recommended_renderer_name(self.model_name)
        return get_renderer(name, tokenizer_utils.get_tokenizer(self.model_name))

    async def make_envs(self) -> Sequence[Env]:
        await self.cleanup()  # a retried group must not keep stale rollouts
        task = load_task(self.task_dir)
        renderer = self.make_renderer()
        adapter = make_adapter(self.config)
        self._rollouts = await start_rollouts(task, self.group_size, self.config, adapter)
        return [r.token_env(renderer) for r in self._rollouts]

    @property
    def rollouts(self) -> list[ELTRollout]:
        return list(self._rollouts)

    async def cleanup(self) -> None:
        rollouts, self._rollouts = self._rollouts, []
        results = await asyncio.gather(*[r.cleanup() for r in rollouts], return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                logger.warning("rollout cleanup failed: %s", r)

    def logging_tags(self) -> list[str]:
        return ["elt", Path(self.task_dir).name]


class ELTDataset(RLDataset):
    def __init__(self, builders: Sequence[ELTEnvGroupBuilder], batch_size: int):
        self.builders = list(builders)
        self.batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[ELTEnvGroupBuilder]:
        start = index * self.batch_size
        return self.builders[start : start + self.batch_size]

    def __len__(self) -> int:
        return (len(self.builders) + self.batch_size - 1) // self.batch_size


def default_task_dirs() -> list[str]:
    return sorted(str(p) for p in TOY_TASKS_DIR.iterdir() if (p / "config.yaml").is_file())


@chz.chz
class ELTDatasetBuilder(RLDatasetBuilder):
    """Batches of ELT task groups. Default tasks: the three toy tasks."""

    model_name: str
    batch_size: int = 1
    group_size: int = 4
    renderer_name: str | None = None
    task_dirs: list[str] | None = None
    n_epochs: int = 1
    seed: int = 0
    env: ELTEnvConfig = chz.field(default_factory=ELTEnvConfig)

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        dirs = self.task_dirs or default_task_dirs()
        order: list[str] = []
        rng = random.Random(self.seed)
        for _ in range(self.n_epochs):
            order += rng.sample(dirs, len(dirs))
        builders = [
            ELTEnvGroupBuilder(d, self.group_size, self.model_name, self.renderer_name, self.env)
            for d in order
        ]
        return ELTDataset(builders, self.batch_size), None


@contextlib.asynccontextmanager
async def rollout(task: TaskBundle, config: ELTEnvConfig | None = None, **kw):
    """``async with rollout(task) as r:`` — start one rollout and always clean it up."""
    r = await ELTRollout.start(task, config, **kw)
    try:
        yield r
    finally:
        await r.cleanup()
