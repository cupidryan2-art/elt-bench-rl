"""ELT environment wired to tinker-cookbook.

* :class:`ELTRollout` owns everything of one rollout: a fresh namespace, a fresh
  sandbox, the tools and the reward function. ``cleanup()`` is idempotent and
  removes both the sandbox and the namespace.
* :class:`ELTEnvGroupBuilder` builds ``group_size`` fully isolated rollouts of one
  task (an :class:`~tinker_cookbook.rl.types.EnvGroupBuilder`); the cookbook calls
  its ``cleanup()`` after the group, also on error / cancellation.
* :class:`ELTDataset` / :class:`ELTDatasetBuilder` produce batches of builders.

Grading (Phase 2):

* When an episode ends normally (``submit``, no tool call, max turns, max tool
  calls) the env-level reward function freezes the sandbox at once: SIGSTOP all
  processes, copy out the submitted artifacts (``/workspace/elt``) and the
  warehouse state, kill the container. ``submit`` itself also freezes, so a
  background process cannot change anything after it.
* The reward is computed in :meth:`ELTEnvGroupBuilder.compute_group_rewards`
  for every trajectory, however it ended (also parse error, context overflow,
  rollout timeout): live grade of the frozen state, replay of the submitted
  pipeline in a fresh namespace + sandbox, and (tasks with a gold solution)
  a replay on hidden perturbed source data; see :meth:`ELTRollout.final_grade`.
  Without ``submit`` the reward is the grade minus ``no_submit_penalty``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
import uuid
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chz
import yaml
from tinker_cookbook.renderers.base import Message, Renderer
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.rollout_limits import (
    ParseErrorPolicy,
    RolloutLimits,
    TerminationRewardPolicy,
)
from tinker_cookbook.rl.rollout_presets import RolloutConfig
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RLDatasetBuilder,
    Trajectory,
)
from tinker_cookbook.tool_use import build_agent_tool_env
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv, RewardFn

from elt_rl import grader, hidden_data
from elt_rl.destinations.base import DestinationAdapter, Namespace
from elt_rl.destinations.duckdb_adapter import DuckDBAdapter
from elt_rl.el_backends.base import ExtractLoadBackend
from elt_rl.el_backends.local_loader import LocalLoaderBackend
from elt_rl.health import group_health_metrics
from elt_rl.prompts import initial_messages
from elt_rl.sandbox.local_docker import (
    DEFAULT_IMAGE,
    DEFAULT_MEMORY,
    LocalDockerSandbox,
    NetworkPolicy,
    SandboxLimits,
    read_tar_members,
)
from elt_rl.tasks.loader import TOY_TASKS_DIR, TaskBundle, load_task
from elt_rl.tools import WORKDIR, ELTTools, ToolConfig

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
    # Every trajectory is graded at the group level (Phase 2 D1), so the env-level
    # flat rewards for parse errors / context overflow are 0: the total reward is
    # exactly grade - no_submit_penalty for an episode that ended without submit.
    failed_parse_reward: float = 0.0
    context_overflow_reward: float = 0.0
    max_consecutive_parse_errors: int = 2
    no_submit_penalty: float = 0.1
    # Tools.
    command_timeout: int = 120
    max_output_chars: int = 8000
    sql_max_rows: int = 50
    # Sandbox limits.
    sandbox_cpus: float = 1.0
    sandbox_memory: str = DEFAULT_MEMORY
    sandbox_pids: int = 256
    # "none" (local mode). "allowlist" + egress_allowlist is the credentialed-mode
    # hook (Phase 4): only the warehouse host, never huggingface.co.
    network_mode: str = "none"
    egress_allowlist: tuple[str, ...] = ()
    # Grading.
    replay: bool = True  # re-run the submitted pipeline in a fresh namespace (H2)
    hidden_replay: bool = True  # ... and on hidden perturbed data, if a gold exists (H3)
    replay_dbt_timeout: int = 300
    max_artifact_bytes: int = 8 * 1024 * 1024
    grader_timeout_s: float = 900.0
    max_concurrent_replays: int = 4
    # Reward weights.
    w_el: float = 0.3
    w_model: float = 0.6
    w_col: float = 0.1

    def sandbox_limits(self) -> SandboxLimits:
        return SandboxLimits(
            cpus=self.sandbox_cpus, memory=self.sandbox_memory, pids=self.sandbox_pids
        )

    def network_policy(self) -> NetworkPolicy:
        return NetworkPolicy(mode=self.network_mode, allow_hosts=tuple(self.egress_allowlist))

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
            parse_errors=ParseErrorPolicy(
                max_consecutive=self.max_consecutive_parse_errors,
                penalty_per_error=0.0,
                terminal_reward=0.0,
            ),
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


ARTIFACT_EXCLUDES = ["target", "logs", "dbt_packages", ".user.yml", "__pycache__"]
_replay_sems: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _replay_semaphore(n: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if loop not in _replay_sems:
        _replay_sems[loop] = asyncio.Semaphore(n)
    return _replay_sems[loop]


def find_dbt_project(names: Sequence[str]) -> str | None:
    """Folder (relative to /workspace) of the submitted dbt project: the shallowest
    ``elt/**/dbt_project.yml`` (ties broken by name)."""
    found = [n[: -len("/dbt_project.yml")] for n in names if n.endswith("/dbt_project.yml")]
    found = [d for d in found if d == "elt" or d.startswith("elt/")]
    return min(found, key=lambda d: (d.count("/"), d)) if found else None


def submitted_artifacts(files: dict[str, bytes], el_config_path: str) -> dict[str, bytes]:
    """Only what a pipeline consists of: the EL config and the dbt project folder."""
    project = find_dbt_project(list(files))
    return {
        name: data
        for name, data in files.items()
        if name == el_config_path or (project is not None and name.startswith(project + "/"))
    }


def dbt_built_models(
    run_results: bytes | None, manifest: bytes | None, models_schema: str
) -> set[str]:
    """Lower-case table names that a dbt model built successfully in ``models_schema``
    (from ``target/run_results.json`` + ``target/manifest.json`` of the replay run)."""
    try:
        results = json.loads(run_results or b"{}").get("results") or []
        nodes = json.loads(manifest or b"{}").get("nodes") or {}
    except (ValueError, AttributeError):
        return set()
    built: set[str] = set()
    for r in results:
        uid = str(r.get("unique_id", ""))
        node = nodes.get(uid) or {}
        if not uid.startswith("model.") or r.get("status") != "success":
            continue
        if str(node.get("schema", "")).lower() != models_schema.lower():
            continue
        built.add(str(node.get("alias") or node.get("name") or "").lower())
    return built - {""}


class ELTRollout:
    """One rollout: namespace + sandbox + tools + grading."""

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
        self.tools = ELTTools(
            sandbox,
            adapter,
            namespace,
            backend,
            task,
            config.tool_config(),
            refresh_state=self.pull_state,
            on_submit=self.freeze,
        )
        self.last_grade: grader.GradeResult | None = None
        self.artifacts: dict[str, bytes] = {}
        self.freeze_metrics: dict[str, float] = {}
        self._freeze_lock = asyncio.Lock()
        self._frozen = False
        self._cleaned = False

    @property
    def rollout_id(self) -> str:
        return self.namespace.rollout_id

    @staticmethod
    async def _start_sandbox(
        rollout_id: str,
        config: ELTEnvConfig,
        adapter: DestinationAdapter,
        namespace: Namespace,
        files: dict[str, str | bytes],
    ) -> LocalDockerSandbox:
        return await LocalDockerSandbox.create(
            rollout_id,
            image=config.image,
            mounts=adapter.sandbox_mounts(namespace),
            files=files,
            limits=config.sandbox_limits(),
            network=config.network_policy(),
            state_dir=adapter.sandbox_state_dir(namespace),
            state_files=adapter.initial_sandbox_state(namespace),
        )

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
            sandbox = await cls._start_sandbox(rollout_id, config, adapter, namespace, files)
        except BaseException:
            await asyncio.to_thread(adapter.drop_namespace, namespace)
            raise
        return cls(task, config, adapter, backend, namespace, sandbox)

    # --- warehouse state -------------------------------------------------------
    @staticmethod
    async def _pull_state(
        adapter: DestinationAdapter, namespace: Namespace, sandbox: LocalDockerSandbox
    ) -> None:
        state_dir = adapter.sandbox_state_dir(namespace)
        if state_dir is None:
            return
        names = adapter.sandbox_state_names(namespace)
        data = await sandbox.export_tar(names, cwd=state_dir)
        if data is None:
            raise RuntimeError("could not read the warehouse state from the sandbox")
        members = read_tar_members(data, names)
        await asyncio.to_thread(adapter.store_sandbox_state, namespace, members)

    async def pull_state(self) -> None:
        """Refresh the host snapshot of the sandbox-side warehouse (before sql_query)."""
        if not self._frozen:
            await self._pull_state(self.adapter, self.namespace, self.sandbox)

    # --- freezing ----------------------------------------------------------------
    async def freeze(self) -> None:
        """Capture the final state exactly once: SIGSTOP every sandbox process, copy
        out the submitted artifacts and the warehouse state, kill the container.

        Called by ``submit``, by the env-level reward function at episode end and,
        for episodes the env did not see end (parse error, overflow, timeout), by
        :meth:`final_grade`. Grading only reads what was captured here.
        """
        async with self._freeze_lock:
            if self._frozen:
                return
            self._frozen = True
            t0 = time.monotonic()
            suspended = await self.sandbox.suspend()
            tar = await self.sandbox.export_tar(
                ["elt"],
                cwd=WORKDIR,
                exclude=ARTIFACT_EXCLUDES,
                max_bytes=self.config.max_artifact_bytes,
            )
            self.artifacts = submitted_artifacts(read_tar_members(tar), self.backend.config_path)
            state_ok = True
            try:
                await self._pull_state(self.adapter, self.namespace, self.sandbox)
            except Exception as e:
                state_ok = False
                logger.warning("%s: no warehouse snapshot at freeze: %s", self.rollout_id, e)
                # No trustworthy snapshot: grade as if the models database were gone.
                await asyncio.to_thread(self.adapter.store_sandbox_state, self.namespace, {})
            await self.sandbox.stop()
            self.freeze_metrics = {
                "freeze/suspended": float(suspended),
                "freeze/artifacts_ok": float(tar is not None),
                "freeze/state_ok": float(state_ok),
                "time/freeze_s": time.monotonic() - t0,
            }

    async def reward_fn(self, messages: list[Message]) -> tuple[float, dict[str, float]]:
        """Env-level RewardFn, called when the env sees the episode end: freeze now,
        grade later at the group level (:meth:`final_grade`)."""
        await self.freeze()
        return 0.0, {}

    # --- grading -------------------------------------------------------------------
    async def _replay(
        self,
        task: TaskBundle,
        gt: grader.GroundTruth,
        suffix: str,
    ) -> tuple[grader.GradeResult, dict[str, float]]:
        """Re-run only the submitted artifacts in a fresh namespace + sandbox:
        EL with the submitted config (host), then ``dbt run``; grade that state,
        crediting only models the dbt run built."""
        cfg = self.config
        el_path = self.backend.config_path
        project = find_dbt_project(list(self.artifacts))
        info: dict[str, float] = {"has_el_config": float(el_path in self.artifacts)}
        info["has_dbt_project"] = float(project is not None)
        ns = await asyncio.to_thread(self.adapter.create_namespace, f"{self.rollout_id}_{suffix}")
        sandbox: LocalDockerSandbox | None = None
        try:
            files: dict[str, str | bytes] = dict(self.artifacts)
            files[".dbt/profiles.yml"] = yaml.safe_dump(
                self.adapter.dbt_profile_for(ns), sort_keys=False
            )
            sandbox = await self._start_sandbox(ns.rollout_id, cfg, self.adapter, ns, files)
            info["el_ok"] = 0.0
            if el_path in self.artifacts:
                try:
                    text = self.artifacts[el_path].decode(errors="replace")
                    await asyncio.to_thread(self.backend.sync, task, ns, text)
                    info["el_ok"] = 1.0
                except Exception as e:  # the submitted config fails on fresh data
                    logger.info("%s replay %s: EL failed: %s", self.rollout_id, suffix, e)
            run_results = manifest = None
            info["dbt_ok"] = 0.0
            if project is not None:
                res = await sandbox.run_command(
                    # Our profile, not a profiles.yml the agent may have put in the project.
                    f"cd {project} && dbt run --profiles-dir {WORKDIR}/.dbt",
                    timeout=cfg.replay_dbt_timeout,
                )
                info["dbt_ok"] = float(res.exit_code == 0)
                await sandbox.suspend()
                target = read_tar_members(
                    await sandbox.export_tar(
                        [f"{project}/target/run_results.json", f"{project}/target/manifest.json"],
                        cwd=WORKDIR,
                    )
                )
                run_results = target.get(f"{project}/target/run_results.json")
                manifest = target.get(f"{project}/target/manifest.json")
            await sandbox.suspend()
            try:
                await self._pull_state(self.adapter, ns, sandbox)
            except Exception:
                await asyncio.to_thread(self.adapter.store_sandbox_state, ns, {})
            await sandbox.stop()
            built = dbt_built_models(run_results, manifest, ns.models_schema)
            result = await asyncio.to_thread(
                grader.grade,
                self.adapter,
                ns,
                task,
                gt,
                cfg.weights(),
                el_expected=self.backend.expected_fingerprints(task),
                produced_models=built,
            )
            return result, info
        finally:
            if sandbox is not None:
                await sandbox.cleanup()
            await asyncio.to_thread(self.adapter.drop_namespace, ns)

    async def final_grade(self, stop_reason: str | None = None) -> tuple[float, dict[str, float]]:
        """The rollout's final reward and metrics (see module docstring)."""
        cfg = self.config
        await self.freeze()  # no-op if the episode end already froze it
        t0 = time.monotonic()
        gt = await asyncio.to_thread(grader.load_ground_truth, self.task)
        live = await asyncio.to_thread(
            grader.grade,
            self.adapter,
            self.namespace,
            self.task,
            gt,
            cfg.weights(),
            el_expected=self.backend.expected_fingerprints(self.task),
        )
        timings = {"time/grade_live_s": time.monotonic() - t0}

        jobs: dict[str, Any] = {}
        hidden_ran = False
        if cfg.replay:
            jobs["replay"] = (self.task, gt, "rp")
        if cfg.hidden_replay and hidden_data.has_gold(self.task):
            variant = await asyncio.to_thread(hidden_data.hidden_variant, self.task)
            jobs["hidden"] = (variant.task, variant.ground_truth, "hd")
            hidden_ran = True

        async def run(label: str, job: tuple) -> tuple[str, grader.GradeResult, dict]:
            async with _replay_semaphore(cfg.max_concurrent_replays):
                t = time.monotonic()
                result, info = await self._replay(*job)
                info["time_s"] = time.monotonic() - t
                return label, result, info

        t1 = time.monotonic()
        done = await asyncio.gather(*[run(k, v) for k, v in jobs.items()])
        timings["time/replays_s"] = time.monotonic() - t1
        replays = {label: result for label, result, _ in done}
        combined = grader.combine(live, replays, cfg.weights())
        self.last_grade = combined

        submitted = self.tools.stats.submitted
        penalty = 0.0 if submitted else cfg.no_submit_penalty
        reward = combined.reward - penalty
        metrics = dict(combined.metrics)
        metrics["grade"] = combined.reward
        metrics["reward"] = reward
        metrics["penalty/no_submit"] = penalty
        for label, _, info in done:
            for k, v in info.items():
                metrics[f"{label}/{k}"] = v
        if cfg.hidden_replay and not hidden_ran:
            # Official tasks have no gold solution to compute hidden ground truth.
            metrics["hidden_replay/skipped"] = 1.0
        metrics["hidden_replay/ran"] = float(hidden_ran)
        if stop_reason:
            metrics[f"termination/{stop_reason}"] = 1.0
        metrics.update(self.tools.stats.as_metrics())
        metrics.update(self.freeze_metrics)
        timings["time/grade_total_s"] = time.monotonic() - t0
        metrics.update(timings)
        return reward, metrics

    # --- envs -----------------------------------------------------------------
    def initial_messages(self, renderer: Renderer | None = None) -> list[Message]:
        return initial_messages(
            self.task, self.adapter, self.namespace, self.backend, self.tools.all(), renderer
        )

    def message_env(self, reward_fn: RewardFn | None = None) -> AgentToolMessageEnv:
        """Message-level env (no renderer / tokens): used by scripted rollouts.
        Its reward is 0; call :meth:`final_grade` after the episode."""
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
        self._env_rollout: dict[int, ELTRollout] = {}

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_rollouts"] = []
        state["_env_rollout"] = {}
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
        envs = [r.token_env(renderer) for r in self._rollouts]
        self._env_rollout = {id(e): r for e, r in zip(envs, self._rollouts, strict=True)}
        return envs

    @property
    def rollouts(self) -> list[ELTRollout]:
        return list(self._rollouts)

    def rollout_for(self, env: object) -> ELTRollout:
        """The rollout behind an env returned by :meth:`make_envs`."""
        try:
            return self._env_rollout[id(env)]
        except KeyError:
            raise KeyError("env does not belong to this group") from None

    def termination_policy(self) -> TerminationRewardPolicy:
        """Explicitly no clamping (D1): limit-stopped trajectories keep their grade
        (minus the no-submit penalty). Returning a policy also overrides the
        clamping default the training loop applies to Inkling models."""
        return TerminationRewardPolicy(
            zero_reward_on_limit=False, grader_timeout_seconds=self.config.grader_timeout_s
        )

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        """Grade every trajectory on its frozen final state, however it ended."""
        rollouts = [self.rollout_for(e) for e in env_group]
        stops = [getattr(t, "stop_reason", None) for t in trajectory_group]
        results = await asyncio.gather(
            *[r.final_grade(str(s) if s else None) for r, s in zip(rollouts, stops, strict=True)]
        )
        health = group_health_metrics([reward for reward, _ in results])
        out: list[tuple[float, Metrics]] = []
        for reward, metrics in results:
            out.append((reward, {**metrics, **health}))
        return out

    async def cleanup(self) -> None:
        self._env_rollout = {}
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
