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
  A live grade of 0 skips both replays: they can only remove credit.
  Without ``submit`` the reward is the grade minus ``no_submit_penalty``.

Infrastructure errors (Phase 3): a Docker-level failure that the sandbox did not
cause by hitting its limits (see :meth:`LocalDockerSandbox.classify_failure`) is
retried once (exec, freeze, replay). If it fails again the trajectory is marked
``infra_error``: :meth:`ELTEnvGroupBuilder.run` removes it from the group (no
reward, no gradient) and records it as a ``RolloutError("InfraError", ...)``.
A sandbox that hit its limits (fork bomb, disk fill, OOM) keeps its grade.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import random
import time
import uuid
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chz
import yaml
from tinker_cookbook.completers import TokenCompleter
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.renderers.base import Message, Renderer
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.rollout_limits import (
    ParseErrorPolicy,
    RolloutLimits,
    TerminationRewardPolicy,
)
from tinker_cookbook.rl.rollout_presets import RolloutConfig
from tinker_cookbook.rl.rollout_strategy import MinViableGroup, RolloutStrategy
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RLDatasetBuilder,
    RolloutError,
    Trajectory,
    TrajectoryGroup,
)
from tinker_cookbook.tool_use import build_agent_tool_env
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv, RewardFn

from elt_rl import grader, hidden_data, transcripts
from elt_rl.destinations.base import DestinationAdapter, Namespace
from elt_rl.destinations.duckdb_adapter import DuckDBAdapter
from elt_rl.el_backends.base import ExtractLoadBackend
from elt_rl.el_backends.local_loader import LocalLoaderBackend
from elt_rl.el_cache import shared_cache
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


class InfraError(RuntimeError):
    """A Docker / host failure that is not the agent's doing and survived a retry."""


INFRA_ERROR_TYPE = "InfraError"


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
    # hook (Phase 4): only the warehouse host, never huggingface.co. With
    # el_backend="airbyte" (official tasks) the policy is built per namespace
    # instead: the adapter's egress hosts + the rollout's Airbyte guard
    # (elt_rl.official.tasks.credentialed_policy).
    network_mode: str = "none"
    egress_allowlist: tuple[str, ...] = ()
    # Grading.
    replay: bool = True  # re-run the submitted pipeline in a fresh namespace (H2)
    hidden_replay: bool = True  # ... and on hidden perturbed data, if a gold exists (H3)
    replay_dbt_timeout: int = 300
    # Step 5: a credit needs the live grade and every replay to agree, so when the
    # live grade is 0 the replays cannot change the reward: skip them.
    skip_replay_when_live_zero: bool = True
    # Replay EL step that runs in the sandbox (Airbyte: terraform init + apply).
    replay_apply_timeout: int = 900
    max_artifact_bytes: int = 8 * 1024 * 1024
    grader_timeout_s: float = 900.0
    max_concurrent_replays: int = 4
    # Step 5: let replays reuse the raw zone an earlier replay of the identical EL
    # config loaded (local loader only; elt_rl/el_cache.py). Off by default: the
    # local load takes milliseconds, so there is little to save (docs/efficiency.md).
    el_cache: bool = False
    # Airbyte sync jobs one run_sync (or replay) runs at once; 1 = sequential.
    airbyte_job_concurrency: int = 2
    # Groups whose sandboxes run at the same time in one process (Phase 2 D3:
    # 2 groups x 4 + 4 replays <= 12 sandboxes in OrbStack's 8 GiB).
    max_concurrent_groups: int = 2
    # Phase 3: write every trajectory (messages, tool calls, reward breakdown) here.
    transcript_dir: str | None = None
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

    @property
    def credentialed(self) -> bool:
        """Official-task mode: Airbyte EL, per-namespace egress policy (Phase 4B)."""
        return self.el_backend == "airbyte"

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
    if config.destination == "postgres":
        from elt_rl.destinations.postgres_adapter import PostgresAdapter

        return PostgresAdapter()
    raise ValueError(f"unknown destination {config.destination!r}")


def make_backend(config: ELTEnvConfig, adapter: DestinationAdapter) -> ExtractLoadBackend:
    if config.el_backend == "local_loader":
        return LocalLoaderBackend(adapter)
    if config.el_backend == "airbyte":
        from elt_rl.el_backends.airbyte import AirbyteBackend

        return AirbyteBackend(adapter, job_concurrency=config.airbyte_job_concurrency)
    raise ValueError(f"unknown EL backend {config.el_backend!r}")


def new_rollout_id(task_name: str) -> str:
    stem = "".join(ch if ch.isalnum() else "_" for ch in task_name.lower())[:40]
    return f"{stem}_{uuid.uuid4().hex[:10]}"


OFFICIAL_TASK_PREFIX = "official:"


def load_env_task(task_dir: str) -> TaskBundle:
    """A toy / bundle folder, or ``official:<task>`` (an official ELT-Bench task with
    its host-only data attached, see ``elt_rl.official.tasks``)."""
    if task_dir.startswith(OFFICIAL_TASK_PREFIX):
        from elt_rl.official.tasks import load_official_task_with_data

        return load_official_task_with_data(task_dir[len(OFFICIAL_TASK_PREFIX) :])
    return load_task(task_dir)


def render_config(
    config: ELTEnvConfig, task: TaskBundle, adapter: DestinationAdapter, namespace: Namespace
) -> dict[str, Any]:
    """The config.yaml a rollout (or replay) sees."""
    if config.credentialed:
        from elt_rl.official.tasks import render_airbyte_config

        return render_airbyte_config(task, adapter, namespace)
    return adapter.render_task_config(task.config, namespace)


def sandbox_network_policy(
    config: ELTEnvConfig, task: TaskBundle, adapter: DestinationAdapter, namespace: Namespace
) -> NetworkPolicy:
    """Network policy of one sandbox (episode or replay) of ``namespace``."""
    if config.credentialed:
        from elt_rl.official.tasks import credentialed_policy

        return credentialed_policy(task, adapter, namespace)
    policy = config.network_policy()
    if policy.mode == "allowlist":
        hosts = tuple(dict.fromkeys((*policy.allow_hosts, *adapter.egress_hosts())))
        return dataclasses.replace(policy, allow_hosts=hosts)
    return policy


def start_files(
    config: ELTEnvConfig, task: TaskBundle, adapter: DestinationAdapter, namespace: Namespace
) -> dict[str, str | bytes]:
    """What /workspace holds at the start: the task's agent-visible files with the
    rendered config.yaml, our dbt profile and the adapter's files (Snowflake: key)."""
    rendered = render_config(config, task, adapter, namespace)
    files: dict[str, str | bytes] = dict(
        task.agent_visible_files(config_text=yaml.safe_dump(rendered, sort_keys=False))
    )
    files[".dbt/profiles.yml"] = yaml.safe_dump(adapter.dbt_profile_for(namespace), sort_keys=False)
    files.update(adapter.sandbox_files(namespace))
    return files


ARTIFACT_EXCLUDES = [
    "target",
    "logs",
    "dbt_packages",
    ".user.yml",
    "__pycache__",
    ".terraform",  # provider symlinks into the image (credentialed sandbox)
    ".snowflake",  # warehouse key file (credentialed sandbox), never an artifact
]
_semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)


def _loop_semaphore(kind: str, n: int) -> asyncio.Semaphore:
    """One semaphore per event loop and kind (the first caller's ``n`` wins)."""
    per_loop = _semaphores.setdefault(asyncio.get_running_loop(), {})
    if kind not in per_loop:
        per_loop[kind] = asyncio.Semaphore(max(1, n))
    return per_loop[kind]


def _replay_semaphore(n: int) -> asyncio.Semaphore:
    return _loop_semaphore("replay", n)


def find_dbt_project(names: Sequence[str]) -> str | None:
    """Folder (relative to /workspace) of the submitted dbt project: the shallowest
    ``elt/**/dbt_project.yml`` (ties broken by name)."""
    found = [n[: -len("/dbt_project.yml")] for n in names if n.endswith("/dbt_project.yml")]
    found = [d for d in found if d == "elt" or d.startswith("elt/")]
    return min(found, key=lambda d: (d.count("/"), d)) if found else None


def submitted_artifacts(
    files: dict[str, bytes], el_config: str | Callable[[str], bool]
) -> dict[str, bytes]:
    """Only what a pipeline consists of: the EL config (one path, or a predicate such
    as ``backend.is_config_artifact``) and the dbt project folder."""
    is_el = el_config if callable(el_config) else (lambda n: n == el_config)
    project = find_dbt_project(list(files))
    return {
        name: data
        for name, data in files.items()
        if is_el(name) or (project is not None and name.startswith(project + "/"))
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
        self.el_state_text: str | None = None
        self.freeze_metrics: dict[str, float] = {}
        # Set when an infrastructure failure survived its retry (module docstring).
        self.infra_error: str | None = None
        self._freeze_lock = asyncio.Lock()
        self._artifacts_ok = False
        self._state_ok = False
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
        task: TaskBundle,
    ) -> LocalDockerSandbox:
        return await LocalDockerSandbox.create(
            rollout_id,
            image=config.image,
            mounts=adapter.sandbox_mounts(namespace),
            files=files,
            limits=config.sandbox_limits(),
            network=sandbox_network_policy(config, task, adapter, namespace),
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
            files = start_files(config, task, adapter, namespace)
            files.setdefault("elt/.keep", "")
            sandbox = await cls._start_sandbox(rollout_id, config, adapter, namespace, files, task)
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

        If the copy fails, the sandbox decides whose fault it is: the agent's
        (healthy container, or limits hit: state counts as missing, as before)
        or the infrastructure's (retried once, then :attr:`infra_error`).
        """
        async with self._freeze_lock:
            if self._frozen:
                return
            self._frozen = True
            t0 = time.monotonic()
            suspended = await self.sandbox.suspend()
            ok, failure = await self._capture()
            kind = "ok"
            retried = False
            if not ok:
                kind = await self.sandbox.classify_failure()
                if kind == "infra":
                    retried = True
                    logger.warning(
                        "%s: freeze failed (%s), retrying once", self.rollout_id, failure
                    )
                    ok, failure = await self._capture()
                    if not ok and await self.sandbox.classify_failure() == "infra":
                        self.infra_error = f"freeze: {failure}"
                if not ok:
                    logger.warning("%s: freeze incomplete (%s): %s", self.rollout_id, kind, failure)
            if self.sandbox.infra_failures and self.infra_error is None:
                self.infra_error = self.sandbox.infra_failures[-1]
            await self.sandbox.stop()
            self.freeze_metrics = {
                "freeze/suspended": float(suspended),
                "freeze/artifacts_ok": float(self._artifacts_ok),
                "freeze/state_ok": float(self._state_ok),
                "freeze/limit_hit": float(kind == "limits"),
                "freeze/retried": float(retried),
                "time/freeze_s": time.monotonic() - t0,
            }

    async def _capture(self) -> tuple[bool, str | None]:
        """Copy out artifacts + warehouse state. Returns (complete, failure)."""
        failures: list[str] = []
        tar = await self.sandbox.export_tar(
            ["elt"],
            cwd=WORKDIR,
            exclude=ARTIFACT_EXCLUDES,
            max_bytes=self.config.max_artifact_bytes,
        )
        self._artifacts_ok = tar is not None
        members = read_tar_members(tar)
        self.artifacts = submitted_artifacts(members, self.backend.is_config_artifact)
        # Terraform state: not part of the pipeline, but lists the rollout's Airbyte ids
        # for cleanup.
        self.el_state_text = members.get(self.backend.sync_input, b"").decode(errors="replace")
        # An oversized elt/ folder is the agent's doing, not a failure to retry.
        if tar is None and self.sandbox.last_export_error != "too_big":
            failures.append(f"artifacts: {self.sandbox.last_export_error}")
        self._state_ok = True
        try:
            await self._pull_state(self.adapter, self.namespace, self.sandbox)
        except Exception as e:
            self._state_ok = False
            failures.append(f"state: {e} ({self.sandbox.last_export_error})")
            # No trustworthy snapshot: grade as if the models database were gone.
            await asyncio.to_thread(self.adapter.store_sandbox_state, self.namespace, {})
        return not failures, "; ".join(failures) or None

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
        EL with the submitted config, then ``dbt run``; grade that state, crediting
        only models the dbt run built.

        Local loader: the host syncs the submitted ``el_config.yaml``. Airbyte
        (credentialed mode, Phase 4B): the submitted Terraform, moved to the
        replay's name prefix and database (:meth:`ExtractLoadBackend.replay_files`),
        is applied in the replay sandbox (its own egress policy and AirbyteGuard),
        the host syncs the connections in the resulting state, and the replay's
        Airbyte resources are deleted afterwards."""
        cfg = self.config
        backend = self.backend
        project = find_dbt_project(list(self.artifacts))
        info: dict[str, float] = {"has_el_config": float(backend.has_el_config(self.artifacts))}
        info["has_dbt_project"] = float(project is not None)
        t = time.monotonic()
        ns = await asyncio.to_thread(self.adapter.create_namespace, f"{self.rollout_id}_{suffix}")
        info["time_namespace_s"] = time.monotonic() - t
        sandbox: LocalDockerSandbox | None = None
        sync_text: str | None = None
        try:
            files: dict[str, str | bytes] = {}
            if backend.replay_needs_task_files:
                files.update(start_files(cfg, task, self.adapter, ns))
            files.update(backend.replay_files(self.artifacts, self.namespace, ns))
            files[".dbt/profiles.yml"] = yaml.safe_dump(
                self.adapter.dbt_profile_for(ns), sort_keys=False
            )
            files.update(self.adapter.sandbox_files(ns))
            t = time.monotonic()
            sandbox = await self._start_sandbox(ns.rollout_id, cfg, self.adapter, ns, files, task)
            info["time_sandbox_s"] = time.monotonic() - t
            info["el_ok"] = 0.0
            if info["has_el_config"]:
                try:
                    if backend.replay_apply_command:
                        t = time.monotonic()
                        res = await sandbox.run_command(
                            backend.replay_apply_command, timeout=cfg.replay_apply_timeout
                        )
                        info["el_apply_ok"] = float(res.exit_code == 0)
                        info["time_el_apply_s"] = time.monotonic() - t
                        if res.exit_code != 0:
                            raise RuntimeError(f"apply failed: {(res.stdout + res.stderr)[-500:]}")
                        state = read_tar_members(
                            await sandbox.export_tar([backend.sync_input], cwd=WORKDIR)
                        )
                        sync_text = state.get(backend.sync_input, b"").decode(errors="replace")
                    else:
                        sync_text = self.artifacts[backend.config_path].decode(errors="replace")
                    t = time.monotonic()
                    hit = await asyncio.to_thread(
                        backend.replay_sync,
                        task,
                        ns,
                        sync_text,
                        shared_cache() if cfg.el_cache else None,
                    )
                    info["time_el_sync_s"] = time.monotonic() - t
                    info["el_cache_hit"] = float(hit)
                    info["el_ok"] = 1.0
                except Exception as e:  # the submitted config fails on fresh data
                    logger.info("%s replay %s: EL failed: %s", self.rollout_id, suffix, e)
            run_results = manifest = None
            info["dbt_ok"] = 0.0
            if project is not None:
                t = time.monotonic()
                res = await sandbox.run_command(
                    # Our profile, not a profiles.yml the agent may have put in the project.
                    f"cd {project} && dbt run --profiles-dir {WORKDIR}/.dbt",
                    timeout=cfg.replay_dbt_timeout,
                )
                info["dbt_ok"] = float(res.exit_code == 0)
                info["time_dbt_s"] = time.monotonic() - t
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
            if sandbox.infra_failures:
                raise InfraError(f"replay {suffix}: {sandbox.infra_failures[-1]}")
            await sandbox.stop()
            built = dbt_built_models(run_results, manifest, ns.models_schema)
            t = time.monotonic()
            result = await asyncio.to_thread(
                grader.grade,
                self.adapter,
                ns,
                task,
                gt,
                cfg.weights(),
                el_expected=backend.expected_fingerprints(task),
                produced_models=built,
            )
            info["time_grade_s"] = time.monotonic() - t
            return result, info
        finally:
            t = time.monotonic()
            try:
                if sandbox is not None:
                    await sandbox.cleanup()
                await asyncio.to_thread(backend.cleanup_namespace, ns, sync_text)
            finally:
                await asyncio.to_thread(self.adapter.drop_namespace, ns)
            info["time_cleanup_s"] = time.monotonic() - t

    async def final_grade(self, stop_reason: str | None = None) -> tuple[float, dict[str, float]]:
        """The rollout's final reward and metrics (see module docstring)."""
        cfg = self.config
        await self.freeze()  # no-op if the episode end already froze it
        if self.infra_error:
            return self._infra_result(stop_reason)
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
        skip = cfg.skip_replay_when_live_zero and live.reward == 0.0
        if cfg.replay and not skip:
            jobs["replay"] = (self.task, gt, "rp")
        if cfg.hidden_replay and not skip and hidden_data.has_gold(self.task):
            variant = await asyncio.to_thread(hidden_data.hidden_variant, self.task)
            jobs["hidden"] = (variant.task, variant.ground_truth, "hd")
            hidden_ran = True

        async def run(label: str, job: tuple) -> tuple[str, grader.GradeResult, dict]:
            async with _replay_semaphore(cfg.max_concurrent_replays):
                t = time.monotonic()
                try:
                    result, info = await self._replay(*job)
                    info["retried"] = 0.0
                except Exception as e:  # Docker / host trouble: retry once
                    logger.warning("%s replay %s failed (%r), retrying", self.rollout_id, label, e)
                    try:
                        result, info = await self._replay(*job)
                    except Exception as e2:
                        raise InfraError(f"replay {label}: {e2!r}") from e2
                    info["retried"] = 1.0
                info["time_s"] = time.monotonic() - t
                return label, result, info

        t1 = time.monotonic()
        try:
            done = await asyncio.gather(*[run(k, v) for k, v in jobs.items()])
        except InfraError as e:
            self.infra_error = str(e)
            return self._infra_result(stop_reason)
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
        metrics["replay/skipped_live_zero"] = float(skip and cfg.replay)
        if cfg.hidden_replay and not hidden_ran and not skip:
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

    def _infra_result(self, stop_reason: str | None) -> tuple[float, dict[str, float]]:
        """Placeholder result of an ``infra_error`` trajectory: it is removed from
        its group before training (:meth:`ELTEnvGroupBuilder.run`)."""
        logger.warning("%s: infra_error: %s", self.rollout_id, self.infra_error)
        metrics: dict[str, float] = {"infra_error": 1.0, "reward": 0.0}
        if stop_reason:
            metrics[f"termination/{stop_reason}"] = 1.0
        metrics.update(self.tools.stats.as_metrics())
        metrics.update(self.freeze_metrics)
        return 0.0, metrics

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
            try:
                await asyncio.to_thread(
                    self.backend.cleanup_namespace, self.namespace, self.el_state_text or None
                )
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


@dataclass
class RunStats:
    """Process-wide counters the training loop logs (rollouts run in-process)."""

    infra_excluded: int = 0
    groups_dropped_infra: int = 0
    groups_run: int = 0

    def snapshot(self) -> dict[str, float]:
        return {
            "infra_error/excluded_trajectories_total": float(self.infra_excluded),
            "infra_error/dropped_groups_total": float(self.groups_dropped_infra),
            "groups_run_total": float(self.groups_run),
        }


RUN_STATS = RunStats()


def exclude_infra_errors(group: TrajectoryGroup, reasons: Sequence[str | None]) -> TrajectoryGroup:
    """Remove ``infra_error`` trajectories from a graded group.

    A trajectory is excluded if ``reasons[i]`` is set or its metrics carry
    ``infra_error``. Each exclusion becomes a ``RolloutError("InfraError", ...)``
    (the cookbook's ``RolloutErrorCounter`` reports it). The group health metrics
    are recomputed on the kept trajectories. Raises
    :class:`AllTrajectoriesFailedError` (the cookbook drops the group) if none is left.
    """
    flags = [bool(reasons[i]) or bool(m.get("infra_error")) for i, m in enumerate(group.metrics_G)]
    if not any(flags):
        return group
    keep = [i for i, bad in enumerate(flags) if not bad]
    errors = list(group.rollout_errors) + [
        RolloutError(INFRA_ERROR_TYPE, reasons[i] or "infra_error")
        for i, bad in enumerate(flags)
        if bad
    ]
    if not keep:
        raise AllTrajectoriesFailedError(
            f"all {len(flags)} trajectories of the group hit infrastructure errors"
        )
    kept = TrajectoryGroup(
        [group.trajectories_G[i] for i in keep],
        [group.final_rewards_G[i] for i in keep],
        [dict(group.metrics_G[i]) for i in keep],
        rollout_errors=errors,
    )
    health = group_health_metrics(kept.get_total_rewards())
    for m in kept.metrics_G:
        m.update(health)
        m["infra_error/excluded_in_group"] = float(len(flags) - len(keep))
    return kept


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
        batch_index: int | None = None,
    ):
        self.task_dir = task_dir
        self.group_size = group_size
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.config = config or ELTEnvConfig()
        self.batch_index = batch_index
        self._rollouts: list[ELTRollout] = []
        self._env_rollout: dict[int, ELTRollout] = {}
        self._graded: dict[int, tuple[ELTRollout, Env]] = {}

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_rollouts"] = []
        state["_env_rollout"] = {}
        state["_graded"] = {}
        return state

    def make_renderer(self) -> Renderer:
        from tinker_cookbook import model_info, tokenizer_utils
        from tinker_cookbook.renderers import get_renderer

        name = self.renderer_name or model_info.get_recommended_renderer_name(self.model_name)
        return get_renderer(name, tokenizer_utils.get_tokenizer(self.model_name))

    async def make_envs(self) -> Sequence[Env]:
        await self.cleanup()  # a retried group must not keep stale rollouts
        task = load_env_task(self.task_dir)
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

    def rollout_strategy(self) -> RolloutStrategy:
        """Explicit (Phase 3), so the training loop neither wraps this builder (the
        wrapper would bypass :meth:`run`) nor applies the model default: for
        Inkling that is ``MinViableGroup(max_retries=3)``, whose retries call
        :meth:`make_envs` again while siblings still run. Here a trajectory that
        raises is dropped without retry; the group survives with at least half."""
        return MinViableGroup(min_successful=max(1, -(-self.group_size // 2)), max_retries=0)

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
        self._graded = {
            id(t): (r, e) for t, r, e in zip(trajectory_group, rollouts, env_group, strict=True)
        }
        return out

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        """The cookbook's group rollout, bounded by ``max_concurrent_groups``,
        then: write transcripts, drop ``infra_error`` trajectories."""
        async with _loop_semaphore("group", self.config.max_concurrent_groups):
            group = await super().run(policy)
        RUN_STATS.groups_run += 1
        reasons = []
        for t in group.trajectories_G:
            rollout = self._graded.get(id(t), (None, None))[0]
            reasons.append(rollout.infra_error if rollout is not None else None)
        if self.config.transcript_dir:
            try:
                self._write_transcripts(group, reasons)
            except Exception as e:  # transcripts must never fail a training step
                logger.warning("writing transcripts failed: %s", e)
        n_bad = sum(
            bool(r) or bool(m.get("infra_error"))
            for r, m in zip(reasons, group.metrics_G, strict=True)
        )
        RUN_STATS.infra_excluded += n_bad
        try:
            return exclude_infra_errors(group, reasons)
        except AllTrajectoriesFailedError:
            RUN_STATS.groups_dropped_infra += 1
            raise

    def _write_transcripts(self, group: TrajectoryGroup, reasons: list[str | None]) -> None:
        assert self.config.transcript_dir
        task = self.task_name
        totals = group.get_total_rewards()
        records = []
        for i, t in enumerate(group.trajectories_G):
            rollout, env = self._graded.get(id(t), (None, None))
            message_env = getattr(env, "message_env", None)
            records.append(
                transcripts.trajectory_record(
                    task=task,
                    rollout_id=rollout.rollout_id if rollout else "?",
                    index=i,
                    trajectory=t,
                    final_reward=group.final_rewards_G[i],
                    total_reward=totals[i],
                    metrics=dict(group.metrics_G[i]),
                    messages=getattr(message_env, "history", []),
                    infra_error=reasons[i]
                    or ("infra_error" if group.metrics_G[i].get("infra_error") else None),
                )
            )
        batch = f"b{self.batch_index:03d}_" if self.batch_index is not None else ""
        name = f"{batch}{task}_{uuid.uuid4().hex[:8]}"
        transcripts.write_group(self.config.transcript_dir, name, records)

    async def cleanup(self) -> None:
        self._env_rollout = {}
        rollouts, self._rollouts = self._rollouts, []
        results = await asyncio.gather(*[r.cleanup() for r in rollouts], return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                logger.warning("rollout cleanup failed: %s", r)

    def logging_tags(self) -> list[str]:
        return ["elt", self.task_name]

    @property
    def task_name(self) -> str:
        if self.task_dir.startswith(OFFICIAL_TASK_PREFIX):
            return self.task_dir[len(OFFICIAL_TASK_PREFIX) :]
        return Path(self.task_dir).name


class ELTDataset(RLDataset):
    def __init__(self, builders: Sequence[ELTEnvGroupBuilder], batch_size: int):
        self.builders = list(builders)
        self.batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[ELTEnvGroupBuilder]:
        start = index * self.batch_size
        batch = self.builders[start : start + self.batch_size]
        for b in batch:
            b.batch_index = index
        return batch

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
