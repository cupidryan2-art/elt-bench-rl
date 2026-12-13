"""Agent tools in tinker-cookbook's ``@tool`` format.

bash / read_file / write_file act inside the rollout's sandbox only. run_sync and
sql_query run on the host but are confined to the rollout's namespace (the EL
backend writes only the raw schema; sql_query is statically checked and runs on a
read-only connection without filesystem access). Every output is truncated to
``max_output_chars``.

Hooks: ``refresh_state`` runs before each sql_query (pull the sandbox-side
warehouse snapshot); ``on_submit`` runs when the agent submits (freeze the
sandbox at once, so nothing can change after submit).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any

from tinker_cookbook.sandbox import SandboxInterface
from tinker_cookbook.tool_use import ToolResult, simple_tool_result, tool
from tinker_cookbook.tool_use.types import Tool

from elt_rl.destinations.base import DestinationAdapter, Namespace, ReadOnlyViolation
from elt_rl.el_backends.base import ELConfigError, ExtractLoadBackend
from elt_rl.tasks.loader import TaskBundle
from elt_rl.truncation import DEFAULT_MAX_OUTPUT_CHARS, truncate_text

WORKDIR = "/workspace"


@dataclass(frozen=True)
class ToolConfig:
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    command_timeout: int = 120
    sql_max_rows: int = 50
    sql_timeout_s: float = 30.0


@dataclass
class ToolStats:
    calls: dict[str, int] = field(default_factory=dict)
    syncs_ok: int = 0
    submitted: bool = False

    def bump(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1

    def as_metrics(self) -> dict[str, float]:
        m = {f"tools/{k}": float(v) for k, v in self.calls.items()}
        m["tools/syncs_ok"] = float(self.syncs_ok)
        m["submitted"] = float(self.submitted)
        return m


def format_rows(columns: list[str], rows: list[tuple[Any, ...]], truncated: bool) -> str:
    def cell(v: Any) -> str:
        return "NULL" if v is None else str(v)

    lines = ["\t".join(columns)] + ["\t".join(cell(v) for v in r) for r in rows]
    footer = f"({len(rows)} rows{', more rows not shown' if truncated else ''})"
    return "\n".join([*lines, footer])


class ELTTools:
    """The six tools of one rollout. Construct once per rollout."""

    def __init__(
        self,
        sandbox: SandboxInterface,
        adapter: DestinationAdapter,
        namespace: Namespace,
        backend: ExtractLoadBackend,
        task: TaskBundle,
        config: ToolConfig | None = None,
        refresh_state: Callable[[], Awaitable[None]] | None = None,
        on_submit: Callable[[], Awaitable[None]] | None = None,
    ):
        self._refresh_state = refresh_state
        self._on_submit = on_submit
        self._sandbox = sandbox
        self._adapter = adapter
        self._namespace = namespace
        self._backend = backend
        self._task = task
        self.config = config or ToolConfig()
        self.stats = ToolStats()

    def _out(self, text: str) -> str:
        return truncate_text(text, self.config.max_output_chars)

    def _result(self, text: str, **kwargs: Any) -> ToolResult:
        return simple_tool_result(self._out(text), **kwargs)

    @tool
    async def bash(
        self, command: Annotated[str, "Shell command to run (bash -c) in /workspace."]
    ) -> ToolResult:
        """Run a shell command in your sandbox (no network). Returns exit code, stdout, stderr."""
        self.stats.bump("bash")
        r = await self._sandbox.run_command(
            command,
            workdir=WORKDIR,
            timeout=self.config.command_timeout,
            max_output_bytes=self.config.max_output_chars * 4,
        )
        text = f"exit_code: {r.exit_code}\nstdout:\n{r.stdout}"
        if r.stderr:
            text += f"\nstderr:\n{r.stderr}"
        return self._result(text)

    @tool
    async def read_file(
        self, path: Annotated[str, "File path (absolute, or relative to /workspace)."]
    ) -> ToolResult:
        """Read a text file from your sandbox."""
        self.stats.bump("read_file")
        r = await self._sandbox.read_file(path, max_bytes=self.config.max_output_chars * 4)
        if r.exit_code != 0:
            return self._result(f"error reading {path}: {r.stderr.strip()}")
        return self._result(r.stdout)

    @tool
    async def write_file(
        self,
        path: Annotated[str, "File path (absolute, or relative to /workspace)."],
        content: Annotated[str, "Full file content."],
    ) -> ToolResult:
        """Create or overwrite a text file in your sandbox (parent folders are created)."""
        self.stats.bump("write_file")
        r = await self._sandbox.write_file(path, content)
        if r.exit_code != 0:
            return self._result(f"error writing {path}: {r.stderr.strip()}")
        return self._result(f"wrote {len(content)} chars to {path}")

    @tool
    async def run_sync(self) -> ToolResult:
        """Run the extract-load sync described by your EL config file (see documentation/).

        Loads each configured source table into the raw schema of your warehouse.
        """
        self.stats.bump("run_sync")
        path = f"{WORKDIR}/{self._backend.sync_input}"
        r = await self._sandbox.read_file(path, max_bytes=4 * 1024 * 1024)
        if r.exit_code != 0:
            err = r.stderr.strip()
            return self._result(f"sync failed: cannot read EL config {path}: {err}")
        try:
            report = await asyncio.to_thread(
                self._backend.sync, self._task, self._namespace, r.stdout
            )
        except ELConfigError as e:
            return self._result(f"sync failed: {e}")
        except Exception as e:  # e.g. warehouse file locked by a process in the sandbox
            return self._result(f"sync failed: {type(e).__name__}: {e}")
        self.stats.syncs_ok += 1
        return self._result(report.summary())

    @tool
    async def sql_query(
        self, sql: Annotated[str, "One read-only SQL query (SELECT / WITH / DESCRIBE)."]
    ) -> ToolResult:
        """Run one read-only SQL query against your warehouse. Results are row-limited."""
        self.stats.bump("sql_query")
        if self._refresh_state is not None:
            try:
                await self._refresh_state()
            except Exception as e:
                return self._result(f"query failed: cannot read your warehouse: {e}")
        try:
            res = await asyncio.to_thread(
                self._adapter.run_readonly_sql,
                self._namespace,
                sql,
                self.config.sql_max_rows,
                self.config.sql_timeout_s,
            )
        except ReadOnlyViolation as e:
            return self._result(f"rejected: {e}")
        except Exception as e:
            return self._result(f"query failed: {type(e).__name__}: {e}")
        return self._result(format_rows(res.columns, res.rows, res.truncated))

    @tool
    async def submit(self) -> ToolResult:
        """Finish the task. Call this once the raw tables and all data models are built."""
        self.stats.bump("submit")
        self.stats.submitted = True
        if self._on_submit is not None:
            await self._on_submit()
        return simple_tool_result("submitted", should_stop=True)

    def all(self) -> list[Tool]:
        return [
            self.bash,
            self.read_file,
            self.write_file,
            self.run_sync,
            self.sql_query,
            self.submit,
        ]
