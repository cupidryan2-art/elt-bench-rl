"""Tool behavior with a fake in-memory sandbox (no Docker)."""

from __future__ import annotations

import asyncio
import json

from tinker_cookbook.sandbox.sandbox_interface import SandboxResult
from tinker_cookbook.tool_use.types import ToolInput

from elt_rl.el_backends import LocalLoaderBackend
from elt_rl.tasks import load_toy_task
from elt_rl.tools import ELTTools, ToolConfig
from elt_rl.truncation import CappedBuffer, truncate_text


class FakeSandbox:
    def __init__(self, stdout: str = ""):
        self.files: dict[str, str] = {}
        self.stdout = stdout

    @property
    def sandbox_id(self) -> str:
        return "fake"

    async def send_heartbeat(self, timeout: int = 30) -> None:
        pass

    async def run_command(self, command, workdir=None, timeout=60, max_output_bytes=None):
        out = self.stdout
        if max_output_bytes is not None:
            buf = CappedBuffer(max_output_bytes)
            buf.feed(out.encode())
            out = buf.text()
        return SandboxResult(stdout=out, stderr="", exit_code=0)

    async def read_file(self, path, max_bytes=None, timeout=60):
        path = path.removeprefix("/workspace/")
        if path not in self.files:
            return SandboxResult(stdout="", stderr="No such file", exit_code=1)
        return SandboxResult(stdout=self.files[path], stderr="", exit_code=0)

    async def write_file(self, path, content, executable=False, timeout=60):
        self.files[path.removeprefix("/workspace/")] = content
        return SandboxResult(stdout="", stderr="", exit_code=0)

    async def cleanup(self) -> None:
        pass


def make_tools(adapter, stdout="", max_chars=500):
    task = load_toy_task("bookstore")
    ns = adapter.create_namespace("tools")
    sb = FakeSandbox(stdout)
    tools = ELTTools(
        sb, adapter, ns, LocalLoaderBackend(adapter), task, ToolConfig(max_output_chars=max_chars)
    )
    return tools, sb, ns


def call(tool, **args) -> tuple[str, bool]:
    res = asyncio.run(tool.run(ToolInput(arguments=args, call_id="c1")))
    return res.messages[0]["content"], res.should_stop


def test_truncate_text_head_and_tail():
    s = "A" * 1000 + "B" * 1000
    t = truncate_text(s, 300)
    assert len(t) <= 300 and t.startswith("A") and t.endswith("B") and "truncated" in t
    assert truncate_text("short", 300) == "short"


def test_capped_buffer_bounded():
    buf = CappedBuffer(100)
    for _ in range(1000):
        buf.feed(b"x" * 1000)
    assert buf.total == 1_000_000 and len(buf.head) == 100 and len(buf.tail) <= 50
    assert len(buf.text()) <= 100


def test_every_tool_output_is_truncated(adapter):
    tools, sb, _ns = make_tools(adapter, stdout="y\n" * 100_000, max_chars=500)
    out, _ = call(tools.bash, command="yes")
    assert len(out) <= 500 and "truncated" in out
    sb.files["big.txt"] = "z" * 10_000
    out, _ = call(tools.read_file, path="big.txt")
    assert len(out) <= 500
    sb.files["elt/el_config.yaml"] = "streams:\n  - source: orders\n    sync_mode: overwrite\n"
    call(tools.run_sync)
    out, _ = call(tools.sql_query, sql="select * from raw.orders")
    assert len(out) <= 500


def test_sql_query_tool_rejects_writes(adapter):
    tools, sb, ns = make_tools(adapter, max_chars=2000)
    sb.files["elt/el_config.yaml"] = "streams:\n  - source: books\n    sync_mode: overwrite\n"
    out, _ = call(tools.run_sync)
    assert "books -> books (overwrite): loaded 8 rows" in out
    for sql in ["drop table raw.books", "insert into raw.books select * from raw.books"]:
        out, _ = call(tools.sql_query, sql=sql)
        assert out.startswith("rejected:")
    assert adapter.row_count(ns, "raw", "books") == 8
    out, _ = call(tools.sql_query, sql="select count(*) as n from raw.books")
    assert out.splitlines()[:2] == ["n", "8"]


def test_run_sync_errors_are_tool_output(adapter):
    tools, sb, _ = make_tools(adapter, max_chars=2000)
    out, _ = call(tools.run_sync)
    assert out.startswith("sync failed: cannot read EL config")
    sb.files["elt/el_config.yaml"] = "streams:\n  - source: nope\n    sync_mode: overwrite\n"
    out, _ = call(tools.run_sync)
    assert "unknown source" in out


def test_submit_stops(adapter):
    tools, _, _ = make_tools(adapter)
    _out, stop = call(tools.submit)
    assert stop and tools.stats.submitted


def test_tool_specs_are_valid_json_schema(adapter):
    tools, _, _ = make_tools(adapter)
    names = [t.name for t in tools.all()]
    assert names == ["bash", "read_file", "write_file", "run_sync", "sql_query", "submit"]
    for t in tools.all():
        json.dumps(t.to_spec())
        assert t.description
