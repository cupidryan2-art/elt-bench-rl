from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from elt_rl.destinations import DuckDBAdapter
from elt_rl.sandbox.local_docker import DEFAULT_IMAGE

REPO = Path(__file__).resolve().parent.parent
OFFICIAL_REPO = REPO / "refs" / "ELT-Bench"


@pytest.fixture
def adapter(tmp_path: Path) -> DuckDBAdapter:
    a = DuckDBAdapter(tmp_path / "warehouses")
    yield a
    a.cleanup()


def _docker_ready() -> str | None:
    if shutil.which("docker") is None:
        return "docker CLI not found"
    try:
        r = subprocess.run(
            ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, timeout=30
        )
    except Exception as e:  # docker daemon down
        return f"docker unavailable: {e}"
    if r.returncode != 0:
        return f"sandbox image {DEFAULT_IMAGE} missing: run `make sandbox-image`"
    return None


def _tinker_key_missing() -> str | None:
    from elt_rl.tinker_setup import load_api_key

    return None if load_api_key() else "TINKER_API_KEY not set (env or .env)"


def pytest_collection_modifyitems(config, items):
    reason = None
    checked = False
    tinker_reason: str | None = None
    tinker_checked = False
    for item in items:
        if "tinker" in item.keywords:
            if not tinker_checked:
                tinker_reason, tinker_checked = _tinker_key_missing(), True
            if tinker_reason:
                item.add_marker(pytest.mark.skip(reason=tinker_reason))
        if "integration" in item.keywords or "offline_rl" in item.keywords:
            if not checked:
                reason, checked = _docker_ready(), True
            if reason:
                item.add_marker(pytest.mark.skip(reason=reason))


def run(coro):
    return asyncio.run(coro)
