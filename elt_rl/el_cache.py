"""Cache of EL results for grading replays (Step 5, docs/efficiency.md).

A replay loads the sources with the submitted EL config into a fresh, empty raw
zone. Trajectories of one group usually submit the same EL config, so the same
load is repeated. This cache keeps the raw zone a replay produced and copies it
into a later replay's raw zone instead of loading again.

Why a hit cannot change a grade:

* **Only the grader fills it.** Entries are stored by the replay's own sync, on a
  fresh namespace. The agent's ``run_sync`` never reads or writes the cache, and
  the cache is a private host directory that no sandbox mounts. The index lives in
  memory, so a file that appears in that directory is not an entry.
* **The key covers everything the load depends on**: the validated streams
  (source, destination table, sync mode), the bytes, name and format of every
  source file, and the loader and DuckDB versions. Different streams or different
  data (the hidden variant) give a different key.
* **The entry is re-hashed before use**; a changed or missing file is a miss.
* **It changes only how the raw zone is filled.** dbt still runs in a fresh
  sandbox, and the grader still compares the raw tables with fingerprints it
  computes from the source files, not from the cache.

Entries live for one process, so a code change cannot meet an old entry. Only
the local loader has a key (``LocalLoaderBackend.replay_cache_key``); Airbyte
replays are never cached (docs/efficiency.md says why).
"""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class ELResultCache:
    """Key -> a private copy of a raw-zone database file. Thread-safe."""

    def __init__(self, root: str | Path | None = None):
        if root is None:
            root = tempfile.mkdtemp(prefix="elt_rl_el_cache_")
            atexit.register(shutil.rmtree, root, ignore_errors=True)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, tuple[Path, str]] = {}  # key -> (file, sha256)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, key: str) -> Path | None:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return None
        path, digest = entry
        try:
            if file_sha256(path) == digest:
                return path
        except OSError:
            pass
        with self._lock:
            self._entries.pop(key, None)
        return None

    def store(self, key: str, source: str | Path) -> None:
        """Copy ``source`` in as the result for ``key`` (atomic; the last writer wins)."""
        path = self.root / f"{key}.duckdb"
        tmp = self.root / f".{uuid.uuid4().hex}.tmp"
        try:
            shutil.copyfile(source, tmp)
            digest = file_sha256(tmp)
            tmp.chmod(0o400)
            with self._lock:
                os.replace(tmp, path)
                self._entries[key] = (path, digest)
        finally:
            tmp.unlink(missing_ok=True)


_shared: ELResultCache | None = None
_shared_lock = threading.Lock()


def shared_cache() -> ELResultCache:
    """The process-wide cache the env uses when ``ELTEnvConfig.el_cache`` is set."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = ELResultCache()
        return _shared
