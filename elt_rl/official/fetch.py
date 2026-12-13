"""Fetch the data of ONE official ELT-Bench task (never the full setup).

What the official ``setup/elt_setup.sh`` does for all 100 tasks (download three
zips, 4.5 GB; load Postgres / Mongo / S3; start the REST API), this module does
for a single task, and only for the source kinds that task uses:

* ``custom_api`` tables: the CSVs the REST API serves (``elt-docker/rest_api/app.py``
  reads ``./data/<task>/<table>.csv``). They live in ``data_api.zip`` on Google
  Drive (122 MB); we read only the zip's central directory and the task's members
  with HTTP range requests, so a few KB are downloaded instead of the whole zip.
* ``flat_files``: public URLs that Airbyte downloads at sync time. We download a
  reference copy (never served to anyone) to compute the expected raw content.
* Ground truth: ``gt_snowflake/<task>/*.csv`` from the public Hugging Face dataset
  ``tttjjj/elt_bench``, written to the host-only ``_private/ground_truth/`` folder.

Downloaded bytes are untrusted: member names are checked against the expected
``data/<task>/<table>.csv`` names, nothing is executed, and only CSV text is written.

Layout (default root: ``<repo>/data/official``, gitignored)::

    <root>/<task>/sources/api/<table>.csv        served by our elt-api container
    <root>/<task>/sources/files/<table>.csv      reference copy of flat files
    <root>/<task>/_private/ground_truth/<model>.csv
    <root>/<task>/_private/expected_row_counts.json
    <root>/<task>/_private/fetch_manifest.json   sha256 + sizes + bytes downloaded
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import struct
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from elt_rl.tasks.loader import TaskBundle

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_API_ZIP_ID = "1-Gv5g_Yg_YrR-NxH4s2tSEK3VhJQc2Q0"  # E:setup/elt_setup.sh:L15 (data_api.zip)
GDRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
HF_GT_URL = (
    "https://huggingface.co/datasets/tttjjj/elt_bench/resolve/main/gt_{wh}/{task}/{model}.csv"
)
USER_AGENT = "elt-rl-fetch/0.1"
_DRIVE_ID = re.compile(r"[?&]id=([A-Za-z0-9_-]{10,})")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_]+$")


def default_root() -> Path:
    return Path(os.environ.get("ELT_RL_OFFICIAL_DATA", REPO_ROOT / "data" / "official"))


def task_dir(task: str, root: Path | None = None) -> Path:
    if not _SAFE_NAME.match(task):
        raise ValueError(f"bad task name {task!r}")
    return (root or default_root()) / task


def _request(url: str, range_: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if range_ is not None:
        headers["Range"] = f"bytes={range_[0]}-{range_[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        if range_ is not None and resp.status != 206:
            raise RuntimeError(f"server ignored the Range header ({resp.status}) for {url}")
        return resp.read()


@dataclass
class RangeReader:
    """Reads parts of a remote file with HTTP range requests and counts the bytes."""

    url: str
    size: int = 0
    downloaded: int = 0

    def __post_init__(self) -> None:
        req = urllib.request.Request(
            self.url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            m = re.match(r"bytes 0-0/(\d+)", resp.headers.get("Content-Range", ""))
            if resp.status != 206 or not m:
                raise RuntimeError(f"no range support for {self.url}")
            self.size = int(m.group(1))
            self.downloaded += len(resp.read())

    def read(self, start: int, length: int) -> bytes:
        data = _request(self.url, (start, start + length - 1))
        self.downloaded += len(data)
        if len(data) != length:
            raise RuntimeError(f"short range read: {len(data)} != {length}")
        return data


def _central_directory(r: RangeReader) -> list[tuple[str, int, int, int, int]]:
    """(name, compress_type, compressed_size, file_size, local_header_offset) per member.
    Handles ZIP64 end-of-central-directory records."""
    tail = r.read(max(0, r.size - 65_557), min(r.size, 65_557))
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("end of central directory not found")
    _, _, _, _, n, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[eocd : eocd + 22])
    if cd_off == 0xFFFFFFFF or n == 0xFFFF:
        loc = tail.rfind(b"PK\x06\x07")
        (z64_off,) = struct.unpack("<Q", tail[loc + 8 : loc + 16])
        z64 = r.read(z64_off, 56)
        n, cd_size, cd_off = struct.unpack("<QQQ", z64[32:56])
    cd = r.read(cd_off, cd_size)
    out, p = [], 0
    for _ in range(n):
        (sig, _, _, _, method, _, _, _, csize, usize, nlen, xlen, clen, _, _, _, off) = (
            struct.unpack("<IHHHHHHIIIHHHHHII", cd[p : p + 46])
        )
        if sig != 0x02014B50:
            raise RuntimeError("bad central directory entry")
        name = cd[p + 46 : p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen : p + 46 + nlen + xlen]
        if 0xFFFFFFFF in (csize, usize, off):  # ZIP64 extended information
            q = 0
            while q + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[q : q + 4])
                if hid == 1:
                    vals = list(struct.unpack(f"<{hlen // 8}Q", extra[q + 4 : q + 4 + hlen]))
                    if usize == 0xFFFFFFFF:
                        usize = vals.pop(0)
                    if csize == 0xFFFFFFFF:
                        csize = vals.pop(0)
                    if off == 0xFFFFFFFF:
                        off = vals.pop(0)
                q += 4 + hlen
        out.append((name, method, csize, usize, off))
        p += 46 + nlen + xlen + clen
    return out


def _member_bytes(r: RangeReader, method: int, csize: int, usize: int, off: int) -> bytes:
    hdr = r.read(off, 30)
    nlen, xlen = struct.unpack("<HH", hdr[26:30])
    raw = r.read(off + 30 + nlen + xlen, csize) if csize else b""
    if method == zipfile.ZIP_STORED:
        data = raw
    elif method == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f"unsupported compression {method}")
    if len(data) != usize:
        raise RuntimeError("size mismatch after decompression")
    return data


def _csv_rows(data: bytes) -> int:
    return sum(1 for _ in csv.reader(io.StringIO(data.decode("utf-8")))) - 1


def _write(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@dataclass
class FetchReport:
    task: str
    files: list[dict] = field(default_factory=list)
    row_counts: dict[str, int] = field(default_factory=dict)
    bytes_downloaded: int = 0


def expected_row_counts(elt_bench_repo: Path, task: str) -> dict[str, int]:
    """Raw-table row counts the official stage 1 expects (E:evaluation/table.json)."""
    table = json.loads((elt_bench_repo / "evaluation" / "table.json").read_text())
    if task not in table:
        raise KeyError(f"{task} not in evaluation/table.json")
    return {k: int(v) for k, v in table[task].items()}


def stage1_stats_mismatches(
    elt_bench_repo: Path, task: str, table: str, csv_path: Path, warehouse: str = "snowflake"
) -> list[str]:
    """Compare a source CSV with the per-column stats the paper's stored stage-1 check
    recorded for the loaded raw table (E:evaluation/stage1_reference/<wh>.json):
    non-null and distinct counts, numeric sums, text total length and min / max.
    Returns human-readable mismatches (empty = consistent)."""
    ref = json.loads(
        (elt_bench_repo / "evaluation" / "stage1_reference" / f"{warehouse}.json").read_text()
    )["tables"][task][table]
    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {c.lower(): c for c in (rows[0].keys() if rows else [])}
    problems = []
    if len(rows) != ref["rows"]:
        problems.append(f"{table}: rows {len(rows)} != {ref['rows']}")
    for col, typ in ref["columns"]:
        stats = ref["column_stats"][col]
        values = [r[cols[col.lower()]] for r in rows if r[cols[col.lower()]] != ""]
        got: dict[str, object] = {"non_null": len(values), "distinct": len(set(values))}
        if typ in ("FLOAT", "NUMBER") or typ.startswith("NUMBER"):
            got["distinct"] = len({float(v) for v in values})
            got["sum"] = float(sum(float(v) for v in values))
        else:
            got["total_length"] = sum(len(v) for v in values)
            got["min"], got["max"] = min(values), max(values)
        for k, v in got.items():
            if k in stats and stats[k] != v:
                problems.append(f"{table}.{col}: {k} {v!r} != {stats[k]!r}")
    return problems


def fetch_task(
    task: TaskBundle,
    elt_bench_repo: Path,
    root: Path | None = None,
    warehouse: str = "snowflake",
    with_ground_truth: bool = True,
) -> FetchReport:
    """Download the sources (and ground truth) of one official task; verify row counts."""
    out = task_dir(task.name, root)
    report = FetchReport(task=task.name)
    expected = expected_row_counts(elt_bench_repo, task.name)

    api_tables = [t.name for t in task.source_tables if t.source_type == "custom_api"]
    if api_tables:
        r = RangeReader(GDRIVE_URL.format(id=DATA_API_ZIP_ID))
        members = {
            name: rest
            for name, *rest in _central_directory(r)
            if re.fullmatch(rf"(?:[^/]+/)*{re.escape(task.name)}/[^/]+\.csv", name)
        }
        for table in api_tables:
            if not _SAFE_NAME.match(table):
                raise ValueError(f"bad table name {table!r}")
            hits = [n for n in members if n.rsplit("/", 1)[-1] == f"{table}.csv"]
            if len(hits) != 1:
                raise RuntimeError(f"{table}.csv: expected one zip member, found {hits}")
            data = _member_bytes(r, *members[hits[0]])
            info = _write(out / "sources" / "api" / f"{table}.csv", data)
            info["zip_member"] = hits[0]
            report.files.append(info)
            report.row_counts[table] = _csv_rows(data)
        report.bytes_downloaded += r.downloaded

    for t in task.source_tables:
        if t.source_type != "flat_files":
            continue
        m = _DRIVE_ID.search(t.path or "")
        url = GDRIVE_URL.format(id=m.group(1)) if m else str(t.path)
        data = _request(url)
        report.bytes_downloaded += len(data)
        info = _write(out / "sources" / "files" / f"{t.name}.csv", data)
        info["url"] = t.path
        report.files.append(info)
        report.row_counts[t.name] = _csv_rows(data)

    got = report.row_counts
    mismatch = {k: (got.get(k), v) for k, v in expected.items() if got.get(k) != v}
    if mismatch:
        raise RuntimeError(f"row counts differ from evaluation/table.json: {mismatch}")

    private = out / "_private"
    private.mkdir(parents=True, exist_ok=True)
    (private / "expected_row_counts.json").write_text(json.dumps(expected, indent=2) + "\n")
    if with_ground_truth:
        for model in task.model_names:
            data = _request(HF_GT_URL.format(wh=warehouse, task=task.name, model=model))
            report.bytes_downloaded += len(data)
            info = _write(private / "ground_truth" / f"{model}.csv", data)
            info["ground_truth_rows"] = _csv_rows(data)
            report.files.append(info)
    manifest = {
        "task": task.name,
        "files": report.files,
        "row_counts": report.row_counts,
        "bytes_downloaded": report.bytes_downloaded,
    }
    (private / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return report
