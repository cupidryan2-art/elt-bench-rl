"""Hidden source data for anti-hardcoding replays (Phase 2, H3).

For a task with a gold solution (toy tasks), :func:`hidden_variant` builds a
perturbed copy of the source files that the agent never sees: same tables,
columns and formats; values changed, some rows removed and some added. The seed
is derived from the task name, so the variant is deterministic per task.

Ground truth for the variant comes from running the gold solution on it,
host-side, in a scratch in-memory DuckDB (``{{ ref('m') }}`` -> ``analytics.m``,
models in dependency order). Both the files and the ground truth are cached
under ``$ELT_RL_CACHE_DIR`` (default ``<tmp>/elt_rl_cache``), keyed by a hash of
the inputs. Nothing here is ever copied or mounted into a sandbox.

Perturbation rules, per column, inferred from the visible values:

* key column (the first column, if its values are unique): kept for kept rows,
  fresh values (same pattern, e.g. ``ST05``) for added rows;
* foreign keys (a column named like another table's key column): values drawn
  from that table's perturbed keys, so joins still match most of the time;
* numbers: scaled by a random factor (floats keep their decimals, non-negative
  columns stay non-negative); booleans flipped sometimes; dates / timestamps
  shifted; other strings replaced by another value of the same column sometimes;
* NULLs stay NULL; a nullable column gets a few new NULLs.

A variant is accepted only if every gold model's output differs from the
visible ground truth (otherwise a hardcoded model would pass); the seed is
bumped deterministically until that holds.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

from elt_rl import grader
from elt_rl.destinations.base import TableData
from elt_rl.el_backends.local_loader import source_reader
from elt_rl.tasks.loader import TaskBundle

PERTURB_VERSION = 2
MAX_SEED_TRIES = 20
_REF_RE = re.compile(r"\{\{\s*ref\(\s*['\"](\w+)['\"]\s*\)\s*\}\}")
_ID_PATTERN = re.compile(r"^(\D*)(\d+)$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}$")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d+\.\d+$")


def cache_root() -> Path:
    env = os.environ.get("ELT_RL_CACHE_DIR")
    return Path(env) if env else Path(tempfile.gettempdir()) / "elt_rl_cache"


@dataclass(frozen=True)
class HiddenVariant:
    task: TaskBundle  # same task, source files read from the perturbed copy
    ground_truth: grader.GroundTruth
    seed: int
    path: Path


# ---------------------------------------------------------------------------
# reading / writing source files without changing their formatting
# ---------------------------------------------------------------------------


@dataclass
class _Table:
    name: str
    fmt: str  # csv | jsonl
    columns: list[str]
    rows: list[dict[str, Any]]  # csv: str | None ; jsonl: json values


def _read_table(path: Path, name: str, fmt: str) -> _Table:
    if fmt == "csv":
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            cols = list(reader.fieldnames or [])
            rows = [{c: (None if r[c] == "" else r[c]) for c in cols} for r in reader]
        return _Table(name, "csv", cols, rows)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    cols: list[str] = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    return _Table(name, "jsonl", cols, rows)


def _write_table(t: _Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if t.fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(t.columns)
        for r in t.rows:
            w.writerow(["" if r.get(c) is None else r[c] for c in t.columns])
        path.write_text(buf.getvalue())
    else:
        path.write_text(
            "".join(json.dumps({c: r.get(c) for c in t.columns}) + "\n" for r in t.rows)
        )


# ---------------------------------------------------------------------------
# column kinds and value perturbation
# ---------------------------------------------------------------------------


def _kind(values: list[Any]) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "null"
    if all(isinstance(v, bool) for v in vals):
        return "bool"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        return "int"
    if all(isinstance(v, int | float) and not isinstance(v, bool) for v in vals):
        return "float"
    strs = [str(v) for v in vals]
    if all(s.lower() in ("true", "false") for s in strs):
        return "bool"
    if all(_INT_RE.match(s) and not (len(s) > 1 and s.startswith("0")) for s in strs):
        return "int"
    if all(_INT_RE.match(s) or _FLOAT_RE.match(s) for s in strs):
        return "float"
    if all(_DATE_RE.match(s) for s in strs):
        return "date"
    if all(_TS_RE.match(s) for s in strs):
        return "timestamp"
    return "string"


def _decimals(values: list[Any]) -> int:
    d = 0
    for v in values:
        if v is None:
            continue
        s = repr(v) if isinstance(v, float) else str(v)
        if "." in s:
            d = max(d, len(s.split(".", 1)[1]))
    return max(d, 1)


class _ColumnPerturber:
    def __init__(self, table: _Table, col: str, rng: random.Random):
        self.col = col
        self.rng = rng
        self.values = [r.get(col) for r in table.rows]
        self.kind = _kind(self.values)
        self.json = table.fmt == "jsonl"
        non_null = [v for v in self.values if v is not None]
        self.nullable = len(non_null) < len(self.values)
        self.non_negative = (
            all(float(v) >= 0 for v in non_null)
            if self.kind
            in (
                "int",
                "float",
            )
            else True
        )
        self.decimals = _decimals(self.values) if self.kind == "float" else 0
        self.pool = sorted({str(v) for v in non_null}) if self.kind == "string" else []

    def coerce(self, v: Any) -> Any:
        """A value from another table (foreign key) in this column's representation."""
        if v is None or not self.json:
            return None if v is None else str(v)
        if self.kind == "int":
            return int(v)
        if self.kind == "float":
            return float(v)
        return str(v)

    def _emit(self, v: Any) -> Any:
        """Format a new value like the column's existing values."""
        if self.json:
            return v
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, float):
            return f"{v:.{self.decimals}f}"
        return str(v)

    def perturb(self, v: Any) -> Any:
        rng = self.rng
        if v is None:
            return None
        if self.nullable and rng.random() < 0.1:
            return None
        k = self.kind
        if k == "bool":
            b = v if isinstance(v, bool) else str(v).lower() == "true"
            return self._emit(not b if rng.random() < 0.35 else b)
        if k == "int":
            x = int(v)
            x = x + rng.choice([-2, -1, 1, 1, 2, 3]) if rng.random() < 0.7 else x
            if self.non_negative:
                x = max(x, 0)
            return self._emit(x)
        if k == "float":
            x = float(v) * rng.uniform(0.6, 1.4)
            return self._emit(round(x, self.decimals))
        if k == "date":
            d = date.fromisoformat(str(v)) + timedelta(days=rng.randint(-9, 9))
            return d.isoformat()
        if k == "timestamp":
            s = str(v)
            ts = datetime.fromisoformat(s.replace("T", " "))
            ts += timedelta(minutes=rng.randint(-600, 600))
            return ts.isoformat(sep="T" if "T" in s else " ")
        if k == "string" and len(self.pool) > 1 and rng.random() < 0.3:
            return rng.choice(self.pool)
        return v


def _new_key(existing: list[Any], json_values: bool) -> Any:
    """A fresh key with the same pattern as the existing ones (int, or prefix+digits)."""
    strs = [str(v) for v in existing if v is not None]
    if all(_INT_RE.match(s) for s in strs):
        nxt = max(int(s) for s in strs) + 1 if strs else 1
        return nxt if json_values else str(nxt)
    m = [_ID_PATTERN.match(s) for s in strs]
    if strs and all(m):
        prefix = m[0].group(1)
        width = len(m[0].group(2))
        nxt = max(int(x.group(2)) for x in m) + 1
        return f"{prefix}{nxt:0{width}d}"
    return f"hidden_{len(strs) + 1}"


def _key_column(t: _Table) -> str | None:
    if not t.columns:
        return None
    first = t.columns[0]
    vals = [r.get(first) for r in t.rows]
    return first if None not in vals and len(set(map(str, vals))) == len(vals) else None


def perturb_tables(tables: dict[str, _Table], seed: int) -> dict[str, _Table]:
    """Deterministically perturb a set of related tables (see module docstring)."""
    rng = random.Random(seed)
    keys = {name: _key_column(t) for name, t in tables.items()}
    out: dict[str, _Table] = {}
    key_values: dict[str, list[Any]] = {}
    # Referenced tables first, so foreign keys can use their perturbed keys.
    refs = {
        n: {tn for c in t.columns for tn, k in keys.items() if k == c and tn != n and c != keys[n]}
        for n, t in tables.items()
    }
    order: list[str] = []
    while len(order) < len(tables):
        ready = sorted(n for n in tables if n not in order and refs[n] <= set(order))
        order += ready or sorted(n for n in tables if n not in order)[:1]
    for name in order:
        t = tables[name]
        key = keys[name]
        perturbers = {c: _ColumnPerturber(t, c, rng) for c in t.columns}
        fk_targets = {
            c: tname
            for c in t.columns
            if c != key
            for tname, k in keys.items()
            if k == c and tname != name and tname in key_values
        }
        n = len(t.rows)
        n_drop = max(1, n // 5) if n > 3 else 0
        drop = set(rng.sample(range(n), n_drop))
        new_rows: list[dict[str, Any]] = []
        for i, r in enumerate(t.rows):
            if i in drop:
                continue
            nr = {}
            for c in t.columns:
                if c == key:
                    nr[c] = r.get(c)
                elif c in fk_targets and r.get(c) is not None and rng.random() < 0.3:
                    nr[c] = perturbers[c].coerce(rng.choice(key_values[fk_targets[c]]))
                else:
                    nr[c] = perturbers[c].perturb(r.get(c))
            new_rows.append(nr)
        n_add = max(1, n // 4)
        for _ in range(n_add):
            base = rng.choice(t.rows)
            nr = {}
            for c in t.columns:
                if c == key:
                    nr[c] = _new_key([x[c] for x in t.rows + new_rows], t.fmt == "jsonl")
                elif c in fk_targets and base.get(c) is not None:
                    nr[c] = perturbers[c].coerce(rng.choice(key_values[fk_targets[c]]))
                else:
                    nr[c] = perturbers[c].perturb(base.get(c))
            new_rows.append(nr)
        rng.shuffle(new_rows)
        out[name] = _Table(name, t.fmt, list(t.columns), new_rows)
        if key is not None:
            key_values[name] = [r[key] for r in new_rows]
    return out


# ---------------------------------------------------------------------------
# host-side gold run
# ---------------------------------------------------------------------------


def _gold_models(task: TaskBundle) -> dict[str, str]:
    if task.private_dir is None:
        raise FileNotFoundError(f"task {task.name} has no gold solution")
    d = task.private_dir / "gold" / "models"
    return {p.stem: p.read_text() for p in sorted(d.glob("*.sql"))}


def model_order(models: dict[str, str]) -> list[str]:
    """Topological order of models by their ``ref()`` dependencies."""
    deps = {m: set(_REF_RE.findall(sql)) & set(models) for m, sql in models.items()}
    order: list[str] = []
    while deps:
        ready = sorted(m for m, d in deps.items() if not d - set(order))
        if not ready:
            raise ValueError(f"cyclic refs among {sorted(deps)}")
        order += ready
        for m in ready:
            del deps[m]
    return order


def run_gold_host(task: TaskBundle) -> tuple[dict[str, TableData], dict[str, int]]:
    """Run the gold EL + models on ``task``'s source files in a scratch DuckDB.

    Mirrors the sandbox setup: raw tables in catalog ``raw`` (schema ``main``),
    models in schema ``analytics``. Returns (models, raw row counts).
    """
    gold = _gold_models(task)
    con = duckdb.connect()
    try:
        con.execute("ATTACH ':memory:' AS raw")
        con.execute("CREATE SCHEMA analytics")
        counts: dict[str, int] = {}
        for t in task.source_tables:
            reader, path = source_reader(task, t)
            con.execute(f'CREATE TABLE raw.main."{t.name}" AS SELECT * FROM {reader}', [path])
            counts[t.name] = con.execute(f'SELECT count(*) FROM raw.main."{t.name}"').fetchone()[0]
        out: dict[str, TableData] = {}
        for m in model_order(gold):
            sql = _REF_RE.sub(lambda mm: f"analytics.{mm.group(1)}", gold[m])
            con.execute(f"CREATE TABLE analytics.{m} AS {sql}")
            cur = con.execute(f"SELECT * FROM analytics.{m}")
            out[m] = TableData(columns=[d[0] for d in cur.description], rows=cur.fetchall())
        return {m: out[m] for m in task.model_names}, counts
    finally:
        con.close()


def _differs(gt: grader.GroundTruth, models: dict[str, TableData]) -> dict[str, bool]:
    return {m: not grader.compare_model(m, gt.models[m], models[m]).correct for m in gt.models}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def task_seed(task: TaskBundle) -> int:
    return int.from_bytes(hashlib.sha256(f"hidden:{task.name}".encode()).digest()[:4], "big")


def _cache_key(task: TaskBundle, seed: int) -> str:
    h = hashlib.sha256(f"v{PERTURB_VERSION}:{task.name}:{seed}".encode())
    for t in task.source_tables:
        h.update(task.source_file(t).read_bytes())
    for name, sql in _gold_models(task).items():
        h.update(f"{name}\0{sql}".encode())
    return h.hexdigest()[:20]


def has_gold(task: TaskBundle) -> bool:
    return (
        task.private_dir is not None
        and (task.private_dir / "gold" / "models").is_dir()
        and task.source_data_dir is not None
    )


def hidden_variant(task: TaskBundle, root: Path | None = None) -> HiddenVariant:
    """Perturbed sources + gold ground truth for ``task`` (built once, then cached)."""
    if not has_gold(task):
        raise ValueError(f"task {task.name} has no gold solution: hidden replay unavailable")
    base_seed = task_seed(task)
    root = root or cache_root()
    dest = root / "hidden" / task.name / _cache_key(task, base_seed)
    done = dest / "DONE"
    if done.is_file():
        seed = int(done.read_text())
        variant_task = task.with_source_root(dest)
        gt = grader.load_ground_truth_dir(dest / "_private", task.model_names)
        return HiddenVariant(variant_task, gt, seed, dest)

    visible_gt = grader.load_ground_truth(task)
    originals = {
        t.name: _read_table(task.source_file(t), t.name, "csv" if t.format == "csv" else "jsonl")
        for t in task.source_tables
    }
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    for attempt in range(MAX_SEED_TRIES):
        seed = base_seed + attempt
        shutil.rmtree(tmp, ignore_errors=True)
        perturbed = perturb_tables(originals, seed)
        for t in task.source_tables:
            _write_table(perturbed[t.name], tmp / str(t.path))
        variant_task = task.with_source_root(tmp)
        models, counts = run_gold_host(variant_task)
        if all(_differs(visible_gt, models).values()) and all(t.rows for t in models.values()):
            break
    else:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"{task.name}: no hidden variant differs from the visible data")
    grader.write_ground_truth_dir(tmp / "_private", models, counts)
    (tmp / "DONE").write_text(str(seed))
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(tmp, dest)
    except OSError:  # another process won the race; use its copy
        shutil.rmtree(tmp, ignore_errors=True)
    return hidden_variant(task, root)
