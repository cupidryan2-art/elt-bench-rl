"""Execution-based grader: scores the final warehouse state of one rollout.

This is the only module that reads ground truth (``<task>/_private/``). It runs on
the host after the sandbox has been stopped.

Scores
------
* ``el``      fraction of source tables whose raw table has the right content: same
              row count and, when the EL backend can compute it, the same
              order-insensitive content fingerprint as one correct sync
* ``t_model`` fraction of data models that are fully correct
* ``t_col``   fraction of ground-truth columns (over all models) that are correct
* ``reward``  ``w_el * el + w_model * t_model + w_col * t_col`` (default 0.3/0.6/0.1)

A model is fully correct when it exists, has every ground-truth column (extra
columns are allowed) and the multiset of its rows, projected on the
ground-truth columns, equals the ground truth after normalization (extra or
missing rows fail). A column is correct when the multiset of its values equals
the ground-truth column's.

Normalization (stricter than the official evaluator, see docs/design_notes.md):
* NULL: None, NaN and the string 'NULL'/'NaN' are NULL (in ground-truth CSVs an
  empty field is NULL). 'None', 'NA', '' in the agent's output are *not* NULL.
* booleans: true/false/t/f/1/0 (any case) are equivalent.
* numbers: ``isclose(rel_tol=1e-4, abs_tol=1e-6)``; '0856' is a string, not 856.
* dates / timestamps: compared as ISO datetimes ('T' or ' ', optional fraction).
* strings: exact after strip (case-sensitive). The official-style metric
  lowercases instead (as ELT-Bench's eva_stage2 does); it is only a metric.
* row order is ignored.

Phase 2: one rollout is graded up to three times (live state, replay of the
submitted pipeline, replay on hidden data) and :func:`combine` keeps a credit
only where every grading agrees. :func:`grade` itself grades one warehouse
state; ``produced_models`` restricts model credit to tables a dbt model built.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from elt_rl.destinations.base import DestinationAdapter, Fingerprint, Namespace, TableData
from elt_rl.tasks.loader import TaskBundle

REL_TOL = 1e-4
ABS_TOL = 1e-6


@dataclass(frozen=True)
class RewardWeights:
    el: float = 0.3
    model: float = 0.6
    col: float = 0.1


# ---------------------------------------------------------------------------
# Ground truth I/O
# ---------------------------------------------------------------------------


@dataclass
class GroundTruth:
    expected_row_counts: dict[str, int]
    models: dict[str, TableData]  # values are strings, or None for NULL


def gt_dir(task: TaskBundle) -> Path:
    if task.private_dir is None:
        raise FileNotFoundError(f"task {task.name} has no _private dir")
    return task.private_dir / "ground_truth"


def serialize_cell(v: Any) -> str:
    """Canonical CSV text of a warehouse value (NULL -> empty field)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, datetime):
        return v.isoformat(sep=" ")
    if isinstance(v, date):
        return v.isoformat()
    return str(v)


def write_ground_truth(task: TaskBundle, models: dict[str, TableData], counts: dict[str, int]):
    write_ground_truth_dir(task.private_dir, models, counts)


def write_ground_truth_dir(
    private_dir: Path, models: dict[str, TableData], counts: dict[str, int]
) -> None:
    """Write ``<private_dir>/ground_truth/<model>.csv`` + ``expected_row_counts.json``."""
    d = private_dir / "ground_truth"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.csv"):
        old.unlink()
    for name, table in models.items():
        with (d / f"{name}.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(table.columns)
            for row in sorted(table.rows, key=lambda r: [serialize_cell(v) for v in r]):
                w.writerow([serialize_cell(v) for v in row])
    (private_dir / "expected_row_counts.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n"
    )


def load_ground_truth(task: TaskBundle) -> GroundTruth:
    if task.private_dir is None:
        raise FileNotFoundError(f"task {task.name} has no _private dir")
    return load_ground_truth_dir(task.private_dir, task.model_names)


def load_ground_truth_dir(private_dir: Path, model_names: Sequence[str]) -> GroundTruth:
    d = private_dir / "ground_truth"
    counts = json.loads((private_dir / "expected_row_counts.json").read_text())
    models: dict[str, TableData] = {}
    for name in model_names:
        with (d / f"{name}.csv").open(newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = [tuple(None if v == "" else v for v in r) for r in reader]
        models[name] = TableData(columns=header, rows=rows)
    return GroundTruth(expected_row_counts=counts, models=models)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

NULL = ("null",)  # sentinel canonical value
_NULL_STRINGS = {"null", "nan"}
_BOOL_TRUE = {"true", "t", "1"}
_BOOL_FALSE = {"false", "f", "0"}
_BOOL_WORDS = {"true", "false", "t", "f"}
_NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_LEADING_ZERO_RE = re.compile(r"^[+-]?0\d")
_DATE_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})"
    r"(?:[ T](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?)?"
    r"(Z|[+-]\d{2}:?\d{2})?$"
)


def is_null(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v.strip().lower() in _NULL_STRINGS


def parse_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, int | Decimal) and v in (0, 1):
        return bool(v)
    if isinstance(v, float) and v in (0.0, 1.0):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in _BOOL_TRUE:
            return True
        if s in _BOOL_FALSE:
            return False
    return None


def parse_number(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, int | float | Decimal):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, str):
        s = v.strip()
        if not _NUM_RE.match(s) or _LEADING_ZERO_RE.match(s):
            return None
        return float(s)
    return None


def parse_datetime(v: Any) -> datetime | None:
    if isinstance(v, datetime):
        return v.replace(tzinfo=None) if v.tzinfo is None else v
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    if isinstance(v, str):
        m = _DATE_RE.match(v.strip())
        if not m:
            return None
        y, mo, d, hh, mm, ss, frac, tz = m.groups()
        try:
            micro = int((frac or "0")[:6].ljust(6, "0"))
            dt = datetime(int(y), int(mo), int(d), int(hh or 0), int(mm or 0), int(ss or 0), micro)
        except ValueError:
            return None
        if tz:
            try:
                return datetime.fromisoformat(v.strip().replace("Z", "+00:00").replace(" ", "T"))
            except ValueError:
                return None
        return dt
    return None


def infer_kind(gt_values: Sequence[Any]) -> str:
    """Column kind from the ground-truth values: null / bool / number / date / string."""
    vals = [v for v in gt_values if not is_null(v)]
    if not vals:
        return "null"
    strs = [str(v).strip().lower() for v in vals]
    if all(s in _BOOL_WORDS for s in strs):
        return "bool"
    if all(parse_number(v) is not None for v in vals):
        return "number"
    if all(parse_datetime(v) is not None for v in vals):
        return "date"
    return "string"


def canon(v: Any, kind: str) -> tuple:
    """Canonical (sortable) form of a value for a column of ``kind``."""
    if is_null(v):
        return NULL
    if kind == "bool":
        b = parse_bool(v)
        if b is not None:
            return ("b", b)
    elif kind == "number":
        f = parse_number(v)
        if f is None and isinstance(v, bool):
            f = float(v)
        if f is not None:
            return ("n", f)
    elif kind == "date":
        dt = parse_datetime(v)
        if dt is not None:
            return ("d", dt.isoformat(sep=" "))
    if isinstance(v, bool):
        return ("s", "true" if v else "false")
    if isinstance(v, datetime | date):
        return ("s", serialize_cell(v))
    return ("s", str(v).strip())


def cells_equal(a: tuple, b: tuple) -> bool:
    if a[0] == "n" and b[0] == "n":
        return math.isclose(a[1], b[1], rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return a == b


def _sort_key(c: tuple) -> tuple:
    order = {"null": 0, "b": 1, "n": 2, "d": 3, "s": 4}[c[0]]
    return (order, c[1] if len(c) > 1 else 0)


def multiset_equal(
    a_rows: list[tuple[tuple, ...]],
    b_rows: list[tuple[tuple, ...]],
    eq: Callable[[tuple, tuple], bool] = cells_equal,
) -> bool:
    """Row-order-insensitive comparison with per-cell tolerance."""
    if len(a_rows) != len(b_rows):
        return False

    def row_eq(x: tuple, y: tuple) -> bool:
        return all(eq(p, q) for p, q in zip(x, y, strict=True))

    def key(r: tuple) -> list:
        return [_sort_key(c) for c in r]

    sa, sb = sorted(a_rows, key=key), sorted(b_rows, key=key)
    if all(row_eq(x, y) for x, y in zip(sa, sb, strict=True)):
        return True
    # Tolerance can reorder near-equal rows; fall back to greedy matching.
    if len(a_rows) > 5000:
        return False
    remaining = list(sb)
    for x in sa:
        for i, y in enumerate(remaining):
            if row_eq(x, y):
                del remaining[i]
                break
        else:
            return False
    return True


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


@dataclass
class ModelResult:
    name: str
    exists: bool
    row_count_match: bool = False
    correct: bool = False
    columns: dict[str, bool] = field(default_factory=dict)
    missing_columns: list[str] = field(default_factory=list)


def compare_model(name: str, gt: TableData, actual: TableData | None) -> ModelResult:
    if actual is None:
        return ModelResult(name=name, exists=False, columns={c: False for c in gt.columns})
    lower_to_idx: dict[str, int] = {}
    for i, c in enumerate(actual.columns):
        lower_to_idx.setdefault(c.lower(), i)
    res = ModelResult(name=name, exists=True)
    res.row_count_match = len(actual.rows) == len(gt.rows)
    gt_canon_cols: list[list[tuple]] = []
    act_canon_cols: list[list[tuple] | None] = []
    for j, col in enumerate(gt.columns):
        gt_vals = [r[j] for r in gt.rows]
        kind = infer_kind(gt_vals)
        gt_canon = [canon(v, kind) for v in gt_vals]
        gt_canon_cols.append(gt_canon)
        idx = lower_to_idx.get(col.lower())
        if idx is None:
            res.missing_columns.append(col)
            res.columns[col] = False
            act_canon_cols.append(None)
            continue
        act_canon = [canon(r[idx], kind) for r in actual.rows]
        act_canon_cols.append(act_canon)
        res.columns[col] = multiset_equal([(c,) for c in act_canon], [(c,) for c in gt_canon])
    if res.missing_columns or not res.row_count_match:
        res.correct = False
        return res
    gt_rows = list(zip(*gt_canon_cols, strict=True)) if gt_canon_cols else []
    act_rows = list(zip(*act_canon_cols, strict=True)) if act_canon_cols else []  # type: ignore[arg-type]
    res.correct = multiset_equal(act_rows, gt_rows)
    return res


# ---------------------------------------------------------------------------
# Official-style comparison (approximation of ELT-Bench eva_stage2, for metrics)
# ---------------------------------------------------------------------------

_OFFICIAL_NULLS = {"", "none", "nan", "null", "na", "n/a", "<na>", "nat"}


def _official_cell(v: Any) -> Any:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = serialize_cell(v).strip()
    if s.lower() in _OFFICIAL_NULLS:
        return None
    try:
        return float(s)
    except ValueError:
        return s.lower()


def _official_eq(a: Any, b_gt: Any) -> bool:
    if a is None or b_gt is None:
        return a is None and b_gt is None
    if isinstance(a, float) and isinstance(b_gt, float):
        if b_gt.is_integer():
            return a == b_gt
        return math.isclose(a, b_gt, rel_tol=1e-2)
    return str(a) == str(b_gt)


def official_style_model_pass(gt: TableData, actual: TableData | None) -> bool:
    """Roughly eva_stage2: case-insensitive columns, extra columns ignored, sort, rtol 1%,
    integers exact, lowercase strings, many NULL spellings. Kept only as a metric."""
    if actual is None or len(actual.rows) != len(gt.rows):
        return False
    idx = {c.lower(): i for i, c in enumerate(actual.columns)}
    if any(c.lower() not in idx for c in gt.columns):
        return False
    a_rows = [tuple(_official_cell(r[idx[c.lower()]]) for c in gt.columns) for r in actual.rows]
    g_rows = [tuple(_official_cell(v) for v in r) for r in gt.rows]

    def key(r: tuple) -> list:
        return [(0, "") if v is None else (1, str(v)) for v in r]

    return all(
        all(_official_eq(x, y) for x, y in zip(ra, rg, strict=True))
        for ra, rg in zip(sorted(a_rows, key=key), sorted(g_rows, key=key), strict=True)
    )


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------


@dataclass
class GradeResult:
    reward: float
    metrics: dict[str, float]
    el_tables: dict[str, bool]
    models: dict[str, ModelResult]


def _scores(
    el_tables: dict[str, bool], models: dict[str, ModelResult], weights: RewardWeights
) -> tuple[float, float, float, float]:
    el = sum(el_tables.values()) / len(el_tables) if el_tables else 0.0
    n_models = len(models)
    t_model = sum(m.correct for m in models.values()) / n_models if n_models else 0.0
    col_flags = [ok for m in models.values() for ok in m.columns.values()]
    t_col = sum(col_flags) / len(col_flags) if col_flags else 0.0
    # fsum: 0.3 + 0.6 + 0.1 must be exactly 1.0 for a perfect rollout.
    reward = math.fsum([weights.el * el, weights.model * t_model, weights.col * t_col])
    return reward, el, t_model, t_col


def _base_metrics(
    reward: float,
    el: float,
    t_model: float,
    t_col: float,
    el_tables: dict[str, bool],
    models: dict[str, ModelResult],
) -> dict[str, float]:
    metrics: dict[str, float] = {"reward": reward, "el": el, "t_model": t_model, "t_col": t_col}
    for t, ok in el_tables.items():
        metrics[f"el/{t}"] = float(ok)
    for name, m in models.items():
        metrics[f"model/{name}/exists"] = float(m.exists)
        metrics[f"model/{name}/correct"] = float(m.correct)
        metrics[f"model/{name}/col_frac"] = (
            sum(m.columns.values()) / len(m.columns) if m.columns else 0.0
        )
    return metrics


def grade(
    adapter: DestinationAdapter,
    namespace: Namespace,
    task: TaskBundle,
    ground_truth: GroundTruth | None = None,
    weights: RewardWeights | None = None,
    *,
    el_expected: dict[str, Fingerprint] | None = None,
    produced_models: set[str] | None = None,
) -> GradeResult:
    """Grade one warehouse state.

    ``el_expected``: expected raw-table fingerprints (content check); without it
    (or when the adapter cannot fingerprint) only row counts are compared.
    ``produced_models``: lower-case names of the models a dbt run built in this
    namespace; any other model table is treated as missing (no credit).
    """
    weights = weights or RewardWeights()
    gt = ground_truth or load_ground_truth(task)
    warehouse_missing = False
    content_checked = 0

    el_tables: dict[str, bool] = {}
    for table, expected in sorted(gt.expected_row_counts.items()):
        n: int | None = None
        try:
            n = adapter.row_count(namespace, namespace.raw_schema, table)
            ok = n == expected
            fp_expected = (el_expected or {}).get(table)
            if ok and fp_expected is not None:
                try:
                    fp = adapter.table_fingerprint(namespace, namespace.raw_schema, table)
                except NotImplementedError:
                    fp = None
                else:
                    content_checked += 1
                    ok = fp == fp_expected
        except FileNotFoundError:
            warehouse_missing, ok = True, False
        el_tables[table] = ok

    models: dict[str, ModelResult] = {}
    official_pass: dict[str, bool] = {}
    not_dbt: list[str] = []
    for name, gt_table in gt.models.items():
        try:
            actual = adapter.fetch_table(namespace, namespace.models_schema, name)
        except FileNotFoundError:
            warehouse_missing, actual = True, None
        if produced_models is not None and name.lower() not in produced_models:
            if actual is not None:
                not_dbt.append(name)
            actual = None
        models[name] = compare_model(name, gt_table, actual)
        official_pass[name] = official_style_model_pass(gt_table, actual)

    reward, el, t_model, t_col = _scores(el_tables, models, weights)
    metrics = _base_metrics(reward, el, t_model, t_col, el_tables, models)
    metrics["warehouse_missing"] = float(warehouse_missing)
    metrics["el_content_checked_frac"] = content_checked / len(el_tables) if el_tables else 0.0
    if produced_models is not None:
        metrics["models_not_built_by_dbt"] = float(len(not_dbt))
    n_models = len(models)
    stage1 = float(bool(el_tables) and all(el_tables.values()))
    passed = sum(official_pass.values())
    metrics["official_style/stage1_success"] = stage1
    metrics["official_style/models_passed_frac"] = passed / n_models if n_models else 0.0
    # Official stage 2 only grades tasks whose stage 1 succeeded.
    metrics["official_style/task_success"] = float(stage1 == 1.0 and passed == n_models)
    return GradeResult(reward=reward, metrics=metrics, el_tables=el_tables, models=models)


def _and_models(a: ModelResult, b: ModelResult) -> ModelResult:
    return ModelResult(
        name=a.name,
        exists=a.exists and b.exists,
        row_count_match=a.row_count_match and b.row_count_match,
        correct=a.correct and b.correct,
        columns={c: ok and b.columns.get(c, False) for c, ok in a.columns.items()},
        missing_columns=sorted(set(a.missing_columns) | set(b.missing_columns)),
    )


def combine(
    live: GradeResult,
    replays: dict[str, GradeResult],
    weights: RewardWeights | None = None,
) -> GradeResult:
    """Keep a credit only if the live grade and every replay grade agree on it.

    EL table, model and column credits are AND-ed across ``live`` and each
    replay (e.g. ``{"replay": ..., "hidden": ...}``); the reward is recomputed
    from the combined flags. Per-grading scores are kept as ``<label>/...``
    metrics; ``official_style/*`` and ``warehouse_missing`` describe the live state.
    """
    weights = weights or RewardWeights()
    el_tables = dict(live.el_tables)
    models = dict(live.models)
    for r in replays.values():
        el_tables = {t: ok and r.el_tables.get(t, False) for t, ok in el_tables.items()}
        models = {n: _and_models(m, r.models[n]) for n, m in models.items()}
    reward, el, t_model, t_col = _scores(el_tables, models, weights)
    metrics = _base_metrics(reward, el, t_model, t_col, el_tables, models)
    for key, value in live.metrics.items():
        if key.startswith("official_style/") or key in ("warehouse_missing",):
            metrics[key] = value
        if key in ("reward", "el", "t_model", "t_col", "el_content_checked_frac"):
            metrics[f"live/{key}"] = value
    for name, m in live.models.items():
        metrics[f"model/{name}/live_correct"] = float(m.correct)
    for label, r in replays.items():
        for key in ("reward", "el", "t_model", "t_col", "models_not_built_by_dbt"):
            if key in r.metrics:
                metrics[f"{label}/{key}"] = r.metrics[key]
        # Models correct in the live state but wrong in this replay: the
        # warehouse looked right, the pipeline does not reproduce it.
        metrics[f"{label}_mismatch"] = float(
            sum(live.models[n].correct and not r.models[n].correct for n in live.models)
        )
    return GradeResult(reward=reward, metrics=metrics, el_tables=el_tables, models=models)
