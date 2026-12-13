"""Warehouse-independent content fingerprint of a raw table loaded by Airbyte.

The DuckDB adapter fingerprints with DuckDB's own row hash, comparing two tables
written by the same DuckDB. An Airbyte-loaded table is typed by the destination
(Postgres ``numeric(38,9)``, Snowflake ``FLOAT``, ``varchar`` / ``TEXT``) and carries
``_airbyte_*`` metadata columns, so this fingerprint normalizes first:

* metadata columns (``_airbyte_*``, ``_ab_*``) are dropped; column names are lower-cased
  and sorted (the column signature is names only: types differ per warehouse);
* each value becomes a canonical string: NULL -> ``\\N``; numbers (int, float,
  Decimal) -> the shortest ``repr`` of the float value (``1``, ``1.0``,
  ``1.000000000`` all give ``1.0``); booleans -> ``true`` / ``false``; anything else ->
  ``str`` (strings are compared exactly, case and spaces included);
* row hash = first 8 bytes of SHA-256 over the canonical cells in column order;
  table hash = sum of row hashes mod 2**64, so the multiset of rows counts
  (duplicates change it) and row order does not.

The expected side (``expected_fingerprint_from_csv``) reads a source CSV the way the
official REST API serves it (pandas ``read_csv``: a column whose non-empty values
all parse as numbers is numeric; empty -> NULL).
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Iterable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from elt_rl.destinations.base import Fingerprint

META_PREFIXES = ("_airbyte", "_ab_")
NULL = "\\N"
_MASK = (1 << 64) - 1


def is_meta(column: str) -> bool:
    c = column.lower()
    return c.startswith(META_PREFIXES)


def canon_cell(v: Any) -> str:
    if v is None:
        return NULL
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        if math.isnan(f):
            return NULL
        return repr(f)
    return str(v)


def normalized_fingerprint(columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> Fingerprint:
    keep = sorted(
        ((c.lower(), i) for i, c in enumerate(columns) if not is_meta(c)), key=lambda x: x[0]
    )
    total, n = 0, 0
    for r in rows:
        cells = "\x1f".join(canon_cell(r[i]) for _, i in keep)
        total = (total + int.from_bytes(hashlib.sha256(cells.encode()).digest()[:8], "big")) & _MASK
        n += 1
    return Fingerprint(rows=n, content_hash=f"{total:016x}", columns=tuple(c for c, _ in keep))


def _number(s: str) -> float | None:
    try:
        f = float(s)
    except ValueError:
        return None
    return f


def read_csv_like_pandas(path: Path) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Columns and typed rows of a CSV: numeric columns as floats, empty -> None."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        raw = [r for r in reader]
    numeric = []
    for j in range(len(header)):
        vals = [r[j] for r in raw if j < len(r) and r[j] != ""]
        numeric.append(bool(vals) and all(_number(v) is not None for v in vals))
    rows = []
    for r in raw:
        cells: list[Any] = []
        for j in range(len(header)):
            v = r[j] if j < len(r) else ""
            cells.append(None if v == "" else (_number(v) if numeric[j] else v))
        rows.append(tuple(cells))
    return header, rows


def expected_fingerprint_from_csv(path: Path) -> Fingerprint:
    cols, rows = read_csv_like_pandas(path)
    return normalized_fingerprint(cols, rows)
