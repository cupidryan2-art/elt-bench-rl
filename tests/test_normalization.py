"""Every normalization rule of the grader, including the two 66.61 cases."""

from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal

import pytest

from elt_rl.destinations.base import TableData
from elt_rl.grader import (
    canon,
    cells_equal,
    compare_model,
    infer_kind,
    is_null,
    multiset_equal,
    official_style_model_pass,
)


def same(actual, gt_value, gt_column=None) -> bool:
    """Does ``actual`` match ``gt_value`` in a column whose GT values are ``gt_column``?"""
    kind = infer_kind(gt_column if gt_column is not None else [gt_value])
    return cells_equal(canon(actual, kind), canon(gt_value, kind))


# --- numbers -----------------------------------------------------------------


def test_66_61_vs_66_7_fails():
    assert not same(66.7, "66.61")
    assert not same("66.7", "66.61")


def test_66_6100001_vs_66_61_passes():
    assert same(66.6100001, "66.61")
    assert same("66.6100001", "66.61")


def test_numeric_tolerances():
    assert same(1e-7, "0")  # absolute tolerance 1e-6 near zero
    assert not same(1e-5, "0")
    assert same(100000.0 * (1 + 0.5e-4), "100000")  # relative 1e-4
    assert not same(100000.0 * (1 + 2e-4), "100000")
    assert same(Decimal("12.50"), "12.5")
    assert same(3, "3.0")


def test_leading_zero_is_a_string_not_a_number():
    assert infer_kind(["0856", "1234"]) == "string"
    assert not same(856, "0856", ["0856", "1234"])
    assert same("0856", "0856", ["0856", "1234"])


# --- booleans ----------------------------------------------------------------


@pytest.mark.parametrize("actual", [True, 1, "1", "t", "T", "true", "TRUE", " True "])
def test_bool_true_equivalents(actual):
    assert same(actual, "true", ["true", "false"])


@pytest.mark.parametrize("actual", [False, 0, "0", "f", "F", "false", "False"])
def test_bool_false_equivalents(actual):
    assert same(actual, "false", ["true", "false"])


def test_bool_vs_numeric_01_column():
    # GT written as 0/1 (e.g. official 'Set to 1 if ...' columns) accepts booleans.
    assert same(True, "1", ["1", "0"])
    assert same(False, "0", ["1", "0"])
    assert not same(True, "0", ["1", "0"])


def test_bool_rejects_other_values():
    assert not same("yes", "true", ["true", "false"])
    assert not same(2, "true", ["true", "false"])


# --- NULLs ------------------------------------------------------------------


@pytest.mark.parametrize("v", [None, float("nan"), "NULL", "null", " NaN "])
def test_null_equivalents(v):
    assert is_null(v)
    assert same(v, None, [None, "1.5"])


@pytest.mark.parametrize("v", ["None", "NA", "n/a", "0", 0])
def test_not_null(v):
    # Stricter than the official evaluator, which treats 'None' / 'NA' as NULL.
    assert not is_null(v)
    assert not same(v, None, [None, "1.5"])


def test_null_is_not_zero():
    assert not same(0, None, [None, "3"])
    assert not same(None, "0", ["0", "3"])


# --- dates -------------------------------------------------------------------


def test_dates_to_iso():
    assert same(date(2024, 3, 21), "2024-03-21")
    assert same("2024-03-21T00:00:00", "2024-03-21")
    assert same(datetime(2024, 3, 21, 9, 5), "2024-03-21 09:05:00")
    assert same("2024-03-21 09:05:00.000", "2024-03-21 09:05:00")  # official false negative
    assert not same(date(2024, 3, 22), "2024-03-21")
    assert not same("21/03/2024", "2024-03-21")


# --- strings -----------------------------------------------------------------


def test_strings_exact_after_strip():
    assert same("  Fiction ", "Fiction", ["Fiction", "History"])
    assert not same("fiction", "Fiction", ["Fiction", "History"])  # case-sensitive
    assert not same("Fictions", "Fiction", ["Fiction", "History"])


# --- multiset / model ---------------------------------------------------------


def test_row_order_insensitive_multiset():
    a = [(("n", 1.0), ("s", "x")), (("n", 2.0), ("s", "y"))]
    b = list(reversed(a))
    assert multiset_equal(a, b)
    assert not multiset_equal(a, a[:1])
    assert not multiset_equal(a + a[:1], b + b[:1][::-1] + [(("n", 3.0), ("s", "x"))])
    # duplicates count
    assert not multiset_equal([a[0], a[0]], [a[0], a[1]])


def test_multiset_tolerance_with_near_ties():
    a = [(("n", 1.00001),), (("n", 1.0),)]
    b = [(("n", 1.0),), (("n", 1.00001),)]
    assert multiset_equal(a, b)


GT = TableData(
    columns=["genre", "total", "flag", "d"],
    rows=[("A", "10.5", "true", "2024-01-01"), ("B", "66.61", "false", None)],
)


def test_compare_model_correct_with_extra_columns_and_case():
    actual = TableData(
        columns=["GENRE", "Total", "flag", "d", "extra"],
        rows=[("B", 66.6100001, False, None, 1), ("A", 10.5, True, date(2024, 1, 1), 2)],
    )
    r = compare_model("m", GT, actual)
    assert r.correct and all(r.columns.values())


def test_compare_model_wrong_value_fails_one_column():
    actual = TableData(
        columns=GT.columns,
        rows=[("A", 10.5, True, date(2024, 1, 1)), ("B", 66.7, False, None)],
    )
    r = compare_model("m", GT, actual)
    assert not r.correct
    assert r.columns == {"genre": True, "total": False, "flag": True, "d": True}


def test_compare_model_missing_column_and_extra_rows():
    missing = TableData(
        columns=["genre", "total", "flag"], rows=[("A", 10.5, True), ("B", 66.61, False)]
    )
    r = compare_model("m", GT, missing)
    assert not r.correct and r.missing_columns == ["d"] and r.columns["d"] is False
    extra = TableData(columns=GT.columns, rows=[*GT.rows, ("C", "1", "true", None)])
    r = compare_model("m", GT, extra)
    assert not r.correct and not r.row_count_match and not any(r.columns.values())
    assert not compare_model("m", GT, None).exists


def test_official_style_is_more_lenient():
    gt = TableData(columns=["x"], rows=[("66.61",)])
    assert official_style_model_pass(gt, TableData(columns=["x"], rows=[(66.7,)]))
    assert not compare_model("m", gt, TableData(columns=["x"], rows=[(66.7,)])).correct
    gt_null = TableData(columns=["x"], rows=[(None,)])
    assert official_style_model_pass(gt_null, TableData(columns=["x"], rows=[("None",)]))
    assert not compare_model("m", gt_null, TableData(columns=["x"], rows=[("None",)])).correct


def test_nan_float_canon():
    assert canon(float("nan"), "number") == canon(None, "number")
    assert math.isclose(canon("1e3", "number")[1], 1000.0)
