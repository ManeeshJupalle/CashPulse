"""Tests for shared CSV parser utilities and the encoding-tolerant reader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import ParseError
from cashpulse.ingest.csv_parsers._common import (
    column_overlap_score,
    find_column,
    parse_amount,
    parse_amount_series,
    parse_dates,
    parse_optional_amount_series,
)
from cashpulse.ingest.csv_reader import read_csv_with_fallback

# ---------------------------------------------------------------------------
# parse_amount
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$1,234.56", 1234.56),
        ("1234.56", 1234.56),
        ("(78.42)", -78.42),
        ("−5.00", -5.00),  # Unicode minus
        ("-15.49", -15.49),
        ("", 0.0),
        ("   ", 0.0),
        (42, 42.0),
        (None, 0.0),
        ("$ 1,234.56", 1234.56),
    ],
)
def test_parse_amount_handles_bank_quirks(raw: object, expected: float) -> None:
    assert parse_amount(raw) == pytest.approx(expected)  # type: ignore[arg-type]


def test_parse_amount_raises_on_garbage() -> None:
    with pytest.raises(ParseError):
        parse_amount("forty bucks")


def test_parse_amount_series_vectorised() -> None:
    series = pd.Series(["-1.00", "$2.50", "(3.00)", ""])
    out = parse_amount_series(series)
    assert list(out) == [-1.00, 2.50, -3.00, 0.0]


def test_parse_optional_amount_series_returns_nan_for_blank() -> None:
    series = pd.Series(["1.00", "", None, "2.50"])
    out = parse_optional_amount_series(series)
    assert out.iloc[0] == 1.00
    assert pd.isna(out.iloc[1])
    assert pd.isna(out.iloc[2])
    assert out.iloc[3] == 2.50


# ---------------------------------------------------------------------------
# parse_dates
# ---------------------------------------------------------------------------


def test_parse_dates_mm_dd_yyyy() -> None:
    out = parse_dates(pd.Series(["03/15/2026", "04/01/2026"]))
    assert out.iloc[0] == pd.Timestamp("2026-03-15")
    assert out.iloc[1] == pd.Timestamp("2026-04-01")


def test_parse_dates_iso() -> None:
    out = parse_dates(pd.Series(["2026-03-15", "2026-04-01"]))
    assert out.iloc[0] == pd.Timestamp("2026-03-15")


def test_parse_dates_raises_on_garbage() -> None:
    with pytest.raises(ParseError):
        parse_dates(pd.Series(["2026-03-15", "what-now"]))


# ---------------------------------------------------------------------------
# find_column / column_overlap_score
# ---------------------------------------------------------------------------


def test_find_column_case_insensitive() -> None:
    df = pd.DataFrame({"Posting Date": [], "Description": []})
    assert find_column(df, "posting date") == "Posting Date"
    assert find_column(df, "description") == "Description"


def test_find_column_required_missing_raises() -> None:
    df = pd.DataFrame({"x": []})
    with pytest.raises(ParseError):
        find_column(df, "y")


def test_find_column_optional_returns_none() -> None:
    df = pd.DataFrame({"x": []})
    assert find_column(df, "y", required=False) is None


def test_column_overlap_score_full_match() -> None:
    headers = {"a", "b", "c"}
    score = column_overlap_score(headers, required=["a", "b"], optional=["c"])
    assert score == pytest.approx(1.0)


def test_column_overlap_score_missing_required_zero() -> None:
    headers = {"a"}
    score = column_overlap_score(headers, required=["a", "b"])
    assert score == 0.0


def test_column_overlap_score_optional_bonus_only() -> None:
    headers = {"a", "b"}
    score = column_overlap_score(headers, required=["a", "b"], optional=["c", "d"])
    # 0.9 base, no optional bonus
    assert score == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# CSV reader: encoding fallback
# ---------------------------------------------------------------------------


def test_csv_reader_falls_back_to_cp1252(
    tmp_path: Path, isolated_config: CashPulseConfig
) -> None:
    path = tmp_path / "bofa_export.csv"
    # The €  symbol forces a non-UTF8 encoding.
    content = "Date,Description,Amount,Running Bal.\n03/15/2026,Caf\xe9,-5.00,100.00\n"
    path.write_bytes(content.encode("cp1252"))
    df, used = read_csv_with_fallback(path, isolated_config)
    assert used in {"cp1252", "latin-1"}
    assert "Caf" in df["Description"].iloc[0]


def test_csv_reader_missing_file(tmp_path: Path, isolated_config: CashPulseConfig) -> None:
    with pytest.raises(ParseError, match="not found"):
        read_csv_with_fallback(tmp_path / "missing.csv", isolated_config)


def test_csv_reader_empty_file(tmp_path: Path, isolated_config: CashPulseConfig) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ParseError, match="empty"):
        read_csv_with_fallback(path, isolated_config)


def test_csv_reader_headers_only(
    tmp_path: Path, isolated_config: CashPulseConfig
) -> None:
    path = tmp_path / "headers_only.csv"
    path.write_text("Date,Description,Amount\n", encoding="utf-8")
    df, _ = read_csv_with_fallback(path, isolated_config)
    assert len(df) == 0
    assert list(df.columns) == ["Date", "Description", "Amount"]
