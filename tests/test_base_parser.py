"""Tests for the base parser layer (Step 1.2)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cashpulse.exceptions import ParseError, SchemaError
from cashpulse.ingest import (
    UNIFIED_COLUMNS,
    BankParser,
    ParserRegistry,
    UnifiedTransaction,
    coerce_to_unified,
    default_registry,
    validate_unified,
)

# ---------------------------------------------------------------------------
# Fixtures: minimal in-memory parsers for testing the registry
# ---------------------------------------------------------------------------


class _StubParser(BankParser):
    def __init__(self, name: str, confidence: float):
        self.name = name
        self._confidence = confidence

    def detect(self, df: pd.DataFrame) -> float:
        return self._confidence

    def normalize(
        self,
        df: pd.DataFrame,
        *,
        source_file: str | Path,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": pd.to_datetime(df["d"]),
                "description": df["desc"],
                "amount": df["amt"],
                "account_id": account_id or f"{self.name}-account",
                "source_file": source_file,
            }
        )


class _RaisingParser(BankParser):
    name = "raises-during-detect"

    def detect(self, df: pd.DataFrame) -> float:
        raise RuntimeError("synthetic failure")

    def normalize(
        self,
        df: pd.DataFrame,
        *,
        source_file: str | Path,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        raise AssertionError("should not be called")


@pytest.fixture
def stub_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "d": ["2026-01-01", "2026-01-02"],
            "desc": ["RENT", "GROCERIES"],
            "amt": [-1500.00, -78.42],
        }
    )


# ---------------------------------------------------------------------------
# UnifiedTransaction
# ---------------------------------------------------------------------------


def test_unified_transaction_minimum_fields() -> None:
    txn = UnifiedTransaction(
        date=datetime(2026, 1, 15),
        description="WHOLE FOODS",
        amount=-42.10,
        account_id="chase-checking",
        source_file="chase.csv",
    )
    assert txn.balance is None
    assert txn.raw_category is None


def test_unified_transaction_collapses_whitespace() -> None:
    txn = UnifiedTransaction(
        date=datetime(2026, 1, 15),
        description="  CHECKCARD   0423   WHOLE FOODS  ",
        amount=-42.10,
        account_id="chase-checking",
        source_file="chase.csv",
    )
    assert txn.description == "CHECKCARD 0423 WHOLE FOODS"


def test_unified_transaction_rejects_blank_description() -> None:
    with pytest.raises(Exception):  # noqa: B017
        UnifiedTransaction(
            date=datetime(2026, 1, 15),
            description="   ",
            amount=-42.10,
            account_id="chase-checking",
            source_file="chase.csv",
        )


def test_unified_transaction_rejects_extra_fields() -> None:
    with pytest.raises(Exception):  # noqa: B017
        UnifiedTransaction(
            date=datetime(2026, 1, 15),
            description="OK",
            amount=-1.0,
            account_id="x",
            source_file="x",
            mystery_field="boom",  # type: ignore[call-arg]
        )


def test_unified_transaction_accepts_pd_timestamp() -> None:
    txn = UnifiedTransaction(
        date=pd.Timestamp("2026-02-15"),
        description="ATM WITHDRAWAL",
        amount=-200.0,
        account_id="x",
        source_file="x.csv",
    )
    assert txn.date == datetime(2026, 2, 15)


# ---------------------------------------------------------------------------
# coerce_to_unified / validate_unified
# ---------------------------------------------------------------------------


def test_coerce_adds_missing_optional_columns() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2026-01-01"],
            "description": ["TEST"],
            "amount": ["-10.00"],
            "account_id": ["acct-1"],
            "source_file": ["x.csv"],
        }
    )
    out = coerce_to_unified(raw)
    assert list(out.columns) == list(UNIFIED_COLUMNS)
    assert np.isnan(out["balance"].iloc[0])
    assert out["raw_category"].iloc[0] is None
    validate_unified(out)


def test_coerce_rejects_missing_required_column() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2026-01-01"],
            "description": ["TEST"],
            "amount": [-10.0],
            # account_id and source_file missing
        }
    )
    with pytest.raises(SchemaError):
        coerce_to_unified(raw)


def test_coerce_rejects_blank_description() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2026-01-01"],
            "description": ["   "],
            "amount": [-10.0],
            "account_id": ["acct"],
            "source_file": ["x.csv"],
        }
    )
    with pytest.raises(SchemaError):
        coerce_to_unified(raw)


def test_coerce_parses_dates_and_amounts() -> None:
    raw = pd.DataFrame(
        {
            "date": ["01/15/2026", "01/20/2026"],
            "description": ["A", "B"],
            "amount": ["-100.50", "200.00"],
            "account_id": ["x", "x"],
            "source_file": ["x", "x"],
        }
    )
    out = coerce_to_unified(raw)
    assert out["date"].dtype.kind == "M"
    assert out["amount"].dtype == np.float64
    assert out["amount"].iloc[0] == -100.50


def test_validate_unified_rejects_wrong_dtype() -> None:
    df = pd.DataFrame(
        {
            "date": ["2026-01-01"],
            "description": ["A"],
            "amount": [-1.0],
            "balance": [100.0],
            "account_id": ["x"],
            "source_file": ["x"],
            "raw_category": [None],
        }
    )
    with pytest.raises(SchemaError):
        validate_unified(df)


# ---------------------------------------------------------------------------
# ParserRegistry
# ---------------------------------------------------------------------------


def test_registry_picks_highest_confidence(stub_raw_df: pd.DataFrame) -> None:
    registry = ParserRegistry(min_confidence=0.5)
    registry.register(_StubParser("low", 0.6))
    registry.register(_StubParser("high", 0.9))
    parser, conf = registry.detect_parser(stub_raw_df)
    assert parser.name == "high"
    assert conf == pytest.approx(0.9)


def test_registry_raises_when_below_threshold(stub_raw_df: pd.DataFrame) -> None:
    registry = ParserRegistry(min_confidence=0.7)
    registry.register(_StubParser("weak", 0.2))
    registry.register(_StubParser("meh", 0.4))
    with pytest.raises(ParseError) as exc:
        registry.detect_parser(stub_raw_df)
    assert "weak" in str(exc.value) or "meh" in str(exc.value)


def test_registry_swallows_detect_exceptions(stub_raw_df: pd.DataFrame) -> None:
    registry = ParserRegistry(min_confidence=0.5)
    registry.register(_RaisingParser())
    registry.register(_StubParser("ok", 0.8))
    parser, _ = registry.detect_parser(stub_raw_df)
    assert parser.name == "ok"


def test_registry_rejects_duplicate_name(stub_raw_df: pd.DataFrame) -> None:
    registry = ParserRegistry()
    registry.register(_StubParser("dup", 0.9))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(_StubParser("dup", 0.5))


def test_registry_rejects_non_parser() -> None:
    registry = ParserRegistry()
    with pytest.raises(TypeError):
        registry.register("not a parser")  # type: ignore[arg-type]


def test_registry_parse_end_to_end(stub_raw_df: pd.DataFrame) -> None:
    registry = ParserRegistry(min_confidence=0.5)
    registry.register(_StubParser("stub", 0.9))
    out = registry.parse(stub_raw_df, source_file="test.csv")
    assert list(out.columns) == list(UNIFIED_COLUMNS)
    assert (out["source_file"] == "test.csv").all()
    assert (out["account_id"] == "stub-account").all()
    validate_unified(out)


def test_registry_parse_no_parsers() -> None:
    registry = ParserRegistry()
    with pytest.raises(ParseError, match="No parsers registered"):
        registry.detect_parser(pd.DataFrame())


def test_registry_score_sorted_desc(stub_raw_df: pd.DataFrame) -> None:
    registry = ParserRegistry()
    registry.register(_StubParser("a", 0.3))
    registry.register(_StubParser("b", 0.7))
    registry.register(_StubParser("c", 0.5))
    scored = registry.score(stub_raw_df)
    confidences = [c for _, c in scored]
    assert confidences == sorted(confidences, reverse=True)


def test_registry_clamps_out_of_range_confidences(stub_raw_df: pd.DataFrame) -> None:
    """Parsers returning > 1 or < 0 still get sensible registry behaviour."""
    registry = ParserRegistry(min_confidence=0.5)
    registry.register(_StubParser("over", 5.0))
    parser, conf = registry.detect_parser(stub_raw_df)
    assert parser.name == "over"
    assert conf == pytest.approx(1.0)


def test_invalid_min_confidence() -> None:
    with pytest.raises(ValueError):
        ParserRegistry(min_confidence=-0.1)
    with pytest.raises(ValueError):
        ParserRegistry(min_confidence=1.5)


def test_default_registry_returns_registry() -> None:
    # Even before any built-in parsers exist, this must return a usable
    # (possibly-empty) registry — no ImportError leaks to the caller.
    registry = default_registry(min_confidence=0.5)
    assert isinstance(registry, ParserRegistry)
