"""Tests for the transaction deduplicator (Step 1.5)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import SchemaError
from cashpulse.ingest.base_parser import coerce_to_unified
from cashpulse.ingest.deduplicator import Deduplicator


def _make_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    return coerce_to_unified(pd.DataFrame(rows))


@pytest.fixture
def config(tmp_path: Path) -> CashPulseConfig:
    return CashPulseConfig(
        data_dir=tmp_path,
        dedup_date_window_days=1,
        dedup_description_similarity=0.85,
    )


# ---------------------------------------------------------------------------
# Schema enforcement
# ---------------------------------------------------------------------------


def test_deduplicate_requires_unified_schema(config: CashPulseConfig) -> None:
    bad = pd.DataFrame({"foo": [1, 2]})
    with pytest.raises(SchemaError):
        Deduplicator(config).deduplicate(bad)


# ---------------------------------------------------------------------------
# Exact duplicates
# ---------------------------------------------------------------------------


def test_exact_duplicates_collapsed(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS MARKET 10312",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS MARKET 10312",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 1
    assert report.num_removed == 1


def test_similar_description_within_window(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "CHECKCARD 0314 WHOLEFDS MKT 10312",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-16",
                "description": "WHOLEFDS MKT 10312",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 1
    assert report.num_removed == 1


def test_distinct_dates_outside_window_kept(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-20",  # 5 days apart, window is 1
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 2
    assert report.num_removed == 0


def test_different_amounts_kept(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -52.10,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 2


def test_different_account_not_duplicate(config: CashPulseConfig) -> None:
    """Two accounts seeing the same merchant on the same day are independent
    spending events, not duplicates."""
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "account_id": "bofa-checking",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 2


# ---------------------------------------------------------------------------
# Richness selection
# ---------------------------------------------------------------------------


def test_richer_row_is_kept(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "balance": None,
                "raw_category": None,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "balance": 1234.56,
                "raw_category": "Groceries",
                "account_id": "chase-checking",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 1
    kept = report.transactions.iloc[0]
    assert kept["balance"] == pytest.approx(1234.56)
    assert kept["raw_category"] == "Groceries"


# ---------------------------------------------------------------------------
# Transfer pairs
# ---------------------------------------------------------------------------


def test_transfer_pair_detected_and_kept(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "ONLINE TRANSFER TO CHASE SAV 9012",
                "amount": -500.00,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "ONLINE TRANSFER FROM CHASE CHECKING",
                "amount": 500.00,
                "account_id": "chase-savings",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 2  # both kept
    assert report.num_transfer_pairs == 1


def test_transfer_pair_within_window(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "TRANSFER TO SAVINGS",
                "amount": -500.00,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-16",  # one day later — bank lag
                "description": "TRANSFER FROM CHECKING",
                "amount": 500.00,
                "account_id": "chase-savings",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert report.num_transfer_pairs == 1


def test_transfer_pair_outside_window_not_linked(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "TRANSFER TO SAVINGS",
                "amount": -500.00,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-20",  # 5 days apart, window is 1
                "description": "TRANSFER FROM CHECKING",
                "amount": 500.00,
                "account_id": "chase-savings",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert report.num_transfer_pairs == 0


def test_one_sided_transfer_hint_not_linked(config: CashPulseConfig) -> None:
    """VENMO on one side only must not pair with an unrelated opposite amount."""
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "VENMO FROM ALICE",
                "amount": 50.00,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS MARKET",
                "amount": -50.00,
                "account_id": "chase-savings",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert report.num_transfer_pairs == 0


def test_opposite_amounts_without_transfer_hint_not_linked(
    config: CashPulseConfig,
) -> None:
    """Unrelated same-day payments should not be treated as transfers."""
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS MARKET",
                "amount": -500.00,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "HOME DEPOT",
                "amount": 500.00,
                "account_id": "chase-savings",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert report.num_transfer_pairs == 0


def test_same_account_opposite_signs_not_a_transfer(
    config: CashPulseConfig,
) -> None:
    """Same account, opposite signs (e.g. refund) is NOT a transfer."""
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "AMAZON.COM",
                "amount": -59.99,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "AMAZON.COM REFUND",
                "amount": 59.99,
                "account_id": "chase-checking",
                "source_file": "a.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert report.num_transfer_pairs == 0


def test_credit_card_payment_pair_detected(config: CashPulseConfig) -> None:
    """The classic CC-payment-shows-up-twice case."""
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "AUTOMATIC PAYMENT - THANK YOU",
                "amount": 425.00,
                "account_id": "chase-credit",
                "source_file": "credit.csv",
            },
            {
                "date": "2026-03-15",
                "description": "CHASE CARD PAYMENT WEB AUTOPAY",
                "amount": -425.00,
                "account_id": "chase-checking",
                "source_file": "checking.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert report.num_transfer_pairs == 1


# ---------------------------------------------------------------------------
# Misc / edges
# ---------------------------------------------------------------------------


def test_deduplicate_empty_df(config: CashPulseConfig) -> None:
    # An empty unified DataFrame must round-trip through the deduplicator
    # without exploding.
    df = pd.DataFrame(
        {
            "date": pd.Series([], dtype="datetime64[ns]"),
            "description": pd.Series([], dtype="object"),
            "amount": pd.Series([], dtype="float64"),
            "balance": pd.Series([], dtype="float64"),
            "account_id": pd.Series([], dtype="object"),
            "source_file": pd.Series([], dtype="object"),
            "raw_category": pd.Series([], dtype="object"),
        }
    )
    report = Deduplicator(config).deduplicate(df)
    assert report.num_removed == 0
    assert report.num_transfer_pairs == 0
    assert report.transactions.empty


def test_removed_rows_carry_kept_index(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "balance": 100.0,
                "account_id": "x",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS",
                "amount": -42.10,
                "balance": None,
                "account_id": "x",
                "source_file": "b.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert "kept_index" in report.duplicates_removed.columns
    removed = report.duplicates_removed.iloc[0]
    kept = report.transactions.iloc[int(removed["kept_index"])]
    assert float(kept["balance"]) == 100.0
    assert pd.isna(removed["balance"])


def test_three_way_duplicate_collapsed_to_one(config: CashPulseConfig) -> None:
    df = _make_df(
        [
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS MARKET",
                "amount": -42.10,
                "account_id": "x",
                "source_file": "a.csv",
            },
            {
                "date": "2026-03-15",
                "description": "WHOLE FOODS MARKET STORE 10312",
                "amount": -42.10,
                "account_id": "x",
                "source_file": "b.csv",
            },
            {
                "date": "2026-03-16",
                "description": "WHOLE FOODS MARKET 10312 AUSTIN TX",
                "amount": -42.10,
                "account_id": "x",
                "source_file": "c.csv",
            },
        ]
    )
    report = Deduplicator(config).deduplicate(df)
    assert len(report.transactions) == 1
    assert report.num_removed == 2
