"""Tests for multi-account combined balance."""

from __future__ import annotations

import pandas as pd

from cashpulse.features.balance_utils import combined_eod_balance


def test_combined_eod_balance_sums_across_accounts() -> None:
    df = pd.DataFrame(
        [
            {
                "date": "2026-03-01",
                "amount": -50.0,
                "balance": 1000.0,
                "account_id": "checking",
            },
            {
                "date": "2026-03-01",
                "amount": -20.0,
                "balance": 500.0,
                "account_id": "savings",
            },
        ]
    )
    idx = pd.date_range("2026-03-01", periods=1, freq="D")
    combined = combined_eod_balance(df, idx)
    assert float(combined.iloc[0]) == 1500.0


def test_combined_eod_balance_without_balance_column() -> None:
    df = pd.DataFrame(
        [
            {"date": "2026-03-01", "amount": 100.0, "account_id": "a"},
            {"date": "2026-03-02", "amount": -30.0, "account_id": "a"},
            {"date": "2026-03-01", "amount": 50.0, "account_id": "b"},
        ]
    )
    idx = pd.date_range("2026-03-01", "2026-03-02", freq="D")
    combined = combined_eod_balance(df, idx)
    assert float(combined.iloc[0]) == 150.0
    assert float(combined.iloc[1]) == 120.0


def test_combined_eod_balance_carries_last_known_per_account() -> None:
    """Account B's balance counts on days only A posts."""
    df = pd.DataFrame(
        [
            {
                "date": "2026-03-01",
                "amount": 0.0,
                "balance": 500.0,
                "account_id": "savings",
            },
            {
                "date": "2026-03-02",
                "amount": -10.0,
                "balance": 990.0,
                "account_id": "checking",
            },
        ]
    )
    idx = pd.date_range("2026-03-01", "2026-03-02", freq="D")
    combined = combined_eod_balance(df, idx)
    assert float(combined.iloc[0]) == 500.0
    assert float(combined.iloc[1]) == 1490.0
