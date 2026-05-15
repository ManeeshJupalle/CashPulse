"""Tests for the per-transaction feature extractor."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from cashpulse.features.payday_detector import PaydayDetector
from cashpulse.features.recurrence_detector import RecurrenceDetector
from cashpulse.features.transaction_features import (
    PER_TRANSACTION_COLUMNS,
    TransactionFeaturizer,
)


def _txn(
    *,
    d: date,
    desc: str,
    amt: float,
    acct: str = "checking",
    category: str | None = None,
    subcategory: str | None = None,
) -> dict[str, object]:
    return {
        "date": pd.Timestamp(d),
        "description": desc,
        "amount": amt,
        "account_id": acct,
        "category": category,
        "subcategory": subcategory,
    }


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_featurize_adds_all_expected_columns() -> None:
    rows = [
        _txn(d=date(2026, 1, 5), desc="WHOLE FOODS", amt=-42.10),
        _txn(d=date(2026, 1, 12), desc="WHOLE FOODS", amt=-38.50),
    ]
    out = TransactionFeaturizer().featurize(pd.DataFrame(rows))
    for col in PER_TRANSACTION_COLUMNS:
        assert col in out.columns


def test_featurize_empty_returns_typed_empty() -> None:
    df = pd.DataFrame(
        columns=["date", "description", "amount", "account_id"]
    )
    out = TransactionFeaturizer().featurize(df)
    for col in PER_TRANSACTION_COLUMNS:
        assert col in out.columns
    assert out.empty


def test_featurize_missing_columns_raises() -> None:
    df = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")]})
    with pytest.raises(ValueError, match="missing columns"):
        TransactionFeaturizer().featurize(df)


# ---------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------


def test_calendar_features() -> None:
    rows = [
        # Monday 2026-01-05
        _txn(d=date(2026, 1, 5), desc="WEEKDAY MERCHANT", amt=-10.0),
        # Saturday 2026-01-10
        _txn(d=date(2026, 1, 10), desc="WEEKEND MERCHANT", amt=-20.0),
    ]
    out = TransactionFeaturizer().featurize(pd.DataFrame(rows))
    assert int(out.iloc[0]["day_of_week"]) == 0  # Monday
    assert bool(out.iloc[0]["is_weekend"]) is False
    assert int(out.iloc[1]["day_of_week"]) == 5  # Saturday
    assert bool(out.iloc[1]["is_weekend"]) is True
    assert int(out.iloc[0]["day_of_month"]) == 5
    assert int(out.iloc[0]["month"]) == 1


# ---------------------------------------------------------------------------
# Payday proximity
# ---------------------------------------------------------------------------


def test_payday_proximity_uses_detected_paydays() -> None:
    # Build biweekly payroll history then a non-payday spending row.
    start = date(2026, 1, 9)  # Friday
    payroll_rows = [
        _txn(d=start + timedelta(days=14 * i), desc="ACME PAYROLL", amt=2800.0)
        for i in range(6)
    ]
    txn_row = _txn(d=date(2026, 1, 14), desc="WHOLE FOODS", amt=-42.10)
    df = pd.DataFrame([*payroll_rows, txn_row])

    detector = PaydayDetector()
    patterns = detector.detect(df)
    featurizer = TransactionFeaturizer(payday_patterns=patterns)
    out = featurizer.featurize(df)
    spending_row = out[out["description"] == "WHOLE FOODS"].iloc[0]
    # Last payday was 2026-01-09 (5 days before) — so proximity is -5.
    assert int(spending_row["is_payday_proximity"]) == -5
    # Payday row itself: proximity is 0.
    payday_row = out[out["description"] == "ACME PAYROLL"].iloc[0]
    assert int(payday_row["is_payday_proximity"]) == 0


def test_payday_proximity_sentinel_when_no_patterns() -> None:
    rows = [_txn(d=date(2026, 1, 5), desc="WHOLE FOODS", amt=-42.10)]
    out = TransactionFeaturizer().featurize(pd.DataFrame(rows))
    assert int(out.iloc[0]["is_payday_proximity"]) > 10**6


# ---------------------------------------------------------------------------
# Recurrence flag
# ---------------------------------------------------------------------------


def test_is_recurring_set_for_detected_streams() -> None:
    netflix_rows = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49)
        for m in range(1, 7)
    ]
    one_off = _txn(d=date(2026, 3, 18), desc="RANDOM SHOP", amt=-200.0)
    df = pd.DataFrame([*netflix_rows, one_off])

    charges = RecurrenceDetector().detect(df)
    featurizer = TransactionFeaturizer(recurring_charges=charges)
    out = featurizer.featurize(df)
    netflix_out = out[out["description"] == "NETFLIX.COM"]
    one_off_out = out[out["description"] == "RANDOM SHOP"]
    assert netflix_out["is_recurring"].all()
    assert not one_off_out["is_recurring"].any()


# ---------------------------------------------------------------------------
# Merchant frequency + time-since-last
# ---------------------------------------------------------------------------


def test_merchant_frequency_counts_history() -> None:
    netflix_rows = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49)
        for m in range(1, 5)
    ]
    one_off = _txn(d=date(2026, 2, 14), desc="ONE-OFF GIFT SHOP", amt=-65.00)
    out = TransactionFeaturizer().featurize(
        pd.DataFrame([*netflix_rows, one_off])
    )
    netflix_freq = out[out["description"] == "NETFLIX.COM"]["merchant_frequency"]
    one_off_freq = out[out["description"] == "ONE-OFF GIFT SHOP"][
        "merchant_frequency"
    ]
    assert (netflix_freq == 4).all()
    assert (one_off_freq == 1).all()


def test_time_since_last_for_repeated_merchant() -> None:
    rows = [
        _txn(d=date(2026, 1, 3), desc="NETFLIX.COM", amt=-15.49),
        _txn(d=date(2026, 2, 3), desc="NETFLIX.COM", amt=-15.49),
        _txn(d=date(2026, 3, 3), desc="NETFLIX.COM", amt=-15.49),
    ]
    out = TransactionFeaturizer().featurize(pd.DataFrame(rows))
    sorted_out = out.sort_values("date").reset_index(drop=True)
    # First occurrence: -1.
    assert int(sorted_out.iloc[0]["time_since_last_same_merchant"]) == -1
    # Subsequent: positive day deltas.
    assert int(sorted_out.iloc[1]["time_since_last_same_merchant"]) == 31
    assert int(sorted_out.iloc[2]["time_since_last_same_merchant"]) == 28


# ---------------------------------------------------------------------------
# Amount z-score
# ---------------------------------------------------------------------------


def test_amount_zscore_within_category() -> None:
    rows = [
        _txn(d=date(2026, 1, 1), desc="A", amt=-10.0, category="Food"),
        _txn(d=date(2026, 1, 2), desc="B", amt=-20.0, category="Food"),
        _txn(d=date(2026, 1, 3), desc="C", amt=-30.0, category="Food"),
        _txn(d=date(2026, 1, 4), desc="D", amt=-100.0, category="Food"),  # outlier
    ]
    out = TransactionFeaturizer().featurize(pd.DataFrame(rows))
    outlier = out[out["description"] == "D"].iloc[0]
    assert float(outlier["amount_zscore"]) < -1.0  # large outlier in spending


def test_amount_zscore_handles_singletons() -> None:
    """One row per bucket → z-score 0 (std is undefined)."""
    rows = [
        _txn(d=date(2026, 1, 1), desc="A", amt=-10.0, category="Food"),
        _txn(d=date(2026, 1, 1), desc="B", amt=-50.0, category="Shopping"),
    ]
    out = TransactionFeaturizer().featurize(pd.DataFrame(rows))
    assert np.allclose(out["amount_zscore"], 0.0)


def test_amount_zscore_ignores_sign_mixing() -> None:
    """A salary credit + grocery spends shouldn't share a bucket."""
    rows = [
        _txn(d=date(2026, 1, 1), desc="GROC1", amt=-10.0, category="Food"),
        _txn(d=date(2026, 1, 2), desc="GROC2", amt=-20.0, category="Food"),
        _txn(d=date(2026, 1, 3), desc="GROC3", amt=-30.0, category="Food"),
        # A positive-amount row in the same category would otherwise pull
        # the mean up dramatically — should be in a separate bucket.
        _txn(d=date(2026, 1, 4), desc="REFUND", amt=500.0, category="Food"),
    ]
    out = TransactionFeaturizer().featurize(pd.DataFrame(rows))
    # The refund is alone in its (+, Food) bucket → z-score 0.
    refund_row = out[out["description"] == "REFUND"].iloc[0]
    assert float(refund_row["amount_zscore"]) == pytest.approx(0.0)
    # The grocery z-scores should be modest, not blown out by the refund.
    grocery_zs = out[out["description"].str.startswith("GROC")]["amount_zscore"]
    assert (grocery_zs.abs() < 5.0).all()


# ---------------------------------------------------------------------------
# Row order preservation
# ---------------------------------------------------------------------------


def test_row_order_preserved() -> None:
    rows = [
        _txn(d=date(2026, 1, 10), desc="A", amt=-1.0),
        _txn(d=date(2026, 1, 5), desc="B", amt=-2.0),
        _txn(d=date(2026, 1, 15), desc="C", amt=-3.0),
    ]
    input_df = pd.DataFrame(rows)
    out = TransactionFeaturizer().featurize(input_df)
    assert list(out["description"]) == ["A", "B", "C"]
