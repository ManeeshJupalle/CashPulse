"""Tests for the Phase-3 FeatureStore (SQLite persistence)."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from cashpulse.features.feature_store import FeatureStore
from cashpulse.features.payday_detector import (
    PaydayPattern,
    PaydayPatternType,
)
from cashpulse.features.recurrence_detector import (
    RecurringCharge,
    RecurringTrend,
)
from cashpulse.features.rolling_features import RollingFeaturizer
from cashpulse.features.transaction_features import TransactionFeaturizer

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_store_creates_all_feature_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "fs.db"
    FeatureStore(db_path)
    with sqlite3.connect(db_path) as conn:
        names = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    for table in (
        "transaction_features",
        "daily_features",
        "recurring_charges",
        "payday_patterns",
    ):
        assert table in names


# ---------------------------------------------------------------------------
# Per-transaction features
# ---------------------------------------------------------------------------


def _build_transaction_features() -> pd.DataFrame:
    rows = [
        {
            "date": pd.Timestamp(date(2026, 1, 5)),
            "description": "NETFLIX.COM",
            "amount": -15.49,
            "account_id": "chase",
        },
        {
            "date": pd.Timestamp(date(2026, 2, 5)),
            "description": "NETFLIX.COM",
            "amount": -15.49,
            "account_id": "chase",
        },
        {
            "date": pd.Timestamp(date(2026, 1, 10)),
            "description": "STARBUCKS",
            "amount": -5.85,
            "account_id": "chase",
        },
    ]
    df = pd.DataFrame(rows)
    out = TransactionFeaturizer().featurize(df)
    out.insert(0, "transaction_id", range(1, len(out) + 1))
    return out


def test_save_and_fetch_transaction_features(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    features = _build_transaction_features()
    n = store.save_transaction_features(features)
    assert n == len(features)
    fetched = store.fetch_transaction_features()
    assert len(fetched) == len(features)
    # The column set covers every per-transaction feature.
    for col in (
        "day_of_week",
        "day_of_month",
        "week_of_year",
        "month",
        "is_weekend",
        "is_payday_proximity",
        "is_recurring",
        "merchant_frequency",
        "amount_zscore",
        "time_since_last_same_merchant",
    ):
        assert col in fetched.columns


def test_transaction_features_idempotent(tmp_path: Path) -> None:
    """Re-saving the same features doesn't grow the table."""
    store = FeatureStore(tmp_path / "fs.db")
    features = _build_transaction_features()
    store.save_transaction_features(features)
    store.save_transaction_features(features)
    assert store.count_transaction_features() == len(features)


def test_save_transaction_features_rejects_missing_columns(
    tmp_path: Path,
) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    bad = pd.DataFrame({"transaction_id": [1]})
    with pytest.raises(ValueError, match="missing columns"):
        store.save_transaction_features(bad)


def test_empty_transaction_features_writes_zero(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    assert store.save_transaction_features(pd.DataFrame()) == 0


# ---------------------------------------------------------------------------
# Daily features
# ---------------------------------------------------------------------------


def _build_daily_features() -> pd.DataFrame:
    rows = []
    for i in range(30):
        d = date(2026, 1, 1) + timedelta(days=i)
        rows.append(
            {
                "date": pd.Timestamp(d),
                "amount": -100.0,
                "balance": 5000.0 - 100.0 * i,
                "category": "Food",
                "is_recurring": False,
            }
        )
    rows.append(
        {
            "date": pd.Timestamp(date(2026, 1, 15)),
            "amount": 3000.0,
            "balance": 5000.0 - 100.0 * 14 + 3000.0,
            "category": None,
            "is_recurring": False,
        }
    )
    return RollingFeaturizer().compute_daily(pd.DataFrame(rows))


def test_save_and_fetch_daily_features_round_trip(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    daily = _build_daily_features()
    n = store.save_daily_features(daily)
    assert n == len(daily)

    fetched = store.fetch_daily_features()
    assert len(fetched) == len(daily)
    for col in (
        "daily_net_cashflow",
        "rolling_spend_30d",
        "savings_rate_30d",
        "income_regularity_score",
    ):
        assert col in fetched.columns

    # Category-share columns rehydrated from JSON.
    food_col = "category_spend_ratio_food_30d"
    assert food_col in fetched.columns
    assert (fetched[food_col] >= 0).all()


def test_save_daily_features_replaces(tmp_path: Path) -> None:
    """Saving a fresh frame deletes the prior one (rolling features are
    always recomputed from scratch)."""
    store = FeatureStore(tmp_path / "fs.db")
    daily = _build_daily_features()
    store.save_daily_features(daily)
    smaller = daily.iloc[:5]
    store.save_daily_features(smaller)
    fetched = store.fetch_daily_features()
    assert len(fetched) == len(smaller)


# ---------------------------------------------------------------------------
# Recurring charges
# ---------------------------------------------------------------------------


def _build_recurring_charge() -> RecurringCharge:
    history = [
        (date(2026, m, 3), -15.49) for m in range(1, 7)
    ]
    return RecurringCharge(
        merchant="NETFLIX.COM",
        account_id="chase",
        category="Subscriptions & Recurring",
        subcategory="Streaming",
        amount=-15.49,
        period_days=30,
        period_label="monthly",
        confidence=0.95,
        amount_cv=0.0,
        price_history=tuple(history),
        trend=RecurringTrend.STABLE,
        next_expected_date=date(2026, 7, 3),
    )


def test_save_and_fetch_recurring_charges(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    charge = _build_recurring_charge()
    assert store.save_recurring_charges([charge]) == 1
    fetched = store.fetch_recurring_charges()
    assert len(fetched) == 1
    out = fetched[0]
    assert out.merchant == "NETFLIX.COM"
    assert out.period_label == "monthly"
    assert out.confidence == pytest.approx(0.95)
    assert out.trend == RecurringTrend.STABLE
    assert out.next_expected_date == date(2026, 7, 3)
    assert len(out.price_history) == 6
    first_date, first_amount = out.price_history[0]
    assert first_date == date(2026, 1, 3)
    assert first_amount == pytest.approx(-15.49)


def test_save_recurring_replaces(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    store.save_recurring_charges([_build_recurring_charge()])
    # Re-save with an empty list — should clear the table.
    store.save_recurring_charges([])
    assert store.fetch_recurring_charges() == []


# ---------------------------------------------------------------------------
# Payday patterns
# ---------------------------------------------------------------------------


def _build_payday_pattern() -> PaydayPattern:
    payday_dates = tuple(
        date(2026, 1, 9) + timedelta(days=14 * i) for i in range(6)
    )
    return PaydayPattern(
        account_id="chase",
        pattern=PaydayPatternType.BIWEEKLY,
        typical_days_of_month=(9, 23),
        average_amount=2800.0,
        median_interval_days=14.0,
        confidence=0.95,
        next_payday=date(2026, 4, 17),
        payday_dates=payday_dates,
    )


def test_save_and_fetch_payday_patterns(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    pattern = _build_payday_pattern()
    assert store.save_payday_patterns([pattern]) == 1
    fetched = store.fetch_payday_patterns()
    assert len(fetched) == 1
    out = fetched[0]
    assert out.account_id == "chase"
    assert out.pattern == PaydayPatternType.BIWEEKLY
    assert out.typical_days_of_month == (9, 23)
    assert out.next_payday == date(2026, 4, 17)
    assert len(out.payday_dates) == 6


def test_save_payday_patterns_replaces(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "fs.db")
    store.save_payday_patterns([_build_payday_pattern()])
    store.save_payday_patterns([])
    assert store.fetch_payday_patterns() == []
