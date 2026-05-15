"""Tests for the recurring-charge detector."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from cashpulse.features.recurrence_detector import (
    RecurrenceDetector,
    RecurringTrend,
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
# Schema / inputs
# ---------------------------------------------------------------------------


def test_empty_dataframe_returns_empty() -> None:
    df = pd.DataFrame(
        columns=["date", "description", "amount", "account_id"]
    )
    assert RecurrenceDetector().detect(df) == []


def test_missing_required_column_raises() -> None:
    df = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "amount": [-10]})
    with pytest.raises(ValueError, match="missing required columns"):
        RecurrenceDetector().detect(df)


def test_min_occurrences_too_low_raises() -> None:
    with pytest.raises(ValueError, match=">= 3"):
        RecurrenceDetector(min_occurrences=2)


# ---------------------------------------------------------------------------
# Periodicity detection — happy paths
# ---------------------------------------------------------------------------


def test_detects_monthly_subscription() -> None:
    rows = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49)
        for m in range(1, 7)
    ]
    charges = RecurrenceDetector().detect(pd.DataFrame(rows))
    assert len(charges) == 1
    c = charges[0]
    assert c.period_label == "monthly"
    assert c.period_days == 30
    assert c.confidence >= 0.7
    assert c.amount == pytest.approx(-15.49)
    assert c.amount_cv == pytest.approx(0.0)
    assert c.trend == RecurringTrend.STABLE


def test_detects_weekly_charge() -> None:
    start = date(2026, 1, 5)
    rows = [
        _txn(d=start + timedelta(days=7 * i), desc="GYM WEEKLY", amt=-25.00)
        for i in range(8)
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    assert charge.period_label == "weekly"


def test_detects_biweekly_charge() -> None:
    start = date(2026, 1, 9)
    rows = [
        _txn(d=start + timedelta(days=14 * i), desc="BIWEEKLY GYM", amt=-29.99)
        for i in range(6)
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    assert charge.period_label == "biweekly"


def test_detects_quarterly_charge() -> None:
    rows = [
        _txn(d=date(2026, 1, 15), desc="QUARTERLY TAX", amt=-1500.00),
        _txn(d=date(2026, 4, 15), desc="QUARTERLY TAX", amt=-1500.00),
        _txn(d=date(2026, 7, 15), desc="QUARTERLY TAX", amt=-1500.00),
        _txn(d=date(2026, 10, 15), desc="QUARTERLY TAX", amt=-1500.00),
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    assert charge.period_label == "quarterly"


# ---------------------------------------------------------------------------
# Non-recurring cases are rejected
# ---------------------------------------------------------------------------


def test_irregular_intervals_rejected() -> None:
    rows = [
        _txn(d=date(2026, 1, 3), desc="RANDOM CAFE", amt=-12.0),
        _txn(d=date(2026, 1, 19), desc="RANDOM CAFE", amt=-15.0),
        _txn(d=date(2026, 2, 28), desc="RANDOM CAFE", amt=-18.0),
        _txn(d=date(2026, 4, 11), desc="RANDOM CAFE", amt=-9.0),
    ]
    assert RecurrenceDetector().detect(pd.DataFrame(rows)) == []


def test_variable_amounts_rejected() -> None:
    """Regular intervals but wildly different amounts shouldn't count."""
    rows = [
        _txn(d=date(2026, m, 3), desc="GAS STATION", amt=-amount)
        for m, amount in enumerate([45.0, 120.0, 60.0, 200.0, 38.0, 95.0], start=1)
    ]
    assert RecurrenceDetector().detect(pd.DataFrame(rows)) == []


def test_below_min_occurrences_rejected() -> None:
    rows = [
        _txn(d=date(2026, 1, 3), desc="NETFLIX.COM", amt=-15.49),
        _txn(d=date(2026, 2, 3), desc="NETFLIX.COM", amt=-15.49),
    ]
    assert RecurrenceDetector().detect(pd.DataFrame(rows)) == []


# ---------------------------------------------------------------------------
# Trend detection
# ---------------------------------------------------------------------------


def test_detects_increasing_trend() -> None:
    rows = [
        _txn(d=date(2026, m, 3), desc="STREAMING PRICE CREEP", amt=-amount)
        for m, amount in enumerate(
            [10.0, 10.5, 11.0, 11.5, 12.0, 12.5], start=1
        )
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    assert charge.trend == RecurringTrend.INCREASING


def test_detects_decreasing_trend() -> None:
    rows = [
        _txn(d=date(2026, m, 3), desc="STREAMING DISCOUNT", amt=-amount)
        for m, amount in enumerate(
            [15.0, 14.5, 14.0, 13.5, 13.0, 12.5], start=1
        )
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    assert charge.trend == RecurringTrend.DECREASING


def test_stable_amounts_report_stable_trend() -> None:
    rows = [
        _txn(d=date(2026, m, 3), desc="STABLE SUB", amt=-15.49)
        for m in range(1, 7)
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    assert charge.trend == RecurringTrend.STABLE


# ---------------------------------------------------------------------------
# Multi-merchant / multi-account
# ---------------------------------------------------------------------------


def test_separates_merchants() -> None:
    netflix = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49)
        for m in range(1, 7)
    ]
    spotify = [
        _txn(d=date(2026, m, 7), desc="SPOTIFY USA", amt=-10.99)
        for m in range(1, 7)
    ]
    charges = {
        c.merchant: c for c in RecurrenceDetector().detect(pd.DataFrame(netflix + spotify))
    }
    assert "NETFLIX.COM" in charges
    assert "SPOTIFY USA" in charges
    assert charges["NETFLIX.COM"].amount == pytest.approx(-15.49)
    assert charges["SPOTIFY USA"].amount == pytest.approx(-10.99)


def test_separates_accounts() -> None:
    """Same merchant on two accounts is two distinct recurring charges."""
    chase = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49, acct="chase")
        for m in range(1, 7)
    ]
    bofa = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49, acct="bofa")
        for m in range(1, 7)
    ]
    charges = RecurrenceDetector().detect(pd.DataFrame(chase + bofa))
    accounts = {c.account_id for c in charges}
    assert accounts == {"chase", "bofa"}


# ---------------------------------------------------------------------------
# Category passthrough
# ---------------------------------------------------------------------------


def test_passes_through_category_labels() -> None:
    rows = [
        _txn(
            d=date(2026, m, 3),
            desc="NETFLIX.COM",
            amt=-15.49,
            category="Subscriptions & Recurring",
            subcategory="Streaming",
        )
        for m in range(1, 7)
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    assert charge.category == "Subscriptions & Recurring"
    assert charge.subcategory == "Streaming"


# ---------------------------------------------------------------------------
# RecurringCharge metadata
# ---------------------------------------------------------------------------


def test_price_history_is_chronological() -> None:
    rows = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49)
        for m in range(1, 7)
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    dates = [d for d, _ in charge.price_history]
    assert dates == sorted(dates)
    assert len(charge.price_history) == 6


def test_next_expected_date_extrapolates() -> None:
    rows = [
        _txn(d=date(2026, m, 3), desc="NETFLIX.COM", amt=-15.49)
        for m in range(1, 7)
    ]
    charge = RecurrenceDetector().detect(pd.DataFrame(rows))[0]
    last = max(d for d, _ in charge.price_history)
    expected = last + timedelta(days=charge.period_days)
    assert charge.next_expected_date == expected


# ---------------------------------------------------------------------------
# Tight thresholds reject borderline cases
# ---------------------------------------------------------------------------


def test_tight_cv_threshold_rejects_modest_drift() -> None:
    """With cv_threshold = 0.05, even small price variations fail."""
    rows = [
        _txn(d=date(2026, m, 3), desc="DRIFTY SUB", amt=-amount)
        for m, amount in enumerate(
            [10.0, 10.5, 11.0, 11.5, 12.0, 12.5], start=1
        )
    ]
    detector = RecurrenceDetector(amount_cv_threshold=0.05)
    assert detector.detect(pd.DataFrame(rows)) == []
