"""Tests for the payday cadence detector."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from cashpulse.features.payday_detector import (
    PaydayDetector,
    PaydayPatternType,
    days_to_nearest_payday,
)


def _txn(d: date, amount: float, acct: str = "checking") -> dict[str, object]:
    return {"date": pd.Timestamp(d), "amount": amount, "account_id": acct}


# ---------------------------------------------------------------------------
# Biweekly
# ---------------------------------------------------------------------------


def test_detects_biweekly_payroll() -> None:
    start = date(2026, 1, 9)  # Friday
    rows = [_txn(start + timedelta(days=14 * i), 2800.0) for i in range(8)]
    df = pd.DataFrame(rows)
    detector = PaydayDetector()
    patterns = detector.detect(df)
    assert len(patterns) == 1
    assert patterns[0].pattern == PaydayPatternType.BIWEEKLY
    assert patterns[0].confidence >= 0.9
    assert patterns[0].average_amount == pytest.approx(2800.0)
    assert patterns[0].median_interval_days == pytest.approx(14.0)
    # Next payday should be exactly 14 days after the last one.
    last = rows[-1]["date"].date()  # type: ignore[attr-defined]
    assert patterns[0].next_payday == last + timedelta(days=14)


def test_biweekly_with_one_day_jitter() -> None:
    """Bank-posting jitter (±1 day) should still classify as biweekly."""
    jittered = [0, 14, 27, 42, 56, 71, 84, 98]  # mostly 14, occasional 13/15
    start = date(2026, 1, 9)
    rows = [_txn(start + timedelta(days=offset), 2800.0) for offset in jittered]
    df = pd.DataFrame(rows)
    pattern = PaydayDetector().detect(df)[0]
    assert pattern.pattern == PaydayPatternType.BIWEEKLY
    assert pattern.confidence >= 0.75


# ---------------------------------------------------------------------------
# Monthly
# ---------------------------------------------------------------------------


def test_detects_monthly_payroll() -> None:
    rows = [_txn(date(2026, m, 28), 5500.0) for m in range(1, 9)]
    df = pd.DataFrame(rows)
    pattern = PaydayDetector().detect(df)[0]
    assert pattern.pattern == PaydayPatternType.MONTHLY
    assert pattern.confidence >= 0.85
    assert pattern.typical_days_of_month == (28,)


# ---------------------------------------------------------------------------
# Semi-monthly
# ---------------------------------------------------------------------------


def test_detects_semi_monthly_payroll() -> None:
    days_per_month = [(1, 15), (1, 15), (1, 15), (1, 15), (1, 15)]
    rows: list[dict[str, object]] = []
    for i, (a, b) in enumerate(days_per_month, start=1):
        rows.append(_txn(date(2026, i, a), 2200.0))
        rows.append(_txn(date(2026, i, b), 2200.0))
    df = pd.DataFrame(rows)
    pattern = PaydayDetector().detect(df)[0]
    assert pattern.pattern == PaydayPatternType.SEMI_MONTHLY
    assert pattern.typical_days_of_month == (1, 15)


# ---------------------------------------------------------------------------
# Irregular / not enough data
# ---------------------------------------------------------------------------


def test_too_few_inflows_returns_irregular() -> None:
    rows = [
        _txn(date(2026, 1, 15), 2000.0),
        _txn(date(2026, 3, 22), 2000.0),
    ]
    df = pd.DataFrame(rows)
    pattern = PaydayDetector().detect(df)[0]
    assert pattern.pattern == PaydayPatternType.IRREGULAR
    assert pattern.confidence == 0.0


def test_ignores_small_inflows() -> None:
    """Tiny credits (refunds, interest) shouldn't anchor the pattern."""
    big_paydays = [_txn(date(2026, m, 15), 4000.0) for m in range(1, 6)]
    rows = [
        *big_paydays,
        _txn(date(2026, 1, 5), 12.50),  # interest credit
        _txn(date(2026, 2, 12), 8.25),
        _txn(date(2026, 3, 3), 42.00),
    ]
    df = pd.DataFrame(rows)
    pattern = PaydayDetector().detect(df)[0]
    assert pattern.pattern == PaydayPatternType.MONTHLY
    assert pattern.average_amount == pytest.approx(4000.0)


def test_ignores_outlier_bonus() -> None:
    """A one-off large bonus shouldn't disrupt the detected cadence."""
    rows = [_txn(date(2026, 1, 9) + timedelta(days=14 * i), 2800.0) for i in range(6)]
    rows.append(_txn(date(2026, 4, 3), 15000.0))  # annual bonus
    df = pd.DataFrame(rows)
    pattern = PaydayDetector().detect(df)[0]
    assert pattern.pattern == PaydayPatternType.BIWEEKLY


# ---------------------------------------------------------------------------
# Multi-account
# ---------------------------------------------------------------------------


def test_per_account_detection() -> None:
    biweekly = [
        _txn(date(2026, 1, 9) + timedelta(days=14 * i), 2800.0, "checking")
        for i in range(6)
    ]
    monthly = [
        _txn(date(2026, m, 28), 5500.0, "freelance")
        for m in range(1, 7)
    ]
    df = pd.DataFrame(biweekly + monthly)
    patterns = {p.account_id: p for p in PaydayDetector().detect(df)}
    assert patterns["checking"].pattern == PaydayPatternType.BIWEEKLY
    assert patterns["freelance"].pattern == PaydayPatternType.MONTHLY


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_dataframe_returns_empty() -> None:
    df = pd.DataFrame(columns=["date", "amount", "account_id"])
    assert PaydayDetector().detect(df) == []


def test_no_positive_inflows() -> None:
    rows = [_txn(date(2026, 1, 1), -100.0)] * 5
    df = pd.DataFrame(rows)
    pattern = PaydayDetector().detect(df)[0]
    assert pattern.pattern == PaydayPatternType.IRREGULAR


# ---------------------------------------------------------------------------
# days_to_nearest_payday helper
# ---------------------------------------------------------------------------


def test_days_to_nearest_payday_basic() -> None:
    paydays = [date(2026, 1, 9), date(2026, 1, 23), date(2026, 2, 6)]
    # Target on payday
    assert days_to_nearest_payday(date(2026, 1, 9), paydays) == 0
    # Halfway between two paydays — picks whichever is closer
    assert days_to_nearest_payday(date(2026, 1, 14), paydays) == -5
    # Before all paydays — nearest is the first
    assert days_to_nearest_payday(date(2026, 1, 1), paydays) == 8


def test_days_to_nearest_payday_empty_returns_sentinel() -> None:
    result = days_to_nearest_payday(date(2026, 1, 1), [])
    assert result > 10**6  # massive sentinel value
