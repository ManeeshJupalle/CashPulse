"""Tests for the rolling-window featurizer."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from cashpulse.features.rolling_features import (
    ROLLING_WINDOWS,
    TOP_LEVEL_CATEGORIES,
    RollingFeaturizer,
    _share_column_name,
)


def _txn(
    *,
    d: date,
    amt: float,
    balance: float | None = None,
    is_recurring: bool = False,
    category: str | None = None,
) -> dict[str, object]:
    return {
        "date": pd.Timestamp(d),
        "amount": amt,
        "balance": balance,
        "is_recurring": is_recurring,
        "category": category,
    }


# ---------------------------------------------------------------------------
# Schema / shape
# ---------------------------------------------------------------------------


def test_empty_input_returns_empty_frame() -> None:
    df = pd.DataFrame(columns=["date", "amount"])
    assert RollingFeaturizer().compute_daily(df).empty


def test_missing_required_column_raises() -> None:
    df = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")]})
    with pytest.raises(ValueError, match="missing columns"):
        RollingFeaturizer().compute_daily(df)


def test_output_columns_present_for_each_window() -> None:
    rows = [
        _txn(d=date(2026, 1, 5), amt=-10.0),
        _txn(d=date(2026, 1, 10), amt=2000.0),
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    for w in ROLLING_WINDOWS:
        assert f"rolling_spend_{w}d" in out.columns
        assert f"rolling_income_{w}d" in out.columns
    assert "savings_rate_30d" in out.columns
    assert "subscription_burden_ratio" in out.columns
    assert "income_regularity_score" in out.columns
    assert "spend_velocity" in out.columns
    assert "burn_rate_acceleration" in out.columns


def test_output_has_one_row_per_day() -> None:
    rows = [
        _txn(d=date(2026, 1, 1), amt=-10.0),
        _txn(d=date(2026, 1, 5), amt=-20.0),  # 4 day gap
        _txn(d=date(2026, 1, 10), amt=2000.0),  # another gap
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    # 1 → 10 inclusive = 10 days
    assert len(out) == 10
    assert out.index.min() == pd.Timestamp("2026-01-01")
    assert out.index.max() == pd.Timestamp("2026-01-10")


# ---------------------------------------------------------------------------
# Daily aggregations
# ---------------------------------------------------------------------------


def test_daily_net_cashflow_aggregates() -> None:
    rows = [
        _txn(d=date(2026, 1, 1), amt=-10.0),
        _txn(d=date(2026, 1, 1), amt=-20.0),
        _txn(d=date(2026, 1, 1), amt=100.0),
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    row = out.loc[pd.Timestamp("2026-01-01")]
    assert row["daily_net_cashflow"] == pytest.approx(70.0)
    assert row["daily_spend"] == pytest.approx(30.0)
    assert row["daily_income"] == pytest.approx(100.0)


def test_empty_days_are_zero() -> None:
    rows = [
        _txn(d=date(2026, 1, 1), amt=-10.0),
        _txn(d=date(2026, 1, 5), amt=-20.0),
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    quiet_day = out.loc[pd.Timestamp("2026-01-03")]
    assert quiet_day["daily_spend"] == 0.0
    assert quiet_day["daily_income"] == 0.0
    assert quiet_day["daily_net_cashflow"] == 0.0


# ---------------------------------------------------------------------------
# Rolling sums
# ---------------------------------------------------------------------------


def test_rolling_spend_sums_window() -> None:
    # 10 days of $10 spend → 7-day rolling sum hits $70 by day 7.
    rows = [
        _txn(d=date(2026, 1, 1) + timedelta(days=i), amt=-10.0)
        for i in range(10)
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    assert out["rolling_spend_7d"].iloc[6] == pytest.approx(70.0)
    assert out["rolling_spend_7d"].iloc[9] == pytest.approx(70.0)


# ---------------------------------------------------------------------------
# Savings rate
# ---------------------------------------------------------------------------


def test_savings_rate_when_income_exceeds_spend() -> None:
    # 30 days of $100/day income, $50/day spend → savings rate ≈ 50%.
    rows = []
    for i in range(30):
        d = date(2026, 1, 1) + timedelta(days=i)
        rows.append(_txn(d=d, amt=100.0))
        rows.append(_txn(d=d, amt=-50.0))
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    final = out["savings_rate_30d"].iloc[-1]
    assert final == pytest.approx(0.5, abs=0.05)


def test_savings_rate_negative_when_overspending() -> None:
    rows = []
    for i in range(30):
        d = date(2026, 1, 1) + timedelta(days=i)
        rows.append(_txn(d=d, amt=100.0))
        rows.append(_txn(d=d, amt=-150.0))
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    assert out["savings_rate_30d"].iloc[-1] < 0


# ---------------------------------------------------------------------------
# Subscription burden
# ---------------------------------------------------------------------------


def test_subscription_burden_zero_without_recurring_flag() -> None:
    rows = [
        _txn(d=date(2026, 1, m * 3), amt=-15.0)
        for m in range(1, 8)
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    assert (out["subscription_burden_ratio"] == 0.0).all()


def test_subscription_burden_uses_recurring_flag() -> None:
    rows: list[dict[str, object]] = []
    # 30 days of $100/day income
    for i in range(30):
        d = date(2026, 1, 1) + timedelta(days=i)
        rows.append(_txn(d=d, amt=100.0))
    # One recurring $300 charge mid-month
    rows.append(_txn(d=date(2026, 1, 15), amt=-300.0, is_recurring=True))
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    final = out["subscription_burden_ratio"].iloc[-1]
    # $300 recurring / $3000 income ≈ 0.1
    assert final == pytest.approx(0.1, abs=0.02)


# ---------------------------------------------------------------------------
# Balance trend + runway
# ---------------------------------------------------------------------------


def test_balance_trend_slope_for_steadily_declining_account() -> None:
    rows = []
    balance = 5000.0
    for i in range(15):
        balance -= 100.0
        rows.append(
            _txn(
                d=date(2026, 1, 1) + timedelta(days=i),
                amt=-100.0,
                balance=balance,
            )
        )
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    slope = out["rolling_balance_trend_7d"].iloc[-1]
    assert slope < 0  # declining
    assert slope == pytest.approx(-100.0, abs=10.0)


def test_emergency_runway_days_finite_when_balance_present() -> None:
    rows = []
    for i in range(30):
        rows.append(
            _txn(
                d=date(2026, 1, 1) + timedelta(days=i),
                amt=-100.0,
                balance=10000.0,
            )
        )
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    runway = out["emergency_runway_days"].iloc[-1]
    # Balance 10k / avg spend 100/day = 100 days.
    assert runway == pytest.approx(100.0, abs=2.0)


# ---------------------------------------------------------------------------
# Category shares
# ---------------------------------------------------------------------------


def test_category_shares_sum_to_one_when_complete() -> None:
    rows = []
    for i in range(30):
        d = date(2026, 1, 1) + timedelta(days=i)
        rows.append(_txn(d=d, amt=-60.0, category="Food"))
        rows.append(_txn(d=d, amt=-40.0, category="Transportation"))
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    food_col = _share_column_name("Food", 30)
    txp_col = _share_column_name("Transportation", 30)
    final_food = out[food_col].iloc[-1]
    final_txp = out[txp_col].iloc[-1]
    assert final_food == pytest.approx(0.6, abs=0.02)
    assert final_txp == pytest.approx(0.4, abs=0.02)


def test_category_share_columns_exist_for_every_taxonomy_cat() -> None:
    rows = [_txn(d=date(2026, 1, 1), amt=-50.0, category="Food")]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    for cat in TOP_LEVEL_CATEGORIES:
        assert _share_column_name(cat, 30) in out.columns


# ---------------------------------------------------------------------------
# Income regularity score
# ---------------------------------------------------------------------------


def test_income_regularity_high_for_biweekly_paychecks() -> None:
    rows = [
        _txn(d=date(2026, 1, 9) + timedelta(days=14 * i), amt=2800.0)
        for i in range(8)
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    assert out["income_regularity_score"].iloc[-1] >= 0.9


def test_income_regularity_low_for_irregular_income() -> None:
    irregular_dates = [3, 17, 22, 51, 95, 108]  # wide spread of intervals
    rows = [
        _txn(d=date(2026, 1, 1) + timedelta(days=delta), amt=2500.0)
        for delta in irregular_dates
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    # Irregular cadence should land well below the biweekly score (>= 0.9).
    assert out["income_regularity_score"].iloc[-1] < 0.7


# ---------------------------------------------------------------------------
# Velocity / acceleration sanity
# ---------------------------------------------------------------------------


def test_spend_velocity_zero_for_constant_spend() -> None:
    rows = [
        _txn(d=date(2026, 1, 1) + timedelta(days=i), amt=-10.0)
        for i in range(20)
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    # After the warm-up, 7-day spend is constant → velocity 0.
    assert out["spend_velocity"].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_burn_rate_acceleration_picks_up_spending_spike() -> None:
    rows = [
        _txn(d=date(2026, 1, 1) + timedelta(days=i), amt=-10.0)
        for i in range(10)
    ]
    rows.append(_txn(d=date(2026, 1, 11), amt=-500.0))  # spike
    rows.append(_txn(d=date(2026, 1, 12), amt=-10.0))   # back to normal
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    accel_spike = out["burn_rate_acceleration"].loc[pd.Timestamp("2026-01-11")]
    assert accel_spike > 100  # large positive 2nd derivative


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def test_balance_trend_zero_when_no_balance_column() -> None:
    rows = [
        _txn(d=date(2026, 1, 1) + timedelta(days=i), amt=-50.0)
        for i in range(15)
    ]
    out = RollingFeaturizer().compute_daily(pd.DataFrame(rows))
    for w in ROLLING_WINDOWS:
        assert (out[f"rolling_balance_trend_{w}d"] == 0.0).all()
    assert np.isnan(out["emergency_runway_days"].iloc[-1])
