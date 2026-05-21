"""Tests for the subscription-creep detector."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from cashpulse.features.recurrence_detector import (
    RecurringCharge,
    RecurringTrend,
)
from cashpulse.models.anomaly.subscription_creep import (
    SubscriptionAlertKind,
    SubscriptionCreepDetector,
    alerts_to_dataframe,
)


def _charge(
    *,
    merchant: str,
    history: list[tuple[date, float]],
    period_label: str = "monthly",
    period_days: int = 30,
    account_id: str = "chase",
    category: str | None = "Subscriptions & Recurring",
    subcategory: str | None = "Streaming",
) -> RecurringCharge:
    amounts = [a for _, a in history]
    amount = sum(amounts) / len(amounts)
    return RecurringCharge(
        merchant=merchant,
        account_id=account_id,
        category=category,
        subcategory=subcategory,
        amount=amount,
        period_days=period_days,
        period_label=period_label,
        confidence=0.95,
        amount_cv=0.0,
        price_history=tuple(history),
        trend=RecurringTrend.STABLE,
        next_expected_date=history[-1][0] + timedelta(days=period_days),
    )


# ---------------------------------------------------------------------------
# Price increase
# ---------------------------------------------------------------------------


def test_detects_price_increase() -> None:
    charge = _charge(
        merchant="NETFLIX.COM",
        history=[
            (date(2026, 1, 3), -15.49),
            (date(2026, 2, 3), -15.49),
            (date(2026, 3, 3), -17.99),  # +$2.50 jump
            (date(2026, 4, 3), -17.99),
        ],
    )
    alerts = SubscriptionCreepDetector().detect([charge])
    price_alerts = [a for a in alerts if a.kind == SubscriptionAlertKind.PRICE_INCREASE]
    assert len(price_alerts) == 1
    alert = price_alerts[0]
    assert alert.merchant == "NETFLIX.COM"
    assert alert.metadata["delta"] == pytest.approx(2.50, rel=1e-3)
    assert "NETFLIX" in alert.message


def test_no_alert_for_stable_price() -> None:
    charge = _charge(
        merchant="STABLE SUB",
        history=[(date(2026, m, 3), -10.00) for m in range(1, 6)],
    )
    alerts = SubscriptionCreepDetector().detect([charge])
    price_alerts = [a for a in alerts if a.kind == SubscriptionAlertKind.PRICE_INCREASE]
    assert price_alerts == []


def test_below_threshold_no_alert() -> None:
    """A $0.30 bump shouldn't trigger; the threshold is $0.50."""
    charge = _charge(
        merchant="TINY DRIFT",
        history=[
            (date(2026, 1, 3), -10.00),
            (date(2026, 2, 3), -10.30),
            (date(2026, 3, 3), -10.30),
        ],
    )
    alerts = SubscriptionCreepDetector().detect([charge])
    assert all(a.kind != SubscriptionAlertKind.PRICE_INCREASE for a in alerts)


def test_threshold_configurable() -> None:
    """Tightening the threshold to $0.25 raises the tiny drift alert."""
    charge = _charge(
        merchant="TINY DRIFT",
        history=[
            (date(2026, 1, 3), -10.00),
            (date(2026, 2, 3), -10.30),
            (date(2026, 3, 3), -10.30),
        ],
    )
    detector = SubscriptionCreepDetector(price_change_threshold=0.25)
    alerts = detector.detect([charge])
    assert any(a.kind == SubscriptionAlertKind.PRICE_INCREASE for a in alerts)


# ---------------------------------------------------------------------------
# Cumulative creep
# ---------------------------------------------------------------------------


def test_cumulative_creep_alert() -> None:
    netflix = _charge(
        merchant="NETFLIX",
        history=[
            (date(2026, 1, 3), -15.49),
            (date(2026, 2, 3), -15.49),
            (date(2026, 3, 3), -17.49),
        ],
    )
    spotify = _charge(
        merchant="SPOTIFY",
        history=[
            (date(2026, 1, 7), -9.99),
            (date(2026, 2, 7), -10.99),
            (date(2026, 3, 7), -11.99),
        ],
    )
    disney = _charge(
        merchant="DISNEY+",
        history=[
            (date(2026, 1, 12), -7.99),
            (date(2026, 2, 12), -9.99),
        ],
    )
    alerts = SubscriptionCreepDetector().detect(
        [netflix, spotify, disney], as_of=date(2026, 3, 15)
    )
    cumulative = [
        a for a in alerts if a.kind == SubscriptionAlertKind.CUMULATIVE_CREEP
    ]
    assert len(cumulative) == 1
    assert cumulative[0].metadata["total_increase"] >= 5.0


def test_no_cumulative_alert_for_small_total() -> None:
    netflix = _charge(
        merchant="NETFLIX",
        history=[
            (date(2026, 1, 3), -15.49),
            (date(2026, 2, 3), -15.49),
            (date(2026, 3, 3), -16.49),  # only $1 increase
        ],
    )
    alerts = SubscriptionCreepDetector().detect(
        [netflix], as_of=date(2026, 3, 15)
    )
    assert all(a.kind != SubscriptionAlertKind.CUMULATIVE_CREEP for a in alerts)


# ---------------------------------------------------------------------------
# New subscriptions
# ---------------------------------------------------------------------------


def test_detects_new_subscription() -> None:
    """First occurrence within lookback days → flagged as new."""
    new_sub = _charge(
        merchant="HOT NEW APP",
        history=[
            (date(2026, 6, 15), -29.99),
            (date(2026, 7, 15), -29.99),
            (date(2026, 8, 1), -29.99),
        ],
    )
    alerts = SubscriptionCreepDetector().detect(
        [new_sub], as_of=date(2026, 8, 5)
    )
    new_alerts = [
        a for a in alerts if a.kind == SubscriptionAlertKind.NEW_SUBSCRIPTION
    ]
    assert len(new_alerts) == 1
    assert new_alerts[0].metadata["first_seen"] == "2026-06-15"


def test_old_subscription_not_flagged_as_new() -> None:
    old_sub = _charge(
        merchant="LONG STANDING",
        history=[(date(2025, m, 3), -10.00) for m in range(1, 7)],
    )
    alerts = SubscriptionCreepDetector().detect(
        [old_sub], as_of=date(2026, 7, 10)
    )
    assert all(a.kind != SubscriptionAlertKind.NEW_SUBSCRIPTION for a in alerts)


# ---------------------------------------------------------------------------
# Zombie subscriptions
# ---------------------------------------------------------------------------


def test_detects_zombie_subscription() -> None:
    gym = _charge(
        merchant="CRUNCH FITNESS",
        history=[
            (date(2026, m, 5), -29.99) for m in range(1, 7)
        ],
        category="Subscriptions & Recurring",
        subcategory="Memberships",
        account_id="chase",
    )
    transactions = pd.DataFrame(
        [
            # Six months of recurring charges — no other gym/fitness spend.
            {
                "date": pd.Timestamp(date(2026, m, 5)),
                "description": "CRUNCH FITNESS",
                "amount": -29.99,
                "account_id": "chase",
                "subcategory": "Memberships",
            }
            for m in range(1, 7)
        ]
    )
    alerts = SubscriptionCreepDetector(
        zombie_lookback_days=180
    ).detect(
        [gym], transactions=transactions, as_of=date(2026, 7, 1)
    )
    zombie_alerts = [a for a in alerts if a.kind == SubscriptionAlertKind.ZOMBIE]
    assert len(zombie_alerts) == 1


def test_zombie_own_subscription_charges_do_not_count_as_usage() -> None:
    """Recurring charge rows must not suppress the zombie alert."""
    gym = _charge(
        merchant="CRUNCH FITNESS",
        history=[(date(2026, m, 5), -29.99) for m in range(1, 4)],
        category="Health",
        subcategory="Fitness",
        account_id="chase",
    )
    transactions = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(date(2026, m, 5)),
                "description": "CHECKCARD 0401 CRUNCH FITNESS AUSTIN TX",
                "amount": -29.99,
                "account_id": "chase",
                "subcategory": "Fitness",
            }
            for m in range(1, 4)
        ]
    )
    alerts = SubscriptionCreepDetector(zombie_lookback_days=90).detect(
        [gym], transactions=transactions, as_of=date(2026, 4, 1)
    )
    assert any(a.kind == SubscriptionAlertKind.ZOMBIE for a in alerts)


def test_zombie_skipped_when_usage_present() -> None:
    gym = _charge(
        merchant="CRUNCH FITNESS",
        history=[
            (date(2026, m, 5), -29.99) for m in range(1, 7)
        ],
        category="Health",
        subcategory="Fitness",
        account_id="chase",
    )
    transactions = pd.DataFrame(
        [
            *[
                {
                    "date": pd.Timestamp(date(2026, m, 5)),
                    "description": "CRUNCH FITNESS",
                    "amount": -29.99,
                    "account_id": "chase",
                    "subcategory": "Fitness",
                }
                for m in range(1, 7)
            ],
            # Real usage signal — fitness purchase outside the membership.
            {
                "date": pd.Timestamp(date(2026, 6, 10)),
                "description": "REI TRAIL SHOES",
                "amount": -85.00,
                "account_id": "chase",
                "subcategory": "Fitness",
            },
        ]
    )
    alerts = SubscriptionCreepDetector(zombie_lookback_days=60).detect(
        [gym], transactions=transactions, as_of=date(2026, 7, 1)
    )
    assert all(a.kind != SubscriptionAlertKind.ZOMBIE for a in alerts)


def test_zombie_ignored_for_non_usage_categories() -> None:
    """Subcategories like ATM Withdrawals shouldn't be zombie-checked."""
    bill = _charge(
        merchant="VERIZON",
        history=[(date(2026, m, 5), -85.00) for m in range(1, 5)],
        category="Housing",
        subcategory="Utilities",
        account_id="chase",
    )
    transactions = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(date(2026, m, 5)),
                "description": "VERIZON",
                "amount": -85.00,
                "account_id": "chase",
                "subcategory": "Utilities",
            }
            for m in range(1, 5)
        ]
    )
    alerts = SubscriptionCreepDetector().detect(
        [bill], transactions=transactions, as_of=date(2026, 5, 1)
    )
    assert all(a.kind != SubscriptionAlertKind.ZOMBIE for a in alerts)


# ---------------------------------------------------------------------------
# Output structure
# ---------------------------------------------------------------------------


def test_alerts_sorted_by_severity() -> None:
    charges = [
        _charge(
            merchant="BIG JUMP",
            history=[
                (date(2026, 1, 3), -10.00),
                (date(2026, 2, 3), -10.00),
                (date(2026, 3, 3), -25.00),  # large jump
            ],
        ),
        _charge(
            merchant="SMALL JUMP",
            history=[
                (date(2026, 1, 7), -10.00),
                (date(2026, 2, 7), -10.00),
                (date(2026, 3, 7), -10.75),  # small jump
            ],
        ),
    ]
    alerts = SubscriptionCreepDetector().detect(charges)
    severities = [a.severity for a in alerts]
    assert severities == sorted(severities, reverse=True)


def test_empty_input_returns_empty() -> None:
    assert SubscriptionCreepDetector().detect([]) == []


def test_alerts_to_dataframe() -> None:
    charge = _charge(
        merchant="NETFLIX",
        history=[
            (date(2026, 1, 3), -15.49),
            (date(2026, 2, 3), -17.49),
            (date(2026, 3, 3), -17.49),
        ],
    )
    alerts = SubscriptionCreepDetector().detect([charge])
    df = alerts_to_dataframe(alerts)
    assert not df.empty
    assert "kind" in df.columns
    assert "severity" in df.columns


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path: Path) -> None:
    detector = SubscriptionCreepDetector(
        price_change_threshold=0.75,
        cumulative_alert_threshold=10.0,
    )
    detector.save(tmp_path / "model")
    loaded = SubscriptionCreepDetector.load(tmp_path / "model")
    assert loaded.price_change_threshold == pytest.approx(0.75)
    assert loaded.cumulative_alert_threshold == pytest.approx(10.0)
