"""Tests for the lifestyle-inflation detector."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from cashpulse.models.anomaly.lifestyle_inflation import (
    LifestyleAlert,
    LifestyleInflationDetector,
)


def _build_history(
    *,
    baseline_start: date,
    baseline_end: date,
    current_start: date,
    current_end: date,
    baseline_income: float = 6000.0,
    current_income: float = 7000.0,
    baseline_spend_by_cat: dict[tuple[str, str], float] | None = None,
    current_spend_by_cat: dict[tuple[str, str], float] | None = None,
) -> pd.DataFrame:
    """Build a transaction frame with controlled per-window totals.

    Income lands on day 1 of each window; per-cat spend is split evenly
    across the window.
    """
    # Place each entry mid-window so they land safely inside the
    # detector's [start, end) ranges regardless of off-by-one in date math.
    baseline_mid = baseline_start + timedelta(days=30)
    current_mid = current_start + timedelta(days=30)
    rows: list[dict[str, object]] = []
    rows.append(
        {
            "date": pd.Timestamp(baseline_mid),
            "amount": baseline_income,
            "category": "Income",
            "subcategory": "Salary/Wages",
        }
    )
    rows.append(
        {
            "date": pd.Timestamp(current_mid),
            "amount": current_income,
            "category": "Income",
            "subcategory": "Salary/Wages",
        }
    )
    if baseline_spend_by_cat:
        for (cat, subcat), total in baseline_spend_by_cat.items():
            rows.append(
                {
                    "date": pd.Timestamp(baseline_mid),
                    "amount": -total,
                    "category": cat,
                    "subcategory": subcat,
                }
            )
    if current_spend_by_cat:
        for (cat, subcat), total in current_spend_by_cat.items():
            rows.append(
                {
                    "date": pd.Timestamp(current_mid),
                    "amount": -total,
                    "category": cat,
                    "subcategory": subcat,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_missing_columns_raises() -> None:
    df = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "amount": [-10]})
    with pytest.raises(ValueError, match="missing columns"):
        LifestyleInflationDetector().detect(df)


def test_invalid_window_days() -> None:
    with pytest.raises(ValueError, match="window_days"):
        LifestyleInflationDetector(window_days=10)


def test_empty_input_returns_empty() -> None:
    df = pd.DataFrame(columns=["date", "amount", "category", "subcategory"])
    assert LifestyleInflationDetector().detect(df) == []


# ---------------------------------------------------------------------------
# Inflation detection
# ---------------------------------------------------------------------------


def test_flags_dining_when_elasticity_high() -> None:
    """Income up 17 %, dining out up 50 % → elasticity ~3, flag."""
    detector = LifestyleInflationDetector(window_days=90)
    df = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=6000.0,
        current_income=7000.0,
        baseline_spend_by_cat={("Food", "Dining Out"): 400.0},
        current_spend_by_cat={("Food", "Dining Out"): 600.0},
    )
    alerts = detector.detect(df, as_of=date(2026, 7, 1))
    dining = [a for a in alerts if a.subcategory == "Dining Out"]
    assert len(dining) == 1
    alert = dining[0]
    assert isinstance(alert, LifestyleAlert)
    assert alert.elasticity > 1.0
    assert alert.income_change_pct == pytest.approx(1000 / 6000, rel=1e-3)
    assert alert.spend_change_pct == pytest.approx(200 / 400, rel=1e-3)


def test_no_alert_when_income_flat() -> None:
    """Without a meaningful income change, the detector skips elasticity."""
    detector = LifestyleInflationDetector(
        window_days=90, min_income_change_pct=0.05
    )
    df = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=6000.0,
        current_income=6050.0,  # < 1 % change
        baseline_spend_by_cat={("Shopping", "Clothing"): 200.0},
        current_spend_by_cat={("Shopping", "Clothing"): 400.0},
    )
    assert detector.detect(df, as_of=date(2026, 7, 1)) == []


def test_proportional_spending_not_flagged() -> None:
    """Income up 20 %, dining up 20 % → elasticity 1.0 (not above threshold)."""
    detector = LifestyleInflationDetector(window_days=90)
    df = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=5000.0,
        current_income=6000.0,
        baseline_spend_by_cat={("Food", "Dining Out"): 500.0},
        current_spend_by_cat={("Food", "Dining Out"): 600.0},
    )
    alerts = detector.detect(df, as_of=date(2026, 7, 1))
    assert alerts == []


def test_non_discretionary_categories_skipped() -> None:
    """Rent doubling shouldn't trigger lifestyle inflation."""
    detector = LifestyleInflationDetector(window_days=90)
    df = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=6000.0,
        current_income=7000.0,
        baseline_spend_by_cat={("Housing", "Rent/Mortgage"): 1500.0},
        current_spend_by_cat={("Housing", "Rent/Mortgage"): 3000.0},
    )
    alerts = detector.detect(df, as_of=date(2026, 7, 1))
    assert all(a.category != "Housing" for a in alerts)


def test_small_baseline_skipped() -> None:
    """Categories with negligible baseline spend get filtered out."""
    detector = LifestyleInflationDetector(window_days=90, min_baseline_spend=100.0)
    df = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=6000.0,
        current_income=7000.0,
        baseline_spend_by_cat={("Food", "Dining Out"): 50.0},  # below floor
        current_spend_by_cat={("Food", "Dining Out"): 500.0},
    )
    assert detector.detect(df, as_of=date(2026, 7, 1)) == []


def test_severity_higher_for_higher_elasticity() -> None:
    detector = LifestyleInflationDetector(window_days=90)
    df_high = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=6000.0,
        current_income=7000.0,
        baseline_spend_by_cat={("Shopping", "Clothing"): 200.0},
        current_spend_by_cat={("Shopping", "Clothing"): 600.0},  # 3x → elasticity ~12
    )
    high_alert = detector.detect(df_high, as_of=date(2026, 7, 1))[0]

    df_low = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=6000.0,
        current_income=7000.0,
        baseline_spend_by_cat={("Shopping", "Clothing"): 200.0},
        current_spend_by_cat={("Shopping", "Clothing"): 250.0},  # elasticity ~1.5
    )
    low_alert = detector.detect(df_low, as_of=date(2026, 7, 1))[0]
    assert high_alert.severity >= low_alert.severity


def test_alerts_sorted_by_severity() -> None:
    detector = LifestyleInflationDetector(window_days=90)
    df = _build_history(
        baseline_start=date(2026, 1, 1),
        baseline_end=date(2026, 4, 1),
        current_start=date(2026, 4, 1),
        current_end=date(2026, 7, 1),
        baseline_income=6000.0,
        current_income=7000.0,
        baseline_spend_by_cat={
            ("Food", "Dining Out"): 400.0,
            ("Shopping", "Clothing"): 200.0,
        },
        current_spend_by_cat={
            ("Food", "Dining Out"): 500.0,  # mild
            ("Shopping", "Clothing"): 800.0,  # severe
        },
    )
    alerts = detector.detect(df, as_of=date(2026, 7, 1))
    sevs = [a.severity for a in alerts]
    assert sevs == sorted(sevs, reverse=True)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path: Path) -> None:
    detector = LifestyleInflationDetector(
        window_days=120,
        elasticity_threshold=1.5,
    )
    detector.save(tmp_path / "model")
    loaded = LifestyleInflationDetector.load(tmp_path / "model")
    assert loaded.window_days == 120
    assert loaded.elasticity_threshold == pytest.approx(1.5)
    assert loaded.discretionary == detector.discretionary
