"""Tests for the PyTorch autoencoder spending-drift detector."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cashpulse.exceptions import CashPulseError
from cashpulse.models.anomaly.spending_drift import (
    SpendingDriftDetector,
)

pytestmark = pytest.mark.slow  # Autoencoder fit is ~2-5s per run.


def _build_history(
    days: int = 240,
    *,
    drift_after: int | None = None,
    drift_category: str = "Food",
    drift_multiplier: float = 3.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic transaction history with optional drift in one category."""
    rng = np.random.default_rng(seed)
    start = date(2026, 1, 1)
    categories = ["Food", "Transportation", "Shopping", "Housing"]
    rows: list[dict[str, object]] = []
    for i in range(days):
        d = start + timedelta(days=i)
        for cat in categories:
            base = {
                "Food": 30,
                "Transportation": 15,
                "Shopping": 10,
                "Housing": 60,
            }[cat]
            amt = -float(rng.normal(base, base * 0.2))
            if drift_after and i >= drift_after and cat == drift_category:
                amt *= drift_multiplier
            rows.append(
                {
                    "date": pd.Timestamp(d),
                    "amount": amt,
                    "category": cat,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_unfit_detect_raises() -> None:
    detector = SpendingDriftDetector(epochs=2)
    with pytest.raises(CashPulseError):
        detector.detect(pd.DataFrame())


def test_invalid_window() -> None:
    with pytest.raises(ValueError, match="window_days"):
        SpendingDriftDetector(window_days=5)


def test_fit_marks_fitted() -> None:
    df = _build_history(120)
    detector = SpendingDriftDetector(
        epochs=20, categories=("Food", "Transportation", "Shopping", "Housing")
    ).fit(df)
    assert detector.is_fitted


def test_fit_too_little_data_raises() -> None:
    df = _build_history(5)
    detector = SpendingDriftDetector(
        epochs=5, categories=("Food", "Transportation", "Shopping", "Housing")
    )
    with pytest.raises(CashPulseError):
        detector.fit(df)


def test_fit_rejects_missing_columns() -> None:
    df = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "amount": [-10]})
    detector = SpendingDriftDetector(epochs=2)
    with pytest.raises(ValueError, match="missing columns"):
        detector.fit(df)


# ---------------------------------------------------------------------------
# Detection signal
# ---------------------------------------------------------------------------


def test_detects_category_drift() -> None:
    """A 3x increase in Food spending after day 120 should flag."""
    df = _build_history(
        240,
        drift_after=120,
        drift_category="Food",
        drift_multiplier=3.0,
    )
    # Train ONLY on the pre-drift period so the model learns "normal".
    train_cutoff = pd.Timestamp(date(2026, 1, 1) + timedelta(days=110))
    train_df = df[df["date"] < train_cutoff]
    detector = SpendingDriftDetector(
        epochs=80,
        sigma_threshold=1.5,
        categories=("Food", "Transportation", "Shopping", "Housing"),
    ).fit(train_df)
    # Run detection on the drift period.
    alerts = detector.detect(df, as_of=date(2026, 1, 1) + timedelta(days=235))
    assert len(alerts) > 0, "Expected at least one drift alert"
    # The Food category is most likely to be flagged given a 3x drift.
    categories_flagged = {a.category for a in alerts}
    assert "Food" in categories_flagged, f"Expected Food in {categories_flagged}"


def test_no_alert_on_stable_history() -> None:
    """No drift → no (or very few) alerts on the trained distribution."""
    df = _build_history(180, drift_after=None)
    detector = SpendingDriftDetector(
        epochs=50,
        sigma_threshold=3.0,  # tighter threshold for the negative test
        categories=("Food", "Transportation", "Shopping", "Housing"),
    ).fit(df)
    # Detect on the same distribution — most days should be in-distribution.
    alerts = detector.detect(df, as_of=date(2026, 1, 1) + timedelta(days=170))
    assert len(alerts) <= 1


def test_detect_returns_sorted_by_sigma() -> None:
    df = _build_history(240, drift_after=120, drift_multiplier=4.0)
    train_cutoff = pd.Timestamp(date(2026, 1, 1) + timedelta(days=110))
    train_df = df[df["date"] < train_cutoff]
    detector = SpendingDriftDetector(
        epochs=50,
        sigma_threshold=1.0,
        categories=("Food", "Transportation", "Shopping", "Housing"),
    ).fit(train_df)
    alerts = detector.detect(df, as_of=date(2026, 1, 1) + timedelta(days=235))
    sigmas = [a.sigma for a in alerts]
    assert sigmas == sorted(sigmas, reverse=True)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path: Path) -> None:
    df = _build_history(120)
    detector = SpendingDriftDetector(
        epochs=20,
        categories=("Food", "Transportation", "Shopping", "Housing"),
    ).fit(df)
    detector.save(tmp_path / "model")
    loaded = SpendingDriftDetector.load(tmp_path / "model")
    assert loaded.is_fitted

    # Same detection output (deterministic given seed + no further training).
    a1 = detector.detect(df, as_of=date(2026, 1, 1) + timedelta(days=110))
    a2 = loaded.detect(df, as_of=date(2026, 1, 1) + timedelta(days=110))
    assert [x.category for x in a1] == [x.category for x in a2]
    if a1:
        assert a1[0].sigma == pytest.approx(a2[0].sigma, abs=1e-3)


def test_save_unfit_raises(tmp_path: Path) -> None:
    detector = SpendingDriftDetector(epochs=2)
    with pytest.raises(CashPulseError):
        detector.save(tmp_path / "model")
