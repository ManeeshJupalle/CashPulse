"""Tests for the Isolation-Forest cash-flow anomaly detector."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cashpulse.exceptions import CashPulseError
from cashpulse.models.anomaly.cashflow_anomaly import (
    CASHFLOW_FEATURE_COLUMNS,
    CashFlowAnomalyDetector,
)


def _normal_day(d: date, *, n_txns: int = 5) -> list[dict[str, object]]:
    rng = np.random.default_rng(int(d.toordinal()))
    return [
        {
            "date": pd.Timestamp(d),
            "amount": -rng.uniform(5, 60),
            "category": rng.choice(["Food", "Transportation", "Shopping"]),
        }
        for _ in range(n_txns)
    ]


def _build_normal_history(days: int = 120) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    start = date(2026, 1, 1)
    for i in range(days):
        d = start + timedelta(days=i)
        rows.extend(_normal_day(d))
        # Biweekly payday
        if i % 14 == 0:
            rows.append(
                {
                    "date": pd.Timestamp(d),
                    "amount": 2800.0,
                    "category": "Income",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_unfit_predict_raises() -> None:
    detector = CashFlowAnomalyDetector()
    with pytest.raises(CashPulseError):
        detector.predict(pd.DataFrame())


def test_fit_marks_fitted() -> None:
    detector = CashFlowAnomalyDetector()
    detector.fit(_build_normal_history(60))
    assert detector.is_fitted


def test_fit_rejects_empty() -> None:
    detector = CashFlowAnomalyDetector()
    with pytest.raises(CashPulseError, match="empty data"):
        detector.fit(pd.DataFrame(columns=["date", "amount"]))


# ---------------------------------------------------------------------------
# Prediction shape
# ---------------------------------------------------------------------------


def test_predict_emits_per_day_rows() -> None:
    df = _build_normal_history(60)
    detector = CashFlowAnomalyDetector().fit(df)
    out = detector.predict(df)
    assert not out.empty
    for col in CASHFLOW_FEATURE_COLUMNS:
        assert col in out.columns
    assert "anomaly_score" in out.columns
    assert "is_anomaly" in out.columns
    assert out["is_anomaly"].dtype == bool


def test_predict_index_is_continuous() -> None:
    df = _build_normal_history(45)
    detector = CashFlowAnomalyDetector().fit(df)
    out = detector.predict(df)
    diffs = np.diff(out.index.values).astype("timedelta64[D]").astype(int)
    assert (diffs == 1).all(), "Daily features should be on a continuous index"


# ---------------------------------------------------------------------------
# Anomaly detection signal
# ---------------------------------------------------------------------------


def test_detects_high_spend_day() -> None:
    """A single $5,000 day in an otherwise modest history should pop."""
    df = _build_normal_history(60)
    # Inject a wildly high-spend day.
    anomaly_day = date(2026, 3, 5)
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "date": pd.Timestamp(anomaly_day),
                        "amount": -5000.0,
                        "category": "Shopping",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    detector = CashFlowAnomalyDetector(contamination=0.05).fit(df)
    anomalies = detector.detect(df)
    flagged_dates = {a.date for a in anomalies}
    assert anomaly_day in flagged_dates


def test_detect_only_anomalies_filter() -> None:
    df = _build_normal_history(60)
    detector = CashFlowAnomalyDetector(contamination=0.05).fit(df)
    only = detector.detect(df, only_anomalies=True)
    all_days = detector.detect(df, only_anomalies=False)
    assert len(only) <= len(all_days)
    assert all(a.is_anomaly for a in only)


def test_detect_respects_as_of_lookback_window() -> None:
    df = _build_normal_history(120)
    detector = CashFlowAnomalyDetector(contamination=0.05).fit(df)
    as_of = pd.Timestamp(df["date"].max()).date()
    recent = detector.detect(df, as_of=as_of, lookback_days=30)
    all_anoms = detector.detect(df, as_of=as_of, lookback_days=365)
    assert len(recent) <= len(all_anoms)
    if recent:
        assert min(a.date for a in recent) >= as_of - timedelta(days=30)


def test_anomalies_sorted_by_score() -> None:
    df = _build_normal_history(60)
    detector = CashFlowAnomalyDetector(contamination=0.1).fit(df)
    anomalies = detector.detect(df, only_anomalies=False)
    scores = [a.score for a in anomalies]
    assert scores == sorted(scores)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path: Path) -> None:
    df = _build_normal_history(60)
    detector = CashFlowAnomalyDetector(
        n_estimators=50, contamination=0.05
    ).fit(df)
    detector.save(tmp_path / "model")
    loaded = CashFlowAnomalyDetector.load(tmp_path / "model")
    assert loaded.is_fitted
    assert loaded.n_estimators == 50
    assert loaded.contamination == pytest.approx(0.05)
    # Predictions match (deterministic forest given same seed + data).
    np.testing.assert_array_equal(
        detector.predict(df)["is_anomaly"].to_numpy(),
        loaded.predict(df)["is_anomaly"].to_numpy(),
    )


def test_save_unfit_raises(tmp_path: Path) -> None:
    detector = CashFlowAnomalyDetector()
    with pytest.raises(CashPulseError):
        detector.save(tmp_path / "model")


# ---------------------------------------------------------------------------
# Feature contents
# ---------------------------------------------------------------------------


def test_feature_columns_have_data() -> None:
    df = _build_normal_history(45)
    detector = CashFlowAnomalyDetector().fit(df)
    out = detector.predict(df)
    # transaction_count is non-zero on most days
    assert (out["transaction_count"] > 0).any()
    # max_single_spend is non-negative
    assert (out["max_single_spend"] >= 0).all()
    # category_entropy is non-negative
    assert (out["category_entropy"] >= 0).all()
