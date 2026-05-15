"""Tests for the Prophet + XGBoost forecaster."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cashpulse.exceptions import CashPulseError
from cashpulse.models.forecaster.prophet_xgb import (
    ForecastResult,
    ProphetXGBForecaster,
)

pytestmark = pytest.mark.slow  # Prophet fit is ~1s/run; mark for filtering


def _build_daily(days: int, *, seasonal: bool = True, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily history with a weekly seasonality + trend."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    base = np.linspace(50, 100, days)  # mild upward trend
    seasonality = (
        25 * np.sin(2 * np.pi * np.arange(days) / 7) if seasonal else 0.0
    )
    noise = rng.normal(0, 8, days)
    target = base + seasonality + noise
    return pd.DataFrame(
        {
            "daily_net_cashflow": target,
            "daily_spend": np.maximum(-target * 0.5 + rng.normal(0, 5, days), 0),
            "daily_income": np.maximum(target * 0.6 + rng.normal(0, 5, days), 0),
            "rolling_spend_7d": (
                pd.Series(np.maximum(-target * 0.5, 0))
                .rolling(7, min_periods=1)
                .sum()
                .to_numpy()
            ),
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_unfit_predict_raises() -> None:
    forecaster = ProphetXGBForecaster()
    with pytest.raises(CashPulseError):
        forecaster.predict()


def test_invalid_horizon() -> None:
    with pytest.raises(ValueError, match="horizon_days"):
        ProphetXGBForecaster(horizon_days=0)


def test_invalid_quantiles() -> None:
    with pytest.raises(ValueError, match="prediction_quantiles"):
        ProphetXGBForecaster(prediction_quantiles=(0.6, 0.4))


def test_fit_marks_fitted() -> None:
    df = _build_daily(120)
    forecaster = ProphetXGBForecaster(horizon_days=14).fit(df)
    assert forecaster.is_fitted


def test_fit_too_little_data_raises() -> None:
    df = _build_daily(10)
    forecaster = ProphetXGBForecaster(horizon_days=14)
    with pytest.raises(CashPulseError, match="Need at least"):
        forecaster.fit(df)


# ---------------------------------------------------------------------------
# Prediction shape
# ---------------------------------------------------------------------------


def test_predict_returns_forecast_result() -> None:
    df = _build_daily(120)
    forecaster = ProphetXGBForecaster(horizon_days=14).fit(df)
    result = forecaster.predict()
    assert isinstance(result, ForecastResult)
    assert result.horizon == 14
    for col in ("yhat", "yhat_lower", "yhat_upper", "yhat_prophet", "yhat_xgb"):
        assert col in result.predictions.columns
    assert result.predictions.index.is_monotonic_increasing


def test_intervals_contain_point_estimate() -> None:
    df = _build_daily(120)
    forecaster = ProphetXGBForecaster(horizon_days=14).fit(df)
    preds = forecaster.predict().predictions
    assert (preds["yhat_lower"] <= preds["yhat"]).all()
    assert (preds["yhat"] <= preds["yhat_upper"]).all()


def test_explicit_horizon_overrides_default() -> None:
    df = _build_daily(120)
    forecaster = ProphetXGBForecaster(horizon_days=7).fit(df)
    result = forecaster.predict(n=21)
    assert result.horizon == 21


def test_predictions_extend_after_history() -> None:
    df = _build_daily(120)
    forecaster = ProphetXGBForecaster(horizon_days=14).fit(df)
    preds = forecaster.predict().predictions
    assert preds.index.min() > df.index.max()


# ---------------------------------------------------------------------------
# Quality (synthetic data has a clean trend)
# ---------------------------------------------------------------------------


def test_forecast_tracks_trend() -> None:
    """On the clean synthetic series, MAE should be < 30 % of the level."""
    df = _build_daily(180)
    train = df.iloc[:-30]
    test = df.iloc[-30:]
    forecaster = ProphetXGBForecaster(horizon_days=30).fit(train)
    result = forecaster.predict(n=30)
    mae = float((result.predictions["yhat"].to_numpy() - test["daily_net_cashflow"].to_numpy()).__abs__().mean())
    level = float(np.abs(test["daily_net_cashflow"]).mean())
    assert mae < 0.30 * level


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path: Path) -> None:
    df = _build_daily(120)
    forecaster = ProphetXGBForecaster(horizon_days=14).fit(df)
    forecaster.save(tmp_path / "model")
    loaded = ProphetXGBForecaster.load(tmp_path / "model")
    assert loaded.is_fitted
    a = forecaster.predict(n=14).predictions["yhat"].to_numpy()
    b = loaded.predict(n=14).predictions["yhat"].to_numpy()
    np.testing.assert_allclose(a, b, atol=1e-3)
