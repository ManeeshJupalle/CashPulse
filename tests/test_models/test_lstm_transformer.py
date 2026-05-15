"""Tests for the LSTM-Transformer cash-flow forecaster."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cashpulse.exceptions import CashPulseError
from cashpulse.models.forecaster.lstm_transformer import (
    LSTMTransformerForecaster,
)
from cashpulse.models.forecaster.prophet_xgb import ForecastResult

pytestmark = pytest.mark.slow  # PyTorch fit is non-trivial.


def _build_daily(
    days: int = 200, *, seasonal: bool = True, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    base = np.linspace(0, 20, days)
    season = 50 * np.sin(2 * np.pi * np.arange(days) / 7) if seasonal else 0.0
    noise = rng.normal(0, 5, days)
    target = base + season + noise
    spend = np.maximum(-target, 0)
    income = np.maximum(target, 0)
    return pd.DataFrame(
        {
            "daily_net_cashflow": target,
            "rolling_spend_7d": (
                pd.Series(spend).rolling(7, min_periods=1).sum().to_numpy()
            ),
            "rolling_spend_14d": (
                pd.Series(spend).rolling(14, min_periods=1).sum().to_numpy()
            ),
            "rolling_spend_30d": (
                pd.Series(spend).rolling(30, min_periods=1).sum().to_numpy()
            ),
            "rolling_income_7d": (
                pd.Series(income).rolling(7, min_periods=1).sum().to_numpy()
            ),
            "rolling_income_14d": (
                pd.Series(income).rolling(14, min_periods=1).sum().to_numpy()
            ),
            "rolling_income_30d": (
                pd.Series(income).rolling(30, min_periods=1).sum().to_numpy()
            ),
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_unfit_predict_raises() -> None:
    fc = LSTMTransformerForecaster(epochs=2)
    with pytest.raises(CashPulseError):
        fc.predict()


def test_invalid_lookback() -> None:
    with pytest.raises(ValueError, match="lookback_days"):
        LSTMTransformerForecaster(lookback_days=5)


def test_invalid_horizon() -> None:
    with pytest.raises(ValueError, match="horizon_days"):
        LSTMTransformerForecaster(horizon_days=0)


def test_invalid_quantile() -> None:
    with pytest.raises(ValueError, match="quantiles"):
        LSTMTransformerForecaster(quantiles=(0.5, 1.5))


def test_invalid_head_divisibility() -> None:
    with pytest.raises(ValueError, match="divisible"):
        LSTMTransformerForecaster(lstm_hidden=130, attn_heads=4)


def test_fit_marks_fitted() -> None:
    df = _build_daily(150)
    fc = LSTMTransformerForecaster(
        lookback_days=30,
        horizon_days=7,
        lstm_hidden=32,
        lstm_layers=1,
        attn_heads=2,
        epochs=5,
        batch_size=4,
    ).fit(df)
    assert fc.is_fitted


def test_fit_too_little_data_raises() -> None:
    df = _build_daily(20)
    fc = LSTMTransformerForecaster(
        lookback_days=30,
        horizon_days=7,
        lstm_hidden=32,
        attn_heads=2,
        lstm_layers=1,
        epochs=2,
    )
    with pytest.raises(CashPulseError):
        fc.fit(df)


# ---------------------------------------------------------------------------
# Prediction shape
# ---------------------------------------------------------------------------


def test_predict_returns_forecast_result() -> None:
    df = _build_daily(150)
    fc = LSTMTransformerForecaster(
        lookback_days=30,
        horizon_days=7,
        lstm_hidden=32,
        lstm_layers=1,
        attn_heads=2,
        epochs=5,
        batch_size=4,
    ).fit(df)
    result = fc.predict()
    assert isinstance(result, ForecastResult)
    preds = result.predictions
    assert len(preds) == 7
    for col in ("yhat", "yhat_lower", "yhat_upper", "yhat_median"):
        assert col in preds.columns


def test_intervals_contain_median() -> None:
    df = _build_daily(150)
    fc = LSTMTransformerForecaster(
        lookback_days=30,
        horizon_days=7,
        lstm_hidden=32,
        lstm_layers=1,
        attn_heads=2,
        epochs=15,
        batch_size=4,
    ).fit(df)
    preds = fc.predict().predictions
    assert (preds["yhat_lower"] <= preds["yhat_median"]).all()
    assert (preds["yhat_median"] <= preds["yhat_upper"]).all()


def test_predictions_extend_after_history() -> None:
    df = _build_daily(150)
    fc = LSTMTransformerForecaster(
        lookback_days=30,
        horizon_days=7,
        lstm_hidden=32,
        lstm_layers=1,
        attn_heads=2,
        epochs=3,
        batch_size=4,
    ).fit(df)
    preds = fc.predict().predictions
    assert preds.index.min() > df.index.max()


# ---------------------------------------------------------------------------
# Quality (smoke check on synthetic data)
# ---------------------------------------------------------------------------


def test_forecast_within_reasonable_range() -> None:
    """The forecast's median should sit inside the historical range."""
    df = _build_daily(180)
    fc = LSTMTransformerForecaster(
        lookback_days=30,
        horizon_days=14,
        lstm_hidden=32,
        lstm_layers=1,
        attn_heads=2,
        epochs=20,
        batch_size=4,
    ).fit(df)
    preds = fc.predict().predictions
    lo = float(df["daily_net_cashflow"].min())
    hi = float(df["daily_net_cashflow"].max())
    pad = (hi - lo) * 0.5  # forecasts may slightly extrapolate
    assert preds["yhat"].min() > lo - pad
    assert preds["yhat"].max() < hi + pad


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path: Path) -> None:
    df = _build_daily(150)
    fc = LSTMTransformerForecaster(
        lookback_days=30,
        horizon_days=7,
        lstm_hidden=32,
        lstm_layers=1,
        attn_heads=2,
        epochs=5,
        batch_size=4,
    ).fit(df)
    fc.save(tmp_path / "model")
    loaded = LSTMTransformerForecaster.load(tmp_path / "model")
    assert loaded.is_fitted
    a = fc.predict().predictions["yhat"].to_numpy()
    b = loaded.predict().predictions["yhat"].to_numpy()
    np.testing.assert_allclose(a, b, atol=1e-3)
