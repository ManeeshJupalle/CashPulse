"""Shared fixtures for the output-layer test suite."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from cashpulse.categorize.runner import run_categorize
from cashpulse.config import CashPulseConfig
from cashpulse.features.runner import run_featurize
from cashpulse.ingest.scan import run_scan
from cashpulse.models.anomaly.cashflow_anomaly import CashFlowAnomaly
from cashpulse.models.anomaly.lifestyle_inflation import LifestyleAlert
from cashpulse.models.anomaly.overdraft_risk import OverdraftPrediction
from cashpulse.models.anomaly.spending_drift import SpendingDriftAlert
from cashpulse.models.anomaly.subscription_creep import (
    SubscriptionAlert,
    SubscriptionAlertKind,
)
from cashpulse.models.forecaster.prophet_xgb import ForecastResult
from cashpulse.models.runner import PredictResult
from tests.helpers import build_stub_classifier as _build_stub_classifier


@pytest.fixture
def populated_pipeline(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> CashPulseConfig:
    """Scan + categorize + featurize sample data into an isolated config."""
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    run_categorize(config=isolated_config, classifier=classifier)
    run_featurize(config=isolated_config)
    return isolated_config


@pytest.fixture
def synthetic_daily() -> pd.DataFrame:
    """A 90-day daily-feature DataFrame for tests that need richer features."""
    rng = pd.date_range("2025-01-01", periods=90, freq="D")
    base = 100.0
    spend = [base + (i % 7) * 5.0 for i in range(90)]
    income = [0.0 if i % 14 else 1500.0 for i in range(90)]
    balance = [1000.0 + (sum(income[: i + 1]) - sum(spend[: i + 1])) for i in range(90)]
    daily = pd.DataFrame(
        {
            "daily_spend": spend,
            "daily_income": income,
            "daily_net_cashflow": [income[i] - spend[i] for i in range(90)],
            "rolling_spend_30d": [sum(spend[max(0, i - 29) : i + 1]) for i in range(90)],
            "rolling_income_30d": [sum(income[max(0, i - 29) : i + 1]) for i in range(90)],
            "savings_rate_30d": [0.15 - 0.001 * i for i in range(90)],
            "subscription_burden_ratio": [0.10] * 90,
            "emergency_runway_days": [25.0 - 0.05 * i for i in range(90)],
            "income_regularity_score": [0.85] * 90,
            "balance": balance,
        },
        index=rng,
    )
    daily.index.name = "date"
    return daily


@pytest.fixture
def synthetic_predict_result(synthetic_daily: pd.DataFrame) -> PredictResult:
    """A PredictResult populated with a forecast + a couple of alerts."""
    history_end = synthetic_daily.index.max().date()
    horizon = pd.date_range(
        synthetic_daily.index.max() + pd.Timedelta(days=1),
        periods=30,
        freq="D",
    )
    forecast_df = pd.DataFrame(
        {
            "yhat": [50.0] * 30,
            "yhat_lower": [-100.0] * 30,
            "yhat_upper": [200.0] * 30,
            "yhat_prophet": [50.0] * 30,
            "yhat_xgb": [50.0] * 30,
        },
        index=horizon,
    )
    forecast_df.index.name = "date"
    forecast = ForecastResult(
        predictions=forecast_df,
        history_end=history_end,
        target_col="daily_net_cashflow",
    )

    subscription_alert = SubscriptionAlert(
        kind=SubscriptionAlertKind.PRICE_INCREASE,
        merchant="NETFLIX",
        account_id="checking",
        severity=0.85,
        message="Netflix went up $2.00",
        detected_at=history_end,
    )
    lifestyle_alert = LifestyleAlert(
        category="Food",
        subcategory="Dining Out",
        elasticity=1.6,
        income_change_pct=0.1,
        spend_change_pct=0.16,
        baseline_amount=300.0,
        current_amount=480.0,
        severity=0.7,
        message="Dining Out is up 16% vs income +10%",
        detected_at=history_end,
    )
    drift_alert = SpendingDriftAlert(
        category="Food",
        observed_amount=520.0,
        baseline_mean=0.1,
        baseline_std=0.05,
        error=0.4,
        sigma=4.2,
        detected_at=history_end,
        message="Food drift 4.2 sigma above baseline",
    )
    anomaly = CashFlowAnomaly(
        date=history_end - timedelta(days=5),
        score=-0.3,
        is_anomaly=True,
        features={
            "net_cashflow": -800.0,
            "transaction_count": 12,
            "max_single_spend": 400.0,
            "category_entropy": 1.2,
            "deviation_from_day_of_week_mean": 1.4,
            "deviation_from_day_of_month_mean": 0.9,
        },
    )
    overdraft = OverdraftPrediction(
        as_of=history_end,
        horizon_days=14,
        probability=0.42,
        risk_band="moderate",
        feature_contributions={"balance": -0.3, "rolling_spend_7d": 0.2},
        feature_values={"balance": 700.0, "rolling_spend_7d": 500.0},
    )
    return PredictResult(
        forecast=forecast,
        cashflow_anomalies=[anomaly],
        subscription_alerts=[subscription_alert],
        lifestyle_alerts=[lifestyle_alert],
        drift_alerts=[drift_alert],
        overdraft=overdraft,
        as_of=history_end,
    )


@pytest.fixture
def empty_predict_result() -> PredictResult:
    return PredictResult(as_of=date(2025, 6, 1))
