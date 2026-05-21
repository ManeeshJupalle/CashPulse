"""Tests for the dashboard chart + table component helpers."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from cashpulse.categorize.runner import run_categorize
from cashpulse.config import CashPulseConfig
from cashpulse.dashboard.components import (
    anomaly_timeline_table,
    category_pie_chart,
    category_spend_table,
    category_trend_chart,
    daily_cashflow_chart,
    forecast_chart,
    recurring_charges_table,
    scenario_outcome,
    subscription_alerts_table,
)
from cashpulse.dashboard.state import DashboardData, load_dashboard_data
from cashpulse.features.recurrence_detector import (
    RecurringCharge,
    RecurringTrend,
)
from cashpulse.features.runner import run_featurize
from cashpulse.ingest.scan import run_scan
from cashpulse.models.runner import run_train
from cashpulse.output.vital_signs import VitalSigns
from tests.helpers import build_stub_classifier as _build_stub_classifier


def _populated_data(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> DashboardData:
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    run_categorize(
        config=isolated_config, classifier=_build_stub_classifier(db_path)
    )
    run_featurize(config=isolated_config)
    run_train(config=isolated_config)
    return load_dashboard_data(isolated_config)


def test_forecast_chart_returns_figure_when_forecast_present(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    data = _populated_data(sample_data_dir, isolated_config)
    fig = forecast_chart(data)
    # Sample data may not have enough history to train a forecaster — only
    # assert when one was produced.
    if data.predict_result is not None and data.predict_result.forecast is not None:
        assert fig is not None
    else:
        assert fig is None


def test_forecast_chart_returns_none_without_predict_result() -> None:
    cfg = CashPulseConfig(data_dir=Path("/tmp/no_such_path"))
    data = DashboardData(config=cfg)
    assert forecast_chart(data) is None


def test_daily_cashflow_chart_handles_empty_data() -> None:
    cfg = CashPulseConfig(data_dir=Path("/tmp/no_such_path"))
    data = DashboardData(config=cfg)
    assert daily_cashflow_chart(data) is None


def test_daily_cashflow_chart_returns_figure(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    data = _populated_data(sample_data_dir, isolated_config)
    fig = daily_cashflow_chart(data)
    assert fig is not None


def test_category_spend_table(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    data = _populated_data(sample_data_dir, isolated_config)
    table = category_spend_table(data)
    if table.empty:
        return
    assert "spend" in table.columns
    assert (table["spend"] >= 0).all()


def test_category_pie_chart_returns_figure(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    data = _populated_data(sample_data_dir, isolated_config)
    fig = category_pie_chart(data)
    if not category_spend_table(data).empty:
        assert fig is not None


def test_category_trend_chart_handles_empty() -> None:
    cfg = CashPulseConfig(data_dir=Path("/tmp/no_such_path"))
    data = DashboardData(config=cfg)
    assert category_trend_chart(data) is None


def test_recurring_charges_table_columns(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    data = _populated_data(sample_data_dir, isolated_config)
    table = recurring_charges_table(data)
    if not table.empty:
        for col in ("Merchant", "Account", "Period", "Amount"):
            assert col in table.columns


def test_subscription_alerts_table(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    data = _populated_data(sample_data_dir, isolated_config)
    table = subscription_alerts_table(data)
    assert isinstance(table, pd.DataFrame)


def test_anomaly_timeline_table_handles_empty_predict_result() -> None:
    cfg = CashPulseConfig(data_dir=Path("/tmp/no_such_path"))
    data = DashboardData(config=cfg)
    assert anomaly_timeline_table(data).empty


def test_scenario_outcome_savings_computation() -> None:
    cfg = CashPulseConfig(data_dir=Path("/tmp/no_such_path"))
    charge = RecurringCharge(
        merchant="NETFLIX",
        account_id="checking",
        category="Subscriptions & Recurring",
        subcategory="Streaming",
        amount=-30.0,
        period_days=30,
        period_label="monthly",
        confidence=0.9,
        amount_cv=0.0,
        price_history=((date(2025, 1, 1), -30.0), (date(2025, 2, 1), -30.0)),
        trend=RecurringTrend.STABLE,
    )
    vs = VitalSigns(
        as_of=date(2025, 6, 1),
        burn_rate_monthly=2000.0,
        savings_rate=0.1,
        subscription_burden_ratio=0.05,
        subscription_load_monthly=200.0,
        emergency_runway_days=20.0,
        income_regularity_score=0.8,
        overdraft_band="low",
        overdraft_probability=0.1,
        forecast_envelope=None,
        cash_crunch_date=None,
    )
    data = DashboardData(config=cfg, recurring=[charge], vital_signs=vs)
    outcome = scenario_outcome(data, cancelled_merchants=("NETFLIX",))
    assert outcome["monthly_savings"] == 30.0
    assert outcome["annual_savings"] == 360.0
    # Implied income = 200 / 0.05 = 4000. New load = 200 - 30 = 170. Ratio = 0.0425.
    assert outcome["new_burden_ratio"] < 0.05


def test_scenario_outcome_no_cancellation() -> None:
    cfg = CashPulseConfig(data_dir=Path("/tmp/no_such_path"))
    data = DashboardData(config=cfg)
    outcome = scenario_outcome(data, cancelled_merchants=())
    assert outcome["monthly_savings"] == 0.0
    assert outcome["annual_savings"] == 0.0
