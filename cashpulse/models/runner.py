"""End-to-end Phase 4 train + predict pipeline.

Reads scanned + categorised + featurised data from the local SQLite store,
then either:

* trains every model and persists weights via :class:`ModelStore`, or
* loads previously-trained models and produces forecasts + alerts.

Both flows return a structured summary the CLI can render.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from cashpulse.categorize.store import CategorizationStore
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.feature_store import FeatureStore
from cashpulse.features.payday_detector import PaydayPattern
from cashpulse.features.recurrence_detector import RecurringCharge
from cashpulse.models.anomaly.cashflow_anomaly import (
    CashFlowAnomaly,
    CashFlowAnomalyDetector,
)
from cashpulse.models.anomaly.lifestyle_inflation import (
    LifestyleAlert,
    LifestyleInflationDetector,
)
from cashpulse.models.anomaly.overdraft_risk import (
    OverdraftPrediction,
    OverdraftRiskPredictor,
)
from cashpulse.models.anomaly.spending_drift import (
    SpendingDriftAlert,
    SpendingDriftDetector,
)
from cashpulse.models.anomaly.subscription_creep import (
    SubscriptionAlert,
    SubscriptionCreepDetector,
)
from cashpulse.models.forecaster.lstm_transformer import (
    LSTMTransformerForecaster,
)
from cashpulse.models.forecaster.prophet_xgb import (
    ForecastResult,
    ProphetXGBForecaster,
)
from cashpulse.models.store import ModelStore

logger = logging.getLogger(__name__)


# Below this many days of usable history, we skip the LSTM-Transformer and
# fall back to Prophet+XGBoost (or simply skip forecasting entirely if
# even Prophet doesn't have enough rows).
_LSTM_MIN_HISTORY_DAYS: int = 150
_PROPHET_MIN_HISTORY_DAYS: int = 60
_AUTOENCODER_MIN_HISTORY_DAYS: int = 60
_ANOMALY_DETECTOR_MIN_HISTORY_DAYS: int = 30
_OVERDRAFT_MIN_HISTORY_DAYS: int = 60


@dataclass
class TrainResult:
    """Summary of one ``run_train`` invocation."""

    trained: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    history_days: int = 0
    model_dir: Path | None = None


@dataclass
class PredictResult:
    """Summary of one ``run_predict`` invocation."""

    forecast: ForecastResult | None = None
    cashflow_anomalies: list[CashFlowAnomaly] = field(default_factory=list)
    subscription_alerts: list[SubscriptionAlert] = field(default_factory=list)
    lifestyle_alerts: list[LifestyleAlert] = field(default_factory=list)
    drift_alerts: list[SpendingDriftAlert] = field(default_factory=list)
    overdraft: OverdraftPrediction | None = None
    skipped: list[tuple[str, str]] = field(default_factory=list)
    as_of: date | None = None


# ----------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------


def run_train(
    *,
    config: CashPulseConfig,
    console: Console | None = None,
) -> TrainResult:
    """Train every Phase 4 model on the local store and persist weights."""
    db_path, model_dir = _resolve_paths(config)
    store = ModelStore(model_dir)

    cat_store = CategorizationStore(db_path)
    transactions = cat_store.fetch_categorized()
    if transactions.empty:
        msg = "No categorised transactions. Run scan -> categorize first."
        raise CashPulseError(msg)
    feature_store = FeatureStore(db_path)
    daily = feature_store.fetch_daily_features()
    payday_patterns = feature_store.fetch_payday_patterns()
    recurring_charges = feature_store.fetch_recurring_charges()
    history_days = len(daily)
    result = TrainResult(history_days=history_days, model_dir=model_dir)

    if console is not None:
        console.print(
            f"[cyan]Training Phase 4 models on {history_days} days of "
            f"daily features and {len(transactions)} transactions.[/cyan]"
        )

    # Rule-based detectors: always trainable.
    _train(store, SubscriptionCreepDetector(), result, console)
    _train(store, LifestyleInflationDetector(), result, console)

    # Anomaly detectors / forecasters with data thresholds.
    if history_days >= _ANOMALY_DETECTOR_MIN_HISTORY_DAYS:
        _train_with_data(
            store,
            CashFlowAnomalyDetector(),
            transactions,
            result,
            console,
        )
    else:
        result.skipped.append(
            (
                CashFlowAnomalyDetector.name,
                f"Need {_ANOMALY_DETECTOR_MIN_HISTORY_DAYS}+ days of history",
            )
        )

    if history_days >= _AUTOENCODER_MIN_HISTORY_DAYS:
        try:
            _train_with_data(
                store,
                SpendingDriftDetector(epochs=50, batch_size=8),
                transactions,
                result,
                console,
            )
        except CashPulseError as e:
            result.skipped.append((SpendingDriftDetector.name, str(e)))
    else:
        result.skipped.append(
            (
                SpendingDriftDetector.name,
                f"Need {_AUTOENCODER_MIN_HISTORY_DAYS}+ days of history",
            )
        )

    if history_days >= _OVERDRAFT_MIN_HISTORY_DAYS:
        try:
            predictor = OverdraftRiskPredictor(horizon_days=14)
            predictor.fit(
                transactions,
                payday_patterns=payday_patterns,
                recurring_charges=recurring_charges,
            )
            store.save(predictor)
            result.trained.append(predictor.name)
            if console is not None:
                console.print(f"  [green]OK[/green] {predictor.name}")
        except CashPulseError as e:
            result.skipped.append((OverdraftRiskPredictor.name, str(e)))
    else:
        result.skipped.append(
            (
                OverdraftRiskPredictor.name,
                f"Need {_OVERDRAFT_MIN_HISTORY_DAYS}+ days of history",
            )
        )

    # Forecasters: pick whichever has enough history.
    if history_days >= _LSTM_MIN_HISTORY_DAYS:
        try:
            lstm = LSTMTransformerForecaster(
                lookback_days=min(90, max(30, history_days // 3)),
                horizon_days=min(30, history_days // 4),
                epochs=30,
                batch_size=8,
                lstm_hidden=64,
                lstm_layers=2,
                attn_heads=4,
                embed_dim=8,
            )
            lstm.fit(daily)
            store.save(lstm)
            result.trained.append(lstm.name)
            if console is not None:
                console.print(f"  [green]OK[/green] {lstm.name}")
        except CashPulseError as e:
            result.skipped.append((LSTMTransformerForecaster.name, str(e)))
    else:
        result.skipped.append(
            (
                LSTMTransformerForecaster.name,
                f"Need {_LSTM_MIN_HISTORY_DAYS}+ days of history",
            )
        )

    if history_days >= _PROPHET_MIN_HISTORY_DAYS:
        try:
            prophet = ProphetXGBForecaster(horizon_days=min(30, history_days // 4))
            prophet.fit(daily)
            store.save(prophet)
            result.trained.append(prophet.name)
            if console is not None:
                console.print(f"  [green]OK[/green] {prophet.name}")
        except CashPulseError as e:
            result.skipped.append((ProphetXGBForecaster.name, str(e)))
    else:
        result.skipped.append(
            (
                ProphetXGBForecaster.name,
                f"Need {_PROPHET_MIN_HISTORY_DAYS}+ days of history",
            )
        )

    if console is not None:
        _render_train_summary(console, result)
    return result


# ----------------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------------


def run_predict(
    *,
    config: CashPulseConfig,
    console: Console | None = None,
) -> PredictResult:
    """Load every trained model and produce predictions / alerts."""
    db_path, model_dir = _resolve_paths(config)
    store = ModelStore(model_dir)

    cat_store = CategorizationStore(db_path)
    transactions = cat_store.fetch_categorized()
    if transactions.empty:
        msg = "No categorised transactions. Run scan -> categorize first."
        raise CashPulseError(msg)
    feature_store = FeatureStore(db_path)
    daily = feature_store.fetch_daily_features()
    payday_patterns = feature_store.fetch_payday_patterns()
    recurring_charges = feature_store.fetch_recurring_charges()
    as_of = transactions["date"].max().date()
    result = PredictResult(as_of=as_of)

    # Forecaster: prefer LSTM, fall back to Prophet.
    result.forecast = _safe_forecast(store, daily, result, console)

    # Subscription creep (always present — rule-based).
    if store.exists(SubscriptionCreepDetector):
        sub_detector = store.load(SubscriptionCreepDetector)
        result.subscription_alerts = sub_detector.detect(
            recurring_charges, transactions=transactions, as_of=as_of
        )
    else:
        result.skipped.append((SubscriptionCreepDetector.name, "Not trained"))

    # Lifestyle inflation.
    if store.exists(LifestyleInflationDetector):
        life_detector = store.load(LifestyleInflationDetector)
        result.lifestyle_alerts = life_detector.detect(transactions, as_of=as_of)
    else:
        result.skipped.append((LifestyleInflationDetector.name, "Not trained"))

    # Cash flow anomaly.
    if store.exists(CashFlowAnomalyDetector):
        cf = store.load(CashFlowAnomalyDetector)
        result.cashflow_anomalies = cf.detect(
            transactions, as_of=as_of, lookback_days=90
        )
    else:
        result.skipped.append((CashFlowAnomalyDetector.name, "Not trained"))

    # Spending drift.
    if store.exists(SpendingDriftDetector):
        drift = store.load(SpendingDriftDetector)
        try:
            result.drift_alerts = drift.detect(transactions, as_of=as_of)
        except CashPulseError as e:
            result.skipped.append((SpendingDriftDetector.name, str(e)))
    else:
        result.skipped.append((SpendingDriftDetector.name, "Not trained"))

    # Overdraft.
    if store.exists(OverdraftRiskPredictor):
        overdraft = store.load(OverdraftRiskPredictor)
        try:
            result.overdraft = overdraft.predict_for_date(
                transactions,
                as_of=as_of,
                payday_patterns=payday_patterns,
                recurring_charges=recurring_charges,
            )
        except CashPulseError as e:
            result.skipped.append((OverdraftRiskPredictor.name, str(e)))
    else:
        result.skipped.append((OverdraftRiskPredictor.name, "Not trained"))

    if console is not None:
        _render_predict_summary(console, result)
    return result


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _resolve_paths(config: CashPulseConfig) -> tuple[Path, Path]:
    db_path = config.database_path
    if db_path is None:
        msg = "Config has no database_path set"
        raise CashPulseError(msg)
    config.ensure_data_dir()
    model_dir = config.data_dir / "models"
    return db_path, model_dir


def _train(
    store: ModelStore,
    model: object,
    result: TrainResult,
    console: Console | None,
) -> None:
    store.save(model)  # type: ignore[arg-type]
    result.trained.append(model.name)  # type: ignore[attr-defined]
    if console is not None:
        console.print(f"  [green]OK[/green] {model.name}")  # type: ignore[attr-defined]


def _train_with_data(
    store: ModelStore,
    model: object,
    transactions: pd.DataFrame,
    result: TrainResult,
    console: Console | None,
) -> None:
    model.fit(transactions)  # type: ignore[attr-defined]
    store.save(model)  # type: ignore[arg-type]
    result.trained.append(model.name)  # type: ignore[attr-defined]
    if console is not None:
        console.print(f"  [green]OK[/green] {model.name}")  # type: ignore[attr-defined]


def _safe_forecast(
    store: ModelStore,
    daily: pd.DataFrame,
    result: PredictResult,
    console: Console | None,
) -> ForecastResult | None:
    if daily.empty:
        return None
    if store.exists(LSTMTransformerForecaster):
        try:
            lstm_forecaster = store.load(LSTMTransformerForecaster)
            return lstm_forecaster.predict(history=daily)
        except CashPulseError as e:
            result.skipped.append((LSTMTransformerForecaster.name, str(e)))
    if store.exists(ProphetXGBForecaster):
        try:
            prophet_forecaster = store.load(ProphetXGBForecaster)
            return prophet_forecaster.predict()
        except CashPulseError as e:
            result.skipped.append((ProphetXGBForecaster.name, str(e)))
    result.skipped.append(("forecaster", "No trained forecaster available"))
    return None


def _render_train_summary(console: Console, result: TrainResult) -> None:
    table = Table(title="CashPulse train summary", show_header=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("History (days)", str(result.history_days))
    table.add_row("Models trained", str(len(result.trained)))
    table.add_row("Models skipped", str(len(result.skipped)))
    if result.model_dir:
        table.add_row("Model directory", str(result.model_dir))
    console.print(table)
    if result.skipped:
        console.print("[yellow]Skipped:[/yellow]")
        for name, reason in result.skipped:
            console.print(f"  - {name}: {reason}")


def _render_predict_summary(console: Console, result: PredictResult) -> None:
    summary = Table(title="CashPulse predict summary", show_header=False)
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", style="bold")
    summary.add_row(
        "As of",
        result.as_of.isoformat() if result.as_of else "—",
    )
    summary.add_row(
        "Forecast horizon",
        f"{result.forecast.horizon}d" if result.forecast else "—",
    )
    summary.add_row("Cash-flow anomalies", str(len(result.cashflow_anomalies)))
    summary.add_row("Subscription alerts", str(len(result.subscription_alerts)))
    summary.add_row("Lifestyle alerts", str(len(result.lifestyle_alerts)))
    summary.add_row("Spending-drift alerts", str(len(result.drift_alerts)))
    summary.add_row(
        "Overdraft risk",
        (
            f"{result.overdraft.probability:.0%} ({result.overdraft.risk_band})"
            if result.overdraft
            else "—"
        ),
    )
    console.print(summary)


__all__ = ["PredictResult", "TrainResult", "run_predict", "run_train"]
