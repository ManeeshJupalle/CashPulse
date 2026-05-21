"""Financial vital-signs aggregation.

Distils the outputs of Phases 3 and 4 into a single :class:`VitalSigns`
dataclass: the six health metrics from the architecture spec plus the
30-day forecast envelope and a short list of "top alerts" worth surfacing
in the terminal / PDF report.

The contract is intentionally narrow — the compute function takes the
:class:`~cashpulse.models.runner.PredictResult` and a daily feature
frame, and returns a fully-populated :class:`VitalSigns`. Nothing in
this module reaches into SQLite or invokes any model; the assembled
inputs come from the caller.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from cashpulse.features.balance_utils import combined_eod_balance
from cashpulse.features.recurrence_detector import RecurringCharge
from cashpulse.models.forecaster.prophet_xgb import ForecastResult
from cashpulse.models.runner import PredictResult

logger = logging.getLogger(__name__)


# Architectural baseline window for the "vs 3-mo avg" deltas in the
# vital-signs report.
_BASELINE_LOOKBACK_DAYS: int = 90
_CURRENT_LOOKBACK_DAYS: int = 30


@dataclass(frozen=True, slots=True)
class VitalSignDelta:
    """A single metric with its current value and trend vs baseline.

    Attributes:
        value: Current value (units depend on the metric).
        baseline: Reference value the delta is computed against; ``None``
            when no baseline is available.
        delta_pct: Fractional change vs baseline (``0.06`` = +6 %), or
            ``None`` when no baseline exists.
        direction: ``"up"`` / ``"down"`` / ``"flat"`` depending on the
            sign of ``delta_pct``.
    """

    value: float
    baseline: float | None = None
    delta_pct: float | None = None
    direction: str = "flat"


@dataclass(frozen=True, slots=True)
class TopAlert:
    """A single alert chosen for the vital-signs summary.

    Severity-sorted across every detector so the report can show the top
    N regardless of which model emitted them.
    """

    source: str
    severity: float
    message: str


@dataclass(frozen=True, slots=True)
class VitalSigns:
    """Single-page financial health snapshot.

    Attributes:
        as_of: Date the snapshot was computed for.
        burn_rate_monthly: Average monthly outflow over the last 30 days.
        savings_rate: ``(income - spend) / income`` over the last 30 days
            (``[-5, 1]``, clamped).
        subscription_burden_ratio: Recurring outflows / income, last 30 days.
        subscription_load_monthly: Estimated recurring-charge dollar burden.
        emergency_runway_days: ``balance / avg_daily_spend`` (``None`` when
            balance isn't available).
        income_regularity_score: ``[0, 1]`` — higher = more regular income.
        overdraft_band: Risk band string for the headline overdraft figure.
        overdraft_probability: Latest predicted probability (``[0, 1]``).
        forecast_envelope: ``(lower, mean, upper)`` end-of-horizon balance,
            ``None`` when the forecaster wasn't trained or no balance.
        cash_crunch_date: Earliest day inside the forecast horizon where
            the lower band drops below zero; ``None`` if no crunch.
        deltas: ``metric_name -> VitalSignDelta`` for headline numbers.
        top_alerts: Severity-sorted across every detector, top 5 only.
    """

    as_of: date
    burn_rate_monthly: float
    savings_rate: float
    subscription_burden_ratio: float
    subscription_load_monthly: float
    emergency_runway_days: float | None
    income_regularity_score: float
    overdraft_band: str
    overdraft_probability: float
    forecast_envelope: tuple[float, float, float] | None
    cash_crunch_date: date | None
    deltas: dict[str, VitalSignDelta] = field(default_factory=dict)
    top_alerts: list[TopAlert] = field(default_factory=list)


def compute_vital_signs(
    *,
    predict_result: PredictResult,
    daily: pd.DataFrame,
    transactions: pd.DataFrame | None = None,
    recurring_charges: Sequence[RecurringCharge] | None = None,
) -> VitalSigns:
    """Build a :class:`VitalSigns` from a prediction result and feature frame.

    Args:
        predict_result: Output of :func:`cashpulse.models.runner.run_predict`.
        daily: Daily-feature DataFrame returned by
            :meth:`~cashpulse.features.feature_store.FeatureStore.fetch_daily_features`.
            Indexed by date.
        transactions: Optional categorised-transaction frame, used as a
            fallback when ``daily`` is empty (very short histories) and
            for the subscription-load estimate.

    Returns:
        A fully-populated :class:`VitalSigns`.
    """
    as_of = _resolve_as_of(predict_result, daily, transactions)

    burn_delta = _burn_rate(daily)
    savings_delta = _savings_rate(daily)
    runway_delta = _emergency_runway(daily, transactions)
    sub_burden, sub_load = _subscription_load(
        daily, transactions, as_of, recurring_charges=recurring_charges
    )
    income_reg = _income_regularity(daily)

    overdraft_band = "unknown"
    overdraft_probability = 0.0
    overdraft = predict_result.overdraft
    if overdraft is not None:
        overdraft_band = overdraft.risk_band
        overdraft_probability = float(overdraft.probability)

    forecast_env, crunch = _forecast_envelope(
        predict_result.forecast, daily, transactions
    )

    deltas = {
        "burn_rate_monthly": burn_delta,
        "savings_rate": savings_delta,
        "subscription_burden_ratio": VitalSignDelta(value=sub_burden),
        "emergency_runway_days": runway_delta,
    }

    runway_value = _sanitize_runway_days(runway_delta.value)

    return VitalSigns(
        as_of=as_of,
        burn_rate_monthly=burn_delta.value,
        savings_rate=savings_delta.value,
        subscription_burden_ratio=sub_burden,
        subscription_load_monthly=sub_load,
        emergency_runway_days=runway_value,
        income_regularity_score=income_reg,
        overdraft_band=overdraft_band,
        overdraft_probability=overdraft_probability,
        forecast_envelope=forecast_env,
        cash_crunch_date=crunch,
        deltas=deltas,
        top_alerts=_collect_top_alerts(predict_result),
    )


# ----------------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------------


def _resolve_as_of(
    predict_result: PredictResult,
    daily: pd.DataFrame,
    transactions: pd.DataFrame | None,
) -> date:
    if predict_result.as_of is not None:
        return predict_result.as_of
    if not daily.empty:
        return pd.Timestamp(daily.index.max()).date()
    if transactions is not None and not transactions.empty:
        return pd.Timestamp(pd.to_datetime(transactions["date"]).max()).date()
    return date.today()


def _burn_rate(daily: pd.DataFrame) -> VitalSignDelta:
    """Trailing-30-day spend as a monthly figure, with 90-day baseline."""
    if daily.empty or "daily_spend" not in daily.columns:
        return VitalSignDelta(value=0.0)
    current = float(
        daily["daily_spend"].tail(_CURRENT_LOOKBACK_DAYS).sum()
    )
    if len(daily) < _CURRENT_LOOKBACK_DAYS + 1:
        return VitalSignDelta(value=current)
    # Baseline: up to 60 days strictly before the trailing-30 current window.
    earlier = daily["daily_spend"].iloc[: -_CURRENT_LOOKBACK_DAYS].tail(
        _BASELINE_LOOKBACK_DAYS - _CURRENT_LOOKBACK_DAYS
    )
    if earlier.empty:
        return VitalSignDelta(value=current)
    baseline_monthly = (
        float(earlier.sum()) / len(earlier) * _CURRENT_LOOKBACK_DAYS
    )
    return _build_delta(current, baseline_monthly)


def _savings_rate(daily: pd.DataFrame) -> VitalSignDelta:
    """Savings rate at the end of the daily frame, vs the prior 30 days."""
    col = "savings_rate_30d"
    if daily.empty or col not in daily.columns:
        return VitalSignDelta(value=0.0)
    series = daily[col].dropna()
    if series.empty:
        return VitalSignDelta(value=0.0)
    current = float(series.iloc[-1])
    if len(series) < _CURRENT_LOOKBACK_DAYS + 1:
        return VitalSignDelta(value=current)
    baseline = float(series.iloc[-(_CURRENT_LOOKBACK_DAYS + 1)])
    return _build_delta(current, baseline, signed=True)


def _sanitize_runway_days(value: float) -> float | None:
    if not math.isfinite(value) or value <= 0:
        return None
    if value >= 1000:
        return None
    return value


def _emergency_runway(
    daily: pd.DataFrame, transactions: pd.DataFrame | None
) -> VitalSignDelta:
    col = "emergency_runway_days"
    if daily.empty or col not in daily.columns:
        return VitalSignDelta(value=0.0)
    series = daily[col].dropna()
    if series.empty:
        return VitalSignDelta(value=0.0)
    raw_current = float(series.iloc[-1])
    current = _sanitize_runway_days(raw_current)
    if current is None:
        return VitalSignDelta(value=0.0)
    if len(series) < _CURRENT_LOOKBACK_DAYS + 1:
        return VitalSignDelta(value=current)
    baseline = float(series.iloc[-(_CURRENT_LOOKBACK_DAYS + 1)])
    if not math.isfinite(baseline):
        return VitalSignDelta(value=current)
    return _build_delta(current, baseline, signed=True)


def _subscription_load(
    daily: pd.DataFrame,
    transactions: pd.DataFrame | None,
    as_of: date,
    *,
    recurring_charges: Sequence[RecurringCharge] | None = None,
) -> tuple[float, float]:
    """Return ``(burden_ratio, monthly_dollar_load)``.

    Burden ratio comes from the ``subscription_burden_ratio`` column when
    available; the dollar load is derived from recurring transactions in
    the last 30 days when ``transactions`` is supplied.
    """
    ratio = 0.0
    if not daily.empty and "subscription_burden_ratio" in daily.columns:
        last = daily["subscription_burden_ratio"].dropna()
        if not last.empty:
            ratio = float(last.iloc[-1])

    monthly = 0.0
    if transactions is not None and not transactions.empty:
        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"])
        window_start = pd.Timestamp(as_of) - pd.Timedelta(days=30)
        recent = df[df["date"] >= window_start]
        if "is_recurring" in recent.columns:
            recurring = recent[recent["is_recurring"].astype(bool)]
        elif "category" in recent.columns:
            recurring = recent[recent["category"] == "Subscriptions & Recurring"]
        else:
            recurring = recent.iloc[:0]
        outflows = recurring.loc[recurring["amount"] < 0, "amount"]
        if not outflows.empty:
            monthly = float(-outflows.sum())
    if monthly == 0.0 and recurring_charges:
        for charge in recurring_charges:
            if charge.amount >= 0:
                continue
            per_cycle = abs(charge.amount)
            if charge.period_days > 0:
                monthly += per_cycle * (30.0 / charge.period_days)
    return ratio, monthly


def _income_regularity(daily: pd.DataFrame) -> float:
    if daily.empty or "income_regularity_score" not in daily.columns:
        return 0.0
    series = daily["income_regularity_score"].dropna()
    if series.empty:
        return 0.0
    return float(series.iloc[-1])


def _forecast_envelope(
    forecast: ForecastResult | None,
    daily: pd.DataFrame,
    transactions: pd.DataFrame | None,
) -> tuple[tuple[float, float, float] | None, date | None]:
    """Compute ``(lower, mean, upper)`` balance at the end of the horizon."""
    if forecast is None or forecast.predictions.empty:
        return None, None
    preds = forecast.predictions
    if forecast.target_col == "daily_net_cashflow":
        start_balance = _latest_balance(daily, transactions)
        if start_balance is None:
            return None, None
        cum_mean = preds["yhat"].cumsum() + start_balance
        cum_lower = preds["yhat_lower"].cumsum() + start_balance
        cum_upper = preds["yhat_upper"].cumsum() + start_balance
    else:
        cum_mean = preds["yhat"]
        cum_lower = preds["yhat_lower"]
        cum_upper = preds["yhat_upper"]
    envelope = (
        float(cum_lower.iloc[-1]),
        float(cum_mean.iloc[-1]),
        float(cum_upper.iloc[-1]),
    )
    # Cash-crunch date: first day the lower band goes negative.
    below_zero = cum_lower[cum_lower < 0]
    crunch: date | None = None
    if not below_zero.empty:
        crunch = pd.Timestamp(below_zero.index[0]).date()
    return envelope, crunch


def _latest_balance(
    daily: pd.DataFrame, transactions: pd.DataFrame | None
) -> float | None:
    if not daily.empty and "balance" in daily.columns:
        series = daily["balance"].dropna()
        if not series.empty:
            val = float(series.iloc[-1])
            if math.isfinite(val):
                return val
    if transactions is not None and not transactions.empty:
        tx_dates = pd.to_datetime(transactions["date"]).dt.normalize()
        end = (
            pd.Timestamp(daily.index.max()).normalize()
            if not daily.empty
            else pd.Timestamp(tx_dates.max())
        )
        start = pd.Timestamp(tx_dates.min())
        idx = pd.date_range(start, end, freq="D")
        combined = combined_eod_balance(transactions, idx)
        if not combined.empty and math.isfinite(float(combined.iloc[-1])):
            return float(combined.iloc[-1])
    return None


def _collect_top_alerts(predict_result: PredictResult) -> list[TopAlert]:
    """Pull the highest-severity alert from every detector, top 5 overall."""
    alerts: list[TopAlert] = []
    for sub in predict_result.subscription_alerts:
        alerts.append(
            TopAlert(
                source="subscription",
                severity=float(sub.severity),
                message=sub.message,
            )
        )
    for life in predict_result.lifestyle_alerts:
        alerts.append(
            TopAlert(
                source="lifestyle",
                severity=float(life.severity),
                message=life.message,
            )
        )
    for drift in predict_result.drift_alerts:
        alerts.append(
            TopAlert(
                source="drift",
                severity=float(min(1.0, drift.sigma / 5.0)),
                message=drift.message,
            )
        )
    for anom in predict_result.cashflow_anomalies:
        if not anom.is_anomaly:
            continue
        # decision_function scores are negative for anomalies; map to [0, 1].
        severity = float(min(1.0, max(0.0, -anom.score)))
        alerts.append(
            TopAlert(
                source="cashflow",
                severity=severity,
                message=(
                    f"Unusual cash-flow day on {anom.date.isoformat()} "
                    f"(score={anom.score:.2f})."
                ),
            )
        )
    overdraft = predict_result.overdraft
    if overdraft is not None:
        alerts.append(
            TopAlert(
                source="overdraft",
                severity=float(overdraft.probability),
                message=(
                    f"Overdraft risk {overdraft.risk_band.upper()} "
                    f"({overdraft.probability:.0%} in next "
                    f"{overdraft.horizon_days} days)."
                ),
            )
        )
    alerts.sort(key=lambda a: a.severity, reverse=True)
    return alerts[:5]


def _build_delta(
    current: float, baseline: float, *, signed: bool = False
) -> VitalSignDelta:
    """Build a delta with safe division and a categorical direction."""
    direction = "flat"
    delta_pct: float | None
    if baseline == 0 or not math.isfinite(baseline):
        delta_pct = None
    else:
        delta_pct = (current - baseline) / abs(baseline)
        if signed and delta_pct < 0:
            direction = "down"
        elif delta_pct > 0.005:
            direction = "up"
        elif delta_pct < -0.005:
            direction = "down"
    return VitalSignDelta(
        value=current,
        baseline=baseline if math.isfinite(baseline) else None,
        delta_pct=delta_pct,
        direction=direction,
    )


# ----------------------------------------------------------------------------
# Serialisation helper (the PDF and dashboard layers ask for plain dicts)
# ----------------------------------------------------------------------------


def vital_signs_to_dict(vs: VitalSigns) -> dict[str, Any]:
    """Render a :class:`VitalSigns` as a JSON-friendly dictionary."""
    return {
        "as_of": vs.as_of.isoformat(),
        "burn_rate_monthly": vs.burn_rate_monthly,
        "savings_rate": vs.savings_rate,
        "subscription_burden_ratio": vs.subscription_burden_ratio,
        "subscription_load_monthly": vs.subscription_load_monthly,
        "emergency_runway_days": vs.emergency_runway_days,
        "income_regularity_score": vs.income_regularity_score,
        "overdraft_band": vs.overdraft_band,
        "overdraft_probability": vs.overdraft_probability,
        "forecast_envelope": vs.forecast_envelope,
        "cash_crunch_date": (
            vs.cash_crunch_date.isoformat() if vs.cash_crunch_date else None
        ),
        "deltas": {
            k: {
                "value": v.value,
                "baseline": v.baseline,
                "delta_pct": v.delta_pct,
                "direction": v.direction,
            }
            for k, v in vs.deltas.items()
        },
        "top_alerts": [
            {"source": a.source, "severity": a.severity, "message": a.message}
            for a in vs.top_alerts
        ],
    }


__all__ = [
    "TopAlert",
    "VitalSignDelta",
    "VitalSigns",
    "compute_vital_signs",
    "vital_signs_to_dict",
]
