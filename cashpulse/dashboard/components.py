"""Reusable Streamlit components and chart builders.

Pure-Python helpers that build pandas/matplotlib artefacts. Streamlit
itself is only imported by the page modules so this file is safe to use
in tests without a Streamlit runtime.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from cashpulse.dashboard.state import DashboardData

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Forecast chart
# ----------------------------------------------------------------------------


def forecast_chart(data: DashboardData) -> Figure | None:
    """Plot history + 30-day projected balance envelope.

    Returns ``None`` when there is no forecast to display.
    """
    if (
        data.predict_result is None
        or data.predict_result.forecast is None
        or data.predict_result.forecast.predictions.empty
    ):
        return None

    preds = data.predict_result.forecast.predictions
    target_col = data.predict_result.forecast.target_col
    fig, ax = plt.subplots(figsize=(10, 4))

    if (
        target_col == "daily_net_cashflow"
        and "balance" in data.daily.columns
        and not data.daily["balance"].dropna().empty
    ):
        start_balance = float(data.daily["balance"].dropna().iloc[-1])
        cum_mean = preds["yhat"].cumsum() + start_balance
        cum_lower = preds["yhat_lower"].cumsum() + start_balance
        cum_upper = preds["yhat_upper"].cumsum() + start_balance
        history = data.daily["balance"].dropna().tail(60)
        ax.plot(history.index, history.to_numpy(), color="#0A2540", label="History")
        ax.plot(preds.index, cum_mean.to_numpy(), color="#1A73E8", label="Forecast")
        ax.fill_between(
            preds.index,
            cum_lower.to_numpy(),
            cum_upper.to_numpy(),
            color="#1A73E8",
            alpha=0.15,
            label="80% CI",
        )
        ax.axhline(0.0, color="#B00020", linestyle="--", lw=0.8, label="Overdraft")
        ax.set_ylabel("Projected balance ($)")
    else:
        ax.plot(preds.index, preds["yhat"].to_numpy(), color="#1A73E8", label="Forecast")
        ax.fill_between(
            preds.index,
            preds["yhat_lower"].to_numpy(),
            preds["yhat_upper"].to_numpy(),
            color="#1A73E8",
            alpha=0.15,
            label="80% CI",
        )
        ax.set_ylabel(target_col)

    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())  # type: ignore[no-untyped-call]
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))  # type: ignore[no-untyped-call]
    fig.autofmt_xdate()
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=False, fontsize=9)
    ax.set_title("Cash-flow forecast")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Cash flow chart
# ----------------------------------------------------------------------------


def daily_cashflow_chart(data: DashboardData) -> Figure | None:
    if data.daily.empty:
        return None
    daily = data.daily.tail(90)
    fig, ax = plt.subplots(figsize=(10, 4))
    income = daily.get("daily_income")
    spend = daily.get("daily_spend")
    if income is not None:
        ax.bar(
            daily.index,
            income.to_numpy(),
            color="#1B998B",
            label="Income",
            width=0.9,
        )
    if spend is not None:
        ax.bar(
            daily.index,
            -spend.to_numpy(),
            color="#B00020",
            label="Spend",
            width=0.9,
        )
    if "balance" in daily.columns and daily["balance"].notna().any():
        ax2 = ax.twinx()
        ax2.plot(
            daily.index,
            daily["balance"].to_numpy(),
            color="#0A2540",
            lw=1.6,
            label="Balance",
        )
        ax2.set_ylabel("Balance ($)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily $")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.set_title("Daily cash flow (last 90 days)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Category chart
# ----------------------------------------------------------------------------


def category_spend_table(data: DashboardData) -> pd.DataFrame:
    """Return a top-level-category spend summary (last 30 days)."""
    if data.transactions.empty:
        return pd.DataFrame()
    df = data.transactions.copy()
    df["date"] = pd.to_datetime(df["date"])
    end = df["date"].max()
    window_start = end - pd.Timedelta(days=29)
    recent = df[df["date"] >= window_start]
    outflows = recent[recent["amount"] < 0]
    if outflows.empty or "category" not in outflows.columns:
        return pd.DataFrame()
    grouped = (
        outflows.groupby("category")["amount"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "spend", "count": "n_transactions"})
    )
    grouped["spend"] = -grouped["spend"]
    grouped = grouped.sort_values("spend", ascending=False)
    grouped.index.name = "Category"
    return pd.DataFrame(grouped)


def category_pie_chart(data: DashboardData) -> Figure | None:
    table = category_spend_table(data)
    if table.empty:
        return None
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = plt.colormaps["tab20"](range(len(table)))
    ax.pie(
        table["spend"].to_numpy(),
        labels=list(table.index),
        autopct="%1.1f%%",
        startangle=90,
        colors=list(colors),
    )
    ax.set_title("Spend share by category (last 30 days)")
    return fig


def category_trend_chart(data: DashboardData) -> Figure | None:
    """Monthly per-category outflow stack."""
    if data.transactions.empty:
        return None
    df = data.transactions.copy()
    df["date"] = pd.to_datetime(df["date"])
    outflows = df[df["amount"] < 0].copy()
    if outflows.empty or "category" not in outflows.columns:
        return None
    outflows["month"] = outflows["date"].dt.to_period("M").dt.to_timestamp()
    outflows["spend"] = -outflows["amount"].astype("float64")
    pivot = (
        outflows.groupby(["month", "category"])["spend"]
        .sum()
        .unstack(fill_value=0)  # type: ignore[call-overload]
        .astype("float64")
    )
    if pivot.empty:
        return None
    fig, ax = plt.subplots(figsize=(10, 4))
    pivot.plot(kind="bar", stacked=True, ax=ax, colormap="tab20", legend=True)
    ax.set_ylabel("Spend ($)")
    ax.set_xlabel("Month")
    ax.set_title("Monthly spend by top-level category")
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Subscription / anomaly tables
# ----------------------------------------------------------------------------


def recurring_charges_table(data: DashboardData) -> pd.DataFrame:
    if not data.recurring:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for c in data.recurring:
        first_seen: date | None = (
            min(d for d, _ in c.price_history) if c.price_history else None
        )
        rows.append(
            {
                "Merchant": c.merchant,
                "Account": c.account_id,
                "Category": f"{c.category or '—'} / {c.subcategory or '—'}",
                "Period": c.period_label,
                "Amount": c.amount,
                "Confidence": c.confidence,
                "Trend": c.trend.value,
                "Next expected": (
                    c.next_expected_date.isoformat()
                    if c.next_expected_date
                    else "—"
                ),
                "First seen": first_seen.isoformat() if first_seen else "—",
                "Occurrences": len(c.price_history),
            }
        )
    return pd.DataFrame(rows).sort_values("Amount")


def subscription_alerts_table(data: DashboardData) -> pd.DataFrame:
    if data.predict_result is None:
        return pd.DataFrame()
    alerts = data.predict_result.subscription_alerts
    if not alerts:
        return pd.DataFrame()
    rows = [
        {
            "Kind": a.kind.value,
            "Merchant": a.merchant,
            "Severity": a.severity,
            "Detected": a.detected_at.isoformat(),
            "Message": a.message,
        }
        for a in alerts
    ]
    return pd.DataFrame(rows).sort_values("Severity", ascending=False)


def anomaly_timeline_table(data: DashboardData) -> pd.DataFrame:
    if data.predict_result is None:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for sub_alert in data.predict_result.subscription_alerts:
        rows.append(
            {
                "Date": sub_alert.detected_at.isoformat(),
                "Source": "subscription",
                "Severity": sub_alert.severity,
                "Message": sub_alert.message,
            }
        )
    for life_alert in data.predict_result.lifestyle_alerts:
        rows.append(
            {
                "Date": life_alert.detected_at.isoformat(),
                "Source": "lifestyle",
                "Severity": life_alert.severity,
                "Message": life_alert.message,
            }
        )
    for drift_alert in data.predict_result.drift_alerts:
        rows.append(
            {
                "Date": drift_alert.detected_at.isoformat(),
                "Source": "drift",
                "Severity": min(1.0, drift_alert.sigma / 5.0),
                "Message": drift_alert.message,
            }
        )
    for anom in data.predict_result.cashflow_anomalies:
        if not anom.is_anomaly:
            continue
        rows.append(
            {
                "Date": anom.date.isoformat(),
                "Source": "cashflow",
                "Severity": min(1.0, max(0.0, -anom.score)),
                "Message": f"Unusual cash-flow day (score={anom.score:.2f}).",
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Date", "Severity"], ascending=[False, False])


# ----------------------------------------------------------------------------
# Scenarios (what-if subscription cancellation)
# ----------------------------------------------------------------------------


def scenario_outcome(
    data: DashboardData,
    *,
    cancelled_merchants: tuple[str, ...],
) -> dict[str, float]:
    """Project annualised savings + new burden ratio for a cancellation set.

    Args:
        data: Loaded dashboard data.
        cancelled_merchants: Merchant strings (exact match) to imagine
            cancelling.

    Returns:
        Dict with ``monthly_savings``, ``annual_savings`` and
        ``new_burden_ratio`` keys.
    """
    monthly_savings = 0.0
    for charge in data.recurring:
        if charge.merchant not in cancelled_merchants:
            continue
        per_cycle = abs(charge.amount)
        if charge.period_days <= 0:
            continue
        per_day = per_cycle / charge.period_days
        monthly_savings += per_day * 30.0
    annual_savings = monthly_savings * 12.0
    new_burden: float | None = None
    if data.vital_signs is not None and data.vital_signs.subscription_load_monthly > 0:
        previous_load = data.vital_signs.subscription_load_monthly
        previous_ratio = data.vital_signs.subscription_burden_ratio
        if previous_load > 0 and previous_ratio > 0:
            implied_income = previous_load / previous_ratio
            if implied_income > 0:
                new_load = max(0.0, previous_load - monthly_savings)
                new_burden = new_load / implied_income
    return {
        "monthly_savings": monthly_savings,
        "annual_savings": annual_savings,
        "new_burden_ratio": new_burden,
    }


__all__ = [
    "anomaly_timeline_table",
    "category_pie_chart",
    "category_spend_table",
    "category_trend_chart",
    "daily_cashflow_chart",
    "forecast_chart",
    "recurring_charges_table",
    "scenario_outcome",
    "subscription_alerts_table",
]
