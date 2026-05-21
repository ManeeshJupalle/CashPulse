"""Streamlit entry point for the CashPulse dashboard.

Launch with ``cashpulse dashboard`` or directly via
``streamlit run -m cashpulse.dashboard.app``.

The six pages mirror the architecture-doc layout:

1. **Overview** — vital-signs panel + 30-day forecast
2. **Cash Flow** — daily balance projection + income/expense bars
3. **Categories** — spend share + month-over-month trends
4. **Subscriptions** — every recurring charge + zombie flags
5. **Anomalies** — timeline of detector alerts
6. **Forecast** — interactive what-if scenarios

Each page is a top-level function; the sidebar radio button drives
dispatch. We deliberately avoid Streamlit's ``pages/`` directory
convention so the entire app ships as one importable module.
"""

from __future__ import annotations

import logging

import streamlit as st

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
from cashpulse.dashboard.state import (
    DashboardData,
    load_dashboard_data,
    parse_cli_args,
)
from cashpulse.output.report_generator import vital_signs_lines

logger = logging.getLogger(__name__)


PAGE_NAMES: tuple[str, ...] = (
    "Overview",
    "Cash Flow",
    "Categories",
    "Subscriptions",
    "Anomalies",
    "Forecast",
)


@st.cache_resource
def _cached_data() -> DashboardData:
    config = parse_cli_args()
    return load_dashboard_data(config)


def main() -> None:
    """Entry point invoked by ``streamlit run``."""
    st.set_page_config(
        page_title="CashPulse",
        page_icon="💰",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    data = _cached_data()

    st.sidebar.title("CashPulse")
    st.sidebar.caption("Local-only personal cash-flow ML")
    page = st.sidebar.radio("Page", PAGE_NAMES, label_visibility="collapsed")
    if st.sidebar.button("🔄 Reload data", help="Re-load from SQLite + re-predict"):
        _cached_data.clear()
        st.rerun()

    if data.predict_error:
        st.error(
            f"Prediction failed: {data.predict_error}. "
            "Run `cashpulse featurize` and `cashpulse train`, then reload."
        )
    if data.transactions.empty:
        st.warning(
            "No transactions found. Run `cashpulse scan --input <path>` "
            "and `cashpulse train` first."
        )
        return

    if page == "Overview":
        _page_overview(data)
    elif page == "Cash Flow":
        _page_cashflow(data)
    elif page == "Categories":
        _page_categories(data)
    elif page == "Subscriptions":
        _page_subscriptions(data)
    elif page == "Anomalies":
        _page_anomalies(data)
    elif page == "Forecast":
        _page_forecast(data)


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------


def _page_overview(data: DashboardData) -> None:
    st.title("Overview")
    vs = data.vital_signs
    if vs is None:
        st.info("Run `cashpulse train` to populate vital signs.")
        return
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Burn rate",
        f"${vs.burn_rate_monthly:,.0f}/mo",
        _format_delta(vs.deltas.get("burn_rate_monthly")),
    )
    col2.metric(
        "Savings rate",
        f"{vs.savings_rate:.1%}",
        _format_delta(vs.deltas.get("savings_rate")),
    )
    col3.metric(
        "Subscription load",
        f"${vs.subscription_load_monthly:,.0f}/mo",
        f"{vs.subscription_burden_ratio:.1%} of income",
    )
    col4, col5, col6 = st.columns(3)
    col4.metric(
        "Emergency runway",
        _format_runway(vs.emergency_runway_days),
        _format_delta(vs.deltas.get("emergency_runway_days")),
    )
    col5.metric(
        "Income regularity",
        f"{vs.income_regularity_score:.2f}",
    )
    col6.metric(
        "Overdraft risk",
        vs.overdraft_band.upper(),
        f"{vs.overdraft_probability:.0%} probability",
    )
    st.divider()

    chart = forecast_chart(data)
    if chart is not None:
        st.pyplot(chart)
    else:
        st.info("Forecaster not yet trained — see the Train phase docs.")

    if vs.top_alerts:
        st.subheader("Top alerts")
        for alert in vs.top_alerts:
            st.warning(f"[{alert.source}] {alert.message}")
    else:
        st.success("No anomalies detected.")

    with st.expander("Raw vital-signs report"):
        st.code("\n".join(vital_signs_lines(vs)), language="text")


def _page_cashflow(data: DashboardData) -> None:
    st.title("Cash Flow")
    chart = daily_cashflow_chart(data)
    if chart is not None:
        st.pyplot(chart)
    if not data.daily.empty:
        st.subheader("Daily features (tail)")
        st.dataframe(data.daily.tail(60))


def _page_categories(data: DashboardData) -> None:
    st.title("Categories")
    summary = category_spend_table(data)
    if not summary.empty:
        st.subheader("Last 30 days")
        st.dataframe(summary.style.format({"spend": "${:,.2f}"}))
    pie = category_pie_chart(data)
    if pie is not None:
        st.pyplot(pie)
    trend = category_trend_chart(data)
    if trend is not None:
        st.subheader("Month-over-month")
        st.pyplot(trend)


def _page_subscriptions(data: DashboardData) -> None:
    st.title("Subscriptions")
    charges = recurring_charges_table(data)
    if charges.empty:
        st.info("No recurring charges detected.")
        return
    st.subheader(f"Detected recurring charges ({len(charges)})")
    st.dataframe(
        charges.style.format({"Amount": "${:,.2f}", "Confidence": "{:.0%}"})
    )
    alerts = subscription_alerts_table(data)
    if not alerts.empty:
        st.subheader("Alerts")
        st.dataframe(alerts.style.format({"Severity": "{:.2f}"}))


def _page_anomalies(data: DashboardData) -> None:
    st.title("Anomalies")
    timeline = anomaly_timeline_table(data)
    if timeline.empty:
        st.success("No anomalies detected.")
        return
    st.dataframe(timeline.style.format({"Severity": "{:.2f}"}))
    if data.predict_result is not None and data.predict_result.overdraft is not None:
        st.subheader("Overdraft factor breakdown")
        contributions = data.predict_result.overdraft.feature_contributions
        if contributions:
            sorted_items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
            for feature, value in sorted_items:
                st.write(f"**{feature}**: {value:+.3f}")


def _page_forecast(data: DashboardData) -> None:
    st.title("Forecast & Scenarios")
    chart = forecast_chart(data)
    if chart is not None:
        st.pyplot(chart)
    st.divider()
    st.subheader("What-if: cancel subscriptions")
    if not data.recurring:
        st.info("No recurring charges to experiment with.")
        return
    merchants = sorted({c.merchant for c in data.recurring})
    cancelled = st.multiselect(
        "Pick subscriptions to imagine cancelling:",
        options=merchants,
    )
    outcome = scenario_outcome(data, cancelled_merchants=tuple(cancelled))
    col1, col2, col3 = st.columns(3)
    col1.metric("Monthly savings", f"${outcome['monthly_savings']:,.2f}")
    col2.metric("Annual savings", f"${outcome['annual_savings']:,.2f}")
    burden = outcome["new_burden_ratio"]
    col3.metric(
        "New subscription burden",
        f"{burden:.1%}" if burden is not None else "n/a",
    )


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _format_delta(delta: object | None) -> str | None:
    if delta is None:
        return None
    pct = getattr(delta, "delta_pct", None)
    direction = getattr(delta, "direction", "flat")
    if pct is None or direction == "flat":
        return None
    return f"{pct * 100:+.1f}%"


def _format_runway(days: float | None) -> str:
    if days is None:
        return "n/a"
    return f"{days:.1f} days"


if __name__ == "__main__":  # pragma: no cover
    main()
