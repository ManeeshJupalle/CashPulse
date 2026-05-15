"""PDF exporter for the financial vital-signs report.

Combines a matplotlib forecast chart with a reportlab page that lays out
the headline metrics and the top alerts. The PDF is self-contained — no
external assets are required.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import matplotlib

# Use a non-interactive backend so the PDF exporter is safe to call from
# CLI / test contexts without a display.
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from cashpulse.models.forecaster.prophet_xgb import ForecastResult
from cashpulse.output.vital_signs import VitalSigns

logger = logging.getLogger(__name__)


def export_pdf_report(
    *,
    vital_signs: VitalSigns,
    forecast: ForecastResult | None,
    daily: pd.DataFrame | None,
    output_path: Path,
) -> Path:
    """Render the vital-signs report to a PDF file.

    Args:
        vital_signs: Aggregated metrics for the page header.
        forecast: Forecast envelope to plot. When None, the chart is
            replaced with a placeholder paragraph.
        daily: Optional historical daily feature frame. When supplied,
            the chart prepends recent historical balance / cashflow for
            context. Indexed by date.
        output_path: Destination ``.pdf`` path. Parent directories are
            created automatically.

    Returns:
        The path that was written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title",
        parent=styles["Title"],
        textColor=colors.HexColor("#0A2540"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#0A2540"),
        spaceAfter=6,
        spaceBefore=12,
    )
    body_style = styles["BodyText"]
    body_style.spaceAfter = 6

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        title="CashPulse Vital Signs",
        author="CashPulse",
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    story: list[object] = []

    story.append(
        Paragraph(
            f"CashPulse Vital Signs — {vital_signs.as_of.strftime('%B %Y')}",
            title_style,
        )
    )
    story.append(
        Paragraph(
            f"Report generated for snapshot dated "
            f"<b>{vital_signs.as_of.isoformat()}</b>.",
            body_style,
        )
    )
    story.append(Spacer(1, 0.1 * inch))

    # Headline metrics table
    story.append(Paragraph("Headline Metrics", section_style))
    story.append(_metrics_table(vital_signs))

    # Forecast chart
    story.append(Paragraph("30-Day Forecast", section_style))
    chart_bytes = _render_forecast_chart(forecast=forecast, daily=daily)
    if chart_bytes is not None:
        story.append(
            Image(chart_bytes, width=7.0 * inch, height=3.4 * inch)
        )
    else:
        story.append(
            Paragraph(
                "No forecaster trained or insufficient history.",
                body_style,
            )
        )

    if vital_signs.cash_crunch_date is not None:
        story.append(
            Paragraph(
                f"<b>Warning:</b> Lower band drops below $0 on "
                f"<b>{vital_signs.cash_crunch_date.isoformat()}</b>.",
                body_style,
            )
        )

    # Alerts
    story.append(Paragraph("Top Alerts", section_style))
    if vital_signs.top_alerts:
        story.append(_alerts_table(vital_signs))
    else:
        story.append(
            Paragraph("No anomalies detected for this snapshot.", body_style)
        )

    # Privacy footer
    story.append(PageBreak())
    story.append(Paragraph("About CashPulse", section_style))
    story.append(
        Paragraph(
            "CashPulse runs entirely on your local machine. No bank "
            "credentials. No network calls during analysis. No telemetry. "
            "Your data never leaves your computer.",
            body_style,
        )
    )

    doc.build(story)
    logger.info("Wrote PDF report to %s", output_path)
    return output_path


# ----------------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------------


def _metrics_table(vs: VitalSigns) -> Table:
    rows = [
        ["Metric", "Value", "Trend"],
        [
            "Burn rate",
            f"${vs.burn_rate_monthly:,.0f}/mo",
            _delta_cell(vs.deltas.get("burn_rate_monthly")),
        ],
        [
            "Savings rate",
            f"{vs.savings_rate:.1%}",
            _delta_cell(vs.deltas.get("savings_rate")),
        ],
        [
            "Subscription load",
            f"${vs.subscription_load_monthly:,.0f}/mo "
            f"({vs.subscription_burden_ratio:.1%} of income)",
            "",
        ],
        [
            "Emergency runway",
            _format_runway(vs.emergency_runway_days),
            _delta_cell(vs.deltas.get("emergency_runway_days")),
        ],
        [
            "Income regularity",
            f"{vs.income_regularity_score:.2f}",
            "",
        ],
        [
            "Overdraft risk",
            f"{vs.overdraft_band.upper()} "
            f"({vs.overdraft_probability:.0%} probability)",
            "",
        ],
    ]
    table = Table(rows, colWidths=[1.8 * inch, 3.2 * inch, 1.6 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0A2540")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    colors.HexColor("#F6F8FB"),
                    colors.white,
                ]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CDD3DA")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _alerts_table(vs: VitalSigns) -> Table:
    rows: list[list[str]] = [["Source", "Severity", "Message"]]
    for alert in vs.top_alerts:
        rows.append(
            [
                alert.source,
                f"{alert.severity:.2f}",
                alert.message,
            ]
        )
    table = Table(rows, colWidths=[1.0 * inch, 0.9 * inch, 4.7 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0A2540")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    colors.HexColor("#FDF6EC"),
                    colors.white,
                ]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CDD3DA")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _delta_cell(delta: object | None) -> str:
    if delta is None:
        return ""
    pct = getattr(delta, "delta_pct", None)
    direction = getattr(delta, "direction", "flat")
    if pct is None or direction == "flat":
        return ""
    arrow = "^" if direction == "up" else "v"
    return f"{arrow} {abs(pct):.0%}"


def _format_runway(days: float | None) -> str:
    if days is None:
        return "n/a"
    return f"{days:.1f} days"


def _render_forecast_chart(
    *,
    forecast: ForecastResult | None,
    daily: pd.DataFrame | None,
) -> io.BytesIO | None:
    """Render the forecast envelope chart and return a PNG buffer."""
    if forecast is None or forecast.predictions.empty:
        return None
    preds = forecast.predictions
    fig, ax = plt.subplots(figsize=(10, 4.5))

    # Plot the forecasted target as a cumulative balance if possible.
    if (
        forecast.target_col == "daily_net_cashflow"
        and daily is not None
        and not daily.empty
    ):
        # Determine the starting balance for cumulative projection.
        start_balance = 0.0
        if "balance" in daily.columns:
            balance_series = daily["balance"].dropna()
            if not balance_series.empty:
                start_balance = float(balance_series.iloc[-1])
        cum_mean = preds["yhat"].cumsum() + start_balance
        cum_lower = preds["yhat_lower"].cumsum() + start_balance
        cum_upper = preds["yhat_upper"].cumsum() + start_balance
        if "balance" in daily.columns:
            history = daily["balance"].dropna().tail(60)
            if not history.empty:
                ax.plot(
                    history.index,
                    history.to_numpy(),
                    color="#0A2540",
                    lw=1.5,
                    label="History",
                )
        ax.plot(preds.index, cum_mean.to_numpy(), color="#1A73E8", lw=2.0, label="Forecast")
        ax.fill_between(
            preds.index,
            cum_lower.to_numpy(),
            cum_upper.to_numpy(),
            color="#1A73E8",
            alpha=0.15,
            label="80% CI",
        )
        ax.axhline(0.0, color="#B00020", lw=0.8, linestyle="--", label="Overdraft")
        ax.set_ylabel("Projected balance ($)")
    else:
        ax.plot(preds.index, preds["yhat"].to_numpy(), color="#1A73E8", lw=2.0, label="Forecast")
        ax.fill_between(
            preds.index,
            preds["yhat_lower"].to_numpy(),
            preds["yhat_upper"].to_numpy(),
            color="#1A73E8",
            alpha=0.15,
            label="80% CI",
        )
        ax.set_ylabel(forecast.target_col)

    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())  # type: ignore[no-untyped-call]
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))  # type: ignore[no-untyped-call]
    fig.autofmt_xdate()
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=False, fontsize=9)
    ax.set_title("Cash-flow forecast envelope")
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120)
    plt.close(fig)
    buffer.seek(0)
    return buffer


__all__ = ["export_pdf_report"]
