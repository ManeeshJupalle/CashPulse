"""Rich terminal renderer for the financial vital-signs report.

Mirrors the panel layout from the architecture doc: a single boxed page
with the six headline metrics, an anomalies block, and the 30-day
forecast envelope. Render output is plain text by default (``str``
lines) so the PDF exporter can re-use the same content.
"""

from __future__ import annotations

import math

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cashpulse.output.vital_signs import VitalSigns

# ----------------------------------------------------------------------------
# Pure-text rendering (re-used by the PDF exporter)
# ----------------------------------------------------------------------------


def vital_signs_lines(vs: VitalSigns) -> list[str]:
    """Render a :class:`VitalSigns` as a flat list of display lines.

    The list is used directly by both the terminal panel and the PDF
    exporter. Each line is plain ASCII text; the renderer adds any colour
    or layout chrome on top.
    """
    lines: list[str] = []
    lines.append(f"Report: {vs.as_of.strftime('%B %Y')}")
    lines.append(f"As of:  {vs.as_of.isoformat()}")
    lines.append("")

    burn_line = (
        f"Burn rate         ${vs.burn_rate_monthly:,.0f}/mo"
        f" {_format_delta(vs.deltas.get('burn_rate_monthly'))}"
    )
    lines.append(burn_line)

    savings_line = (
        f"Savings rate      {_format_savings(vs.savings_rate)}"
        f" {_format_delta(vs.deltas.get('savings_rate'))}"
    )
    lines.append(savings_line)

    sub_line = (
        f"Subscription load ${vs.subscription_load_monthly:,.0f}/mo"
        f" ({vs.subscription_burden_ratio:.1%} of income)"
    )
    lines.append(sub_line)

    runway_line = (
        f"Emergency runway  {_format_runway(vs.emergency_runway_days)}"
        f" {_format_delta(vs.deltas.get('emergency_runway_days'))}"
    )
    lines.append(runway_line)

    income_reg_line = (
        f"Income regularity {vs.income_regularity_score:.2f}"
        f" ({_regularity_band(vs.income_regularity_score)})"
    )
    lines.append(income_reg_line)

    overdraft_line = (
        f"Overdraft risk    {vs.overdraft_band.upper()}"
        f" ({vs.overdraft_probability:.0%} probability)"
    )
    lines.append(overdraft_line)
    lines.append("")

    if vs.top_alerts:
        lines.append(f"ANOMALIES DETECTED: {len(vs.top_alerts)}")
        for alert in vs.top_alerts:
            lines.append(f"  - [{alert.source}] {alert.message}")
    else:
        lines.append("ANOMALIES DETECTED: 0")
    lines.append("")

    lines.append("30-DAY FORECAST")
    if vs.forecast_envelope is not None:
        lower, mean, upper = vs.forecast_envelope
        lines.append(
            f"  Balance projection: ${lower:,.0f} - ${upper:,.0f}"
            f" (mean ${mean:,.0f}, 80% CI)"
        )
    else:
        lines.append("  No forecaster trained or insufficient history.")
    if vs.cash_crunch_date is not None:
        lines.append(
            f"  Next cash crunch: lower band drops below $0 on "
            f"{vs.cash_crunch_date.isoformat()}"
        )
    else:
        lines.append("  No cash crunch projected inside the horizon.")

    return lines


# ----------------------------------------------------------------------------
# Rich rendering
# ----------------------------------------------------------------------------


def render_vital_signs_report(
    vs: VitalSigns,
    *,
    console: Console | None = None,
) -> Panel:
    """Render ``vs`` to a Rich panel.

    Args:
        vs: The vital signs to render.
        console: Optional :class:`rich.console.Console` — when supplied,
            the panel is printed to it as a side-effect. The panel is
            also returned so callers can compose it into bigger layouts.

    Returns:
        A :class:`rich.panel.Panel` ready to display.
    """
    table = Table.grid(padding=(0, 2))
    table.add_column(justify="left")
    table.add_column(justify="left")

    table.add_row(
        Text("Burn rate", style="cyan"),
        _value_text(
            f"${vs.burn_rate_monthly:,.0f}/mo",
            vs.deltas.get("burn_rate_monthly"),
            higher_is_bad=True,
        ),
    )
    table.add_row(
        Text("Savings rate", style="cyan"),
        _value_text(
            _format_savings(vs.savings_rate),
            vs.deltas.get("savings_rate"),
            higher_is_bad=False,
        ),
    )
    table.add_row(
        Text("Subscription load", style="cyan"),
        Text(
            f"${vs.subscription_load_monthly:,.0f}/mo "
            f"({vs.subscription_burden_ratio:.1%} of income)",
            style="bold",
        ),
    )
    table.add_row(
        Text("Emergency runway", style="cyan"),
        _value_text(
            _format_runway(vs.emergency_runway_days),
            vs.deltas.get("emergency_runway_days"),
            higher_is_bad=False,
        ),
    )
    table.add_row(
        Text("Income regularity", style="cyan"),
        Text(
            f"{vs.income_regularity_score:.2f} "
            f"({_regularity_band(vs.income_regularity_score)})",
            style="bold",
        ),
    )
    table.add_row(
        Text("Overdraft risk", style="cyan"),
        _overdraft_text(vs.overdraft_band, vs.overdraft_probability),
    )

    alerts_block = _render_alerts_block(vs)
    forecast_block = _render_forecast_block(vs)

    body = Table.grid(padding=(1, 0))
    body.add_column()
    body.add_row(table)
    body.add_row(alerts_block)
    body.add_row(forecast_block)

    panel = Panel(
        body,
        title=f"CashPulse Vital Signs — {vs.as_of.strftime('%B %Y')}",
        border_style="cyan",
        padding=(1, 2),
    )
    if console is not None:
        console.print(panel)
    return panel


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _render_alerts_block(vs: VitalSigns) -> Table:
    grid = Table.grid()
    grid.add_column()
    if not vs.top_alerts:
        grid.add_row(Text("No anomalies detected.", style="green"))
        return grid
    grid.add_row(
        Text(
            f"ANOMALIES DETECTED: {len(vs.top_alerts)}",
            style="bold red",
        )
    )
    for alert in vs.top_alerts:
        grid.add_row(
            Text(f"  [{alert.source}] ", style="dim")
            + Text(alert.message, style="yellow")
        )
    return grid


def _render_forecast_block(vs: VitalSigns) -> Table:
    grid = Table.grid()
    grid.add_column()
    grid.add_row(Text("30-DAY FORECAST", style="bold cyan"))
    if vs.forecast_envelope is not None:
        lower, mean, upper = vs.forecast_envelope
        grid.add_row(
            Text("  Balance projection: ", style="dim")
            + Text(
                f"${lower:,.0f} - ${upper:,.0f}",
                style="bold",
            )
            + Text(f" (mean ${mean:,.0f}, 80% CI)", style="dim")
        )
    else:
        grid.add_row(
            Text(
                "  No forecaster trained or insufficient history.",
                style="dim",
            )
        )
    if vs.cash_crunch_date is not None:
        grid.add_row(
            Text("  ! ", style="red")
            + Text(
                f"Lower band drops below $0 on "
                f"{vs.cash_crunch_date.isoformat()}",
                style="bold red",
            )
        )
    else:
        grid.add_row(
            Text("  No cash crunch projected inside horizon.", style="green")
        )
    return grid


def _value_text(
    value: str,
    delta: object | None,
    *,
    higher_is_bad: bool,
) -> Text:
    """Render a value with a coloured delta arrow when one is available."""
    text = Text(value, style="bold")
    if delta is None:
        return text
    pct = getattr(delta, "delta_pct", None)
    direction = getattr(delta, "direction", "flat")
    if pct is None or direction == "flat":
        return text
    if direction == "up":
        good = not higher_is_bad
        text += Text(f" ^ {abs(pct):.0%}", style="green" if good else "red")
    else:
        good = higher_is_bad
        text += Text(f" v {abs(pct):.0%}", style="green" if good else "red")
    return text


def _overdraft_text(band: str, probability: float) -> Text:
    band_upper = band.upper()
    colour = {"LOW": "green", "MODERATE": "yellow", "HIGH": "red"}.get(
        band_upper, "white"
    )
    return Text(f"{band_upper} ({probability:.0%} probability)", style=f"bold {colour}")


def _format_delta(delta: object | None) -> str:
    if delta is None:
        return ""
    pct = getattr(delta, "delta_pct", None)
    direction = getattr(delta, "direction", "flat")
    if pct is None or direction == "flat":
        return ""
    arrow = "^" if direction == "up" else "v"
    return f"({arrow} {abs(pct):.0%})"


def _format_savings(rate: float) -> str:
    if not math.isfinite(rate):
        return "n/a"
    return f"{rate:.1%}"


def _format_runway(days: float | None) -> str:
    if days is None or not math.isfinite(days):
        return "n/a"
    if days >= 1000:
        return ">1000 days"
    return f"{days:.1f} days"


def _regularity_band(score: float) -> str:
    if score >= 0.8:
        return "HIGH"
    if score >= 0.5:
        return "MEDIUM"
    return "LOW"


def render_summary_text(vs: VitalSigns) -> str:
    """Plain-text summary, used for logging and PDF body text."""
    return "\n".join(vital_signs_lines(vs))


__all__ = [
    "render_summary_text",
    "render_vital_signs_report",
    "vital_signs_lines",
]
