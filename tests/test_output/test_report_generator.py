"""Tests for the rich terminal report renderer."""

from __future__ import annotations

import pandas as pd
from rich.console import Console
from rich.panel import Panel

from cashpulse.models.runner import PredictResult
from cashpulse.output.report_generator import (
    render_summary_text,
    render_vital_signs_report,
    vital_signs_lines,
)
from cashpulse.output.vital_signs import compute_vital_signs


def test_vital_signs_lines_contains_headline_metrics(
    synthetic_daily: pd.DataFrame,
    synthetic_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=synthetic_predict_result,
        daily=synthetic_daily,
    )
    lines = vital_signs_lines(vs)
    text = "\n".join(lines)
    assert "Burn rate" in text
    assert "Savings rate" in text
    assert "Subscription load" in text
    assert "Emergency runway" in text
    assert "Income regularity" in text
    assert "Overdraft risk" in text
    assert "30-DAY FORECAST" in text


def test_render_vital_signs_report_returns_panel(
    synthetic_daily: pd.DataFrame,
    synthetic_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=synthetic_predict_result,
        daily=synthetic_daily,
    )
    panel = render_vital_signs_report(vs)
    assert isinstance(panel, Panel)


def test_render_vital_signs_report_writes_to_console(
    synthetic_daily: pd.DataFrame,
    synthetic_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=synthetic_predict_result,
        daily=synthetic_daily,
    )
    console = Console(record=True, width=120)
    render_vital_signs_report(vs, console=console)
    text = console.export_text()
    assert "CashPulse" in text
    assert "Overdraft risk" in text


def test_render_summary_text_with_empty_alerts(
    synthetic_daily: pd.DataFrame,
) -> None:
    pr = PredictResult(as_of=synthetic_daily.index.max().date())
    vs = compute_vital_signs(predict_result=pr, daily=synthetic_daily)
    text = render_summary_text(vs)
    assert "ANOMALIES DETECTED: 0" in text
