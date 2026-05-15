"""Tests for the PDF exporter."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cashpulse.models.runner import PredictResult
from cashpulse.output.pdf_export import export_pdf_report
from cashpulse.output.vital_signs import compute_vital_signs


def test_export_pdf_report_writes_file(
    tmp_path: Path,
    synthetic_daily: pd.DataFrame,
    synthetic_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=synthetic_predict_result,
        daily=synthetic_daily,
    )
    output = tmp_path / "vitals.pdf"
    written = export_pdf_report(
        vital_signs=vs,
        forecast=synthetic_predict_result.forecast,
        daily=synthetic_daily,
        output_path=output,
    )
    assert written == output
    assert output.exists()
    # PDF magic bytes
    with open(output, "rb") as fh:
        head = fh.read(4)
    assert head == b"%PDF"
    assert output.stat().st_size > 1_000


def test_export_pdf_report_without_forecast(
    tmp_path: Path,
    synthetic_daily: pd.DataFrame,
) -> None:
    pr = PredictResult(as_of=synthetic_daily.index.max().date())
    vs = compute_vital_signs(predict_result=pr, daily=synthetic_daily)
    output = tmp_path / "vitals_no_forecast.pdf"
    export_pdf_report(
        vital_signs=vs,
        forecast=None,
        daily=synthetic_daily,
        output_path=output,
    )
    assert output.exists()
