"""Tests for the analyze/report orchestration runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.output.runner import AnalyzeResult, run_analyze, run_report


def test_run_analyze_uses_existing_data(
    populated_pipeline: CashPulseConfig,
) -> None:
    result = run_analyze(config=populated_pipeline)
    assert isinstance(result, AnalyzeResult)
    assert result.vital_signs is not None
    assert result.predict_result is not None
    # Training was triggered because the model dir was empty.
    assert result.train_result is not None
    assert result.scan_count == 0


def test_run_analyze_with_input_path(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    """End-to-end: scan + everything from a fresh isolated config."""
    from cashpulse.categorize.runner import run_categorize
    from cashpulse.features.runner import run_featurize
    from cashpulse.ingest.scan import run_scan
    from tests.helpers import build_stub_classifier as _build_stub_classifier

    # We pre-populate the DB so the categorize/featurize stages are cheap;
    # run_analyze still calls them but they're idempotent.
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    run_categorize(
        config=isolated_config, classifier=_build_stub_classifier(db_path)
    )
    run_featurize(config=isolated_config)

    result = run_analyze(config=isolated_config, input_path=sample_data_dir)
    assert result.vital_signs is not None
    # Scanning the same directory again => zero rows inserted (idempotent).
    assert result.scan_count == 0


def test_run_analyze_retrains_when_requested(
    populated_pipeline: CashPulseConfig,
) -> None:
    first = run_analyze(config=populated_pipeline)
    # First run trained (empty models dir); second run with retrain=True
    # should also train.
    assert first.train_result is not None
    second = run_analyze(config=populated_pipeline, retrain=True)
    assert second.train_result is not None
    # And a third without retrain should NOT trigger training.
    third = run_analyze(config=populated_pipeline)
    assert third.train_result is None


def test_run_report_terminal(
    populated_pipeline: CashPulseConfig,
) -> None:
    vs, path = run_report(
        config=populated_pipeline,
        input_path=None,
        output=None,
        report_format="terminal",
    )
    assert vs is not None
    assert path is None


def test_run_report_pdf(
    populated_pipeline: CashPulseConfig, tmp_path: Path
) -> None:
    output = tmp_path / "vitals.pdf"
    vs, path = run_report(
        config=populated_pipeline,
        input_path=None,
        output=output,
        report_format="pdf",
    )
    assert vs is not None
    assert path == output
    assert output.exists()


def test_run_report_pdf_requires_output(
    populated_pipeline: CashPulseConfig,
) -> None:
    with pytest.raises(CashPulseError, match="Output path is required"):
        run_report(
            config=populated_pipeline,
            input_path=None,
            output=None,
            report_format="pdf",
        )


def test_run_report_rejects_unknown_format(
    populated_pipeline: CashPulseConfig,
) -> None:
    with pytest.raises(CashPulseError, match="report_format must"):
        run_report(
            config=populated_pipeline,
            input_path=None,
            output=None,
            report_format="png",
        )
