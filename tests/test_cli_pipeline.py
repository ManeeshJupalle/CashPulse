"""End-to-end Click CLI smoke tests for ``analyze`` and ``report``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from cashpulse.categorize.runner import run_categorize
from cashpulse.config import CashPulseConfig
from cashpulse.features.runner import run_featurize
from cashpulse.ingest.scan import run_scan
from tests.helpers import build_stub_classifier as _build_stub_classifier


def _write_config_yaml(cfg: CashPulseConfig, tmp_path: Path) -> Path:
    yaml_path = tmp_path / "cashpulse.yaml"
    yaml_path.write_text(
        f'data_dir: "{cfg.data_dir.as_posix()}"\n', encoding="utf-8"
    )
    return yaml_path


def _populate(cfg: CashPulseConfig, sample_data_dir: Path) -> None:
    run_scan(input_path=sample_data_dir, config=cfg)
    db_path = cfg.database_path
    assert db_path is not None
    run_categorize(config=cfg, classifier=_build_stub_classifier(db_path))
    run_featurize(config=cfg)


def test_cli_analyze_runs_pipeline(
    sample_data_dir: Path,
    isolated_config: CashPulseConfig,
    tmp_path: Path,
) -> None:
    _populate(isolated_config, sample_data_dir)
    config_yaml = _write_config_yaml(isolated_config, tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "analyze",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "Vital Signs" in proc.stdout or "vital signs" in proc.stdout.lower()


def test_cli_report_terminal(
    sample_data_dir: Path,
    isolated_config: CashPulseConfig,
    tmp_path: Path,
) -> None:
    _populate(isolated_config, sample_data_dir)
    config_yaml = _write_config_yaml(isolated_config, tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "report",
            "--format",
            "terminal",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_report_pdf(
    sample_data_dir: Path,
    isolated_config: CashPulseConfig,
    tmp_path: Path,
) -> None:
    _populate(isolated_config, sample_data_dir)
    config_yaml = _write_config_yaml(isolated_config, tmp_path)
    out_pdf = tmp_path / "vitals.pdf"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "report",
            "--format",
            "pdf",
            "--output",
            str(out_pdf),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert out_pdf.exists()
    with open(out_pdf, "rb") as fh:
        assert fh.read(4) == b"%PDF"
