"""Tests for the dashboard state-loading helpers."""

from __future__ import annotations

from pathlib import Path

from cashpulse.categorize.runner import run_categorize
from cashpulse.config import CashPulseConfig
from cashpulse.dashboard import app_entrypoint
from cashpulse.dashboard.state import (
    DashboardData,
    load_dashboard_data,
    parse_cli_args,
)
from cashpulse.features.runner import run_featurize
from cashpulse.ingest.scan import run_scan
from cashpulse.models.runner import run_train
from tests.helpers import build_stub_classifier as _build_stub_classifier


def test_app_entrypoint_points_to_app_py() -> None:
    p = Path(app_entrypoint())
    assert p.is_file()
    assert p.name == "app.py"


def test_parse_cli_args_default() -> None:
    config = parse_cli_args(argv=[])
    assert isinstance(config, CashPulseConfig)
    # Default data dir is ~/.cashpulse
    assert "cashpulse" in str(config.data_dir).lower()


def test_parse_cli_args_with_data_dir(tmp_path: Path) -> None:
    config = parse_cli_args(argv=["--data-dir", str(tmp_path)])
    assert config.data_dir == tmp_path


def test_load_dashboard_data_no_database(tmp_path: Path) -> None:
    cfg = CashPulseConfig(data_dir=tmp_path / "empty")
    data = load_dashboard_data(cfg)
    assert isinstance(data, DashboardData)
    assert data.transactions.empty
    assert data.daily.empty
    assert data.predict_result is None
    assert data.vital_signs is None


def test_load_dashboard_data_after_train(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    run_categorize(
        config=isolated_config, classifier=_build_stub_classifier(db_path)
    )
    run_featurize(config=isolated_config)
    run_train(config=isolated_config)

    data = load_dashboard_data(isolated_config)
    assert not data.transactions.empty
    assert not data.daily.empty
    assert data.predict_result is not None
    assert data.vital_signs is not None
