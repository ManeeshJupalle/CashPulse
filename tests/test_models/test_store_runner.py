"""Tests for the model store and end-to-end train/predict runners."""

from __future__ import annotations

from pathlib import Path

import pytest

from cashpulse.categorize.runner import run_categorize
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.runner import run_featurize
from cashpulse.ingest.scan import run_scan
from cashpulse.models.anomaly.lifestyle_inflation import LifestyleInflationDetector
from cashpulse.models.anomaly.subscription_creep import SubscriptionCreepDetector
from cashpulse.models.runner import run_predict, run_train
from cashpulse.models.store import ModelStore
from tests.helpers import build_stub_classifier as _build_stub_classifier

# ---------------------------------------------------------------------------
# Model store
# ---------------------------------------------------------------------------


def test_model_store_round_trip(tmp_path: Path) -> None:
    store = ModelStore(tmp_path / "models")
    assert not store.exists(SubscriptionCreepDetector)
    detector = SubscriptionCreepDetector(price_change_threshold=0.75)
    store.save(detector)
    assert store.exists(SubscriptionCreepDetector)
    loaded = store.load(SubscriptionCreepDetector)
    assert loaded.price_change_threshold == pytest.approx(0.75)


def test_model_store_path_for(tmp_path: Path) -> None:
    store = ModelStore(tmp_path / "models")
    p = store.path_for("test-model")
    assert p == tmp_path / "models" / "test-model"


# ---------------------------------------------------------------------------
# Train pipeline
# ---------------------------------------------------------------------------


@pytest.fixture
def populated_db(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> CashPulseConfig:
    """Sample data fully scanned, categorised, and featurised."""
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    run_categorize(config=isolated_config, classifier=classifier)
    run_featurize(config=isolated_config)
    return isolated_config


def test_run_train_trains_rule_based_detectors(
    populated_db: CashPulseConfig,
) -> None:
    """Rule-based detectors must train regardless of history depth."""
    result = run_train(config=populated_db)
    # Sample data is only ~60 days, so heavy ML models will be skipped,
    # but the rule-based detectors always succeed.
    assert SubscriptionCreepDetector.name in result.trained
    assert LifestyleInflationDetector.name in result.trained
    assert result.model_dir is not None
    assert (result.model_dir / SubscriptionCreepDetector.name / "meta.json").exists()


def test_run_train_reports_history_days(populated_db: CashPulseConfig) -> None:
    result = run_train(config=populated_db)
    assert result.history_days > 30


def test_run_train_skips_when_no_data(
    isolated_config: CashPulseConfig,
) -> None:
    with pytest.raises(CashPulseError, match="No categorised transactions"):
        run_train(config=isolated_config)


# ---------------------------------------------------------------------------
# Predict pipeline
# ---------------------------------------------------------------------------


def test_run_predict_after_train(populated_db: CashPulseConfig) -> None:
    run_train(config=populated_db)
    result = run_predict(config=populated_db)
    assert result.as_of is not None
    # Rule-based detectors always produce a (possibly empty) alert list.
    assert isinstance(result.subscription_alerts, list)
    assert isinstance(result.lifestyle_alerts, list)
    # Cash-flow anomaly detector requires >= 30 days of history; our sample
    # has ~60 days so it should be trained and produce some output.
    assert isinstance(result.cashflow_anomalies, list)


def test_run_predict_without_training_skips_models(
    populated_db: CashPulseConfig,
) -> None:
    """Predict before training → all model slots are listed as skipped."""
    result = run_predict(config=populated_db)
    skipped_names = {name for name, _ in result.skipped}
    # The rule-based detectors weren't saved, so they're skipped too.
    assert SubscriptionCreepDetector.name in skipped_names
    assert LifestyleInflationDetector.name in skipped_names


def test_run_predict_without_data(
    isolated_config: CashPulseConfig,
) -> None:
    with pytest.raises(CashPulseError, match="No categorised transactions"):
        run_predict(config=isolated_config)


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------


def test_cli_train_command(populated_db: CashPulseConfig, tmp_path: Path) -> None:
    """Click ``train`` command runs end-to-end against the populated DB."""
    import subprocess
    import sys

    config_yaml = tmp_path / "cashpulse.yaml"
    config_yaml.write_text(
        f'data_dir: "{populated_db.data_dir.as_posix()}"\n', encoding="utf-8"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "train",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "train summary" in proc.stdout.lower()


def test_cli_predict_command(populated_db: CashPulseConfig, tmp_path: Path) -> None:
    """Click ``predict`` command runs after training."""
    import subprocess
    import sys

    # Train first via the Python API to keep this test fast.
    run_train(config=populated_db)

    config_yaml = tmp_path / "cashpulse.yaml"
    config_yaml.write_text(
        f'data_dir: "{populated_db.data_dir.as_posix()}"\n', encoding="utf-8"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "predict",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "predict summary" in proc.stdout.lower()
