"""End-to-end featurize pipeline tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from cashpulse.categorize.runner import run_categorize
from cashpulse.cli import main
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.feature_store import FeatureStore
from cashpulse.features.runner import run_featurize
from cashpulse.ingest.scan import run_scan
from tests.helpers import build_stub_classifier as _build_stub_classifier


@pytest.fixture
def populated_db(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> CashPulseConfig:
    """A fresh DB containing scanned + categorised sample data."""
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    run_categorize(config=isolated_config, classifier=classifier)
    return isolated_config


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def test_run_featurize_produces_every_feature_table(
    populated_db: CashPulseConfig,
) -> None:
    result = run_featurize(config=populated_db)
    assert result.total_transactions > 200
    assert result.transaction_features_written == result.total_transactions
    assert result.daily_features_written > 0
    # Each sample account has clearly biweekly / monthly payroll history,
    # even with one missed period the detector handles the multi-of-period
    # case.
    pay_with_pattern = [
        p for p in result.payday_patterns if p.confidence > 0.5
    ]
    assert len(pay_with_pattern) >= 1
    # Recurring detection may be empty on this 2-month sample (each merchant
    # appears at most twice per account, below the architecture-spec
    # minimum of 3 occurrences). What we *do* require is that the pipeline
    # ran without error and produced a (possibly empty) list.
    assert isinstance(result.recurring_charges, list)


def test_run_featurize_persists_to_feature_store(
    populated_db: CashPulseConfig,
) -> None:
    run_featurize(config=populated_db)
    db_path = populated_db.database_path
    assert db_path is not None
    store = FeatureStore(db_path)
    assert store.count_transaction_features() > 200
    daily = store.fetch_daily_features()
    assert not daily.empty
    # Recurring charges table is reachable even when empty.
    assert isinstance(store.fetch_recurring_charges(), list)
    # And payday patterns persist.
    patterns = store.fetch_payday_patterns()
    assert any(p.confidence > 0.5 for p in patterns)


def test_run_featurize_idempotent(populated_db: CashPulseConfig) -> None:
    first = run_featurize(config=populated_db)
    second = run_featurize(config=populated_db)
    assert first.total_transactions == second.total_transactions
    assert first.transaction_features_written == second.transaction_features_written


def test_run_featurize_requires_transactions(
    isolated_config: CashPulseConfig,
) -> None:
    with pytest.raises(CashPulseError, match="No transactions"):
        run_featurize(config=isolated_config)


def test_run_featurize_detects_subscriptions_with_longer_history(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    """With ≥ 3 occurrences per merchant, common subscriptions are detected.

    The bundled sample data only spans two months (max 2 occurrences per
    merchant per account), so we synthesise an extra row per account to
    push past the minimum-occurrences floor and verify the pipeline picks
    them up.
    """
    from datetime import date, timedelta

    import pandas as pd

    from cashpulse.db.store import TransactionStore

    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None

    # Top up Netflix history so it has 3+ same-account occurrences.
    extra_rows = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(date(2026, 5, 3)),
                "description": "NETFLIX.COM 866-579-7172 CA",
                "amount": -15.49,
                "balance": float("nan"),
                "account_id": "chase-checking",
                "source_file": "synth.csv",
                "raw_category": None,
            },
            {
                "date": pd.Timestamp(date(2026, 5, 3)) + timedelta(days=30),
                "description": "NETFLIX.COM 866-579-7172 CA",
                "amount": -15.49,
                "balance": float("nan"),
                "account_id": "chase-checking",
                "source_file": "synth.csv",
                "raw_category": None,
            },
        ]
    )
    TransactionStore(db_path).insert_transactions(extra_rows)
    # Categorize fresh transactions so the runner sees the joined view.
    classifier = _build_stub_classifier(db_path)
    run_categorize(config=isolated_config, classifier=classifier)

    result = run_featurize(config=isolated_config)
    merchants = {c.merchant.upper() for c in result.recurring_charges}
    assert any("NETFLIX" in m for m in merchants), (
        f"Expected NETFLIX in {merchants}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_featurize_runs_against_sample(
    sample_data_dir: Path, tmp_path: Path
) -> None:
    config_yaml = tmp_path / "cashpulse.yaml"
    config_yaml.write_text(
        f'data_dir: "{(tmp_path / "home").as_posix()}"\n', encoding="utf-8"
    )
    runner = CliRunner()

    scan_result = runner.invoke(
        main,
        ["--config", str(config_yaml), "scan", "--input", str(sample_data_dir)],
        catch_exceptions=False,
    )
    assert scan_result.exit_code == 0, scan_result.output

    # Stub-classifier categorize: scan + featurize are CLI-only; categorize
    # via CLI would load the real ML model. Build classifier in-process
    # instead via the library API so this test stays fast.
    cfg = CashPulseConfig(data_dir=tmp_path / "home")
    db_path = cfg.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    run_categorize(config=cfg, classifier=classifier)

    feat_result = runner.invoke(
        main,
        ["--config", str(config_yaml), "featurize"],
        catch_exceptions=False,
    )
    assert feat_result.exit_code == 0, feat_result.output
    assert "featurize summary" in feat_result.output.lower()


def test_cli_featurize_subprocess(
    sample_data_dir: Path, tmp_path: Path
) -> None:
    config_yaml = tmp_path / "cashpulse.yaml"
    config_yaml.write_text(
        f'data_dir: "{(tmp_path / "home").as_posix()}"\n', encoding="utf-8"
    )
    # Scan
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "scan",
            "--input",
            str(sample_data_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    # Categorize via library (faster than CLI which loads ML model).
    cfg = CashPulseConfig(data_dir=tmp_path / "home")
    db_path = cfg.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    run_categorize(config=cfg, classifier=classifier)
    # Featurize via CLI
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "featurize",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
