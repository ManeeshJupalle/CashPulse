"""End-to-end categorize-pipeline tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from cashpulse.categorize.classifier import (
    ClassificationResult,
    ClassificationSource,
    TransactionClassifier,
)
from cashpulse.categorize.embedder import TransactionEmbedder
from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.rule_engine import RuleEngine
from cashpulse.categorize.runner import build_classifier, run_categorize
from cashpulse.categorize.store import CategorizationStore
from cashpulse.categorize.taxonomy import UNCATEGORIZED, CategoryLabel
from cashpulse.cli import main
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.ingest.scan import run_scan
from tests.test_categorize.test_embedder import StubModel


def _build_stub_classifier(db_path: Path) -> TransactionClassifier:
    """Build a real classifier wired to the stub embedding model (fast)."""
    normalizer = MerchantNormalizer()
    merchant_db = MerchantDatabase.load_default()
    rule_engine = RuleEngine(normalizer=normalizer, merchant_db=merchant_db)
    embedder = TransactionEmbedder(normalizer=normalizer, model=StubModel())  # type: ignore[arg-type]
    embedder.fit_from_merchant_db(merchant_db)
    from cashpulse.categorize.active_learner import ActiveLearner

    return TransactionClassifier(
        rule_engine=rule_engine,
        embedder=embedder,
        active_learner=ActiveLearner(db_path),
        normalizer=normalizer,
    )


# ---------------------------------------------------------------------------
# run_categorize
# ---------------------------------------------------------------------------


def test_run_categorize_against_sample_data(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    """Full path: scan -> categorize -> persisted labels."""
    run_scan(input_path=sample_data_dir, config=isolated_config)

    db_path = isolated_config.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)

    result = run_categorize(config=isolated_config, classifier=classifier)
    assert result.total > 200
    assert result.classified == result.total
    # Most transactions should get a real label, not Uncategorized.
    uncategorized = result.category_counts.get(
        (UNCATEGORIZED.category, UNCATEGORIZED.subcategory), 0
    )
    assert uncategorized < result.total * 0.5
    # Stage 1 (rule engine) should classify the bulk of recurring merchants.
    assert (
        result.source_breakdown.get(ClassificationSource.RULE, 0)
        > result.total * 0.4
    )


def test_run_categorize_persists_to_store(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    run_categorize(config=isolated_config, classifier=classifier)

    store = CategorizationStore(db_path)
    df = store.fetch_categorized()
    # Every transaction has a category now.
    assert df["category"].notna().all()
    # Schema correctness — distinct categories present.
    assert df["category"].nunique() >= 3


def test_run_categorize_idempotent(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    first = run_categorize(config=isolated_config, classifier=classifier)
    second = run_categorize(config=isolated_config, classifier=classifier)
    assert first.total == second.total
    assert first.classified == second.classified
    store = CategorizationStore(db_path)
    assert store.count_categorized() == first.total


def test_run_categorize_requires_scanned_data(
    isolated_config: CashPulseConfig,
) -> None:
    db_path = isolated_config.database_path
    assert db_path is not None
    classifier = _build_stub_classifier(db_path)
    with pytest.raises(CashPulseError, match="No transactions"):
        run_categorize(config=isolated_config, classifier=classifier)


def test_run_categorize_uses_user_corrections(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    """A persisted correction should drive future classifications."""
    from cashpulse.categorize.active_learner import ActiveLearner

    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None

    # Record a clearly wrong correction for NETFLIX, then run categorize.
    learner = ActiveLearner(db_path)
    weird_label = CategoryLabel("Miscellaneous", "Pet Expenses")
    learner.record("NETFLIX.COM", weird_label)

    classifier = _build_stub_classifier(db_path)
    run_categorize(config=isolated_config, classifier=classifier)

    store = CategorizationStore(db_path)
    df = store.fetch_categorized()
    netflix_rows = df[df["description"].str.contains("NETFLIX", case=False)]
    # Descriptions that normalise to exactly "NETFLIX.COM" should pick up the
    # correction. (BoA echoes the merchant URL twice so its rows normalise
    # to "NETFLIX.COM NETFLIX.COM" — those legitimately won't match.)
    corrected = netflix_rows[netflix_rows["classifier_source"] == "user_correction"]
    assert len(corrected) > 0, "User correction never fired"
    assert (corrected["category"] == "Miscellaneous").all()
    assert (corrected["subcategory"] == "Pet Expenses").all()


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_cli_categorize_runs_against_sample(
    sample_data_dir: Path, tmp_path: Path
) -> None:
    config_yaml = tmp_path / "cashpulse.yaml"
    config_yaml.write_text(
        f'data_dir: "{(tmp_path / "home").as_posix()}"\n', encoding="utf-8"
    )
    runner = CliRunner()

    # Scan first
    scan_result = runner.invoke(
        main,
        ["--config", str(config_yaml), "scan", "--input", str(sample_data_dir)],
        catch_exceptions=False,
    )
    assert scan_result.exit_code == 0, scan_result.output

    # Then categorize (loads the real model — slow)
    cat_result = runner.invoke(
        main,
        ["--config", str(config_yaml), "categorize"],
        catch_exceptions=False,
    )
    assert cat_result.exit_code == 0, cat_result.output
    assert (
        "Classified" in cat_result.output
        or "categorize summary" in cat_result.output.lower()
    )


@pytest.mark.slow
def test_cli_categorize_subprocess_end_to_end(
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
    # Categorize
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "categorize",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# build_classifier (slow because it loads the real model)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_build_classifier_with_real_model(tmp_path: Path) -> None:
    pytest.importorskip("sentence_transformers")
    classifier = build_classifier(db_path=tmp_path / "cashpulse.db")
    result = classifier.classify("NETFLIX.COM")
    assert isinstance(result, ClassificationResult)
    assert isinstance(result.source, ClassificationSource)
    assert result.label.category == "Subscriptions & Recurring"
