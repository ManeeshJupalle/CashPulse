"""Tests for the Stage-1 deterministic rule engine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.rule_engine import RuleEngine
from cashpulse.config import CashPulseConfig
from cashpulse.ingest.scan import parse_file


@pytest.fixture
def engine() -> RuleEngine:
    return RuleEngine(
        normalizer=MerchantNormalizer(),
        merchant_db=MerchantDatabase.load_default(),
    )


# ---------------------------------------------------------------------------
# Basic API
# ---------------------------------------------------------------------------


def test_engine_classifies_known_merchant(engine: RuleEngine) -> None:
    result = engine.classify("NETFLIX.COM 866-579-7172 CA")
    assert result is not None
    assert result.label.category == "Subscriptions & Recurring"
    assert result.label.subcategory == "Streaming"
    assert result.confidence >= 0.85


def test_engine_handles_card_descriptor_noise(engine: RuleEngine) -> None:
    """Real card descriptors should still match after normalisation."""
    result = engine.classify(
        "CHECKCARD 0301 WALMART SUPERCENTER #1342 AUSTIN TX"
    )
    assert result is not None
    assert result.label.category in {"Food", "Shopping"}  # Walmart spans both


def test_engine_returns_none_for_unknown(engine: RuleEngine) -> None:
    """A merchant we've never seen should fall through to Stage 2."""
    assert engine.classify("ZZZQQQXBLORP UNIVERSE EMPORIUM") is None
    assert engine.classify("XYRZWQ QUUX VENDOR") is None


def test_engine_returns_none_for_empty(engine: RuleEngine) -> None:
    assert engine.classify("") is None
    assert engine.classify("   ") is None


def test_engine_threshold_enforced() -> None:
    """Tight threshold should reject borderline fuzzy matches."""
    strict = RuleEngine(
        normalizer=MerchantNormalizer(),
        merchant_db=MerchantDatabase.load_default(),
        min_score=99.0,
    )
    # Whole-foods misspelling: under tight threshold the lookup should miss.
    result = strict.classify("WHOL FOOOS MKT")
    assert result is None


def test_engine_records_normalised_merchant(engine: RuleEngine) -> None:
    result = engine.classify("WHOLEFDS MKT #10312 AUSTIN TX")
    assert result is not None
    assert "WHOLEFDS" in result.normalized_merchant
    assert "AUSTIN" not in result.normalized_merchant
    assert "10312" not in result.normalized_merchant


def test_engine_rejects_bad_threshold() -> None:
    normalizer = MerchantNormalizer()
    db = MerchantDatabase.load_default()
    with pytest.raises(ValueError):
        RuleEngine(normalizer, db, min_score=-1)
    with pytest.raises(ValueError):
        RuleEngine(normalizer, db, min_score=200)


# ---------------------------------------------------------------------------
# Coverage on real sample data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "chase_checking.csv",
        "chase_credit.csv",
        "bofa_checking.csv",
        "capital_one.csv",
    ],
)
def test_engine_covers_majority_of_sample_data(
    sample_data_dir: Path,
    isolated_config: CashPulseConfig,
    engine: RuleEngine,
    filename: str,
) -> None:
    """Stage 1 alone should classify most rows in each sample CSV."""
    df = parse_file(sample_data_dir / filename, isolated_config)
    classified = 0
    for desc in df["description"]:
        if engine.classify(desc) is not None:
            classified += 1
    rate = classified / len(df)
    assert rate >= 0.55, (
        f"Stage 1 hit rate {rate:.0%} on {filename} is below 55% baseline"
    )


def test_engine_returns_taxonomy_valid_labels(
    sample_data_dir: Path,
    isolated_config: CashPulseConfig,
    engine: RuleEngine,
) -> None:
    """Every label the engine emits must belong to the taxonomy."""
    from cashpulse.categorize.taxonomy import is_valid_category

    df: pd.DataFrame = parse_file(
        sample_data_dir / "chase_checking.csv", isolated_config
    )
    for desc in df["description"]:
        result = engine.classify(desc)
        if result is not None:
            assert is_valid_category(result.label)
