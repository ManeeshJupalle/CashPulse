"""Tests for the combined three-stage classifier."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from cashpulse.categorize.classifier import (
    ClassificationResult,
    ClassificationSource,
    TransactionClassifier,
)
from cashpulse.categorize.embedder import EmbeddingResult, TransactionEmbedder
from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.rule_engine import RuleEngine, RuleEngineResult
from cashpulse.categorize.taxonomy import UNCATEGORIZED, CategoryLabel
from tests.test_categorize.test_embedder import StubModel

# ---------------------------------------------------------------------------
# Stubs to control routing in isolation
# ---------------------------------------------------------------------------


@dataclass
class _StubCorrection:
    label: CategoryLabel


class _StubActiveLearner:
    def __init__(self, corrections: dict[str, CategoryLabel]) -> None:
        self.corrections = corrections

    def lookup(self, normalized: str) -> _StubCorrection | None:
        label = self.corrections.get(normalized)
        return _StubCorrection(label=label) if label is not None else None


class _StubRuleEngine:
    def __init__(self, result: RuleEngineResult | None) -> None:
        self.result = result
        self.calls: list[str] = []

    def classify(self, description: str) -> RuleEngineResult | None:
        self.calls.append(description)
        return self.result


class _StubEmbedder:
    def __init__(self, result: EmbeddingResult) -> None:
        self.result = result
        self.calls: list[str] = []

    def classify(self, description: str) -> EmbeddingResult:
        self.calls.append(description)
        return self.result


# ---------------------------------------------------------------------------
# Routing priority
# ---------------------------------------------------------------------------


@pytest.fixture
def normalizer() -> MerchantNormalizer:
    return MerchantNormalizer()


def _make_emb(label: CategoryLabel, conf: float) -> EmbeddingResult:
    return EmbeddingResult(
        label=label,
        confidence=conf,
        runner_up_label=None,
        runner_up_confidence=0.0,
    )


def test_user_correction_wins(normalizer: MerchantNormalizer) -> None:
    learner = _StubActiveLearner(
        {"NETFLIX": CategoryLabel("Subscriptions & Recurring", "Streaming")}
    )
    rule = _StubRuleEngine(
        RuleEngineResult(
            label=CategoryLabel("Shopping", "Electronics"),
            confidence=0.95,
            normalized_merchant="NETFLIX",
            matched_key="NETFLIX",
        )
    )
    emb = _StubEmbedder(_make_emb(CategoryLabel("Travel", "Flights"), 0.9))

    classifier = TransactionClassifier(
        rule_engine=rule,  # type: ignore[arg-type]
        embedder=emb,  # type: ignore[arg-type]
        active_learner=learner,  # type: ignore[arg-type]
        normalizer=normalizer,
    )
    result = classifier.classify("NETFLIX")
    assert result.source == ClassificationSource.USER_CORRECTION
    assert result.label.subcategory == "Streaming"
    assert result.confidence == 1.0
    # Other stages weren't even consulted.
    assert rule.calls == []
    assert emb.calls == []


def test_rule_engine_wins_when_confident(normalizer: MerchantNormalizer) -> None:
    rule = _StubRuleEngine(
        RuleEngineResult(
            label=CategoryLabel("Food", "Groceries"),
            confidence=0.92,
            normalized_merchant="WHOLE FOODS",
            matched_key="WHOLE FOODS",
        )
    )
    emb = _StubEmbedder(_make_emb(CategoryLabel("Travel", "Flights"), 0.6))

    classifier = TransactionClassifier(
        rule_engine=rule,  # type: ignore[arg-type]
        embedder=emb,  # type: ignore[arg-type]
        normalizer=normalizer,
    )
    result = classifier.classify("WHOLE FOODS")
    assert result.source == ClassificationSource.RULE
    assert result.label.subcategory == "Groceries"
    # Embedder was not consulted.
    assert emb.calls == []


def test_embedder_fallback_when_rule_misses(normalizer: MerchantNormalizer) -> None:
    rule = _StubRuleEngine(None)
    emb = _StubEmbedder(_make_emb(CategoryLabel("Food", "Coffee Shops"), 0.85))

    classifier = TransactionClassifier(
        rule_engine=rule,  # type: ignore[arg-type]
        embedder=emb,  # type: ignore[arg-type]
        normalizer=normalizer,
    )
    result = classifier.classify("OBSCURE INDIE COFFEE")
    assert result.source == ClassificationSource.EMBEDDING
    assert result.label.subcategory == "Coffee Shops"


def test_low_confidence_marks_needs_review(normalizer: MerchantNormalizer) -> None:
    rule = _StubRuleEngine(None)
    emb = _StubEmbedder(_make_emb(CategoryLabel("Miscellaneous", "Pet Expenses"), 0.55))

    classifier = TransactionClassifier(
        rule_engine=rule,  # type: ignore[arg-type]
        embedder=emb,  # type: ignore[arg-type]
        normalizer=normalizer,
    )
    result = classifier.classify("MYSTERY VENDOR")
    assert result.needs_review is True
    # Even when flagged, the best guess is still returned.
    assert result.label.subcategory == "Pet Expenses"
    assert result.source == ClassificationSource.EMBEDDING


def test_empty_description_returns_uncategorised(
    normalizer: MerchantNormalizer,
) -> None:
    rule = _StubRuleEngine(None)
    emb = _StubEmbedder(_make_emb(UNCATEGORIZED, 0.0))
    classifier = TransactionClassifier(
        rule_engine=rule,  # type: ignore[arg-type]
        embedder=emb,  # type: ignore[arg-type]
        normalizer=normalizer,
    )
    result = classifier.classify("")
    assert result.label.subcategory == "Uncategorized"
    assert result.source == ClassificationSource.FALLBACK
    assert result.needs_review is True
    # No stage consulted for empties.
    assert rule.calls == []
    assert emb.calls == []


def test_classify_many_returns_list_per_input(normalizer: MerchantNormalizer) -> None:
    rule = _StubRuleEngine(
        RuleEngineResult(
            label=CategoryLabel("Food", "Groceries"),
            confidence=0.95,
            normalized_merchant="WHOLE FOODS",
            matched_key="WHOLE FOODS",
        )
    )
    emb = _StubEmbedder(_make_emb(CategoryLabel("Food", "Groceries"), 0.5))
    classifier = TransactionClassifier(
        rule_engine=rule,  # type: ignore[arg-type]
        embedder=emb,  # type: ignore[arg-type]
        normalizer=normalizer,
    )
    results = classifier.classify_many(["WHOLE FOODS", "TRADER JOES"])
    assert len(results) == 2
    assert all(isinstance(r, ClassificationResult) for r in results)


def test_invalid_threshold() -> None:
    rule = _StubRuleEngine(None)
    emb = _StubEmbedder(_make_emb(UNCATEGORIZED, 0.0))
    with pytest.raises(ValueError):
        TransactionClassifier(
            rule_engine=rule,  # type: ignore[arg-type]
            embedder=emb,  # type: ignore[arg-type]
            confidence_threshold=1.5,
        )


# ---------------------------------------------------------------------------
# Integration with real components (rule engine + stub embedder)
# ---------------------------------------------------------------------------


def test_real_pipeline_with_stub_embedder() -> None:
    """Rule engine wired to real DB + stub embedder still works end-to-end."""
    db = MerchantDatabase.load_default()
    normalizer = MerchantNormalizer()
    rule = RuleEngine(normalizer=normalizer, merchant_db=db)
    embedder = TransactionEmbedder(normalizer=normalizer, model=StubModel())  # type: ignore[arg-type]
    embedder.fit_from_merchant_db(db)
    classifier = TransactionClassifier(
        rule_engine=rule,
        embedder=embedder,
        normalizer=normalizer,
    )
    result = classifier.classify("NETFLIX.COM 866-579-7172 CA")
    assert result.source == ClassificationSource.RULE
    assert result.label.category == "Subscriptions & Recurring"
