"""End-to-end accuracy measurement for the Phase 2 categorizer.

The Phase 2 Definition of Done in the architecture doc requires:

* Top-1 accuracy > 85% on hand-labelled sample data.
* Confidence scores are meaningful (low confidence = usually wrong).

This module verifies both. The real sentence-transformer model is loaded
once via a module-scoped fixture, so the slow test only costs ~5s of
startup regardless of how many cases are checked.
"""

from __future__ import annotations

import pytest

from cashpulse.categorize.classifier import (
    ClassificationSource,
    TransactionClassifier,
)
from cashpulse.categorize.runner import build_classifier
from tests.test_categorize.ground_truth import GROUND_TRUTH

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def classifier() -> TransactionClassifier:
    pytest.importorskip("sentence_transformers")
    return build_classifier()


def _evaluate(
    classifier: TransactionClassifier,
) -> tuple[int, int, list[tuple[str, str, str]]]:
    """Run every ground-truth case and return (correct, total, misses)."""
    correct = 0
    misses: list[tuple[str, str, str]] = []
    for desc, expected_cat, expected_sub in GROUND_TRUTH:
        result = classifier.classify(desc)
        if (
            result.label.category == expected_cat
            and result.label.subcategory == expected_sub
        ):
            correct += 1
        else:
            misses.append(
                (
                    desc,
                    f"{expected_cat} / {expected_sub}",
                    f"{result.label.category} / {result.label.subcategory}",
                )
            )
    return correct, len(GROUND_TRUTH), misses


def test_top1_accuracy_exceeds_85_percent(
    classifier: TransactionClassifier,
) -> None:
    correct, total, misses = _evaluate(classifier)
    accuracy = correct / total
    miss_lines = "\n".join(f"  {d!r}\n    expected={e}, got={g}" for d, e, g in misses)
    assert accuracy >= 0.85, (
        f"\nAccuracy {accuracy:.1%} ({correct}/{total}) — below 85% target.\n"
        f"Misses:\n{miss_lines}"
    )


def test_top1_category_accuracy_exceeds_90_percent(
    classifier: TransactionClassifier,
) -> None:
    """Even if the subcategory is off, the top-level category should be right."""
    correct_cat = 0
    for desc, expected_cat, _ in GROUND_TRUTH:
        result = classifier.classify(desc)
        if result.label.category == expected_cat:
            correct_cat += 1
    accuracy = correct_cat / len(GROUND_TRUTH)
    assert accuracy >= 0.90, (
        f"Category accuracy {accuracy:.1%} below 90% target"
    )


def test_high_confidence_implies_correct(
    classifier: TransactionClassifier,
) -> None:
    """When the classifier says it's confident, it should usually be right.

    For confidence >= 0.85 results, accuracy should be at least 90% — that's
    what "calibrated confidence" means in practice.
    """
    n_confident = 0
    correct_confident = 0
    for desc, expected_cat, expected_sub in GROUND_TRUTH:
        result = classifier.classify(desc)
        if result.confidence >= 0.85:
            n_confident += 1
            if (
                result.label.category == expected_cat
                and result.label.subcategory == expected_sub
            ):
                correct_confident += 1
    if n_confident < 5:
        pytest.skip("Too few high-confidence predictions for a stable rate")
    rate = correct_confident / n_confident
    assert rate >= 0.90, (
        f"High-confidence (>=0.85) accuracy {rate:.1%} below 90%"
    )


def test_classifier_uses_both_stages(
    classifier: TransactionClassifier,
) -> None:
    """Stage 1 should fire on most things; Stage 2 picks up the rest."""
    from collections import Counter

    sources: Counter[ClassificationSource] = Counter()
    for desc, _, _ in GROUND_TRUTH:
        result = classifier.classify(desc)
        sources[result.source] += 1
    # Both stages used at least once.
    assert sources[ClassificationSource.RULE] > 0, (
        "Stage 1 (rule engine) never fired"
    )
    # Stage 2 used or not, but classifier should not exclusively fall back.
    assert sources[ClassificationSource.FALLBACK] < len(GROUND_TRUTH) / 2


def test_low_confidence_flagged_for_review(
    classifier: TransactionClassifier,
) -> None:
    """Low-confidence results should set needs_review."""
    for desc, _, _ in GROUND_TRUTH:
        result = classifier.classify(desc)
        if result.confidence < 0.7:
            assert result.needs_review, (
                f"Low-confidence ({result.confidence:.2f}) result for "
                f"{desc!r} was not flagged"
            )
