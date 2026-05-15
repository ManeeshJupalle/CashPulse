"""Tests for the sentence-transformer Stage-2 embedder.

These tests use a stub :class:`StubModel` to avoid loading the real
~80 MB ``all-MiniLM-L6-v2`` checkpoint on every CI run. One slow integration
test (``test_real_model_classifies_known_merchant``) exercises the real
model end-to-end; mark it slow so it can be skipped with ``-m 'not slow'``.
"""

from __future__ import annotations

import numpy as np
import pytest

from cashpulse.categorize.embedder import (
    EmbeddingResult,
    TransactionEmbedder,
)
from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.taxonomy import CategoryLabel
from cashpulse.exceptions import ModelError

# ---------------------------------------------------------------------------
# Lightweight stub model (deterministic, no network)
# ---------------------------------------------------------------------------


class StubModel:
    """Tiny deterministic "embedding" function for fast unit tests.

    Each input string maps to a 16-D vector by hashing character n-grams.
    Identical strings produce identical vectors; similar strings overlap.
    """

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(
        self,
        texts: list[str],
        *,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for j, ch in enumerate(text):
                out[i, j % self.dim] += float(ord(ch))
        return out


@pytest.fixture
def stub_embedder() -> TransactionEmbedder:
    return TransactionEmbedder(
        normalizer=MerchantNormalizer(),
        model=StubModel(),  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Construction / lifecycle
# ---------------------------------------------------------------------------


def test_embedder_classify_before_fit_raises(
    stub_embedder: TransactionEmbedder,
) -> None:
    with pytest.raises(ModelError, match="centroids"):
        stub_embedder.classify("NETFLIX")


def test_embedder_fit_empty_raises(stub_embedder: TransactionEmbedder) -> None:
    from cashpulse.exceptions import CashPulseError

    with pytest.raises(CashPulseError):
        stub_embedder.fit_from_phrases({})


def test_embedder_fit_rejects_invalid_label(
    stub_embedder: TransactionEmbedder,
) -> None:
    from cashpulse.exceptions import CashPulseError

    bad = {CategoryLabel("Imaginary", "Stuff"): ["X"]}
    with pytest.raises(CashPulseError):
        stub_embedder.fit_from_phrases(bad)


# ---------------------------------------------------------------------------
# Fit and classify with the stub
# ---------------------------------------------------------------------------


def test_embedder_fit_from_phrases(stub_embedder: TransactionEmbedder) -> None:
    phrases = {
        CategoryLabel("Food", "Groceries"): ["WHOLE FOODS", "TRADER JOES"],
        CategoryLabel("Food", "Coffee Shops"): ["STARBUCKS"],
        CategoryLabel("Subscriptions & Recurring", "Streaming"): ["NETFLIX"],
    }
    stub_embedder.fit_from_phrases(phrases)
    assert stub_embedder.is_fit
    result = stub_embedder.classify("NETFLIX")
    assert isinstance(result, EmbeddingResult)
    # With deterministic stub, exact-match input should resolve to its own label.
    assert result.label == CategoryLabel("Subscriptions & Recurring", "Streaming")
    assert 0.0 <= result.confidence <= 1.0


def test_embedder_empty_description_uncategorised(
    stub_embedder: TransactionEmbedder,
) -> None:
    stub_embedder.fit_from_phrases(
        {CategoryLabel("Food", "Groceries"): ["WHOLE FOODS"]}
    )
    result = stub_embedder.classify("")
    assert result.label.subcategory == "Uncategorized"
    assert result.confidence == 0.0


def test_embedder_runner_up_is_distinct(
    stub_embedder: TransactionEmbedder,
) -> None:
    phrases = {
        CategoryLabel("Food", "Groceries"): ["WHOLE FOODS"],
        CategoryLabel("Food", "Coffee Shops"): ["STARBUCKS"],
        CategoryLabel("Travel", "Flights"): ["DELTA AIRLINES"],
    }
    stub_embedder.fit_from_phrases(phrases)
    result = stub_embedder.classify("WHOLE FOODS")
    assert result.runner_up_label is not None
    assert result.runner_up_label != result.label


def test_embedder_fit_from_merchant_db(
    stub_embedder: TransactionEmbedder,
) -> None:
    db = MerchantDatabase.load_default()
    stub_embedder.fit_from_merchant_db(db)
    assert stub_embedder.is_fit
    # Every category that has merchants gets a centroid.
    assert len(stub_embedder._centroids) > 0


# ---------------------------------------------------------------------------
# Real model integration (slow)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_embedder() -> TransactionEmbedder:
    """Build a real embedder with centroids from the curated DB. Slow."""
    pytest.importorskip("sentence_transformers")
    embedder = TransactionEmbedder(normalizer=MerchantNormalizer())
    embedder.fit_from_merchant_db(MerchantDatabase.load_default())
    return embedder


@pytest.mark.slow
def test_real_model_classifies_obvious_merchant(
    real_embedder: TransactionEmbedder,
) -> None:
    """End-to-end with the real all-MiniLM-L6-v2 model."""
    # A made-up grocery store the rule engine won't have.
    result = real_embedder.classify("FRESH HARVEST MARKET")
    assert result.label.category == "Food"
    # Confidence is on the relaxed scale [0, 1]; for a related-but-novel
    # merchant we should still be above the midpoint.
    assert result.confidence > 0.55


@pytest.mark.slow
def test_real_model_separates_food_from_travel(
    real_embedder: TransactionEmbedder,
) -> None:
    food = real_embedder.classify("BREWED COFFEE COMPANY")
    travel = real_embedder.classify("HORIZON AIR FLIGHT CHARTER")
    assert food.label.category == "Food"
    assert travel.label.category == "Travel"
