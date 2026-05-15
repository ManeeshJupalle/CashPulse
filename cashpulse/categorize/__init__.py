"""Transaction categorization layer.

Public surface:

* :class:`MerchantNormalizer` — clean raw bank descriptions into canonical
  merchant strings ready for lookup.
* :class:`MerchantDatabase` — load and query the curated
  merchant-to-category dictionary.
* :class:`RuleEngine` — Stage 1: deterministic merchant matching.
* :class:`TransactionEmbedder` — Stage 2: sentence-transformer
  classification by category centroids.
* :class:`TransactionClassifier` — Stage 1 + 2 + active-learning orchestration.
* :class:`ActiveLearner` — Stage 3: persisted user corrections that bias
  future classifications.
* :class:`CategorizationStore` — SQLite persistence for classifier output.
* :func:`run_categorize` — the end-to-end pipeline used by the CLI.
"""

from __future__ import annotations

from cashpulse.categorize.active_learner import ActiveLearner, Correction
from cashpulse.categorize.classifier import (
    ClassificationResult,
    ClassificationSource,
    TransactionClassifier,
)
from cashpulse.categorize.embedder import EmbeddingResult, TransactionEmbedder
from cashpulse.categorize.merchant_db import (
    MerchantDatabase,
    MerchantEntry,
    MerchantMatch,
)
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.rule_engine import RuleEngine, RuleEngineResult
from cashpulse.categorize.runner import (
    CategorizeResult,
    build_classifier,
    run_categorize,
)
from cashpulse.categorize.store import CategorizationStore
from cashpulse.categorize.taxonomy import (
    CATEGORIES,
    UNCATEGORIZED,
    CategoryLabel,
    is_valid_category,
    iter_labels,
)

__all__ = [
    "CATEGORIES",
    "UNCATEGORIZED",
    "ActiveLearner",
    "CategorizationStore",
    "CategorizeResult",
    "CategoryLabel",
    "ClassificationResult",
    "ClassificationSource",
    "Correction",
    "EmbeddingResult",
    "MerchantDatabase",
    "MerchantEntry",
    "MerchantMatch",
    "MerchantNormalizer",
    "RuleEngine",
    "RuleEngineResult",
    "TransactionClassifier",
    "TransactionEmbedder",
    "build_classifier",
    "is_valid_category",
    "iter_labels",
    "run_categorize",
]
