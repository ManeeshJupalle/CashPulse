"""Combined three-stage transaction classifier.

Routes each description through, in priority order:

1. The active learner — if the user has already corrected this merchant,
   that correction wins, with confidence 1.0.
2. The deterministic rule engine — fast curated-DB fuzzy lookup.
3. The sentence-transformer embedder — nearest-category-centroid fallback.

If neither ML stage exceeds :attr:`confidence_threshold` (default 0.7), the
result is still returned but marked ``needs_review`` so the caller can
surface it to the user. The active learner uses these surfaced cases as
training signal in Phase 3.

Note: the active learner is *optional*. Callers can wire just the rule
engine + embedder and the classifier still works.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from cashpulse.categorize.embedder import TransactionEmbedder
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.rule_engine import RuleEngine
from cashpulse.categorize.taxonomy import UNCATEGORIZED, CategoryLabel

if TYPE_CHECKING:
    from cashpulse.categorize.active_learner import ActiveLearner

logger = logging.getLogger(__name__)


DEFAULT_CONFIDENCE_THRESHOLD: float = 0.7


class ClassificationSource(StrEnum):
    """Where the final :class:`ClassificationResult` came from."""

    USER_CORRECTION = "user_correction"
    RULE = "rule"
    EMBEDDING = "embedding"
    FALLBACK = "fallback"


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """End-to-end classification of a single transaction description.

    Attributes:
        label: The taxonomy label that won.
        confidence: Source-specific confidence in ``[0, 1]``. Comparable
            across sources but interpretation differs (fuzzy similarity for
            rule, cosine similarity for embedder, 1.0 for user correction).
        source: Which stage produced the result.
        normalized_merchant: The cleaned merchant string used for lookup.
            Always present, even when the input was empty.
        runner_up_label: For embedding-based results, the second-best
            label. ``None`` otherwise.
        needs_review: True when confidence fell below the threshold. The
            active learner surfaces these to the user.
    """

    label: CategoryLabel
    confidence: float
    source: ClassificationSource
    normalized_merchant: str
    runner_up_label: CategoryLabel | None = None
    needs_review: bool = False


class TransactionClassifier:
    """Three-stage classifier: corrections → rules → embeddings → fallback.

    Args:
        rule_engine: Stage-1 rule engine.
        embedder: Stage-2 sentence-transformer embedder (must be fitted).
        active_learner: Optional Stage-3 learner. When present, its
            corrections take priority over the other stages.
        confidence_threshold: Below this, results are flagged
            ``needs_review`` so the user can fix them. Defaults to
            ``DEFAULT_CONFIDENCE_THRESHOLD`` (0.7), matching the
            architecture spec.
        normalizer: Optional normaliser instance. Defaults to a fresh one,
            but tests / callers can inject their own.
    """

    def __init__(
        self,
        *,
        rule_engine: RuleEngine,
        embedder: TransactionEmbedder,
        active_learner: ActiveLearner | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        normalizer: MerchantNormalizer | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            msg = f"confidence_threshold must be in [0, 1], got {confidence_threshold}"
            raise ValueError(msg)
        self.rule_engine = rule_engine
        self.embedder = embedder
        self.active_learner = active_learner
        self.confidence_threshold = confidence_threshold
        self.normalizer = normalizer or MerchantNormalizer()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, description: str) -> ClassificationResult:
        """Classify a single transaction description."""
        normalized = self.normalizer.normalize(description)

        if not normalized:
            return ClassificationResult(
                label=UNCATEGORIZED,
                confidence=0.0,
                source=ClassificationSource.FALLBACK,
                normalized_merchant="",
                needs_review=True,
            )

        # Stage 3 — user corrections take precedence.
        if self.active_learner is not None:
            correction = self.active_learner.lookup(normalized)
            if correction is not None:
                return ClassificationResult(
                    label=correction.label,
                    confidence=1.0,
                    source=ClassificationSource.USER_CORRECTION,
                    normalized_merchant=normalized,
                )

        # Stage 1 — deterministic rule engine.
        rule_result = self.rule_engine.classify(description)
        if rule_result is not None and rule_result.confidence >= self.confidence_threshold:
            return ClassificationResult(
                label=rule_result.label,
                confidence=rule_result.confidence,
                source=ClassificationSource.RULE,
                normalized_merchant=rule_result.normalized_merchant,
            )

        # Stage 2 — embedder fallback.
        emb_result = self.embedder.classify(description)
        if emb_result.confidence >= self.confidence_threshold:
            return ClassificationResult(
                label=emb_result.label,
                confidence=emb_result.confidence,
                source=ClassificationSource.EMBEDDING,
                normalized_merchant=normalized,
                runner_up_label=emb_result.runner_up_label,
            )

        # Below threshold from both — return the best available with a
        # ``needs_review`` flag so downstream code can surface it.
        if rule_result is not None and rule_result.confidence > emb_result.confidence:
            best_label = rule_result.label
            best_conf = rule_result.confidence
            source = ClassificationSource.RULE
            runner_up = None
        else:
            best_label = emb_result.label
            best_conf = emb_result.confidence
            source = ClassificationSource.EMBEDDING
            runner_up = emb_result.runner_up_label

        return ClassificationResult(
            label=best_label,
            confidence=best_conf,
            source=source,
            normalized_merchant=normalized,
            runner_up_label=runner_up,
            needs_review=True,
        )

    def classify_many(
        self, descriptions: Iterable[str]
    ) -> list[ClassificationResult]:
        """Classify a list of descriptions one at a time.

        A future revision may batch the embedder calls for speed. The API
        is intentionally a list-in/list-out so the caller doesn't have to
        change when that happens.
        """
        return [self.classify(d) for d in descriptions]


__all__ = [
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "ClassificationResult",
    "ClassificationSource",
    "TransactionClassifier",
]
