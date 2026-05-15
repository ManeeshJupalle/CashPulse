"""Stage 1 — deterministic rule engine.

The rule engine is the fast path. It normalises an incoming description and
looks it up in the curated :class:`MerchantDatabase`. If it gets a strong
fuzzy hit, downstream stages don't run.

Design notes:

* The engine doesn't try to classify novel merchants — that's Stage 2's job.
  Its only output for unknown descriptions is ``None``.
* Sign-of-amount heuristics (income vs spending) live outside this class.
  The rule engine is purely description-driven so it behaves the same way
  whether called with a transaction context or with a bare merchant string.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.taxonomy import CategoryLabel

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RuleEngineResult:
    """A Stage-1 classification.

    Attributes:
        label: The taxonomy label produced by the merchant match.
        confidence: Match strength in ``[0, 1]`` (fuzzy score / 100).
        normalized_merchant: The cleaned merchant string the engine actually
            looked up. Helpful for surfacing to the user in the active
            learner UI.
        matched_key: The key in the merchant DB that fired (canonical name
            or alias). Useful when debugging matches.
    """

    label: CategoryLabel
    confidence: float
    normalized_merchant: str
    matched_key: str


class RuleEngine:
    """Stage-1 classifier: normalize → fuzzy-match merchant DB."""

    def __init__(
        self,
        normalizer: MerchantNormalizer,
        merchant_db: MerchantDatabase,
        *,
        min_score: float = 88.0,
    ) -> None:
        if not 0.0 <= min_score <= 100.0:
            msg = f"min_score must be in [0, 100], got {min_score}"
            raise ValueError(msg)
        self.normalizer = normalizer
        self.merchant_db = merchant_db
        self.min_score = min_score

    def classify(self, description: str) -> RuleEngineResult | None:
        """Classify ``description`` via the curated merchant DB.

        Args:
            description: Raw description as it came from the bank export.

        Returns:
            A :class:`RuleEngineResult` when a strong match exists, else
            ``None``.
        """
        normalized = self.normalizer.normalize(description)
        if not normalized:
            return None
        match = self.merchant_db.lookup(normalized, min_score=self.min_score)
        if match is None:
            logger.debug("Rule engine missed: %r -> %r", description, normalized)
            return None
        return RuleEngineResult(
            label=match.entry.label,
            confidence=match.confidence,
            normalized_merchant=normalized,
            matched_key=match.matched_key,
        )


__all__ = ["RuleEngine", "RuleEngineResult"]
