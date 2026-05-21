"""Shared test helpers."""

from __future__ import annotations

from pathlib import Path

from cashpulse.categorize.classifier import TransactionClassifier
from cashpulse.categorize.embedder import TransactionEmbedder
from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.rule_engine import RuleEngine
from tests.test_categorize.test_embedder import StubModel


def build_stub_classifier(db_path: Path) -> TransactionClassifier:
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
