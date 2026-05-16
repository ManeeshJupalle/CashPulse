"""Tests for the categorization SQLite store."""

from __future__ import annotations

from pathlib import Path

import pytest

from cashpulse.categorize.classifier import (
    ClassificationResult,
    ClassificationSource,
)
from cashpulse.categorize.store import CategorizationStore
from cashpulse.categorize.taxonomy import CategoryLabel
from cashpulse.config import CashPulseConfig
from cashpulse.ingest.scan import run_scan


@pytest.fixture
def populated_store(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> CategorizationStore:
    """A store backed by a DB that contains scanned sample transactions."""
    run_scan(input_path=sample_data_dir, config=isolated_config)
    db_path = isolated_config.database_path
    assert db_path is not None
    return CategorizationStore(db_path)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_store_creates_transaction_categories_table(tmp_path: Path) -> None:
    import sqlite3

    store = CategorizationStore(tmp_path / "db.sqlite")
    with sqlite3.connect(store.db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    tables = {r[0] for r in rows}
    assert "transaction_categories" in tables


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def test_fetch_transactions_returns_unified_rows(
    populated_store: CategorizationStore,
) -> None:
    df = populated_store.fetch_transactions()
    assert not df.empty
    assert "id" in df.columns
    assert "description" in df.columns
    # Sample data spans 2 months and ~270 rows post-dedup
    assert len(df) > 200


def test_fetch_categorized_left_joins_when_empty(
    populated_store: CategorizationStore,
) -> None:
    """With no categorisations yet, every row has NULL category fields."""
    df = populated_store.fetch_categorized()
    assert not df.empty
    assert df["category"].isna().all()
    assert df["subcategory"].isna().all()


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def _stub_result(
    label: CategoryLabel, *, source: ClassificationSource = ClassificationSource.RULE
) -> ClassificationResult:
    return ClassificationResult(
        label=label,
        confidence=0.95,
        source=source,
        normalized_merchant="STUB",
        needs_review=False,
    )


def test_upsert_classification_writes(populated_store: CategorizationStore) -> None:
    txn_ids = populated_store.fetch_transactions()["id"].tolist()
    populated_store.upsert_classification(
        txn_ids[0], _stub_result(CategoryLabel("Food", "Groceries"))
    )
    df = populated_store.fetch_categorized()
    row = df[df["transaction_id"] == txn_ids[0]].iloc[0]
    assert row["category"] == "Food"
    assert row["subcategory"] == "Groceries"


def test_upsert_replaces_existing(populated_store: CategorizationStore) -> None:
    txn_ids = populated_store.fetch_transactions()["id"].tolist()
    populated_store.upsert_classification(
        txn_ids[0], _stub_result(CategoryLabel("Food", "Groceries"))
    )
    populated_store.upsert_classification(
        txn_ids[0],
        _stub_result(CategoryLabel("Food", "Coffee Shops")),
    )
    df = populated_store.fetch_categorized()
    row = df[df["transaction_id"] == txn_ids[0]].iloc[0]
    assert row["subcategory"] == "Coffee Shops"
    # Still only one row per transaction
    assert populated_store.count_categorized() == 1


def test_upsert_many_batches(populated_store: CategorizationStore) -> None:
    txn_ids = populated_store.fetch_transactions()["id"].tolist()[:3]
    label = CategoryLabel("Food", "Groceries")
    n = populated_store.upsert_many(
        [(tid, _stub_result(label)) for tid in txn_ids]
    )
    assert n == 3
    assert populated_store.count_categorized() == 3


def test_clear_removes_all(populated_store: CategorizationStore) -> None:
    txn_ids = populated_store.fetch_transactions()["id"].tolist()[:5]
    populated_store.upsert_many(
        [
            (tid, _stub_result(CategoryLabel("Food", "Groceries")))
            for tid in txn_ids
        ]
    )
    assert populated_store.count_categorized() == 5
    populated_store.clear()
    assert populated_store.count_categorized() == 0


def test_needs_review_count(populated_store: CategorizationStore) -> None:
    txn_ids = populated_store.fetch_transactions()["id"].tolist()[:3]
    populated_store.upsert_classification(
        txn_ids[0], _stub_result(CategoryLabel("Food", "Groceries"))
    )
    flagged = ClassificationResult(
        label=CategoryLabel("Miscellaneous", "Uncategorized"),
        confidence=0.4,
        source=ClassificationSource.FALLBACK,
        normalized_merchant="MYSTERY",
        needs_review=True,
    )
    populated_store.upsert_classification(txn_ids[1], flagged)
    assert populated_store.count_needs_review() == 1


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def test_category_distribution(populated_store: CategorizationStore) -> None:
    txn_ids = populated_store.fetch_transactions()["id"].tolist()[:5]
    groceries = CategoryLabel("Food", "Groceries")
    coffee = CategoryLabel("Food", "Coffee Shops")
    populated_store.upsert_many(
        [
            (txn_ids[0], _stub_result(groceries)),
            (txn_ids[1], _stub_result(groceries)),
            (txn_ids[2], _stub_result(groceries)),
            (txn_ids[3], _stub_result(coffee)),
            (txn_ids[4], _stub_result(coffee)),
        ]
    )
    dist = populated_store.category_distribution()
    top = dist.iloc[0]
    assert top["subcategory"] == "Groceries"
    assert int(top["n_transactions"]) == 3


def test_source_distribution(populated_store: CategorizationStore) -> None:
    txn_ids = populated_store.fetch_transactions()["id"].tolist()[:3]
    populated_store.upsert_classification(
        txn_ids[0],
        _stub_result(
            CategoryLabel("Food", "Groceries"), source=ClassificationSource.RULE
        ),
    )
    populated_store.upsert_classification(
        txn_ids[1],
        _stub_result(
            CategoryLabel("Food", "Groceries"),
            source=ClassificationSource.EMBEDDING,
        ),
    )
    populated_store.upsert_classification(
        txn_ids[2],
        _stub_result(
            CategoryLabel("Food", "Groceries"),
            source=ClassificationSource.EMBEDDING,
        ),
    )
    dist = populated_store.source_distribution()
    assert dist[ClassificationSource.RULE] == 1
    assert dist[ClassificationSource.EMBEDDING] == 2
