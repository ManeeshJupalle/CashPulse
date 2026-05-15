"""Tests for the SQLite-backed active learner."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from cashpulse.categorize.active_learner import ActiveLearner, Correction
from cashpulse.categorize.classifier import (
    ClassificationResult,
    ClassificationSource,
)
from cashpulse.categorize.taxonomy import CategoryLabel
from cashpulse.exceptions import CashPulseError


@pytest.fixture
def learner(tmp_path: Path) -> ActiveLearner:
    return ActiveLearner(tmp_path / "cashpulse.db")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_creates_corrections_table(tmp_path: Path) -> None:
    db_path = tmp_path / "cashpulse.db"
    ActiveLearner(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    tables = {r[0] for r in rows}
    # Schema is shared with the transaction store, so both tables exist.
    assert "corrections" in tables
    assert "transactions" in tables


# ---------------------------------------------------------------------------
# Record + lookup
# ---------------------------------------------------------------------------


def test_record_and_lookup(learner: ActiveLearner) -> None:
    label = CategoryLabel("Food", "Coffee Shops")
    learner.record("FAVOURITE LOCAL CAFE", label)
    fetched = learner.lookup("FAVOURITE LOCAL CAFE")
    assert fetched is not None
    assert fetched.label == label
    assert fetched.corrected_at is not None


def test_lookup_missing_returns_none(learner: ActiveLearner) -> None:
    assert learner.lookup("UNKNOWN MERCHANT") is None
    assert learner.lookup("") is None


def test_record_rejects_empty_merchant(learner: ActiveLearner) -> None:
    with pytest.raises(CashPulseError, match="non-empty"):
        learner.record("   ", CategoryLabel("Food", "Groceries"))


def test_record_rejects_invalid_label(learner: ActiveLearner) -> None:
    with pytest.raises(CashPulseError, match="taxonomy"):
        learner.record("MERCHANT", CategoryLabel("Imaginary", "Stuff"))


def test_latest_correction_wins(learner: ActiveLearner) -> None:
    learner.record("WHOLE FOODS", CategoryLabel("Food", "Groceries"))
    learner.record(
        "WHOLE FOODS",
        CategoryLabel("Miscellaneous", "Uncategorized"),
    )
    fetched = learner.lookup("WHOLE FOODS")
    assert fetched is not None
    assert fetched.label.subcategory == "Uncategorized"
    # And there's still only one row for this merchant.
    assert learner.count() == 1


# ---------------------------------------------------------------------------
# Audit fields
# ---------------------------------------------------------------------------


def test_records_original_prediction(learner: ActiveLearner) -> None:
    learner.record(
        "BREWED COFFEE COMPANY",
        CategoryLabel("Food", "Coffee Shops"),
        original_label=CategoryLabel("Food", "Dining Out"),
        original_confidence=0.62,
        original_source=ClassificationSource.EMBEDDING,
    )
    correction = learner.lookup("BREWED COFFEE COMPANY")
    assert correction is not None
    assert correction.original_label == CategoryLabel("Food", "Dining Out")
    assert correction.original_confidence == pytest.approx(0.62)
    assert correction.original_source == ClassificationSource.EMBEDDING


def test_record_from_result(learner: ActiveLearner) -> None:
    result = ClassificationResult(
        label=CategoryLabel("Shopping", "Electronics"),
        confidence=0.55,
        source=ClassificationSource.EMBEDDING,
        normalized_merchant="OBSCURE INDIE STORE",
        needs_review=True,
    )
    learner.record_from_result(result, CategoryLabel("Shopping", "Clothing"))
    correction = learner.lookup("OBSCURE INDIE STORE")
    assert correction is not None
    assert correction.label == CategoryLabel("Shopping", "Clothing")
    assert correction.original_label == CategoryLabel("Shopping", "Electronics")
    assert correction.original_confidence == pytest.approx(0.55)


# ---------------------------------------------------------------------------
# Listing / removal
# ---------------------------------------------------------------------------


def test_all_corrections_returns_newest_first(learner: ActiveLearner) -> None:
    learner.record("FIRST", CategoryLabel("Food", "Groceries"))
    learner.record("SECOND", CategoryLabel("Food", "Coffee Shops"))
    learner.record("THIRD", CategoryLabel("Travel", "Flights"))
    corrections = learner.all_corrections()
    assert [c.normalized_merchant for c in corrections] == [
        "THIRD",
        "SECOND",
        "FIRST",
    ]


def test_remove(learner: ActiveLearner) -> None:
    learner.record("WHOLE FOODS", CategoryLabel("Food", "Groceries"))
    assert learner.remove("WHOLE FOODS") is True
    assert learner.lookup("WHOLE FOODS") is None
    # Removing again is a no-op.
    assert learner.remove("WHOLE FOODS") is False


def test_iteration(learner: ActiveLearner) -> None:
    learner.record("ONE", CategoryLabel("Food", "Groceries"))
    learner.record("TWO", CategoryLabel("Food", "Coffee Shops"))
    corrections = list(learner)
    assert all(isinstance(c, Correction) for c in corrections)
    assert len(corrections) == 2


def test_persistence_across_instances(tmp_path: Path) -> None:
    """Reopening the same DB returns the same corrections."""
    path = tmp_path / "cashpulse.db"
    first = ActiveLearner(path)
    first.record("PERSISTED MERCHANT", CategoryLabel("Food", "Dining Out"))

    second = ActiveLearner(path)
    assert second.count() == 1
    correction = second.lookup("PERSISTED MERCHANT")
    assert correction is not None
    assert correction.label.subcategory == "Dining Out"
