"""Tests for the curated merchant dictionary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cashpulse.categorize.merchant_db import (
    MerchantDatabase,
    MerchantDatabaseError,
    MerchantEntry,
)
from cashpulse.categorize.taxonomy import CategoryLabel

# ---------------------------------------------------------------------------
# Construction + schema
# ---------------------------------------------------------------------------


def test_from_dict_accepts_canonical_schema() -> None:
    raw = {
        "schema_version": 1,
        "categories": {
            "Food": {
                "Groceries": ["WHOLE FOODS", {"name": "TRADER JOE", "aliases": ["TRADER JOES"]}],
            },
        },
    }
    db = MerchantDatabase.from_dict(raw)
    assert len(db) == 2
    assert db.exact_lookup("WHOLE FOODS") is not None
    assert db.exact_lookup("TRADER JOES") is not None


def test_from_dict_rejects_unsupported_version() -> None:
    raw = {"schema_version": 99, "categories": {}}
    with pytest.raises(MerchantDatabaseError, match="schema_version"):
        MerchantDatabase.from_dict(raw)


def test_from_dict_rejects_missing_categories() -> None:
    with pytest.raises(MerchantDatabaseError):
        MerchantDatabase.from_dict({"schema_version": 1})


def test_from_dict_rejects_invalid_label() -> None:
    raw = {
        "schema_version": 1,
        "categories": {
            "FakeCategory": {"FakeSub": ["X"]},
        },
    }
    with pytest.raises(MerchantDatabaseError, match="Invalid label"):
        MerchantDatabase.from_dict(raw)


def test_entry_normalises_keys_to_uppercase() -> None:
    raw = {
        "schema_version": 1,
        "categories": {"Food": {"Groceries": ["whole foods"]}},
    }
    db = MerchantDatabase.from_dict(raw)
    assert db.exact_lookup("WHOLE FOODS") is not None
    assert db.exact_lookup("whole foods") is not None  # lookup is case-insensitive


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


@pytest.fixture
def db() -> MerchantDatabase:
    return MerchantDatabase(
        entries=[
            MerchantEntry(
                merchant="WHOLE FOODS",
                label=CategoryLabel("Food", "Groceries"),
                aliases=("WHOLEFDS MKT", "WHOLEFDS"),
            ),
            MerchantEntry(
                merchant="STARBUCKS",
                label=CategoryLabel("Food", "Coffee Shops"),
            ),
            MerchantEntry(
                merchant="NETFLIX",
                label=CategoryLabel("Subscriptions & Recurring", "Streaming"),
                aliases=("NETFLIX.COM",),
            ),
        ]
    )


def test_exact_lookup_canonical(db: MerchantDatabase) -> None:
    entry = db.exact_lookup("WHOLE FOODS")
    assert entry is not None
    assert entry.label.subcategory == "Groceries"


def test_exact_lookup_alias(db: MerchantDatabase) -> None:
    entry = db.exact_lookup("WHOLEFDS MKT")
    assert entry is not None
    assert entry.label.subcategory == "Groceries"


def test_exact_lookup_unknown(db: MerchantDatabase) -> None:
    assert db.exact_lookup("PLAID UNICORN BURGER") is None


def test_lookup_exact_returns_score_100(db: MerchantDatabase) -> None:
    match = db.lookup("WHOLE FOODS")
    assert match is not None
    assert match.score == 100.0
    assert match.confidence == 1.0


def test_lookup_fuzzy_handles_normalised_noise(db: MerchantDatabase) -> None:
    # Real-world variant (with location stripped by normaliser) should still match.
    match = db.lookup("WHOLEFDS MKT 10312")
    assert match is not None
    assert match.entry.label.subcategory == "Groceries"


def test_lookup_returns_none_below_threshold(db: MerchantDatabase) -> None:
    match = db.lookup("ZZZZ QUUX BLORP", min_score=85)
    assert match is None


def test_lookup_empty_string(db: MerchantDatabase) -> None:
    assert db.lookup("") is None


# ---------------------------------------------------------------------------
# Default bundled database
# ---------------------------------------------------------------------------


def test_default_db_is_substantial() -> None:
    db = MerchantDatabase.load_default()
    assert len(db) >= 500, "Starter merchant database should be large"
    assert len(db.keys) >= 600, "Plus aliases should bring keys past 600"


def test_default_db_covers_sample_merchants() -> None:
    """Every recurring merchant in the Phase 1 sample data should match."""
    db = MerchantDatabase.load_default()
    samples = [
        "NETFLIX",
        "SPOTIFY",
        "STARBUCKS",
        "WHOLE FOODS MARKET",
        "WHOLEFDS MKT",
        "TRADER JOE",
        "CHIPOTLE",
        "CHEVRON",
        "SHELL",
        "AMAZON",
        "TARGET",
        "WALMART",
        "VERIZON WIRELESS",
        "GEICO",
        "CRUNCH FITNESS",
        "DUNKIN",
        "HULU",
        "DISNEY PLUS",
        "ITUNES",
        "APPLE.COM/BILL",
        "UBER",
        "LYFT",
        "DOORDASH",
    ]
    misses = []
    for sample in samples:
        if db.lookup(sample, min_score=80) is None:
            misses.append(sample)
    assert not misses, f"Default DB missed: {misses}"


def test_default_db_loads_from_disk() -> None:
    path = Path(__file__).resolve().parents[2] / "data" / "merchants" / "merchants.json"
    assert path.exists()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1


# ---------------------------------------------------------------------------
# Iteration / introspection
# ---------------------------------------------------------------------------


def test_db_iterates_entries(db: MerchantDatabase) -> None:
    merchants = {e.merchant for e in db}
    assert merchants == {"WHOLE FOODS", "STARBUCKS", "NETFLIX"}


def test_db_keys_sorted(db: MerchantDatabase) -> None:
    keys = list(db.keys)
    assert keys == sorted(keys)
