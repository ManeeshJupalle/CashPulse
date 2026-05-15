"""Tests for the category taxonomy."""

from __future__ import annotations

from cashpulse.categorize.taxonomy import (
    CATEGORIES,
    UNCATEGORIZED,
    CategoryLabel,
    is_valid_category,
    iter_labels,
)


def test_taxonomy_has_expected_top_level_categories() -> None:
    expected = {
        "Income",
        "Housing",
        "Transportation",
        "Food",
        "Subscriptions & Recurring",
        "Health",
        "Financial",
        "Shopping",
        "Education",
        "Travel",
        "Miscellaneous",
    }
    assert expected == set(CATEGORIES.keys())


def test_taxonomy_every_category_has_subcategories() -> None:
    for cat, subs in CATEGORIES.items():
        assert subs, f"{cat} has no subcategories"
        assert len(set(subs)) == len(subs), f"{cat} has duplicate subcats"


def test_iter_labels_covers_every_subcategory() -> None:
    labels = iter_labels()
    expected = sum(len(subs) for subs in CATEGORIES.values())
    assert len(labels) == expected


def test_is_valid_category_accepts_each_taxonomy_entry() -> None:
    for label in iter_labels():
        assert is_valid_category(label), f"{label} should be valid"


def test_is_valid_category_rejects_unknown() -> None:
    assert not is_valid_category(CategoryLabel("Imaginary", "Stuff"))
    assert not is_valid_category(CategoryLabel("Food", "Sushi"))  # not in taxonomy


def test_uncategorized_is_valid() -> None:
    assert is_valid_category(UNCATEGORIZED)
    assert UNCATEGORIZED.category == "Miscellaneous"


def test_category_label_string_repr() -> None:
    label = CategoryLabel("Food", "Groceries")
    assert str(label) == "Food / Groceries"
