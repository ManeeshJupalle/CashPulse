"""Tests for the HuggingFace -> CashPulse category mapper."""

from __future__ import annotations

import pandas as pd
import pytest

from cashpulse.categorize.taxonomy import CATEGORIES, is_valid_category
from cashpulse.training.category_mapping import (
    DODATATHINGS_TO_CASHPULSE,
    apply_mapping,
    assert_mapping_in_taxonomy,
    map_dodatathings,
    unique_mapped_labels,
)


def test_every_label_in_taxonomy() -> None:
    """Defensive: every label the mapper can emit must be valid."""
    assert_mapping_in_taxonomy()  # raises on misalignment
    for label in unique_mapped_labels():
        assert is_valid_category(label), label


def test_coarse_map_covers_all_17_source_classes() -> None:
    expected = {
        "Education",
        "Entertainment",
        "Fees",
        "Groceries",
        "Healthcare",
        "Income",
        "Insurance",
        "Mortgage",
        "Personal Care",
        "Rent",
        "Restaurants",
        "Shopping",
        "Subscription",
        "Transfer",
        "Transportation",
        "Travel",
        "Utilities",
    }
    assert set(DODATATHINGS_TO_CASHPULSE.keys()) == expected


@pytest.mark.parametrize(
    ("src", "desc", "expected_category", "expected_subcategory"),
    [
        ("Restaurants", "STARBUCKS #1234", "Food", "Coffee Shops"),
        ("Restaurants", "UBER EATS 7F92D", "Food", "Delivery/Takeout"),
        ("Restaurants", "PF CHANGS #58", "Food", "Dining Out"),
        ("Healthcare", "CVS PHARMACY", "Health", "Pharmacy"),
        ("Healthcare", "EQUINOX GYM", "Health", "Fitness"),
        ("Healthcare", "DR JONES PSYCHIATRY", "Health", "Medical/Dental/Vision"),
        ("Income", "ACME CORP PAYROLL", "Income", "Salary/Wages"),
        ("Income", "SOCIAL SECURITY ADMIN", "Income", "Other Income"),
        ("Income", "UPWORK PAYOUT", "Income", "Freelance/Contract"),
        ("Income", "VANGUARD DIVIDEND", "Income", "Investment Returns"),
        ("Income", "AMAZON REFUND", "Income", "Refunds"),
        ("Insurance", "GEICO AUTO", "Transportation", "Auto Insurance"),
        ("Insurance", "AETNA HEALTH PREMIUM", "Health", "Insurance Premiums"),
        ("Subscription", "ADOBE CC", "Subscriptions & Recurring", "Software/SaaS"),
        ("Subscription", "NETFLIX BILLING", "Subscriptions & Recurring", "Streaming"),
        ("Transportation", "SHELL OIL", "Transportation", "Fuel"),
        ("Transportation", "UBER RIDE", "Transportation", "Rideshare"),
        ("Transportation", "MTA NYCT METRO", "Transportation", "Public Transit"),
        ("Travel", "DELTA AIRLINES", "Travel", "Flights"),
        ("Travel", "HERTZ RENTAL CAR", "Travel", "Car Rental"),
        ("Transfer", "VANGUARD INVESTMENT", "Financial", "Investment Transfer"),
        ("Transfer", "AMEX CC PMT", "Financial", "Credit Card Payments"),
        ("Fees", "ATM OPERATOR FEE", "Financial", "Fees & Interest"),
        ("Education", "CHEGG TEXTBOOK", "Education", "Books/Supplies"),
        ("Education", "COURSERA COURSE", "Education", "Courses/Training"),
        ("Mortgage", "MTG PMT PENFED CU", "Housing", "Rent/Mortgage"),
        ("Rent", "GREYSTAR RENT", "Housing", "Rent/Mortgage"),
        ("Utilities", "COMCAST XFINITY", "Housing", "Utilities"),
    ],
)
def test_refinement_routes_descriptions_to_subcategories(
    src: str, desc: str, expected_category: str, expected_subcategory: str
) -> None:
    label = map_dodatathings(src, desc)
    assert label is not None
    assert label.category == expected_category
    assert label.subcategory == expected_subcategory


def test_unknown_source_label_returns_none() -> None:
    assert map_dodatathings("NonExistentSourceLabel") is None


def test_apply_mapping_round_trip() -> None:
    df = pd.DataFrame(
        {
            "description": [
                "STARBUCKS #1234",
                "CVS PHARMACY",
                "ACME CORP PAYROLL",
            ],
            "category": ["Restaurants", "Healthcare", "Income"],
        }
    )
    out = apply_mapping(df)
    assert list(out.columns) >= [
        "description",
        "ground_truth_category",
        "ground_truth_subcategory",
        "mapping_source",
        "source_label",
    ]
    assert (out["mapping_source"] == "dodatathings").all()
    assert out.loc[0, "ground_truth_subcategory"] == "Coffee Shops"
    assert out.loc[1, "ground_truth_subcategory"] == "Pharmacy"
    assert out.loc[2, "ground_truth_subcategory"] == "Salary/Wages"


def test_unique_labels_within_taxonomy_size() -> None:
    """The mapper should emit no more labels than the taxonomy holds."""
    n_taxonomy = sum(len(subs) for subs in CATEGORIES.values())
    assert 0 < len(unique_mapped_labels()) <= n_taxonomy
