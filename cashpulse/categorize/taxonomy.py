"""Category taxonomy.

The taxonomy is the source of truth for every (category, subcategory) tuple
that the rest of the system is allowed to emit. It mirrors the tree in the
architecture doc; subclasses (rule engine, embedder, active learner) refuse
to return any label not present here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class CategoryLabel:
    """A ``(category, subcategory)`` pair.

    Attributes:
        category: Top-level bucket (e.g. ``"Food"``).
        subcategory: Optional more-specific label (e.g. ``"Groceries"``).
            Use ``"Uncategorized"`` for transactions that can't be assigned.
    """

    category: str
    subcategory: str

    def __str__(self) -> str:
        return f"{self.category} / {self.subcategory}"


# Source of truth: category -> ordered tuple of subcategories.
# Keys/values mirror the tree in cashpulse-architecture.md.
CATEGORIES: Final[dict[str, tuple[str, ...]]] = {
    "Income": (
        "Salary/Wages",
        "Freelance/Contract",
        "Investment Returns",
        "Refunds",
        "Other Income",
    ),
    "Housing": (
        "Rent/Mortgage",
        "Utilities",
        "Insurance (Home/Renters)",
        "Maintenance/Repairs",
    ),
    "Transportation": (
        "Fuel",
        "Public Transit",
        "Rideshare",
        "Auto Insurance",
        "Parking/Tolls",
        "Vehicle Maintenance",
    ),
    "Food": (
        "Groceries",
        "Dining Out",
        "Coffee Shops",
        "Delivery/Takeout",
        "Alcohol/Bars",
    ),
    "Subscriptions & Recurring": (
        "Streaming",
        "Software/SaaS",
        "Memberships",
        "News/Media",
        "Cloud Storage",
    ),
    "Health": (
        "Insurance Premiums",
        "Medical/Dental/Vision",
        "Pharmacy",
        "Fitness",
    ),
    "Financial": (
        "Savings Transfer",
        "Investment Transfer",
        "Loan Payments",
        "Credit Card Payments",
        "Fees & Interest",
        "ATM Withdrawals",
    ),
    "Shopping": (
        "Clothing",
        "Electronics",
        "Home Goods",
        "Personal Care",
        "Gifts",
    ),
    "Education": (
        "Tuition",
        "Books/Supplies",
        "Courses/Training",
    ),
    "Travel": (
        "Flights",
        "Hotels/Lodging",
        "Car Rental",
        "Activities",
    ),
    "Miscellaneous": (
        "Charity/Donations",
        "Pet Expenses",
        "Childcare",
        "Uncategorized",
    ),
}

# Singleton fallback label for transactions that fall through every stage.
UNCATEGORIZED: Final[CategoryLabel] = CategoryLabel(
    category="Miscellaneous",
    subcategory="Uncategorized",
)


def is_valid_category(label: CategoryLabel) -> bool:
    """Return True if ``label`` belongs to the taxonomy."""
    subcats = CATEGORIES.get(label.category)
    if subcats is None:
        return False
    return label.subcategory in subcats


def iter_labels() -> list[CategoryLabel]:
    """Flat list of every valid (category, subcategory) label."""
    return [
        CategoryLabel(cat, sub)
        for cat, subs in CATEGORIES.items()
        for sub in subs
    ]


__all__ = [
    "CATEGORIES",
    "UNCATEGORIZED",
    "CategoryLabel",
    "is_valid_category",
    "iter_labels",
]
