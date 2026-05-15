"""Map HuggingFace transaction-categorization labels onto CashPulse's taxonomy.

The Phase 6 training pipeline pulls labeled bank-description data from
``DoDataThings/us-bank-transaction-categories-v2`` (68K rows, 17 classes,
realistic US bank descriptions). Its categories must be projected onto
CashPulse's 11 top-level + ~50 subcategory taxonomy from
:mod:`cashpulse.categorize.taxonomy` before they can drive fine-tuning.

The mapping happens in two passes:

1. **Coarse map** (:data:`DODATATHINGS_TO_CASHPULSE`) — every source label
   has a deterministic CashPulse ``(category, subcategory)`` default.
2. **Description-driven refinement** (:func:`_refine_subcategory`) — for
   categories where one default subcategory hides important variety
   (e.g. ``Healthcare`` covers pharmacy, dental, fitness), keyword rules
   pick a more specific subcategory based on the description.

The public entry point is :func:`map_dodatathings`. It returns either a
valid :class:`~cashpulse.categorize.taxonomy.CategoryLabel` or ``None``
when the source label has no sensible CashPulse equivalent (in practice
this never happens — every DoDataThings class maps somewhere).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

from cashpulse.categorize.taxonomy import (
    CATEGORIES,
    CategoryLabel,
    is_valid_category,
)

# ----------------------------------------------------------------------------
# Coarse 17 -> CashPulse default mapping
# ----------------------------------------------------------------------------

# Each value is a ``(top_level, default_subcategory)`` pair. Defaults are
# the most common interpretation of the source category; refinement below
# overrides for description-specific cases.
DODATATHINGS_TO_CASHPULSE: dict[str, CategoryLabel] = {
    "Education":      CategoryLabel("Education", "Tuition"),
    # No CashPulse "Entertainment" bucket — the closest fit for the actual
    # source rows (concerts, sports betting, theme parks) is Travel/Activities.
    "Entertainment":  CategoryLabel("Travel", "Activities"),
    "Fees":           CategoryLabel("Financial", "Fees & Interest"),
    "Groceries":      CategoryLabel("Food", "Groceries"),
    "Healthcare":     CategoryLabel("Health", "Medical/Dental/Vision"),
    "Income":         CategoryLabel("Income", "Salary/Wages"),
    "Insurance":      CategoryLabel("Health", "Insurance Premiums"),
    "Mortgage":       CategoryLabel("Housing", "Rent/Mortgage"),
    "Personal Care":  CategoryLabel("Shopping", "Personal Care"),
    "Rent":           CategoryLabel("Housing", "Rent/Mortgage"),
    "Restaurants":    CategoryLabel("Food", "Dining Out"),
    "Shopping":       CategoryLabel("Shopping", "Clothing"),
    "Subscription":   CategoryLabel("Subscriptions & Recurring", "Streaming"),
    "Transfer":       CategoryLabel("Financial", "Savings Transfer"),
    "Transportation": CategoryLabel("Transportation", "Fuel"),
    "Travel":         CategoryLabel("Travel", "Hotels/Lodging"),
    "Utilities":      CategoryLabel("Housing", "Utilities"),
}


# ----------------------------------------------------------------------------
# Keyword rules for subcategory refinement
# ----------------------------------------------------------------------------

# Each entry: source label -> [(keyword regex, refined CategoryLabel), ...]
# The first matching keyword wins; if none match, the coarse default holds.
# Patterns are case-insensitive whole-token matches by default.
_REFINEMENT_RULES: dict[str, list[tuple[re.Pattern[str], CategoryLabel]]] = {
    "Healthcare": [
        (
            re.compile(
                r"\b(pharma|pharmacy|cvs|walgreens|rite\s?aid|rxnt|prescription)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Health", "Pharmacy"),
        ),
        (
            re.compile(r"\b(gym|fitness|yoga|peloton|crossfit|equinox)\b", re.IGNORECASE),
            CategoryLabel("Health", "Fitness"),
        ),
        (
            re.compile(r"\b(insurance|premium|copay)\b", re.IGNORECASE),
            CategoryLabel("Health", "Insurance Premiums"),
        ),
    ],
    "Income": [
        (
            re.compile(
                r"\b(refund|cashback|chargeback|credit\s+adj)\b", re.IGNORECASE
            ),
            CategoryLabel("Income", "Refunds"),
        ),
        (
            re.compile(
                r"\b(upwork|fiverr|toptal|freelance|contract|1099)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Income", "Freelance/Contract"),
        ),
        (
            re.compile(
                r"\b(dividend|interest|coupon\s+pmt|vanguard|fidelity|schwab)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Income", "Investment Returns"),
        ),
        (
            re.compile(
                r"\b(social\s+security|ssa|pension|treas|us\s+govt|government|irs|"
                r"unemploy|stimulus)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Income", "Other Income"),
        ),
        (
            re.compile(
                r"\b(payroll|salary|wages|direct\s+dep|paychex|gusto|adp|justworks)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Income", "Salary/Wages"),
        ),
    ],
    "Insurance": [
        (
            re.compile(r"\b(auto|vehicle|geico|progressive|state\s+farm)\b", re.IGNORECASE),
            CategoryLabel("Transportation", "Auto Insurance"),
        ),
        (
            re.compile(
                r"\b(home|renters|property|allstate|farmers|liberty\s+mut)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Housing", "Insurance (Home/Renters)"),
        ),
        (
            re.compile(
                r"\b(health|dental|vision|aetna|cigna|blue\s+cross|"
                r"united\s+health|kaiser|humana)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Health", "Insurance Premiums"),
        ),
    ],
    "Restaurants": [
        (
            re.compile(
                r"\b(starbucks|dunkin|coffee|peet|blue\s+bottle|philz|cafe|"
                r"espresso|caribou|tim\s+hortons|biggby)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Food", "Coffee Shops"),
        ),
        (
            re.compile(
                r"\b(doordash|grubhub|ubereats|uber\s+eats|postmates|delivery|"
                r"seamless|caviar|takeout)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Food", "Delivery/Takeout"),
        ),
        (
            re.compile(
                r"\b(bar|pub|brewery|wine|liquor|tavern|saloon|cocktail|alcohol)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Food", "Alcohol/Bars"),
        ),
    ],
    "Shopping": [
        (
            re.compile(
                r"\b(best\s?buy|apple\.com|microcenter|newegg|circuit\s+city|"
                r"micro\s+center|electronics)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Shopping", "Electronics"),
        ),
        (
            re.compile(
                r"\b(home\s?depot|lowes|ikea|crate\s?&?\s?barrel|west\s+elm|"
                r"wayfair|bed\s+bath|container\s+store)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Shopping", "Home Goods"),
        ),
        (
            re.compile(
                r"\b(sephora|ulta|cvs|walgreens|drug\s+store|cosmetic|skincare)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Shopping", "Personal Care"),
        ),
        (
            re.compile(
                r"\b(gift|present|amazon\s+gift|etsy|hallmark)\b", re.IGNORECASE
            ),
            CategoryLabel("Shopping", "Gifts"),
        ),
    ],
    "Subscription": [
        (
            re.compile(
                r"\b(adobe|microsoft|office\s?365|github|jetbrains|notion|"
                r"slack|chatgpt|openai|figma|dropbox|monday\.com|software|"
                r"saas)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Subscriptions & Recurring", "Software/SaaS"),
        ),
        (
            re.compile(
                r"\b(gym|fitness|membership|peloton|equinox|classpass|aarp|"
                r"costco\s+member|sam'?s\s+club)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Subscriptions & Recurring", "Memberships"),
        ),
        (
            re.compile(
                r"\b(nytimes|wsj|washington\s+post|economist|medium|"
                r"audible|substack|new\s+york\s+times)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Subscriptions & Recurring", "News/Media"),
        ),
        (
            re.compile(
                r"\b(icloud|dropbox|google\s+one|backblaze|onedrive|storage)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Subscriptions & Recurring", "Cloud Storage"),
        ),
    ],
    "Transportation": [
        (
            re.compile(r"\b(uber|lyft|via|rideshare)\b", re.IGNORECASE),
            CategoryLabel("Transportation", "Rideshare"),
        ),
        (
            re.compile(
                r"\b(mta|bart|metro|cta|septa|wmata|transit|amtrak|bus|"
                r"subway|public\s+transp)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Transportation", "Public Transit"),
        ),
        (
            re.compile(
                r"\b(parking|toll|ezpass|fastrak|garage|meter)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Transportation", "Parking/Tolls"),
        ),
        (
            re.compile(
                r"\b(auto\s+parts|jiffy\s?lube|midas|firestone|pep\s+boys|"
                r"mechanic|tire|valvoline|oil\s+change)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Transportation", "Vehicle Maintenance"),
        ),
        (
            re.compile(
                r"\b(geico|progressive|state\s+farm|allstate)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Transportation", "Auto Insurance"),
        ),
        # Default Transportation/Fuel applies otherwise (gas stations etc.)
    ],
    "Travel": [
        (
            re.compile(
                r"\b(united|delta|american|southwest|jetblue|alaska|spirit|"
                r"frontier|hawaiian|flight|airline|airfare)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Travel", "Flights"),
        ),
        (
            re.compile(
                r"\b(hertz|enterprise|avis|budget|sixt|alamo|national\s+car|"
                r"rental\s+car|dollar\s+rent|thrifty)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Travel", "Car Rental"),
        ),
        (
            re.compile(
                r"\b(disney|six\s+flags|universal|theme\s+park|concert|"
                r"ticketmaster|stubhub|theater|museum|zoo|aquarium)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Travel", "Activities"),
        ),
    ],
    "Utilities": [
        (
            re.compile(
                r"\b(comcast|xfinity|verizon|att|spectrum|cox|frontier\s+fios|"
                r"internet|broadband|wifi|fios|t-mobile|metro\s?pcs|cellular|"
                r"wireless|mobile)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Housing", "Utilities"),
        ),
    ],
    "Transfer": [
        (
            re.compile(
                r"\b(vanguard|fidelity|schwab|robinhood|invest|brokerage|"
                r"401k|ira|merrill)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Financial", "Investment Transfer"),
        ),
        (
            re.compile(
                r"\b(loan\s+pmt|loan\s+payment|student\s+loan|nelnet|"
                r"sallie\s+mae|navient)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Financial", "Loan Payments"),
        ),
        (
            re.compile(
                r"\b(credit\s+card\s+pmt|cc\s+pmt|amex\s+pmt|chase\s+credit|"
                r"discover\s+pmt|cap\s+one\s+pmt)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Financial", "Credit Card Payments"),
        ),
        (
            re.compile(
                r"\b(atm|withdrawal|cash\s+withdrawal)\b", re.IGNORECASE
            ),
            CategoryLabel("Financial", "ATM Withdrawals"),
        ),
    ],
    "Fees": [
        (
            re.compile(
                r"\b(atm\s+fee|atm\s+operator|overdraft|nsf|insufficient|"
                r"foreign\s+txn|wire\s+fee|service\s+fee|annual\s+fee|"
                r"late\s+fee|interest\s+charge)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Financial", "Fees & Interest"),
        ),
    ],
    "Education": [
        (
            re.compile(
                r"\b(book|textbook|chegg|barnes|noble|supply|supplies)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Education", "Books/Supplies"),
        ),
        (
            re.compile(
                r"\b(coursera|udemy|edx|udacity|pluralsight|skillshare|"
                r"khan\s+academy|masterclass|brilliant|duolingo|training|"
                r"course)\b",
                re.IGNORECASE,
            ),
            CategoryLabel("Education", "Courses/Training"),
        ),
    ],
}


# Source labels that don't appear in DoDataThings but might in synthetic
# / variant datasets — map them as a defensive default.
_ALIAS_TO_CANONICAL: dict[str, str] = {
    "Food & Dining": "Restaurants",
    "Food and Drink": "Restaurants",
    "Health & Fitness": "Healthcare",
    "Auto & Transport": "Transportation",
    "Bills & Utilities": "Utilities",
    "Pets": "Personal Care",
    "Gifts & Donations": "Shopping",
    "Loan": "Transfer",
}


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------


def map_dodatathings(
    source_label: str, description: str | None = None
) -> CategoryLabel | None:
    """Project one DoDataThings label onto CashPulse's taxonomy.

    Args:
        source_label: Raw class string from the source dataset
            (e.g. ``"Restaurants"``).
        description: Optional transaction description used for
            subcategory refinement (e.g. ``"STARBUCKS #1234"`` upgrades
            ``Restaurants`` to ``Food / Coffee Shops``).

    Returns:
        A valid :class:`CategoryLabel` whose ``(category, subcategory)``
        belong to the CashPulse taxonomy, or ``None`` if the source label
        has no mapping (shouldn't happen for any current source).
    """
    canonical = _ALIAS_TO_CANONICAL.get(source_label, source_label)
    base = DODATATHINGS_TO_CASHPULSE.get(canonical)
    if base is None:
        return None
    refined = _refine_subcategory(canonical, description, base)
    # Defensive: never return an off-taxonomy label.
    if not is_valid_category(refined):
        return base
    return refined


def _refine_subcategory(
    source_label: str,
    description: str | None,
    default: CategoryLabel,
) -> CategoryLabel:
    if description is None or not description:
        return default
    rules = _REFINEMENT_RULES.get(source_label)
    if rules is None:
        return default
    for pattern, refined_label in rules:
        if pattern.search(description):
            return refined_label
    return default


def apply_mapping(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``ground_truth_category`` / ``ground_truth_subcategory`` columns.

    Expects ``df`` to have ``description`` and ``category`` columns
    (DoDataThings layout). Rows whose source label has no mapping are
    dropped.

    Returns a new DataFrame with the source ``category`` column replaced
    by the two CashPulse ground-truth columns plus
    ``mapping_source = 'dodatathings'`` for downstream provenance.
    """
    if "description" not in df.columns or "category" not in df.columns:
        msg = "df must have 'description' and 'category' columns"
        raise ValueError(msg)
    rows = []
    for desc, cat in zip(df["description"], df["category"], strict=False):
        mapped = map_dodatathings(str(cat), str(desc))
        if mapped is None:
            continue
        rows.append(
            {
                "description": str(desc),
                "ground_truth_category": mapped.category,
                "ground_truth_subcategory": mapped.subcategory,
                "mapping_source": "dodatathings",
                "source_label": str(cat),
            }
        )
    return pd.DataFrame(rows)


def unique_mapped_labels() -> set[CategoryLabel]:
    """Every CashPulse label any DoDataThings input could possibly produce."""
    out: set[CategoryLabel] = set(DODATATHINGS_TO_CASHPULSE.values())
    for rules in _REFINEMENT_RULES.values():
        for _, label in rules:
            out.add(label)
    return out


def assert_mapping_in_taxonomy() -> None:
    """Sanity check — every mapped label must exist in taxonomy.py."""
    invalid: list[CategoryLabel] = []
    for label in unique_mapped_labels():
        if label.category not in CATEGORIES:
            invalid.append(label)
            continue
        if label.subcategory not in CATEGORIES[label.category]:
            invalid.append(label)
    if invalid:
        joined = ", ".join(f"{lbl.category}/{lbl.subcategory}" for lbl in invalid)
        msg = f"Mapping emits {len(invalid)} off-taxonomy labels: {joined}"
        raise ValueError(msg)


def all_source_labels() -> Iterable[str]:
    """Every source label the mapper currently understands."""
    yield from DODATATHINGS_TO_CASHPULSE.keys()
    yield from _ALIAS_TO_CANONICAL.keys()


# Run the sanity check at import time so off-taxonomy mappings fail fast.
assert_mapping_in_taxonomy()


__all__ = [
    "DODATATHINGS_TO_CASHPULSE",
    "all_source_labels",
    "apply_mapping",
    "assert_mapping_in_taxonomy",
    "map_dodatathings",
    "unique_mapped_labels",
]
