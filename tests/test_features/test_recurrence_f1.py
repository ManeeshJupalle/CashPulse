"""F1 evaluation for the recurrence detector.

The architecture spec requires F1 > 0.9 on a labelled dataset. We build a
synthetic 9-month history with a known set of recurring streams and known
non-recurring noise merchants, then measure precision / recall / F1.

Synthetic data is the right call here: real bank data needs the
labour-intensive ground-truth labels that we can build by construction.
The dataset deliberately includes:

* Cleanly recurring monthly subscriptions (the easy case).
* Recurring with small amount jitter (within the cv threshold).
* Bi-weekly payroll income (positive amounts).
* Annual subscription (the longest period in the candidate set).
* Adversarial "looks vaguely recurring" merchants — high amount variance
  or irregular intervals — that the detector must NOT flag.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import pytest

from cashpulse.features.recurrence_detector import RecurrenceDetector

# ---------------------------------------------------------------------------
# Ground-truth schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundTruth:
    """One labelled merchant stream for the F1 test."""

    name: str
    is_recurring: bool
    rows: list[dict[str, object]]


SEED = 42  # deterministic, so the test is reproducible


def _generate_dataset() -> tuple[list[GroundTruth], pd.DataFrame]:
    """Build the synthetic labelled dataset."""
    rng = random.Random(SEED)
    start = date(2026, 1, 5)
    truths: list[GroundTruth] = []

    # -- Recurring streams (TRUE positives expected) ----------------------
    monthly_subs = [
        ("NETFLIX.COM", -15.49),
        ("SPOTIFY USA", -10.99),
        ("DISNEY PLUS", -7.99),
        ("HULU", -17.99),
        ("APPLE.COM/BILL ICLOUD", -2.99),
        ("CRUNCH FITNESS", -29.99),
        ("VERIZON WIRELESS", -85.00),
        ("COMCAST INTERNET", -79.99),
        ("GREYSTONE PROPERTY RENT", -1850.00),
        ("GEICO AUTO", -145.00),
    ]
    for name, amount in monthly_subs:
        rows = []
        for m in range(9):  # 9 months
            d = start + timedelta(days=30 * m + rng.randint(-1, 1))
            # Inject small amount jitter (≤ 2 % CV).
            jitter = rng.uniform(-0.015, 0.015) * amount
            rows.append(
                {
                    "date": pd.Timestamp(d),
                    "description": name,
                    "amount": amount + jitter,
                    "account_id": "checking",
                }
            )
        truths.append(GroundTruth(name=name, is_recurring=True, rows=rows))

    # Bi-weekly payroll (positive inflow).
    payroll_rows = []
    for i in range(18):  # 9 months of biweekly = 18 paychecks
        d = start + timedelta(days=14 * i)
        payroll_rows.append(
            {
                "date": pd.Timestamp(d),
                "description": "ACME CORP PAYROLL",
                "amount": 2800.00 + rng.uniform(-5, 5),
                "account_id": "checking",
            }
        )
    truths.append(
        GroundTruth(
            name="ACME CORP PAYROLL", is_recurring=True, rows=payroll_rows
        )
    )

    # Annual subscription (1 occurrence in 9 months → too few — should NOT
    # be detected. This is intentional: annual subs need at least 3 years
    # of data, which is consistent with the spec's min_occurrences=3.)
    truths.append(
        GroundTruth(
            name="AMAZON PRIME ANNUAL",
            is_recurring=False,  # we don't expect detection from 1 row
            rows=[
                {
                    "date": pd.Timestamp(start + timedelta(days=45)),
                    "description": "AMAZON PRIME ANNUAL FEE",
                    "amount": -139.00,
                    "account_id": "checking",
                }
            ],
        )
    )

    # -- Non-recurring noise (TRUE negatives expected) --------------------

    # Random one-off shops, never repeat.
    one_offs = [
        ("UNIQUE STORE A", -45.00, date(2026, 2, 3)),
        ("UNIQUE STORE B", -88.00, date(2026, 3, 14)),
        ("ONE TIME GIFT SHOP", -200.00, date(2026, 4, 27)),
    ]
    for name, amount, d in one_offs:
        truths.append(
            GroundTruth(
                name=name,
                is_recurring=False,
                rows=[
                    {
                        "date": pd.Timestamp(d),
                        "description": name,
                        "amount": amount,
                        "account_id": "checking",
                    }
                ],
            )
        )

    # Irregular but frequent: dining out, hits many times but no period.
    dining_rows = []
    for delta in (3, 11, 18, 24, 37, 49, 58, 71, 85, 101, 119, 138):
        dining_rows.append(
            {
                "date": pd.Timestamp(start + timedelta(days=delta)),
                "description": "RANDOM CAFE",
                "amount": -rng.uniform(8.00, 35.00),
                "account_id": "checking",
            }
        )
    truths.append(
        GroundTruth(name="RANDOM CAFE", is_recurring=False, rows=dining_rows)
    )

    # Adversarial: monthly grocery shopping (real periodicity) but wildly
    # variable amounts (CV well above 0.15) → must NOT flag.
    grocery_rows = []
    for m in range(9):
        d = start + timedelta(days=30 * m)
        grocery_rows.append(
            {
                "date": pd.Timestamp(d),
                "description": "WHOLE FOODS MARKET",
                "amount": -rng.uniform(40, 300),
                "account_id": "checking",
            }
        )
    truths.append(
        GroundTruth(
            name="WHOLE FOODS MARKET",
            is_recurring=False,
            rows=grocery_rows,
        )
    )

    # Adversarial: same merchant with stable amounts but chaotic dates →
    # must NOT flag.
    chaos_dates = [4, 19, 25, 47, 62, 79, 91, 102, 130]
    chaos_rows = [
        {
            "date": pd.Timestamp(start + timedelta(days=d)),
            "description": "GAS STATION CHAOS",
            "amount": -50.00,
            "account_id": "checking",
        }
        for d in chaos_dates
    ]
    truths.append(
        GroundTruth(
            name="GAS STATION CHAOS",
            is_recurring=False,
            rows=chaos_rows,
        )
    )

    # Build the combined DataFrame.
    all_rows: list[dict[str, object]] = []
    for truth in truths:
        all_rows.extend(truth.rows)
    df = pd.DataFrame(all_rows)
    return truths, df


def _evaluate(
    detected_merchants: Sequence[str], truths: Sequence[GroundTruth]
) -> tuple[float, float, float, list[str], list[str]]:
    """Return (precision, recall, F1, false_positives, false_negatives)."""
    detected = {m.upper() for m in detected_merchants}
    expected = {t.name.upper() for t in truths if t.is_recurring}

    tp = detected & expected
    fp = detected - expected
    fn = expected - detected

    precision = len(tp) / len(detected) if detected else 0.0
    recall = len(tp) / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1, sorted(fp), sorted(fn)


# ---------------------------------------------------------------------------
# F1 ≥ 0.9
# ---------------------------------------------------------------------------


def test_recurrence_detector_f1_meets_target() -> None:
    truths, df = _generate_dataset()
    detector = RecurrenceDetector()
    charges = detector.detect(df)
    detected_merchants = [c.merchant for c in charges]

    precision, recall, f1, fp, fn = _evaluate(detected_merchants, truths)
    msg = (
        f"\nPrecision={precision:.2%}  Recall={recall:.2%}  F1={f1:.2%}\n"
        f"False positives: {fp}\nFalse negatives: {fn}\n"
        f"Detected: {sorted(detected_merchants)}"
    )
    assert f1 >= 0.9, msg


def test_recurrence_detector_precision_meets_target() -> None:
    """Precision specifically — we tolerate slightly lower recall but the
    detector must not over-flag."""
    truths, df = _generate_dataset()
    charges = RecurrenceDetector().detect(df)
    precision, _, _, fp, _ = _evaluate(
        [c.merchant for c in charges], truths
    )
    assert precision >= 0.9, f"False positives: {fp}"


def test_recurrence_detector_recall_meets_target() -> None:
    truths, df = _generate_dataset()
    charges = RecurrenceDetector().detect(df)
    _, recall, _, _, fn = _evaluate(
        [c.merchant for c in charges], truths
    )
    assert recall >= 0.85, f"False negatives: {fn}"


@pytest.mark.parametrize(
    "expected_merchant",
    [
        "NETFLIX.COM",
        "SPOTIFY USA",
        "DISNEY PLUS",
        "GREYSTONE PROPERTY RENT",
        "ACME CORP PAYROLL",
    ],
)
def test_individual_recurring_merchants_caught(
    expected_merchant: str,
) -> None:
    _, df = _generate_dataset()
    charges = RecurrenceDetector().detect(df)
    merchants = {c.merchant.upper() for c in charges}
    assert expected_merchant.upper() in merchants


def test_adversarial_merchants_not_flagged() -> None:
    """Stable-period-but-wild-amount and stable-amount-but-chaotic-date
    merchants must NOT be classified as recurring."""
    _, df = _generate_dataset()
    charges = RecurrenceDetector().detect(df)
    merchants = {c.merchant.upper() for c in charges}
    for adversary in ("WHOLE FOODS MARKET", "GAS STATION CHAOS", "RANDOM CAFE"):
        assert adversary not in merchants, (
            f"{adversary} was wrongly classified as recurring: {merchants}"
        )
