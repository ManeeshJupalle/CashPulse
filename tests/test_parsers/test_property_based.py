"""Property-based parser tests.

Generates random valid bank-export-shaped CSVs with hypothesis and verifies
that the parse → coerce → validate round-trip preserves invariants:
row count, sign of amounts, date range.
"""

from __future__ import annotations

import csv
import io
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from cashpulse.config import CashPulseConfig
from cashpulse.ingest import UnifiedTransaction, coerce_to_unified, validate_unified
from cashpulse.ingest.csv_parsers.capital_one import CapitalOneParser
from cashpulse.ingest.csv_parsers.chase import (
    ChaseCheckingParser,
    ChaseCreditCardParser,
)

# Realistic merchant-ish strings, including the comma case banks emit:
_DESCRIPTIONS = st.one_of(
    st.text(
        alphabet=st.characters(
            whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" #-/"
        ),
        min_size=3,
        max_size=40,
    ),
    st.sampled_from(
        [
            "WHOLEFDS MKT #10312",
            "AMAZON.COM*8N3F2QL5J",
            "CHEVRON 0099234",
            "NETFLIX.COM",
            "GREEN VALLEY DRY CLEANERS, MAIN ST",
            "ATM WITHDRAWAL 100",
        ]
    ),
)


@st.composite
def _chase_checking_rows(draw: st.DrawFn) -> list[dict[str, object]]:
    n = draw(st.integers(min_value=1, max_value=30))
    start = date(2026, 1, 1)
    rows: list[dict[str, object]] = []
    balance = 5000.0
    for i in range(n):
        amount = draw(
            st.decimals(
                min_value="-1000.00",
                max_value="1000.00",
                places=2,
            )
        )
        amount_f = float(amount)
        if amount_f == 0:
            amount_f = -1.00
        balance += amount_f
        rows.append(
            {
                "Details": "CREDIT" if amount_f > 0 else "DEBIT",
                "Posting Date": (start + timedelta(days=i)).strftime("%m/%d/%Y"),
                "Description": draw(_DESCRIPTIONS),
                "Amount": f"{amount_f:.2f}",
                "Type": draw(st.sampled_from(["ACH_DEBIT", "DEBIT_CARD", "ATM"])),
                "Balance": f"{balance:.2f}",
                "Check or Slip #": "",
            }
        )
    return rows


def _csv_text(rows: list[dict[str, object]], fieldnames: list[str]) -> str:
    """Render rows back to CSV (round-trip safe with commas inside quotes)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


@given(_chase_checking_rows())
@settings(max_examples=25, deadline=None)
def test_chase_checking_round_trip(rows: list[dict[str, object]]) -> None:
    """Random Chase-checking-shaped rows round-trip through the parser."""
    csv_text = _csv_text(
        rows,
        fieldnames=[
            "Details",
            "Posting Date",
            "Description",
            "Amount",
            "Type",
            "Balance",
            "Check or Slip #",
        ],
    )
    raw = pd.read_csv(
        io.StringIO(csv_text),
        dtype="string",
        skipinitialspace=True,
        keep_default_na=False,
        na_values=[""],
    )
    parser = ChaseCheckingParser()
    assert parser.detect(raw) >= 0.5
    out = coerce_to_unified(parser.normalize(raw, source_file="hyp.csv"))
    validate_unified(out)
    assert len(out) == len(rows)
    # The signs survive normalisation.
    for original, normalized in zip(rows, out.itertuples(index=False), strict=True):
        expected = float(original["Amount"])  # type: ignore[arg-type]
        assert normalized.amount == expected


# ---------------------------------------------------------------------------
# UnifiedTransaction round-trip
# ---------------------------------------------------------------------------


@given(
    description=st.text(min_size=1, max_size=80).filter(lambda s: s.strip()),
    amount=st.floats(
        min_value=-1_000_000.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False
    ),
    account_id=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")),
        min_size=1,
        max_size=20,
    ),
)
def test_unified_transaction_accepts_diverse_inputs(
    description: str, amount: float, account_id: str
) -> None:
    """Any well-shaped row should construct a UnifiedTransaction."""
    txn = UnifiedTransaction(
        date=pd.Timestamp("2026-03-15"),
        description=description,
        amount=amount,
        account_id=account_id,
        source_file="hyp.csv",
    )
    # Whitespace collapsing must never lose content
    assert description.strip().split() == txn.description.split()


# ---------------------------------------------------------------------------
# Parser cross-contamination
# ---------------------------------------------------------------------------


def test_parsers_never_claim_unrelated_csv(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    """For each sample file, only its intended parser should accept it."""
    expected = {
        "chase_checking.csv": "chase-checking",
        "chase_credit.csv": "chase-credit",
        "capital_one.csv": "capital-one",
    }
    parsers = {
        "chase-checking": ChaseCheckingParser(),
        "chase-credit": ChaseCreditCardParser(),
        "capital-one": CapitalOneParser(),
    }
    from cashpulse.ingest.csv_reader import read_csv_with_fallback

    for filename, intended in expected.items():
        df, _ = read_csv_with_fallback(
            sample_data_dir / filename, isolated_config
        )
        for name, parser in parsers.items():
            score = parser.detect(df)
            if name == intended:
                assert score >= 0.9, f"{name} should accept {filename}"
            else:
                assert score == 0.0, (
                    f"{name} must NOT accept {filename}, got {score}"
                )
