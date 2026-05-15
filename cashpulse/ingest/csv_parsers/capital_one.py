"""Capital One CSV parser.

Capital One exports use separate ``Debit`` and ``Credit`` columns instead of
a single signed amount::

    Transaction Date,Posted Date,Card No.,Description,Category,Debit,Credit
    2026-04-23,2026-04-24,1234,"WHOLE FOODS MARKET",Groceries,78.42,
    2026-04-22,2026-04-22,1234,"ACME CORP PAYROLL",Income,,2500.00

Exactly one of ``Debit`` or ``Credit`` is populated per row. We translate
``Debit`` to a negative ``amount`` and ``Credit`` to a positive one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cashpulse.ingest.base_parser import BankParser
from cashpulse.ingest.csv_parsers._common import (
    column_overlap_score,
    find_column,
    header_set,
    parse_dates,
    parse_optional_amount_series,
)


class CapitalOneParser(BankParser):
    """Parser for Capital One credit-card and bank-account CSV exports."""

    name = "capital-one"

    _REQUIRED = (
        "transaction date",
        "posted date",
        "description",
        "debit",
        "credit",
    )
    _OPTIONAL = ("card no.", "category")

    def detect(self, df: pd.DataFrame) -> float:
        headers = header_set(df)
        # The combination of separate Debit + Credit columns is the giveaway.
        if not {"debit", "credit"}.issubset(headers):
            return 0.0
        return column_overlap_score(headers, self._REQUIRED, self._OPTIONAL)

    def normalize(
        self,
        df: pd.DataFrame,
        *,
        source_file: str | Path,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        date_col = find_column(df, "Transaction Date")
        desc_col = find_column(df, "Description")
        debit_col = find_column(df, "Debit")
        credit_col = find_column(df, "Credit")
        category_col = find_column(df, "Category", required=False)
        card_col = find_column(df, "Card No.", required=False)

        debits = parse_optional_amount_series(df[debit_col]).fillna(0.0)
        credits = parse_optional_amount_series(df[credit_col]).fillna(0.0)
        amount = credits - debits

        # If the user didn't pass an account_id, pin it to the card number
        # (last 4) so multiple Capital One files stay distinguishable.
        if account_id is None and card_col is not None:
            card_values = df[card_col].dropna().astype("string").str.strip()
            unique_cards = sorted(set(card_values))
            if len(unique_cards) == 1 and unique_cards[0]:
                account_id = f"{self.name}-{unique_cards[0][-4:]}"

        return pd.DataFrame(
            {
                "date": parse_dates(df[date_col]),
                "description": df[desc_col].astype("string").str.strip(),
                "amount": amount,
                "account_id": account_id or self.name,
                "source_file": source_file,
                "raw_category": (
                    df[category_col].astype("string").str.strip().replace({"": None})
                    if category_col is not None
                    else None
                ),
            }
        )


__all__ = ["CapitalOneParser"]
