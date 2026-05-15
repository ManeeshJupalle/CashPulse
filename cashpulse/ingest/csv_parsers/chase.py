"""Chase CSV parsers.

Chase ships two distinct CSV layouts depending on the account type:

* **Checking / savings** — columns:
  ``Details, Posting Date, Description, Amount, Type, Balance, Check or Slip #``

* **Credit card** — columns:
  ``Transaction Date, Post Date, Description, Category, Type, Amount, Memo``

Both put a signed value in the ``Amount`` column (negative = outflow), so
sign normalisation is a no-op. Dates are in ``MM/DD/YYYY``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cashpulse.ingest.base_parser import BankParser
from cashpulse.ingest.csv_parsers._common import (
    column_overlap_score,
    find_column,
    header_set,
    parse_amount_series,
    parse_dates,
    parse_optional_amount_series,
)


class ChaseCheckingParser(BankParser):
    """Parser for Chase checking and savings CSV exports."""

    name = "chase-checking"

    _REQUIRED = ("details", "posting date", "description", "amount", "type")
    _OPTIONAL = ("balance", "check or slip #")

    def detect(self, df: pd.DataFrame) -> float:
        headers = header_set(df)
        # The "Details" column with values like DEBIT/CREDIT is Chase-specific
        # for checking. A bare "Type" column without "Details" is more like
        # the credit card export.
        if "details" not in headers:
            return 0.0
        return column_overlap_score(headers, self._REQUIRED, self._OPTIONAL)

    def normalize(
        self,
        df: pd.DataFrame,
        *,
        source_file: str | Path,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        date_col = find_column(df, "Posting Date")
        desc_col = find_column(df, "Description")
        amount_col = find_column(df, "Amount")
        type_col = find_column(df, "Type")
        balance_col = find_column(df, "Balance", required=False)

        out = pd.DataFrame(
            {
                "date": parse_dates(df[date_col]),
                "description": df[desc_col].astype("string").str.strip(),
                "amount": parse_amount_series(df[amount_col]),
                "account_id": account_id or self.name,
                "source_file": source_file,
                "raw_category": (
                    df[type_col].astype("string").str.strip().replace({"": None})
                ),
            }
        )
        if balance_col is not None:
            out["balance"] = parse_optional_amount_series(df[balance_col])
        return out


class ChaseCreditCardParser(BankParser):
    """Parser for Chase credit-card CSV exports."""

    name = "chase-credit"

    _REQUIRED = (
        "transaction date",
        "post date",
        "description",
        "category",
        "type",
        "amount",
    )
    _OPTIONAL = ("memo",)

    def detect(self, df: pd.DataFrame) -> float:
        headers = header_set(df)
        # Credit-card exports lack "details" and lack "balance".
        if "details" in headers or "balance" in headers:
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
        amount_col = find_column(df, "Amount")
        category_col = find_column(df, "Category", required=False)

        return pd.DataFrame(
            {
                "date": parse_dates(df[date_col]),
                "description": df[desc_col].astype("string").str.strip(),
                "amount": parse_amount_series(df[amount_col]),
                "account_id": account_id or self.name,
                "source_file": source_file,
                "raw_category": (
                    df[category_col].astype("string").str.strip().replace({"": None})
                    if category_col is not None
                    else None
                ),
            }
        )


__all__ = ["ChaseCheckingParser", "ChaseCreditCardParser"]
