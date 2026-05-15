"""Bank of America checking-account CSV parser.

BoA's simple per-transaction export looks like::

    Date,Description,Amount,Running Bal.
    04/02/2026,"WALMART SUPERCENTER 1234","-45.10","2454.90"

Amounts are signed (negative for debits). Some exports use Unicode minus
(U+2212) rather than ASCII ``-``; :func:`parse_amount_series` handles both.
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


class BankOfAmericaCheckingParser(BankParser):
    """Parser for Bank of America per-account CSV exports."""

    name = "bofa-checking"

    _REQUIRED = ("date", "description", "amount")
    _OPTIONAL = ("running bal.", "running balance")

    def detect(self, df: pd.DataFrame) -> float:
        headers = header_set(df)
        # Disambiguate from generic four-column CSVs by requiring the
        # idiosyncratic "Running Bal." label.
        if not headers.intersection({"running bal.", "running balance"}):
            return 0.0
        score = column_overlap_score(headers, self._REQUIRED, self._OPTIONAL)
        # Veto if "Posting Date" is present — that signals Chase, not BoA.
        if "posting date" in headers:
            return 0.0
        return score

    def normalize(
        self,
        df: pd.DataFrame,
        *,
        source_file: str | Path,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        date_col = find_column(df, "Date")
        desc_col = find_column(df, "Description")
        amount_col = find_column(df, "Amount")
        balance_col = find_column(
            df, "Running Bal.", "Running Balance", required=False
        )

        out = pd.DataFrame(
            {
                "date": parse_dates(df[date_col]),
                "description": df[desc_col].astype("string").str.strip(),
                "amount": parse_amount_series(df[amount_col]),
                "account_id": account_id or self.name,
                "source_file": source_file,
                "raw_category": None,
            }
        )
        if balance_col is not None:
            out["balance"] = parse_optional_amount_series(df[balance_col])
        return out


__all__ = ["BankOfAmericaCheckingParser"]
