"""Thin SQLite wrapper for transactions.

Idiomatic usage::

    store = TransactionStore(config.database_path)
    inserted = store.insert_transactions(unified_df)
    every_row = store.get_all_transactions()

The store is intentionally minimal — it covers the Phase 1 needs (insert,
count, read-all) and nothing more. Later phases will add feature-store and
categorisation tables alongside it.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from cashpulse.db.schema import init_statements
from cashpulse.ingest.base_parser import UNIFIED_COLUMNS, validate_unified

logger = logging.getLogger(__name__)


class TransactionStore:
    """Persists unified-schema transactions to a local SQLite database.

    Args:
        db_path: Path to the SQLite file. Parent directories are created
            on first use.

    Example:
        >>> store = TransactionStore(Path("./test.db"))
        >>> store.insert_transactions(unified_df)
        58
        >>> store.count()
        58
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialise(self) -> None:
        with self._connect() as conn:
            for stmt in init_statements():
                conn.execute(stmt)
            conn.commit()

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the total number of transactions stored."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()
        return int(row["n"])

    def get_all_transactions(self) -> pd.DataFrame:
        """Return every transaction in the store as a unified-schema DataFrame.

        The output is sorted by ``date`` ascending.
        """
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT date, description, amount, balance, account_id, "
                "source_file, raw_category FROM transactions ORDER BY date ASC",
                conn,
            )
        if df.empty:
            return self._empty_unified()
        df["date"] = pd.to_datetime(df["date"])
        df["raw_category"] = df["raw_category"].where(  # type: ignore[call-overload]
            df["raw_category"].notna(), None
        )
        return df[list(UNIFIED_COLUMNS)]

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def insert_transactions(self, df: pd.DataFrame) -> int:
        """Insert rows into the ``transactions`` table.

        Uses ``INSERT OR IGNORE`` so re-running ``scan`` over the same data
        is idempotent — exact duplicates (by the unique key
        ``(date, amount, description, account_id)``) are skipped silently.

        Args:
            df: Unified-schema DataFrame.

        Returns:
            The number of new rows actually inserted (i.e. excluding rows
            rejected by the unique constraint).

        Raises:
            SchemaError: If ``df`` doesn't conform to the unified schema.
        """
        validate_unified(df)
        if df.empty:
            return 0

        rows = self._rows_for_insert(df)
        with self._connect() as conn:
            before = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
            conn.executemany(
                """
                INSERT OR IGNORE INTO transactions
                    (date, description, amount, balance, account_id,
                     source_file, raw_category)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            after = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        inserted = int(after - before)
        logger.info(
            "Inserted %d of %d rows (%d ignored as exact duplicates)",
            inserted,
            len(df),
            len(df) - inserted,
        )
        return inserted

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _rows_for_insert(df: pd.DataFrame) -> list[tuple[object, ...]]:
        rows: list[tuple[object, ...]] = []
        for row in df.itertuples(index=False):
            raw_balance: object = row.balance
            balance: float | None = (
                None if pd.isna(raw_balance) else float(raw_balance)  # type: ignore[arg-type]
            )
            raw_category: object = row.raw_category
            cat_str: str | None
            if raw_category is None or (
                isinstance(raw_category, float) and np.isnan(raw_category)
            ):
                cat_str = None
            else:
                cat_str = str(raw_category)
            rows.append(
                (
                    pd.Timestamp(row.date).strftime("%Y-%m-%d"),  # type: ignore[arg-type]
                    str(row.description),
                    float(row.amount),  # type: ignore[arg-type]
                    balance,
                    str(row.account_id),
                    str(row.source_file),
                    cat_str,
                )
            )
        return rows

    @staticmethod
    def _empty_unified() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": pd.Series([], dtype="datetime64[ns]"),
                "description": pd.Series([], dtype="object"),
                "amount": pd.Series([], dtype="float64"),
                "balance": pd.Series([], dtype="float64"),
                "account_id": pd.Series([], dtype="object"),
                "source_file": pd.Series([], dtype="object"),
                "raw_category": pd.Series([], dtype="object"),
            }
        )


__all__ = ["TransactionStore"]
