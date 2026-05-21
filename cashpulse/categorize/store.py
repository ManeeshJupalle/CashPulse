"""SQLite persistence for categorizer output.

A :class:`CategorizationStore` reads transactions from the existing
:class:`~cashpulse.db.store.TransactionStore` and writes (one row per
transaction) to the ``transaction_categories`` table.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import pandas as pd

from cashpulse.categorize.classifier import (
    ClassificationResult,
    ClassificationSource,
)
from cashpulse.db.schema import init_statements

logger = logging.getLogger(__name__)


class CategorizationStore:
    """Reads transactions and persists per-transaction category labels."""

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

    def fetch_transactions(self) -> pd.DataFrame:
        """Return every transaction with its ``id`` column for joining."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT id, date, description, amount, balance, account_id, "
                "source_file, raw_category FROM transactions "
                "ORDER BY date ASC, id ASC",
                conn,
            )
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def fetch_categorized(self) -> pd.DataFrame:
        """Return transactions joined with their stored categorisation."""
        return self.fetch_categorized_with_features()

    def fetch_categorized_with_features(self) -> pd.DataFrame:
        """Return categorised transactions plus Phase 3 feature flags."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    t.id            AS transaction_id,
                    t.date          AS date,
                    t.description   AS description,
                    t.amount        AS amount,
                    t.balance       AS balance,
                    t.account_id    AS account_id,
                    t.source_file   AS source_file,
                    t.raw_category  AS raw_category,
                    c.category      AS category,
                    c.subcategory   AS subcategory,
                    c.confidence    AS confidence,
                    c.source        AS classifier_source,
                    c.normalized_merchant AS normalized_merchant,
                    c.needs_review  AS needs_review,
                    tf.is_recurring AS is_recurring
                FROM transactions t
                LEFT JOIN transaction_categories c
                  ON c.transaction_id = t.id
                LEFT JOIN transaction_features tf
                  ON tf.transaction_id = t.id
                ORDER BY t.date ASC, t.id ASC
                """,
                conn,
            )
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            if "needs_review" in df.columns:
                df["needs_review"] = df["needs_review"].fillna(0).astype(bool)
            if "is_recurring" in df.columns:
                df["is_recurring"] = df["is_recurring"].fillna(0).astype(bool)
        return df

    def count_categorized(self) -> int:
        """Number of rows currently in ``transaction_categories``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM transaction_categories"
            ).fetchone()
        return int(row["n"])

    def count_needs_review(self) -> int:
        """Number of categorisations flagged for user review."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM transaction_categories WHERE needs_review = 1"
            ).fetchone()
        return int(row["n"])

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def upsert_classification(
        self, transaction_id: int, result: ClassificationResult
    ) -> None:
        """Persist one classification, replacing any prior row for the txn."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO transaction_categories (
                    transaction_id, category, subcategory, confidence,
                    source, normalized_merchant, needs_review, classified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(transaction_id) DO UPDATE SET
                    category = excluded.category,
                    subcategory = excluded.subcategory,
                    confidence = excluded.confidence,
                    source = excluded.source,
                    normalized_merchant = excluded.normalized_merchant,
                    needs_review = excluded.needs_review,
                    classified_at = excluded.classified_at
                """,
                (
                    transaction_id,
                    result.label.category,
                    result.label.subcategory,
                    float(result.confidence),
                    result.source.value,
                    result.normalized_merchant or None,
                    1 if result.needs_review else 0,
                ),
            )
            conn.commit()

    def upsert_many(
        self,
        rows: list[tuple[int, ClassificationResult]],
    ) -> int:
        """Persist a batch of classifications. Returns the number written."""
        if not rows:
            return 0
        payload = [
            (
                txn_id,
                result.label.category,
                result.label.subcategory,
                float(result.confidence),
                result.source.value,
                result.normalized_merchant or None,
                1 if result.needs_review else 0,
            )
            for txn_id, result in rows
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO transaction_categories (
                    transaction_id, category, subcategory, confidence,
                    source, normalized_merchant, needs_review, classified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(transaction_id) DO UPDATE SET
                    category = excluded.category,
                    subcategory = excluded.subcategory,
                    confidence = excluded.confidence,
                    source = excluded.source,
                    normalized_merchant = excluded.normalized_merchant,
                    needs_review = excluded.needs_review,
                    classified_at = excluded.classified_at
                """,
                payload,
            )
            conn.commit()
        return len(payload)

    def clear(self) -> int:
        """Delete every row from ``transaction_categories``. Returns deleted count."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM transaction_categories")
            conn.commit()
        return cursor.rowcount

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def category_distribution(self) -> pd.DataFrame:
        """Return ``(category, subcategory, n_transactions, total_spend)``."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    c.category,
                    c.subcategory,
                    COUNT(*) AS n_transactions,
                    SUM(t.amount) AS total_amount
                FROM transaction_categories c
                JOIN transactions t ON t.id = c.transaction_id
                GROUP BY c.category, c.subcategory
                ORDER BY n_transactions DESC
                """,
                conn,
            )
        return df

    def source_distribution(self) -> dict[ClassificationSource, int]:
        """How many transactions did each stage classify?"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source, COUNT(*) AS n FROM transaction_categories "
                "GROUP BY source"
            ).fetchall()
        out: dict[ClassificationSource, int] = {}
        for row in rows:
            try:
                src = ClassificationSource(row["source"])
            except ValueError:
                continue
            out[src] = int(row["n"])
        return out


__all__ = ["CategorizationStore"]
