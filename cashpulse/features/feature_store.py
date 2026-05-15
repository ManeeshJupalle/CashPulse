"""SQLite persistence for Phase 3 features.

Four tables share the existing CashPulse database file:

* ``transaction_features`` — one row per transaction with calendar /
  recurrence / merchant-frequency / amount-zscore features.
* ``daily_features`` — one row per calendar day with rolling-window
  features and a JSON-encoded per-category share map.
* ``recurring_charges`` — one row per detected ``(account, merchant)``
  recurring stream, with price-history JSON.
* ``payday_patterns`` — one row per account with the detected income
  cadence.

The store is idempotent: re-running ``featurize`` overwrites the relevant
rows so the on-disk view always matches the most recent computation.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from cashpulse.db.schema import init_statements
from cashpulse.features.payday_detector import PaydayPattern, PaydayPatternType
from cashpulse.features.recurrence_detector import (
    RecurringCharge,
    RecurringTrend,
)
from cashpulse.features.rolling_features import (
    TOP_LEVEL_CATEGORIES,
    _share_column_name,
)
from cashpulse.features.transaction_features import PER_TRANSACTION_COLUMNS

logger = logging.getLogger(__name__)


# Columns the ``daily_features`` table holds explicitly (everything else
# goes into ``category_shares_json``).
_DAILY_COLUMNS: tuple[str, ...] = (
    "daily_net_cashflow",
    "daily_spend",
    "daily_income",
    "rolling_spend_7d",
    "rolling_spend_14d",
    "rolling_spend_30d",
    "rolling_income_7d",
    "rolling_income_14d",
    "rolling_income_30d",
    "rolling_balance_trend_7d",
    "rolling_balance_trend_14d",
    "rolling_balance_trend_30d",
    "spend_velocity",
    "burn_rate_acceleration",
    "savings_rate_30d",
    "subscription_burden_ratio",
    "emergency_runway_days",
    "income_regularity_score",
    "balance",
)


class FeatureStore:
    """SQLite-backed read/write for every Phase 3 feature table."""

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
    # Per-transaction features
    # ------------------------------------------------------------------

    def save_transaction_features(self, features_df: pd.DataFrame) -> int:
        """Persist per-transaction features.

        Args:
            features_df: Must contain ``transaction_id`` plus every column
                in :data:`PER_TRANSACTION_COLUMNS`.

        Returns:
            Number of rows written.

        Raises:
            ValueError: If required columns are missing.
        """
        if features_df.empty:
            return 0
        required = {"transaction_id", *PER_TRANSACTION_COLUMNS}
        missing = required - set(features_df.columns)
        if missing:
            msg = f"features_df is missing columns: {sorted(missing)}"
            raise ValueError(msg)

        cols = [
            "transaction_id",
            "day_of_week",
            "day_of_month",
            "week_of_year",
            "month",
            "is_weekend",
            "is_payday_proximity",
            "is_recurring",
            "merchant_frequency",
            "amount_zscore",
            "time_since_last_same_merchant",
        ]
        rows = [
            (
                int(row.transaction_id),  # type: ignore[arg-type]
                int(row.day_of_week),  # type: ignore[arg-type]
                int(row.day_of_month),  # type: ignore[arg-type]
                int(row.week_of_year),  # type: ignore[arg-type]
                int(row.month),  # type: ignore[arg-type]
                1 if bool(row.is_weekend) else 0,
                int(row.is_payday_proximity),  # type: ignore[arg-type]
                1 if bool(row.is_recurring) else 0,
                int(row.merchant_frequency),  # type: ignore[arg-type]
                float(row.amount_zscore),  # type: ignore[arg-type]
                int(row.time_since_last_same_merchant),  # type: ignore[arg-type]
            )
            for row in features_df[cols].itertuples(index=False)
        ]

        placeholders = ", ".join(["?"] * len(cols))
        col_list = ", ".join(cols)
        update_set = ", ".join(
            f"{c} = excluded.{c}" for c in cols if c != "transaction_id"
        )
        with self._connect() as conn:
            conn.executemany(
                f"""
                INSERT INTO transaction_features ({col_list}, computed_at)
                VALUES ({placeholders}, datetime('now'))
                ON CONFLICT(transaction_id) DO UPDATE SET
                    {update_set},
                    computed_at = excluded.computed_at
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def fetch_transaction_features(self) -> pd.DataFrame:
        """Return every persisted per-transaction feature row."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM transaction_features ORDER BY transaction_id",
                conn,
            )
        return df

    def count_transaction_features(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM transaction_features"
            ).fetchone()
        return int(row["n"])

    # ------------------------------------------------------------------
    # Daily features
    # ------------------------------------------------------------------

    def save_daily_features(self, daily_df: pd.DataFrame) -> int:
        """Persist the per-day rolling-window features.

        Replaces the entire ``daily_features`` table on every call (the
        rolling features are cheap to recompute and depend on every prior
        transaction).
        """
        if daily_df.empty:
            return 0
        rows: list[tuple[object, ...]] = []
        for idx, row in daily_df.iterrows():
            shares: dict[str, float] = {}
            for cat in TOP_LEVEL_CATEGORIES:
                col = _share_column_name(cat, 30)
                if col in daily_df.columns:
                    shares[cat] = float(row[col])
            payload = tuple(
                None
                if pd.isna(row[col])
                else float(row[col])
                for col in _DAILY_COLUMNS
            )
            rows.append(
                (
                    _iso_date(idx),
                    *payload,
                    json.dumps(shares),
                )
            )

        with self._connect() as conn:
            conn.execute("DELETE FROM daily_features")
            placeholders = ", ".join(["?"] * (2 + len(_DAILY_COLUMNS)))
            cols_sql = ", ".join(("date", *_DAILY_COLUMNS, "category_shares_json"))
            conn.executemany(
                f"""
                INSERT INTO daily_features ({cols_sql}, computed_at)
                VALUES ({placeholders}, datetime('now'))
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def fetch_daily_features(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM daily_features ORDER BY date",
                conn,
            )
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        # Re-hydrate per-category share columns from the JSON blob so the
        # frame round-trips with the original column shape.
        for row_idx, payload in df["category_shares_json"].items():
            shares = json.loads(payload) if payload else {}
            for cat in TOP_LEVEL_CATEGORIES:
                col = _share_column_name(cat, 30)
                df.at[row_idx, col] = float(shares.get(cat, 0.0))
        df = df.drop(columns=["category_shares_json"])
        return df

    # ------------------------------------------------------------------
    # Recurring charges
    # ------------------------------------------------------------------

    def save_recurring_charges(
        self, charges: Iterable[RecurringCharge]
    ) -> int:
        """Replace the ``recurring_charges`` table with ``charges``."""
        rows = [_charge_to_row(c) for c in charges]
        with self._connect() as conn:
            conn.execute("DELETE FROM recurring_charges")
            if rows:
                conn.executemany(
                    """
                    INSERT INTO recurring_charges (
                        account_id, merchant, category, subcategory,
                        amount, period_days, period_label, confidence,
                        amount_cv, trend, next_expected_date,
                        price_history_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
        return len(rows)

    def fetch_recurring_charges(self) -> list[RecurringCharge]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM recurring_charges ORDER BY account_id, merchant"
            ).fetchall()
        return [_row_to_charge(r) for r in rows]

    # ------------------------------------------------------------------
    # Payday patterns
    # ------------------------------------------------------------------

    def save_payday_patterns(
        self, patterns: Iterable[PaydayPattern]
    ) -> int:
        """Upsert one ``payday_patterns`` row per account."""
        rows = [_pattern_to_row(p) for p in patterns]
        with self._connect() as conn:
            conn.execute("DELETE FROM payday_patterns")
            if rows:
                conn.executemany(
                    """
                    INSERT INTO payday_patterns (
                        account_id, pattern, typical_days_json,
                        average_amount, median_interval_days, confidence,
                        next_payday, payday_dates_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
        return len(rows)

    def fetch_payday_patterns(self) -> list[PaydayPattern]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM payday_patterns ORDER BY account_id"
            ).fetchall()
        return [_row_to_pattern(r) for r in rows]


# ----------------------------------------------------------------------------
# Serialization helpers
# ----------------------------------------------------------------------------


def _iso_date(value: object) -> str:
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.isoformat()
    return pd.Timestamp(value).strftime("%Y-%m-%d")  # type: ignore[arg-type]


def _charge_to_row(charge: RecurringCharge) -> tuple[object, ...]:
    price_history = [[d.isoformat(), float(a)] for d, a in charge.price_history]
    next_expected = (
        charge.next_expected_date.isoformat()
        if charge.next_expected_date
        else None
    )
    return (
        charge.account_id,
        charge.merchant,
        charge.category,
        charge.subcategory,
        float(charge.amount),
        int(charge.period_days),
        charge.period_label,
        float(charge.confidence),
        float(charge.amount_cv),
        charge.trend.value,
        next_expected,
        json.dumps(price_history),
    )


def _row_to_charge(row: sqlite3.Row) -> RecurringCharge:
    raw_history = json.loads(row["price_history_json"] or "[]")
    price_history = tuple(
        (date.fromisoformat(d), float(a)) for d, a in raw_history
    )
    next_expected = (
        date.fromisoformat(row["next_expected_date"])
        if row["next_expected_date"]
        else None
    )
    try:
        trend = RecurringTrend(row["trend"])
    except ValueError:
        trend = RecurringTrend.STABLE
    return RecurringCharge(
        merchant=row["merchant"],
        account_id=row["account_id"],
        category=row["category"],
        subcategory=row["subcategory"],
        amount=float(row["amount"]),
        period_days=int(row["period_days"]),
        period_label=row["period_label"],
        confidence=float(row["confidence"]),
        amount_cv=float(row["amount_cv"]),
        price_history=price_history,
        trend=trend,
        next_expected_date=next_expected,
    )


def _pattern_to_row(pattern: PaydayPattern) -> tuple[object, ...]:
    payday_dates = [d.isoformat() for d in pattern.payday_dates]
    return (
        pattern.account_id,
        pattern.pattern.value,
        json.dumps(list(pattern.typical_days_of_month)),
        float(pattern.average_amount),
        float(pattern.median_interval_days),
        float(pattern.confidence),
        pattern.next_payday.isoformat() if pattern.next_payday else None,
        json.dumps(payday_dates),
    )


def _row_to_pattern(row: sqlite3.Row) -> PaydayPattern:
    typical_days = tuple(json.loads(row["typical_days_json"] or "[]"))
    payday_dates = tuple(
        date.fromisoformat(d)
        for d in json.loads(row["payday_dates_json"] or "[]")
    )
    next_payday = (
        date.fromisoformat(row["next_payday"]) if row["next_payday"] else None
    )
    try:
        ptype = PaydayPatternType(row["pattern"])
    except ValueError:
        ptype = PaydayPatternType.IRREGULAR
    return PaydayPattern(
        account_id=row["account_id"],
        pattern=ptype,
        typical_days_of_month=typical_days,
        average_amount=float(row["average_amount"]),
        median_interval_days=float(row["median_interval_days"]),
        confidence=float(row["confidence"]),
        next_payday=next_payday,
        payday_dates=payday_dates,
    )


__all__ = ["FeatureStore"]
