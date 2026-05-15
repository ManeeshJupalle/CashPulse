"""Per-transaction feature extraction.

Adds the columns listed in the Phase 3 architecture spec to every row:

================================ =========================================
Column                            Description
================================ =========================================
``day_of_week``                   0–6 (Mon–Sun)
``day_of_month``                  1–31
``week_of_year``                  1–53 (ISO week)
``month``                         1–12
``is_weekend``                    Boolean (Sat / Sun)
``is_payday_proximity``           Signed days to nearest payday for the
                                  transaction's account
``is_recurring``                  Boolean — does this merchant recur?
``merchant_frequency``            How many times this normalised merchant
                                  has appeared in the user's history
``amount_zscore``                 Z-score of the amount inside its
                                  ``(category, sign)`` bucket
``time_since_last_same_merchant`` Days since the previous transaction at
                                  this merchant (-1 for the first one)
================================ =========================================
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.features.payday_detector import (
    PaydayPattern,
    days_to_nearest_payday,
)
from cashpulse.features.recurrence_detector import RecurringCharge

PER_TRANSACTION_COLUMNS: tuple[str, ...] = (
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
)


@dataclass(frozen=True, slots=True)
class _PaydayLookup:
    """Per-account payday-date arrays for fast proximity lookup."""

    by_account: dict[str, tuple[pd.Timestamp, ...]]

    @classmethod
    def from_patterns(
        cls, patterns: Sequence[PaydayPattern]
    ) -> _PaydayLookup:
        by_account: dict[str, tuple[pd.Timestamp, ...]] = {}
        for pattern in patterns:
            by_account[pattern.account_id] = tuple(
                pd.Timestamp(d) for d in pattern.payday_dates
            )
        return cls(by_account=by_account)

    def days_to_payday(self, *, account_id: str, txn_date: pd.Timestamp) -> int:
        paydays = self.by_account.get(account_id, ())
        if not paydays:
            return int(np.iinfo(np.int64).max)
        target = txn_date.date()
        return days_to_nearest_payday(target, [p.date() for p in paydays])


class TransactionFeaturizer:
    """Adds per-transaction features to a unified-schema transactions frame.

    Args:
        normalizer: Used to canonicalise descriptions for merchant
            grouping. Defaults to a fresh :class:`MerchantNormalizer`.
        payday_patterns: Output from :class:`PaydayDetector.detect`. Used
            to populate ``is_payday_proximity``. Pass an empty sequence to
            disable proximity (every row will get a sentinel).
        recurring_charges: Output from
            :class:`RecurrenceDetector.detect`. Used to populate
            ``is_recurring``.
    """

    def __init__(
        self,
        *,
        normalizer: MerchantNormalizer | None = None,
        payday_patterns: Sequence[PaydayPattern] = (),
        recurring_charges: Sequence[RecurringCharge] = (),
    ) -> None:
        self.normalizer = normalizer or MerchantNormalizer()
        self._payday_lookup = _PaydayLookup.from_patterns(payday_patterns)
        self._recurring_keys: set[tuple[str, str]] = {
            (charge.account_id, charge.merchant) for charge in recurring_charges
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def featurize(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Return ``transactions`` with per-transaction feature columns added.

        The original columns are preserved. Order of rows is preserved.

        Args:
            transactions: Unified-schema DataFrame, optionally already
                joined with ``(category, subcategory)`` from Phase 2.

        Returns:
            A new DataFrame with the columns in
            :data:`PER_TRANSACTION_COLUMNS` appended.

        Raises:
            ValueError: If required input columns are missing.
        """
        required = {"date", "description", "amount", "account_id"}
        missing = required - set(transactions.columns)
        if missing:
            msg = f"transactions is missing columns: {sorted(missing)}"
            raise ValueError(msg)
        if transactions.empty:
            return transactions.assign(
                **{col: pd.Series(dtype="float64") for col in PER_TRANSACTION_COLUMNS}
            )

        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["normalized_merchant"] = df["description"].map(self.normalizer.normalize)

        # Calendar features.
        df["day_of_week"] = df["date"].dt.dayofweek.astype("int64")
        df["day_of_month"] = df["date"].dt.day.astype("int64")
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int64")
        df["month"] = df["date"].dt.month.astype("int64")
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype("bool")

        # Payday proximity.
        df["is_payday_proximity"] = [
            self._payday_lookup.days_to_payday(
                account_id=str(row.account_id),
                txn_date=pd.Timestamp(row.date),  # type: ignore[arg-type]
            )
            for row in df.itertuples(index=False)
        ]

        # Recurrence flag.
        df["is_recurring"] = [
            (str(row.account_id), str(row.normalized_merchant))
            in self._recurring_keys
            for row in df.itertuples(index=False)
        ]

        # Merchant frequency (count over all history) + time-since-last.
        df = self._add_merchant_history_features(df)

        # Amount z-score inside the (category, sign-of-amount) bucket.
        df = self._add_amount_zscore(df)

        # Drop the helper column we added (callers don't need it).
        df = df.drop(columns=["normalized_merchant"])
        return df

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _add_merchant_history_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["account_id", "normalized_merchant", "date"]).copy()
        groupby = df.groupby(["account_id", "normalized_merchant"], sort=False)
        df["merchant_frequency"] = groupby["date"].transform("size").astype("int64")
        prev_date = groupby["date"].shift()
        days = (df["date"] - prev_date).dt.days
        # First-of-merchant rows get -1 (no previous txn).
        df["time_since_last_same_merchant"] = days.fillna(-1).astype("int64")
        return df.sort_index()

    @staticmethod
    def _add_amount_zscore(df: pd.DataFrame) -> pd.DataFrame:
        # The bucket key combines category (if present) and the sign of the
        # amount so income and spending in the same category don't get
        # blended together.
        has_category = "category" in df.columns
        sign = np.sign(df["amount"]).astype(int)
        bucket = pd.Series(
            list(
                zip(
                    df["category"].fillna("__nocat__") if has_category else
                    ["__nocat__"] * len(df),
                    sign,
                    strict=True,
                )
            ),
            index=df.index,
        )
        means = df.groupby(bucket)["amount"].transform("mean")
        stds = df.groupby(bucket)["amount"].transform("std").fillna(0.0)
        zscore = (df["amount"] - means) / stds.replace(0.0, np.nan)
        df["amount_zscore"] = zscore.fillna(0.0).astype("float64")
        return df


__all__ = ["PER_TRANSACTION_COLUMNS", "TransactionFeaturizer"]
