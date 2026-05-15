"""Recurring transaction detection.

Subscriptions, rent, utilities and other recurring charges have two
fingerprints: their inter-transaction intervals cluster around a fixed
period (weekly / biweekly / monthly / quarterly / annual), and their
amounts are roughly stable. The :class:`RecurrenceDetector` mines both
signals and emits a :class:`RecurringCharge` per detected stream.

The architecture spec sets the bar at:

* periodicity score ``> 0.7`` (fraction of intervals near the best-fit
  period), AND
* amount coefficient-of-variation ``< 0.15`` (i.e. stdev / mean of the
  amount is below 15 %).

This module is intentionally tunable so the thresholds can shift if the
test data changes.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from statistics import mean, median, stdev

import numpy as np
import pandas as pd

from cashpulse.categorize.normalizer import MerchantNormalizer

logger = logging.getLogger(__name__)


class RecurringTrend(StrEnum):
    """How is the recurring charge's amount changing over time?"""

    STABLE = "stable"
    INCREASING = "increasing"
    DECREASING = "decreasing"


# Candidate periods (in days) for fitting recurring intervals.
# Each entry maps a human label to (target_days, tolerance_days).
_CANDIDATE_PERIODS: tuple[tuple[str, int, int], ...] = (
    ("weekly", 7, 2),
    ("biweekly", 14, 3),
    ("monthly", 30, 5),
    ("quarterly", 91, 10),
    ("annual", 365, 21),
)


@dataclass(frozen=True, slots=True)
class RecurringCharge:
    """One detected recurring transaction stream.

    Attributes:
        merchant: Normalised merchant string the charges share.
        account_id: Which account the charges hit.
        category: Best-known category (from a Phase 2 label, if available).
        subcategory: Best-known subcategory.
        amount: Mean signed amount across detected occurrences. Negative
            for outflows, positive for inflows.
        period_days: Best-fit interval rounded to the canonical period
            (7, 14, 30, 91, 365).
        period_label: Human label (``"weekly"``, ``"monthly"``, …).
        confidence: ``[0, 1]`` — fraction of intervals within tolerance of
            ``period_days``. Higher = stronger pattern.
        amount_cv: Coefficient of variation of the amounts (``std / |mean|``).
            Below the threshold means the amount is stable.
        price_history: ``((date, amount), ...)`` for every occurrence, sorted
            ascending. Useful for subscription-creep alerts.
        trend: ``stable`` / ``increasing`` / ``decreasing`` per linear
            regression on amount over time.
        next_expected_date: Most-recent occurrence + ``period_days``.
    """

    merchant: str
    account_id: str
    category: str | None
    subcategory: str | None
    amount: float
    period_days: int
    period_label: str
    confidence: float
    amount_cv: float
    price_history: tuple[tuple[date, float], ...]
    trend: RecurringTrend
    next_expected_date: date | None = None


class RecurrenceDetector:
    """Mine a transaction frame for recurring charges.

    Args:
        normalizer: Used to canonicalise merchant strings before grouping.
            Defaults to a fresh :class:`MerchantNormalizer`.
        min_occurrences: Minimum number of occurrences required to consider
            a merchant for recurrence. Three is the architecture-spec
            minimum (need at least two intervals to estimate a period).
        periodicity_threshold: Fraction of intervals that must lie within
            tolerance of the best-fit period for it to count.
        amount_cv_threshold: Maximum coefficient of variation
            (``std / |mean|``) of the amounts. Tighter = stricter.
        trend_relative_threshold: How much the amount must drift across the
            history (as a fraction of the mean amount) before we call it
            ``increasing`` / ``decreasing``.
    """

    def __init__(
        self,
        *,
        normalizer: MerchantNormalizer | None = None,
        min_occurrences: int = 3,
        periodicity_threshold: float = 0.7,
        amount_cv_threshold: float = 0.15,
        trend_relative_threshold: float = 0.05,
    ) -> None:
        if min_occurrences < 3:
            msg = "Need >= 3 occurrences to estimate periodicity"
            raise ValueError(msg)
        self.normalizer = normalizer or MerchantNormalizer()
        self.min_occurrences = min_occurrences
        self.periodicity_threshold = periodicity_threshold
        self.amount_cv_threshold = amount_cv_threshold
        self.trend_relative_threshold = trend_relative_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, transactions: pd.DataFrame) -> list[RecurringCharge]:
        """Detect every recurring charge in ``transactions``.

        Args:
            transactions: DataFrame with at least ``date``, ``description``,
                ``amount``, ``account_id`` columns. ``category`` /
                ``subcategory`` columns (from Phase 2) are picked up if
                present and attached to the output.

        Returns:
            A list of :class:`RecurringCharge`. Empty if no streams meet
            the thresholds.
        """
        if transactions.empty:
            return []

        required = {"date", "description", "amount", "account_id"}
        missing = required - set(transactions.columns)
        if missing:
            msg = f"transactions is missing required columns: {sorted(missing)}"
            raise ValueError(msg)

        df = transactions[["date", "description", "amount", "account_id"]].copy()
        df["normalized_merchant"] = df["description"].map(self.normalizer.normalize)
        # Preserve category info if it was provided so we can attach it later.
        if "category" in transactions.columns:
            df["category"] = transactions["category"].to_numpy()
        else:
            df["category"] = None
        if "subcategory" in transactions.columns:
            df["subcategory"] = transactions["subcategory"].to_numpy()
        else:
            df["subcategory"] = None

        # Group is keyed on (account_id, normalized_merchant). Empty
        # merchants (the normaliser couldn't extract a name) can't be
        # meaningfully grouped — drop them.
        df = df[df["normalized_merchant"].astype(bool)]
        if df.empty:
            return []
        df = df.sort_values("date").reset_index(drop=True)

        results: list[RecurringCharge] = []
        for (acct, merchant), group in df.groupby(
            ["account_id", "normalized_merchant"], sort=False
        ):
            if len(group) < self.min_occurrences:
                continue
            charge = self._analyse_group(
                account_id=str(acct),
                merchant=str(merchant),
                group=group,
            )
            if charge is not None:
                results.append(charge)
        return results

    # ------------------------------------------------------------------
    # Per-group analysis
    # ------------------------------------------------------------------

    def _analyse_group(
        self,
        *,
        account_id: str,
        merchant: str,
        group: pd.DataFrame,
    ) -> RecurringCharge | None:
        dates = sorted(group["date"].dt.date.tolist())
        amounts = list(group["amount"].astype(float))

        intervals = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
        if not intervals:
            return None

        period_label, period_days, fit_score = _best_fit_period(intervals)
        if fit_score < self.periodicity_threshold:
            return None

        amount_cv = _coefficient_of_variation(amounts)
        if amount_cv > self.amount_cv_threshold:
            return None

        # Pull category/subcategory: use the most common (mode) if labels
        # were provided. Defaults to None.
        category = _mode_or_none(group["category"])
        subcategory = _mode_or_none(group["subcategory"])

        trend = _detect_trend(
            dates, amounts, relative_threshold=self.trend_relative_threshold
        )

        price_history = tuple(zip(dates, amounts, strict=True))
        next_expected = dates[-1] + timedelta(days=period_days)

        return RecurringCharge(
            merchant=merchant,
            account_id=account_id,
            category=category,
            subcategory=subcategory,
            amount=float(mean(amounts)),
            period_days=period_days,
            period_label=period_label,
            confidence=fit_score,
            amount_cv=amount_cv,
            price_history=price_history,
            trend=trend,
            next_expected_date=next_expected,
        )


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _best_fit_period(intervals: Sequence[int]) -> tuple[str, int, float]:
    """Pick the candidate period that best matches ``intervals``.

    Returns:
        ``(label, period_days, score)`` for the best candidate. ``score`` is
        the fraction of intervals within ``tolerance`` days of the target.
    """
    if not intervals:
        return "irregular", 0, 0.0
    best_label = "irregular"
    best_period = 0
    best_score = 0.0
    for label, target, tolerance in _CANDIDATE_PERIODS:
        score = sum(1 for v in intervals if abs(v - target) <= tolerance) / len(
            intervals
        )
        if score > best_score:
            best_score = score
            best_label = label
            best_period = target
    return best_label, best_period, best_score


def _coefficient_of_variation(values: Sequence[float]) -> float:
    """``std(values) / |mean(values)|``, with a 0-mean guard."""
    if not values or len(values) < 2:
        return 0.0
    mu = mean(values)
    if mu == 0:
        return float("inf")
    sigma = stdev(values)
    return abs(sigma / mu)


def _detect_trend(
    dates: Sequence[date],
    amounts: Sequence[float],
    *,
    relative_threshold: float,
) -> RecurringTrend:
    """Linear-regression trend in amount over time.

    Operates on absolute amounts so the direction matches a user's mental
    model: a subscription going from ``-$10`` to ``-$12`` is *increasing*
    in cost, not decreasing.
    """
    if len(amounts) < 3:
        return RecurringTrend.STABLE
    base = dates[0]
    xs = np.array([(d - base).days for d in dates], dtype=np.float64)
    ys = np.abs(np.array(amounts, dtype=np.float64))
    if xs.max() == xs.min():
        return RecurringTrend.STABLE
    slope, _ = np.polyfit(xs, ys, deg=1)
    span_days = xs.max() - xs.min()
    total_drift = slope * span_days
    mu = float(np.mean(ys))
    if mu == 0:
        return RecurringTrend.STABLE
    relative_drift = total_drift / mu
    if relative_drift >= relative_threshold:
        return RecurringTrend.INCREASING
    if relative_drift <= -relative_threshold:
        return RecurringTrend.DECREASING
    return RecurringTrend.STABLE


def _mode_or_none(series: pd.Series) -> str | None:
    """Return the most common non-null value in ``series``, or ``None``."""
    s = series.dropna()
    if s.empty:
        return None
    mode = s.mode()
    if mode.empty:
        return None
    value = mode.iloc[0]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return str(value)


def _median_amount(values: Sequence[float]) -> float:
    """Convenience wrapper for use by callers that want robust stats."""
    return float(median(values)) if values else 0.0


__all__ = [
    "RecurrenceDetector",
    "RecurringCharge",
    "RecurringTrend",
]
