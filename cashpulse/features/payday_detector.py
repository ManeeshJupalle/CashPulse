"""Payday cadence detection.

Most US payrolls fall into one of three patterns: monthly (one inflow per
month, often on the same day-of-month), biweekly (one inflow every 14 days,
typically on the same weekday), or semi-monthly (two inflows on fixed days,
e.g. the 1st and 15th). The detector mines historical inflows and reports
the dominant pattern, the typical day(s), and a confidence score.

Downstream feature engineering uses the output for ``is_payday_proximity``
(days since / until the next expected payday) and as an anchor for the
cash-flow forecaster's daily horizon.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from statistics import median

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PaydayPatternType(StrEnum):
    """How frequently does the user get paid?"""

    BIWEEKLY = "biweekly"
    MONTHLY = "monthly"
    SEMI_MONTHLY = "semi-monthly"
    WEEKLY = "weekly"
    IRREGULAR = "irregular"


@dataclass(frozen=True, slots=True)
class PaydayPattern:
    """Detected payday cadence for one account.

    Attributes:
        account_id: Which account this pattern applies to.
        pattern: ``PaydayPatternType`` describing the cadence.
        typical_days_of_month: Day(s) of the month paydays land on (most
            informative for monthly + semi-monthly). For biweekly/weekly,
            this captures the most common day(s) seen historically.
        average_amount: Mean amount across detected paydays.
        median_interval_days: Median number of days between paydays.
        confidence: ``[0, 1]`` — how consistent the detected pattern is.
        next_payday: Best estimate of the next payday's date, given the
            most recent observed payday plus the detected period.
        payday_dates: The actual dates the detector classified as paydays
            (sorted ascending). Useful for ``is_payday_proximity`` lookups.
    """

    account_id: str
    pattern: PaydayPatternType
    typical_days_of_month: tuple[int, ...]
    average_amount: float
    median_interval_days: float
    confidence: float
    next_payday: date | None = None
    payday_dates: tuple[date, ...] = field(default_factory=tuple)


class PaydayDetector:
    """Mines positive-inflow rows for payday cadence.

    The detector is config-driven so it can be tuned per dataset:

    Args:
        min_paydays: Need at least this many candidate inflows to bother
            running pattern detection. Below this, return
            :data:`PaydayPatternType.IRREGULAR`.
        min_amount: Inflows below this amount are ignored (interest credits,
            small reimbursements). Defaults to ``$500``, which excludes most
            non-salary credits in typical US bank data.
        relative_amount_floor: Inflows below this fraction of the largest
            inflow are dropped even if above ``min_amount``. Catches the
            "occasional bonus" outlier without hard-coding a dollar value.
        biweekly_tolerance_days: Range around 14 that still counts as
            biweekly. Most paychecks vary by ``±1`` day.
        monthly_tolerance_days: Range around 30 that counts as monthly.
    """

    def __init__(
        self,
        *,
        min_paydays: int = 3,
        min_amount: float = 500.0,
        median_low_factor: float = 0.5,
        median_high_factor: float = 3.0,
        biweekly_tolerance_days: int = 2,
        monthly_tolerance_days: int = 3,
    ) -> None:
        self.min_paydays = min_paydays
        self.min_amount = min_amount
        # Candidate paydays must sit between ``median * low_factor`` and
        # ``median * high_factor`` — that drops both tiny credits and
        # outsized one-off bonuses without hard-coding a dollar value.
        self.median_low_factor = median_low_factor
        self.median_high_factor = median_high_factor
        self.biweekly_tolerance_days = biweekly_tolerance_days
        self.monthly_tolerance_days = monthly_tolerance_days

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, transactions: pd.DataFrame) -> list[PaydayPattern]:
        """Detect a :class:`PaydayPattern` per account.

        Args:
            transactions: Unified-schema DataFrame (date, amount, account_id
                columns required).

        Returns:
            One pattern per ``account_id`` that has at least one positive
            inflow. Accounts with insufficient data still get a row, with
            ``pattern == IRREGULAR``.
        """
        if transactions.empty:
            return []
        if "account_id" not in transactions.columns:
            return [self._detect_single("", transactions)]
        results: list[PaydayPattern] = []
        for acct, group in transactions.groupby("account_id", sort=False):
            results.append(self._detect_single(str(acct), group))
        return results

    # ------------------------------------------------------------------
    # Per-account logic
    # ------------------------------------------------------------------

    def _detect_single(
        self, account_id: str, account_transactions: pd.DataFrame
    ) -> PaydayPattern:
        inflows = self._candidate_paydays(account_transactions)
        if len(inflows) < self.min_paydays:
            return PaydayPattern(
                account_id=account_id,
                pattern=PaydayPatternType.IRREGULAR,
                typical_days_of_month=(),
                average_amount=(
                    float(inflows["amount"].mean()) if not inflows.empty else 0.0
                ),
                median_interval_days=0.0,
                confidence=0.0,
                payday_dates=tuple(
                    inflows["date"].dt.date.tolist()
                    if not inflows.empty
                    else []
                ),
            )

        dates = sorted(inflows["date"].dt.date.tolist())
        intervals = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
        med_interval = float(median(intervals))
        average_amount = float(inflows["amount"].mean())

        pattern, confidence = self._classify_pattern(intervals, dates)
        typical_days = self._typical_days_of_month(dates, pattern)
        next_payday = self._estimate_next(dates, pattern, med_interval)

        return PaydayPattern(
            account_id=account_id,
            pattern=pattern,
            typical_days_of_month=typical_days,
            average_amount=average_amount,
            median_interval_days=med_interval,
            confidence=confidence,
            next_payday=next_payday,
            payday_dates=tuple(dates),
        )

    def _candidate_paydays(self, df: pd.DataFrame) -> pd.DataFrame:
        inflows = df.loc[df["amount"] > 0].copy()
        if inflows.empty:
            return inflows
        # Drop tiny credits.
        inflows = inflows[inflows["amount"] >= self.min_amount]
        if len(inflows) < 2:
            return inflows.sort_values("date").reset_index(drop=True)
        # Use the median inflow as the cadence anchor. Drop everything
        # outside ``[median * low_factor, median * high_factor]`` to
        # exclude both small reimbursements and annual-bonus outliers.
        median_amount = float(inflows["amount"].median())
        low = median_amount * self.median_low_factor
        high = median_amount * self.median_high_factor
        inflows = inflows[
            (inflows["amount"] >= low) & (inflows["amount"] <= high)
        ]
        inflows = inflows.sort_values("date").reset_index(drop=True)
        return inflows

    def _classify_pattern(
        self, intervals: Sequence[int], dates: Sequence[date]
    ) -> tuple[PaydayPatternType, float]:
        """Pick the best-fit cadence and return ``(pattern, confidence)``.

        For each candidate cadence, intervals are scored as a match if they
        sit within tolerance of *any* small multiple of the target period.
        That makes the detector robust to occasional missed periods (e.g.
        a paycheck that shows up in a different account that wasn't
        scanned). The pattern with the highest score wins.
        """
        if not intervals:
            return PaydayPatternType.IRREGULAR, 0.0

        # Semi-monthly is a structural pattern (two paydays per month on
        # fixed days), so we keep its dedicated check.
        med = float(median(intervals))
        if 13 <= med <= 17 and self._looks_semi_monthly(dates):
            return PaydayPatternType.SEMI_MONTHLY, self._interval_confidence(
                intervals, target=15, tolerance=3
            )

        # Score every cadence, allowing skipped periods.
        candidates: list[tuple[PaydayPatternType, float]] = [
            (
                PaydayPatternType.WEEKLY,
                self._interval_confidence(intervals, target=7, tolerance=1),
            ),
            (
                PaydayPatternType.BIWEEKLY,
                self._interval_confidence(
                    intervals,
                    target=14,
                    tolerance=self.biweekly_tolerance_days,
                ),
            ),
            (
                PaydayPatternType.MONTHLY,
                self._interval_confidence(
                    intervals,
                    target=30,
                    tolerance=self.monthly_tolerance_days,
                ),
            ),
        ]
        pattern, score = max(candidates, key=lambda x: x[1])
        if score < 0.5:
            return PaydayPatternType.IRREGULAR, 0.0
        return pattern, score

    @staticmethod
    def _interval_confidence(
        intervals: Sequence[int],
        *,
        target: float,
        tolerance: float,
        max_multiple: int = 3,
    ) -> float:
        """Weighted fraction of intervals near a ``k * target`` multiple.

        Each interval contributes ``1/k`` when it matches at multiple ``k``,
        which means direct matches (``k = 1``) score full, while a
        2×-target gap (one missed period) scores half. That keeps biweekly
        from being mistaken for weekly while still tolerating skipped
        periods in real bank data.
        """
        if not intervals:
            return 0.0
        total = 0.0
        for v in intervals:
            for k in range(1, max_multiple + 1):
                if abs(v - k * target) <= tolerance:
                    total += 1.0 / k
                    break
        return total / len(intervals)

    @staticmethod
    def _looks_semi_monthly(dates: Sequence[date]) -> bool:
        """Two distinct days-of-month account for the bulk of paydays."""
        if len(dates) < 4:
            return False
        days = [d.day for d in dates]
        counts: dict[int, int] = {}
        for d in days:
            counts[d] = counts.get(d, 0) + 1
        # Bucket "nearby" days together (within ±1) — bank-posting jitter
        # can shift a 1st-of-month payday to the 30th of the previous month.
        merged = _merge_neighbour_days(counts)
        top_two_sum = sum(c for _, c in merged[:2])
        return top_two_sum >= 0.75 * len(days) and len(merged) >= 2

    @staticmethod
    def _typical_days_of_month(
        dates: Sequence[date], pattern: PaydayPatternType
    ) -> tuple[int, ...]:
        if not dates:
            return ()
        days = [d.day for d in dates]
        counts: dict[int, int] = {}
        for d in days:
            counts[d] = counts.get(d, 0) + 1
        merged = _merge_neighbour_days(counts)
        if pattern == PaydayPatternType.SEMI_MONTHLY:
            return tuple(sorted(d for d, _ in merged[:2]))
        if pattern == PaydayPatternType.MONTHLY:
            return (merged[0][0],) if merged else ()
        # Biweekly and weekly: day-of-month drifts across the year, so the
        # most-common day-of-month is mostly informational.
        return tuple(d for d, _ in merged[:3])

    def _estimate_next(
        self,
        dates: Sequence[date],
        pattern: PaydayPatternType,
        median_interval: float,
    ) -> date | None:
        if not dates:
            return None
        last = dates[-1]
        if pattern == PaydayPatternType.BIWEEKLY:
            return last + timedelta(days=14)
        if pattern == PaydayPatternType.WEEKLY:
            return last + timedelta(days=7)
        if pattern == PaydayPatternType.MONTHLY:
            return _next_same_dom(last, target_day=last.day)
        if pattern == PaydayPatternType.SEMI_MONTHLY:
            return _next_after(last, median_interval=median_interval)
        # Irregular — fall back to the median observed interval.
        if median_interval > 0:
            return last + timedelta(days=round(median_interval))
        return None


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _merge_neighbour_days(counts: dict[int, int]) -> list[tuple[int, int]]:
    """Merge counts on adjacent days (handles bank-posting jitter).

    Days that are exactly one apart are folded into the higher-count day.
    Returns ``[(day, count), ...]`` sorted by descending count.
    """
    if not counts:
        return []
    sorted_days = sorted(counts.items(), key=lambda x: -x[1])
    merged: list[tuple[int, int]] = []
    used: set[int] = set()
    for day, count in sorted_days:
        if day in used:
            continue
        combined = count
        for neighbour in (day - 1, day + 1):
            if neighbour in counts and neighbour not in used:
                combined += counts[neighbour]
                used.add(neighbour)
        merged.append((day, combined))
        used.add(day)
    merged.sort(key=lambda x: -x[1])
    return merged


def _next_same_dom(last: date, *, target_day: int) -> date:
    """Return the next month's date hitting ``target_day`` (clamped if needed)."""
    next_month = last.month + 1
    next_year = last.year
    if next_month > 12:
        next_month = 1
        next_year += 1
    last_day = _last_day_of_month(next_year, next_month)
    return date(next_year, next_month, min(target_day, last_day))


def _next_after(last: date, *, median_interval: float) -> date:
    if median_interval <= 0:
        median_interval = 15
    return last + timedelta(days=round(median_interval))


def _last_day_of_month(year: int, month: int) -> int:
    if month == 12:
        return 31
    next_first = date(year if month < 12 else year + 1, month + 1, 1)
    return (next_first - timedelta(days=1)).day


def days_to_nearest_payday(
    target: date, payday_dates: Sequence[date]
) -> int:
    """Return signed days between ``target`` and the nearest payday.

    Negative when the nearest payday is in the past, positive when it's
    upcoming, ``0`` when ``target`` *is* a payday. Returns
    :data:`numpy.iinfo(int).max` (as a Python int) when no paydays exist.
    """
    if not payday_dates:
        return int(np.iinfo(np.int64).max)
    diffs = [(p - target).days for p in payday_dates]
    return min(diffs, key=abs)


__all__ = [
    "PaydayDetector",
    "PaydayPattern",
    "PaydayPatternType",
    "days_to_nearest_payday",
]
