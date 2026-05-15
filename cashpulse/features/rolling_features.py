"""Rolling-window features computed per day.

Turns a transaction-level DataFrame into a daily time series with rolling
sums, regression slopes, and ratios that the cash-flow forecaster and
anomaly detectors consume. The feature set matches the architecture spec:

================================== ========================================
Feature                            Description
================================== ========================================
``daily_net_cashflow``             Sum of every transaction's signed amount
                                   that day.
``daily_spend``                    Magnitude of outflows that day.
``daily_income``                   Magnitude of inflows that day.
``rolling_spend_{7,14,30}d``       Rolling sum of outflow magnitudes.
``rolling_income_{7,14,30}d``      Rolling sum of inflow magnitudes.
``rolling_balance_trend_{7,14,30}d`` Linear-regression slope of end-of-day
                                   balance over the window.
``spend_velocity``                 First derivative of rolling 7-day spend
                                   (today minus 7 days ago).
``burn_rate_acceleration``         Second derivative of cumulative spend.
``income_regularity_score``        1 − coefficient of variation of the
                                   inter-arrival times between income days.
``subscription_burden_ratio``      Recurring-charge spend over the window
                                   divided by total income in the window.
``savings_rate_30d``               (income − spend) / income over the
                                   trailing 30 days.
``emergency_runway_days``          Current balance ÷ average daily spend.
``category_spend_ratio_{cat}_30d`` Per-top-level-category share of
                                   30-day spend.
================================== ========================================
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

from cashpulse.categorize.taxonomy import CATEGORIES

logger = logging.getLogger(__name__)


ROLLING_WINDOWS: Final[tuple[int, ...]] = (7, 14, 30)

TOP_LEVEL_CATEGORIES: Final[tuple[str, ...]] = tuple(CATEGORIES.keys())


class RollingFeaturizer:
    """Compute per-day rolling-window features.

    Args:
        windows: Rolling-window lengths in days. Defaults to ``(7, 14, 30)``.
        long_window: Window used for savings-rate / category-share /
            subscription-burden features. Defaults to ``30``.
    """

    def __init__(
        self,
        *,
        windows: Sequence[int] = ROLLING_WINDOWS,
        long_window: int = 30,
    ) -> None:
        if not windows:
            msg = "windows must be non-empty"
            raise ValueError(msg)
        self.windows = tuple(sorted(set(int(w) for w in windows)))
        self.long_window = int(long_window)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_daily(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Compute the full daily feature frame.

        Args:
            transactions: Per-transaction DataFrame containing at least
                ``date`` and ``amount``. Optional columns picked up if
                present:

                * ``balance`` — last-of-day balance is used for the
                  balance-trend features and runway calculation.
                * ``is_recurring`` — drives the subscription-burden ratio.
                * ``category`` — drives the per-category share columns.

        Returns:
            DataFrame indexed by date (one row per calendar day across the
            span of the input). Returns an empty DataFrame for empty input.

        Raises:
            ValueError: If required columns are missing.
        """
        required = {"date", "amount"}
        missing = required - set(transactions.columns)
        if missing:
            msg = f"transactions is missing columns: {sorted(missing)}"
            raise ValueError(msg)
        if transactions.empty:
            return pd.DataFrame()

        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        daily = self._aggregate_daily(df)
        daily = self._reindex_continuous(daily)
        self._add_rolling_sums(daily)
        self._add_velocity_and_acceleration(daily)
        self._add_balance_features(daily, df)
        self._add_savings_and_burden(daily, df)
        self._add_category_shares(daily, df)
        self._add_income_regularity(daily)

        return daily

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
        """Collapse to one row per day with net / spend / income."""
        signed = df["amount"].astype("float64").to_numpy()
        positives = np.where(signed > 0, signed, 0.0)
        negatives = np.where(signed < 0, -signed, 0.0)
        per_day = pd.DataFrame(
            {
                "date": df["date"].to_numpy(),
                "daily_net_cashflow": signed,
                "daily_income": positives,
                "daily_spend": negatives,
            }
        )
        agg = per_day.groupby("date").sum().sort_index()
        agg.index.name = "date"
        return agg

    @staticmethod
    def _reindex_continuous(daily: pd.DataFrame) -> pd.DataFrame:
        """Fill in days with no transactions as zero-amount rows."""
        if daily.empty:
            return daily
        full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        return daily.reindex(full_index, fill_value=0.0).rename_axis("date")

    def _add_rolling_sums(self, daily: pd.DataFrame) -> None:
        for window in self.windows:
            daily[f"rolling_spend_{window}d"] = (
                daily["daily_spend"].rolling(window, min_periods=1).sum()
            )
            daily[f"rolling_income_{window}d"] = (
                daily["daily_income"].rolling(window, min_periods=1).sum()
            )

    def _add_velocity_and_acceleration(self, daily: pd.DataFrame) -> None:
        # Spend velocity = today's 7-day spend minus 7 days ago. Equivalent
        # to: spend rate today vs spend rate a week ago.
        seven = daily["rolling_spend_7d"]
        daily["spend_velocity"] = seven - seven.shift(7).fillna(0.0)

        # Burn-rate acceleration = second derivative of cumulative spend.
        # First derivative is `daily_spend`; second is its first difference.
        daily["burn_rate_acceleration"] = (
            daily["daily_spend"].diff().fillna(0.0)
        )

    def _add_balance_features(
        self, daily: pd.DataFrame, raw: pd.DataFrame
    ) -> None:
        no_balance_col = "balance" not in raw.columns
        if not no_balance_col:
            valid = raw[raw["balance"].notna()]
            no_balance_col = valid.empty
        if no_balance_col:
            for window in self.windows:
                daily[f"rolling_balance_trend_{window}d"] = 0.0
            daily["emergency_runway_days"] = np.nan
            return

        # Take the LAST non-null balance per day (banks emit the post-txn
        # balance; the chronologically last txn's balance is the EOD value).
        valid_rows = raw[raw["balance"].notna()].sort_values("date")
        balances = (
            valid_rows.groupby(valid_rows["date"].dt.normalize())["balance"]
            .last()
            .astype("float64")
        )
        balances.index = pd.to_datetime(balances.index)
        balances = balances.reindex(daily.index).ffill()
        daily["balance"] = balances.astype("float64")

        for window in self.windows:
            daily[f"rolling_balance_trend_{window}d"] = (
                daily["balance"]
                .rolling(window, min_periods=2)
                .apply(_linear_slope, raw=True)
                .fillna(0.0)
            )

        # Emergency runway: balance / avg daily spend over long window.
        avg_daily_spend = daily["daily_spend"].rolling(
            self.long_window, min_periods=1
        ).mean()
        # Avoid division by ~zero (a long quiet stretch); clamp the runway.
        avg_daily_spend = avg_daily_spend.replace(0.0, np.nan)
        runway = daily["balance"] / avg_daily_spend
        daily["emergency_runway_days"] = runway.fillna(np.inf).clip(upper=10_000)

    def _add_savings_and_burden(
        self, daily: pd.DataFrame, raw: pd.DataFrame
    ) -> None:
        income_col = f"rolling_income_{self.long_window}d"
        spend_col = f"rolling_spend_{self.long_window}d"
        if income_col not in daily.columns:
            # long_window wasn't included in windows — recompute on the fly.
            daily[income_col] = (
                daily["daily_income"].rolling(self.long_window, min_periods=1).sum()
            )
            daily[spend_col] = (
                daily["daily_spend"].rolling(self.long_window, min_periods=1).sum()
            )

        income = daily[income_col]
        spend = daily[spend_col]
        savings_rate = (income - spend) / income.replace(0.0, np.nan)
        # Negative savings rate is meaningful (overspending). Cap extreme
        # values for stability when income is tiny.
        daily[f"savings_rate_{self.long_window}d"] = (
            savings_rate.fillna(0.0).clip(lower=-5.0, upper=1.0)
        )

        # Subscription burden: recurring spend share of income.
        if "is_recurring" in raw.columns:
            recurring = raw.loc[raw["is_recurring"].astype(bool)]
            if not recurring.empty:
                rec_signed = recurring["amount"].astype("float64").to_numpy()
                rec_spend = np.where(rec_signed < 0, -rec_signed, 0.0)
                rec_daily_frame = pd.DataFrame(
                    {
                        "date": recurring["date"].dt.normalize().to_numpy(),
                        "recurring_spend": rec_spend,
                    }
                )
                recurring_daily = (
                    rec_daily_frame.groupby("date")["recurring_spend"]
                    .sum()
                    .reindex(daily.index, fill_value=0.0)
                )
                rolling_recurring = recurring_daily.rolling(
                    self.long_window, min_periods=1
                ).sum()
                burden = rolling_recurring / income.replace(0.0, np.nan)
                daily["subscription_burden_ratio"] = (
                    burden.fillna(0.0).clip(lower=0.0, upper=2.0)
                )
                return
        daily["subscription_burden_ratio"] = 0.0

    def _add_category_shares(
        self, daily: pd.DataFrame, raw: pd.DataFrame
    ) -> None:
        if "category" not in raw.columns:
            return
        outflows = raw[raw["amount"] < 0].copy()
        if outflows.empty:
            for cat in TOP_LEVEL_CATEGORIES:
                daily[_share_column_name(cat, self.long_window)] = 0.0
            return

        outflows = outflows.dropna(subset=["category"])
        if outflows.empty:
            for cat in TOP_LEVEL_CATEGORIES:
                daily[_share_column_name(cat, self.long_window)] = 0.0
            return

        outflows_frame = pd.DataFrame(
            {
                "date": outflows["date"].dt.normalize().to_numpy(),
                "category": outflows["category"].astype(str).to_numpy(),
                "spend": (-outflows["amount"].astype("float64")).to_numpy(),
            }
        )
        daily_per_cat = (
            outflows_frame.groupby(["date", "category"])["spend"]
            .sum()
            .unstack(fill_value=0)  # type: ignore[call-overload]
            .astype("float64")
        )
        daily_per_cat = daily_per_cat.reindex(daily.index, fill_value=0.0)
        rolling_per_cat = daily_per_cat.rolling(
            self.long_window, min_periods=1
        ).sum()
        total_spend = daily[f"rolling_spend_{self.long_window}d"]

        for cat in TOP_LEVEL_CATEGORIES:
            col = _share_column_name(cat, self.long_window)
            if cat in rolling_per_cat.columns:
                share = rolling_per_cat[cat] / total_spend.replace(0.0, np.nan)
                daily[col] = share.fillna(0.0)
            else:
                daily[col] = 0.0

    def _add_income_regularity(self, daily: pd.DataFrame) -> None:
        """``1 - cv`` of inter-arrival times between days with positive income.

        Closer to 1 → income arrives on a consistent cadence. The score is
        global (one number across the whole history); we broadcast it onto
        every row for downstream model consumption.
        """
        income_days = daily.index[daily["daily_income"] > 0]
        if len(income_days) < 3:
            score = 0.0
        else:
            ordinals = np.array(
                [ts.to_pydatetime().toordinal() for ts in income_days],
                dtype=np.int64,
            )
            intervals = np.diff(ordinals)
            if intervals.size == 0:
                score = 0.0
            else:
                mu = float(np.mean(intervals))
                if mu == 0:
                    score = 0.0
                else:
                    sigma = float(np.std(intervals))
                    cv = sigma / mu
                    score = max(0.0, 1.0 - cv)
        daily["income_regularity_score"] = score


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _linear_slope(values: np.ndarray) -> float:
    """Slope of an OLS line through ``values`` (x = 0..N-1)."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = np.arange(n, dtype=np.float64)
    ys = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(ys)
    if valid.sum() < 2:
        return 0.0
    xs = xs[valid]
    ys = ys[valid]
    if xs.max() == xs.min():
        return 0.0
    slope, _ = np.polyfit(xs, ys, deg=1)
    return float(slope)


def _share_column_name(category: str, window: int) -> str:
    """Build the canonical ``category_spend_ratio_<slug>_<window>d`` column name."""
    slug = (
        category.replace(" & ", "_and_")
        .replace(" / ", "_")
        .replace(" ", "_")
        .replace("/", "_")
        .lower()
    )
    return f"category_spend_ratio_{slug}_{window}d"


__all__ = [
    "ROLLING_WINDOWS",
    "TOP_LEVEL_CATEGORIES",
    "RollingFeaturizer",
]
