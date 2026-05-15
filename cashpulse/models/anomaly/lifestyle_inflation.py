"""Lifestyle-inflation detector.

Income rises ⇒ a healthy budget keeps spending roughly flat (or rises
proportionally with income), while an *inflated* lifestyle has spending
that rises *faster* than income. This detector measures the **income
elasticity of spending** per category and flags discretionary categories
where elasticity exceeds a configurable threshold.

Implementation: split the analysis window into a baseline and a current
half (``window_days`` apart). Compute total income and per-category
spending for both. Elasticity is::

    elasticity_cat = pct_change(spend_cat) / pct_change(income)

Per the architecture spec, we only alert on *discretionary* categories
(eating out, shopping, travel, subscriptions). Categories like rent or
auto insurance are largely inelastic by design.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from cashpulse.models.base import CashPulseModel, ModelLoadError

logger = logging.getLogger(__name__)


# Defaults — categories where the user has real spending discretion.
# Top-level + ``subcategory`` granularity; the detector matches against
# either form so callers can ignore which one the categorizer emitted.
_DEFAULT_DISCRETIONARY: frozenset[tuple[str, str]] = frozenset(
    {
        ("Food", "Dining Out"),
        ("Food", "Coffee Shops"),
        ("Food", "Delivery/Takeout"),
        ("Food", "Alcohol/Bars"),
        ("Subscriptions & Recurring", "Streaming"),
        ("Subscriptions & Recurring", "News/Media"),
        ("Shopping", "Clothing"),
        ("Shopping", "Electronics"),
        ("Shopping", "Home Goods"),
        ("Shopping", "Personal Care"),
        ("Shopping", "Gifts"),
        ("Travel", "Flights"),
        ("Travel", "Hotels/Lodging"),
        ("Travel", "Activities"),
        ("Miscellaneous", "Charity/Donations"),
    }
)


@dataclass(frozen=True, slots=True)
class LifestyleAlert:
    """A category where spending outpaces income.

    Attributes:
        category: Top-level category.
        subcategory: Sub-category.
        elasticity: Spending-to-income elasticity. ``> 1`` means the
            category grew faster than income.
        income_change_pct: Income change in fractional form (``0.12`` = +12 %).
        spend_change_pct: Spend change in fractional form.
        baseline_amount: Total spend in the baseline window.
        current_amount: Total spend in the current window.
        severity: ``[0, 1]`` — higher elasticity → higher severity.
        message: Human-readable summary.
        detected_at: Date the alert was raised.
    """

    category: str
    subcategory: str
    elasticity: float
    income_change_pct: float
    spend_change_pct: float
    baseline_amount: float
    current_amount: float
    severity: float
    message: str
    detected_at: date
    metadata: dict[str, Any] = field(default_factory=dict)


class LifestyleInflationDetector(CashPulseModel):
    """Detect categories whose spending growth outpaces income growth.

    Args:
        window_days: Length of each comparison half-window. The detector
            needs ``2 * window_days`` of data. Defaults to ``180`` (six
            months) — matches the architecture spec.
        elasticity_threshold: Minimum elasticity required to fire an
            alert. ``> 1.0`` = "spending growing faster than income".
        min_income_change_pct: Income must change by at least this
            fraction (positive *or* negative) before we run elasticity
            checks. Without an income change there's no inflation
            benchmark.
        min_baseline_spend: Skip categories whose baseline spending is
            below this dollar amount. Avoids spurious elasticity from
            tiny baselines.
        discretionary: Iterable of ``(category, subcategory)`` tuples to
            consider. Defaults to a curated set.
    """

    name: ClassVar[str] = "lifestyle-inflation"
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        window_days: int = 180,
        elasticity_threshold: float = 1.0,
        min_income_change_pct: float = 0.05,
        min_baseline_spend: float = 50.0,
        discretionary: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__()
        if window_days < 30:
            msg = "window_days must be >= 30 (one month per half)"
            raise ValueError(msg)
        self.window_days = int(window_days)
        self.elasticity_threshold = float(elasticity_threshold)
        self.min_income_change_pct = float(min_income_change_pct)
        self.min_baseline_spend = float(min_baseline_spend)
        self.discretionary: frozenset[tuple[str, str]] = (
            frozenset(discretionary)
            if discretionary is not None
            else _DEFAULT_DISCRETIONARY
        )
        # Rule-based: no learned weights, but the runner still treats it
        # like a model so mark fitted.
        self._mark_fitted()

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(
        self,
        transactions: pd.DataFrame,
        *,
        as_of: date | None = None,
    ) -> list[LifestyleAlert]:
        """Return alerts for discretionary categories with elasticity > threshold.

        Args:
            transactions: DataFrame with at least ``date``, ``amount``,
                ``category``, ``subcategory``.
            as_of: End of the current window. Defaults to the latest
                transaction date.

        Returns:
            Alerts sorted by descending severity.
        """
        required = {"date", "amount", "category", "subcategory"}
        missing = required - set(transactions.columns)
        if missing:
            msg = f"transactions is missing columns: {sorted(missing)}"
            raise ValueError(msg)
        if transactions.empty:
            return []

        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"])
        if as_of is None:
            as_of = df["date"].max().date()

        current_end = pd.Timestamp(as_of)
        current_start = current_end - timedelta(days=self.window_days)
        baseline_end = current_start
        baseline_start = baseline_end - timedelta(days=self.window_days)

        baseline = df[
            (df["date"] >= baseline_start) & (df["date"] < baseline_end)
        ]
        current = df[
            (df["date"] >= current_start) & (df["date"] <= current_end)
        ]
        if baseline.empty or current.empty:
            return []

        baseline_income = _sum_income(baseline)
        current_income = _sum_income(current)
        if baseline_income <= 0:
            return []
        income_change_pct = (current_income - baseline_income) / baseline_income

        # We need a meaningful income change before elasticity makes sense.
        if abs(income_change_pct) < self.min_income_change_pct:
            return []

        alerts: list[LifestyleAlert] = []
        for cat, subcat in self.discretionary:
            baseline_spend = _category_spend(baseline, cat, subcat)
            current_spend = _category_spend(current, cat, subcat)
            if baseline_spend < self.min_baseline_spend:
                continue
            spend_change_pct = (current_spend - baseline_spend) / baseline_spend
            if income_change_pct == 0:
                continue
            elasticity = spend_change_pct / income_change_pct
            if elasticity <= self.elasticity_threshold:
                continue
            severity = float(min(1.0, (elasticity - 1.0) / 2.0 + 0.4))
            alerts.append(
                LifestyleAlert(
                    category=cat,
                    subcategory=subcat,
                    elasticity=elasticity,
                    income_change_pct=income_change_pct,
                    spend_change_pct=spend_change_pct,
                    baseline_amount=baseline_spend,
                    current_amount=current_spend,
                    severity=severity,
                    message=_format_message(
                        cat, subcat, elasticity, income_change_pct, spend_change_pct
                    ),
                    detected_at=as_of,
                    metadata={
                        "baseline_window": (
                            baseline_start.date().isoformat(),
                            baseline_end.date().isoformat(),
                        ),
                        "current_window": (
                            current_start.date().isoformat(),
                            current_end.date().isoformat(),
                        ),
                        "baseline_income": baseline_income,
                        "current_income": current_income,
                    },
                )
            )
        alerts.sort(key=lambda a: a.severity, reverse=True)
        return alerts

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        self._prepare_save_dir(path)
        (path / "config.json").write_text(
            json.dumps(
                {
                    "window_days": self.window_days,
                    "elasticity_threshold": self.elasticity_threshold,
                    "min_income_change_pct": self.min_income_change_pct,
                    "min_baseline_spend": self.min_baseline_spend,
                    "discretionary": sorted(list(self.discretionary)),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> LifestyleInflationDetector:
        cls._validate_meta(path)
        config_path = path / "config.json"
        if not config_path.exists():
            msg = f"Missing config.json in {path}"
            raise ModelLoadError(msg)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        raw_disc = config.pop("discretionary", None)
        discretionary: Sequence[tuple[str, str]] | None
        if raw_disc is None:
            discretionary = None
        else:
            discretionary = [tuple(item) for item in raw_disc]
        return cls(discretionary=discretionary, **config)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _sum_income(df: pd.DataFrame) -> float:
    return float(df.loc[df["amount"] > 0, "amount"].sum())


def _category_spend(df: pd.DataFrame, cat: str, subcat: str) -> float:
    rows = df[
        (df["category"] == cat)
        & (df["subcategory"] == subcat)
        & (df["amount"] < 0)
    ]
    return float(-rows["amount"].sum())


def _format_message(
    cat: str,
    subcat: str,
    elasticity: float,
    income_change_pct: float,
    spend_change_pct: float,
) -> str:
    income_dir = "up" if income_change_pct >= 0 else "down"
    spend_dir = "up" if spend_change_pct >= 0 else "down"
    return (
        f"{cat} / {subcat}: income {income_dir} "
        f"{abs(income_change_pct):.0%}, spending {spend_dir} "
        f"{abs(spend_change_pct):.0%} (elasticity {elasticity:.1f}× — "
        f"spending grew faster than income)."
    )


__all__ = ["LifestyleAlert", "LifestyleInflationDetector"]
