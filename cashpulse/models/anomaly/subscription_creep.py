"""Subscription-creep detector.

Statistical / rule-based, not ML. Consumes the
:class:`~cashpulse.features.recurrence_detector.RecurringCharge` output from
Phase 3 and surfaces four classes of alert:

* **Price increase** — a single subscription's amount went up between
  occurrences by more than ``price_change_threshold`` dollars.
* **Cumulative creep** — sum of all individual price increases across the
  user's whole subscription portfolio inside the lookback window.
* **New subscription** — a recurring charge whose first occurrence is
  within ``new_subscription_lookback_days`` of the analysis date.
* **Zombie subscription** — a recurring charge in a "usage-bearing"
  category (e.g. Fitness, Memberships, Streaming) with no related
  non-recurring transactions in the lookback window. Treats the absence
  of usage signal as evidence the user has forgotten about it.

The detector emits :class:`SubscriptionAlert` records. Each carries a
``severity`` score in ``[0, 1]`` so the report layer can prioritise.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.features.recurrence_detector import RecurringCharge
from cashpulse.models.base import CashPulseModel, ModelLoadError

logger = logging.getLogger(__name__)


class SubscriptionAlertKind(StrEnum):
    """Categories of subscription-related alert."""

    PRICE_INCREASE = "price_increase"
    CUMULATIVE_CREEP = "cumulative_creep"
    NEW_SUBSCRIPTION = "new_subscription"
    ZOMBIE = "zombie"


# Categories where we expect "usage" transactions to accompany the
# recurring charge. Used by the zombie detector — a Fitness membership
# with no nearby Fitness-category spending might be unused.
_USAGE_BEARING_SUBCATEGORIES: frozenset[str] = frozenset(
    {
        "Memberships",
        "Streaming",
        "News/Media",
        "Software/SaaS",
        "Cloud Storage",
        "Fitness",
    }
)


@dataclass(frozen=True, slots=True)
class SubscriptionAlert:
    """One detected subscription anomaly.

    Attributes:
        kind: Which detector triggered.
        merchant: Normalised merchant string the alert applies to. The
            ``CUMULATIVE_CREEP`` alert uses ``"<all>"`` as the merchant.
        account_id: Which account the merchant belongs to.
        severity: ``[0, 1]`` — higher is more urgent. Tuned per kind so
            cross-kind sorting is meaningful.
        message: Human-readable summary.
        detected_at: Date the alert was raised.
        metadata: Alert-specific extras (e.g. before/after amounts).
    """

    kind: SubscriptionAlertKind
    merchant: str
    account_id: str
    severity: float
    message: str
    detected_at: date
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "merchant": self.merchant,
            "account_id": self.account_id,
            "severity": self.severity,
            "message": self.message,
            "detected_at": self.detected_at.isoformat(),
            "metadata": dict(self.metadata),
        }


class SubscriptionCreepDetector(CashPulseModel):
    """Find price increases, new subs, cumulative creep, and zombies.

    Args:
        price_change_threshold: Minimum per-occurrence price change (in
            dollars) before we count it as a price increase.
        cumulative_lookback_days: Window used for cumulative quarterly
            creep totals (defaults to 90 days).
        cumulative_alert_threshold: Cumulative dollar increase across all
            subscriptions in the window above which we emit a
            ``CUMULATIVE_CREEP`` alert.
        new_subscription_lookback_days: First occurrence within this many
            days of the analysis date counts as a "new" subscription.
        zombie_lookback_days: Number of days back from the analysis date
            we search for usage signals when checking zombies.
        zombie_usage_min_transactions: A subscription needs at least this
            many in-category non-recurring transactions in the lookback
            to NOT count as a zombie. Defaults to ``1``.
    """

    name: ClassVar[str] = "subscription-creep"
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        price_change_threshold: float = 0.50,
        cumulative_lookback_days: int = 90,
        cumulative_alert_threshold: float = 5.00,
        new_subscription_lookback_days: int = 60,
        zombie_lookback_days: int = 60,
        zombie_usage_min_transactions: int = 1,
    ) -> None:
        super().__init__()
        self.price_change_threshold = float(price_change_threshold)
        self.cumulative_lookback_days = int(cumulative_lookback_days)
        self.cumulative_alert_threshold = float(cumulative_alert_threshold)
        self.new_subscription_lookback_days = int(new_subscription_lookback_days)
        self.zombie_lookback_days = int(zombie_lookback_days)
        self.zombie_usage_min_transactions = int(zombie_usage_min_transactions)
        # No learned parameters — this detector is rule-based — but we still
        # set ``is_fitted`` so the runner can treat it like any other model.
        self._mark_fitted()

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(
        self,
        recurring_charges: Sequence[RecurringCharge],
        *,
        transactions: pd.DataFrame | None = None,
        as_of: date | None = None,
    ) -> list[SubscriptionAlert]:
        """Run every sub-detector and return all alerts.

        Args:
            recurring_charges: From
                :meth:`~cashpulse.features.RecurrenceDetector.detect`.
            transactions: Optional unified-schema DataFrame (with a
                ``subcategory`` column). Required for zombie detection.
            as_of: Analysis date. Defaults to the most recent occurrence
                across all charges.

        Returns:
            List of :class:`SubscriptionAlert`, sorted by descending severity.
        """
        if not recurring_charges:
            return []
        as_of = as_of or _latest_date_in_charges(recurring_charges)

        alerts: list[SubscriptionAlert] = []
        alerts.extend(self._price_increase_alerts(recurring_charges))
        alerts.extend(self._cumulative_creep_alerts(recurring_charges, as_of))
        alerts.extend(self._new_subscription_alerts(recurring_charges, as_of))
        if transactions is not None:
            alerts.extend(
                self._zombie_alerts(recurring_charges, transactions, as_of)
            )
        alerts.sort(key=lambda a: a.severity, reverse=True)
        return alerts

    # ------------------------------------------------------------------
    # Sub-detectors
    # ------------------------------------------------------------------

    def _price_increase_alerts(
        self, charges: Iterable[RecurringCharge]
    ) -> list[SubscriptionAlert]:
        out: list[SubscriptionAlert] = []
        for charge in charges:
            if not charge.price_history or len(charge.price_history) < 2:
                continue
            history = sorted(charge.price_history, key=lambda x: x[0])
            prev_d, prev_amt = history[0]
            largest_jump: tuple[float, date] | None = None
            for d, amt in history[1:]:
                delta = abs(amt) - abs(prev_amt)
                if delta > self.price_change_threshold and (
                    largest_jump is None or delta > largest_jump[0]
                ):
                    largest_jump = (delta, d)
                prev_d, prev_amt = d, amt
            if largest_jump is None:
                continue
            delta, when = largest_jump
            base_amount = abs(history[0][1])
            pct_change = delta / base_amount if base_amount else 0.0
            severity = float(min(1.0, pct_change * 2 + 0.2))
            out.append(
                SubscriptionAlert(
                    kind=SubscriptionAlertKind.PRICE_INCREASE,
                    merchant=charge.merchant,
                    account_id=charge.account_id,
                    severity=severity,
                    message=(
                        f"{charge.merchant} went up ${delta:.2f} per "
                        f"{charge.period_label} cycle "
                        f"({pct_change:.0%} from the first observed price)."
                    ),
                    detected_at=when,
                    metadata={
                        "delta": delta,
                        "pct_change": pct_change,
                        "first_amount": abs(history[0][1]),
                        "latest_amount": abs(history[-1][1]),
                        "occurrences": len(history),
                    },
                )
            )
        return out

    def _cumulative_creep_alerts(
        self,
        charges: Sequence[RecurringCharge],
        as_of: date,
    ) -> list[SubscriptionAlert]:
        window_start = as_of - timedelta(days=self.cumulative_lookback_days)
        total_increase = 0.0
        offenders: list[tuple[str, float]] = []
        for charge in charges:
            history = sorted(charge.price_history, key=lambda x: x[0])
            if len(history) < 2:
                continue
            window_history = [
                (d, a) for d, a in history if window_start <= d <= as_of
            ]
            if len(window_history) < 2:
                continue
            first_amt = abs(window_history[0][1])
            last_amt = abs(window_history[-1][1])
            delta = last_amt - first_amt
            if delta > self.price_change_threshold:
                total_increase += delta
                offenders.append((charge.merchant, delta))
        if total_increase < self.cumulative_alert_threshold or not offenders:
            return []
        annualised = total_increase * (365 / self.cumulative_lookback_days)
        severity = float(min(1.0, total_increase / 30.0))
        merchants = ", ".join(f"{m} (+${d:.2f})" for m, d in offenders[:5])
        return [
            SubscriptionAlert(
                kind=SubscriptionAlertKind.CUMULATIVE_CREEP,
                merchant="<all>",
                account_id="<all>",
                severity=severity,
                message=(
                    f"Subscription costs went up ${total_increase:.2f} "
                    f"in the last {self.cumulative_lookback_days} days "
                    f"(~${annualised:.2f}/yr). Top offenders: {merchants}."
                ),
                detected_at=as_of,
                metadata={
                    "total_increase": total_increase,
                    "annualised_increase": annualised,
                    "offenders": [
                        {"merchant": m, "delta": d} for m, d in offenders
                    ],
                },
            )
        ]

    def _new_subscription_alerts(
        self,
        charges: Sequence[RecurringCharge],
        as_of: date,
    ) -> list[SubscriptionAlert]:
        cutoff = as_of - timedelta(days=self.new_subscription_lookback_days)
        out: list[SubscriptionAlert] = []
        for charge in charges:
            if not charge.price_history or len(charge.price_history) < 3:
                continue
            first_date = min(d for d, _ in charge.price_history)
            if first_date < cutoff:
                continue
            severity = 0.4
            if abs(charge.amount) > 50:
                severity = 0.6
            if abs(charge.amount) > 200:
                severity = 0.8
            out.append(
                SubscriptionAlert(
                    kind=SubscriptionAlertKind.NEW_SUBSCRIPTION,
                    merchant=charge.merchant,
                    account_id=charge.account_id,
                    severity=severity,
                    message=(
                        f"New {charge.period_label} subscription detected: "
                        f"{charge.merchant} ({_money(charge.amount)} per cycle)."
                    ),
                    detected_at=first_date,
                    metadata={
                        "first_seen": first_date.isoformat(),
                        "period_label": charge.period_label,
                        "amount": charge.amount,
                    },
                )
            )
        return out

    def _zombie_alerts(
        self,
        charges: Sequence[RecurringCharge],
        transactions: pd.DataFrame,
        as_of: date,
    ) -> list[SubscriptionAlert]:
        if "subcategory" not in transactions.columns:
            return []
        window_start = as_of - timedelta(days=self.zombie_lookback_days)
        txns = transactions.copy()
        txns["date"] = pd.to_datetime(txns["date"]).dt.date
        normalizer = MerchantNormalizer()
        txns["_norm_merchant"] = txns["description"].map(normalizer.normalize)
        recent = txns[(txns["date"] >= window_start) & (txns["date"] <= as_of)]
        out: list[SubscriptionAlert] = []
        for charge in charges:
            if charge.subcategory not in _USAGE_BEARING_SUBCATEGORIES:
                continue
            # Re-normalize the cached charge merchant with the same rules as
            # transaction descriptions so a normalizer change between Phase 2
            # (recurrence) and Phase 4 (this detector) cannot let the charge's
            # own payments masquerade as unrelated usage.
            charge_merchant = normalizer.normalize(charge.merchant)
            usage_signals = recent[
                (recent["subcategory"] == charge.subcategory)
                & (recent["account_id"] == charge.account_id)
                & (recent["_norm_merchant"] != charge_merchant)
            ]
            if len(usage_signals) >= self.zombie_usage_min_transactions:
                continue
            severity = float(min(1.0, abs(charge.amount) / 50.0))
            out.append(
                SubscriptionAlert(
                    kind=SubscriptionAlertKind.ZOMBIE,
                    merchant=charge.merchant,
                    account_id=charge.account_id,
                    severity=severity,
                    message=(
                        f"{charge.merchant} ({_money(charge.amount)}/"
                        f"{charge.period_label}) shows no usage in the last "
                        f"{self.zombie_lookback_days} days. Possible "
                        f"forgotten subscription."
                    ),
                    detected_at=as_of,
                    metadata={
                        "lookback_days": self.zombie_lookback_days,
                        "subcategory": charge.subcategory,
                    },
                )
            )
        return out

    # ------------------------------------------------------------------
    # Persistence (no learned state, but the contract still applies)
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        self._prepare_save_dir(path)
        config = {
            "price_change_threshold": self.price_change_threshold,
            "cumulative_lookback_days": self.cumulative_lookback_days,
            "cumulative_alert_threshold": self.cumulative_alert_threshold,
            "new_subscription_lookback_days": self.new_subscription_lookback_days,
            "zombie_lookback_days": self.zombie_lookback_days,
            "zombie_usage_min_transactions": self.zombie_usage_min_transactions,
        }
        (path / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> SubscriptionCreepDetector:
        cls._validate_meta(path)
        config_path = path / "config.json"
        if not config_path.exists():
            msg = f"Missing config.json in {path}"
            raise ModelLoadError(msg)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        return cls(**config)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _latest_date_in_charges(charges: Sequence[RecurringCharge]) -> date:
    latest = date.min
    for charge in charges:
        for d, _ in charge.price_history:
            if d > latest:
                latest = d
    if latest == date.min:
        return datetime.now().date()
    return latest


def _money(amount: float) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):.2f}"


def alerts_to_dataframe(alerts: Iterable[SubscriptionAlert]) -> pd.DataFrame:
    """Convenience: render alerts as a flat DataFrame."""
    records = []
    for alert in alerts:
        record = asdict(alert)
        record["kind"] = alert.kind.value
        record["detected_at"] = alert.detected_at.isoformat()
        records.append(record)
    return pd.DataFrame(records)


__all__ = [
    "SubscriptionAlert",
    "SubscriptionAlertKind",
    "SubscriptionCreepDetector",
    "alerts_to_dataframe",
]
