"""End-to-end Phase 3 featurize pipeline.

Reads scanned + categorised transactions from the SQLite store, runs the
detectors and featurizers, persists results, and returns a summary. Used
by the ``cashpulse featurize`` CLI command and by any caller that wants
features programmatically.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from rich.console import Console
from rich.table import Table

from cashpulse.categorize.store import CategorizationStore
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.feature_store import FeatureStore
from cashpulse.features.payday_detector import (
    PaydayDetector,
    PaydayPattern,
    PaydayPatternType,
)
from cashpulse.features.recurrence_detector import (
    RecurrenceDetector,
    RecurringCharge,
)
from cashpulse.features.rolling_features import RollingFeaturizer
from cashpulse.features.transaction_features import TransactionFeaturizer

logger = logging.getLogger(__name__)


@dataclass
class FeaturizeResult:
    """Summary of one :func:`run_featurize` invocation.

    Attributes:
        total_transactions: Rows read from the categorized-transaction view.
        transaction_features_written: Rows written to ``transaction_features``.
        daily_features_written: Rows written to ``daily_features``.
        recurring_charges: Detected recurring charges.
        payday_patterns: Detected payday patterns (one per account).
    """

    total_transactions: int = 0
    transaction_features_written: int = 0
    daily_features_written: int = 0
    recurring_charges: list[RecurringCharge] = field(default_factory=list)
    payday_patterns: list[PaydayPattern] = field(default_factory=list)


def run_featurize(
    *,
    config: CashPulseConfig,
    console: Console | None = None,
) -> FeaturizeResult:
    """Compute and persist every Phase 3 feature.

    Args:
        config: Active configuration.
        console: Optional Rich console for human-facing output.

    Returns:
        A :class:`FeaturizeResult` summarising what was computed.

    Raises:
        CashPulseError: If the database has no scanned transactions.
    """
    db_path = config.database_path
    if db_path is None:
        msg = "Config has no database_path set; cannot featurize."
        raise CashPulseError(msg)
    config.ensure_data_dir()

    cat_store = CategorizationStore(db_path)
    df = cat_store.fetch_categorized()
    if df.empty:
        msg = (
            "No transactions in the database. Run "
            "`cashpulse scan --input <path>` first."
        )
        raise CashPulseError(msg)

    # Detectors.
    if console is not None:
        console.print("[cyan]Detecting payday patterns and recurring charges...[/cyan]")
    payday_patterns = PaydayDetector().detect(df)
    recurring_charges = RecurrenceDetector().detect(df)

    # Per-transaction features.
    if console is not None:
        console.print(
            f"[cyan]Computing per-transaction features for {len(df)} rows...[/cyan]"
        )
    txn_features = TransactionFeaturizer(
        payday_patterns=payday_patterns,
        recurring_charges=recurring_charges,
    ).featurize(df)
    txn_features = txn_features.rename(columns={"transaction_id": "_transaction_id"})
    # The runner needs the FK back; the categorized view exposes it as
    # ``transaction_id``. Re-attach for the store.
    txn_features.insert(0, "transaction_id", df["transaction_id"].to_numpy())
    if "_transaction_id" in txn_features.columns:
        txn_features = txn_features.drop(columns=["_transaction_id"])

    # Rolling daily features. The featurizer wants is_recurring + category
    # available so subscription burden and category shares populate.
    rolling_input = df.copy()
    rolling_input["is_recurring"] = txn_features["is_recurring"].to_numpy()
    if console is not None:
        console.print("[cyan]Computing rolling-window features...[/cyan]")
    daily_features = RollingFeaturizer().compute_daily(rolling_input)

    # Persistence.
    feature_store = FeatureStore(db_path)
    txn_written = feature_store.save_transaction_features(txn_features)
    daily_written = feature_store.save_daily_features(daily_features)
    feature_store.save_recurring_charges(recurring_charges)
    feature_store.save_payday_patterns(payday_patterns)

    result = FeaturizeResult(
        total_transactions=len(df),
        transaction_features_written=txn_written,
        daily_features_written=daily_written,
        recurring_charges=recurring_charges,
        payday_patterns=payday_patterns,
    )
    if console is not None:
        _render_summary(console, result)
    return result


# ----------------------------------------------------------------------------
# Pretty printing
# ----------------------------------------------------------------------------


def _render_summary(console: Console, result: FeaturizeResult) -> None:
    summary = Table(title="CashPulse featurize summary", show_header=False)
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", style="bold")
    summary.add_row("Transactions read", str(result.total_transactions))
    summary.add_row(
        "Per-transaction features written", str(result.transaction_features_written)
    )
    summary.add_row("Daily-feature rows written", str(result.daily_features_written))
    summary.add_row("Recurring charges detected", str(len(result.recurring_charges)))
    summary.add_row("Payday patterns detected", str(len(result.payday_patterns)))
    console.print(summary)

    if result.recurring_charges:
        charges_table = Table(title="Detected recurring charges (top 10)")
        charges_table.add_column("Merchant")
        charges_table.add_column("Account")
        charges_table.add_column("Period")
        charges_table.add_column("Amount", justify="right")
        charges_table.add_column("Confidence", justify="right")
        charges_table.add_column("Trend")
        ordered = sorted(
            result.recurring_charges, key=lambda c: abs(c.amount), reverse=True
        )[:10]
        for c in ordered:
            charges_table.add_row(
                c.merchant,
                c.account_id,
                c.period_label,
                f"{c.amount:,.2f}",
                f"{c.confidence:.0%}",
                c.trend.value,
            )
        console.print(charges_table)

    if result.payday_patterns:
        pay_table = Table(title="Detected payday cadence")
        pay_table.add_column("Account")
        pay_table.add_column("Pattern")
        pay_table.add_column("Avg amount", justify="right")
        pay_table.add_column("Median interval", justify="right")
        pay_table.add_column("Confidence", justify="right")
        pay_table.add_column("Next payday")
        for p in result.payday_patterns:
            if p.pattern == PaydayPatternType.IRREGULAR and p.confidence == 0.0:
                continue
            pay_table.add_row(
                p.account_id,
                p.pattern.value,
                f"{p.average_amount:,.2f}",
                f"{p.median_interval_days:.1f}d",
                f"{p.confidence:.0%}",
                p.next_payday.isoformat() if p.next_payday else "—",
            )
        if pay_table.row_count:
            console.print(pay_table)


__all__ = ["FeaturizeResult", "run_featurize"]
