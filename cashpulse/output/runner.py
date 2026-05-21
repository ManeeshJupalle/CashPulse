"""End-to-end ``analyze`` / ``report`` orchestration.

Runs every prior phase in sequence (scan → categorize → featurize →
train → predict), assembles the vital-signs snapshot, and hands off to
the renderers for the terminal panel and the PDF exporter. Used by both
the ``cashpulse analyze`` and ``cashpulse report`` CLI commands.

Skipping behaviour:

* When ``--input`` is omitted, the existing SQLite store is used as-is.
* When the models directory is empty (or partial), the training phase is
  invoked automatically before prediction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rich.console import Console

from cashpulse.categorize.runner import run_categorize
from cashpulse.categorize.store import CategorizationStore
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.feature_store import FeatureStore
from cashpulse.features.recurrence_detector import RecurringCharge
from cashpulse.features.runner import run_featurize
from cashpulse.ingest.scan import run_scan
from cashpulse.models.runner import (
    PredictResult,
    TrainResult,
    run_predict,
    run_train,
)
from cashpulse.models.store import ModelStore
from cashpulse.output.pdf_export import export_pdf_report
from cashpulse.output.report_generator import render_vital_signs_report
from cashpulse.output.vital_signs import VitalSigns, compute_vital_signs

logger = logging.getLogger(__name__)


@dataclass
class AnalyzeResult:
    """Output of :func:`run_analyze`.

    Attributes:
        vital_signs: Computed financial vital signs.
        predict_result: Raw prediction output for callers that need more
            than the headline metrics.
        train_result: Present only when training was triggered as part of
            ``analyze``.
        scan_count: Number of new rows persisted during the scan step
            (``0`` when ``--input`` was omitted).
    """

    vital_signs: VitalSigns
    predict_result: PredictResult
    train_result: TrainResult | None = None
    scan_count: int = 0


def run_analyze(
    *,
    config: CashPulseConfig,
    input_path: Path | None = None,
    retrain: bool = False,
    console: Console | None = None,
) -> AnalyzeResult:
    """Run the full pipeline end-to-end.

    Args:
        config: Active configuration.
        input_path: When set, runs ``scan`` first to ingest fresh data.
        retrain: Force a fresh ``run_train`` even when models already
            exist on disk.
        console: Optional Rich console for human-facing output.

    Returns:
        :class:`AnalyzeResult` carrying the prediction outputs and the
        derived vital signs.

    Raises:
        CashPulseError: If any stage of the pipeline fails (the original
            error is re-raised; this function does not swallow them).
    """
    scan_count = 0
    if input_path is not None:
        if console is not None:
            console.print(f"[bold]Step 1/5:[/bold] scanning {input_path}")
        scan_result = run_scan(
            input_path=input_path,
            config=config,
            console=console,
        )
        scan_count = scan_result.rows_inserted

    # Categorise — idempotent at the SQL level; cheap to re-run.
    if console is not None:
        console.print("[bold]Step 2/5:[/bold] categorising transactions")
    run_categorize(config=config, console=console)

    if console is not None:
        console.print("[bold]Step 3/5:[/bold] engineering features")
    run_featurize(config=config, console=console)

    # Train (or re-use existing models).
    train_result: TrainResult | None = None
    needs_training = retrain or _models_dir_empty(config)
    if needs_training:
        if console is not None:
            console.print("[bold]Step 4/5:[/bold] training models")
        train_result = run_train(config=config, console=console)
    elif console is not None:
        console.print(
            "[bold]Step 4/5:[/bold] reusing existing trained models "
            "(pass --retrain to refresh)"
        )

    if console is not None:
        console.print("[bold]Step 5/5:[/bold] generating predictions")
    predict_result = run_predict(config=config, console=console)

    # Compute the vital signs on top of the stored daily features.
    transactions, daily, recurring = _load_supporting_data(config)
    vs = compute_vital_signs(
        predict_result=predict_result,
        daily=daily,
        transactions=transactions,
        recurring_charges=recurring,
    )

    if console is not None:
        render_vital_signs_report(vs, console=console)

    return AnalyzeResult(
        vital_signs=vs,
        predict_result=predict_result,
        train_result=train_result,
        scan_count=scan_count,
    )


def run_report(
    *,
    config: CashPulseConfig,
    input_path: Path | None,
    output: Path | None,
    report_format: str,
    console: Console | None = None,
) -> tuple[VitalSigns, Path | None]:
    """Generate the vital-signs report in ``terminal`` or ``pdf`` form.

    Args:
        config: Active configuration.
        input_path: Optional file/dir to scan in before reporting.
        output: PDF output path (required when ``report_format == 'pdf'``).
        report_format: ``"terminal"`` or ``"pdf"``.
        console: Optional Rich console.

    Returns:
        ``(VitalSigns, path)`` — ``path`` is the PDF written, or ``None``
        for terminal reports.
    """
    fmt = report_format.lower()
    if fmt not in {"terminal", "pdf"}:
        msg = f"report_format must be 'terminal' or 'pdf', got {report_format!r}"
        raise CashPulseError(msg)
    if fmt == "pdf" and output is None:
        msg = "Output path is required for PDF reports."
        raise CashPulseError(msg)

    analyze = run_analyze(
        config=config,
        input_path=input_path,
        console=console if fmt == "terminal" else None,
    )
    if fmt == "terminal":
        return analyze.vital_signs, None

    _, daily, _ = _load_supporting_data(config)
    pdf_path = export_pdf_report(
        vital_signs=analyze.vital_signs,
        forecast=analyze.predict_result.forecast,
        daily=daily,
        output_path=output,  # type: ignore[arg-type]
    )
    if console is not None:
        console.print(f"[green]Wrote PDF report to[/green] {pdf_path}")
    return analyze.vital_signs, pdf_path


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _models_dir_empty(config: CashPulseConfig) -> bool:
    config.ensure_data_dir()
    model_dir = config.data_dir / "models"
    if not model_dir.exists():
        return True
    if not any(model_dir.iterdir()):
        return True
    # A "ready" models dir has at least the subscription-creep detector
    # (always trainable). Check for it via :class:`ModelStore`.
    from cashpulse.models.anomaly.subscription_creep import (
        SubscriptionCreepDetector,
    )

    store = ModelStore(model_dir)
    return not store.exists(SubscriptionCreepDetector)


def _load_supporting_data(
    config: CashPulseConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[RecurringCharge]]:
    """Load categorised transactions, daily features, and recurring charges."""
    db_path = config.database_path
    if db_path is None:
        msg = "Config has no database_path set"
        raise CashPulseError(msg)
    config.ensure_data_dir()
    cat_store = CategorizationStore(db_path)
    transactions = cat_store.fetch_categorized_with_features()
    feature_store = FeatureStore(db_path)
    daily = feature_store.fetch_daily_features()
    recurring: list[RecurringCharge] = feature_store.fetch_recurring_charges()
    return transactions, daily, recurring


__all__ = [
    "AnalyzeResult",
    "run_analyze",
    "run_report",
]
