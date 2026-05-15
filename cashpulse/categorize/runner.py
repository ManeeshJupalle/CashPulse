"""End-to-end categorize pipeline.

Loads transactions from the local SQLite store, instantiates the three
classifier stages, runs every description through the combined classifier,
and persists results back to the ``transaction_categories`` table. Designed
to be importable as a library function (:func:`run_categorize`) and used
directly by the ``cashpulse categorize`` CLI command.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from cashpulse.categorize.active_learner import ActiveLearner
from cashpulse.categorize.classifier import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    ClassificationResult,
    ClassificationSource,
    TransactionClassifier,
)
from cashpulse.categorize.embedder import TransactionEmbedder
from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.rule_engine import RuleEngine
from cashpulse.categorize.store import CategorizationStore
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError, ModelError

logger = logging.getLogger(__name__)


@dataclass
class CategorizeResult:
    """Outcome of one :func:`run_categorize` invocation.

    Attributes:
        total: Total transactions read from the store.
        classified: Number written to ``transaction_categories``.
        needs_review: Number that fell below the confidence threshold.
        source_breakdown: ``ClassificationSource`` -> count.
        category_counts: ``(category, subcategory)`` -> count.
    """

    total: int = 0
    classified: int = 0
    needs_review: int = 0
    source_breakdown: dict[ClassificationSource, int] = field(default_factory=dict)
    category_counts: dict[tuple[str, str], int] = field(default_factory=dict)


def _default_pretrained_path(config: CashPulseConfig | None) -> Path:
    """Where on disk a fine-tuned categorizer bundle would live."""
    base = config.data_dir if config is not None else CashPulseConfig().data_dir
    return base / "models" / "categorizer"


def build_classifier(
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    db_path: Path | None = None,
    skip_embedder: bool = False,
    pretrained_path: Path | None = None,
    config: CashPulseConfig | None = None,
) -> TransactionClassifier:
    """Construct a fully-wired :class:`TransactionClassifier`.

    Args:
        confidence_threshold: Below this, results are flagged
            ``needs_review``.
        db_path: SQLite path used by the :class:`ActiveLearner`. When
            ``None``, the active learner is omitted (Stage 3 disabled).
        skip_embedder: For tests / fast-paths that don't need Stage 2.
            The embedder is still constructed but its centroids aren't
            fitted; calls to :meth:`classify` may still hit it for
            low-confidence cases, so prefer keeping this False in
            production.
        pretrained_path: Explicit path to a fine-tuned categorizer
            bundle (Phase 6 output). When omitted, auto-discovery checks
            ``<data_dir>/models/categorizer`` and uses it if present.
        config: Optional :class:`CashPulseConfig`; used for
            auto-discovering the pretrained bundle when
            ``pretrained_path`` is omitted.

    Returns:
        A ready-to-use classifier. Uses the fine-tuned encoder +
        centroids when a bundle is available, otherwise falls back to
        the dictionary-based centroid fit.

    Raises:
        CashPulseError: If the embedder fails to initialise.
    """
    normalizer = MerchantNormalizer()
    merchant_db = MerchantDatabase.load_default()
    rule_engine = RuleEngine(normalizer=normalizer, merchant_db=merchant_db)

    auto_path = pretrained_path or _default_pretrained_path(config)
    use_pretrained = (
        not skip_embedder
        and auto_path is not None
        and (auto_path / "meta.json").exists()
    )
    embedder: TransactionEmbedder
    if use_pretrained:
        try:
            embedder = TransactionEmbedder.load_pretrained(
                auto_path, normalizer=normalizer
            )
            logger.info("Using fine-tuned categorizer from %s", auto_path)
        except ModelError as e:
            msg = (
                f"Pretrained categorizer at {auto_path} failed to load: {e}. "
                "Falling back to dictionary centroids."
            )
            logger.warning(msg)
            embedder = TransactionEmbedder(normalizer=normalizer)
            try:
                embedder.fit_from_merchant_db(merchant_db)
            except Exception as fit_err:
                inner = f"Could not initialise sentence-transformer embedder: {fit_err}"
                raise CashPulseError(inner) from fit_err
    else:
        embedder = TransactionEmbedder(normalizer=normalizer)
        if not skip_embedder:
            try:
                embedder.fit_from_merchant_db(merchant_db)
            except Exception as e:
                inner = f"Could not initialise sentence-transformer embedder: {e}"
                raise CashPulseError(inner) from e

    active_learner = ActiveLearner(db_path) if db_path is not None else None
    return TransactionClassifier(
        rule_engine=rule_engine,
        embedder=embedder,
        active_learner=active_learner,
        confidence_threshold=confidence_threshold,
        normalizer=normalizer,
    )


def run_categorize(
    *,
    config: CashPulseConfig,
    console: Console | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    classifier: TransactionClassifier | None = None,
) -> CategorizeResult:
    """Categorise every transaction stored in the local SQLite database.

    Args:
        config: Active CashPulse configuration.
        console: Optional rich Console for human-facing output.
        confidence_threshold: Threshold below which results are flagged
            ``needs_review``.
        classifier: Optional pre-built classifier. Useful in tests so the
            model only gets loaded once. When ``None``, a fresh classifier
            is built inside this call.

    Returns:
        A :class:`CategorizeResult` summarising the run.

    Raises:
        CashPulseError: If the database is empty or unreachable.
    """
    db_path = config.database_path
    if db_path is None:
        msg = "Config has no database_path set; cannot categorize."
        raise CashPulseError(msg)
    config.ensure_data_dir()

    store = CategorizationStore(db_path)
    df = store.fetch_transactions()
    if df.empty:
        msg = (
            "No transactions in the database. Run "
            "`cashpulse scan --input <path>` first."
        )
        raise CashPulseError(msg)

    if classifier is None:
        if console is not None:
            console.print(
                "[cyan]Loading classifier (rule engine + sentence-transformer)..."
                "[/cyan]"
            )
        classifier = build_classifier(
            confidence_threshold=confidence_threshold,
            db_path=db_path,
            config=config,
        )

    descriptions = df["description"].tolist()
    transaction_ids = df["id"].tolist()

    if console is not None:
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task(
                f"Classifying {len(descriptions)} transactions...",
                total=len(descriptions),
            )
            results = []
            for description in descriptions:
                results.append(classifier.classify(description))
                progress.update(task, advance=1)
    else:
        results = classifier.classify_many(descriptions)

    rows: list[tuple[int, ClassificationResult]] = list(
        zip(transaction_ids, results, strict=True)
    )
    written = store.upsert_many(rows)

    result = CategorizeResult(total=len(df), classified=written)
    for r in results:
        if r.needs_review:
            result.needs_review += 1
        result.source_breakdown[r.source] = (
            result.source_breakdown.get(r.source, 0) + 1
        )
        key = (r.label.category, r.label.subcategory)
        result.category_counts[key] = result.category_counts.get(key, 0) + 1

    if console is not None:
        _render_summary(console, result, store)

    return result


def _render_summary(
    console: Console,
    result: CategorizeResult,
    store: CategorizationStore,
) -> None:
    """Pretty-print the classification breakdown."""
    table = Table(title="CashPulse categorize summary", show_header=False)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="bold")
    table.add_row("Total transactions", str(result.total))
    table.add_row("Classified", str(result.classified))
    table.add_row("Need review", str(result.needs_review))
    if result.total:
        coverage = (result.total - result.needs_review) / result.total
        table.add_row("Confident coverage", f"{coverage:.1%}")
    for source, count in sorted(result.source_breakdown.items(), key=lambda x: x[0]):
        table.add_row(f"  via {source.value}", str(count))
    console.print(table)

    distribution = store.category_distribution()
    if not distribution.empty:
        cat_table = Table(title="Top categories", show_header=True)
        cat_table.add_column("Category")
        cat_table.add_column("Subcategory")
        cat_table.add_column("Count", justify="right")
        cat_table.add_column("Total amount", justify="right")
        for row in distribution.head(10).itertuples(index=False):
            cat_table.add_row(
                str(row.category),
                str(row.subcategory),
                str(int(row.n_transactions)),  # type: ignore[arg-type]
                f"{float(row.total_amount):,.2f}",  # type: ignore[arg-type]
            )
        console.print(cat_table)


__all__ = ["CategorizeResult", "build_classifier", "run_categorize"]
