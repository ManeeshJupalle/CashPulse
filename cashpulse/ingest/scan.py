"""End-to-end ``scan`` pipeline: file discovery → parse → dedupe → store.

Wired up by the :func:`cashpulse.cli.scan` Click command. Importable
directly for tests and library use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from cashpulse.config import CashPulseConfig
from cashpulse.db.store import TransactionStore
from cashpulse.exceptions import ParseError
from cashpulse.ingest.base_parser import (
    UNIFIED_COLUMNS,
    coerce_to_unified,
    default_registry,
    validate_unified,
)
from cashpulse.ingest.csv_reader import read_csv_with_fallback
from cashpulse.ingest.deduplicator import Deduplicator, DedupReport
from cashpulse.ingest.ofx_parser import OFXParser

logger = logging.getLogger(__name__)


SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".ofx", ".qfx"})


@dataclass
class ScanResult:
    """Structured outcome of a scan run.

    Attributes:
        files_processed: Paths successfully parsed.
        files_failed: Paths that raised :class:`ParseError`, paired with the
            error message (only populated when ``strict=False`` in config).
        transactions: The deduplicated unified-schema DataFrame.
        rows_inserted: New rows persisted to the database (excluding rows
            ignored as exact SQL duplicates).
        dedup_report: Full :class:`DedupReport` from the deduplicator.
    """

    files_processed: list[Path] = field(default_factory=list)
    files_failed: list[tuple[Path, str]] = field(default_factory=list)
    transactions: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=list(UNIFIED_COLUMNS))
    )
    rows_inserted: int = 0
    dedup_report: DedupReport | None = None


def discover_files(input_path: Path) -> list[Path]:
    """Return every supported bank-export file under ``input_path``.

    If ``input_path`` is a single file, it must have a supported extension
    or :class:`ParseError` is raised. Directories are walked recursively;
    the result is sorted to keep scan output deterministic.

    Args:
        input_path: A file or directory.

    Returns:
        A deterministic, sorted list of matching paths.

    Raises:
        ParseError: If ``input_path`` is a file with an unsupported
            extension, or if no matching files exist under a directory.
    """
    if not input_path.exists():
        msg = f"Input path does not exist: {input_path}"
        raise ParseError(msg)

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            msg = (
                f"Unsupported file extension {input_path.suffix!r}. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
            raise ParseError(msg)
        return [input_path]

    matches = sorted(
        p
        for p in input_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not matches:
        msg = (
            f"No bank exports found under {input_path}. "
            f"Looking for {sorted(SUPPORTED_EXTENSIONS)}."
        )
        raise ParseError(msg)
    return matches


def parse_file(path: Path, config: CashPulseConfig) -> pd.DataFrame:
    """Dispatch ``path`` to the right parser and return its unified output.

    CSV files go through :func:`read_csv_with_fallback` and the auto-
    detecting :class:`~cashpulse.ingest.base_parser.ParserRegistry`;
    OFX/QFX files go through :class:`~cashpulse.ingest.ofx_parser.OFXParser`.

    Args:
        path: A single bank-export file.
        config: Active configuration.

    Returns:
        Unified-schema DataFrame.

    Raises:
        ParseError: If the file cannot be parsed.
    """
    suffix = path.suffix.lower()
    if suffix in OFXParser.SUPPORTED_EXTENSIONS:
        return OFXParser().parse(path)
    if suffix == ".csv":
        df, encoding_used = read_csv_with_fallback(path, config)
        logger.debug("Read %s (%d rows) using %s", path.name, len(df), encoding_used)
        registry = default_registry(min_confidence=config.min_parser_confidence)
        if df.empty:
            msg = f"CSV file contains no transaction rows: {path}"
            raise ParseError(msg)
        normalized = registry.parse(df, source_file=str(path))
        return coerce_to_unified(normalized)
    msg = f"Unsupported extension: {path.suffix!r}"
    raise ParseError(msg)


def run_scan(
    *,
    input_path: Path,
    config: CashPulseConfig,
    console: Console | None = None,
) -> ScanResult:
    """Run the full scan pipeline.

    1. Discover supported files under ``input_path``.
    2. Parse each one (errors collected unless ``config.strict``).
    3. Concatenate, validate, deduplicate.
    4. Persist to the SQLite store.
    5. Render a summary via ``console`` if provided.

    Args:
        input_path: File or directory.
        config: Active configuration.
        console: Optional :class:`rich.console.Console`. If omitted, no
            human-facing output is produced (useful in tests).

    Returns:
        A :class:`ScanResult` with everything the caller might inspect.

    Raises:
        ParseError: If no files were discovered, or any single file failed
            in ``--strict`` mode.
    """
    result = ScanResult()
    files = discover_files(input_path)
    if console is not None:
        console.print(
            f"[cyan]Found {len(files)} bank export file(s) under "
            f"{input_path}.[/cyan]"
        )

    frames: list[pd.DataFrame] = []
    for path in files:
        try:
            frame = parse_file(path, config)
        except ParseError as e:
            if config.strict:
                raise
            logger.warning("Failed to parse %s: %s", path, e)
            result.files_failed.append((path, str(e)))
            if console is not None:
                console.print(f"[yellow]Skipped {path.name}: {e}[/yellow]")
            continue
        result.files_processed.append(path)
        frames.append(frame)

    if not frames:
        msg = (
            f"No files parsed successfully. Failed files: "
            f"{[p.name for p, _ in result.files_failed]}"
        )
        raise ParseError(msg)

    combined = pd.concat(frames, ignore_index=True)
    validate_unified(combined)

    report = Deduplicator(config).deduplicate(combined)
    result.transactions = report.transactions
    result.dedup_report = report

    config.ensure_data_dir()
    db_path = config.database_path
    assert db_path is not None
    store = TransactionStore(db_path)
    result.rows_inserted = store.insert_transactions(report.transactions)

    if console is not None:
        _render_summary(console, result, db_path=db_path)

    return result


def _render_summary(
    console: Console, result: ScanResult, *, db_path: Path
) -> None:
    """Pretty-print a summary table to the user."""
    txns = result.transactions
    date_min = txns["date"].min() if not txns.empty else None
    date_max = txns["date"].max() if not txns.empty else None
    rep = result.dedup_report

    table = Table(title="CashPulse scan summary", show_header=False)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="bold")
    table.add_row("Files parsed", str(len(result.files_processed)))
    table.add_row("Files skipped", str(len(result.files_failed)))
    table.add_row("Transactions (post-dedup)", str(len(txns)))
    table.add_row("New rows persisted", str(result.rows_inserted))
    table.add_row("Duplicates removed", str(rep.num_removed if rep else 0))
    table.add_row("Transfer pairs detected", str(rep.num_transfer_pairs if rep else 0))
    if date_min is not None and date_max is not None:
        table.add_row(
            "Date range",
            f"{date_min.strftime('%Y-%m-%d')} -> {date_max.strftime('%Y-%m-%d')}",
        )
    table.add_row("Database", str(db_path))
    console.print(table)

    if result.files_failed:
        console.print("[yellow]Skipped files:[/yellow]")
        for path, error in result.files_failed:
            console.print(f"  • {path}: {error}")


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ScanResult",
    "discover_files",
    "parse_file",
    "run_scan",
]
