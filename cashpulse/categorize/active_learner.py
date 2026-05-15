"""Stage 3 — active-learning loop with SQLite persistence.

The active learner is the user-feedback path. When a classification is
below the confidence threshold (or simply wrong by the user's lights), the
user labels the transaction; the label is stored against the normalised
merchant string and consulted on every future classification of the same
merchant.

Latest correction wins: re-categorising the same merchant overwrites the
existing row. The on-disk schema lives in :mod:`cashpulse.db.schema` so the
active learner shares the same database file as the transaction store.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from cashpulse.categorize.classifier import (
    ClassificationResult,
    ClassificationSource,
)
from cashpulse.categorize.taxonomy import CategoryLabel, is_valid_category
from cashpulse.db.schema import init_statements
from cashpulse.exceptions import CashPulseError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Correction:
    """A single user-supplied correction.

    Attributes:
        normalized_merchant: Cleaned merchant string this correction
            applies to. Comparisons are exact (case-sensitive).
        label: Taxonomy label the user assigned.
        original_label: Whatever the classifier predicted before the user
            stepped in. ``None`` if no prediction was recorded.
        original_confidence: Confidence of the original prediction.
        original_source: Which stage produced the original prediction.
        corrected_at: When the user recorded the correction.
    """

    normalized_merchant: str
    label: CategoryLabel
    original_label: CategoryLabel | None = None
    original_confidence: float = 0.0
    original_source: ClassificationSource | None = None
    corrected_at: datetime | None = None


class ActiveLearner:
    """SQLite-backed merchant-correction store.

    Args:
        db_path: Path to the CashPulse SQLite database. Parent directories
            are created as needed; the schema is initialised on first use
            (it shares :func:`cashpulse.db.schema.init_statements` with the
            transaction store, so it's safe to point at an existing DB).
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialise(self) -> None:
        with self._connect() as conn:
            for stmt in init_statements():
                conn.execute(stmt)
            conn.commit()

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def lookup(self, normalized_merchant: str) -> Correction | None:
        """Return the correction for ``normalized_merchant``, or None."""
        if not normalized_merchant:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM corrections WHERE normalized_merchant = ?",
                (normalized_merchant,),
            ).fetchone()
        return _row_to_correction(row) if row is not None else None

    def all_corrections(self) -> list[Correction]:
        """Return every stored correction, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM corrections ORDER BY corrected_at DESC, id DESC"
            ).fetchall()
        return [_row_to_correction(r) for r in rows]

    def count(self) -> int:
        """Total number of corrections stored."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM corrections").fetchone()
        return int(row["n"])

    def __iter__(self) -> Iterator[Correction]:
        return iter(self.all_corrections())

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def record(
        self,
        normalized_merchant: str,
        label: CategoryLabel,
        *,
        original_label: CategoryLabel | None = None,
        original_confidence: float = 0.0,
        original_source: ClassificationSource | None = None,
    ) -> None:
        """Persist a user correction.

        Latest correction wins: re-recording the same merchant overwrites
        the prior row.

        Args:
            normalized_merchant: The merchant string the correction is
                pinned to. Should be the output of the
                :class:`~cashpulse.categorize.normalizer.MerchantNormalizer`.
            label: User-supplied taxonomy label.
            original_label: Whatever the classifier predicted before. Used
                for auditing and for downstream "where do we get this
                wrong most?" analysis.
            original_confidence: Confidence of the original prediction.
            original_source: Stage that produced the original prediction.

        Raises:
            CashPulseError: If ``label`` is not part of the taxonomy.
        """
        if not normalized_merchant.strip():
            msg = "normalized_merchant must be non-empty"
            raise CashPulseError(msg)
        if not is_valid_category(label):
            msg = f"Label {label} is not in the taxonomy"
            raise CashPulseError(msg)

        original_cat = original_label.category if original_label else None
        original_sub = original_label.subcategory if original_label else None
        original_src = original_source.value if original_source else None

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO corrections (
                    normalized_merchant, category, subcategory,
                    original_category, original_subcategory,
                    original_confidence, original_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(normalized_merchant) DO UPDATE SET
                    category = excluded.category,
                    subcategory = excluded.subcategory,
                    original_category = excluded.original_category,
                    original_subcategory = excluded.original_subcategory,
                    original_confidence = excluded.original_confidence,
                    original_source = excluded.original_source,
                    corrected_at = datetime('now')
                """,
                (
                    normalized_merchant,
                    label.category,
                    label.subcategory,
                    original_cat,
                    original_sub,
                    float(original_confidence),
                    original_src,
                ),
            )
            conn.commit()
        logger.info(
            "Recorded correction: %r -> %s (was %s)",
            normalized_merchant,
            label,
            original_label or "<none>",
        )

    def record_from_result(
        self,
        result: ClassificationResult,
        corrected_label: CategoryLabel,
    ) -> None:
        """Convenience: record a correction directly from a classifier output."""
        self.record(
            result.normalized_merchant,
            corrected_label,
            original_label=result.label,
            original_confidence=result.confidence,
            original_source=result.source,
        )

    def remove(self, normalized_merchant: str) -> bool:
        """Delete the correction for ``normalized_merchant``.

        Returns:
            True if a row was deleted, False if none existed.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM corrections WHERE normalized_merchant = ?",
                (normalized_merchant,),
            )
            conn.commit()
        return cursor.rowcount > 0


def _row_to_correction(row: sqlite3.Row) -> Correction:
    original_label: CategoryLabel | None = None
    if row["original_category"] and row["original_subcategory"]:
        original_label = CategoryLabel(
            category=row["original_category"],
            subcategory=row["original_subcategory"],
        )
    source: ClassificationSource | None = None
    if row["original_source"]:
        try:
            source = ClassificationSource(row["original_source"])
        except ValueError:
            source = None
    corrected_at = (
        datetime.fromisoformat(row["corrected_at"])
        if row["corrected_at"]
        else None
    )
    return Correction(
        normalized_merchant=row["normalized_merchant"],
        label=CategoryLabel(
            category=row["category"], subcategory=row["subcategory"]
        ),
        original_label=original_label,
        original_confidence=float(row["original_confidence"] or 0.0),
        original_source=source,
        corrected_at=corrected_at,
    )


__all__ = ["ActiveLearner", "Correction"]
