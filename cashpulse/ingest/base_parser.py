"""Base abstractions for bank-export parsers.

Every supported bank format implements :class:`BankParser`. The
:class:`ParserRegistry` picks the best-matching parser for a given input
DataFrame at runtime, so adding support for a new bank is a one-class change.

The output of every parser is a DataFrame conforming to the unified schema
documented in the architecture spec:

============  ===========================================================
Column        Meaning
============  ===========================================================
date          Transaction date (``datetime64[ns]``)
description   Raw merchant/description string (kept verbatim for the
              categoriser to normalise later)
amount        Signed amount — negative = outflow, positive = inflow
balance       Post-transaction balance, or ``NaN`` if the bank didn't
              provide one
account_id    Stable identifier for the source account
source_file   Path of the file this row came from
raw_category  The bank's own category, if any (or ``None``)
============  ===========================================================
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cashpulse.exceptions import ParseError, SchemaError

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Unified schema constants
# ----------------------------------------------------------------------------

UNIFIED_COLUMNS: tuple[str, ...] = (
    "date",
    "description",
    "amount",
    "balance",
    "account_id",
    "source_file",
    "raw_category",
)

# pandas dtype hints for the unified schema. ``balance`` and ``raw_category``
# are nullable (the bank may not provide them), so we use ``float64`` (NaN
# stands in for null) and ``object`` (None) respectively.
UNIFIED_DTYPES: dict[str, str] = {
    "date": "datetime64[ns]",
    "description": "object",
    "amount": "float64",
    "balance": "float64",
    "account_id": "object",
    "source_file": "object",
    "raw_category": "object",
}


# ----------------------------------------------------------------------------
# UnifiedTransaction Pydantic model
# ----------------------------------------------------------------------------


class UnifiedTransaction(BaseModel):
    """One row of the unified transaction schema, with validation.

    Parsers don't have to instantiate this for every row (DataFrames are
    faster), but tests and the deduplicator can use it to validate individual
    records.

    Attributes:
        date: Transaction date. Timezone-naive timestamps are accepted; aware
            timestamps are converted to UTC and stripped.
        description: Raw description string. Whitespace is collapsed but case
            and content are preserved for the categoriser.
        amount: Signed monetary amount. Negative for outflows, positive for
            inflows.
        balance: Post-transaction balance, or ``None`` if unavailable.
        account_id: Stable identifier (e.g. ``"chase-checking-9876"``).
        source_file: Path of the file the row was read from.
        raw_category: Bank-provided category, or ``None``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    date: datetime
    description: str = Field(min_length=1)
    amount: float
    balance: float | None = None
    account_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    raw_category: str | None = None

    @field_validator("description")
    @classmethod
    def _collapse_whitespace(cls, value: str) -> str:
        collapsed = " ".join(value.split())
        if not collapsed:
            msg = "description cannot be blank"
            raise ValueError(msg)
        return collapsed

    @field_validator("date", mode="before")
    @classmethod
    def _normalise_date(cls, value: object) -> object:
        if isinstance(value, pd.Timestamp):
            ts = value.to_pydatetime()
            if ts.tzinfo is not None:
                ts = ts.astimezone(timezone.utc).replace(tzinfo=None)
            return ts
        if isinstance(value, datetime):
            if value.tzinfo is not None:
                return value.astimezone(timezone.utc).replace(tzinfo=None)
            return value
        return value


# ----------------------------------------------------------------------------
# Validation helpers
# ----------------------------------------------------------------------------


def validate_unified(df: pd.DataFrame) -> None:
    """Raise :class:`SchemaError` if ``df`` doesn't match the unified schema.

    Checks that every required column is present and that dtypes are
    compatible (date is datetime-like, numeric columns are numeric, etc.).
    This is a structural check — it does *not* validate row-level invariants
    (use :class:`UnifiedTransaction` for that).

    Args:
        df: DataFrame to inspect.

    Raises:
        SchemaError: If any required column is missing or has the wrong type.
    """
    missing = [c for c in UNIFIED_COLUMNS if c not in df.columns]
    if missing:
        msg = f"Unified schema missing columns: {missing}"
        raise SchemaError(msg)

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        msg = f"Column 'date' must be datetime64, got {df['date'].dtype}"
        raise SchemaError(msg)
    if not pd.api.types.is_numeric_dtype(df["amount"]):
        msg = f"Column 'amount' must be numeric, got {df['amount'].dtype}"
        raise SchemaError(msg)
    if not pd.api.types.is_numeric_dtype(df["balance"]):
        msg = f"Column 'balance' must be numeric, got {df['balance'].dtype}"
        raise SchemaError(msg)

    for str_col in ("description", "account_id", "source_file"):
        if df[str_col].isna().any():
            msg = f"Column '{str_col}' contains null values"
            raise SchemaError(msg)


def coerce_to_unified(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with unified-schema columns in canonical order.

    * Adds missing nullable columns (``balance``, ``raw_category``) as null.
    * Coerces dtypes (date → datetime64, amount/balance → float64).
    * Reorders columns to :data:`UNIFIED_COLUMNS`.
    * Strips and validates string columns.

    Args:
        df: A DataFrame produced by a parser.

    Returns:
        A new DataFrame in the unified schema. The input is not mutated.

    Raises:
        SchemaError: If a required non-nullable column is missing.
    """
    required = {"date", "description", "amount", "account_id", "source_file"}
    missing = required - set(df.columns)
    if missing:
        msg = f"Cannot coerce: required columns missing {sorted(missing)}"
        raise SchemaError(msg)

    out = df.copy()
    if "balance" not in out.columns:
        out["balance"] = np.nan
    if "raw_category" not in out.columns:
        out["raw_category"] = None

    out["date"] = pd.to_datetime(out["date"], errors="raise")
    out["amount"] = pd.to_numeric(out["amount"], errors="raise").astype("float64")
    out["balance"] = pd.to_numeric(out["balance"], errors="coerce").astype("float64")

    for col in ("description", "account_id", "source_file"):
        out[col] = out[col].astype("string").str.strip()
        if out[col].isna().any() or (out[col] == "").any():
            msg = f"Column '{col}' contains blank or null values after coercion"
            raise SchemaError(msg)
        out[col] = out[col].astype("object")

    out["raw_category"] = (
        out["raw_category"].astype("object").where(out["raw_category"].notna(), None)
    )

    return out[list(UNIFIED_COLUMNS)].reset_index(drop=True)


# ----------------------------------------------------------------------------
# BankParser ABC
# ----------------------------------------------------------------------------


class BankParser(ABC):
    """Abstract base class for bank-format parsers.

    A subclass must implement :meth:`detect` (cheap heuristic returning a
    confidence score) and :meth:`normalize` (full parse to the unified
    schema). The :class:`ParserRegistry` calls ``detect`` against every
    registered parser and routes the input to whoever scores highest.

    Class attributes:
        name: Human-readable identifier (e.g. ``"chase-checking"``).
              Used in logs and error messages.
    """

    name: str = ""

    @abstractmethod
    def detect(self, df: pd.DataFrame) -> float:
        """Return a confidence score in [0, 1] that this parser handles ``df``.

        Implementations should be fast — they're called against every input
        file. Heuristics typically look at column names and the format of the
        first few rows.

        Args:
            df: The raw DataFrame as read from the file (column names, types
                intact — no normalisation applied).

        Returns:
            A confidence score. 0.0 means "definitely not this format",
            1.0 means "I'm certain". The registry picks the highest score.
        """

    @abstractmethod
    def normalize(
        self,
        df: pd.DataFrame,
        *,
        source_file: str | Path,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        """Convert a raw DataFrame to the unified schema.

        Implementations are responsible for column mapping, date parsing,
        sign normalisation, description extraction, balance handling, and
        ensuring the output passes :func:`validate_unified`.

        Args:
            df: Raw DataFrame (same one passed to :meth:`detect`).
            source_file: Path or string identifying the input file. Recorded
                verbatim in the ``source_file`` column.
            account_id: Optional caller-supplied account identifier. If
                ``None``, the parser invents a stable one (e.g. its
                ``name`` + last-4 of any account number it sees).

        Returns:
            DataFrame matching the unified schema (see module docstring).

        Raises:
            ParseError: If the file looks structurally unparseable.
        """

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"


# ----------------------------------------------------------------------------
# ParserRegistry
# ----------------------------------------------------------------------------


class ParserRegistry:
    """Routes input DataFrames to the best-matching :class:`BankParser`.

    Construct an empty registry, register parser instances, then call
    :meth:`parse` to run the full detect-and-normalise pipeline:

    >>> registry = ParserRegistry(min_confidence=0.5)
    >>> registry.register(ChaseCheckingParser())
    >>> unified_df = registry.parse(raw_df, source_file="chase.csv")

    Args:
        min_confidence: Minimum :meth:`BankParser.detect` score required to
            accept a parser's verdict. If the best parser's score falls below
            this, :meth:`parse` raises :class:`ParseError`.
    """

    def __init__(self, min_confidence: float = 0.5) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            msg = f"min_confidence must be in [0, 1], got {min_confidence}"
            raise ValueError(msg)
        self.min_confidence = min_confidence
        self._parsers: list[BankParser] = []

    def register(self, parser: BankParser) -> None:
        """Add a parser to the registry.

        Args:
            parser: A concrete :class:`BankParser` instance.

        Raises:
            ValueError: If the parser's ``name`` is already registered.
        """
        if not isinstance(parser, BankParser):  # type: ignore[unreachable]
            msg = f"Expected BankParser, got {type(parser).__name__}"  # type: ignore[unreachable]
            raise TypeError(msg)
        existing = {p.name for p in self._parsers}
        if parser.name in existing:
            msg = f"Parser name {parser.name!r} already registered"
            raise ValueError(msg)
        self._parsers.append(parser)

    def register_all(self, parsers: Iterable[BankParser]) -> None:
        """Register multiple parsers in one call."""
        for p in parsers:
            self.register(p)

    @property
    def parsers(self) -> tuple[BankParser, ...]:
        """The tuple of currently-registered parsers (read-only view)."""
        return tuple(self._parsers)

    def score(self, df: pd.DataFrame) -> list[tuple[BankParser, float]]:
        """Return ``(parser, confidence)`` pairs sorted by descending confidence."""
        scored: list[tuple[BankParser, float]] = []
        for parser in self._parsers:
            try:
                conf = float(parser.detect(df))
            except Exception as e:
                logger.warning("Parser %r raised during detect(): %s", parser.name, e)
                conf = 0.0
            conf = max(0.0, min(1.0, conf))
            scored.append((parser, conf))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def detect_parser(self, df: pd.DataFrame) -> tuple[BankParser, float]:
        """Pick the best parser for ``df``.

        Args:
            df: Raw DataFrame to classify.

        Returns:
            ``(parser, confidence)`` for the highest-scoring parser.

        Raises:
            ParseError: If no parsers are registered, or the best parser
                falls below :attr:`min_confidence`.
        """
        if not self._parsers:
            raise ParseError("No parsers registered")
        scored = self.score(df)
        best, conf = scored[0]
        if conf < self.min_confidence:
            top3 = ", ".join(f"{p.name}={c:.2f}" for p, c in scored[:3])
            msg = (
                f"No parser matched with confidence >= {self.min_confidence:.2f}. "
                f"Top candidates: {top3}. Try adding a parser for this bank's "
                f"export format."
            )
            raise ParseError(msg)
        return best, conf

    def parse(
        self,
        df: pd.DataFrame,
        *,
        source_file: str | Path,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        """Run the full pipeline: detect → normalize → validate.

        Args:
            df: Raw DataFrame as read from disk.
            source_file: Path/identifier recorded in the output rows.
            account_id: Optional account identifier passed to the parser.

        Returns:
            DataFrame in the unified schema (passes
            :func:`validate_unified`).

        Raises:
            ParseError: If no parser matches the input.
            SchemaError: If the chosen parser's output is malformed.
        """
        parser, conf = self.detect_parser(df)
        logger.info(
            "Selected parser %r (confidence=%.2f) for %s",
            parser.name,
            conf,
            source_file,
        )
        raw = parser.normalize(df, source_file=str(source_file), account_id=account_id)
        normalized = coerce_to_unified(raw)
        validate_unified(normalized)
        return normalized


# ----------------------------------------------------------------------------
# Default registry factory
# ----------------------------------------------------------------------------


def default_registry(min_confidence: float = 0.5) -> ParserRegistry:
    """Build a :class:`ParserRegistry` pre-loaded with all built-in parsers.

    Imports the concrete parser modules lazily so a caller who only needs the
    base classes (e.g. for testing or for registering custom parsers) doesn't
    have to pay their import cost.

    Args:
        min_confidence: Forwarded to the :class:`ParserRegistry` constructor.

    Returns:
        Registry with every CSV / OFX parser CashPulse ships registered.
    """
    registry = ParserRegistry(min_confidence=min_confidence)

    # Local imports keep the dependency graph one-directional.
    # The OFX/QFX parser is NOT registered here — it dispatches by file
    # extension rather than DataFrame inspection, so the scan layer routes
    # those files directly to :class:`~cashpulse.ingest.ofx_parser.OFXParser`.
    try:
        from cashpulse.ingest.csv_parsers import builtin_csv_parsers

        registry.register_all(builtin_csv_parsers())
    except ImportError:
        # No CSV parsers implemented yet — registry stays empty. The CLI's
        # ParseError message will guide the user.
        pass

    return registry


__all__ = [
    "UNIFIED_COLUMNS",
    "UNIFIED_DTYPES",
    "BankParser",
    "ParserRegistry",
    "UnifiedTransaction",
    "coerce_to_unified",
    "default_registry",
    "validate_unified",
]
