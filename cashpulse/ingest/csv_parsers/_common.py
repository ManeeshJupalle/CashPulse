"""Shared utilities for the bank-specific CSV parsers."""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

from cashpulse.exceptions import ParseError


def normalize_header(name: str) -> str:
    """Case- and whitespace-insensitive column-name canonicaliser.

    >>> normalize_header(" Posting Date ")
    'posting date'
    """
    return re.sub(r"\s+", " ", str(name).strip().lower())


def header_set(df: pd.DataFrame) -> set[str]:
    """Return the lowercase, whitespace-collapsed column names of ``df``."""
    return {normalize_header(c) for c in df.columns}


def column_overlap_score(
    headers: Iterable[str], required: Iterable[str], optional: Iterable[str] = ()
) -> float:
    """Compute a confidence score for column-name matching.

    Returns the fraction of ``required`` columns present, scaled to the
    [0, 0.9] range, plus up to 0.1 for matching ``optional`` columns.
    Missing any required column yields 0.

    Args:
        headers: The normalised header set of the input DataFrame.
        required: Headers that must all be present for the parser to apply.
        optional: Headers that increase confidence when present.

    Returns:
        Confidence in [0, 1].
    """
    headers = set(headers)
    required = list(required)
    optional = list(optional)

    if not required:
        return 0.0
    matched_required = sum(1 for c in required if c in headers)
    if matched_required < len(required):
        return 0.0
    base = 0.9 * (matched_required / len(required))

    bonus = 0.0
    if optional:
        bonus = 0.1 * (sum(1 for c in optional if c in headers) / len(optional))

    return min(1.0, base + bonus)


def find_column(
    df: pd.DataFrame, *candidates: str, required: bool = True
) -> str | None:
    """Find a column in ``df`` whose normalised name matches a candidate.

    Args:
        df: DataFrame to search.
        candidates: Acceptable column names (will be normalised).
        required: If True, raise :class:`ParseError` when no candidate matches.

    Returns:
        The original (un-normalised) column name, or ``None`` if not found
        and ``required`` is False.
    """
    norm_to_original: dict[str, str] = {
        normalize_header(c): str(c) for c in df.columns
    }
    for cand in candidates:
        key = normalize_header(cand)
        if key in norm_to_original:
            return norm_to_original[key]
    if required:
        msg = (
            f"Required column not found. Looked for {list(candidates)}, "
            f"have {list(df.columns)}"
        )
        raise ParseError(msg)
    return None


# A few representative date formats banks use. ``pd.to_datetime`` with a
# format list tries each in turn; using a fixed list avoids dayfirst
# ambiguity warnings.
US_DATE_FORMATS: tuple[str, ...] = (
    "%m/%d/%Y",
    "%m/%d/%y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m-%d-%Y",
    "%m-%d-%y",
)


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse a string Series of dates using a small set of US formats.

    Tries each format from :data:`US_DATE_FORMATS` and returns the first that
    fully parses without producing ``NaT``.

    Raises:
        ParseError: If no format parses every entry.
    """
    cleaned = series.astype("string").str.strip()
    blank = cleaned == ""
    for fmt in US_DATE_FORMATS:
        parsed = pd.to_datetime(cleaned, format=fmt, errors="coerce")
        if not parsed.loc[~blank].isna().any():
            return parsed

    # Final fallback: free-form parse -- slower, but catches mixed formats.
    parsed = pd.to_datetime(cleaned, errors="coerce")
    bad_mask = parsed.isna() & ~blank
    if bad_mask.any():
        bad = cleaned[bad_mask].unique()[:3].tolist()
        msg = f"Could not parse dates: examples {bad}"
        raise ParseError(msg)
    return parsed


# Strip dollar signs, ASCII whitespace, and commas from amount strings.
_AMOUNT_STRIP = re.compile(r"[$,\s]")

# Unicode minus sign (U+2212) -- some banks use it instead of ASCII hyphen.
_UNICODE_MINUS = "−"


def parse_amount(value: str | float | int | None) -> float:
    """Parse a single bank amount string into a float.

    Handles dollar signs, thousands commas, parentheses for negatives,
    Unicode minus sign (U+2212), and empty/whitespace strings (returned as
    ``0.0`` -- the caller is responsible for treating that as null where
    relevant).

    >>> parse_amount("$1,234.56")
    1234.56
    >>> parse_amount("(78.42)")
    -78.42
    >>> parse_amount("−5.00")
    -5.0
    """
    if value is None:
        return 0.0
    if isinstance(value, int | float):
        return float(value)

    s = str(value).strip()
    if not s:
        return 0.0
    s = s.replace(_UNICODE_MINUS, "-")

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1]

    s = _AMOUNT_STRIP.sub("", s)
    if not s or s == "-":
        return 0.0
    try:
        result = float(s)
    except ValueError as e:
        msg = f"Cannot parse amount {value!r}"
        raise ParseError(msg) from e
    return -result if negative else result


def parse_amount_series(series: pd.Series) -> pd.Series:
    """Vectorised :func:`parse_amount` for a Series."""
    return series.map(parse_amount).astype("float64")


def parse_optional_amount_series(series: pd.Series) -> pd.Series:
    """Like :func:`parse_amount_series` but returns NaN for blanks.

    Treats pandas' ``pd.NA``, numpy NaN, ``None``, empty strings, and the
    literal strings ``"nan"`` / ``"none"`` / ``"null"`` / ``"<na>"`` as
    missing values.
    """

    def _one(value: object) -> float:
        if value is None:
            return float("nan")
        try:
            if pd.isna(value):
                return float("nan")
        except (TypeError, ValueError):
            pass
        s = str(value).strip()
        if not s or s.lower() in {"nan", "none", "null", "<na>"}:
            return float("nan")
        return parse_amount(s)

    return series.map(_one).astype("float64")


__all__ = [
    "US_DATE_FORMATS",
    "column_overlap_score",
    "find_column",
    "header_set",
    "normalize_header",
    "parse_amount",
    "parse_amount_series",
    "parse_dates",
    "parse_optional_amount_series",
]
