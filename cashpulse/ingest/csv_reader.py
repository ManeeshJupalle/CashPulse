"""Encoding-tolerant CSV reader.

Banks export CSVs in inconsistent encodings — Chase ships UTF-8, Bank of
America occasionally ships Windows-1252, and a few credit unions use
ISO-8859-1. :func:`read_csv_with_fallback` tries a configurable encoding list
and surfaces a clear error if every one fails.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import ParseError

logger = logging.getLogger(__name__)


def _candidate_encodings(config: CashPulseConfig) -> list[str]:
    """Return ``config.default_encoding`` followed by fallbacks, deduped."""
    seen: set[str] = set()
    ordered: list[str] = []
    for enc in [config.default_encoding, *config.fallback_encodings]:
        key = enc.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(enc)
    return ordered


def read_csv_with_fallback(
    path: Path,
    config: CashPulseConfig,
    *,
    dtype: str | None = "string",
) -> tuple[pd.DataFrame, str]:
    """Read ``path`` as CSV, trying each configured encoding in turn.

    Args:
        path: Path to the CSV file.
        config: Active CashPulse configuration. Its encoding fields control
            which encodings are attempted and in what order.
        dtype: Default pandas dtype for unparsed columns. Defaults to
            ``"string"`` so parsers can decide later how to coerce each
            column (some banks pad amounts with currency symbols, etc.).

    Returns:
        Tuple of ``(DataFrame, encoding_used)``.

    Raises:
        ParseError: If the file is missing, empty, or undecodable under any
            of the configured encodings.
    """
    if not path.exists():
        msg = f"CSV file not found: {path}"
        raise ParseError(msg)
    if path.stat().st_size == 0:
        msg = f"CSV file is empty: {path}"
        raise ParseError(msg)

    last_err: Exception | None = None
    for encoding in _candidate_encodings(config):
        try:
            df = pd.read_csv(
                path,
                encoding=encoding,
                dtype=dtype,
                skipinitialspace=True,
                keep_default_na=False,
                na_values=[""],
            )
        except UnicodeDecodeError as e:
            logger.debug("Encoding %s failed for %s: %s", encoding, path, e)
            last_err = e
            continue
        except pd.errors.EmptyDataError as e:
            msg = f"CSV file has no parseable rows: {path}"
            raise ParseError(msg) from e
        except pd.errors.ParserError as e:
            msg = f"CSV is malformed: {path}: {e}"
            raise ParseError(msg) from e

        if encoding != config.default_encoding:
            logger.info(
                "Decoded %s with fallback encoding %s", path.name, encoding
            )
        return df, encoding

    msg = (
        f"Could not decode {path} with any of the configured encodings "
        f"({_candidate_encodings(config)}): {last_err}"
    )
    raise ParseError(msg)


__all__ = ["read_csv_with_fallback"]
