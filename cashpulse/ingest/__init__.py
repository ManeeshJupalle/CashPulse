"""Bank-export ingestion layer.

Public surface:

* :class:`BankParser` — abstract base every format-specific parser implements.
* :class:`UnifiedTransaction` — Pydantic model for a single normalized row.
* :class:`ParserRegistry` — chooses the best parser for an input DataFrame.
* :func:`default_registry` — registry pre-loaded with all built-in parsers.
* :data:`UNIFIED_COLUMNS` — column order/dtypes for the unified schema.
"""

from __future__ import annotations

from cashpulse.ingest.base_parser import (
    UNIFIED_COLUMNS,
    UNIFIED_DTYPES,
    BankParser,
    ParserRegistry,
    UnifiedTransaction,
    coerce_to_unified,
    default_registry,
    validate_unified,
)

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
