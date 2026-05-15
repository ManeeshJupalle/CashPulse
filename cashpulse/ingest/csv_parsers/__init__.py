"""Bank-specific CSV parser implementations.

Each module exports one or more :class:`~cashpulse.ingest.base_parser.BankParser`
subclasses. The :func:`builtin_csv_parsers` factory returns instances of every
parser CashPulse ships, in a stable order, ready for
:class:`~cashpulse.ingest.base_parser.ParserRegistry.register_all`.
"""

from __future__ import annotations

from cashpulse.ingest.base_parser import BankParser
from cashpulse.ingest.csv_parsers.bofa import BankOfAmericaCheckingParser
from cashpulse.ingest.csv_parsers.capital_one import CapitalOneParser
from cashpulse.ingest.csv_parsers.chase import (
    ChaseCheckingParser,
    ChaseCreditCardParser,
)


def builtin_csv_parsers() -> list[BankParser]:
    """Return one instance of every built-in CSV parser."""
    return [
        ChaseCheckingParser(),
        ChaseCreditCardParser(),
        BankOfAmericaCheckingParser(),
        CapitalOneParser(),
    ]


__all__ = [
    "BankOfAmericaCheckingParser",
    "CapitalOneParser",
    "ChaseCheckingParser",
    "ChaseCreditCardParser",
    "builtin_csv_parsers",
]
