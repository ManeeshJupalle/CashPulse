"""Custom exception hierarchy for CashPulse.

All CashPulse-specific errors derive from :class:`CashPulseError` so callers
can catch the umbrella type when they don't care which subsystem failed.
"""

from __future__ import annotations


class CashPulseError(Exception):
    """Base class for all CashPulse exceptions."""


class ParseError(CashPulseError):
    """Raised when an input file cannot be parsed.

    This covers malformed CSVs, unknown bank formats, encoding failures, and
    any other failure to extract structured data from a source file.
    """


class SchemaError(CashPulseError):
    """Raised when data does not conform to the expected unified schema."""


class ModelError(CashPulseError):
    """Raised when a model fails to train, load, or run inference."""


class ConfigError(CashPulseError):
    """Raised when configuration is invalid or missing required values."""


__all__ = [
    "CashPulseError",
    "ConfigError",
    "ModelError",
    "ParseError",
    "SchemaError",
]
