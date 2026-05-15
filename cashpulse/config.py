"""Configuration for CashPulse.

A single :class:`CashPulseConfig` Pydantic model holds every tunable knob.
Configuration may come from defaults, a YAML file, or CLI overrides — but
nothing in the library reaches outside this object for paths, thresholds, or
behavioural flags.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from cashpulse.exceptions import ConfigError


def _default_data_dir() -> Path:
    """Return the default per-user CashPulse data directory."""
    return Path.home() / ".cashpulse"


class CashPulseConfig(BaseModel):
    """User-facing configuration for the CashPulse pipeline.

    Attributes:
        data_dir: Directory used for the SQLite database and any cached
            artefacts. Created on first use if missing.
        database_path: Path to the SQLite database file. Defaults to
            ``<data_dir>/data.db``.
        log_level: Root log level for the ``cashpulse`` logger tree.
        strict: When True, the pipeline fails loudly on recoverable issues
            (low-confidence parser detection, encoding fallbacks, etc.). When
            False, it logs and continues with best-effort behaviour.
        default_encoding: Primary encoding tried when reading CSV files.
        fallback_encodings: Encodings attempted in order if the primary one
            fails. Some banks export Windows-1252 despite claiming UTF-8.
        min_parser_confidence: Minimum :meth:`detect` confidence a parser
            must produce before its output is accepted.
        dedup_date_window_days: Two transactions are considered candidates
            for deduplication only if their dates fall within this window.
        dedup_description_similarity: Minimum normalized description
            similarity (0-1) required to flag two transactions as duplicates.
    """

    data_dir: Path = Field(default_factory=_default_data_dir)
    database_path: Path | None = None

    log_level: str = "INFO"
    strict: bool = False

    default_encoding: str = "utf-8"
    fallback_encodings: list[str] = Field(
        default_factory=lambda: ["utf-8-sig", "cp1252", "latin-1"],
    )

    min_parser_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    dedup_date_window_days: int = Field(default=1, ge=0)
    dedup_description_similarity: float = Field(default=0.85, ge=0.0, le=1.0)

    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.upper()
        if upper not in valid:
            msg = f"log_level must be one of {sorted(valid)}, got {value!r}"
            raise ValueError(msg)
        return upper

    def model_post_init(self, __context: Any) -> None:
        """Resolve derived defaults after Pydantic initialisation."""
        if self.database_path is None:
            object.__setattr__(self, "database_path", self.data_dir / "data.db")

    def ensure_data_dir(self) -> Path:
        """Create the data directory if it doesn't exist and return its path."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir

    @classmethod
    def from_yaml(cls, path: Path) -> CashPulseConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML config file.

        Returns:
            A fully-validated :class:`CashPulseConfig`.

        Raises:
            ConfigError: If the file cannot be read or fails validation.
        """
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except OSError as e:
            msg = f"Cannot read config file {path}: {e}"
            raise ConfigError(msg) from e
        except yaml.YAMLError as e:
            msg = f"Invalid YAML in {path}: {e}"
            raise ConfigError(msg) from e

        if not isinstance(raw, dict):
            msg = f"Config root must be a mapping, got {type(raw).__name__}"
            raise ConfigError(msg)

        try:
            return cls(**raw)
        except Exception as e:
            msg = f"Invalid config in {path}: {e}"
            raise ConfigError(msg) from e


__all__ = ["CashPulseConfig"]
