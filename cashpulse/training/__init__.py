"""Phase 6 — training infrastructure for CashPulse models.

Modules in this package generate synthetic training data, fine-tune the
sentence-transformer categorizer, and train the LSTM-Transformer
forecaster + Prophet/XGBoost fallback + the four ML-based anomaly
detectors. They are orchestrators on top of the existing model
interfaces in :mod:`cashpulse.models` — never replacements.
"""

from __future__ import annotations

from cashpulse.training.persona_generator import (
    ANOMALY_TYPES,
    PERSONA_TYPES,
    PersonaData,
    PersonaGenerator,
)

__all__ = [
    "ANOMALY_TYPES",
    "PERSONA_TYPES",
    "PersonaData",
    "PersonaGenerator",
]
