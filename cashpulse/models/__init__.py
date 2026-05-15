"""Phase 4 model layer.

Re-exports land as each model module is added.
"""

from __future__ import annotations

from cashpulse.models.base import CashPulseModel, ModelLoadError, ModelSaveError
from cashpulse.models.runner import (
    PredictResult,
    TrainResult,
    run_predict,
    run_train,
)
from cashpulse.models.store import ModelStore
from cashpulse.models.walk_forward import (
    WalkForwardFold,
    WalkForwardResult,
    WalkForwardValidator,
)

__all__ = [
    "CashPulseModel",
    "ModelLoadError",
    "ModelSaveError",
    "ModelStore",
    "PredictResult",
    "TrainResult",
    "WalkForwardFold",
    "WalkForwardResult",
    "WalkForwardValidator",
    "run_predict",
    "run_train",
]
