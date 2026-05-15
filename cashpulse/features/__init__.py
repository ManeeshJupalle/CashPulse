"""Feature engineering layer.

Re-exports are added as each Phase 3 module lands.
"""

from __future__ import annotations

from cashpulse.features.feature_store import FeatureStore
from cashpulse.features.payday_detector import (
    PaydayDetector,
    PaydayPattern,
    PaydayPatternType,
)
from cashpulse.features.recurrence_detector import (
    RecurrenceDetector,
    RecurringCharge,
    RecurringTrend,
)
from cashpulse.features.rolling_features import (
    ROLLING_WINDOWS,
    TOP_LEVEL_CATEGORIES,
    RollingFeaturizer,
)
from cashpulse.features.runner import FeaturizeResult, run_featurize
from cashpulse.features.transaction_features import (
    PER_TRANSACTION_COLUMNS,
    TransactionFeaturizer,
)

__all__ = [
    "PER_TRANSACTION_COLUMNS",
    "ROLLING_WINDOWS",
    "TOP_LEVEL_CATEGORIES",
    "FeatureStore",
    "FeaturizeResult",
    "PaydayDetector",
    "PaydayPattern",
    "PaydayPatternType",
    "RecurrenceDetector",
    "RecurringCharge",
    "RecurringTrend",
    "RollingFeaturizer",
    "TransactionFeaturizer",
    "run_featurize",
]
