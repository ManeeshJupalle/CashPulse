"""Daily cash-flow anomaly detector.

Wraps scikit-learn's :class:`~sklearn.ensemble.IsolationForest` with a
domain-specific feature extractor. Each day in the input is summarised by
the six features the architecture spec calls out, then scored by the
forest. Low decision-function scores are flagged as anomalies.

Why Isolation Forest? It's the canonical unsupervised anomaly detector
for tabular data, robust against the small-sample-size of personal
finance histories, and gives both a binary flag and a continuous score.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, ClassVar, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from cashpulse.exceptions import CashPulseError
from cashpulse.models.base import CashPulseModel, ModelLoadError

logger = logging.getLogger(__name__)


CASHFLOW_FEATURE_COLUMNS: tuple[str, ...] = (
    "net_cashflow",
    "transaction_count",
    "max_single_spend",
    "category_entropy",
    "deviation_from_day_of_week_mean",
    "deviation_from_day_of_month_mean",
)


@dataclass(frozen=True, slots=True)
class CashFlowAnomaly:
    """A single anomalous day flagged by the detector.

    Attributes:
        date: The day in question.
        score: ``IsolationForest.decision_function`` value. Lower = more
            anomalous (negative typically means anomalous).
        is_anomaly: Whether the score crossed the threshold.
        features: Snapshot of the six per-day features for inspection.
    """

    date: date
    score: float
    is_anomaly: bool
    features: dict[str, float] = field(default_factory=dict)


class CashFlowAnomalyDetector(CashPulseModel):
    """Isolation-Forest daily-spending anomaly detector.

    Args:
        n_estimators: Number of trees in the forest. Architecture spec is
            ``200``.
        contamination: Expected fraction of anomalies in training data.
            Architecture spec is ``0.02`` (~2 %).
        random_state: Reproducibility seed.
    """

    name: ClassVar[str] = "cashflow-anomaly"
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        contamination: float = 0.02,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.n_estimators = int(n_estimators)
        self.contamination = float(contamination)
        self.random_state = int(random_state)
        self._model: IsolationForest | None = None
        # Day-of-week / day-of-month mean spend, learned from training set.
        self._dow_mean_spend: dict[int, float] = {}
        self._dom_mean_spend: dict[int, float] = {}

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, transactions: pd.DataFrame) -> CashFlowAnomalyDetector:
        """Train the forest on the provided transaction history."""
        if transactions.empty:
            msg = "Cannot fit CashFlowAnomalyDetector on empty data"
            raise CashPulseError(msg)
        daily = self._aggregate_daily(transactions)
        daily_idx = cast(pd.DatetimeIndex, daily.index)
        self._dow_mean_spend = {
            int(k): float(v)
            for k, v in daily.groupby(daily_idx.day_of_week)["daily_spend"]
            .mean()
            .items()
        }
        self._dom_mean_spend = {
            int(k): float(v)
            for k, v in daily.groupby(daily_idx.day)["daily_spend"]
            .mean()
            .items()
        }
        features = self._build_features(daily)
        model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        model.fit(features[list(CASHFLOW_FEATURE_COLUMNS)].to_numpy())
        self._model = model
        self._mark_fitted()
        logger.info(
            "Fit CashFlowAnomalyDetector on %d days (%d anomalies expected)",
            len(daily),
            int(self.contamination * len(daily)),
        )
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Score every day in ``transactions``.

        Returns:
            DataFrame indexed by date with the six feature columns plus
            ``anomaly_score`` (decision-function value) and ``is_anomaly``
            (boolean from ``predict``).
        """
        self._require_fitted()
        if transactions.empty:
            return pd.DataFrame()
        if self._model is None:  # pragma: no cover — guarded by _require_fitted
            msg = "Model is unfit"
            raise CashPulseError(msg)
        daily = self._aggregate_daily(transactions)
        features = self._build_features(daily)
        matrix = features[list(CASHFLOW_FEATURE_COLUMNS)].to_numpy()
        features["anomaly_score"] = self._model.decision_function(matrix)
        features["is_anomaly"] = self._model.predict(matrix) == -1
        return features

    def detect(
        self,
        transactions: pd.DataFrame,
        *,
        only_anomalies: bool = True,
        as_of: date | None = None,
        lookback_days: int = 90,
    ) -> list[CashFlowAnomaly]:
        """Return per-day :class:`CashFlowAnomaly` records.

        Args:
            transactions: Same DataFrame as :meth:`predict`.
            only_anomalies: When True, return only days flagged as
                anomalous. When False, return every day (useful for
                visualisation).
            as_of: Only return anomalies on or after this date minus
                ``lookback_days``. Defaults to the latest transaction date.
            lookback_days: How far back from ``as_of`` to include.
        """
        scored = self.predict(transactions)
        if scored.empty:
            return []
        if as_of is None:
            as_of = pd.Timestamp(scored.index.max()).date()
        window_start = pd.Timestamp(as_of) - pd.Timedelta(days=lookback_days)
        scored = scored[scored.index >= window_start]
        rows = scored
        if only_anomalies:
            rows = rows[rows["is_anomaly"]]
        anomalies: list[CashFlowAnomaly] = []
        for idx, row in rows.iterrows():
            anomalies.append(
                CashFlowAnomaly(
                    date=pd.Timestamp(idx).date(),  # type: ignore[arg-type]
                    score=float(row["anomaly_score"]),
                    is_anomaly=bool(row["is_anomaly"]),
                    features={
                        col: float(row[col]) for col in CASHFLOW_FEATURE_COLUMNS
                    },
                )
            )
        # Most anomalous first.
        anomalies.sort(key=lambda a: a.score)
        return anomalies

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_daily(transactions: pd.DataFrame) -> pd.DataFrame:
        """Collapse transactions into one row per calendar day."""
        required = {"date", "amount"}
        missing = required - set(transactions.columns)
        if missing:
            msg = f"transactions is missing columns: {sorted(missing)}"
            raise ValueError(msg)
        df = transactions.copy().reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        signed = df["amount"].astype("float64")
        spend = signed.where(signed < 0, 0.0).abs()
        income = signed.where(signed > 0, 0.0)
        category = df["category"] if "category" in df.columns else None

        rows: list[dict[str, object]] = []
        for d, group in df.groupby("date"):
            idx = group.index
            day_signed = signed.loc[idx]
            day_spend = spend.loc[idx]
            day_income = income.loc[idx]
            cat_entropy = (
                _shannon_entropy(category.loc[idx].dropna())
                if category is not None
                else 0.0
            )
            rows.append(
                {
                    "date": d,
                    "net_cashflow": float(day_signed.sum()),
                    "transaction_count": len(group),
                    "max_single_spend": float(day_spend.max()) if len(day_spend) else 0.0,
                    "daily_spend": float(day_spend.sum()),
                    "daily_income": float(day_income.sum()),
                    "category_entropy": cat_entropy,
                }
            )
        daily = pd.DataFrame(rows).set_index("date").sort_index()
        # Reindex to a continuous date range so DoW/DoM means aren't biased.
        if not daily.empty:
            full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
            daily = daily.reindex(full_index, fill_value=0.0).rename_axis("date")
        return daily

    def _build_features(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Add DoW/DoM deviation features for scoring."""
        features = daily.copy()
        features["deviation_from_day_of_week_mean"] = features.apply(
            lambda row: _safe_deviation(
                row["daily_spend"],
                self._dow_mean_spend.get(row.name.day_of_week, 0.0),
            ),
            axis=1,
        )
        features["deviation_from_day_of_month_mean"] = features.apply(
            lambda row: _safe_deviation(
                row["daily_spend"],
                self._dom_mean_spend.get(row.name.day, 0.0),
            ),
            axis=1,
        )
        return features

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        self._require_fitted()
        self._prepare_save_dir(path)
        joblib.dump(self._model, path / "model.joblib")
        config: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "dow_mean_spend": {str(k): v for k, v in self._dow_mean_spend.items()},
            "dom_mean_spend": {str(k): v for k, v in self._dom_mean_spend.items()},
        }
        (path / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> CashFlowAnomalyDetector:
        cls._validate_meta(path)
        config_path = path / "config.json"
        model_path = path / "model.joblib"
        if not config_path.exists() or not model_path.exists():
            msg = f"Missing config or model artefact in {path}"
            raise ModelLoadError(msg)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        instance = cls(
            n_estimators=int(config["n_estimators"]),
            contamination=float(config["contamination"]),
            random_state=int(config["random_state"]),
        )
        instance._dow_mean_spend = {
            int(k): float(v) for k, v in config["dow_mean_spend"].items()
        }
        instance._dom_mean_spend = {
            int(k): float(v) for k, v in config["dom_mean_spend"].items()
        }
        instance._model = joblib.load(model_path)
        instance._mark_fitted()
        return instance


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _shannon_entropy(values: pd.Series) -> float:
    """Shannon entropy of the category distribution in ``values``."""
    if values.empty:
        return 0.0
    counts = values.value_counts(normalize=True)
    return float(-(counts * np.log2(counts.where(counts > 0, 1.0))).sum())


def _safe_deviation(actual: float, baseline: float) -> float:
    """``(actual - baseline) / max(baseline, 1)`` so a zero baseline is benign."""
    if baseline == 0:
        return 0.0
    return (actual - baseline) / baseline


__all__ = [
    "CASHFLOW_FEATURE_COLUMNS",
    "CashFlowAnomaly",
    "CashFlowAnomalyDetector",
]
