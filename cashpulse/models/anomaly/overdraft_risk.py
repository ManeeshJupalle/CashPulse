"""Overdraft-risk predictor (XGBoost + SHAP).

Predicts ``P(min balance over next horizon_days < overdraft_threshold)``.
Each training example is a daily "snapshot" of the user's finances; the
label is whether the upcoming-window balance actually dipped below the
threshold.

Features (per spec):
* current balance
* days until next detected payday
* sum of upcoming recurring charges in the horizon
* rolling spend rate (7-day, 14-day, 30-day)
* day-of-month (captures end/start-of-month bill clusters)
* average daily spend over the prior 30 days

Explainability: SHAP values per feature per prediction, so the UI can say
"the big drivers are: rent due in 5 days ($1,450), payday in 13 days,
$200/day burn rate".
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from cashpulse.exceptions import CashPulseError
from cashpulse.features.payday_detector import PaydayPattern
from cashpulse.features.recurrence_detector import RecurringCharge
from cashpulse.models.base import CashPulseModel, ModelLoadError

logger = logging.getLogger(__name__)


OVERDRAFT_FEATURE_COLUMNS: tuple[str, ...] = (
    "balance",
    "days_to_next_payday",
    "upcoming_recurring_total",
    "rolling_spend_7d",
    "rolling_spend_14d",
    "rolling_spend_30d",
    "avg_daily_spend_30d",
    "day_of_month",
)


@dataclass(frozen=True, slots=True)
class OverdraftPrediction:
    """A single overdraft-risk prediction.

    Attributes:
        as_of: The day the prediction was made (a snapshot of state).
        horizon_days: Window the model is predicting over.
        probability: ``P(min balance < threshold)`` in the horizon, ``[0, 1]``.
        risk_band: Categorical bucket of ``probability``: ``"low"`` /
            ``"moderate"`` / ``"high"``.
        feature_contributions: SHAP values per feature. Positive means the
            feature pushed risk *up*. Empty when SHAP cannot run.
        feature_values: Snapshot of the input feature row.
    """

    as_of: date
    horizon_days: int
    probability: float
    risk_band: str
    feature_contributions: dict[str, float] = field(default_factory=dict)
    feature_values: dict[str, float] = field(default_factory=dict)


class OverdraftRiskPredictor(CashPulseModel):
    """XGBoost-based overdraft-risk model with SHAP explanations.

    Args:
        horizon_days: Window the model predicts over. Defaults to 14 days
            (architecture spec also calls out 7 and 30 day horizons —
            train one predictor per horizon if you need all three).
        overdraft_threshold: Balance below which counts as an overdraft.
            Defaults to ``0`` but can be tightened to ``50`` to predict
            "running uncomfortably close to zero".
        n_estimators / max_depth / learning_rate: XGBoost hyperparameters.
    """

    name: ClassVar[str] = "overdraft-risk"
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        horizon_days: int = 14,
        overdraft_threshold: float = 0.0,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        if horizon_days < 1:
            raise ValueError("horizon_days must be >= 1")
        self.horizon_days = int(horizon_days)
        self.overdraft_threshold = float(overdraft_threshold)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self._model: XGBClassifier | None = None
        self._explainer: shap.TreeExplainer | None = None
        self._positive_rate: float = 0.0  # fraction of training labels that were 1

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def build_features(
        self,
        transactions: pd.DataFrame,
        *,
        payday_patterns: Sequence[PaydayPattern] = (),
        recurring_charges: Sequence[RecurringCharge] = (),
    ) -> pd.DataFrame:
        """Build the per-day feature/label table.

        The label column is named ``y`` and is ``1`` when the minimum
        balance within ``horizon_days`` falls below
        ``overdraft_threshold``. Rows where the future window isn't fully
        observable are dropped.
        """
        required = {"date", "amount"}
        missing = required - set(transactions.columns)
        if missing:
            msg = f"transactions is missing columns: {sorted(missing)}"
            raise ValueError(msg)

        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.sort_values("date").reset_index(drop=True)

        # End-of-day balance: use last non-null bank-supplied balance per
        # day if present; otherwise integrate the signed cashflow.
        daily_index = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
        signed = (
            df.groupby("date")["amount"].sum().reindex(daily_index, fill_value=0.0)
        )
        signed.index.name = "date"
        spend = (-signed).where(signed < 0, 0.0).astype("float64")

        balance: pd.Series
        if "balance" in df.columns and df["balance"].notna().any():
            valid = df.dropna(subset=["balance"]).sort_values("date")
            eod = (
                valid.groupby(valid["date"].dt.normalize())["balance"]
                .last()
                .reindex(daily_index)
                .ffill()
                .bfill()
            )
            balance = eod
        else:
            balance = signed.cumsum()
        balance = balance.astype("float64")

        rolling_spend_7d = spend.rolling(7, min_periods=1).sum()
        rolling_spend_14d = spend.rolling(14, min_periods=1).sum()
        rolling_spend_30d = spend.rolling(30, min_periods=1).sum()
        avg_daily_spend_30d = spend.rolling(30, min_periods=1).mean()

        days_to_next_payday = self._build_days_to_next_payday(
            daily_index, payday_patterns
        )
        upcoming_recurring_total = self._build_upcoming_recurring_total(
            daily_index, recurring_charges
        )

        features = pd.DataFrame(
            {
                "balance": balance.to_numpy(),
                "days_to_next_payday": days_to_next_payday.to_numpy(),
                "upcoming_recurring_total": upcoming_recurring_total.to_numpy(),
                "rolling_spend_7d": rolling_spend_7d.to_numpy(),
                "rolling_spend_14d": rolling_spend_14d.to_numpy(),
                "rolling_spend_30d": rolling_spend_30d.to_numpy(),
                "avg_daily_spend_30d": avg_daily_spend_30d.to_numpy(),
                "day_of_month": daily_index.day.to_numpy(),
            },
            index=daily_index,
        )

        # Label: min balance in the next ``horizon_days`` < threshold.
        # Build a (T, horizon) matrix of look-forward balances and take the
        # row-wise min. ``rolling(...).min()`` is backward-looking, so we
        # shift each lag by ``k`` and stack.
        future_lags = [balance.shift(-k) for k in range(1, self.horizon_days + 1)]
        future_min = pd.concat(future_lags, axis=1).min(axis=1)
        features["y"] = (future_min < self.overdraft_threshold).astype("int64")

        # Trim rows where the future window isn't fully observed.
        max_valid_idx = len(features) - self.horizon_days
        features = features.iloc[:max_valid_idx]
        return features

    # ------------------------------------------------------------------
    # Fit / Predict
    # ------------------------------------------------------------------

    def fit(
        self,
        transactions: pd.DataFrame,
        *,
        payday_patterns: Sequence[PaydayPattern] = (),
        recurring_charges: Sequence[RecurringCharge] = (),
    ) -> OverdraftRiskPredictor:
        """Train on historical data."""
        features = self.build_features(
            transactions,
            payday_patterns=payday_patterns,
            recurring_charges=recurring_charges,
        )
        if features.empty:
            msg = (
                "Not enough history to fit overdraft predictor "
                f"(need at least {self.horizon_days + 1} days)"
            )
            raise CashPulseError(msg)
        x = features[list(OVERDRAFT_FEATURE_COLUMNS)].to_numpy()
        y = features["y"].to_numpy()

        # Scale class weight when labels are imbalanced.
        pos = float(y.sum())
        neg = float(len(y) - pos)
        scale_pos_weight = (neg / pos) if pos > 0 else 1.0
        self._positive_rate = pos / len(y) if len(y) else 0.0

        self._model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            verbosity=0,
        )
        # XGBoost refuses to fit a classifier with only one class. Fall
        # back to a trivial constant model in that degenerate case.
        if pos == 0 or neg == 0:
            self._model = None
            logger.warning(
                "Only one label class present (pos=%d, neg=%d). "
                "Falling back to constant prediction at %.3f.",
                pos,
                neg,
                self._positive_rate,
            )
        else:
            self._model.fit(x, y)
            self._explainer = shap.TreeExplainer(self._model)
        self._mark_fitted()
        return self

    def predict_proba(
        self,
        snapshot: pd.Series | pd.DataFrame,
    ) -> np.ndarray:
        """Return ``P(overdraft within horizon)`` for one or more snapshots.

        Args:
            snapshot: A feature row (``pd.Series``) or a DataFrame of
                rows. Required columns are
                :data:`OVERDRAFT_FEATURE_COLUMNS`.

        Returns:
            1-D array of probabilities (shape ``(n_rows,)``).
        """
        self._require_fitted()
        df = (
            snapshot.to_frame().T
            if isinstance(snapshot, pd.Series)
            else snapshot.copy()
        )
        missing = set(OVERDRAFT_FEATURE_COLUMNS) - set(df.columns)
        if missing:
            msg = f"snapshot missing columns: {sorted(missing)}"
            raise ValueError(msg)
        x = df[list(OVERDRAFT_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        if self._model is None:
            return np.full(len(df), self._positive_rate, dtype=np.float64)
        proba = self._model.predict_proba(x)[:, 1]
        return proba.astype(np.float64)

    def predict_for_date(
        self,
        transactions: pd.DataFrame,
        *,
        as_of: date | None = None,
        payday_patterns: Sequence[PaydayPattern] = (),
        recurring_charges: Sequence[RecurringCharge] = (),
    ) -> OverdraftPrediction:
        """Build the snapshot for ``as_of`` and return a probability + SHAP."""
        self._require_fitted()
        if transactions.empty:
            msg = "Cannot predict on empty transactions"
            raise CashPulseError(msg)
        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        if as_of is None:
            as_of = df["date"].max().date()
        target_ts = pd.Timestamp(as_of)

        # Build features over history through ``as_of`` (drop label trim).
        features_full = self._build_inference_features(
            df,
            payday_patterns=payday_patterns,
            recurring_charges=recurring_charges,
            end_date=target_ts,
        )
        if target_ts not in features_full.index:
            msg = f"No history for {as_of}; closest data ends at {features_full.index.max().date()}"
            raise CashPulseError(msg)

        snapshot: pd.Series = features_full.loc[target_ts][  # type: ignore[assignment]
            list(OVERDRAFT_FEATURE_COLUMNS)
        ]
        probability = float(self.predict_proba(snapshot)[0])
        contributions = self._shap_for_snapshot(snapshot)
        return OverdraftPrediction(
            as_of=as_of,
            horizon_days=self.horizon_days,
            probability=probability,
            risk_band=_risk_band(probability),
            feature_contributions=contributions,
            feature_values={
                col: float(snapshot[col]) for col in OVERDRAFT_FEATURE_COLUMNS
            },
        )

    def _shap_for_snapshot(self, snapshot: pd.Series) -> dict[str, float]:
        if self._explainer is None or self._model is None:
            return {}
        x = snapshot[list(OVERDRAFT_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        values = self._explainer.shap_values(x.reshape(1, -1))
        # Some SHAP versions return a list (per-class) for binary
        # classification — pick the positive class.
        if isinstance(values, list):
            values = values[-1]
        contributions = np.asarray(values).flatten()
        return {
            col: float(contributions[i])
            for i, col in enumerate(OVERDRAFT_FEATURE_COLUMNS)
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_inference_features(
        self,
        df: pd.DataFrame,
        *,
        payday_patterns: Sequence[PaydayPattern],
        recurring_charges: Sequence[RecurringCharge],
        end_date: pd.Timestamp,
    ) -> pd.DataFrame:
        # Same feature pipeline as build_features, but DO NOT trim the
        # last horizon_days (we want the latest day to be queryable).
        df = df.sort_values("date").reset_index(drop=True)
        daily_index = pd.date_range(df["date"].min(), end_date, freq="D")
        signed = (
            df.groupby("date")["amount"].sum().reindex(daily_index, fill_value=0.0)
        )
        spend = (-signed).where(signed < 0, 0.0).astype("float64")
        if "balance" in df.columns and df["balance"].notna().any():
            valid = df.dropna(subset=["balance"]).sort_values("date")
            eod = (
                valid.groupby(valid["date"].dt.normalize())["balance"]
                .last()
                .reindex(daily_index)
                .ffill()
                .bfill()
            )
            balance = eod
        else:
            balance = signed.cumsum()
        rolling_spend_7d = spend.rolling(7, min_periods=1).sum()
        rolling_spend_14d = spend.rolling(14, min_periods=1).sum()
        rolling_spend_30d = spend.rolling(30, min_periods=1).sum()
        avg_daily_spend_30d = spend.rolling(30, min_periods=1).mean()
        days_to_next_payday = self._build_days_to_next_payday(
            daily_index, payday_patterns
        )
        upcoming_recurring_total = self._build_upcoming_recurring_total(
            daily_index, recurring_charges
        )
        return pd.DataFrame(
            {
                "balance": balance.to_numpy(),
                "days_to_next_payday": days_to_next_payday.to_numpy(),
                "upcoming_recurring_total": upcoming_recurring_total.to_numpy(),
                "rolling_spend_7d": rolling_spend_7d.to_numpy(),
                "rolling_spend_14d": rolling_spend_14d.to_numpy(),
                "rolling_spend_30d": rolling_spend_30d.to_numpy(),
                "avg_daily_spend_30d": avg_daily_spend_30d.to_numpy(),
                "day_of_month": daily_index.day.to_numpy(),
            },
            index=daily_index,
        )

    def _build_days_to_next_payday(
        self,
        daily_index: pd.DatetimeIndex,
        patterns: Sequence[PaydayPattern],
    ) -> pd.Series:
        all_dates: list[date] = []
        for pattern in patterns:
            all_dates.extend(pattern.payday_dates)
            if pattern.next_payday is not None:
                all_dates.append(pattern.next_payday)
        unique = sorted({d for d in all_dates})
        if not unique:
            return pd.Series(
                np.full(len(daily_index), self.horizon_days * 2, dtype=np.int64),
                index=daily_index,
            )
        out = []
        for ts in daily_index:
            day = ts.date()
            future = [d for d in unique if d > day]
            if future:
                out.append((future[0] - day).days)
            else:
                # Extrapolate from median observed cadence.
                if len(unique) >= 2:
                    intervals = [
                        (unique[i + 1] - unique[i]).days
                        for i in range(len(unique) - 1)
                    ]
                    next_payday = unique[-1] + timedelta(
                        days=int(np.median(intervals))
                    )
                    out.append(max(0, (next_payday - day).days))
                else:
                    out.append(self.horizon_days * 2)
        return pd.Series(out, index=daily_index, dtype=np.int64)

    def _build_upcoming_recurring_total(
        self,
        daily_index: pd.DatetimeIndex,
        charges: Sequence[RecurringCharge],
    ) -> pd.Series:
        """For each day, sum of expected recurring outflows in the horizon."""
        if not charges:
            return pd.Series(0.0, index=daily_index)
        upcoming_dates_amounts: list[tuple[date, float]] = []
        for charge in charges:
            if charge.amount >= 0:
                continue
            base = charge.next_expected_date
            if base is None:
                last = max((d for d, _ in charge.price_history), default=None)
                if last is None:
                    continue
                base = last + timedelta(days=charge.period_days)
            # Project several future occurrences forward.
            for k in range(0, 6):
                upcoming_dates_amounts.append(
                    (
                        base + timedelta(days=k * charge.period_days),
                        abs(charge.amount),
                    )
                )

        out = []
        for ts in daily_index:
            day = ts.date()
            window_end = day + timedelta(days=self.horizon_days)
            total = sum(
                amt
                for d, amt in upcoming_dates_amounts
                if day < d <= window_end
            )
            out.append(total)
        return pd.Series(out, index=daily_index, dtype=np.float64)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        self._require_fitted()
        self._prepare_save_dir(path)
        config: dict[str, Any] = {
            "horizon_days": self.horizon_days,
            "overdraft_threshold": self.overdraft_threshold,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
            "positive_rate": self._positive_rate,
            "has_model": self._model is not None,
        }
        (path / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        if self._model is not None:
            self._model.save_model(str(path / "xgb.json"))

    @classmethod
    def load(cls, path: Path) -> OverdraftRiskPredictor:
        cls._validate_meta(path)
        config_path = path / "config.json"
        if not config_path.exists():
            msg = f"Missing config.json in {path}"
            raise ModelLoadError(msg)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        instance = cls(
            horizon_days=int(config["horizon_days"]),
            overdraft_threshold=float(config["overdraft_threshold"]),
            n_estimators=int(config["n_estimators"]),
            max_depth=int(config["max_depth"]),
            learning_rate=float(config["learning_rate"]),
            random_state=int(config["random_state"]),
        )
        instance._positive_rate = float(config["positive_rate"])
        if config.get("has_model"):
            model_path = path / "xgb.json"
            if not model_path.exists():
                msg = f"Missing xgb.json in {path}"
                raise ModelLoadError(msg)
            instance._model = XGBClassifier()
            instance._model.load_model(str(model_path))
            instance._explainer = shap.TreeExplainer(instance._model)
        instance._mark_fitted()
        return instance


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _risk_band(probability: float) -> str:
    if probability < 0.25:
        return "low"
    if probability < 0.6:
        return "moderate"
    return "high"


__all__ = [
    "OVERDRAFT_FEATURE_COLUMNS",
    "OverdraftPrediction",
    "OverdraftRiskPredictor",
]
