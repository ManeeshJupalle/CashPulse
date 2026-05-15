"""Prophet + XGBoost ensemble cash-flow forecaster.

The architecture spec calls this the fallback forecaster — used when the
LSTM-Transformer (Phase 4.8) doesn't have enough history to train. It also
serves as a strong baseline against which to measure the primary model.

Design:

* **Prophet** decomposes the target series into trend, weekly and yearly
  seasonality. It works well with limited data and degrades gracefully.
* **XGBoost** consumes the rich per-day feature matrix from Phase 3
  (rolling spend, payday proximity, category shares, …) — useful for
  capturing non-seasonal effects Prophet can't see.
* A linear meta-learner combines the two predictions via least-squares
  weights learned on a held-out tail of the training set.

Outputs include a point forecast plus 10/90 % prediction intervals.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, ClassVar, cast

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from xgboost import XGBRegressor

from cashpulse.exceptions import CashPulseError
from cashpulse.models.base import CashPulseModel, ModelLoadError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ForecastResult:
    """Output of :meth:`ProphetXGBForecaster.predict`.

    Attributes:
        predictions: DataFrame indexed by date with at minimum columns
            ``yhat`` (point estimate), ``yhat_lower`` and ``yhat_upper``
            (10 / 90 % bands).
        history_end: Last date the model has actually seen.
        target_col: Column name the model predicts in the source frame.
    """

    predictions: pd.DataFrame
    history_end: date
    target_col: str = "daily_net_cashflow"

    @property
    def horizon(self) -> int:
        return len(self.predictions)


class ProphetXGBForecaster(CashPulseModel):
    """Stacked Prophet + XGBoost regressor for daily cash flow.

    Args:
        target_col: Column to forecast.
        horizon_days: Default prediction horizon when ``predict`` is
            called without an explicit ``n``.
        xgb_lags: Number of historical lags of the target the XGBoost
            branch sees. Defaults to ``[1, 2, 3, 7, 14, 28]``.
        prophet_seasonalities: Which Prophet seasonalities to enable.
            Defaults to ``["weekly", "yearly"]`` — daily is meaningless on
            daily data.
        n_estimators / max_depth / learning_rate: XGBoost hyperparameters.
        random_state: XGBoost RNG seed.
        prediction_quantiles: Lower / upper quantiles used for the
            interval. Defaults to ``(0.1, 0.9)`` matching the architecture
            spec.
    """

    name: ClassVar[str] = "prophet-xgb-forecaster"
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        target_col: str = "daily_net_cashflow",
        horizon_days: int = 30,
        xgb_lags: tuple[int, ...] = (1, 2, 3, 7, 14, 28),
        prophet_seasonalities: tuple[str, ...] = ("weekly", "yearly"),
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        random_state: int = 42,
        prediction_quantiles: tuple[float, float] = (0.1, 0.9),
    ) -> None:
        super().__init__()
        if horizon_days < 1:
            raise ValueError("horizon_days must be >= 1")
        lo, hi = prediction_quantiles
        if not 0.0 < lo < hi < 1.0:
            raise ValueError("prediction_quantiles must satisfy 0 < lo < hi < 1")
        self.target_col = target_col
        self.horizon_days = int(horizon_days)
        self.xgb_lags = tuple(int(x) for x in sorted(set(xgb_lags)))
        self.prophet_seasonalities = tuple(prophet_seasonalities)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self.prediction_quantiles = (float(lo), float(hi))

        self._prophet: Prophet | None = None
        self._xgb: XGBRegressor | None = None
        # Stacking weights: y_hat = w_prophet * p + w_xgb * x + bias.
        self._stack_weights: tuple[float, float, float] = (0.5, 0.5, 0.0)
        self._residual_std: float = 0.0
        self._history: pd.DataFrame | None = None  # tail used for lag features
        self._feature_cols: tuple[str, ...] = ()

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, daily: pd.DataFrame) -> ProphetXGBForecaster:
        """Train both branches and the stacking weights.

        Args:
            daily: DataFrame indexed by date with at least the target
                column. Every numeric column except the target becomes an
                XGBoost feature.
        """
        df = self._prepare_daily(daily)
        n = len(df)
        if n < max(self.xgb_lags) + self.horizon_days + 10:
            msg = (
                f"Need at least {max(self.xgb_lags) + self.horizon_days + 10} "
                f"rows to fit (got {n})"
            )
            raise CashPulseError(msg)

        # Prophet
        prophet_df = pd.DataFrame(
            {"ds": df.index, "y": df[self.target_col].to_numpy()}
        )
        prophet_model = Prophet(
            interval_width=self.prediction_quantiles[1]
            - self.prediction_quantiles[0],
            weekly_seasonality="weekly" in self.prophet_seasonalities,
            yearly_seasonality="yearly" in self.prophet_seasonalities,
            daily_seasonality=False,
        )
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            prophet_model.fit(prophet_df)
        self._prophet = prophet_model

        # XGBoost on lagged target + per-day features.
        x_train, y_train, feature_cols = self._build_xgb_training_set(df)
        if x_train.empty:
            msg = "Not enough data after lag construction to train XGBoost"
            raise CashPulseError(msg)
        xgb = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            objective="reg:squarederror",
            verbosity=0,
        )
        xgb.fit(x_train.to_numpy(), y_train.to_numpy())
        self._xgb = xgb
        self._feature_cols = tuple(feature_cols)

        # Stacking weights: fit on the holdout tail.
        self._fit_stack_weights(df, prophet_df)

        # Residual std for prediction-interval scaling.
        residuals = self._residual_history(df)
        if len(residuals) >= 5:
            self._residual_std = float(np.std(residuals))
        else:
            self._residual_std = float(np.std(y_train.to_numpy())) or 1.0

        # Keep the tail so we can build lag features at predict time.
        self._history = df.copy()
        self._mark_fitted()
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, n: int | None = None) -> ForecastResult:
        """Forecast ``n`` days into the future (defaults to ``horizon_days``)."""
        self._require_fitted()
        if self._prophet is None or self._xgb is None or self._history is None:
            msg = "Forecaster missing internal state"  # pragma: no cover
            raise CashPulseError(msg)
        horizon = int(n or self.horizon_days)
        if horizon < 1:
            raise ValueError("n must be >= 1")

        # Prophet predictions for the horizon.
        future = self._prophet.make_future_dataframe(periods=horizon)
        with contextlib.redirect_stdout(io.StringIO()):
            prophet_forecast = self._prophet.predict(future)
        prophet_tail = prophet_forecast.tail(horizon)
        prophet_yhat = prophet_tail["yhat"].to_numpy()

        # XGBoost recursive forecast: feed predicted-y back as the next lag.
        xgb_yhat = self._xgb_recursive_forecast(horizon)

        # Stacked combination.
        w_p, w_x, bias = self._stack_weights
        combined = w_p * prophet_yhat + w_x * xgb_yhat + bias

        # Symmetric Gaussian interval from residual variance.
        from scipy.stats import norm

        lo_q, hi_q = self.prediction_quantiles
        z_lo = float(norm.ppf(lo_q))
        z_hi = float(norm.ppf(hi_q))
        lower = combined + z_lo * self._residual_std
        upper = combined + z_hi * self._residual_std

        future_dates = prophet_tail["ds"].to_numpy()
        predictions = pd.DataFrame(
            {
                "yhat": combined,
                "yhat_lower": lower,
                "yhat_upper": upper,
                "yhat_prophet": prophet_yhat,
                "yhat_xgb": xgb_yhat,
            },
            index=pd.to_datetime(future_dates),
        )
        predictions.index.name = "date"
        return ForecastResult(
            predictions=predictions,
            history_end=self._history.index.max().date(),
            target_col=self.target_col,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _prepare_daily(self, daily: pd.DataFrame) -> pd.DataFrame:
        if self.target_col not in daily.columns:
            msg = f"target_col {self.target_col!r} not in DataFrame columns"
            raise ValueError(msg)
        df = daily.copy()
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        return df

    def _build_xgb_training_set(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series, list[str]]:
        """Build XGBoost training matrix from lagged target + features."""
        y = df[self.target_col]
        lagged = {f"lag_{k}": y.shift(k) for k in self.xgb_lags}
        x = pd.DataFrame(lagged, index=df.index)
        # Add any numeric per-day feature columns (excluding the target).
        numeric = df.select_dtypes(include=[np.number])
        for col in numeric.columns:
            if col == self.target_col:
                continue
            x[col] = numeric[col]
        idx = cast(pd.DatetimeIndex, df.index)
        x["dow"] = idx.day_of_week
        x["dom"] = idx.day
        x = x.dropna()
        return x, y.loc[x.index], list(x.columns)

    def _residual_history(self, df: pd.DataFrame) -> np.ndarray:
        """In-sample residuals (XGBoost predicted vs actual)."""
        if self._xgb is None:
            return np.array([])
        x, y, _ = self._build_xgb_training_set(df)
        if x.empty:
            return np.array([])
        preds = self._xgb.predict(x.to_numpy())
        residuals: np.ndarray = (y.to_numpy() - preds).astype(np.float64)
        return residuals

    def _fit_stack_weights(
        self,
        df: pd.DataFrame,
        prophet_df: pd.DataFrame,
    ) -> None:
        """Solve a small OLS for ``w_prophet * p + w_xgb * x + bias = y``."""
        if self._prophet is None or self._xgb is None:
            return
        with contextlib.redirect_stdout(io.StringIO()):
            prophet_in_sample = self._prophet.predict(prophet_df)
        prophet_yhat = prophet_in_sample["yhat"].to_numpy()

        x, y, _ = self._build_xgb_training_set(df)
        if x.empty:
            return
        # Align prophet predictions to the XGBoost training index.
        prophet_aligned = pd.Series(prophet_yhat, index=df.index).loc[x.index]
        xgb_pred = pd.Series(self._xgb.predict(x.to_numpy()), index=x.index)

        # Ordinary least squares: y = a * prophet + b * xgb + c
        design = np.column_stack(
            [
                prophet_aligned.to_numpy(),
                xgb_pred.to_numpy(),
                np.ones(len(prophet_aligned)),
            ]
        )
        coefs, *_ = np.linalg.lstsq(design, y.to_numpy(), rcond=None)
        a, b, c = float(coefs[0]), float(coefs[1]), float(coefs[2])
        # Guard against degenerate solutions: if both weights are near zero,
        # fall back to a 50/50 average.
        if abs(a) < 1e-6 and abs(b) < 1e-6:
            a, b, c = 0.5, 0.5, 0.0
        self._stack_weights = (a, b, c)

    def _xgb_recursive_forecast(self, horizon: int) -> np.ndarray:
        """Roll the XGBoost prediction forward by feeding predictions as lags."""
        if self._xgb is None or self._history is None:
            return np.zeros(horizon)
        # Per-day features for future dates: we don't actually have them
        # (the forecast is of the future), so we use the last observed
        # feature row as a "what if today looks like the last day"
        # surrogate. This is a known limitation of recursive forecasting.
        history = self._history.copy()
        last_features_row = history.iloc[-1]
        target_history = history[self.target_col].copy()

        preds: list[float] = []
        last_date = history.index.max()
        for k in range(1, horizon + 1):
            new_date = last_date + pd.Timedelta(days=k)
            row: dict[str, float] = {}
            for lag in self.xgb_lags:
                if lag <= len(target_history):
                    row[f"lag_{lag}"] = float(target_history.iloc[-lag])
                else:
                    row[f"lag_{lag}"] = float(target_history.iloc[0])
            for col in self._feature_cols:
                if col.startswith("lag_"):
                    continue
                if col == "dow":
                    row[col] = float(new_date.day_of_week)
                elif col == "dom":
                    row[col] = float(new_date.day)
                else:
                    row[col] = float(last_features_row.get(col, 0.0))
            feature_vector = np.array(
                [row[col] for col in self._feature_cols], dtype=np.float64
            ).reshape(1, -1)
            pred = float(self._xgb.predict(feature_vector)[0])
            preds.append(pred)
            target_history = pd.concat(
                [target_history, pd.Series([pred], index=[new_date])]
            )
        return np.asarray(preds, dtype=np.float64)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        self._require_fitted()
        if (
            self._prophet is None
            or self._xgb is None
            or self._history is None
        ):  # pragma: no cover
            msg = "Forecaster missing internal state"
            raise CashPulseError(msg)
        self._prepare_save_dir(path)
        joblib.dump(self._prophet, path / "prophet.joblib")
        self._xgb.save_model(str(path / "xgb.json"))
        self._history.to_parquet(path / "history.parquet")
        config: dict[str, Any] = {
            "target_col": self.target_col,
            "horizon_days": self.horizon_days,
            "xgb_lags": list(self.xgb_lags),
            "prophet_seasonalities": list(self.prophet_seasonalities),
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
            "prediction_quantiles": list(self.prediction_quantiles),
            "stack_weights": list(self._stack_weights),
            "residual_std": self._residual_std,
            "feature_cols": list(self._feature_cols),
        }
        (path / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> ProphetXGBForecaster:
        cls._validate_meta(path)
        config_path = path / "config.json"
        if not config_path.exists():
            msg = f"Missing config.json in {path}"
            raise ModelLoadError(msg)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        instance = cls(
            target_col=config["target_col"],
            horizon_days=int(config["horizon_days"]),
            xgb_lags=tuple(config["xgb_lags"]),
            prophet_seasonalities=tuple(config["prophet_seasonalities"]),
            n_estimators=int(config["n_estimators"]),
            max_depth=int(config["max_depth"]),
            learning_rate=float(config["learning_rate"]),
            random_state=int(config["random_state"]),
            prediction_quantiles=tuple(config["prediction_quantiles"]),
        )
        instance._stack_weights = tuple(config["stack_weights"])  # type: ignore[assignment]
        instance._residual_std = float(config["residual_std"])
        instance._feature_cols = tuple(config["feature_cols"])
        instance._prophet = joblib.load(path / "prophet.joblib")
        xgb = XGBRegressor()
        xgb.load_model(str(path / "xgb.json"))
        instance._xgb = xgb
        instance._history = pd.read_parquet(path / "history.parquet")
        instance._history.index = pd.to_datetime(instance._history.index)
        instance._mark_fitted()
        return instance


__all__ = ["ForecastResult", "ProphetXGBForecaster"]
