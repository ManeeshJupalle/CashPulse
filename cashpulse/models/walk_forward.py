"""Walk-forward validation for time-series forecasters.

The standard ``train_test_split`` is dangerous for financial time series:
shuffling rows leaks future information into the training set. The
walk-forward validator iterates through time, training on every window
that ends before the test window starts.

Two modes:

* **Expanding window** (default) — each fold's training set starts at
  ``t=0`` and grows by ``step`` rows per fold.
* **Sliding window** — each fold's training set is exactly ``window`` rows
  long, sliding forward by ``step``.

The validator is model-agnostic: it expects a ``model_factory`` callable
that returns a fresh instance per fold, plus two callables that take a
DataFrame and (a) train the model or (b) return predictions on a holdout.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


M = TypeVar("M")  # model type


@dataclass(frozen=True, slots=True)
class WalkForwardFold(Generic[M]):
    """One fold of a walk-forward validation run.

    Attributes:
        fold_index: Sequential index, ``0`` for the first fold.
        train_range: ``(start, end_exclusive)`` indices into the source
            DataFrame.
        test_range: ``(start, end_exclusive)`` indices for the holdout.
        metrics: Per-fold metrics. Always contains at least ``"mae"``,
            ``"rmse"``, and ``"mape"`` (mean absolute percent error).
        model: The trained model from this fold (useful for inspecting
            per-fold parameters; absent when ``keep_models=False``).
    """

    fold_index: int
    train_range: tuple[int, int]
    test_range: tuple[int, int]
    metrics: dict[str, float]
    model: M | None = None


@dataclass(slots=True)
class WalkForwardResult(Generic[M]):
    """Aggregated result of a walk-forward validation run.

    Attributes:
        folds: One :class:`WalkForwardFold` per fold (chronological).
        mean_metrics: Mean of each metric across folds.
        std_metrics: Std-dev of each metric across folds.
    """

    folds: list[WalkForwardFold[M]] = field(default_factory=list)
    mean_metrics: dict[str, float] = field(default_factory=dict)
    std_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def n_folds(self) -> int:
        return len(self.folds)

    def to_dataframe(self) -> pd.DataFrame:
        """Return one row per fold for easy inspection."""
        if not self.folds:
            return pd.DataFrame()
        rows = []
        for fold in self.folds:
            row: dict[str, object] = {
                "fold": fold.fold_index,
                "train_start": fold.train_range[0],
                "train_end": fold.train_range[1],
                "test_start": fold.test_range[0],
                "test_end": fold.test_range[1],
            }
            row.update(fold.metrics)
            rows.append(row)
        return pd.DataFrame(rows)


class WalkForwardValidator(Generic[M]):
    """Run walk-forward validation against a model factory.

    Args:
        initial_window: Number of rows in the *first* fold's training set.
        horizon: Number of rows to predict in each fold.
        step: How many rows to advance between folds (defaults to
            ``horizon`` so folds don't overlap).
        mode: ``"expanding"`` (each fold uses every prior row) or
            ``"sliding"`` (each fold uses the most recent ``initial_window``
            rows only).
        target_col: Name of the column the model predicts.
    """

    def __init__(
        self,
        *,
        initial_window: int,
        horizon: int,
        step: int | None = None,
        mode: str = "expanding",
        target_col: str = "y",
    ) -> None:
        if initial_window < 1:
            raise ValueError("initial_window must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if mode not in {"expanding", "sliding"}:
            raise ValueError(f"mode must be 'expanding' or 'sliding', got {mode!r}")
        self.initial_window = initial_window
        self.horizon = horizon
        self.step = step or horizon
        self.mode = mode
        self.target_col = target_col

    def validate(
        self,
        df: pd.DataFrame,
        *,
        model_factory: Callable[[], M],
        fit_fn: Callable[[M, pd.DataFrame], None],
        predict_fn: Callable[[M, pd.DataFrame], np.ndarray],
        keep_models: bool = False,
    ) -> WalkForwardResult[M]:
        """Run validation. Returns one :class:`WalkForwardFold` per fold.

        Args:
            df: Sorted time-series DataFrame. Must contain :attr:`target_col`.
            model_factory: Returns a fresh model instance per fold.
            fit_fn: ``fit_fn(model, train_df)`` — train in-place.
            predict_fn: ``predict_fn(model, test_df)`` — returns numpy
                array of predictions, same length as ``test_df``.
            keep_models: When True, fold results retain the trained model
                instance. Useful for inspection; defaults False to keep
                memory predictable.
        """
        if self.target_col not in df.columns:
            msg = f"target_col {self.target_col!r} not in DataFrame"
            raise ValueError(msg)
        n = len(df)
        if n < self.initial_window + self.horizon:
            msg = (
                f"Need at least {self.initial_window + self.horizon} rows for "
                f"walk-forward (have {n})"
            )
            raise ValueError(msg)

        folds: list[WalkForwardFold[M]] = []
        fold_index = 0
        test_start = self.initial_window
        while test_start + self.horizon <= n:
            train_start = (
                0
                if self.mode == "expanding"
                else max(0, test_start - self.initial_window)
            )
            train_end = test_start
            test_end = test_start + self.horizon

            train_df = df.iloc[train_start:train_end]
            test_df = df.iloc[test_start:test_end]

            model = model_factory()
            fit_fn(model, train_df)
            preds = np.asarray(predict_fn(model, test_df), dtype=np.float64)
            actuals = test_df[self.target_col].to_numpy(dtype=np.float64)
            if preds.shape != actuals.shape:
                msg = (
                    f"predict_fn returned shape {preds.shape}; "
                    f"expected {actuals.shape}"
                )
                raise ValueError(msg)
            metrics = _regression_metrics(actuals, preds)
            folds.append(
                WalkForwardFold(
                    fold_index=fold_index,
                    train_range=(train_start, train_end),
                    test_range=(test_start, test_end),
                    metrics=metrics,
                    model=model if keep_models else None,
                )
            )
            fold_index += 1
            test_start += self.step

        result = WalkForwardResult[M](folds=folds)
        if folds:
            metric_names = folds[0].metrics.keys()
            for name in metric_names:
                values = np.array([f.metrics[name] for f in folds])
                result.mean_metrics[name] = float(np.mean(values))
                result.std_metrics[name] = float(np.std(values))
        return result


def _regression_metrics(
    actuals: np.ndarray, preds: np.ndarray
) -> dict[str, float]:
    """Mean absolute error, RMSE, mean absolute percent error."""
    diff = preds - actuals
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    # Mean absolute percent error — guard against zero actuals.
    nonzero = actuals != 0
    if nonzero.any():
        mape = float(
            np.mean(np.abs(diff[nonzero] / actuals[nonzero])) * 100.0
        )
    else:
        mape = float("nan")
    return {"mae": mae, "rmse": rmse, "mape": mape}


__all__ = [
    "WalkForwardFold",
    "WalkForwardResult",
    "WalkForwardValidator",
]
