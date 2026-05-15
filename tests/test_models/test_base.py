"""Tests for the model base class + walk-forward validator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cashpulse.exceptions import CashPulseError
from cashpulse.models.base import (
    CashPulseModel,
    ModelLoadError,
)
from cashpulse.models.walk_forward import (
    WalkForwardResult,
    WalkForwardValidator,
)

# ---------------------------------------------------------------------------
# Tiny concrete model for exercising the base API
# ---------------------------------------------------------------------------


class _ConstantModel(CashPulseModel):
    """A model that returns the mean of the target column."""

    name = "constant-mean"
    version = 1

    def __init__(self) -> None:
        super().__init__()
        self.value: float = 0.0

    def fit(self, df: pd.DataFrame, *, target_col: str = "y") -> None:
        self.value = float(df[target_col].mean())
        self._mark_fitted()

    def predict(self, n: int) -> np.ndarray:
        self._require_fitted()
        return np.full(n, self.value, dtype=np.float64)

    def save(self, path: Path) -> None:
        self._prepare_save_dir(path)
        (path / "state.json").write_text(
            json.dumps({"value": self.value, "is_fitted": self._is_fitted}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> _ConstantModel:
        cls._validate_meta(path)
        state = json.loads((path / "state.json").read_text(encoding="utf-8"))
        instance = cls()
        instance.value = float(state["value"])
        if state["is_fitted"]:
            instance._mark_fitted()
        return instance


# ---------------------------------------------------------------------------
# Base class behaviour
# ---------------------------------------------------------------------------


def test_initial_state_unfitted() -> None:
    model = _ConstantModel()
    assert not model.is_fitted
    with pytest.raises(CashPulseError, match="must be fit"):
        model.predict(3)


def test_fit_marks_fitted() -> None:
    model = _ConstantModel()
    model.fit(pd.DataFrame({"y": [1, 2, 3, 4]}))
    assert model.is_fitted
    np.testing.assert_array_equal(model.predict(2), [2.5, 2.5])


def test_save_load_round_trip(tmp_path: Path) -> None:
    model = _ConstantModel()
    model.fit(pd.DataFrame({"y": [10, 20, 30]}))
    model.save(tmp_path / "m1")
    loaded = _ConstantModel.load(tmp_path / "m1")
    assert loaded.is_fitted
    assert loaded.value == pytest.approx(20.0)
    np.testing.assert_array_equal(loaded.predict(1), [20.0])


def test_load_rejects_missing_meta(tmp_path: Path) -> None:
    (tmp_path / "broken").mkdir()
    with pytest.raises(ModelLoadError, match=r"meta\.json"):
        _ConstantModel.load(tmp_path / "broken")


def test_load_rejects_name_mismatch(tmp_path: Path) -> None:
    target = tmp_path / "wrong"
    target.mkdir()
    (target / "meta.json").write_text(
        json.dumps({"name": "some-other-model", "version": 1}),
        encoding="utf-8",
    )
    with pytest.raises(ModelLoadError, match="name mismatch"):
        _ConstantModel.load(target)


def test_save_writes_meta(tmp_path: Path) -> None:
    model = _ConstantModel()
    model.fit(pd.DataFrame({"y": [1, 2]}))
    model.save(tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "meta.json").read_text(encoding="utf-8"))
    assert meta == {"name": "constant-mean", "version": 1}


# ---------------------------------------------------------------------------
# Walk-forward validator
# ---------------------------------------------------------------------------


def _build_series(n: int, *, slope: float = 0.0, noise: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "y": np.arange(n) * slope + 10.0 + rng.normal(0, noise, n),
        }
    )


def test_validator_basic_run() -> None:
    df = _build_series(40)
    validator = WalkForwardValidator(
        initial_window=10, horizon=5, target_col="y"
    )

    def fit_fn(model: _ConstantModel, train: pd.DataFrame) -> None:
        model.fit(train, target_col="y")

    def predict_fn(model: _ConstantModel, test: pd.DataFrame) -> np.ndarray:
        return model.predict(len(test))

    result = validator.validate(
        df,
        model_factory=_ConstantModel,
        fit_fn=fit_fn,
        predict_fn=predict_fn,
    )
    assert isinstance(result, WalkForwardResult)
    # 40 rows, initial_window=10, horizon=5, step=5 → folds at test_start 10, 15, 20, 25, 30, 35
    assert result.n_folds == 6
    assert "mae" in result.mean_metrics
    assert "rmse" in result.mean_metrics
    assert "mape" in result.mean_metrics
    assert result.mean_metrics["mae"] >= 0


def test_validator_expanding_vs_sliding() -> None:
    df = _build_series(60, slope=0.5)

    def fit_fn(model: _ConstantModel, train: pd.DataFrame) -> None:
        model.fit(train, target_col="y")

    def predict_fn(model: _ConstantModel, test: pd.DataFrame) -> np.ndarray:
        return model.predict(len(test))

    expanding = WalkForwardValidator(
        initial_window=10, horizon=5, mode="expanding", target_col="y"
    ).validate(
        df, model_factory=_ConstantModel, fit_fn=fit_fn, predict_fn=predict_fn
    )
    sliding = WalkForwardValidator(
        initial_window=10, horizon=5, mode="sliding", target_col="y"
    ).validate(
        df, model_factory=_ConstantModel, fit_fn=fit_fn, predict_fn=predict_fn
    )
    assert expanding.n_folds == sliding.n_folds
    # On a rising trend, the sliding window (recent data only) should
    # track the trend better than the expanding window (which is anchored
    # to the older, smaller values).
    assert sliding.mean_metrics["mae"] < expanding.mean_metrics["mae"]


def test_validator_keeps_models_when_requested() -> None:
    df = _build_series(20)

    def fit_fn(model: _ConstantModel, train: pd.DataFrame) -> None:
        model.fit(train, target_col="y")

    def predict_fn(model: _ConstantModel, test: pd.DataFrame) -> np.ndarray:
        return model.predict(len(test))

    result = WalkForwardValidator(
        initial_window=5, horizon=5, target_col="y"
    ).validate(
        df,
        model_factory=_ConstantModel,
        fit_fn=fit_fn,
        predict_fn=predict_fn,
        keep_models=True,
    )
    assert all(fold.model is not None for fold in result.folds)
    # And the per-fold model's learned constant matches the train slice mean.
    fold0 = result.folds[0]
    assert fold0.model is not None
    expected = df.iloc[fold0.train_range[0] : fold0.train_range[1]]["y"].mean()
    assert fold0.model.value == pytest.approx(expected)


def test_validator_to_dataframe() -> None:
    df = _build_series(20)

    def fit_fn(model: _ConstantModel, train: pd.DataFrame) -> None:
        model.fit(train, target_col="y")

    def predict_fn(model: _ConstantModel, test: pd.DataFrame) -> np.ndarray:
        return model.predict(len(test))

    result = WalkForwardValidator(
        initial_window=5, horizon=5, target_col="y"
    ).validate(
        df, model_factory=_ConstantModel, fit_fn=fit_fn, predict_fn=predict_fn
    )
    out = result.to_dataframe()
    assert {"fold", "train_start", "train_end", "test_start", "test_end", "mae"}.issubset(
        out.columns
    )
    assert len(out) == result.n_folds


def test_validator_insufficient_data() -> None:
    df = _build_series(5)
    validator = WalkForwardValidator(
        initial_window=10, horizon=5, target_col="y"
    )
    with pytest.raises(ValueError, match="at least"):
        validator.validate(
            df,
            model_factory=_ConstantModel,
            fit_fn=lambda m, t: m.fit(t, target_col="y"),
            predict_fn=lambda m, t: m.predict(len(t)),
        )


def test_validator_rejects_bad_target() -> None:
    df = _build_series(20)
    validator = WalkForwardValidator(
        initial_window=5, horizon=5, target_col="missing"
    )
    with pytest.raises(ValueError, match="target_col"):
        validator.validate(
            df,
            model_factory=_ConstantModel,
            fit_fn=lambda m, t: m.fit(t, target_col="y"),
            predict_fn=lambda m, t: m.predict(len(t)),
        )


def test_validator_rejects_invalid_args() -> None:
    with pytest.raises(ValueError, match="initial_window"):
        WalkForwardValidator(initial_window=0, horizon=5)
    with pytest.raises(ValueError, match="horizon"):
        WalkForwardValidator(initial_window=5, horizon=0)
    with pytest.raises(ValueError, match="mode"):
        WalkForwardValidator(initial_window=5, horizon=5, mode="weird")
