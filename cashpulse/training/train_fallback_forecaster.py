"""Train the Prophet + XGBoost fallback cash-flow forecaster.

This is the model the runner falls back to when the user's history is
too short for the LSTM-Transformer (60-150 days range). The model
itself in :mod:`cashpulse.models.forecaster.prophet_xgb` is already
implemented; this script:

1. **Loads** the existing forecaster persona Parquets and runs the
   real :class:`~cashpulse.features.rolling_features.RollingFeaturizer`
   on each (shared helper from
   :mod:`cashpulse.training.train_forecaster`).
2. **Slices** each persona down to a short history window (3-6 months
   by default) — the fallback's target territory.
3. **Splits** by persona, stratified by type.
4. **Grid-searches** XGBoost hyperparameters on the validation
   personas. For each combination, fits on the first ``train_days``
   days of each val persona and evaluates on the next ``horizon_days``.
5. **Walk-forward validates** the winning combo on the test personas
   using the existing :class:`WalkForwardValidator`.
6. **Compares** against the trained LSTM-Transformer on the same
   short-history slices to validate the 150-day degradation
   threshold.
7. **Serialises** a representative model (best hyperparameters fitted
   on the median-MAE persona) plus the full grid-search report via
   :class:`ModelStore`.

Run from the command line::

    python -m cashpulse.training.train_fallback_forecaster
    python -m cashpulse.training.train_fallback_forecaster --max-personas 24
    python -m cashpulse.training.train_fallback_forecaster --quick   # smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.models.forecaster.lstm_transformer import LSTMTransformerForecaster
from cashpulse.models.forecaster.prophet_xgb import ProphetXGBForecaster
from cashpulse.models.store import ModelStore
from cashpulse.models.walk_forward import WalkForwardValidator
from cashpulse.training.train_forecaster import (
    _LoadedPersona,
    load_personas,
    split_by_persona,
)

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Hyperparameter grid
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Hyperparams:
    n_estimators: int
    max_depth: int
    learning_rate: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
        }


_FULL_GRID: tuple[_Hyperparams, ...] = tuple(
    _Hyperparams(n, d, lr)
    for n, d, lr in product(
        (100, 300, 500),
        (4, 6, 8),
        (0.01, 0.05, 0.1),
    )
)

_QUICK_GRID: tuple[_Hyperparams, ...] = (
    _Hyperparams(100, 4, 0.1),
    _Hyperparams(300, 6, 0.05),
    _Hyperparams(500, 8, 0.01),
)


# ----------------------------------------------------------------------------
# Persona windowing
# ----------------------------------------------------------------------------


def slice_to_short_history(
    persona: _LoadedPersona, *, total_days: int
) -> _LoadedPersona | None:
    """Restrict a persona's daily frame to the most recent ``total_days``.

    Returns ``None`` if the persona is shorter than ``total_days``.
    """
    daily = persona.daily
    if len(daily) < total_days:
        return None
    sliced = daily.iloc[-total_days:].copy()
    return _LoadedPersona(
        persona_id=persona.persona_id,
        persona_type=persona.persona_type,
        daily=sliced,
    )


def slice_personas(
    personas: Sequence[_LoadedPersona], *, total_days: int
) -> list[_LoadedPersona]:
    out: list[_LoadedPersona] = []
    for p in personas:
        sliced = slice_to_short_history(p, total_days=total_days)
        if sliced is not None:
            out.append(sliced)
    return out


# ----------------------------------------------------------------------------
# Single-persona fit + evaluation
# ----------------------------------------------------------------------------


def _fit_and_score(
    persona: _LoadedPersona,
    *,
    hp: _Hyperparams,
    train_days: int,
    horizon_days: int,
    short_horizon: int = 7,
) -> dict[str, float] | None:
    """Fit a Prophet+XGB on the persona's first ``train_days``; score the next horizon."""
    daily = persona.daily
    if len(daily) < train_days + horizon_days:
        return None
    train = daily.iloc[:train_days]
    test = daily.iloc[train_days : train_days + horizon_days]
    forecaster = ProphetXGBForecaster(
        horizon_days=horizon_days,
        n_estimators=hp.n_estimators,
        max_depth=hp.max_depth,
        learning_rate=hp.learning_rate,
    )
    try:
        forecaster.fit(train)
    except CashPulseError:
        return None
    forecast = forecaster.predict(n=horizon_days)
    preds = forecast.predictions["yhat"].to_numpy()
    lower = forecast.predictions["yhat_lower"].to_numpy()
    upper = forecast.predictions["yhat_upper"].to_numpy()
    actuals = test["daily_net_cashflow"].to_numpy()

    mae_30 = float(np.mean(np.abs(preds - actuals)))
    mae_7 = float(
        np.mean(np.abs(preds[:short_horizon] - actuals[:short_horizon]))
    )
    rmse_30 = float(np.sqrt(np.mean((preds - actuals) ** 2)))
    coverage = float(np.mean((actuals >= lower) & (actuals <= upper)))
    avg_bal = _avg_abs_balance(train)
    return {
        "mae_7d": mae_7,
        "mae_30d": mae_30,
        "rmse_30d": rmse_30,
        "coverage_80": coverage,
        "avg_abs_balance": avg_bal if avg_bal is not None else float("nan"),
    }


def _avg_abs_balance(daily: pd.DataFrame) -> float | None:
    if "balance" in daily.columns:
        bal = daily["balance"].dropna()
        if not bal.empty:
            return float(np.mean(np.abs(bal.to_numpy())))
    return None


# ----------------------------------------------------------------------------
# Grid search
# ----------------------------------------------------------------------------


@dataclass
class _GridSearchEntry:
    hyperparams: _Hyperparams
    mean_mae_7d: float
    mean_mae_30d: float
    mean_coverage: float
    n_personas_scored: int

    def to_json(self) -> dict[str, Any]:
        return {
            "hyperparams": self.hyperparams.as_dict(),
            "mean_mae_7d": self.mean_mae_7d,
            "mean_mae_30d": self.mean_mae_30d,
            "mean_coverage_80": self.mean_coverage,
            "n_personas_scored": self.n_personas_scored,
        }


def grid_search(
    val_personas: Sequence[_LoadedPersona],
    *,
    grid: Sequence[_Hyperparams],
    train_days: int,
    horizon_days: int,
) -> list[_GridSearchEntry]:
    """Score every hyperparameter combination on every val persona."""
    entries: list[_GridSearchEntry] = []
    for hp in grid:
        scores: list[dict[str, float]] = []
        for persona in val_personas:
            row = _fit_and_score(
                persona,
                hp=hp,
                train_days=train_days,
                horizon_days=horizon_days,
            )
            if row is not None:
                scores.append(row)
        if not scores:
            continue
        mean_mae_7 = float(np.mean([s["mae_7d"] for s in scores]))
        mean_mae_30 = float(np.mean([s["mae_30d"] for s in scores]))
        mean_cov = float(np.mean([s["coverage_80"] for s in scores]))
        entries.append(
            _GridSearchEntry(
                hyperparams=hp,
                mean_mae_7d=mean_mae_7,
                mean_mae_30d=mean_mae_30,
                mean_coverage=mean_cov,
                n_personas_scored=len(scores),
            )
        )
        console.print(
            f"  hp(n={hp.n_estimators}, d={hp.max_depth}, "
            f"lr={hp.learning_rate}) -> "
            f"MAE-30d={mean_mae_30:.2f}  MAE-7d={mean_mae_7:.2f}  "
            f"cov={mean_cov:.1%}  (n={len(scores)})"
        )
    entries.sort(key=lambda e: e.mean_mae_30d)
    return entries


# ----------------------------------------------------------------------------
# Walk-forward CV
# ----------------------------------------------------------------------------


def walk_forward_fallback(
    persona: _LoadedPersona,
    *,
    hp: _Hyperparams,
    initial_window: int,
    horizon: int,
    step: int,
) -> dict[str, float] | None:
    """Run :class:`WalkForwardValidator` on one persona.

    Each fold fits a fresh Prophet+XGB on the expanding window.
    """
    daily = persona.daily
    target_col = "daily_net_cashflow"
    if target_col not in daily.columns:
        return None
    df = daily[[target_col]].copy()
    df = df.rename(columns={target_col: "y"})
    # Carry the full feature columns over for XGBoost via a side-channel
    # — the validator only inspects the target column on the renamed
    # frame, but our fit_fn references the original ``daily`` directly.
    if len(df) < initial_window + horizon:
        return None

    def model_factory() -> ProphetXGBForecaster:
        return ProphetXGBForecaster(
            horizon_days=horizon,
            n_estimators=hp.n_estimators,
            max_depth=hp.max_depth,
            learning_rate=hp.learning_rate,
        )

    def fit_fn(model: ProphetXGBForecaster, train_df: pd.DataFrame) -> None:
        # The validator hands us a single-column slice; rehydrate from
        # the persona's full daily frame using the date index.
        history = daily.loc[train_df.index]
        model.fit(history)

    def predict_fn(
        model: ProphetXGBForecaster, test_df: pd.DataFrame
    ) -> np.ndarray:
        forecast = model.predict(n=len(test_df))
        return forecast.predictions["yhat"].to_numpy()

    validator: WalkForwardValidator[ProphetXGBForecaster] = WalkForwardValidator(
        initial_window=initial_window,
        horizon=horizon,
        step=step,
        target_col="y",
    )
    result = validator.validate(
        df,
        model_factory=model_factory,
        fit_fn=fit_fn,
        predict_fn=predict_fn,
    )
    if not result.folds:
        return None
    return {
        "persona_id": persona.persona_id,
        **{f"mean_{k}": v for k, v in result.mean_metrics.items()},
        "n_folds": float(result.n_folds),
    }


# ----------------------------------------------------------------------------
# Comparison with LSTM
# ----------------------------------------------------------------------------


def compare_to_lstm(
    personas: Sequence[_LoadedPersona],
    *,
    fallback_hp: _Hyperparams,
    train_days: int,
    horizon_days: int,
    lstm: LSTMTransformerForecaster | None,
) -> dict[str, Any]:
    """Per-persona MAE comparison on the same short-history slices.

    If ``lstm`` is None (model not available), returns fallback-only
    metrics. Note: the LSTM was trained with a 90-day lookback; we hand
    it ``train_days`` of history and let it predict. If history < 90
    days, the LSTM cannot predict — we record it as ``None``.
    """
    rows: list[dict[str, float]] = []
    for persona in personas:
        fb = _fit_and_score(
            persona,
            hp=fallback_hp,
            train_days=train_days,
            horizon_days=horizon_days,
        )
        if fb is None:
            continue
        row: dict[str, float] = {
            "fallback_mae_7d": fb["mae_7d"],
            "fallback_mae_30d": fb["mae_30d"],
        }
        if lstm is not None and train_days >= lstm.lookback_days:
            history = persona.daily.iloc[:train_days]
            actuals = persona.daily.iloc[
                train_days : train_days + horizon_days
            ]["daily_net_cashflow"].to_numpy()
            try:
                lstm_forecast = lstm.predict(history=history)
                lstm_preds = lstm_forecast.predictions["yhat"].to_numpy()
                row["lstm_mae_7d"] = float(
                    np.mean(np.abs(lstm_preds[:7] - actuals[:7]))
                )
                row["lstm_mae_30d"] = float(np.mean(np.abs(lstm_preds - actuals)))
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(
                    "LSTM predict failed for %s: %s", persona.persona_id, e
                )
        rows.append(row)

    summary: dict[str, Any] = {
        "n_personas": len(rows),
        "fallback_mean_mae_7d": float(
            np.mean([r["fallback_mae_7d"] for r in rows])
        ) if rows else float("nan"),
        "fallback_mean_mae_30d": float(
            np.mean([r["fallback_mae_30d"] for r in rows])
        ) if rows else float("nan"),
    }
    lstm_rows = [r for r in rows if "lstm_mae_30d" in r]
    if lstm_rows:
        summary["lstm_mean_mae_7d"] = float(
            np.mean([r["lstm_mae_7d"] for r in lstm_rows])
        )
        summary["lstm_mean_mae_30d"] = float(
            np.mean([r["lstm_mae_30d"] for r in lstm_rows])
        )
        summary["n_lstm_personas"] = len(lstm_rows)
        # "Fallback better than LSTM on N personas of M" — answers the
        # question "does the LSTM beat the fallback at this history
        # length?".
        wins = sum(
            1
            for r in lstm_rows
            if r["fallback_mae_30d"] < r["lstm_mae_30d"]
        )
        summary["fallback_wins_over_lstm"] = wins
    return summary


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class FallbackPipelineConfig:
    forecaster_dir: Path = field(
        default_factory=lambda: Path("data/training/forecaster")
    )
    output_dir: Path | None = None
    max_personas: int | None = None
    val_frac: float = 0.15
    test_frac: float = 0.15
    short_history_days: int = 120  # 4 months
    train_days: int = 90  # First 90 days for fit
    horizon_days: int = 30
    walk_forward_initial: int = 90
    walk_forward_step: int = 30
    seed: int = 42
    quick: bool = False
    compare_lstm: bool = True
    lstm_model_dir: Path | None = None


def run_pipeline(cfg: FallbackPipelineConfig) -> dict[str, Any]:
    if cfg.output_dir is None:
        cfg.output_dir = CashPulseConfig().data_dir / "models"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 5: Prophet + XGBoost fallback forecaster"
        " training[/bold cyan]"
    )
    console.print(f"forecaster_dir     {cfg.forecaster_dir}")
    console.print(f"output_dir         {cfg.output_dir}")
    console.print(
        f"short history      {cfg.short_history_days}d"
        f"  (fit on first {cfg.train_days}d, predict {cfg.horizon_days}d)"
    )

    console.print("[bold]Step 1[/bold]: loading + featurizing personas...")
    t0 = time.perf_counter()
    personas_full = load_personas(
        cfg.forecaster_dir, max_personas=cfg.max_personas
    )
    console.print(
        f"  loaded {len(personas_full)} personas "
        f"({time.perf_counter() - t0:.1f}s)"
    )

    console.print("[bold]Step 2[/bold]: restricting to short-history windows...")
    personas = slice_personas(personas_full, total_days=cfg.short_history_days)
    console.print(
        f"  kept {len(personas)} personas with >= {cfg.short_history_days} days"
    )
    if not personas:
        msg = (
            f"No personas long enough for {cfg.short_history_days}-day window."
        )
        raise CashPulseError(msg)

    console.print("[bold]Step 3[/bold]: splitting by persona (stratified)...")
    splits = split_by_persona(
        personas,
        val_frac=cfg.val_frac,
        test_frac=cfg.test_frac,
        seed=cfg.seed,
    )
    console.print(
        f"  train={len(splits.train)}  val={len(splits.val)}  "
        f"test={len(splits.test)}"
    )

    console.print("[bold]Step 4[/bold]: grid search on val personas...")
    grid: Iterable[_Hyperparams] = _QUICK_GRID if cfg.quick else _FULL_GRID
    t0 = time.perf_counter()
    entries = grid_search(
        splits.val,
        grid=list(grid),
        train_days=cfg.train_days,
        horizon_days=cfg.horizon_days,
    )
    grid_seconds = time.perf_counter() - t0
    if not entries:
        msg = "Grid search produced no scored configurations."
        raise CashPulseError(msg)
    best = entries[0]
    console.print(
        f"  best: n={best.hyperparams.n_estimators}, "
        f"d={best.hyperparams.max_depth}, "
        f"lr={best.hyperparams.learning_rate} -> "
        f"MAE-30d={best.mean_mae_30d:.2f}  ({grid_seconds:.1f}s total)"
    )

    console.print(
        "[bold]Step 5[/bold]: walk-forward CV on test personas with best HP..."
    )
    wf_rows: list[dict[str, float]] = []
    for persona in splits.test:
        wf = walk_forward_fallback(
            persona,
            hp=best.hyperparams,
            initial_window=cfg.walk_forward_initial,
            horizon=cfg.horizon_days,
            step=cfg.walk_forward_step,
        )
        if wf is not None:
            wf_rows.append(wf)
            console.print(
                f"  {persona.persona_id}: folds={int(wf['n_folds'])}  "
                f"mean_mae={wf.get('mean_mae', float('nan')):.2f}  "
                f"mean_rmse={wf.get('mean_rmse', float('nan')):.2f}"
            )
    test_mae = (
        float(np.mean([r["mean_mae"] for r in wf_rows])) if wf_rows else float("nan")
    )
    test_rmse = (
        float(np.mean([r["mean_rmse"] for r in wf_rows])) if wf_rows else float("nan")
    )

    console.print(
        "[bold]Step 6[/bold]: comparing fallback vs LSTM on short-history slices..."
    )
    lstm_model: LSTMTransformerForecaster | None = None
    if cfg.compare_lstm:
        try:
            store = ModelStore(cfg.output_dir)
            lstm_model = store.load(LSTMTransformerForecaster)
            console.print("  loaded LSTM-Transformer model for comparison")
        except Exception as e:
            console.print(
                f"  [yellow]LSTM not available for comparison: {e}[/yellow]"
            )
    comparison = compare_to_lstm(
        splits.test,
        fallback_hp=best.hyperparams,
        train_days=cfg.train_days,
        horizon_days=cfg.horizon_days,
        lstm=lstm_model,
    )
    if "lstm_mean_mae_30d" in comparison:
        console.print(
            f"  fallback MAE-30d={comparison['fallback_mean_mae_30d']:.2f}  "
            f"vs LSTM MAE-30d={comparison['lstm_mean_mae_30d']:.2f}  "
            f"(fallback wins {comparison['fallback_wins_over_lstm']} "
            f"of {comparison['n_lstm_personas']} personas)"
        )
    else:
        console.print(
            f"  fallback MAE-30d={comparison['fallback_mean_mae_30d']:.2f}  "
            "(LSTM unavailable)"
        )

    console.print(
        "[bold]Step 7[/bold]: training representative model on median-MAE persona..."
    )
    representative = _pick_representative_persona(
        splits.train + splits.val, hp=best.hyperparams,
        train_days=cfg.train_days, horizon_days=cfg.horizon_days,
    )
    if representative is None:
        msg = "No persona could be fitted for the representative artifact."
        raise CashPulseError(msg)
    rep_persona, rep_score = representative
    console.print(
        f"  representative: {rep_persona.persona_id} "
        f"(MAE-30d={rep_score['mae_30d']:.2f})"
    )
    final_model = ProphetXGBForecaster(
        horizon_days=cfg.horizon_days,
        n_estimators=best.hyperparams.n_estimators,
        max_depth=best.hyperparams.max_depth,
        learning_rate=best.hyperparams.learning_rate,
    )
    final_model.fit(rep_persona.daily.iloc[: cfg.train_days])

    console.print(
        f"[bold]Step 8[/bold]: saving via ModelStore -> {cfg.output_dir}"
    )
    store = ModelStore(cfg.output_dir)
    target_path = store.save(final_model)

    metadata: dict[str, Any] = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": asdict(cfg),
        "best_hyperparams": best.hyperparams.as_dict(),
        "val_metrics": best.to_json(),
        "test_metrics": {
            "n_personas": len(wf_rows),
            "walk_forward_mean_mae": test_mae,
            "walk_forward_mean_rmse": test_rmse,
        },
        "walk_forward_per_persona": wf_rows,
        "grid_search": [e.to_json() for e in entries],
        "comparison_vs_lstm": comparison,
        "representative_persona": rep_persona.persona_id,
        "representative_score": rep_score,
        "train_personas": [p.persona_id for p in splits.train],
        "val_personas": [p.persona_id for p in splits.val],
        "test_personas": [p.persona_id for p in splits.test],
        "grid_seconds": grid_seconds,
    }
    (target_path / "training_metadata.json").write_text(
        json.dumps(_json_safe(metadata), indent=2), encoding="utf-8"
    )

    return {
        "model_dir": str(target_path),
        "best_hyperparams": best.hyperparams.as_dict(),
        "test_walk_forward_mae": test_mae,
        "grid_seconds": grid_seconds,
    }


def _pick_representative_persona(
    candidates: Sequence[_LoadedPersona],
    *,
    hp: _Hyperparams,
    train_days: int,
    horizon_days: int,
) -> tuple[_LoadedPersona, dict[str, float]] | None:
    """Pick the persona whose held-out MAE is closest to the median."""
    scored: list[tuple[_LoadedPersona, dict[str, float]]] = []
    for persona in candidates:
        row = _fit_and_score(
            persona,
            hp=hp,
            train_days=train_days,
            horizon_days=horizon_days,
        )
        if row is not None:
            scored.append((persona, row))
    if not scored:
        return None
    maes = np.array([s[1]["mae_30d"] for s in scored])
    median = float(np.median(maes))
    idx = int(np.argmin(np.abs(maes - median)))
    return scored[idx]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m cashpulse.training.train_fallback_forecaster",
        description="Train the Prophet + XGBoost fallback forecaster.",
    )
    p.add_argument(
        "--forecaster-dir",
        type=Path,
        default=Path("data/training/forecaster"),
    )
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-personas", type=int, default=None)
    p.add_argument(
        "--short-history-days",
        type=int,
        default=120,
        help="Total days of history per persona (the fallback's slice).",
    )
    p.add_argument(
        "--train-days",
        type=int,
        default=90,
        help="Days used to fit before the held-out horizon.",
    )
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument(
        "--quick",
        action="store_true",
        help="Use a 3-point grid instead of the full 27-point grid.",
    )
    p.add_argument(
        "--no-compare-lstm",
        dest="compare_lstm",
        action="store_false",
        help="Skip the LSTM-vs-fallback comparison.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = FallbackPipelineConfig(
        forecaster_dir=args.forecaster_dir,
        output_dir=args.output,
        max_personas=args.max_personas,
        short_history_days=args.short_history_days,
        train_days=args.train_days,
        horizon_days=args.horizon,
        seed=args.seed,
        quick=args.quick,
        compare_lstm=args.compare_lstm,
    )
    try:
        result = run_pipeline(cfg)
    except CashPulseError as e:
        console.print(f"[bold red]Training failed:[/bold red] {e}")
        return 1
    console.print(
        f"[green]Done.[/green] Fallback model: {result['model_dir']}"
    )
    console.print(f"  best hyperparams: {result['best_hyperparams']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "FallbackPipelineConfig",
    "compare_to_lstm",
    "grid_search",
    "main",
    "run_pipeline",
    "slice_personas",
    "slice_to_short_history",
    "walk_forward_fallback",
]
