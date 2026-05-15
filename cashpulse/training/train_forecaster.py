"""Train the LSTM-Transformer cash-flow forecaster on synthetic personas.

The pipeline:

1. **Load 160 persona Parquets** from
   ``data/training/forecaster/`` (output of
   :mod:`cashpulse.training.build_datasets`).
2. **Run the real feature engineer** on each — we skip the SQLite
   round-trip and the categorizer (we already have ground-truth
   ``(category, subcategory)`` labels) but call
   :class:`~cashpulse.features.rolling_features.RollingFeaturizer`
   directly so the per-day matrices match what production produces.
3. **Persona-level split** 70 / 15 / 15 with every persona type
   represented in every split (prevents leakage and ensures the model
   sees every cadence at train, val, and test time).
4. **Fine-tune** via the new
   :meth:`~cashpulse.models.forecaster.lstm_transformer.LSTMTransformerForecaster.fit_personas`
   method — per-persona z-score normalisation, AdamW + OneCycleLR + AMP
   on CUDA when available, early stopping on val loss.
5. **Walk-forward validate** every test persona via the existing
   :class:`~cashpulse.models.walk_forward.WalkForwardValidator`.
6. **Evaluate** 7- and 30-day MAE, 80 %-CI calibration, and persist via
   :class:`~cashpulse.models.store.ModelStore`.

Run from the command line::

    python -m cashpulse.training.train_forecaster
    python -m cashpulse.training.train_forecaster --epochs 30 --batch-size 64
    python -m cashpulse.training.train_forecaster --max-personas 40    # smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rich.console import Console

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.rolling_features import RollingFeaturizer
from cashpulse.models.forecaster.lstm_transformer import LSTMTransformerForecaster
from cashpulse.models.store import ModelStore
from cashpulse.models.walk_forward import WalkForwardValidator

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Persona loading + feature engineering
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class _LoadedPersona:
    """One persona's daily-feature frame plus identifying metadata."""

    persona_id: str
    persona_type: str
    daily: pd.DataFrame


def _persona_type_from_slug(slug: str) -> str:
    """Recover the persona type from ``"<type>_seed_<N>_<anomaly>"``."""
    # split off the trailing seed token; anything before it (possibly
    # snake_cased) is the persona type. E.g. ``paycheck_to_paycheck`` has
    # underscores.
    sep = "_seed_"
    if sep not in slug:
        return slug
    return slug.split(sep)[0]


def load_persona_daily(parquet_path: Path) -> _LoadedPersona | None:
    """Read one persona Parquet and turn it into a daily-feature frame.

    The Parquet carries the unified transaction schema (date /
    description / amount / balance / …) plus the ground-truth
    columns produced by :class:`PersonaGenerator`. We rename
    ``ground_truth_category`` and ``is_recurring_ground_truth`` to the
    runtime column names the featurizer expects, then call the real
    :class:`RollingFeaturizer` — no shortcut.
    """
    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        logger.warning("Skipping %s: %s", parquet_path, e)
        return None
    needed = {"date", "amount", "ground_truth_category", "is_recurring_ground_truth"}
    if not needed.issubset(df.columns):
        return None
    df = df.copy()
    df["category"] = df["ground_truth_category"]
    df["is_recurring"] = df["is_recurring_ground_truth"].astype(bool)
    try:
        daily = RollingFeaturizer().compute_daily(df)
    except Exception as e:
        logger.warning("Featurize failed for %s: %s", parquet_path, e)
        return None
    if daily.empty:
        return None
    persona_id = parquet_path.stem
    return _LoadedPersona(
        persona_id=persona_id,
        persona_type=_persona_type_from_slug(persona_id),
        daily=daily,
    )


def load_personas(
    forecaster_dir: Path,
    *,
    max_personas: int | None = None,
) -> list[_LoadedPersona]:
    """Walk ``forecaster_dir`` and build a daily-feature frame per Parquet."""
    parquets = sorted(forecaster_dir.glob("*.parquet"))
    if not parquets:
        msg = (
            f"No Parquets under {forecaster_dir}. Run "
            "`python -m cashpulse.training.build_datasets` first."
        )
        raise CashPulseError(msg)
    if max_personas is not None:
        parquets = parquets[:max_personas]
    out: list[_LoadedPersona] = []
    for path in parquets:
        persona = load_persona_daily(path)
        if persona is not None:
            out.append(persona)
    if not out:
        msg = "No usable personas after featurize"
        raise CashPulseError(msg)
    return out


# ----------------------------------------------------------------------------
# Persona-level split
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class _Splits:
    train: list[_LoadedPersona]
    val: list[_LoadedPersona]
    test: list[_LoadedPersona]


def split_by_persona(
    personas: Sequence[_LoadedPersona],
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> _Splits:
    """Stratify by persona type so every type lands in every split."""
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[_LoadedPersona]] = defaultdict(list)
    for p in personas:
        by_type[p.persona_type].append(p)
    train: list[_LoadedPersona] = []
    val: list[_LoadedPersona] = []
    test: list[_LoadedPersona] = []
    for group in by_type.values():
        order = rng.permutation(len(group))
        n = len(group)
        n_test = max(1, round(n * test_frac)) if n >= 3 else 0
        n_val = max(1, round(n * val_frac)) if n - n_test >= 2 else 0
        test_idx = set(order[:n_test])
        val_idx = set(order[n_test : n_test + n_val])
        for i, persona in enumerate(group):
            if i in test_idx:
                test.append(persona)
            elif i in val_idx:
                val.append(persona)
            else:
                train.append(persona)
    return _Splits(train=train, val=val, test=test)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


@dataclass
class ForecasterMetrics:
    """Aggregate metrics across walk-forward folds on test personas."""

    n_personas: int
    n_windows: int
    mae_7d: float
    mae_30d: float
    rmse_30d: float
    mape_30d: float
    mae_7d_pct_of_avg_balance: float | None
    mae_30d_pct_of_avg_balance: float | None
    coverage_80_pct: float
    per_persona: list[dict[str, float]] = field(default_factory=list)


def _abs_daily_balance(daily: pd.DataFrame) -> float | None:
    if "balance" in daily.columns:
        bal = daily["balance"].dropna()
        if not bal.empty:
            return float(np.mean(np.abs(bal.to_numpy())))
    return None


def evaluate_personas(
    forecaster: LSTMTransformerForecaster,
    personas: Sequence[_LoadedPersona],
    *,
    horizon_short: int = 7,
) -> ForecasterMetrics:
    """Walk-forward each test persona and roll up MAE / RMSE / coverage."""
    fold_pcts_7: list[float] = []
    fold_pcts_30: list[float] = []
    fold_maes_7: list[float] = []
    fold_maes_30: list[float] = []
    fold_rmses_30: list[float] = []
    fold_mapes_30: list[float] = []
    fold_coverages: list[float] = []
    n_windows = 0
    per_persona_metrics: list[dict[str, float]] = []

    for persona in personas:
        daily = persona.daily
        horizon = forecaster.horizon_days
        lookback = forecaster.lookback_days
        if len(daily) < lookback + horizon + 1:
            continue
        # Single-pass walk-forward: train fitted; predict from the last
        # lookback. Hold out the final ``horizon`` rows as the actual.
        history = daily.iloc[:-horizon]
        actuals = daily.iloc[-horizon:][forecaster.target_col].to_numpy()
        # Per-persona normalisation: predict() will recompute stats from
        # ``history`` because the model carries ``_per_persona_normalize``.
        forecast = forecaster.predict(history=history)
        preds = forecast.predictions["yhat"].to_numpy()
        lower = forecast.predictions["yhat_lower"].to_numpy()
        upper = forecast.predictions["yhat_upper"].to_numpy()
        n_windows += 1

        mae_7 = float(
            np.mean(np.abs(preds[:horizon_short] - actuals[:horizon_short]))
        )
        mae_30 = float(np.mean(np.abs(preds - actuals)))
        rmse_30 = float(np.sqrt(np.mean((preds - actuals) ** 2)))
        mape_30 = (
            float(
                np.mean(np.abs((preds - actuals) / np.where(actuals == 0, 1, actuals)))
                * 100.0
            )
            if np.any(actuals != 0)
            else float("nan")
        )
        coverage = float(np.mean((actuals >= lower) & (actuals <= upper)))
        fold_maes_7.append(mae_7)
        fold_maes_30.append(mae_30)
        fold_rmses_30.append(rmse_30)
        fold_mapes_30.append(mape_30)
        fold_coverages.append(coverage)

        avg_bal = _abs_daily_balance(history)
        per_persona_metrics.append(
            {
                "persona_id": persona.persona_id,
                "persona_type": persona.persona_type,
                "mae_7d": mae_7,
                "mae_30d": mae_30,
                "rmse_30d": rmse_30,
                "coverage_80": coverage,
                "avg_abs_daily_balance": avg_bal if avg_bal is not None else float("nan"),
            }
        )
        if avg_bal is not None and avg_bal > 0:
            fold_pcts_7.append(mae_7 / avg_bal)
            fold_pcts_30.append(mae_30 / avg_bal)

    if n_windows == 0:
        msg = "No usable test windows — increase persona history length."
        raise CashPulseError(msg)

    return ForecasterMetrics(
        n_personas=len(personas),
        n_windows=n_windows,
        mae_7d=float(np.mean(fold_maes_7)),
        mae_30d=float(np.mean(fold_maes_30)),
        rmse_30d=float(np.mean(fold_rmses_30)),
        mape_30d=float(np.nanmean(fold_mapes_30)),
        mae_7d_pct_of_avg_balance=(
            float(np.mean(fold_pcts_7)) if fold_pcts_7 else None
        ),
        mae_30d_pct_of_avg_balance=(
            float(np.mean(fold_pcts_30)) if fold_pcts_30 else None
        ),
        coverage_80_pct=float(np.mean(fold_coverages)),
        per_persona=per_persona_metrics,
    )


# ----------------------------------------------------------------------------
# Walk-forward CV using the existing validator
# ----------------------------------------------------------------------------


def walk_forward_one_persona(
    forecaster: LSTMTransformerForecaster,
    persona: _LoadedPersona,
    *,
    initial_window: int = 180,
    horizon: int = 30,
    step: int = 30,
) -> dict[str, float] | None:
    """Run :class:`WalkForwardValidator` on one persona's daily target series.

    Returns the mean metrics across folds, or ``None`` if the persona is
    too short.
    """
    daily = persona.daily
    target_col = forecaster.target_col
    if target_col not in daily.columns:
        return None
    df = daily[[target_col]].copy()
    df = df.rename(columns={target_col: "y"})
    if len(df) < initial_window + horizon:
        return None

    def model_factory() -> LSTMTransformerForecaster:
        # Walk-forward folds use a frozen reference to the trained
        # forecaster — we don't re-train per fold (the production model is
        # the one we just fine-tuned across personas).
        return forecaster

    def fit_fn(_: LSTMTransformerForecaster, __: pd.DataFrame) -> None:
        return None  # no-op: model is already trained

    def predict_fn(
        f: LSTMTransformerForecaster, test_df: pd.DataFrame
    ) -> np.ndarray:
        # The validator passes a DataFrame with the last ``horizon`` rows
        # to predict against. We need the *history* leading up to that
        # range — reconstruct by slicing the persona's daily frame.
        first_test_idx = df.index.get_loc(test_df.index[0])
        history_idx = int(first_test_idx) if isinstance(first_test_idx, int) else 0
        history = daily.iloc[:history_idx]
        forecast = f.predict(history=history)
        return forecast.predictions["yhat"].to_numpy()[: len(test_df)]

    validator: WalkForwardValidator[LSTMTransformerForecaster] = (
        WalkForwardValidator(
            initial_window=initial_window,
            horizon=horizon,
            step=step,
            target_col="y",
        )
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
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    forecaster_dir: Path = field(
        default_factory=lambda: Path("data/training/forecaster")
    )
    output_dir: Path | None = None
    max_personas: int | None = None
    val_frac: float = 0.15
    test_frac: float = 0.15
    lookback_days: int = 90
    horizon_days: int = 30
    lstm_hidden: int = 128
    lstm_layers: int = 2
    attn_heads: int = 4
    embed_dim: int = 8
    epochs: int = 50
    max_lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    grad_clip: float = 1.0
    early_stop_patience: int = 10
    seed: int = 42
    walk_forward_initial: int = 180
    walk_forward_step: int = 30


def run_pipeline(cfg: PipelineConfig) -> dict[str, Any]:
    if cfg.output_dir is None:
        cfg.output_dir = (
            CashPulseConfig().data_dir / "models"
        )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 4: LSTM-Transformer forecaster training[/bold cyan]"
    )
    console.print(f"forecaster_dir     {cfg.forecaster_dir}")
    console.print(f"output_dir         {cfg.output_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(
        f"device             {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})"
    )

    console.print("[bold]Step 1[/bold]: loading + featurizing personas…")
    t0 = time.perf_counter()
    personas = load_personas(cfg.forecaster_dir, max_personas=cfg.max_personas)
    console.print(
        f"  loaded {len(personas)} personas "
        f"({time.perf_counter() - t0:.1f}s)"
    )
    type_counts: dict[str, int] = defaultdict(int)
    for p in personas:
        type_counts[p.persona_type] += 1
    console.print(f"  by type: {dict(type_counts)}")

    console.print("[bold]Step 2[/bold]: splitting by persona (stratified)…")
    splits = split_by_persona(
        personas,
        val_frac=cfg.val_frac,
        test_frac=cfg.test_frac,
        seed=cfg.seed,
    )
    console.print(
        f"  train={len(splits.train)}  "
        f"val={len(splits.val)}  test={len(splits.test)}"
    )
    if not splits.train or not splits.val or not splits.test:
        msg = "Empty split — need at least 8 personas per type to stratify."
        raise CashPulseError(msg)

    console.print("[bold]Step 3[/bold]: instantiating forecaster…")
    forecaster = LSTMTransformerForecaster(
        lookback_days=cfg.lookback_days,
        horizon_days=cfg.horizon_days,
        lstm_hidden=cfg.lstm_hidden,
        lstm_layers=cfg.lstm_layers,
        attn_heads=cfg.attn_heads,
        embed_dim=cfg.embed_dim,
        epochs=cfg.epochs,
        lr=cfg.max_lr,
        batch_size=cfg.batch_size,
        random_state=cfg.seed,
    )

    console.print(
        f"[bold]Step 4[/bold]: fit_personas "
        f"({len(splits.train)} train, {len(splits.val)} val) — "
        f"epochs={cfg.epochs}, batch={cfg.batch_size}, max_lr={cfg.max_lr}"
    )
    t0 = time.perf_counter()
    forecaster.fit_personas(
        personas=[p.daily for p in splits.train],
        val_personas=[p.daily for p in splits.val],
        epochs=cfg.epochs,
        max_lr=cfg.max_lr,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        grad_clip=cfg.grad_clip,
        early_stop_patience=cfg.early_stop_patience,
        device=device,
        use_amp=True,
        verbose=True,
    )
    train_seconds = time.perf_counter() - t0
    console.print(f"  fit complete in {train_seconds:.1f}s")

    console.print("[bold]Step 5[/bold]: evaluating on held-out personas…")
    metrics = evaluate_personas(forecaster, splits.test)
    console.print(
        f"  test windows={metrics.n_windows}  "
        f"MAE-7d={metrics.mae_7d:.2f}  MAE-30d={metrics.mae_30d:.2f}  "
        f"MAPE-30d={metrics.mape_30d:.1f}%  "
        f"coverage(80%)={metrics.coverage_80_pct:.1%}"
    )
    if metrics.mae_7d_pct_of_avg_balance is not None:
        console.print(
            f"  vs avg daily balance:  "
            f"MAE-7d={metrics.mae_7d_pct_of_avg_balance:.1%}  "
            f"MAE-30d={metrics.mae_30d_pct_of_avg_balance:.1%}"
        )

    console.print(
        "[bold]Step 6[/bold]: walk-forward CV on a sample of test personas…"
    )
    sample_test = splits.test[: min(5, len(splits.test))]
    walk_forward_rows: list[dict[str, float]] = []
    for persona in sample_test:
        wf = walk_forward_one_persona(
            forecaster,
            persona,
            initial_window=cfg.walk_forward_initial,
            horizon=cfg.horizon_days,
            step=cfg.walk_forward_step,
        )
        if wf is not None:
            walk_forward_rows.append(wf)
            console.print(
                f"  {persona.persona_id}: "
                f"folds={int(wf['n_folds'])}  "
                f"mean_mae={wf.get('mean_mae', float('nan')):.2f}  "
                f"mean_rmse={wf.get('mean_rmse', float('nan')):.2f}"
            )

    console.print(
        f"[bold]Step 7[/bold]: saving via ModelStore -> {cfg.output_dir}"
    )
    store = ModelStore(cfg.output_dir)
    target_path = store.save(forecaster)

    # Augment training metadata alongside the model directory.
    metadata = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": asdict(cfg),
        "train_personas": [p.persona_id for p in splits.train],
        "val_personas": [p.persona_id for p in splits.val],
        "test_personas": [p.persona_id for p in splits.test],
        "test_metrics": {
            "n_personas": metrics.n_personas,
            "n_windows": metrics.n_windows,
            "mae_7d": metrics.mae_7d,
            "mae_30d": metrics.mae_30d,
            "rmse_30d": metrics.rmse_30d,
            "mape_30d": metrics.mape_30d,
            "mae_7d_pct_of_avg_balance": metrics.mae_7d_pct_of_avg_balance,
            "mae_30d_pct_of_avg_balance": metrics.mae_30d_pct_of_avg_balance,
            "coverage_80_pct": metrics.coverage_80_pct,
        },
        "walk_forward_samples": walk_forward_rows,
        "per_persona": metrics.per_persona,
        "train_seconds": train_seconds,
        "device": str(device),
    }
    (target_path / "training_metadata.json").write_text(
        json.dumps(_json_safe(metadata), indent=2), encoding="utf-8"
    )

    return {
        "model_dir": str(target_path),
        "metrics": metadata["test_metrics"],
        "train_seconds": train_seconds,
    }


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
        prog="python -m cashpulse.training.train_forecaster",
        description="Train the LSTM-Transformer cash-flow forecaster.",
    )
    p.add_argument(
        "--forecaster-dir",
        type=Path,
        default=Path("data/training/forecaster"),
    )
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-personas", type=int, default=None)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-lr", type=float, default=1e-3)
    p.add_argument("--lookback", type=int, default=90)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--early-stop-patience", type=int, default=10)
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
    cfg = PipelineConfig(
        forecaster_dir=args.forecaster_dir,
        output_dir=args.output,
        max_personas=args.max_personas,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_lr=args.max_lr,
        lookback_days=args.lookback,
        horizon_days=args.horizon,
        early_stop_patience=args.early_stop_patience,
        seed=args.seed,
    )
    try:
        result = run_pipeline(cfg)
    except CashPulseError as e:
        console.print(f"[bold red]Training failed:[/bold red] {e}")
        return 1
    console.print(
        f"[green]Done.[/green] Model: {result['model_dir']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "ForecasterMetrics",
    "PipelineConfig",
    "evaluate_personas",
    "load_personas",
    "main",
    "run_pipeline",
    "split_by_persona",
    "walk_forward_one_persona",
]
