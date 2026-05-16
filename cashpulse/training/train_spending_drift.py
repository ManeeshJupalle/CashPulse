"""Train the spending-drift autoencoder.

The detector in :mod:`cashpulse.models.anomaly.spending_drift` is
**per-user by design**: its 30-day rolling per-category windows and
per-category mean/std reconstruction-error baselines only make sense
within one user's history. The architecture spec calls for training
"on the first 6 months of data" — that's *each user's first 6
months*, not the population's.

This script therefore:

1. Loads every clean persona's transactions.
2. **Trains one detector per clean persona** on each persona's first
   ``train_months`` months, holds out the remaining months for an
   in-persona false-positive check, then runs the detector on the
   *same persona's drift-injected variant* (from ``anomaly_dirty/``)
   for the true-positive check.
3. Aggregates precision / recall / FP rate across personas.
4. Picks one representative detector (median MAE on its in-persona FP
   check) and persists that artifact — production reloads it for cold
   starts and the runner re-fits on the actual user's data when
   enough history is available.
5. Writes the full per-persona evaluation matrix as a sidecar
   ``training_metadata.json``.

Run::

    python -m cashpulse.training.train_spending_drift
    python -m cashpulse.training.train_spending_drift --max-personas 32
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
from rich.console import Console

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.models.anomaly.spending_drift import SpendingDriftDetector
from cashpulse.models.store import ModelStore
from cashpulse.training.persona_loader import (
    LoadedPersona,
    load_personas,
)

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Per-persona fit + evaluation
# ----------------------------------------------------------------------------


@dataclass
class DriftEvalRow:
    """One persona's drift evaluation."""

    persona_id: str
    persona_type: str
    in_persona_fp_alerts: int
    drift_alerts: int
    drift_max_sigma: float
    drift_flagged_categories: list[str]
    fit_seconds: float


def _split_history(
    transactions: pd.DataFrame, train_months: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice persona transactions into (fit_window, fp_check_window)."""
    df = transactions.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    start = df["date"].min()
    cutoff = start + pd.DateOffset(months=train_months)
    fit_df = df[df["date"] < cutoff]
    fp_df = df[df["date"] >= cutoff]
    return fit_df, fp_df


def _drift_variant_id(persona_id: str) -> str:
    """``"couple_seed_0001_clean"`` → ``"couple_seed_0001_drift"``."""
    if persona_id.endswith("_clean"):
        return persona_id[: -len("_clean")] + "_drift"
    parts = persona_id.rsplit("_", 1)
    return parts[0] + "_drift"


def fit_one_persona(
    persona: LoadedPersona,
    dirty_index: dict[str, LoadedPersona],
    *,
    cfg_kwargs: dict[str, Any],
    train_months: int,
) -> tuple[SpendingDriftDetector | None, DriftEvalRow | None]:
    """Fit a detector on this persona's first months; evaluate it.

    Returns ``(None, None)`` if the persona has too few transactions
    or no matching drift variant.
    """
    fit_df, fp_df = _split_history(persona.transactions, train_months)
    if len(fit_df) < 30 or fit_df.loc[fit_df["amount"] < 0].empty:
        return None, None
    detector = SpendingDriftDetector(**cfg_kwargs)
    t0 = time.perf_counter()
    try:
        detector.fit(fit_df)
    except CashPulseError:
        return None, None
    fit_seconds = time.perf_counter() - t0

    # In-persona FP check: same persona, future half. Expect 0 alerts.
    fp_alerts = (
        detector.detect(fp_df) if not fp_df.empty else []
    )

    # True-positive check: drift variant of this persona.
    drift_variant = dirty_index.get(_drift_variant_id(persona.persona_id))
    drift_alerts: list[Any] = []
    if drift_variant is not None:
        drift_alerts = detector.detect(drift_variant.transactions)

    row = DriftEvalRow(
        persona_id=persona.persona_id,
        persona_type=persona.persona_type,
        in_persona_fp_alerts=len(fp_alerts),
        drift_alerts=len(drift_alerts),
        drift_max_sigma=max((a.sigma for a in drift_alerts), default=0.0),
        drift_flagged_categories=[a.category for a in drift_alerts],
        fit_seconds=fit_seconds,
    )
    return detector, row


# ----------------------------------------------------------------------------
# Aggregate metrics
# ----------------------------------------------------------------------------


def aggregate_metrics(rows: Sequence[DriftEvalRow]) -> dict[str, Any]:
    """Compute population-level precision/recall/FP rates."""
    if not rows:
        return {
            "n_personas": 0,
            "precision": float("nan"),
            "recall": float("nan"),
            "false_positive_rate_clean": float("nan"),
        }
    rows_with_drift = [r for r in rows if r.drift_alerts >= 0]
    tp = sum(1 for r in rows if r.drift_alerts > 0)
    fn = sum(1 for r in rows if r.drift_alerts == 0)
    fp = sum(1 for r in rows if r.in_persona_fp_alerts > 0)
    tn = sum(1 for r in rows if r.in_persona_fp_alerts == 0)

    precision_denom = tp + fp
    precision = (tp / precision_denom) if precision_denom else float("nan")
    recall = (tp / (tp + fn)) if (tp + fn) else float("nan")
    fp_rate = (fp / (fp + tn)) if (fp + tn) else float("nan")

    flagged_cat: dict[str, int] = defaultdict(int)
    for r in rows:
        for c in r.drift_flagged_categories:
            flagged_cat[c] += 1
    top_cat = sorted(flagged_cat.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "n_personas": len(rows_with_drift),
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives_clean": fp,
        "true_negatives_clean": tn,
        "precision": precision,
        "recall": recall,
        "false_positive_rate_clean": fp_rate,
        "per_category_flag_counts": top_cat,
    }


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class SpendingDriftPipelineConfig:
    clean_dir: Path = field(
        default_factory=lambda: Path("data/training/anomaly_clean")
    )
    dirty_dir: Path = field(
        default_factory=lambda: Path("data/training/anomaly_dirty")
    )
    overdraft_dir: Path = field(
        default_factory=lambda: Path("data/training/overdraft")
    )
    output_dir: Path | None = None
    max_personas: int | None = None
    window_days: int = 30
    epochs: int = 200
    learning_rate: float = 1e-3
    batch_size: int = 16
    sigma_threshold: float = 2.0
    train_months: int = 6
    seed: int = 42


def run_pipeline(cfg: SpendingDriftPipelineConfig) -> dict[str, Any]:
    if cfg.output_dir is None:
        cfg.output_dir = CashPulseConfig().data_dir / "models"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 6A: spending-drift autoencoder training[/bold cyan]"
    )
    console.print(f"clean_dir          {cfg.clean_dir}")
    console.print(f"dirty_dir          {cfg.dirty_dir}")
    console.print(f"output_dir         {cfg.output_dir}")
    console.print(
        f"train_months       {cfg.train_months}  "
        f"(rest of history used for in-persona FP check)"
    )

    console.print("[bold]Step 1[/bold]: loading clean personas...")
    clean = load_personas(cfg.clean_dir, max_personas=cfg.max_personas)
    clean_overdraft = [
        p
        for p in load_personas(cfg.overdraft_dir, max_personas=cfg.max_personas)
        if p.anomaly_tag == "clean"
    ]
    clean_all = clean + clean_overdraft
    console.print(
        f"  loaded {len(clean_all)} clean personas "
        f"({len(clean)} anomaly_clean + {len(clean_overdraft)} overdraft-clean)"
    )

    console.print("[bold]Step 2[/bold]: indexing drift-injected variants...")
    drift_personas = load_personas(
        cfg.dirty_dir, anomaly_tags={"drift"}, max_personas=cfg.max_personas
    )
    drift_index = {p.persona_id: p for p in drift_personas}
    console.print(f"  {len(drift_index)} drift variants available")

    console.print(
        f"[bold]Step 3[/bold]: training one detector per persona "
        f"(epochs={cfg.epochs}, batch={cfg.batch_size}, lr={cfg.learning_rate})..."
    )
    cfg_kwargs: dict[str, Any] = {
        "window_days": cfg.window_days,
        "epochs": cfg.epochs,
        "lr": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "sigma_threshold": cfg.sigma_threshold,
        "random_state": cfg.seed,
    }
    detectors: list[tuple[LoadedPersona, SpendingDriftDetector, DriftEvalRow]] = []
    total_fit_seconds = 0.0
    t0 = time.perf_counter()
    for persona in clean_all:
        detector, row = fit_one_persona(
            persona, drift_index, cfg_kwargs=cfg_kwargs, train_months=cfg.train_months
        )
        if detector is None or row is None:
            continue
        detectors.append((persona, detector, row))
        total_fit_seconds += row.fit_seconds
    walltime = time.perf_counter() - t0
    console.print(
        f"  trained {len(detectors)} detectors in {walltime:.1f}s "
        f"(sum-fit={total_fit_seconds:.1f}s)"
    )
    if not detectors:
        msg = "No detectors trained — check input data."
        raise CashPulseError(msg)

    # Persona-only rows (with a drift variant) — used for precision/recall.
    rows_with_drift = [
        row for _, _, row in detectors if drift_index.get(_drift_variant_id(row.persona_id)) is not None
    ]
    rows_all = [row for _, _, row in detectors]

    console.print("[bold]Step 4[/bold]: aggregating metrics...")
    metrics = aggregate_metrics(rows_with_drift)
    console.print(
        f"  precision={metrics['precision']:.2f}  "
        f"recall={metrics['recall']:.2f}  "
        f"FP-rate(in-persona)={metrics['false_positive_rate_clean']:.2%}  "
        f"(n={metrics['n_personas']} personas with drift pair)"
    )
    if metrics["per_category_flag_counts"]:
        top = metrics["per_category_flag_counts"][:5]
        console.print(
            "  top flagged categories: "
            + ", ".join(f"{c}({n})" for c, n in top)
        )

    console.print(
        "[bold]Step 5[/bold]: picking representative detector for the saved artifact..."
    )
    # Pick the detector whose row best matches the median: drift_alerts > 0
    # AND in_persona_fp_alerts == 0 if possible; tiebreak by closeness to
    # the median drift_max_sigma.
    good = [
        (persona, det, row)
        for persona, det, row in detectors
        if row.drift_alerts > 0 and row.in_persona_fp_alerts == 0
    ]
    candidates = good if good else detectors
    sigmas = np.array([row.drift_max_sigma for _, _, row in candidates])
    median = float(np.median(sigmas)) if sigmas.size else 0.0
    idx = int(np.argmin(np.abs(sigmas - median))) if sigmas.size else 0
    rep_persona, rep_detector, rep_row = candidates[idx]
    console.print(
        f"  representative: {rep_persona.persona_id} "
        f"(drift alerts={rep_row.drift_alerts}, "
        f"FP={rep_row.in_persona_fp_alerts})"
    )

    console.print(
        f"[bold]Step 6[/bold]: saving representative via ModelStore -> {cfg.output_dir}"
    )
    store = ModelStore(cfg.output_dir)
    target_path = store.save(rep_detector)

    metadata: dict[str, Any] = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": _config_to_json(cfg),
        "dataset": {
            "n_clean_personas": len(clean_all),
            "n_drift_variants": len(drift_index),
            "n_detectors_trained": len(detectors),
            "n_with_drift_pair": len(rows_with_drift),
        },
        "metrics": _json_safe(metrics),
        "representative": {
            "persona_id": rep_persona.persona_id,
            "persona_type": rep_persona.persona_type,
            "drift_alerts": rep_row.drift_alerts,
            "drift_max_sigma": rep_row.drift_max_sigma,
            "in_persona_fp_alerts": rep_row.in_persona_fp_alerts,
        },
        "per_persona": [asdict(r) for r in rows_all],
        "walltime_seconds": walltime,
    }
    (target_path / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return {
        "model_dir": str(target_path),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "false_positive_rate_clean": metrics["false_positive_rate_clean"],
        "walltime_seconds": walltime,
    }


def _config_to_json(cfg: SpendingDriftPipelineConfig) -> dict[str, Any]:
    return {
        "clean_dir": str(cfg.clean_dir),
        "dirty_dir": str(cfg.dirty_dir),
        "overdraft_dir": str(cfg.overdraft_dir),
        "output_dir": str(cfg.output_dir) if cfg.output_dir else None,
        "max_personas": cfg.max_personas,
        "window_days": cfg.window_days,
        "epochs": cfg.epochs,
        "learning_rate": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "sigma_threshold": cfg.sigma_threshold,
        "train_months": cfg.train_months,
        "seed": cfg.seed,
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
        prog="python -m cashpulse.training.train_spending_drift",
        description="Train the spending-drift autoencoder.",
    )
    p.add_argument("--clean-dir", type=Path, default=Path("data/training/anomaly_clean"))
    p.add_argument("--dirty-dir", type=Path, default=Path("data/training/anomaly_dirty"))
    p.add_argument("--overdraft-dir", type=Path, default=Path("data/training/overdraft"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-personas", type=int, default=None)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sigma-threshold", type=float, default=2.0)
    p.add_argument("--train-months", type=int, default=6)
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
    cfg = SpendingDriftPipelineConfig(
        clean_dir=args.clean_dir,
        dirty_dir=args.dirty_dir,
        overdraft_dir=args.overdraft_dir,
        output_dir=args.output,
        max_personas=args.max_personas,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        sigma_threshold=args.sigma_threshold,
        train_months=args.train_months,
        seed=args.seed,
    )
    try:
        result = run_pipeline(cfg)
    except CashPulseError as e:
        console.print(f"[bold red]Training failed:[/bold red] {e}")
        return 1
    console.print(f"[green]Done.[/green] Model: {result['model_dir']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "DriftEvalRow",
    "SpendingDriftPipelineConfig",
    "aggregate_metrics",
    "fit_one_persona",
    "main",
    "run_pipeline",
]
