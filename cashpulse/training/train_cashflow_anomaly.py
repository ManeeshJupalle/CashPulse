"""Train the daily cash-flow Isolation Forest.

The detector in :mod:`cashpulse.models.anomaly.cashflow_anomaly` is
also **per-user**: its day-of-week and day-of-month spending means are
computed at fit time, so a multi-persona fit averages across users
whose absolute spending differs by an order of magnitude. We follow
the same per-persona pattern as the spending-drift detector:

1. Load all clean personas (anomaly_clean + overdraft-clean).
2. Train one detector per persona on its first ``train_months`` of
   data; the remainder is the in-persona false-positive check.
3. For each persona that has a corresponding cashflow-injected dirty
   variant in ``anomaly_dirty/``, evaluate the detector on it for the
   true-positive check.
4. Aggregate precision/recall and pick the representative detector
   for serialisation.

Run::

    python -m cashpulse.training.train_cashflow_anomaly
    python -m cashpulse.training.train_cashflow_anomaly --max-personas 32
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.models.anomaly.cashflow_anomaly import CashFlowAnomalyDetector
from cashpulse.models.store import ModelStore
from cashpulse.training.persona_loader import LoadedPersona, load_personas

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Per-persona fit + evaluation
# ----------------------------------------------------------------------------


@dataclass
class CashflowEvalRow:
    persona_id: str
    persona_type: str
    fp_alerts: int
    fp_days: int
    dirty_alerts: int
    dirty_days: int
    fit_seconds: float


def _split_history(
    transactions: pd.DataFrame, train_months: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = transactions.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    start = df["date"].min()
    cutoff = start + pd.DateOffset(months=train_months)
    fit_df = df[df["date"] < cutoff].reset_index(drop=True)
    fp_df = df[df["date"] >= cutoff].reset_index(drop=True)
    return fit_df, fp_df


def _cashflow_variant_id(persona_id: str) -> str:
    if persona_id.endswith("_clean"):
        return persona_id[: -len("_clean")] + "_cashflow"
    parts = persona_id.rsplit("_", 1)
    return parts[0] + "_cashflow"


def fit_one_persona(
    persona: LoadedPersona,
    dirty_index: dict[str, LoadedPersona],
    *,
    n_estimators: int,
    contamination: float,
    train_months: int,
    seed: int,
) -> tuple[CashFlowAnomalyDetector | None, CashflowEvalRow | None]:
    """Fit a forest on this persona's first months; evaluate it."""
    fit_df, fp_df = _split_history(persona.transactions, train_months)
    if len(fit_df) < 30:
        return None, None
    detector = CashFlowAnomalyDetector(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed,
    )
    t0 = time.perf_counter()
    try:
        detector.fit(fit_df)
    except CashPulseError:
        return None, None
    fit_seconds = time.perf_counter() - t0

    fp_alerts = 0
    fp_days = 0
    if not fp_df.empty:
        scored = detector.predict(fp_df)
        if not scored.empty:
            fp_days = len(scored)
            fp_alerts = int(scored["is_anomaly"].sum())

    dirty_alerts = 0
    dirty_days = 0
    dirty_variant = dirty_index.get(_cashflow_variant_id(persona.persona_id))
    if dirty_variant is not None:
        dirty_df = dirty_variant.transactions.reset_index(drop=True)
        scored = detector.predict(dirty_df)
        if not scored.empty:
            dirty_days = len(scored)
            dirty_alerts = int(scored["is_anomaly"].sum())

    row = CashflowEvalRow(
        persona_id=persona.persona_id,
        persona_type=persona.persona_type,
        fp_alerts=fp_alerts,
        fp_days=fp_days,
        dirty_alerts=dirty_alerts,
        dirty_days=dirty_days,
        fit_seconds=fit_seconds,
    )
    return detector, row


def aggregate_metrics(rows: Sequence[CashflowEvalRow]) -> dict[str, Any]:
    if not rows:
        return {"n_personas": 0}
    with_dirty = [r for r in rows if r.dirty_days > 0]
    tp = sum(1 for r in with_dirty if r.dirty_alerts > 0)
    fn = sum(1 for r in with_dirty if r.dirty_alerts == 0)
    fp = sum(1 for r in rows if r.fp_alerts > 0)
    tn = sum(1 for r in rows if r.fp_alerts == 0)
    precision_denom = tp + fp
    precision = (tp / precision_denom) if precision_denom else float("nan")
    recall = (tp / (tp + fn)) if (tp + fn) else float("nan")
    fp_rate = (fp / (fp + tn)) if (fp + tn) else float("nan")

    dirty_day_rate = float(
        np.mean(
            [r.dirty_alerts / r.dirty_days for r in with_dirty if r.dirty_days > 0]
        )
    ) if with_dirty else float("nan")
    fp_day_rate = float(
        np.mean(
            [r.fp_alerts / r.fp_days for r in rows if r.fp_days > 0]
        )
    ) if rows else float("nan")

    return {
        "n_personas": len(rows),
        "n_with_dirty_variant": len(with_dirty),
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives_clean": fp,
        "true_negatives_clean": tn,
        "persona_precision": precision,
        "persona_recall": recall,
        "persona_fp_rate_clean": fp_rate,
        "day_anomaly_rate_dirty": dirty_day_rate,
        "day_anomaly_rate_clean_fp": fp_day_rate,
    }


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class CashflowPipelineConfig:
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
    n_estimators: int = 200
    contamination: float = 0.02
    train_months: int = 6
    seed: int = 42


def run_pipeline(cfg: CashflowPipelineConfig) -> dict[str, Any]:
    if cfg.output_dir is None:
        cfg.output_dir = CashPulseConfig().data_dir / "models"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 6B: cash-flow Isolation Forest training[/bold cyan]"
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

    console.print("[bold]Step 2[/bold]: indexing cashflow-injected variants...")
    cashflow_dirty = load_personas(
        cfg.dirty_dir,
        anomaly_tags={"cashflow"},
        max_personas=cfg.max_personas,
    )
    dirty_index = {p.persona_id: p for p in cashflow_dirty}
    console.print(f"  {len(dirty_index)} cashflow-dirty variants available")

    console.print(
        f"[bold]Step 3[/bold]: fitting one detector per persona "
        f"(n_estimators={cfg.n_estimators}, contamination={cfg.contamination})..."
    )
    detectors: list[
        tuple[LoadedPersona, CashFlowAnomalyDetector, CashflowEvalRow]
    ] = []
    t0 = time.perf_counter()
    for persona in clean_all:
        detector, row = fit_one_persona(
            persona,
            dirty_index,
            n_estimators=cfg.n_estimators,
            contamination=cfg.contamination,
            train_months=cfg.train_months,
            seed=cfg.seed,
        )
        if detector is None or row is None:
            continue
        detectors.append((persona, detector, row))
    walltime = time.perf_counter() - t0
    console.print(
        f"  trained {len(detectors)} detectors in {walltime:.1f}s"
    )
    if not detectors:
        msg = "No detectors trained — check input data."
        raise CashPulseError(msg)

    rows_all = [row for _, _, row in detectors]
    rows_with_dirty = [r for r in rows_all if r.dirty_days > 0]

    console.print("[bold]Step 4[/bold]: aggregating metrics...")
    metrics = aggregate_metrics(rows_all)
    console.print(
        f"  persona-precision={metrics['persona_precision']:.2f}  "
        f"persona-recall={metrics['persona_recall']:.2f}  "
        f"FP-rate(clean)={metrics['persona_fp_rate_clean']:.2%}"
    )
    console.print(
        f"  day anomaly-rate(dirty)={metrics['day_anomaly_rate_dirty']:.2%}  "
        f"day anomaly-rate(clean-fp)={metrics['day_anomaly_rate_clean_fp']:.2%}"
    )

    console.print(
        "[bold]Step 5[/bold]: picking representative detector..."
    )
    good = [
        (persona, det, row)
        for persona, det, row in detectors
        if row.dirty_alerts > 0 and row.fp_alerts <= int(row.fp_days * cfg.contamination * 2)
    ]
    candidates = good if good else detectors
    fp_rates = np.array(
        [
            (row.fp_alerts / row.fp_days) if row.fp_days else 0.0
            for _, _, row in candidates
        ]
    )
    median = float(np.median(fp_rates)) if fp_rates.size else 0.0
    idx = int(np.argmin(np.abs(fp_rates - median))) if fp_rates.size else 0
    rep_persona, rep_detector, rep_row = candidates[idx]
    console.print(
        f"  representative: {rep_persona.persona_id} "
        f"(dirty alerts={rep_row.dirty_alerts}/{rep_row.dirty_days}, "
        f"FP={rep_row.fp_alerts}/{rep_row.fp_days})"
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
            "n_cashflow_dirty_variants": len(dirty_index),
            "n_detectors_trained": len(detectors),
            "n_with_dirty_pair": len(rows_with_dirty),
        },
        "metrics": _json_safe(metrics),
        "representative": {
            "persona_id": rep_persona.persona_id,
            "persona_type": rep_persona.persona_type,
            "dirty_alerts": rep_row.dirty_alerts,
            "dirty_days": rep_row.dirty_days,
            "fp_alerts": rep_row.fp_alerts,
            "fp_days": rep_row.fp_days,
        },
        "per_persona": [asdict(r) for r in rows_all],
        "walltime_seconds": walltime,
    }
    (target_path / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return {
        "model_dir": str(target_path),
        "persona_precision": metrics["persona_precision"],
        "persona_recall": metrics["persona_recall"],
        "persona_fp_rate_clean": metrics["persona_fp_rate_clean"],
        "walltime_seconds": walltime,
    }


def _config_to_json(cfg: CashflowPipelineConfig) -> dict[str, Any]:
    return {
        "clean_dir": str(cfg.clean_dir),
        "dirty_dir": str(cfg.dirty_dir),
        "overdraft_dir": str(cfg.overdraft_dir),
        "output_dir": str(cfg.output_dir) if cfg.output_dir else None,
        "max_personas": cfg.max_personas,
        "n_estimators": cfg.n_estimators,
        "contamination": cfg.contamination,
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
        prog="python -m cashpulse.training.train_cashflow_anomaly",
        description="Train the cash-flow Isolation Forest.",
    )
    p.add_argument("--clean-dir", type=Path, default=Path("data/training/anomaly_clean"))
    p.add_argument("--dirty-dir", type=Path, default=Path("data/training/anomaly_dirty"))
    p.add_argument("--overdraft-dir", type=Path, default=Path("data/training/overdraft"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-personas", type=int, default=None)
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--contamination", type=float, default=0.02)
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
    cfg = CashflowPipelineConfig(
        clean_dir=args.clean_dir,
        dirty_dir=args.dirty_dir,
        overdraft_dir=args.overdraft_dir,
        output_dir=args.output,
        max_personas=args.max_personas,
        n_estimators=args.n_estimators,
        contamination=args.contamination,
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
    "CashflowEvalRow",
    "CashflowPipelineConfig",
    "aggregate_metrics",
    "fit_one_persona",
    "main",
    "run_pipeline",
]
