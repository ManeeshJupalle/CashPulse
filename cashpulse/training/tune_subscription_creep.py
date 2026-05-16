"""Tune the subscription-creep detector thresholds.

The detector in
:mod:`cashpulse.models.anomaly.subscription_creep` is rule-based — no
ML training, just threshold tuning. Per the Phase 6 architecture:

* Validate the four alert kinds (price increase, cumulative creep,
  new subscription, zombie) against the subscription-zombie persona
  (type 5) with injected creep.
* Tune: minimum price change to flag, minimum recurrence confidence,
  occurrences before flagging new recurring charges, zombie usage
  window.
* Output: validated thresholds + precision/recall on labeled
  synthetic data.

Approach:

1. Load every ``subscription_zombie`` persona's creep variant from
   ``data/training/anomaly_dirty/`` (positives) plus their matching
   clean variant from ``data/training/anomaly_clean/`` (negatives).
2. For each persona variant, run
   :class:`~cashpulse.features.recurrence_detector.RecurrenceDetector`
   to mine recurring charges, then evaluate the detector against
   them at every candidate threshold combination.
3. Pick the combination that maximises F1 across the persona pairs.
4. Save the tuned detector via :class:`ModelStore`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.recurrence_detector import RecurrenceDetector
from cashpulse.models.anomaly.subscription_creep import (
    SubscriptionAlertKind,
    SubscriptionCreepDetector,
)
from cashpulse.models.store import ModelStore
from cashpulse.training.persona_loader import LoadedPersona, load_personas

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Candidate thresholds
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Thresholds:
    price_change_threshold: float
    cumulative_alert_threshold: float
    new_subscription_lookback_days: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "price_change_threshold": self.price_change_threshold,
            "cumulative_alert_threshold": self.cumulative_alert_threshold,
            "new_subscription_lookback_days": self.new_subscription_lookback_days,
        }


_GRID: tuple[_Thresholds, ...] = tuple(
    _Thresholds(pc, ca, nl)
    for pc, ca, nl in product(
        (0.50, 1.00, 2.00),
        (5.00, 10.00, 20.00),
        (45, 60, 90),
    )
)


# ----------------------------------------------------------------------------
# Per-persona detection
# ----------------------------------------------------------------------------


def _detect_subscription(
    persona: LoadedPersona,
    detector: SubscriptionCreepDetector,
    recurrence_detector: RecurrenceDetector,
) -> int:
    """Return the number of alerts raised across all four kinds."""
    df = persona.transactions.copy()
    if "account_id" not in df.columns:
        df["account_id"] = persona.persona_id
    if "subcategory" not in df.columns and "ground_truth_subcategory" in df.columns:
        df["subcategory"] = df["ground_truth_subcategory"]
    if "description" not in df.columns:
        df["description"] = ""
    try:
        recurring = recurrence_detector.detect(df)
    except Exception as e:
        logger.warning("RecurrenceDetector failed for %s: %s", persona.persona_id, e)
        return 0
    alerts = detector.detect(recurring, transactions=df)
    return len(alerts)


def _kind_breakdown(
    persona: LoadedPersona,
    detector: SubscriptionCreepDetector,
    recurrence_detector: RecurrenceDetector,
) -> dict[str, int]:
    df = persona.transactions.copy()
    if "account_id" not in df.columns:
        df["account_id"] = persona.persona_id
    if "subcategory" not in df.columns and "ground_truth_subcategory" in df.columns:
        df["subcategory"] = df["ground_truth_subcategory"]
    if "description" not in df.columns:
        df["description"] = ""
    try:
        recurring = recurrence_detector.detect(df)
    except Exception:
        return {k.value: 0 for k in SubscriptionAlertKind}
    alerts = detector.detect(recurring, transactions=df)
    counts: dict[str, int] = {k.value: 0 for k in SubscriptionAlertKind}
    for a in alerts:
        counts[a.kind.value] += 1
    return counts


# ----------------------------------------------------------------------------
# Persona-pair evaluation
# ----------------------------------------------------------------------------


@dataclass
class _Pair:
    clean: LoadedPersona
    creep: LoadedPersona


def _build_pairs(
    clean_dir: Path, dirty_dir: Path
) -> list[_Pair]:
    """Pair each ``<persona>_clean`` with its ``<persona>_creep`` variant."""
    clean_personas = load_personas(
        clean_dir, persona_types={"subscription_zombie"}
    )
    creep_personas = load_personas(
        dirty_dir, persona_types={"subscription_zombie"}, anomaly_tags={"creep"}
    )
    creep_index = {p.persona_id: p for p in creep_personas}
    pairs: list[_Pair] = []
    for c in clean_personas:
        creep_id = c.persona_id.replace("_clean", "_creep")
        if creep_id in creep_index:
            pairs.append(_Pair(clean=c, creep=creep_index[creep_id]))
    return pairs


def _evaluate_thresholds(
    pairs: Sequence[_Pair],
    thresholds: _Thresholds,
    recurrence_detector: RecurrenceDetector,
) -> dict[str, float]:
    detector = SubscriptionCreepDetector(
        price_change_threshold=thresholds.price_change_threshold,
        cumulative_alert_threshold=thresholds.cumulative_alert_threshold,
        new_subscription_lookback_days=thresholds.new_subscription_lookback_days,
    )
    tp = fp = fn = tn = 0
    for pair in pairs:
        creep_alerts = _detect_subscription(
            pair.creep, detector, recurrence_detector
        )
        clean_alerts = _detect_subscription(
            pair.clean, detector, recurrence_detector
        )
        if creep_alerts > 0:
            tp += 1
        else:
            fn += 1
        if clean_alerts > 0:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall and not np.isnan(precision) and not np.isnan(recall)
        else float("nan")
    )
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class CreepTunePipelineConfig:
    clean_dir: Path = field(
        default_factory=lambda: Path("data/training/anomaly_clean")
    )
    dirty_dir: Path = field(
        default_factory=lambda: Path("data/training/anomaly_dirty")
    )
    output_dir: Path | None = None
    seed: int = 42


def run_pipeline(cfg: CreepTunePipelineConfig) -> dict[str, Any]:
    if cfg.output_dir is None:
        cfg.output_dir = CashPulseConfig().data_dir / "models"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 6D: subscription-creep threshold tuning[/bold cyan]"
    )
    console.print(f"clean_dir          {cfg.clean_dir}")
    console.print(f"dirty_dir          {cfg.dirty_dir}")
    console.print(f"output_dir         {cfg.output_dir}")

    console.print(
        "[bold]Step 1[/bold]: building (clean, creep) persona pairs..."
    )
    pairs = _build_pairs(cfg.clean_dir, cfg.dirty_dir)
    console.print(
        f"  {len(pairs)} subscription_zombie persona pairs"
    )
    if not pairs:
        msg = "No subscription_zombie persona pairs found."
        raise CashPulseError(msg)

    recurrence = RecurrenceDetector()

    console.print(
        f"[bold]Step 2[/bold]: grid search over {len(_GRID)} threshold combinations..."
    )
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for th in _GRID:
        metrics = _evaluate_thresholds(pairs, th, recurrence)
        rows.append({"thresholds": th.as_dict(), "metrics": metrics})
        console.print(
            f"  price>${th.price_change_threshold:.2f}  "
            f"cum>${th.cumulative_alert_threshold:.2f}  "
            f"new<={th.new_subscription_lookback_days}d  "
            f"-> P={metrics['precision']:.2f}  R={metrics['recall']:.2f}  "
            f"F1={metrics['f1']:.2f}"
        )
    walltime = time.perf_counter() - t0
    # Pick by F1, tiebreak by recall.
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            r["metrics"]["f1"]
            if not np.isnan(r["metrics"]["f1"])
            else -1.0,
            r["metrics"]["recall"]
            if not np.isnan(r["metrics"]["recall"])
            else -1.0,
        ),
        reverse=True,
    )
    best = rows_sorted[0]
    console.print(
        f"  best: {best['thresholds']}  F1={best['metrics']['f1']:.2f}  "
        f"({walltime:.1f}s)"
    )

    console.print(
        "[bold]Step 3[/bold]: per-kind breakdown with tuned thresholds..."
    )
    tuned = SubscriptionCreepDetector(
        price_change_threshold=best["thresholds"]["price_change_threshold"],
        cumulative_alert_threshold=best["thresholds"]["cumulative_alert_threshold"],
        new_subscription_lookback_days=int(
            best["thresholds"]["new_subscription_lookback_days"]
        ),
    )
    kind_creep: dict[str, int] = {k.value: 0 for k in SubscriptionAlertKind}
    kind_clean: dict[str, int] = {k.value: 0 for k in SubscriptionAlertKind}
    for pair in pairs:
        for k, v in _kind_breakdown(pair.creep, tuned, recurrence).items():
            kind_creep[k] += v
        for k, v in _kind_breakdown(pair.clean, tuned, recurrence).items():
            kind_clean[k] += v
    for kind in SubscriptionAlertKind:
        console.print(
            f"  {kind.value:24s}  creep={kind_creep[kind.value]:4d}  "
            f"clean={kind_clean[kind.value]:4d}"
        )

    console.print(
        f"[bold]Step 4[/bold]: saving tuned detector via ModelStore -> {cfg.output_dir}"
    )
    store = ModelStore(cfg.output_dir)
    target_path = store.save(tuned)
    metadata: dict[str, Any] = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": _config_to_json(cfg),
        "n_pairs": len(pairs),
        "tuned_thresholds": best["thresholds"],
        "metrics_at_tuned": best["metrics"],
        "grid_search": rows,
        "alert_kind_breakdown_creep": kind_creep,
        "alert_kind_breakdown_clean": kind_clean,
        "walltime_seconds": walltime,
    }
    (target_path / "training_metadata.json").write_text(
        json.dumps(_json_safe(metadata), indent=2), encoding="utf-8"
    )

    return {
        "model_dir": str(target_path),
        "tuned_thresholds": best["thresholds"],
        "metrics": best["metrics"],
    }


def _config_to_json(cfg: CreepTunePipelineConfig) -> dict[str, Any]:
    return {
        "clean_dir": str(cfg.clean_dir),
        "dirty_dir": str(cfg.dirty_dir),
        "output_dir": str(cfg.output_dir) if cfg.output_dir else None,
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
        prog="python -m cashpulse.training.tune_subscription_creep",
        description="Tune subscription-creep detector thresholds.",
    )
    p.add_argument("--clean-dir", type=Path, default=Path("data/training/anomaly_clean"))
    p.add_argument("--dirty-dir", type=Path, default=Path("data/training/anomaly_dirty"))
    p.add_argument("--output", type=Path, default=None)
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
    cfg = CreepTunePipelineConfig(
        clean_dir=args.clean_dir,
        dirty_dir=args.dirty_dir,
        output_dir=args.output,
        seed=args.seed,
    )
    try:
        result = run_pipeline(cfg)
    except CashPulseError as e:
        console.print(f"[bold red]Tuning failed:[/bold red] {e}")
        return 1
    console.print(f"[green]Done.[/green] Detector: {result['model_dir']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "CreepTunePipelineConfig",
    "main",
    "run_pipeline",
]
