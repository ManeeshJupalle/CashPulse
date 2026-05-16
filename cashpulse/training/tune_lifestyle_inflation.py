"""Tune the lifestyle-inflation detector thresholds.

The detector in
:mod:`cashpulse.models.anomaly.lifestyle_inflation` measures the
**income elasticity of spending** per discretionary category and
fires when elasticity exceeds a threshold. Per Phase 6:

* Validate against the high-earner / lifestyle-inflator persona
  (type 2) which has injected income increases + disproportionate
  discretionary spend growth.
* Tune: elasticity threshold, minimum income change percentage,
  minimum baseline spend, window length.
* Confirm it correctly flags type 2 personas AND does NOT flag
  type 1 (stable salaried) personas.

Approach:

1. Build (clean, inflation) pairs from the ``high_earner`` persona
   type — these have injected inflation.
2. Also load ``salaried`` clean personas as the "should-NOT-fire"
   control group.
3. Grid-search elasticity thresholds, evaluate precision / recall.
4. Save tuned detector via :class:`ModelStore`.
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
from cashpulse.models.anomaly.lifestyle_inflation import LifestyleInflationDetector
from cashpulse.models.store import ModelStore
from cashpulse.training.persona_loader import LoadedPersona, load_personas

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Candidate thresholds
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Thresholds:
    elasticity_threshold: float
    min_income_change_pct: float
    min_baseline_spend: float
    window_days: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "elasticity_threshold": self.elasticity_threshold,
            "min_income_change_pct": self.min_income_change_pct,
            "min_baseline_spend": self.min_baseline_spend,
            "window_days": self.window_days,
        }


_GRID: tuple[_Thresholds, ...] = tuple(
    _Thresholds(et, ic, mb, wd)
    for et, ic, mb, wd in product(
        (1.0, 1.2, 1.5),
        (0.05, 0.10),
        (50.0, 100.0),
        (90, 180),
    )
)


# ----------------------------------------------------------------------------
# Per-persona detection
# ----------------------------------------------------------------------------


def _has_subcategory(persona: LoadedPersona) -> bool:
    cols = persona.transactions.columns
    return "subcategory" in cols or "ground_truth_subcategory" in cols


def _detect_inflation(
    persona: LoadedPersona, detector: LifestyleInflationDetector
) -> int:
    df = persona.transactions.copy()
    if "subcategory" not in df.columns and "ground_truth_subcategory" in df.columns:
        df["subcategory"] = df["ground_truth_subcategory"]
    if "category" not in df.columns:
        return 0
    try:
        alerts = detector.detect(df)
    except Exception as e:
        logger.warning(
            "LifestyleInflationDetector failed for %s: %s", persona.persona_id, e
        )
        return 0
    return len(alerts)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


@dataclass
class _Pair:
    """A persona pair: clean baseline + injected-inflation variant."""

    clean: LoadedPersona
    inflation: LoadedPersona


def _build_pairs(clean_dir: Path, dirty_dir: Path) -> list[_Pair]:
    clean_personas = load_personas(
        clean_dir, persona_types={"high_earner"}
    )
    inflation_personas = load_personas(
        dirty_dir, persona_types={"high_earner"}, anomaly_tags={"inflation"}
    )
    index = {p.persona_id: p for p in inflation_personas}
    pairs: list[_Pair] = []
    for c in clean_personas:
        infl_id = c.persona_id.replace("_clean", "_inflation")
        if infl_id in index:
            pairs.append(_Pair(clean=c, inflation=index[infl_id]))
    return pairs


def _evaluate_thresholds(
    pairs: Sequence[_Pair],
    controls: Sequence[LoadedPersona],
    thresholds: _Thresholds,
) -> dict[str, float]:
    detector = LifestyleInflationDetector(
        window_days=thresholds.window_days,
        elasticity_threshold=thresholds.elasticity_threshold,
        min_income_change_pct=thresholds.min_income_change_pct,
        min_baseline_spend=thresholds.min_baseline_spend,
    )
    tp = fp_pair = fn = tn_pair = 0
    fp_control = 0
    tn_control = 0
    for pair in pairs:
        infl_alerts = _detect_inflation(pair.inflation, detector)
        clean_alerts = _detect_inflation(pair.clean, detector)
        if infl_alerts > 0:
            tp += 1
        else:
            fn += 1
        if clean_alerts > 0:
            fp_pair += 1
        else:
            tn_pair += 1
    for control in controls:
        if _detect_inflation(control, detector) > 0:
            fp_control += 1
        else:
            tn_control += 1
    total_fp = fp_pair + fp_control
    total_neg = tn_pair + tn_control + total_fp
    precision = tp / (tp + total_fp) if (tp + total_fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall and not np.isnan(precision) and not np.isnan(recall)
        else float("nan")
    )
    fp_rate = total_fp / total_neg if total_neg else float("nan")
    return {
        "tp": float(tp),
        "fp_pair": float(fp_pair),
        "fp_control": float(fp_control),
        "fn": float(fn),
        "tn_pair": float(tn_pair),
        "tn_control": float(tn_control),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp_rate,
    }


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class InflationTunePipelineConfig:
    clean_dir: Path = field(
        default_factory=lambda: Path("data/training/anomaly_clean")
    )
    dirty_dir: Path = field(
        default_factory=lambda: Path("data/training/anomaly_dirty")
    )
    output_dir: Path | None = None
    seed: int = 42


def run_pipeline(cfg: InflationTunePipelineConfig) -> dict[str, Any]:
    if cfg.output_dir is None:
        cfg.output_dir = CashPulseConfig().data_dir / "models"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 6E: lifestyle-inflation threshold tuning[/bold cyan]"
    )
    console.print(f"clean_dir          {cfg.clean_dir}")
    console.print(f"dirty_dir          {cfg.dirty_dir}")
    console.print(f"output_dir         {cfg.output_dir}")

    console.print(
        "[bold]Step 1[/bold]: building (high_earner clean, inflation) pairs..."
    )
    pairs = _build_pairs(cfg.clean_dir, cfg.dirty_dir)
    console.print(f"  {len(pairs)} high_earner persona pairs")
    if not pairs:
        msg = "No high_earner persona pairs found."
        raise CashPulseError(msg)

    console.print("[bold]Step 2[/bold]: loading salaried controls (should NOT fire)...")
    controls = load_personas(
        cfg.clean_dir, persona_types={"salaried"}
    )
    console.print(f"  {len(controls)} salaried clean personas as control")

    console.print(
        f"[bold]Step 3[/bold]: grid search over {len(_GRID)} threshold combinations..."
    )
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for th in _GRID:
        metrics = _evaluate_thresholds(pairs, controls, th)
        rows.append({"thresholds": th.as_dict(), "metrics": metrics})
        console.print(
            f"  el>{th.elasticity_threshold:.1f}  "
            f"inc>{th.min_income_change_pct:.0%}  "
            f"base>${th.min_baseline_spend:.0f}  "
            f"win={th.window_days}d  "
            f"-> P={metrics['precision']:.2f}  R={metrics['recall']:.2f}  "
            f"F1={metrics['f1']:.2f}  "
            f"FP-ctrl={metrics['fp_control']:.0f}/{len(controls)}"
        )
    walltime = time.perf_counter() - t0
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            r["metrics"]["f1"]
            if not np.isnan(r["metrics"]["f1"])
            else -1.0,
            -r["metrics"]["false_positive_rate"]
            if not np.isnan(r["metrics"]["false_positive_rate"])
            else 0.0,
        ),
        reverse=True,
    )
    best = rows_sorted[0]
    console.print(
        f"  best: {best['thresholds']}  F1={best['metrics']['f1']:.2f}  "
        f"({walltime:.1f}s)"
    )

    console.print(
        f"[bold]Step 4[/bold]: saving tuned detector via ModelStore -> {cfg.output_dir}"
    )
    tuned = LifestyleInflationDetector(
        window_days=int(best["thresholds"]["window_days"]),
        elasticity_threshold=best["thresholds"]["elasticity_threshold"],
        min_income_change_pct=best["thresholds"]["min_income_change_pct"],
        min_baseline_spend=best["thresholds"]["min_baseline_spend"],
    )
    store = ModelStore(cfg.output_dir)
    target_path = store.save(tuned)
    metadata: dict[str, Any] = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": _config_to_json(cfg),
        "n_pairs": len(pairs),
        "n_controls": len(controls),
        "tuned_thresholds": best["thresholds"],
        "metrics_at_tuned": best["metrics"],
        "grid_search": rows,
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


def _config_to_json(cfg: InflationTunePipelineConfig) -> dict[str, Any]:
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
        prog="python -m cashpulse.training.tune_lifestyle_inflation",
        description="Tune lifestyle-inflation detector thresholds.",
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
    cfg = InflationTunePipelineConfig(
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
    "InflationTunePipelineConfig",
    "main",
    "run_pipeline",
]
