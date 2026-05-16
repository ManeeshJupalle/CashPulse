"""Phase 6 Step 7 — end-to-end integration test.

Generate 10 fresh, unseen personas (seeds picked so none collide with
the seeds used for training in :mod:`cashpulse.training.build_datasets`),
export each as a Chase-format CSV, and run the entire
``cashpulse analyze`` pipeline on every one against the pre-trained
models in ``~/.cashpulse/models/``. For each persona we compute:

* categorization accuracy vs ground truth (target > 85 %, uncategorized < 5 %)
* recurrence detection F1 vs ground truth recurring charges
* forecast envelope sanity (non-degenerate intervals)
* anomaly detector hits on dirty personas vs minimal false positives on
  clean
* vital signs sanity (all six metrics populated, no NaN / Inf)
* dashboard import sanity (Streamlit module loads without errors)

Aggregate everything into a single ``metric_summary.json`` artefact under
``test_integration/`` and print a summary table.

Run::

    python -m cashpulse.training.integration_test
    python -m cashpulse.training.integration_test --keep-tempdir  # debug
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import shutil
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
from cashpulse.output.runner import AnalyzeResult, run_analyze
from cashpulse.training.build_datasets import to_chase_csv
from cashpulse.training.persona_generator import PersonaData, PersonaGenerator

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Persona plan — picks seeds disjoint from the training set
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _IntegrationPersona:
    persona_id: str
    persona_type: str
    anomalies: tuple[str, ...]
    label: str  # "clean" or "dirty-<combo>"


_INTEGRATION_PLAN: tuple[_IntegrationPersona, ...] = (
    _IntegrationPersona("integration_salaried_clean", "salaried", (), "clean"),
    _IntegrationPersona("integration_freelancer_clean", "freelancer", (), "clean"),
    _IntegrationPersona("integration_couple_clean", "couple", (), "clean"),
    _IntegrationPersona("integration_student_clean", "student", (), "clean"),
    _IntegrationPersona("integration_retiree_clean", "retiree", (), "clean"),
    _IntegrationPersona(
        "integration_highearner_drift",
        "high_earner",
        ("drift",),
        "dirty-drift",
    ),
    _IntegrationPersona(
        "integration_subzombie_creep",
        "subscription_zombie",
        ("creep",),
        "dirty-creep",
    ),
    _IntegrationPersona(
        "integration_highearner_inflation",
        "high_earner",
        ("inflation",),
        "dirty-inflation",
    ),
    _IntegrationPersona(
        "integration_p2p_overdraft",
        "paycheck_to_paycheck",
        ("overdraft",),
        "dirty-overdraft",
    ),
    _IntegrationPersona(
        "integration_combined",
        "high_earner",
        ("drift", "creep", "inflation"),
        "dirty-combined",
    ),
)


def _integration_seed(persona_id: str) -> int:
    """Deterministic 32-bit seed disjoint from training set seeds.

    The training set uses ``hash("<dataset>|<type>|<idx>")`` — we prefix
    with ``integration|`` instead so no collision is possible.
    """
    blob = f"integration|{persona_id}".encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "big")


# ----------------------------------------------------------------------------
# Per-persona evaluation
# ----------------------------------------------------------------------------


@dataclass
class PersonaEvaluation:
    persona_id: str
    persona_type: str
    label: str
    n_transactions: int
    category_accuracy: float | None
    subcategory_accuracy: float | None
    uncategorized_pct: float | None
    recurrence_precision: float | None
    recurrence_recall: float | None
    recurrence_f1: float | None
    forecast_envelope_valid: bool
    forecast_envelope_widths: tuple[float, float, float] | None
    cashflow_alerts: int
    drift_alerts: int
    subscription_alerts: int
    lifestyle_alerts: int
    overdraft_probability: float | None
    overdraft_band: str | None
    vital_signs_complete: bool
    vital_signs_has_nan_inf: bool
    pipeline_seconds: float
    error: str | None = None


def _categorization_metrics(
    predicted: pd.DataFrame, persona: PersonaData
) -> tuple[float | None, float | None, float | None]:
    if predicted.empty:
        return None, None, None
    # PersonaData.ground_truth is row-aligned with .transactions; merge
    # them first to produce a single comparison frame.
    txns = persona.transactions.reset_index(drop=True).copy()
    gt = persona.ground_truth.reset_index(drop=True).copy()
    gt_frame = pd.concat([txns, gt], axis=1)
    gt_frame["date"] = pd.to_datetime(gt_frame["date"])
    gt_frame["amount"] = gt_frame["amount"].astype("float64").round(2)
    pred = predicted.copy()
    pred["date"] = pd.to_datetime(pred["date"])
    pred["amount"] = pred["amount"].astype("float64").round(2)
    # (date, description, amount) is unique per row in persona generator output.
    merged = pred.merge(
        gt_frame[
            ["date", "description", "amount", "ground_truth_category", "ground_truth_subcategory"]
        ],
        on=["date", "description", "amount"],
        how="left",
    )
    if merged.empty:
        return None, None, None
    uncategorized = float(
        (merged["category"].isna() | (merged["category"] == "Uncategorized")).sum()
        / len(merged)
        * 100.0
    )
    aligned = merged.dropna(subset=["category", "ground_truth_category"])
    if aligned.empty:
        return None, None, uncategorized
    cat_acc = float(
        (aligned["category"] == aligned["ground_truth_category"]).mean()
    )
    sub_acc = float(
        (aligned["subcategory"] == aligned["ground_truth_subcategory"]).mean()
    )
    return cat_acc, sub_acc, uncategorized


def _recurrence_metrics(
    categorized: pd.DataFrame, persona: PersonaData
) -> tuple[float | None, float | None, float | None]:
    """Compute recurrence F1 by running RecurrenceDetector on the categorized frame.

    The runtime ``PredictResult`` doesn't expose detected
    :class:`RecurringCharge` objects directly — recurrence is consumed
    by downstream detectors. For the integration test we re-run the
    detector against the categorised transactions and compare its
    merchant set to the ground-truth recurring streams.
    """
    from cashpulse.features.recurrence_detector import RecurrenceDetector

    gt_charges = persona.recurring_charges
    if not gt_charges:
        return None, None, None
    if categorized.empty:
        return 0.0, 0.0, 0.0
    df = categorized.copy()
    if "account_id" not in df.columns:
        df["account_id"] = "synthetic"
    try:
        detected = RecurrenceDetector().detect(df)
    except Exception:
        return None, None, None
    gt_merchants = {
        str(c.get("merchant", "")).upper().strip() for c in gt_charges
    }
    pred_merchants = {str(c.merchant).upper().strip() for c in detected}
    if not pred_merchants and not gt_merchants:
        return None, None, None
    tp = len(gt_merchants & pred_merchants)
    fp = len(pred_merchants - gt_merchants)
    fn = len(gt_merchants - pred_merchants)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return precision, recall, f1


def _forecast_sanity(
    result: AnalyzeResult,
) -> tuple[bool, tuple[float, float, float] | None]:
    forecast = result.predict_result.forecast
    if forecast is None or forecast.predictions.empty:
        return False, None
    preds = forecast.predictions
    widths = (preds["yhat_upper"] - preds["yhat_lower"]).astype("float64")
    if widths.le(0).all():
        return False, None
    # Non-degenerate means widths vary across the horizon — not all equal.
    distinct = widths.round(2).nunique()
    valid = distinct > 1 and widths.gt(0).any()
    return bool(valid), (float(widths.min()), float(widths.mean()), float(widths.max()))


def _vital_signs_health(result: AnalyzeResult) -> tuple[bool, bool]:
    vs = result.vital_signs
    fields_to_check: list[float | None] = [
        vs.burn_rate_monthly,
        vs.savings_rate,
        vs.subscription_burden_ratio,
        vs.subscription_load_monthly,
        vs.emergency_runway_days,
        vs.income_regularity_score,
    ]
    complete = all(v is not None for v in fields_to_check)
    has_bad = False
    for v in fields_to_check:
        if v is None:
            continue
        if math.isnan(float(v)) or math.isinf(float(v)):
            has_bad = True
            break
    return complete, has_bad


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class IntegrationPipelineConfig:
    output_dir: Path = field(
        default_factory=lambda: Path("test_integration")
    )
    months: int = 6
    keep_tempdir: bool = False
    skip_retrain: bool = True


def _run_one_persona(
    plan: _IntegrationPersona,
    persona_data: PersonaData,
    *,
    output_root: Path,
    skip_retrain: bool,
) -> tuple[PersonaEvaluation, AnalyzeResult | None]:
    """Export to CSV, run the pipeline, compute eval metrics."""
    persona_dir = output_root / plan.persona_id
    persona_dir.mkdir(parents=True, exist_ok=True)
    csv_path = persona_dir / "chase_checking.csv"
    to_chase_csv(persona_data, csv_path)

    # Save ground truth alongside for traceability.
    (persona_dir / "ground_truth.json").write_text(
        json.dumps(
            {
                "persona_id": plan.persona_id,
                "persona_type": plan.persona_type,
                "label": plan.label,
                "anomalies": list(plan.anomalies),
                "n_transactions": len(persona_data.transactions),
                "metadata": _json_safe(persona_data.metadata),
                "overdraft_events": [
                    d.isoformat()
                    for d in persona_data.overdraft_events
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Isolated SQLite DB; shared models from ~/.cashpulse/models/.
    shared_dir = Path.home() / ".cashpulse"
    cfg = CashPulseConfig(
        data_dir=shared_dir,
        database_path=persona_dir / "data.db",
    )
    cfg.ensure_data_dir()

    pipeline_seconds = float("nan")
    result: AnalyzeResult | None = None
    error: str | None = None
    try:
        t0 = time.perf_counter()
        result = run_analyze(
            config=cfg,
            input_path=csv_path,
            retrain=not skip_retrain,
            console=None,
        )
        pipeline_seconds = time.perf_counter() - t0
    except (CashPulseError, Exception) as e:
        error = f"{type(e).__name__}: {e}"
        logger.exception("Pipeline failed for %s", plan.persona_id)

    eval_row = _build_evaluation_row(
        plan=plan,
        persona_data=persona_data,
        result=result,
        cfg=cfg,
        pipeline_seconds=pipeline_seconds,
        error=error,
    )
    return eval_row, result


def _build_evaluation_row(
    *,
    plan: _IntegrationPersona,
    persona_data: PersonaData,
    result: AnalyzeResult | None,
    cfg: CashPulseConfig,
    pipeline_seconds: float,
    error: str | None,
) -> PersonaEvaluation:
    if result is None:
        return PersonaEvaluation(
            persona_id=plan.persona_id,
            persona_type=plan.persona_type,
            label=plan.label,
            n_transactions=len(persona_data.transactions),
            category_accuracy=None,
            subcategory_accuracy=None,
            uncategorized_pct=None,
            recurrence_precision=None,
            recurrence_recall=None,
            recurrence_f1=None,
            forecast_envelope_valid=False,
            forecast_envelope_widths=None,
            cashflow_alerts=0,
            drift_alerts=0,
            subscription_alerts=0,
            lifestyle_alerts=0,
            overdraft_probability=None,
            overdraft_band=None,
            vital_signs_complete=False,
            vital_signs_has_nan_inf=False,
            pipeline_seconds=pipeline_seconds,
            error=error,
        )

    # Re-fetch the categorised rows for the comparison.
    from cashpulse.categorize.store import CategorizationStore

    cat_store = CategorizationStore(cfg.database_path)  # type: ignore[arg-type]
    predicted = cat_store.fetch_categorized()
    cat_acc, sub_acc, uncategorized = _categorization_metrics(
        predicted, persona_data
    )
    rec_p, rec_r, rec_f1 = _recurrence_metrics(predicted, persona_data)
    forecast_valid, widths = _forecast_sanity(result)
    vs_complete, vs_bad = _vital_signs_health(result)
    overdraft = result.predict_result.overdraft

    return PersonaEvaluation(
        persona_id=plan.persona_id,
        persona_type=plan.persona_type,
        label=plan.label,
        n_transactions=len(persona_data.transactions),
        category_accuracy=cat_acc,
        subcategory_accuracy=sub_acc,
        uncategorized_pct=uncategorized,
        recurrence_precision=rec_p,
        recurrence_recall=rec_r,
        recurrence_f1=rec_f1,
        forecast_envelope_valid=forecast_valid,
        forecast_envelope_widths=widths,
        cashflow_alerts=len(result.predict_result.cashflow_anomalies),
        drift_alerts=len(result.predict_result.drift_alerts),
        subscription_alerts=len(result.predict_result.subscription_alerts),
        lifestyle_alerts=len(result.predict_result.lifestyle_alerts),
        overdraft_probability=(
            float(overdraft.probability) if overdraft is not None else None
        ),
        overdraft_band=overdraft.risk_band if overdraft is not None else None,
        vital_signs_complete=vs_complete,
        vital_signs_has_nan_inf=vs_bad,
        pipeline_seconds=pipeline_seconds,
        error=error,
    )


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------


def _summarise(rows: Sequence[PersonaEvaluation]) -> dict[str, Any]:
    def avg(values: Sequence[float | None]) -> float | None:
        clean = [v for v in values if v is not None and not math.isnan(v)]
        return float(np.mean(clean)) if clean else None

    cat_acc = avg([r.category_accuracy for r in rows])
    sub_acc = avg([r.subcategory_accuracy for r in rows])
    uncat = avg([r.uncategorized_pct for r in rows])
    rec_f1 = avg(
        [
            r.recurrence_f1
            for r in rows
            if r.recurrence_f1 is not None
        ]
    )
    forecast_pass = sum(1 for r in rows if r.forecast_envelope_valid)
    vs_pass = sum(1 for r in rows if r.vital_signs_complete and not r.vital_signs_has_nan_inf)

    # Anomaly accuracy: a dirty persona is a "hit" if at least one
    # detector fired the matching alert kind; a clean persona is "clean"
    # if no anomaly detector fires.
    dirty_hit: list[bool] = []
    clean_quiet: list[bool] = []
    for r in rows:
        any_alert = (
            r.drift_alerts > 0
            or r.subscription_alerts > 0
            or r.lifestyle_alerts > 0
            or r.cashflow_alerts > 0
        )
        if r.label == "clean":
            clean_quiet.append(not any_alert)
        else:
            dirty_hit.append(any_alert)
    detection_recall = (
        float(sum(dirty_hit) / len(dirty_hit)) if dirty_hit else None
    )
    fp_rate = (
        float(1.0 - sum(clean_quiet) / len(clean_quiet))
        if clean_quiet
        else None
    )

    targets = {
        "category_accuracy_target": 0.85,
        "uncategorized_target_pct": 5.0,
        "recurrence_f1_target": 0.90,
    }
    pass_fail = {
        "category_accuracy": (
            cat_acc is not None and cat_acc >= targets["category_accuracy_target"]
        ),
        "uncategorized": (
            uncat is not None and uncat <= targets["uncategorized_target_pct"]
        ),
        "recurrence_f1": (
            rec_f1 is not None and rec_f1 >= targets["recurrence_f1_target"]
        ),
        "forecast_envelope_all_valid": forecast_pass == len(rows),
        "vital_signs_all_complete": vs_pass == len(rows),
    }

    return {
        "n_personas": len(rows),
        "averages": {
            "category_accuracy": cat_acc,
            "subcategory_accuracy": sub_acc,
            "uncategorized_pct": uncat,
            "recurrence_f1": rec_f1,
        },
        "forecast_valid_count": forecast_pass,
        "vital_signs_clean_count": vs_pass,
        "anomaly_detection": {
            "dirty_hit_rate": detection_recall,
            "clean_false_positive_rate": fp_rate,
        },
        "targets": targets,
        "targets_met": pass_fail,
    }


# ----------------------------------------------------------------------------
# Dashboard import check
# ----------------------------------------------------------------------------


def _check_dashboard_import() -> tuple[bool, str | None]:
    try:
        importlib.import_module("cashpulse.dashboard.app")
        importlib.import_module("cashpulse.dashboard.state")
        importlib.import_module("cashpulse.dashboard.components")
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    return True, None


# ----------------------------------------------------------------------------
# Top-level pipeline
# ----------------------------------------------------------------------------


def run_integration_test(
    cfg: IntegrationPipelineConfig,
) -> dict[str, Any]:
    output_root = cfg.output_dir
    if output_root.exists() and not cfg.keep_tempdir:
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 7: end-to-end integration test[/bold cyan]"
    )
    console.print(f"output_root        {output_root}")
    console.print(f"personas planned   {len(_INTEGRATION_PLAN)}")
    console.print(f"months per persona {cfg.months}")
    console.print(f"skip_retrain       {cfg.skip_retrain}")

    console.print("[bold]Step 1[/bold]: generating 10 fresh personas...")
    generator = PersonaGenerator()
    persona_datas: list[tuple[_IntegrationPersona, PersonaData]] = []
    for plan in _INTEGRATION_PLAN:
        seed = _integration_seed(plan.persona_id)
        data = generator.generate(
            persona_type=plan.persona_type,
            months=cfg.months,
            anomalies=list(plan.anomalies) if plan.anomalies else None,
            seed=seed,
        )
        persona_datas.append((plan, data))
        console.print(
            f"  {plan.persona_id:38s}  type={plan.persona_type:24s}  "
            f"label={plan.label:18s}  n_txn={len(data.transactions)}"
        )

    console.print(
        "[bold]Step 2[/bold]: exporting to Chase CSV + running pipeline per persona..."
    )
    eval_rows: list[PersonaEvaluation] = []
    t_start = time.perf_counter()
    for plan, data in persona_datas:
        console.print(f"  -> {plan.persona_id}")
        row, _ = _run_one_persona(
            plan,
            data,
            output_root=output_root,
            skip_retrain=cfg.skip_retrain,
        )
        eval_rows.append(row)
        if row.error:
            console.print(f"     [red]error:[/red] {row.error}")
        else:
            console.print(
                f"     cat-acc={(row.category_accuracy or 0):.2%}  "
                f"sub-acc={(row.subcategory_accuracy or 0):.2%}  "
                f"uncat={(row.uncategorized_pct or 0):.1f}%  "
                f"rec-F1={(row.recurrence_f1 or 0):.2f}  "
                f"forecast={'OK' if row.forecast_envelope_valid else 'BAD'}  "
                f"vs={'OK' if row.vital_signs_complete else 'PARTIAL'}  "
                f"alerts={row.drift_alerts + row.subscription_alerts + row.lifestyle_alerts + row.cashflow_alerts}  "
                f"({row.pipeline_seconds:.1f}s)"
            )
    total_seconds = time.perf_counter() - t_start

    console.print("[bold]Step 3[/bold]: aggregating metrics...")
    summary = _summarise(eval_rows)
    console.print(
        f"  cat-acc avg={summary['averages']['category_accuracy']:.2%}  "
        f"sub-acc avg={summary['averages']['subcategory_accuracy']:.2%}  "
        f"uncat avg={summary['averages']['uncategorized_pct']:.1f}%"
    )
    rec_f1 = summary['averages']['recurrence_f1']
    rec_f1_str = f"{rec_f1:.2f}" if rec_f1 is not None else "n/a"
    console.print(
        f"  rec-F1 avg={rec_f1_str}  "
        f"forecast-valid={summary['forecast_valid_count']}/{len(eval_rows)}  "
        f"vital-signs-clean={summary['vital_signs_clean_count']}/{len(eval_rows)}"
    )
    anomaly = summary["anomaly_detection"]
    hit_str = (
        f"{anomaly['dirty_hit_rate']:.0%}"
        if anomaly["dirty_hit_rate"] is not None
        else "n/a"
    )
    fp_str = (
        f"{anomaly['clean_false_positive_rate']:.0%}"
        if anomaly["clean_false_positive_rate"] is not None
        else "n/a"
    )
    console.print(
        f"  dirty-hit-rate={hit_str}  "
        f"clean-FP-rate={fp_str}"
    )
    console.print("  target gates:")
    for name, met in summary["targets_met"].items():
        mark = "[green]PASS[/green]" if met else "[yellow]MISS[/yellow]"
        console.print(f"    {name:32s} {mark}")

    console.print("[bold]Step 4[/bold]: dashboard import sanity check...")
    dash_ok, dash_err = _check_dashboard_import()
    if dash_ok:
        console.print("  [green]OK[/green] - dashboard modules import cleanly")
    else:
        console.print(f"  [yellow]MISS[/yellow] - {dash_err}")

    artefact = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": asdict(cfg) | {"output_dir": str(cfg.output_dir)},
        "total_seconds": total_seconds,
        "per_persona": [asdict(r) for r in eval_rows],
        "summary": summary,
        "dashboard_imports_ok": dash_ok,
        "dashboard_error": dash_err,
    }
    artefact_path = output_root / "metric_summary.json"
    artefact_path.write_text(
        json.dumps(_json_safe(artefact), indent=2), encoding="utf-8"
    )
    console.print(f"[green]Done.[/green] Summary -> {artefact_path}")
    return artefact


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m cashpulse.training.integration_test",
        description="End-to-end integration test against pre-trained models.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("test_integration"),
        help="Where to write CSVs, isolated DBs, and the metric summary.",
    )
    p.add_argument("--months", type=int, default=6)
    p.add_argument(
        "--keep-tempdir",
        action="store_true",
        help="Keep CSVs / DBs in --output-dir instead of clearing first.",
    )
    p.add_argument(
        "--retrain",
        action="store_true",
        help="Force a fresh training pass per persona (slow).",
    )
    p.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = IntegrationPipelineConfig(
        output_dir=args.output_dir,
        months=args.months,
        keep_tempdir=args.keep_tempdir,
        skip_retrain=not args.retrain,
    )
    try:
        run_integration_test(cfg)
    except CashPulseError as e:
        console.print(f"[bold red]Integration test failed:[/bold red] {e}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "IntegrationPipelineConfig",
    "PersonaEvaluation",
    "main",
    "run_integration_test",
]
