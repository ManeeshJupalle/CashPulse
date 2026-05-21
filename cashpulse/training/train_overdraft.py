"""Train the overdraft-risk XGBoost predictor with SHAP explanations.

The detector in :mod:`cashpulse.models.anomaly.overdraft_risk` is a
binary classifier over per-day snapshots: features (current balance,
days to next payday, upcoming recurring totals, rolling-spend
features, day-of-month) ⇒ ``P(min balance < threshold)`` within the
next ``horizon_days``.

This script:

1. Loads the overdraft persona set (50 freelancer + 50
   paycheck_to_paycheck personas; half with engineered overdraft
   events, half clean).
2. For each persona, runs the production
   :class:`~cashpulse.features.payday_detector.PaydayDetector` and
   :class:`~cashpulse.features.recurrence_detector.RecurrenceDetector`
   so the model's feature-builder gets real payday / recurring
   contexts — no shortcut.
3. Builds the persona-level (X, y) matrices via
   ``OverdraftRiskPredictor.build_features`` and concatenates across
   personas to form one population-level training matrix.
4. Splits **by persona** (not by row) for train / val / test.
5. Grid-searches hyperparameters on the val split.
6. Refits the winner on train + val, computes AUC-ROC / PR / SHAP top
   features on the test split.
7. Persists via :class:`ModelStore`.

Run::

    python -m cashpulse.training.train_overdraft
    python -m cashpulse.training.train_overdraft --quick    # smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from rich.console import Console
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from xgboost import XGBClassifier

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.features.payday_detector import PaydayDetector
from cashpulse.features.recurrence_detector import RecurrenceDetector
from cashpulse.models.anomaly.overdraft_risk import (
    OVERDRAFT_FEATURE_COLUMNS,
    OverdraftRiskPredictor,
)
from cashpulse.models.store import ModelStore
from cashpulse.training.persona_loader import LoadedPersona, load_personas

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Hyperparameter grid
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _OverdraftHyperparams:
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
        }


_FULL_GRID: tuple[_OverdraftHyperparams, ...] = tuple(
    _OverdraftHyperparams(n, d, lr, ss, cs)
    for n, d, lr, ss, cs in product(
        (200, 500),
        (4, 6, 8),
        (0.05, 0.1),
        (0.8,),
        (0.8,),
    )
)


_QUICK_GRID: tuple[_OverdraftHyperparams, ...] = (
    _OverdraftHyperparams(200, 4, 0.1, 0.8, 0.8),
    _OverdraftHyperparams(500, 6, 0.05, 0.8, 0.8),
)


# ----------------------------------------------------------------------------
# Feature building
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class _PersonaFeatures:
    """Result of running ``build_features`` on one persona."""

    persona_id: str
    persona_type: str
    features: pd.DataFrame  # X + 'y' column

    @property
    def n_rows(self) -> int:
        return len(self.features)

    @property
    def n_positives(self) -> int:
        return int(self.features["y"].sum())


def _read_overdraft_events(persona_id: str, source_dir: Path) -> list[pd.Timestamp]:
    """Read engineered overdraft event dates from the persona's sidecar JSON."""
    meta_path = source_dir / f"{persona_id}.meta.json"
    if not meta_path.exists():
        return []
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    events = payload.get("overdraft_events", []) or []
    return [pd.Timestamp(d) for d in events]


def _relabel_from_events(
    features: pd.DataFrame,
    event_dates: Sequence[pd.Timestamp],
    *,
    horizon_days: int,
) -> pd.DataFrame:
    """Override the ``y`` column using engineered overdraft event dates.

    The persona generator records overdraft events in its sidecar but
    its balance series doesn't always dip below zero (the architecture
    spec assumes it does). We use the recorded events as the
    authoritative labels: a row is positive if any event lands in the
    next ``horizon_days`` after that row's date.
    """
    if not event_dates:
        features = features.copy()
        features["y"] = 0
        return features
    event_set = sorted(event_dates)
    out = features.copy()
    labels = np.zeros(len(out), dtype=np.int64)
    for i, ts in enumerate(out.index):
        window_end = ts + pd.Timedelta(days=horizon_days)
        if any(ts < d <= window_end for d in event_set):
            labels[i] = 1
    out["y"] = labels
    return out


def build_persona_features(
    persona: LoadedPersona,
    *,
    horizon_days: int,
    overdraft_threshold: float,
    payday_detector: PaydayDetector,
    recurrence_detector: RecurrenceDetector,
    source_dir: Path,
) -> _PersonaFeatures | None:
    """Run payday + recurrence detection then call the model's feature builder."""
    df = persona.transactions.copy()
    # Bridge to the runtime schema the detectors expect.
    if "account_id" not in df.columns:
        df["account_id"] = persona.persona_id
    if "description" not in df.columns:
        df["description"] = ""
    if "subcategory" not in df.columns and "ground_truth_subcategory" in df.columns:
        df["subcategory"] = df["ground_truth_subcategory"]
    try:
        paydays = payday_detector.detect(df)
        recurring = recurrence_detector.detect(df)
    except Exception as e:
        logger.warning("Detector pipeline failed for %s: %s", persona.persona_id, e)
        return None
    # Use a fresh predictor instance just for feature construction;
    # we don't fit it yet.
    feature_builder = OverdraftRiskPredictor(
        horizon_days=horizon_days,
        overdraft_threshold=overdraft_threshold,
    )
    try:
        features = feature_builder.build_features(
            df,
            payday_patterns=paydays,
            recurring_charges=recurring,
        )
    except Exception as e:
        logger.warning("build_features failed for %s: %s", persona.persona_id, e)
        return None
    if features.empty:
        return None
    # Override the threshold-based label with engineered events from
    # the persona sidecar — the generator records overdraft events
    # without always dipping the balance below zero.
    events = _read_overdraft_events(persona.persona_id, source_dir)
    features = _relabel_from_events(
        features, events, horizon_days=horizon_days
    )
    return _PersonaFeatures(
        persona_id=persona.persona_id,
        persona_type=persona.persona_type,
        features=features,
    )


# ----------------------------------------------------------------------------
# Split + train helpers
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class _Splits:
    train: list[_PersonaFeatures]
    val: list[_PersonaFeatures]
    test: list[_PersonaFeatures]


def split_by_persona(
    personas: Sequence[_PersonaFeatures],
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> _Splits:
    """Stratify by persona type so each split sees both freelancer + p2p."""
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[_PersonaFeatures]] = {}
    for p in personas:
        by_type.setdefault(p.persona_type, []).append(p)
    train: list[_PersonaFeatures] = []
    val: list[_PersonaFeatures] = []
    test: list[_PersonaFeatures] = []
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


def _stack(personas: Sequence[_PersonaFeatures]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate (X, y) across personas."""
    if not personas:
        return np.zeros((0, len(OVERDRAFT_FEATURE_COLUMNS))), np.zeros(0)
    xs = []
    ys = []
    for p in personas:
        xs.append(p.features[list(OVERDRAFT_FEATURE_COLUMNS)].to_numpy())
        ys.append(p.features["y"].to_numpy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _train_xgb(
    x: np.ndarray,
    y: np.ndarray,
    hp: _OverdraftHyperparams,
    *,
    seed: int = 42,
) -> XGBClassifier | None:
    pos = float(y.sum())
    neg = float(len(y) - pos)
    if pos == 0 or neg == 0:
        return None
    scale_pos_weight = neg / pos
    model = XGBClassifier(
        n_estimators=hp.n_estimators,
        max_depth=hp.max_depth,
        learning_rate=hp.learning_rate,
        subsample=hp.subsample,
        colsample_bytree=hp.colsample_bytree,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        verbosity=0,
    )
    model.fit(x, y)
    return model


def _score(model: XGBClassifier, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """AUC-ROC, average precision, precision @ 80% recall."""
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return {"auc_roc": float("nan"), "avg_precision": float("nan"),
                "precision_at_80_recall": float("nan")}
    proba = model.predict_proba(x)[:, 1]
    auc = float(roc_auc_score(y, proba))
    ap = float(average_precision_score(y, proba))
    precisions, recalls, _ = precision_recall_curve(y, proba)
    # Find precision at the lowest threshold where recall >= 0.80.
    mask = recalls >= 0.80
    p80 = float(precisions[mask].max()) if mask.any() else float("nan")
    return {"auc_roc": auc, "avg_precision": ap, "precision_at_80_recall": p80}


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class OverdraftPipelineConfig:
    overdraft_dir: Path = field(
        default_factory=lambda: Path("data/training/overdraft")
    )
    output_dir: Path | None = None
    max_personas: int | None = None
    horizon_days: int = 14
    overdraft_threshold: float = 0.0
    seed: int = 42
    quick: bool = False


def run_pipeline(cfg: OverdraftPipelineConfig) -> dict[str, Any]:
    if cfg.output_dir is None:
        cfg.output_dir = CashPulseConfig().data_dir / "models"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        "[bold cyan]Phase 6 Step 6C: overdraft-risk XGBoost training[/bold cyan]"
    )
    console.print(f"overdraft_dir      {cfg.overdraft_dir}")
    console.print(f"output_dir         {cfg.output_dir}")
    console.print(
        f"horizon={cfg.horizon_days}d  threshold=${cfg.overdraft_threshold:.0f}"
    )

    console.print("[bold]Step 1[/bold]: loading overdraft personas...")
    personas = load_personas(cfg.overdraft_dir, max_personas=cfg.max_personas)
    console.print(f"  loaded {len(personas)} personas")
    if not personas:
        msg = f"No personas in {cfg.overdraft_dir}"
        raise CashPulseError(msg)

    console.print(
        "[bold]Step 2[/bold]: building per-persona feature matrices "
        "(real payday + recurrence detectors)..."
    )
    payday = PaydayDetector()
    recurrence = RecurrenceDetector()
    feature_rows: list[_PersonaFeatures] = []
    t0 = time.perf_counter()
    for persona in personas:
        f = build_persona_features(
            persona,
            horizon_days=cfg.horizon_days,
            overdraft_threshold=cfg.overdraft_threshold,
            payday_detector=payday,
            recurrence_detector=recurrence,
            source_dir=cfg.overdraft_dir,
        )
        if f is not None:
            feature_rows.append(f)
    feature_seconds = time.perf_counter() - t0
    pos_total = sum(f.n_positives for f in feature_rows)
    row_total = sum(f.n_rows for f in feature_rows)
    pos_rate = pos_total / row_total if row_total else 0.0
    console.print(
        f"  {len(feature_rows)} personas, {row_total:,} rows, "
        f"{pos_total:,} positives ({pos_rate:.1%}) "
        f"({feature_seconds:.1f}s)"
    )
    if pos_total == 0:
        msg = "No overdraft positives in training set."
        raise CashPulseError(msg)

    console.print("[bold]Step 3[/bold]: splitting by persona (stratified)...")
    splits = split_by_persona(feature_rows, seed=cfg.seed)
    console.print(
        f"  train={len(splits.train)}  val={len(splits.val)}  test={len(splits.test)}"
    )
    x_train, y_train = _stack(splits.train)
    x_val, y_val = _stack(splits.val)
    x_test, y_test = _stack(splits.test)
    console.print(
        f"  rows  train={len(y_train)}({int(y_train.sum())}+)  "
        f"val={len(y_val)}({int(y_val.sum())}+)  "
        f"test={len(y_test)}({int(y_test.sum())}+)"
    )

    console.print("[bold]Step 4[/bold]: hyperparameter grid search on val...")
    grid: Iterable[_OverdraftHyperparams] = _QUICK_GRID if cfg.quick else _FULL_GRID
    grid_rows: list[dict[str, Any]] = []
    best_score = -np.inf
    best_hp: _OverdraftHyperparams | None = None
    best_model: XGBClassifier | None = None
    for hp in grid:
        model = _train_xgb(x_train, y_train, hp, seed=cfg.seed)
        if model is None:
            continue
        val_scores = _score(model, x_val, y_val)
        grid_rows.append({"hp": hp.as_dict(), "val": val_scores})
        console.print(
            f"  hp(n={hp.n_estimators}, d={hp.max_depth}, lr={hp.learning_rate}) "
            f"-> AUC={val_scores['auc_roc']:.3f}  AP={val_scores['avg_precision']:.3f}  "
            f"P@R80={val_scores['precision_at_80_recall']:.3f}"
        )
        if val_scores["auc_roc"] > best_score:
            best_score = val_scores["auc_roc"]
            best_hp = hp
            best_model = model
    if best_hp is None or best_model is None:
        msg = "Grid search produced no usable model."
        raise CashPulseError(msg)
    console.print(
        f"  best HP: n={best_hp.n_estimators} d={best_hp.max_depth} "
        f"lr={best_hp.learning_rate}  AUC={best_score:.3f}"
    )

    console.print("[bold]Step 5[/bold]: refitting on train+val, evaluating on test...")
    x_trainval = np.concatenate([x_train, x_val], axis=0)
    y_trainval = np.concatenate([y_train, y_val], axis=0)
    final_xgb = _train_xgb(x_trainval, y_trainval, best_hp, seed=cfg.seed)
    if final_xgb is None:
        msg = "Final fit failed."
        raise CashPulseError(msg)
    test_scores = _score(final_xgb, x_test, y_test)
    console.print(
        f"  test AUC={test_scores['auc_roc']:.3f}  "
        f"AP={test_scores['avg_precision']:.3f}  "
        f"P@R80={test_scores['precision_at_80_recall']:.3f}"
    )

    console.print(
        "[bold]Step 6[/bold]: computing SHAP top features on test set..."
    )
    explainer = shap.TreeExplainer(final_xgb)
    sample_idx = np.random.default_rng(cfg.seed).choice(
        len(x_test), size=min(200, len(x_test)), replace=False
    )
    shap_values = explainer.shap_values(x_test[sample_idx])
    mean_abs = np.abs(np.asarray(shap_values)).mean(axis=0)
    feature_importance = sorted(
        zip(OVERDRAFT_FEATURE_COLUMNS, mean_abs.tolist(), strict=False),
        key=lambda kv: kv[1],
        reverse=True,
    )
    for col, imp in feature_importance[:5]:
        console.print(f"  {col:32s}  mean|SHAP|={imp:.4f}")
    top_two = {col for col, _ in feature_importance[:2]}
    expected_dominant = {"balance", "days_to_next_payday"}
    overlap = top_two & expected_dominant
    if overlap:
        console.print(
            f"  [green]SHAP sanity check passed[/green]: "
            f"{sorted(overlap)} in top-2 (expected dominant features)."
        )
    else:
        console.print(
            f"  [yellow]SHAP warning[/yellow]: top-2 = {sorted(top_two)} — "
            "expected at least one of {balance, days_to_next_payday}."
        )

    console.print(
        "[bold]Step 7[/bold]: wrapping in OverdraftRiskPredictor + saving..."
    )
    predictor = OverdraftRiskPredictor(
        horizon_days=cfg.horizon_days,
        overdraft_threshold=cfg.overdraft_threshold,
        n_estimators=best_hp.n_estimators,
        max_depth=best_hp.max_depth,
        learning_rate=best_hp.learning_rate,
        random_state=cfg.seed,
    )
    # Load via the same path as ModelStore.from_dict so inference matches
    # production deserialization (avoid injecting a live booster directly).
    import tempfile
    from pathlib import Path as _Path

    from xgboost import XGBClassifier

    with tempfile.TemporaryDirectory() as tmp:
        model_path = _Path(tmp) / "xgb.json"
        final_xgb.save_model(str(model_path))
        predictor._model = XGBClassifier()
        predictor._model.load_model(str(model_path))
    predictor._explainer = explainer
    predictor._positive_rate = float(np.mean(y_trainval))
    predictor._mark_fitted()

    store = ModelStore(cfg.output_dir)
    target_path = store.save(predictor)

    metadata: dict[str, Any] = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": _config_to_json(cfg),
        "dataset": {
            "n_personas": len(feature_rows),
            "n_train_rows": len(y_train),
            "n_val_rows": len(y_val),
            "n_test_rows": len(y_test),
            "positive_rate_overall": pos_rate,
            "positive_rate_train": float(y_train.mean()) if len(y_train) else 0.0,
            "positive_rate_test": float(y_test.mean()) if len(y_test) else 0.0,
        },
        "grid_search": grid_rows,
        "best_hyperparams": best_hp.as_dict(),
        "val_metrics_at_best": {
            "auc_roc": float(best_score),
        },
        "test_metrics": test_scores,
        "shap_feature_importance": [
            {"feature": col, "mean_abs_shap": float(imp)}
            for col, imp in feature_importance
        ],
        "train_personas": [p.persona_id for p in splits.train],
        "val_personas": [p.persona_id for p in splits.val],
        "test_personas": [p.persona_id for p in splits.test],
        "feature_build_seconds": feature_seconds,
    }
    (target_path / "training_metadata.json").write_text(
        json.dumps(_json_safe(metadata), indent=2), encoding="utf-8"
    )
    return {
        "model_dir": str(target_path),
        "best_hyperparams": best_hp.as_dict(),
        "test_metrics": test_scores,
    }


def _config_to_json(cfg: OverdraftPipelineConfig) -> dict[str, Any]:
    return {
        "overdraft_dir": str(cfg.overdraft_dir),
        "output_dir": str(cfg.output_dir) if cfg.output_dir else None,
        "max_personas": cfg.max_personas,
        "horizon_days": cfg.horizon_days,
        "overdraft_threshold": cfg.overdraft_threshold,
        "seed": cfg.seed,
        "quick": cfg.quick,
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
        prog="python -m cashpulse.training.train_overdraft",
        description="Train the overdraft-risk XGBoost predictor.",
    )
    p.add_argument("--overdraft-dir", type=Path, default=Path("data/training/overdraft"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-personas", type=int, default=None)
    p.add_argument("--horizon", type=int, default=14)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="Use 2-point grid.")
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
    cfg = OverdraftPipelineConfig(
        overdraft_dir=args.overdraft_dir,
        output_dir=args.output,
        max_personas=args.max_personas,
        horizon_days=args.horizon,
        overdraft_threshold=args.threshold,
        seed=args.seed,
        quick=args.quick,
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
    "OverdraftPipelineConfig",
    "build_persona_features",
    "main",
    "run_pipeline",
    "split_by_persona",
]
