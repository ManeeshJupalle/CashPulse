"""Generate the Phase 6 training datasets via :class:`PersonaGenerator`.

Five use cases write to ``data/training/<use_case>/``:

================  ====================  ==============
Use case          Personas (full scale) Approx. txns
================  ====================  ==============
categorization    8 types x 5 seeds     ~120K
forecaster        8 types x 20 seeds    ~960K
anomaly_clean     8 types x 10 seeds    ~480K
anomaly_dirty     8 types x 10 x 5      ~2.4M
overdraft         2 types x 25 x 2      ~600K
================  ====================  ==============

Each persona becomes a self-contained Parquet file (transactions joined
with ground-truth labels) plus a JSON sidecar holding metadata,
overdraft events, recurring streams, and the income schedule.

Generation is **idempotent**: existing output files are skipped unless
``--force`` is passed, so the script is safe to interrupt and resume.

Run via::

    python -m cashpulse.training.build_datasets
    python -m cashpulse.training.build_datasets --scale 0.1
    python -m cashpulse.training.build_datasets --datasets forecaster overdraft
    python -m cashpulse.training.build_datasets --verify-only
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError, ParseError
from cashpulse.ingest.base_parser import validate_unified
from cashpulse.ingest.scan import run_scan
from cashpulse.training.persona_generator import (
    PERSONA_TYPES,
    PersonaData,
    PersonaGenerator,
)

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Dataset specifications
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _DatasetSpec:
    """One row of the training-data plan.

    ``anomaly_combos`` lists every anomaly tuple to apply per persona.
    ``None`` means a clean generation. The Cartesian product
    (persona_types x seeds_per_type x anomaly_combos) produces the
    per-spec persona inventory.
    """

    name: str
    persona_types: tuple[str, ...]
    seeds_per_type: int
    months: int
    anomaly_combos: tuple[tuple[str, ...] | None, ...] = (None,)


_DATASET_SPECS: tuple[_DatasetSpec, ...] = (
    _DatasetSpec(
        name="categorization",
        persona_types=PERSONA_TYPES,
        seeds_per_type=5,
        months=6,
    ),
    _DatasetSpec(
        name="forecaster",
        persona_types=PERSONA_TYPES,
        seeds_per_type=20,
        months=12,
    ),
    _DatasetSpec(
        name="anomaly_clean",
        persona_types=PERSONA_TYPES,
        seeds_per_type=10,
        months=12,
    ),
    _DatasetSpec(
        name="anomaly_dirty",
        persona_types=PERSONA_TYPES,
        seeds_per_type=10,
        months=12,
        anomaly_combos=(
            ("drift",),
            ("creep",),
            ("inflation",),
            ("overdraft",),
            ("cashflow",),
        ),
    ),
    _DatasetSpec(
        # 2 types x 25 seeds x 2 combos (clean + overdraft) = 100 personas,
        # half labeled with engineered overdrafts.
        name="overdraft",
        persona_types=("freelancer", "paycheck_to_paycheck"),
        seeds_per_type=25,
        months=12,
        anomaly_combos=(None, ("overdraft",)),
    ),
)


_GROUND_TRUTH_COLUMNS: tuple[str, ...] = (
    "ground_truth_category",
    "ground_truth_subcategory",
    "is_recurring_ground_truth",
    "anomaly_label",
)


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------


@dataclass
class BuildSummary:
    """Per-dataset roll-up of one ``build_all`` invocation."""

    name: str
    personas_planned: int
    personas_generated: int
    personas_skipped: int
    transactions: int
    elapsed_seconds: float


def build_all(
    *,
    output_root: Path,
    scale: float = 1.0,
    force: bool = False,
    datasets: Sequence[str] | None = None,
    generator: PersonaGenerator | None = None,
    show_progress: bool = True,
) -> list[BuildSummary]:
    """Generate every (selected) dataset spec, writing one Parquet per persona.

    Args:
        output_root: Directory under which ``<dataset_name>/`` folders
            are created. Typically ``data/training/``.
        scale: Multiplier in ``(0, 1]`` applied to ``seeds_per_type`` of
            every spec. ``0.1`` means 10% of the full plan.
        force: When True, overwrite existing persona files instead of
            skipping them.
        datasets: Optional iterable of spec names to restrict generation
            to. ``None`` = build every spec in :data:`_DATASET_SPECS`.
        generator: Optional pre-built :class:`PersonaGenerator` (re-uses
            the merchant pool across all personas).
        show_progress: Whether to render a Rich progress bar.

    Returns:
        One :class:`BuildSummary` per dataset that was processed.
    """
    if not (0.0 < scale <= 1.0):
        raise CashPulseError(f"scale must be in (0, 1], got {scale}")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    selected_names = (
        set(datasets) if datasets is not None else {s.name for s in _DATASET_SPECS}
    )
    unknown = selected_names - {s.name for s in _DATASET_SPECS}
    if unknown:
        raise CashPulseError(f"Unknown dataset name(s): {sorted(unknown)}")

    gen = generator or PersonaGenerator()
    summaries: list[BuildSummary] = []

    plans = [s for s in _DATASET_SPECS if s.name in selected_names]
    total_personas = sum(_count_personas(s, scale) for s in plans)

    progress_ctx: contextlib.AbstractContextManager[Any]
    if show_progress:
        progress_ctx = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.fields[label]}"),
            BarColumn(bar_width=30),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            console=console,
            transient=False,
        )
    else:
        progress_ctx = contextlib.nullcontext()

    with progress_ctx as progress:
        task: TaskID | None = None
        if show_progress and isinstance(progress, Progress):
            task = progress.add_task(
                "persona", total=total_personas, label="starting…"
            )
        for spec in plans:
            summary = _build_one(
                spec=spec,
                output_root=output_root,
                gen=gen,
                scale=scale,
                force=force,
                progress=progress if show_progress else None,
                task=task,
            )
            summaries.append(summary)
            console.print(
                f"  [green]done[/green] {spec.name}: "
                f"{summary.personas_generated} generated, "
                f"{summary.personas_skipped} skipped, "
                f"{summary.transactions:,} transactions "
                f"({summary.elapsed_seconds:.1f}s)"
            )

    _write_manifest(output_root, summaries, scale=scale)
    return summaries


# ----------------------------------------------------------------------------
# Internals — single-dataset build
# ----------------------------------------------------------------------------


def _build_one(
    *,
    spec: _DatasetSpec,
    output_root: Path,
    gen: PersonaGenerator,
    scale: float,
    force: bool,
    progress: Progress | None,
    task: TaskID | None,
) -> BuildSummary:
    out_dir = output_root / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds_scaled = max(1, round(spec.seeds_per_type * scale))
    planned = (
        len(spec.persona_types) * seeds_scaled * len(spec.anomaly_combos)
    )
    generated = 0
    skipped = 0
    transactions = 0
    start = time.perf_counter()

    for ptype in spec.persona_types:
        for seed_idx in range(seeds_scaled):
            for anomalies in spec.anomaly_combos:
                slug = _persona_slug(ptype, seed_idx, anomalies)
                parquet_path = out_dir / f"{slug}.parquet"
                meta_path = out_dir / f"{slug}.meta.json"
                if progress is not None and task is not None:
                    progress.update(
                        task,
                        label=f"{spec.name}/{slug}",
                        advance=0,
                    )
                if parquet_path.exists() and meta_path.exists() and not force:
                    skipped += 1
                    if progress is not None and task is not None:
                        progress.advance(task)
                    continue

                seed = _seed_for(spec.name, ptype, seed_idx)
                persona = gen.generate(
                    persona_type=ptype,
                    months=spec.months,
                    seed=seed,
                    anomalies=list(anomalies) if anomalies else None,
                )
                _write_persona(persona, parquet_path, meta_path)
                transactions += len(persona.transactions)
                generated += 1
                if progress is not None and task is not None:
                    progress.advance(task)

    elapsed = time.perf_counter() - start
    return BuildSummary(
        name=spec.name,
        personas_planned=planned,
        personas_generated=generated,
        personas_skipped=skipped,
        transactions=transactions,
        elapsed_seconds=elapsed,
    )


def _write_persona(
    persona: PersonaData,
    parquet_path: Path,
    meta_path: Path,
) -> None:
    """Persist transactions + ground truth joined into one Parquet."""
    df = persona.transactions.copy()
    for col in _GROUND_TRUTH_COLUMNS:
        df[col] = persona.ground_truth[col].to_numpy()
    df.to_parquet(parquet_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "metadata": persona.metadata,
                "overdraft_events": [
                    d.isoformat() for d in persona.overdraft_events
                ],
                "recurring_charges": _serialize_recurring(
                    persona.recurring_charges
                ),
                "income_events": _serialize_income(persona.income_events),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _serialize_recurring(
    charges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out = []
    for charge in charges:
        record = {k: v for k, v in charge.items() if k != "price_history"}
        record["price_history"] = [
            [d.isoformat(), float(amt)] for d, amt in charge["price_history"]
        ]
        out.append(record)
    return out


def _serialize_income(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {**inc, "date": inc["date"].isoformat()} for inc in events
    ]


def _persona_slug(
    persona_type: str,
    seed_idx: int,
    anomalies: tuple[str, ...] | None,
) -> str:
    suffix = "-".join(anomalies) if anomalies else "clean"
    return f"{persona_type}_seed_{seed_idx:04d}_{suffix}"


def _seed_for(
    dataset_name: str, persona_type: str, seed_idx: int
) -> int:
    """Deterministic 32-bit seed from (dataset, type, idx)."""
    blob = f"{dataset_name}|{persona_type}|{seed_idx}".encode()
    return int.from_bytes(
        hashlib.sha256(blob).digest()[:4], "big"
    )


def _count_personas(spec: _DatasetSpec, scale: float) -> int:
    seeds_scaled = max(1, round(spec.seeds_per_type * scale))
    return len(spec.persona_types) * seeds_scaled * len(spec.anomaly_combos)


def _write_manifest(
    output_root: Path,
    summaries: list[BuildSummary],
    *,
    scale: float,
) -> None:
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "scale": scale,
        "datasets": [
            {
                "name": s.name,
                "personas_planned": s.personas_planned,
                "personas_generated": s.personas_generated,
                "personas_skipped": s.personas_skipped,
                "transactions": s.transactions,
                "elapsed_seconds": round(s.elapsed_seconds, 2),
            }
            for s in summaries
        ],
        "totals": {
            "personas_planned": sum(s.personas_planned for s in summaries),
            "personas_generated": sum(s.personas_generated for s in summaries),
            "personas_skipped": sum(s.personas_skipped for s in summaries),
            "transactions": sum(s.transactions for s in summaries),
        },
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


# ----------------------------------------------------------------------------
# Chase CSV export + scan verification
# ----------------------------------------------------------------------------


def to_chase_csv(persona: PersonaData, path: Path) -> Path:
    """Write ``persona.transactions`` in Chase checking-export CSV format.

    Chase's checking export uses these columns:

        Details, Posting Date, Description, Amount, Type, Balance, Check or Slip #

    This lets the existing :class:`ChaseCheckingParser` round-trip the
    synthetic data without any plumbing changes — useful for verifying
    the Parser Zoo handles generated descriptions.

    Returns the written ``path``.
    """
    df = persona.transactions
    details = df["amount"].apply(lambda a: "DEBIT" if a < 0 else "CREDIT")
    types = df["description"].apply(_infer_chase_type)
    chase_df = pd.DataFrame(
        {
            "Details": details,
            "Posting Date": df["date"].dt.strftime("%m/%d/%Y"),
            "Description": df["description"],
            "Amount": df["amount"].astype("float64"),
            "Type": types,
            "Balance": df["balance"].astype("float64"),
            "Check or Slip #": "",
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    chase_df.to_csv(path, index=False)
    return path


def _infer_chase_type(description: str) -> str:
    desc = description.upper()
    if desc.startswith("ATM "):
        return "ATM"
    if desc.startswith("ACH DEBIT"):
        return "ACH_DEBIT"
    if desc.startswith("DD DIRECT DEP") or desc.startswith("ACH CREDIT"):
        return "ACH_CREDIT"
    if desc.startswith("CHECK PAID"):
        return "CHECK_PAID"
    if desc.startswith("ONLINE TRANSFER"):
        return "ACH_DEBIT"
    if desc.startswith("VENMO"):
        return "ACH_DEBIT"
    if desc.startswith("CHECKCARD"):
        return "DEBIT_CARD"
    if desc.startswith("POS PURCHASE"):
        return "DEBIT_CARD"
    if desc.startswith("SQ *"):
        return "DEBIT_CARD"
    # Recurring subs / online merchants: ACH_DEBIT is the safer default.
    return "ACH_DEBIT"


def verify_scan_roundtrip(
    *,
    output_root: Path,
    n_samples: int = 5,
    generator: PersonaGenerator | None = None,
    tmpdir: Path | None = None,
) -> dict[str, Any]:
    """Convert a handful of personas to Chase CSV and run them through scan.

    Args:
        output_root: ``data/training/`` (used to find sample Parquet files).
        n_samples: How many personas to sample.
        generator: Optional generator (only used as a fallback if no
            Parquet files exist yet).
        tmpdir: Optional directory for the temporary Chase CSVs and
            scan SQLite DB. Defaults to ``output_root / "_verify"``.

    Returns:
        Dict with sample counts, scan totals, and per-persona details.

    Raises:
        CashPulseError: If scan refuses to parse the generated CSVs.
    """
    if tmpdir is None:
        tmpdir = output_root / "_verify"
    tmpdir.mkdir(parents=True, exist_ok=True)
    csv_dir = tmpdir / "csvs"
    csv_dir.mkdir(parents=True, exist_ok=True)
    # Wipe prior CSVs so the scan picks up only this run's samples.
    for old in csv_dir.glob("*.csv"):
        old.unlink()

    samples = list(_pick_samples(output_root, n_samples, generator))
    sample_details: list[dict[str, Any]] = []
    expected_rows = 0
    for slug, persona in samples:
        csv_path = csv_dir / f"{slug}.csv"
        to_chase_csv(persona, csv_path)
        sample_details.append({
            "slug": slug,
            "csv": csv_path.name,
            "expected_rows": len(persona.transactions),
            "date_min": str(persona.transactions["date"].min().date()),
            "date_max": str(persona.transactions["date"].max().date()),
        })
        expected_rows += len(persona.transactions)

    config = CashPulseConfig(data_dir=tmpdir / "scan_db")
    # Run scan headlessly (no console output during verification).
    silent = Console(file=io.StringIO(), record=False)
    try:
        scan_result = run_scan(
            input_path=csv_dir, config=config, console=silent
        )
    except ParseError as e:
        msg = f"Parser Zoo rejected synthetic CSVs: {e}"
        raise CashPulseError(msg) from e
    # Validate every row came through with the unified schema intact.
    validate_unified(scan_result.transactions)
    return {
        "samples": sample_details,
        "expected_rows": expected_rows,
        "scan_rows": len(scan_result.transactions),
        "rows_inserted": scan_result.rows_inserted,
        "files_processed": [p.name for p in scan_result.files_processed],
        "files_failed": [(p.name, err) for p, err in scan_result.files_failed],
    }


def _pick_samples(
    output_root: Path,
    n_samples: int,
    generator: PersonaGenerator | None,
) -> list[tuple[str, PersonaData]]:
    """Pick personas to verify. Prefers existing Parquet over re-generation."""
    samples: list[tuple[str, PersonaData]] = []
    parquets = sorted(
        path
        for path in output_root.glob("*/*.parquet")
        if path.parent.name in {s.name for s in _DATASET_SPECS}
    )
    if parquets:
        step = max(1, len(parquets) // n_samples)
        for path in parquets[::step][:n_samples]:
            persona = _load_persona_from_parquet(path)
            samples.append((path.stem, persona))
        return samples
    # Fall back to live generation for verification before any build.
    gen = generator or PersonaGenerator()
    for i, ptype in enumerate(PERSONA_TYPES[:n_samples]):
        persona = gen.generate(ptype, months=3, seed=100 + i)
        samples.append((f"{ptype}_verify", persona))
    return samples


def _load_persona_from_parquet(parquet_path: Path) -> PersonaData:
    """Reconstruct just enough of a :class:`PersonaData` for verification."""
    df = pd.read_parquet(parquet_path)
    gt_cols = [c for c in _GROUND_TRUTH_COLUMNS if c in df.columns]
    gt_df = df[gt_cols].copy() if gt_cols else pd.DataFrame()
    txn_df = df.drop(columns=gt_cols)
    meta_path = parquet_path.with_suffix(".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {"persona_type": "unknown"}
    return PersonaData(
        transactions=txn_df,
        ground_truth=gt_df,
        metadata=meta.get("metadata", {}),
    )


# ----------------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m cashpulse.training.build_datasets",
        description="Generate Phase 6 training datasets via PersonaGenerator.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/training"),
        help="Root directory for generated datasets.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Multiplier applied to seeds_per_type (default 1.0 = full plan).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing persona files instead of skipping.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[s.name for s in _DATASET_SPECS],
        default=None,
        help="Restrict generation to these dataset names.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip generation; only run the scan-roundtrip verification.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the scan-roundtrip verification after generation.",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=5,
        help="Number of personas to round-trip through scan for verification.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_root: Path = args.output
    output_root.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        console.print(
            f"[bold]Building Phase 6 datasets[/bold] -> {output_root} "
            f"(scale={args.scale})"
        )
        build_all(
            output_root=output_root,
            scale=args.scale,
            force=args.force,
            datasets=args.datasets,
        )

    if not args.no_verify:
        console.print("[bold]Verifying CSV roundtrip via cashpulse scan…[/bold]")
        result = verify_scan_roundtrip(
            output_root=output_root,
            n_samples=args.verify_samples,
        )
        for sample in result["samples"]:
            console.print(
                f"  [cyan]{sample['slug']}[/cyan]: "
                f"{sample['expected_rows']} rows, "
                f"{sample['date_min']} -> {sample['date_max']}"
            )
        if result["scan_rows"] == result["expected_rows"]:
            console.print(
                f"  [green]roundtrip OK[/green]: "
                f"{result['scan_rows']:,} rows ingested across "
                f"{len(result['files_processed'])} files"
            )
        else:
            console.print(
                f"  [yellow]roundtrip MISMATCH[/yellow]: "
                f"expected {result['expected_rows']:,}, "
                f"scan returned {result['scan_rows']:,}"
            )
        if result["files_failed"]:
            console.print(
                f"  [red]failed files: "
                f"{result['files_failed']}[/red]"
            )
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "BuildSummary",
    "build_all",
    "main",
    "to_chase_csv",
    "verify_scan_roundtrip",
]
