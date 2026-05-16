"""Shared loader for persona Parquet datasets.

The Phase 6 training scripts all share the pattern of "load every
persona Parquet under ``data/training/<dataset>/``, normalise the
columns so detector code sees what production produces, and group by
persona type". Pulling that out here avoids duplication across the
anomaly detector trainers.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


_REQUIRED_COLUMNS: frozenset[str] = frozenset({"date", "amount"})


@dataclass(slots=True)
class LoadedPersona:
    """One persona's normalised transaction frame.

    Attributes:
        persona_id: Stem of the Parquet file (e.g. ``"couple_seed_0001_drift"``).
        persona_type: Recovered from the slug (e.g. ``"couple"``).
        anomaly_tag: Trailing token after the seed (``"drift"``,
            ``"creep"``, ``"inflation"``, ``"overdraft"``, ``"cashflow"``,
            or ``"clean"``).
        transactions: Unified-schema DataFrame with ``date``, ``amount``,
            ``description``, ``balance``, ``category``, ``subcategory``,
            and ground-truth columns when present.
    """

    persona_id: str
    persona_type: str
    anomaly_tag: str
    transactions: pd.DataFrame


def _split_slug(slug: str) -> tuple[str, str]:
    """Recover ``(persona_type, anomaly_tag)`` from ``"<type>_seed_<N>_<tag>"``."""
    sep = "_seed_"
    if sep not in slug:
        return slug, "unknown"
    persona_type, after = slug.split(sep, 1)
    parts = after.split("_", 1)
    anomaly_tag = parts[1] if len(parts) > 1 else "clean"
    return persona_type, anomaly_tag


def load_persona(path: Path) -> LoadedPersona | None:
    """Load one persona Parquet and project to the detector schema.

    Returns ``None`` if the file is unreadable or lacks required
    columns. Ground-truth columns (``ground_truth_category``,
    ``is_recurring_ground_truth``) are renamed to the runtime aliases
    (``category``, ``is_recurring``) the detector modules expect, so
    each script gets feature matrices identical to production.
    """
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        logger.warning("Skipping %s: %s", path, e)
        return None
    if not _REQUIRED_COLUMNS.issubset(df.columns):
        return None
    df = df.copy()
    if "ground_truth_category" in df.columns:
        df["category"] = df["ground_truth_category"]
    if "ground_truth_subcategory" in df.columns:
        df["subcategory"] = df["ground_truth_subcategory"]
    if "is_recurring_ground_truth" in df.columns:
        df["is_recurring"] = df["is_recurring_ground_truth"].astype(bool)
    persona_type, anomaly_tag = _split_slug(path.stem)
    return LoadedPersona(
        persona_id=path.stem,
        persona_type=persona_type,
        anomaly_tag=anomaly_tag,
        transactions=df,
    )


def load_personas(
    directory: Path,
    *,
    persona_types: Iterable[str] | None = None,
    anomaly_tags: Iterable[str] | None = None,
    max_personas: int | None = None,
) -> list[LoadedPersona]:
    """Walk ``directory`` and load every persona that matches the filters."""
    parquets = sorted(directory.glob("*.parquet"))
    if max_personas is not None:
        parquets = parquets[:max_personas]
    types_filter = set(persona_types) if persona_types is not None else None
    tags_filter = set(anomaly_tags) if anomaly_tags is not None else None
    out: list[LoadedPersona] = []
    for path in parquets:
        persona = load_persona(path)
        if persona is None:
            continue
        if types_filter is not None and persona.persona_type not in types_filter:
            continue
        if tags_filter is not None and persona.anomaly_tag not in tags_filter:
            continue
        out.append(persona)
    return out


def concat_transactions(personas: Sequence[LoadedPersona]) -> pd.DataFrame:
    """Concatenate every persona's transactions into one frame.

    Useful for unsupervised detectors that learn a population-level
    notion of "normal" from clean baselines. Each persona contributes
    its own ``account_id`` (if set), so the boundary is implicit.
    """
    if not personas:
        return pd.DataFrame()
    frames = []
    for p in personas:
        df = p.transactions.copy()
        df["_persona_id"] = p.persona_id
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "LoadedPersona",
    "concat_transactions",
    "load_persona",
    "load_personas",
]
