"""Transaction deduplication with transfer-pair detection.

Two flavours of "looks like a duplicate" show up in real bank data:

1. **Actual duplicates** — the same payment recorded twice. Typically
   happens when a user downloads overlapping date ranges, or when a
   transaction is reported by two different exports (e.g. a credit-card
   bill listed in both the credit-card statement and the checking account's
   bill-pay history). These are recorded as a row with one sign and the
   user wants only one of them.

2. **Transfer pairs** — one logical movement of money between two of the
   user's own accounts. Shows up as ``-$500`` in checking and ``+$500`` in
   savings. These are *not* duplicates — both rows reflect a real
   per-account balance change — but it's useful to link them so downstream
   analysis doesn't double-count income or spending.

The deduplicator separates these two cases explicitly: it removes one row
per duplicate cluster, leaves transfer pairs intact, and returns metadata so
the caller can surface both decisions to the user for review.

Algorithm sketch:

* Bucket rows by ``(account_id, sign(amount), round(abs(amount), 2))`` and
  cluster within each bucket using a date window and a description
  similarity threshold. Each cluster keeps its richest row.
* For transfer detection, rescan by ``abs(amount)`` only — different
  accounts, opposite signs, within the date window.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from cashpulse.config import CashPulseConfig
from cashpulse.ingest.base_parser import UNIFIED_COLUMNS, validate_unified

logger = logging.getLogger(__name__)


# Tokens that strongly suggest an inter-account transfer. Used as a tie-
# breaker when finding transfer pairs — having either side mention "transfer"
# pushes a borderline match across the threshold.
_TRANSFER_HINTS: tuple[str, ...] = (
    "transfer",
    "xfer",
    "zelle",
    "venmo",
    "internal mvmt",
    "payment thank you",
    "automatic payment",
)


def _normalize_description(value: str | None) -> str:
    """Lowercase, strip punctuation, collapse whitespace.

    The categoriser later uses a smarter normaliser. For dedup we want a
    quick canonicalisation that lets ``"CHECKCARD 0301 WHOLEFDS MKT 10312"``
    and ``"WHOLEFDS MKT 10312"`` compare as similar.
    """
    if value is None:
        return ""
    cleaned = re.sub(r"[^\w\s]", " ", str(value).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _richness_score(row: pd.Series) -> int:
    """How much metadata does this row have? Higher = preferred.

    Rows with balance and category contribute more to downstream analysis,
    so we keep them in preference to bare-bones rows when deduplicating.
    """
    score = 0
    if pd.notna(row.get("balance")):
        score += 2
    raw_cat = row.get("raw_category")
    cat_is_null = raw_cat is None or (
        isinstance(raw_cat, float) and pd.isna(raw_cat)
    )
    if not cat_is_null and str(raw_cat).strip():
        score += 1
    return score


@dataclass(frozen=True)
class DedupReport:
    """Result of running :meth:`Deduplicator.deduplicate`.

    Attributes:
        transactions: The deduplicated DataFrame (unified schema preserved).
        duplicates_removed: Rows that were dropped, each annotated with the
            ``kept_index`` of the row in :attr:`transactions` that absorbed
            them. Helpful for surfacing to the user.
        transfer_pairs: Pairs ``(index_a, index_b)`` into
            :attr:`transactions` that look like the two sides of an
            inter-account transfer. The rows themselves are kept — only the
            link is recorded.
    """

    transactions: pd.DataFrame
    duplicates_removed: pd.DataFrame
    transfer_pairs: list[tuple[int, int]] = field(default_factory=list)

    @property
    def num_removed(self) -> int:
        """Number of duplicate rows dropped."""
        return len(self.duplicates_removed)

    @property
    def num_transfer_pairs(self) -> int:
        """Number of transfer pairs detected."""
        return len(self.transfer_pairs)


class Deduplicator:
    """Removes duplicate transactions and links transfer pairs.

    Configurable via :class:`~cashpulse.config.CashPulseConfig`:

    * ``dedup_date_window_days`` — two rows are candidates if their dates
      differ by at most this many days.
    * ``dedup_description_similarity`` — minimum normalised description
      similarity (0-1) to call two rows a duplicate.

    Example:
        >>> dedup = Deduplicator(config)
        >>> report = dedup.deduplicate(unified_df)
        >>> print(f"Removed {report.num_removed}, "
        ...       f"linked {report.num_transfer_pairs} transfers")
    """

    def __init__(self, config: CashPulseConfig) -> None:
        self.date_window_days = config.dedup_date_window_days
        # rapidfuzz scores 0-100; config stores 0-1 for consistency.
        self.similarity_threshold = config.dedup_description_similarity * 100

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def deduplicate(self, df: pd.DataFrame) -> DedupReport:
        """Remove duplicates and detect transfer pairs.

        Args:
            df: DataFrame in the unified schema (see
                :func:`cashpulse.ingest.validate_unified`).

        Returns:
            A :class:`DedupReport`.

        Raises:
            SchemaError: If ``df`` doesn't conform to the unified schema.
        """
        validate_unified(df)
        work = df.reset_index(drop=True).copy()
        work["_norm_desc"] = work["description"].map(_normalize_description)
        work["_abs_amount"] = work["amount"].abs().round(2)
        work["_sign"] = np.sign(work["amount"]).astype(int)

        duplicate_groups = self._find_duplicate_clusters(work)

        # Decide which row to keep per cluster (richest), index the removals.
        keep_indices: set[int] = set(work.index)
        removed_rows: list[pd.Series] = []
        for cluster in duplicate_groups:
            ranked = sorted(
                cluster,
                key=lambda idx: _richness_score(work.loc[idx]),  # type: ignore[arg-type]
                reverse=True,
            )
            kept = ranked[0]
            for dropped in ranked[1:]:
                if dropped not in keep_indices:
                    continue
                keep_indices.discard(dropped)
                removed_record = df.loc[dropped].copy()
                removed_record["kept_index"] = kept
                removed_rows.append(removed_record)  # type: ignore[arg-type]

        kept_df = df.loc[sorted(keep_indices)].reset_index(drop=True)
        if removed_rows:
            duplicates_removed = pd.DataFrame(removed_rows).reset_index(drop=True)
        else:
            duplicates_removed = pd.DataFrame(
                columns=[*UNIFIED_COLUMNS, "kept_index"]
            )

        transfer_pairs = self._find_transfer_pairs(kept_df)

        if removed_rows:
            logger.info(
                "Deduplicator removed %d rows; %d transfer pairs detected",
                len(removed_rows),
                len(transfer_pairs),
            )

        return DedupReport(
            transactions=kept_df,
            duplicates_removed=duplicates_removed,
            transfer_pairs=transfer_pairs,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _find_duplicate_clusters(self, work: pd.DataFrame) -> list[list[int]]:
        """Group rows that are likely the same transaction.

        Two rows are in the same cluster iff they share account, sign, and
        ``abs(amount)``; their dates differ by ``<= date_window_days``; and
        their normalised descriptions have similarity ``>= threshold``.
        """
        clusters: list[list[int]] = []
        # Use raw int indices into the original ``df`` (work was reset_index'd
        # to share that index space).
        for _, bucket in work.groupby(["account_id", "_sign", "_abs_amount"]):
            if len(bucket) < 2:
                continue
            indices = list(bucket.index)
            # Greedy clustering: each row joins the first matching cluster.
            local_clusters: list[list[int]] = []
            for idx in indices:
                row = work.loc[idx]
                joined = False
                for cluster in local_clusters:
                    if self._matches_cluster(row, cluster, work):
                        cluster.append(idx)
                        joined = True
                        break
                if not joined:
                    local_clusters.append([idx])
            for cluster in local_clusters:
                if len(cluster) > 1:
                    clusters.append(cluster)
        return clusters

    def _matches_cluster(
        self, row: pd.Series, cluster: list[int], work: pd.DataFrame
    ) -> bool:
        for member_idx in cluster:
            member = work.loc[member_idx]
            if abs((row["date"] - member["date"]).days) > self.date_window_days:
                continue
            if not row["_norm_desc"] or not member["_norm_desc"]:
                # Empty descriptions can't be compared meaningfully — only
                # match if amount-and-date already agreed (they did, since
                # we're inside the same bucket).
                return True
            sim = fuzz.token_set_ratio(row["_norm_desc"], member["_norm_desc"])
            if sim >= self.similarity_threshold:
                return True
        return False

    def _find_transfer_pairs(self, df: pd.DataFrame) -> list[tuple[int, int]]:
        """Detect inter-account transfer pairs in the deduplicated frame."""
        if df.empty:
            return []
        work = df.copy()
        work["_abs_amount"] = work["amount"].abs().round(2)
        work["_sign"] = np.sign(work["amount"]).astype(int)
        work["_norm_desc"] = work["description"].map(_normalize_description)

        pairs: list[tuple[int, int]] = []
        seen: set[int] = set()
        for _, bucket in work.groupby("_abs_amount"):
            if len(bucket) < 2:
                continue
            rows_raw: dict[object, dict[object, object]] = bucket.to_dict("index")  # type: ignore[assignment]
            indices: list[int] = [int(k) for k in rows_raw]
            rows: dict[int, dict[str, object]] = {
                int(k): {str(col): val for col, val in row.items()}
                for k, row in rows_raw.items()
            }
            for i, a_idx in enumerate(indices):
                if a_idx in seen:
                    continue
                row_a = rows[a_idx]
                for b_idx in indices[i + 1 :]:
                    if b_idx in seen:
                        continue
                    row_b = rows[b_idx]
                    if not self._is_transfer_pair(row_a, row_b):
                        continue
                    pairs.append((a_idx, b_idx))
                    seen.add(a_idx)
                    seen.add(b_idx)
                    break
        return pairs

    def _is_transfer_pair(self, a: dict[str, object], b: dict[str, object]) -> bool:
        if a["account_id"] == b["account_id"]:
            return False
        if a["_sign"] == b["_sign"]:
            return False
        if a["_sign"] == 0 or b["_sign"] == 0:
            return False
        date_a, date_b = a["date"], b["date"]
        if abs((date_a - date_b).days) > self.date_window_days:  # type: ignore[operator]
            return False
        # A transfer hint in either description converts a candidate into a
        # confirmed pair. Without one, we still accept the pair — opposing
        # signs across different accounts at the same date and exact amount
        # is itself strong evidence.
        for desc in (a["_norm_desc"], b["_norm_desc"]):
            if any(hint in desc for hint in _TRANSFER_HINTS):  # type: ignore[operator]
                return True
        return True


__all__ = ["DedupReport", "Deduplicator"]
