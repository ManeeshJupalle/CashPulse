"""Curated merchant dictionary.

A :class:`MerchantDatabase` maps canonical merchant strings (and their
aliases) to ``(category, subcategory)`` labels. Both exact and fuzzy lookup
are supported; the fuzzy fallback uses ``rapidfuzz`` and is fast enough to
run against every transaction.

Source data lives in :file:`data/merchants/merchants.json`. The file is
generated from :file:`data/merchants/_build.py`; tweak the builder, re-run
it, then commit both — never hand-edit the JSON.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz, process

from cashpulse.categorize.taxonomy import CategoryLabel, is_valid_category
from cashpulse.exceptions import CashPulseError

logger = logging.getLogger(__name__)


class MerchantDatabaseError(CashPulseError):
    """Raised when the merchant database is missing or malformed."""


@dataclass(frozen=True, slots=True)
class MerchantEntry:
    """One row of the merchant dictionary.

    Attributes:
        merchant: Canonical merchant string (UPPERCASE). The key used for
            exact lookup.
        label: Category + subcategory the merchant belongs to.
        aliases: Alternate names this merchant may appear under (e.g.
            ``"WHOLEFDS MKT"`` for ``"WHOLE FOODS"``). All variants share
            the same :attr:`label`.
    """

    merchant: str
    label: CategoryLabel
    aliases: tuple[str, ...] = ()

    def all_keys(self) -> tuple[str, ...]:
        """Return ``(merchant, *aliases)`` — every name this entry answers to."""
        return (self.merchant, *self.aliases)


@dataclass(frozen=True, slots=True)
class MerchantMatch:
    """Result of :meth:`MerchantDatabase.lookup`.

    Attributes:
        entry: The matched :class:`MerchantEntry`.
        score: Fuzzy match score in ``[0, 100]``. ``100`` for exact hits.
        matched_key: The variant key (canonical or alias) that fired the
            match. Useful for logging and for the active learner.
    """

    entry: MerchantEntry
    score: float
    matched_key: str

    @property
    def confidence(self) -> float:
        """Convenience: score rescaled to ``[0, 1]``."""
        return self.score / 100.0


class MerchantDatabase:
    """In-memory merchant dictionary with exact + fuzzy lookup."""

    def __init__(self, entries: Iterable[MerchantEntry]) -> None:
        self._entries: list[MerchantEntry] = []
        self._exact: dict[str, MerchantEntry] = {}
        self._keys: list[str] = []
        for entry in entries:
            self._add(entry)
        # Sort keys (deterministic order for ties).
        self._keys.sort()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _add(self, entry: MerchantEntry) -> None:
        if not is_valid_category(entry.label):
            msg = (
                f"Invalid label for merchant {entry.merchant!r}: "
                f"{entry.label}. Update cashpulse.categorize.taxonomy or fix"
                f" the merchant database."
            )
            raise MerchantDatabaseError(msg)
        self._entries.append(entry)
        for key in entry.all_keys():
            normalized_key = key.strip().upper()
            if not normalized_key:
                continue
            if normalized_key in self._exact:
                existing = self._exact[normalized_key]
                if existing is not entry:
                    if existing.label != entry.label:
                        msg = (
                            f"Merchant key {normalized_key!r} maps to conflicting "
                            f"labels: {existing.label!r} vs {entry.label!r}"
                        )
                        raise MerchantDatabaseError(msg)
                    logger.warning(
                        "Merchant key %r already mapped to %s; keeping first "
                        "entry (%s), ignoring duplicate alias on %s",
                        normalized_key,
                        existing.label,
                        existing.merchant,
                        entry.merchant,
                    )
                continue
            self._exact[normalized_key] = entry
            self._keys.append(normalized_key)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> MerchantDatabase:
        """Build a :class:`MerchantDatabase` from the JSON-on-disk schema.

        Expected shape::

            {
              "schema_version": 1,
              "categories": {
                "Food": {
                  "Groceries": ["WHOLE FOODS", {"name": "TRADER JOE'S", "aliases": ["TRADER JOES"]}]
                }
              }
            }
        """
        version = raw.get("schema_version")
        if version != 1:
            msg = f"Unsupported merchant database schema_version: {version!r}"
            raise MerchantDatabaseError(msg)

        cat_block = raw.get("categories")
        if not isinstance(cat_block, dict):
            raise MerchantDatabaseError("Missing 'categories' object")

        entries: list[MerchantEntry] = []
        for cat, sub_block in cat_block.items():
            if not isinstance(sub_block, dict):
                raise MerchantDatabaseError(
                    f"Category {cat!r} must map to an object"
                )
            for subcat, merchants in sub_block.items():
                if not isinstance(merchants, list):
                    raise MerchantDatabaseError(
                        f"{cat}/{subcat} must map to a list"
                    )
                label = CategoryLabel(category=cat, subcategory=subcat)
                for merchant in merchants:
                    entries.append(_parse_merchant(merchant, label))
        return cls(entries)

    @classmethod
    def from_path(cls, path: Path) -> MerchantDatabase:
        """Load a merchant database from a JSON file."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError as e:
            msg = f"Cannot read merchant database {path}: {e}"
            raise MerchantDatabaseError(msg) from e
        except json.JSONDecodeError as e:
            msg = f"Merchant database {path} is invalid JSON: {e}"
            raise MerchantDatabaseError(msg) from e
        return cls.from_dict(raw)

    @classmethod
    def load_default(cls) -> MerchantDatabase:
        """Load the bundled :file:`data/merchants/merchants.json`."""
        candidates = [
            Path(__file__).resolve().parents[2] / "data" / "merchants" / "merchants.json",
        ]
        for candidate in candidates:
            if candidate.exists():
                return cls.from_path(candidate)
        msg = (
            "Cannot locate the default merchants.json. "
            f"Tried: {[str(c) for c in candidates]}"
        )
        raise MerchantDatabaseError(msg)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def exact_lookup(self, merchant: str) -> MerchantEntry | None:
        """Return the entry whose canonical name or alias is ``merchant``."""
        return self._exact.get(merchant.strip().upper())

    def lookup(
        self,
        merchant: str,
        *,
        min_score: float = 85.0,
        scorer: object | None = None,
    ) -> MerchantMatch | None:
        """Find the best matching merchant entry.

        Exact match returns immediately with score 100. Otherwise, falls
        through to rapidfuzz fuzzy matching against every canonical name +
        alias in the database.

        Args:
            merchant: The (typically already-normalised) merchant string.
            min_score: Minimum fuzzy score required to consider a candidate
                a match.
            scorer: ``rapidfuzz`` scorer to use for fuzzy matching.

        Returns:
            The :class:`MerchantMatch`, or ``None`` if nothing scored
            above ``min_score``.
        """
        if not merchant:
            return None
        query = merchant.strip().upper()
        exact = self._exact.get(query)
        if exact is not None:
            return MerchantMatch(entry=exact, score=100.0, matched_key=query)

        if not self._keys:
            return None
        result = process.extractOne(
            query,
            self._keys,
            scorer=scorer or fuzz.WRatio,  # type: ignore[arg-type]
            score_cutoff=min_score,
        )
        if result is None:
            return None
        matched_key, score, _ = result
        entry = self._exact[matched_key]
        return MerchantMatch(
            entry=entry, score=float(score), matched_key=matched_key
        )

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[MerchantEntry]:
        return iter(self._entries)

    @property
    def keys(self) -> tuple[str, ...]:
        """The sorted list of every (canonical + alias) lookup key."""
        return tuple(self._keys)


def _parse_merchant(raw: object, label: CategoryLabel) -> MerchantEntry:
    """Turn one entry from the JSON-on-disk format into a :class:`MerchantEntry`."""
    if isinstance(raw, str):
        return MerchantEntry(merchant=raw.upper(), label=label)
    if isinstance(raw, dict):
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            msg = f"Merchant entry missing 'name': {raw!r}"
            raise MerchantDatabaseError(msg)
        aliases_raw = raw.get("aliases", [])
        if not isinstance(aliases_raw, list):
            msg = f"'aliases' must be a list, got {type(aliases_raw).__name__}"
            raise MerchantDatabaseError(msg)
        aliases = tuple(str(a).upper() for a in aliases_raw if str(a).strip())
        return MerchantEntry(merchant=name.upper(), label=label, aliases=aliases)
    msg = f"Unexpected merchant entry type: {type(raw).__name__}"
    raise MerchantDatabaseError(msg)


__all__ = [
    "MerchantDatabase",
    "MerchantDatabaseError",
    "MerchantEntry",
    "MerchantMatch",
]
