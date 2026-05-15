"""Stage 2 — sentence-transformer category embedder.

When the deterministic rule engine misses, we fall back to embedding-based
classification:

1. Encode every merchant name + alias from the curated DB once per category
   and average the result → one centroid per ``(category, subcategory)``.
2. For a novel transaction, encode its (normalised) description, compute
   cosine similarity against each centroid, and return the best match.

This is the "untrained" branch of the architecture's three-stage design.
Fine-tuning the underlying ``all-MiniLM-L6-v2`` model on user-labelled data
is a future improvement; centroid-based nearest-neighbour classification
already lets us handle merchants that aren't in the curated dictionary.

The embedder is lazy: the model is downloaded / loaded only when the first
call needs it. Tests that don't need ML can construct it freely.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cashpulse.categorize.merchant_db import MerchantDatabase
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.taxonomy import (
    UNCATEGORIZED,
    CategoryLabel,
    is_valid_category,
)
from cashpulse.exceptions import CashPulseError, ModelError

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


DEFAULT_MODEL: str = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM: int = 384


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """A Stage-2 classification.

    Attributes:
        label: The taxonomy label of the nearest category centroid.
        confidence: Cosine similarity in ``[0, 1]`` between the input
            embedding and the chosen centroid. Higher = more confident.
        runner_up_label: The second-best label. Useful for the active
            learner — if confidence is low and the gap to runner-up is
            small, the transaction is ambiguous and worth surfacing.
        runner_up_confidence: Cosine similarity for the runner-up label.
    """

    label: CategoryLabel
    confidence: float
    runner_up_label: CategoryLabel | None
    runner_up_confidence: float


class TransactionEmbedder:
    """Sentence-transformer embedder with per-category centroids.

    Construct, optionally fit centroids on the curated merchant DB, then
    call :meth:`classify` per transaction.

    Args:
        normalizer: Used to clean descriptions before embedding.
        model_name: HuggingFace model id. Defaults to
            ``all-MiniLM-L6-v2``.
        model: Optional pre-loaded SentenceTransformer (injectable for
            tests with a stub).
    """

    def __init__(
        self,
        normalizer: MerchantNormalizer,
        *,
        model_name: str = DEFAULT_MODEL,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.normalizer = normalizer
        self.model_name = model_name
        self._model: SentenceTransformer | None = model
        self._centroids: dict[CategoryLabel, np.ndarray] = {}
        self._labels_ordered: list[CategoryLabel] = []
        self._centroid_matrix: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Lazy model access
    # ------------------------------------------------------------------

    @property
    def model(self) -> SentenceTransformer:
        """The underlying SentenceTransformer (loaded on first access)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                msg = (
                    "sentence-transformers is required for Stage 2 "
                    "classification but isn't installed."
                )
                raise ModelError(msg) from e
            logger.info("Loading sentence-transformer model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit_from_merchant_db(self, db: MerchantDatabase) -> None:
        """Build centroids by averaging embeddings of merchants per category.

        Every (canonical name + aliases) string contributes equally to its
        category's centroid.

        Args:
            db: Curated :class:`MerchantDatabase` to seed centroids from.

        Raises:
            ModelError: If the embedding model can't be loaded.
        """
        phrases_by_label: dict[CategoryLabel, list[str]] = defaultdict(list)
        for entry in db:
            for key in entry.all_keys():
                phrases_by_label[entry.label].append(key)
        self.fit_from_phrases(phrases_by_label)

    def fit_from_phrases(
        self, phrases_by_label: Mapping[CategoryLabel, list[str]]
    ) -> None:
        """Build centroids from caller-supplied prototype phrases.

        Each category needs at least one phrase. Categories not represented
        here will not participate in classification — :meth:`classify` will
        skip them.
        """
        if not phrases_by_label:
            msg = "Cannot fit on empty phrase mapping"
            raise CashPulseError(msg)
        for label in phrases_by_label:
            if not is_valid_category(label):
                msg = f"Invalid taxonomy label: {label}"
                raise CashPulseError(msg)

        ordered = sorted(
            phrases_by_label.items(),
            key=lambda item: (item[0].category, item[0].subcategory),
        )
        labels: list[CategoryLabel] = []
        centroids: list[np.ndarray] = []

        for label, phrases in ordered:
            unique = list(dict.fromkeys(p for p in phrases if p.strip()))
            if not unique:
                continue
            embeddings = self._encode(unique)
            centroid = embeddings.mean(axis=0)
            centroid = _l2_normalize(centroid)
            self._centroids[label] = centroid
            labels.append(label)
            centroids.append(centroid)

        self._labels_ordered = labels
        self._centroid_matrix = (
            np.vstack(centroids) if centroids else None
        )
        logger.info(
            "Built embedder centroids for %d categories", len(self._centroids)
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def classify(self, description: str) -> EmbeddingResult:
        """Classify a transaction by nearest-centroid cosine similarity.

        Args:
            description: Raw or normalised transaction description.

        Returns:
            An :class:`EmbeddingResult`. Empty / unfit cases return
            ``UNCATEGORIZED`` with confidence ``0.0``.

        Raises:
            ModelError: If centroids haven't been fitted yet.
        """
        if self._centroid_matrix is None or not self._labels_ordered:
            msg = (
                "Embedder has no centroids. Call fit_from_merchant_db or "
                "fit_from_phrases first."
            )
            raise ModelError(msg)
        cleaned = self.normalizer.normalize(description)
        if not cleaned:
            return EmbeddingResult(
                label=UNCATEGORIZED,
                confidence=0.0,
                runner_up_label=None,
                runner_up_confidence=0.0,
            )

        emb = _l2_normalize(self._encode([cleaned])[0])
        scores = self._centroid_matrix @ emb  # cosine similarity (L2-normalised)
        # Map [-1, 1] -> [0, 1] for a friendly confidence number.
        confidences = (scores + 1.0) / 2.0
        order = np.argsort(-confidences)
        best_idx = int(order[0])
        runner_idx = int(order[1]) if len(order) > 1 else None

        runner_up_label: CategoryLabel | None = None
        runner_up_confidence = 0.0
        if runner_idx is not None:
            runner_up_label = self._labels_ordered[runner_idx]
            runner_up_confidence = float(confidences[runner_idx])

        return EmbeddingResult(
            label=self._labels_ordered[best_idx],
            confidence=float(confidences[best_idx]),
            runner_up_label=runner_up_label,
            runner_up_confidence=runner_up_confidence,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings to a ``(N, D)`` numpy array."""
        emb = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    @property
    def is_fit(self) -> bool:
        """Whether centroids have been computed."""
        return self._centroid_matrix is not None

    # ------------------------------------------------------------------
    # Pretrained-bundle loading (Phase 6 fine-tuned categorizer)
    # ------------------------------------------------------------------

    @classmethod
    def load_pretrained(
        cls,
        path: Path,
        *,
        normalizer: MerchantNormalizer | None = None,
    ) -> TransactionEmbedder:
        """Load a fine-tuned categorizer bundle into a fitted embedder.

        Expects the layout produced by
        :mod:`cashpulse.training.train_categorizer`::

            <path>/
                encoder/                  (SentenceTransformer.save layout)
                centroids.npy             (n_labels, embed_dim) L2-normalised
                labels.json               [{"category", "subcategory"}, ...]
                meta.json                 {"name": "categorizer", ...}

        Args:
            path: Bundle directory.
            normalizer: Optional :class:`MerchantNormalizer`; defaults to
                a fresh instance.

        Returns:
            A :class:`TransactionEmbedder` with centroids already loaded —
            no further ``fit_*`` call needed.

        Raises:
            ModelError: When the bundle is missing required files or the
                sentence-transformers library can't be imported.
        """
        path = Path(path)
        encoder_dir = path / "encoder"
        centroids_path = path / "centroids.npy"
        labels_path = path / "labels.json"
        for required in (encoder_dir, centroids_path, labels_path):
            if not required.exists():
                msg = f"Pretrained categorizer bundle missing {required}"
                raise ModelError(msg)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            msg = (
                "sentence-transformers is required to load a fine-tuned "
                "categorizer but isn't installed."
            )
            raise ModelError(msg) from e

        st_model = SentenceTransformer(str(encoder_dir))
        centroids = np.load(centroids_path).astype(np.float32, copy=False)
        labels_payload = json.loads(labels_path.read_text(encoding="utf-8"))
        labels_ordered: list[CategoryLabel] = []
        for item in labels_payload:
            label = CategoryLabel(
                category=str(item["category"]),
                subcategory=str(item["subcategory"]),
            )
            if not is_valid_category(label):
                msg = f"Bundle has off-taxonomy label: {label}"
                raise ModelError(msg)
            labels_ordered.append(label)
        if len(labels_ordered) != centroids.shape[0]:
            msg = (
                f"Centroids row count {centroids.shape[0]} does not match "
                f"labels.json length {len(labels_ordered)}"
            )
            raise ModelError(msg)

        instance = cls(
            normalizer=normalizer or MerchantNormalizer(),
            model=st_model,
        )
        instance._centroid_matrix = centroids
        instance._labels_ordered = labels_ordered
        instance._centroids = {
            label: centroids[i] for i, label in enumerate(labels_ordered)
        }
        logger.info(
            "Loaded fine-tuned categorizer from %s (%d centroids)",
            path,
            len(labels_ordered),
        )
        return instance


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    """Return ``v`` scaled to unit length (returns ``v`` itself if zero)."""
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return v
    return v / norm


__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_MODEL",
    "EmbeddingResult",
    "TransactionEmbedder",
]
