"""Tests for the pretrained-bundle loader on :class:`TransactionEmbedder`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cashpulse.categorize.embedder import TransactionEmbedder
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.taxonomy import CategoryLabel
from cashpulse.exceptions import ModelError


class _StubEncoder:
    """Tiny stand-in SentenceTransformer that hashes input to a vector."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts, **_: object):  # type: ignore[no-untyped-def]
        rng = np.random.default_rng(42)
        return rng.standard_normal((len(list(texts)), self.dim)).astype("float32")


def _make_bundle(tmp_path: Path, dim: int = 16) -> Path:
    """Materialise a fake categorizer bundle without invoking sentence-transformers."""
    bundle = tmp_path / "categorizer"
    encoder_dir = bundle / "encoder"
    encoder_dir.mkdir(parents=True, exist_ok=True)
    # An empty encoder dir would fail SentenceTransformer.load, so we don't
    # rely on loading it for unit tests — we go through manual injection.
    (encoder_dir / "placeholder.txt").write_text("encoder placeholder")
    labels = [
        CategoryLabel("Food", "Groceries"),
        CategoryLabel("Food", "Dining Out"),
        CategoryLabel("Income", "Salary/Wages"),
    ]
    centroids = np.stack(
        [np.eye(dim)[i] for i in range(len(labels))]
    ).astype("float32")
    np.save(bundle / "centroids.npy", centroids)
    (bundle / "labels.json").write_text(
        json.dumps(
            [
                {"category": lbl.category, "subcategory": lbl.subcategory}
                for lbl in labels
            ]
        ),
        encoding="utf-8",
    )
    (bundle / "meta.json").write_text(
        json.dumps({"name": "categorizer", "version": 1}), encoding="utf-8"
    )
    return bundle


def test_load_pretrained_validates_required_files(tmp_path: Path) -> None:
    bundle = tmp_path / "missing"
    with pytest.raises(ModelError, match="missing"):
        TransactionEmbedder.load_pretrained(bundle)


def test_load_pretrained_rejects_label_count_mismatch(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)
    # Truncate labels.json so it doesn't match centroid rows.
    (bundle / "labels.json").write_text(
        json.dumps([{"category": "Food", "subcategory": "Groceries"}]),
        encoding="utf-8",
    )

    # Patch the SentenceTransformer import so we don't need network/weights.
    import cashpulse.categorize.embedder as embedder_module

    real_import_fn = embedder_module.TransactionEmbedder.load_pretrained

    def fake_load(*args: object, **kwargs: object) -> object:
        import importlib

        sentence_module = importlib.import_module("sentence_transformers")
        monkey = type(
            "ST",
            (),
            {"__new__": lambda cls, _path: _StubEncoder()},
        )
        original = sentence_module.SentenceTransformer
        sentence_module.SentenceTransformer = monkey  # type: ignore[attr-defined,misc]
        try:
            return real_import_fn(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            sentence_module.SentenceTransformer = original  # type: ignore[attr-defined,misc]

    with pytest.raises(ModelError, match="does not match"):
        fake_load(bundle)


def test_load_pretrained_round_trip(tmp_path: Path) -> None:
    """Build a bundle, monkey-patch ST loader, and check classify uses centroids."""
    bundle = _make_bundle(tmp_path)
    normalizer = MerchantNormalizer()

    # Patch SentenceTransformer so loading the encoder dir produces our stub.
    import sentence_transformers as st_module

    captured: dict[str, object] = {}

    class _LoadedStub(_StubEncoder):
        def __init__(self, model_path: str) -> None:
            super().__init__(dim=16)
            captured["model_path"] = model_path

    original_cls = st_module.SentenceTransformer
    st_module.SentenceTransformer = _LoadedStub  # type: ignore[misc]
    try:
        embedder = TransactionEmbedder.load_pretrained(bundle, normalizer=normalizer)
    finally:
        st_module.SentenceTransformer = original_cls  # type: ignore[misc]

    assert embedder.is_fit
    # Loaded centroids match the file.
    saved = np.load(bundle / "centroids.npy")
    np.testing.assert_array_equal(embedder._centroid_matrix, saved)
    assert len(embedder._labels_ordered) == 3
    # Classification should pick one of the three labels.
    result = embedder.classify("WHOLE FOODS MARKET")
    assert result.label in {
        CategoryLabel("Food", "Groceries"),
        CategoryLabel("Food", "Dining Out"),
        CategoryLabel("Income", "Salary/Wages"),
    }
    assert 0.0 <= result.confidence <= 1.0
    model_path_value = captured["model_path"]
    assert isinstance(model_path_value, str)
    assert model_path_value.endswith("encoder")
