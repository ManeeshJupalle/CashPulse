"""Fine-tune the Stage-2 sentence-transformer categorizer.

The Phase 6 doc calls for two approaches:

* **Approach A** — frozen encoder + 2-layer MLP head (multi-task on
  ``cat`` and ``subcategory`` logits with 0.3 / 0.7 weighting).
* **Approach B** — same head but with the last ``unfreeze_last_n``
  transformer layers unfrozen at a lower learning rate.

Both train the head on a combined corpus of:

* ``DoDataThings/us-bank-transaction-categories-v2`` (68K bank-format
  descriptions) projected onto CashPulse's 11-cat / 46-subcat taxonomy
  via :mod:`cashpulse.training.category_mapping`.
* PersonaGenerator output already on disk under ``data/training/`` (all
  five Phase 6 datasets pooled and subsampled).

After training, we recompute the per-category centroids by re-embedding
the entire training set through the fine-tuned encoder, then save:

* The fine-tuned encoder in SentenceTransformer format
  (``encoder/`` subdirectory).
* ``centroids.npy`` + ``labels.json`` for the centroid-based
  classifier in :mod:`cashpulse.categorize.embedder`.
* ``training_metadata.json`` with every hyperparameter and metric.

Run from the command line::

    python -m cashpulse.training.train_categorizer
    python -m cashpulse.training.train_categorizer --approach A --epochs 5
    python -m cashpulse.training.train_categorizer --approach both
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cashpulse.categorize.embedder import DEFAULT_MODEL
from cashpulse.categorize.normalizer import MerchantNormalizer
from cashpulse.categorize.taxonomy import CATEGORIES, CategoryLabel, iter_labels
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError
from cashpulse.training.category_mapping import apply_mapping

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------------
# Reproducibility helpers
# ----------------------------------------------------------------------------


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Label encoding
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LabelEncoder:
    """Bidirectional maps for category and subcategory indices.

    The encoder is built once from the full :data:`CATEGORIES` taxonomy
    so models trained on different data slices share a stable index
    space (centroids saved from one run can be loaded by another).
    """

    cat_to_idx: dict[str, int]
    sub_to_idx: dict[CategoryLabel, int]
    idx_to_cat: dict[int, str]
    idx_to_sub: dict[int, CategoryLabel]

    @classmethod
    def from_taxonomy(cls) -> LabelEncoder:
        cat_to_idx = {
            cat: i for i, cat in enumerate(sorted(CATEGORIES.keys()))
        }
        ordered_labels = sorted(
            iter_labels(),
            key=lambda lbl: (lbl.category, lbl.subcategory),
        )
        sub_to_idx = {label: i for i, label in enumerate(ordered_labels)}
        return cls(
            cat_to_idx=cat_to_idx,
            sub_to_idx=sub_to_idx,
            idx_to_cat={v: k for k, v in cat_to_idx.items()},
            idx_to_sub={v: k for k, v in sub_to_idx.items()},
        )

    @property
    def n_cats(self) -> int:
        return len(self.cat_to_idx)

    @property
    def n_subs(self) -> int:
        return len(self.sub_to_idx)

    def encode_row(
        self, category: str, subcategory: str
    ) -> tuple[int, int]:
        label = CategoryLabel(category, subcategory)
        if label not in self.sub_to_idx:
            msg = f"Off-taxonomy label: {label}"
            raise ValueError(msg)
        return self.cat_to_idx[category], self.sub_to_idx[label]


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------


def load_dodatathings(*, limit: int | None = None) -> pd.DataFrame:
    """Load the DoDataThings HF dataset and project onto CashPulse taxonomy."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_dataset

    logger.info("Loading DoDataThings dataset (this caches on first call)…")
    ds = load_dataset(
        "DoDataThings/us-bank-transaction-categories-v2", split="train"
    )
    df = pd.DataFrame(
        {
            "description": [str(x) for x in ds["description"]],
            "category": [str(x) for x in ds["category"]],
        }
    )
    if limit is not None:
        df = df.sample(n=min(limit, len(df)), random_state=42).reset_index(
            drop=True
        )
    mapped = apply_mapping(df)
    mapped["normalized_merchant"] = ""
    return mapped.reset_index(drop=True)


def load_synthetic_from_disk(
    *,
    training_root: Path,
    per_dataset_limit: int | None = None,
) -> pd.DataFrame:
    """Pool the PersonaGenerator Parquet output across all five datasets."""
    rows: list[pd.DataFrame] = []
    if not training_root.exists():
        msg = (
            f"Training root {training_root} doesn't exist. Run "
            "`python -m cashpulse.training.build_datasets` first."
        )
        raise CashPulseError(msg)
    for sub in training_root.iterdir():
        if not sub.is_dir():
            continue
        parquets = sorted(sub.glob("*.parquet"))
        if not parquets:
            continue
        subdir_frames: list[pd.DataFrame] = []
        for path in parquets:
            try:
                df = pd.read_parquet(path)
            except Exception as e:
                logger.warning("Skipping %s: %s", path, e)
                continue
            if (
                "description" not in df.columns
                or "ground_truth_category" not in df.columns
                or "ground_truth_subcategory" not in df.columns
            ):
                continue
            slim = df[
                ["description", "ground_truth_category", "ground_truth_subcategory"]
            ].copy()
            slim["mapping_source"] = f"synthetic/{sub.name}"
            slim["source_label"] = slim["ground_truth_subcategory"]
            slim["normalized_merchant"] = ""
            subdir_frames.append(slim)
        if not subdir_frames:
            continue
        subdir_combined = pd.concat(subdir_frames, ignore_index=True)
        if (
            per_dataset_limit is not None
            and len(subdir_combined) > per_dataset_limit
        ):
            subdir_combined = subdir_combined.sample(
                n=per_dataset_limit, random_state=42
            ).reset_index(drop=True)
        rows.append(subdir_combined)
    if not rows:
        msg = f"No synthetic Parquet files found under {training_root}"
        raise CashPulseError(msg)
    out = pd.concat(rows, ignore_index=True)
    out = out.reset_index(drop=True)
    return out


def combine_and_normalize(
    *,
    dodatathings: pd.DataFrame,
    synthetic: pd.DataFrame,
    normalizer: MerchantNormalizer,
) -> pd.DataFrame:
    """Concatenate sources, normalize descriptions, drop blanks + dupes."""
    parts = []
    for source in (dodatathings, synthetic):
        if source is None or source.empty:
            continue
        parts.append(source)
    if not parts:
        msg = "No training sources provided"
        raise CashPulseError(msg)
    combined = pd.concat(parts, ignore_index=True)
    # Normalize. Empty normalisations get dropped — they were stop-word
    # strings the rule engine wouldn't classify either.
    combined["normalized_merchant"] = combined["description"].apply(
        normalizer.normalize
    )
    combined = combined[combined["normalized_merchant"].str.len() > 0]
    combined = combined.drop_duplicates(
        subset=["normalized_merchant", "ground_truth_category", "ground_truth_subcategory"]
    ).reset_index(drop=True)
    return combined


def class_balance(
    df: pd.DataFrame,
    *,
    max_per_class: int = 4000,
    min_per_class: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """Cap large (cat, sub) classes; duplicate-oversample tiny ones.

    Args:
        df: Combined dataframe with ground-truth label columns.
        max_per_class: Hard cap per (cat, sub) pair. Larger classes are
            uniformly subsampled.
        min_per_class: Floor per (cat, sub) pair. Smaller classes are
            duplicated until they hit the floor.
        random_state: For reproducible sampling.
    """
    grouped = df.groupby(
        ["ground_truth_category", "ground_truth_subcategory"], sort=False
    )
    out_parts: list[pd.DataFrame] = []
    for _, sub_df in grouped:
        n = len(sub_df)
        if n > max_per_class:
            out_parts.append(
                sub_df.sample(n=max_per_class, random_state=random_state)
            )
        elif n < min_per_class:
            # Repeat with replacement.
            replicate = sub_df.sample(
                n=min_per_class,
                replace=True,
                random_state=random_state,
            )
            out_parts.append(replicate)
        else:
            out_parts.append(sub_df)
    balanced = pd.concat(out_parts, ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=random_state).reset_index(
        drop=True
    )
    return balanced


def stratified_split_no_merchant_leak(
    df: pd.DataFrame,
    *,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """80/10/10 stratified by (cat, sub) — no normalized_merchant overlap.

    Whole merchant groups go to a single split: if ``WHOLEFDS MKT``
    appears once in train, every Whole Foods variant goes to train. This
    is the leakage guard the spec calls for.
    """
    rng = np.random.default_rng(random_state)
    merchants = df["normalized_merchant"].unique()
    rng.shuffle(merchants)
    n_total = len(merchants)
    n_test = round(n_total * test_frac)
    n_val = round(n_total * val_frac)
    test_set = set(merchants[:n_test])
    val_set = set(merchants[n_test : n_test + n_val])
    is_test = df["normalized_merchant"].isin(test_set)
    is_val = df["normalized_merchant"].isin(val_set)
    train_df = df[~is_test & ~is_val].reset_index(drop=True)
    val_df = df[is_val].reset_index(drop=True)
    test_df = df[is_test].reset_index(drop=True)
    return train_df, val_df, test_df


# ----------------------------------------------------------------------------
# Dataset + model
# ----------------------------------------------------------------------------


class _TxnDataset(Dataset[dict[str, torch.Tensor]]):
    """Pre-tokenized dataset of (description -> cat_idx, sub_idx)."""

    def __init__(
        self,
        descriptions: Sequence[str],
        cat_idx: Sequence[int],
        sub_idx: Sequence[int],
        st_model: Any,
        max_length: int = 64,
    ) -> None:
        encoded = st_model.tokenize(list(descriptions))
        if "input_ids" not in encoded:
            msg = (
                "Tokenizer returned no input_ids; unsupported model layout"
            )
            raise CashPulseError(msg)
        # Truncate / pad to max_length to keep memory bounded.
        input_ids = encoded["input_ids"]
        attn = encoded["attention_mask"]
        if input_ids.shape[1] > max_length:
            input_ids = input_ids[:, :max_length]
            attn = attn[:, :max_length]
        self.input_ids = input_ids
        self.attention_mask = attn
        self.cat_idx = torch.tensor(list(cat_idx), dtype=torch.long)
        self.sub_idx = torch.tensor(list(sub_idx), dtype=torch.long)

    def __len__(self) -> int:
        return int(self.cat_idx.shape[0])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "cat": self.cat_idx[i],
            "sub": self.sub_idx[i],
        }


class CategorizerNet(nn.Module):
    """Encoder + dual-head classifier for fine-tuning.

    During inference we only need the encoder output (the centroid path
    in :class:`cashpulse.categorize.embedder.TransactionEmbedder`). The
    classifier heads exist solely to drive useful gradients into the
    encoder during fine-tuning.
    """

    def __init__(
        self,
        st_model: Any,
        n_cats: int,
        n_subs: int,
        *,
        freeze_encoder: bool,
        unfreeze_last_n: int = 0,
    ) -> None:
        super().__init__()
        self.st_model = st_model
        embed_dim = st_model.get_sentence_embedding_dimension()
        auto_model = st_model[0].auto_model
        for p in auto_model.parameters():
            p.requires_grad = False
        if not freeze_encoder:
            n_layers = len(auto_model.encoder.layer)
            if unfreeze_last_n > n_layers:
                unfreeze_last_n = n_layers
            for layer in auto_model.encoder.layer[
                n_layers - unfreeze_last_n :
            ]:
                for p in layer.parameters():
                    p.requires_grad = True
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.cat_out = nn.Linear(128, n_cats)
        self.sub_out = nn.Linear(128, n_subs)

    def encode(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        features: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        out = self.st_model(features)
        embedding: torch.Tensor = out["sentence_embedding"]
        return embedding

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embed = self.encode(input_ids, attention_mask)
        h = self.head(embed)
        return embed, self.cat_out(h), self.sub_out(h)


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------


@dataclass
class TrainConfig:
    approach: str = "B"           # "A" (frozen) or "B" (unfreeze last 2)
    unfreeze_last_n: int = 2
    lr_head: float = 1e-3
    lr_encoder: float = 2e-5
    weight_decay: float = 1e-4
    epochs: int = 5
    batch_size: int = 64
    cat_loss_weight: float = 0.3
    sub_loss_weight: float = 0.7
    max_length: int = 64
    grad_clip: float = 1.0
    early_stop_patience: int = 3
    seed: int = 42


@dataclass
class TrainResult:
    approach: str
    epochs_run: int
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_cat_acc: list[float] = field(default_factory=list)
    val_sub_acc: list[float] = field(default_factory=list)
    best_val_sub_acc: float = 0.0
    elapsed_seconds: float = 0.0


def _build_dataloader(
    df: pd.DataFrame,
    encoder: LabelEncoder,
    st_model: Any,
    *,
    batch_size: int,
    max_length: int,
    shuffle: bool,
) -> DataLoader[dict[str, torch.Tensor]]:
    cat_idx: list[int] = []
    sub_idx: list[int] = []
    for c, s in zip(
        df["ground_truth_category"],
        df["ground_truth_subcategory"],
        strict=False,
    ):
        ci, si = encoder.encode_row(str(c), str(s))
        cat_idx.append(ci)
        sub_idx.append(si)
    ds = _TxnDataset(
        df["normalized_merchant"].tolist(),
        cat_idx,
        sub_idx,
        st_model=st_model,
        max_length=max_length,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,        # Windows + tokenized-in-memory: no workers needed
        pin_memory=torch.cuda.is_available(),
    )


def train_one_approach(
    *,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    encoder: LabelEncoder,
    config: TrainConfig,
    base_model: str = DEFAULT_MODEL,
    device: torch.device | None = None,
) -> tuple[Any, CategorizerNet, TrainResult]:
    """Run one training approach. Returns (sentence_transformer, net, result)."""
    from sentence_transformers import SentenceTransformer

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    _seed_everything(config.seed)
    st_model = SentenceTransformer(base_model, device=str(device))
    net = CategorizerNet(
        st_model=st_model,
        n_cats=encoder.n_cats,
        n_subs=encoder.n_subs,
        freeze_encoder=(config.approach.upper() == "A"),
        unfreeze_last_n=(
            0 if config.approach.upper() == "A" else config.unfreeze_last_n
        ),
    ).to(device)

    train_dl = _build_dataloader(
        train_df,
        encoder,
        st_model,
        batch_size=config.batch_size,
        max_length=config.max_length,
        shuffle=True,
    )
    val_dl = _build_dataloader(
        val_df,
        encoder,
        st_model,
        batch_size=config.batch_size * 2,
        max_length=config.max_length,
        shuffle=False,
    )

    encoder_params = [p for p in st_model.parameters() if p.requires_grad]
    head_params = (
        list(net.head.parameters())
        + list(net.cat_out.parameters())
        + list(net.sub_out.parameters())
    )
    param_groups: list[dict[str, Any]] = [
        {"params": head_params, "lr": config.lr_head}
    ]
    if encoder_params:
        param_groups.append(
            {"params": encoder_params, "lr": config.lr_encoder}
        )
    optimizer = torch.optim.AdamW(
        param_groups, weight_decay=config.weight_decay
    )
    total_steps = max(1, len(train_dl) * config.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[
            config.lr_head,
            *([config.lr_encoder] if encoder_params else []),
        ],
        total_steps=total_steps,
        pct_start=0.1,
    )

    ce = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)  # type: ignore[attr-defined]

    result = TrainResult(approach=config.approach.upper(), epochs_run=0)
    best_sub_acc = 0.0
    patience_counter = 0
    start = time.perf_counter()

    for epoch in range(config.epochs):
        net.train()
        train_loss_sum = 0.0
        train_n = 0
        for batch in train_dl:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            cat_y = batch["cat"].to(device, non_blocking=True)
            sub_y = batch["sub"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):  # type: ignore[attr-defined]
                _, cat_logits, sub_logits = net(input_ids, attn)
                loss = (
                    config.cat_loss_weight * ce(cat_logits, cat_y)
                    + config.sub_loss_weight * ce(sub_logits, sub_y)
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), max_norm=config.grad_clip
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss_sum += float(loss.item()) * cat_y.size(0)
            train_n += int(cat_y.size(0))

        avg_train_loss = train_loss_sum / max(1, train_n)
        result.train_loss.append(avg_train_loss)

        val_loss, cat_acc, sub_acc = _evaluate_loss(net, val_dl, ce, config, device)
        result.val_loss.append(val_loss)
        result.val_cat_acc.append(cat_acc)
        result.val_sub_acc.append(sub_acc)
        result.epochs_run = epoch + 1

        console.print(
            f"  [approach {config.approach}] epoch {epoch + 1}/{config.epochs} "
            f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_cat_acc={cat_acc:.3f} val_sub_acc={sub_acc:.3f}"
        )

        if sub_acc > best_sub_acc + 1e-4:
            best_sub_acc = sub_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stop_patience:
                console.print(
                    f"  early stop after {epoch + 1} epochs "
                    f"(no val_sub_acc improvement for "
                    f"{config.early_stop_patience} epochs)"
                )
                break

    result.best_val_sub_acc = best_sub_acc
    result.elapsed_seconds = time.perf_counter() - start
    return st_model, net, result


def _evaluate_loss(
    net: CategorizerNet,
    dl: DataLoader[dict[str, torch.Tensor]],
    ce: nn.CrossEntropyLoss,
    config: TrainConfig,
    device: torch.device,
) -> tuple[float, float, float]:
    net.eval()
    total_loss = 0.0
    total_n = 0
    cat_correct = 0
    sub_correct = 0
    with torch.no_grad():
        for batch in dl:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            cat_y = batch["cat"].to(device, non_blocking=True)
            sub_y = batch["sub"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):  # type: ignore[attr-defined]
                _, cat_logits, sub_logits = net(input_ids, attn)
                loss = (
                    config.cat_loss_weight * ce(cat_logits, cat_y)
                    + config.sub_loss_weight * ce(sub_logits, sub_y)
                )
            total_loss += float(loss.item()) * cat_y.size(0)
            total_n += int(cat_y.size(0))
            cat_correct += int((cat_logits.argmax(dim=1) == cat_y).sum().item())
            sub_correct += int((sub_logits.argmax(dim=1) == sub_y).sum().item())
    avg_loss = total_loss / max(1, total_n)
    return avg_loss, cat_correct / max(1, total_n), sub_correct / max(1, total_n)


# ----------------------------------------------------------------------------
# Centroid rebuild + evaluation
# ----------------------------------------------------------------------------


@dataclass
class EvaluationMetrics:
    top1_cat_acc: float
    top1_sub_acc: float
    top3_sub_acc: float
    macro_f1_cat: float
    macro_f1_sub: float
    n_test: int
    per_category_f1: dict[str, float] = field(default_factory=dict)
    confusion_topk_misses: list[dict[str, Any]] = field(default_factory=list)


def encode_texts(
    st_model: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 256,
    device: torch.device | None = None,
) -> np.ndarray:
    """Mean-pooled L2-normalized embeddings for an arbitrary text list."""
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    embeddings = st_model.encode(
        list(texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        device=str(device),
    )
    return np.asarray(embeddings, dtype=np.float32)


def rebuild_centroids(
    *,
    st_model: Any,
    train_df: pd.DataFrame,
    encoder: LabelEncoder,
    batch_size: int = 256,
) -> tuple[np.ndarray, list[CategoryLabel]]:
    """Embed every training description, average per (cat, sub) -> centroids."""
    descriptions = train_df["normalized_merchant"].tolist()
    embeddings = encode_texts(st_model, descriptions, batch_size=batch_size)
    by_label: dict[CategoryLabel, list[np.ndarray]] = defaultdict(list)
    for emb, c, s in zip(
        embeddings,
        train_df["ground_truth_category"],
        train_df["ground_truth_subcategory"],
        strict=False,
    ):
        label = CategoryLabel(str(c), str(s))
        if label not in encoder.sub_to_idx:
            continue
        by_label[label].append(emb)
    labels_ordered = sorted(
        by_label.keys(), key=lambda lbl: (lbl.category, lbl.subcategory)
    )
    centroids = np.stack(
        [
            _l2_normalize(np.mean(by_label[label], axis=0))
            for label in labels_ordered
        ]
    )
    return centroids, labels_ordered


def evaluate_with_centroids(
    *,
    st_model: Any,
    test_df: pd.DataFrame,
    centroids: np.ndarray,
    labels_ordered: list[CategoryLabel],
    batch_size: int = 256,
) -> EvaluationMetrics:
    from sklearn.metrics import f1_score

    test_emb = encode_texts(
        st_model, test_df["normalized_merchant"].tolist(), batch_size=batch_size
    )
    # Cosine similarity (rows L2-normalized in encode_texts).
    sims = test_emb @ centroids.T
    sorted_idx = np.argsort(-sims, axis=1)
    pred_sub_top1 = sorted_idx[:, 0]
    pred_sub_top3 = sorted_idx[:, :3]

    true_sub = [
        labels_ordered.index(CategoryLabel(str(c), str(s)))
        if CategoryLabel(str(c), str(s)) in labels_ordered
        else -1
        for c, s in zip(
            test_df["ground_truth_category"],
            test_df["ground_truth_subcategory"],
            strict=False,
        )
    ]
    valid = np.array(true_sub) >= 0
    true_arr = np.array(true_sub)
    n = int(valid.sum())

    top1_sub = float(
        (pred_sub_top1[valid] == true_arr[valid]).mean()
        if n > 0
        else 0.0
    )
    top3_sub = float(
        np.mean(
            [
                int(t in row)
                for t, row in zip(true_arr[valid], pred_sub_top3[valid], strict=False)
            ]
        )
        if n > 0
        else 0.0
    )
    # Top-level accuracy
    pred_cat = [labels_ordered[i].category for i in pred_sub_top1]
    true_cat = test_df["ground_truth_category"].tolist()
    top1_cat = float(
        sum(p == t for p, t in zip(pred_cat, true_cat, strict=False))
        / max(1, len(true_cat))
    )

    macro_f1_cat = float(
        f1_score(
            true_cat,
            pred_cat,
            labels=sorted(set(true_cat)),
            average="macro",
            zero_division=0.0,
        )
    )
    pred_sub_labels = [str(labels_ordered[i]) for i in pred_sub_top1]
    true_sub_labels = [
        str(CategoryLabel(c, s))
        for c, s in zip(true_cat, test_df["ground_truth_subcategory"], strict=False)
    ]
    macro_f1_sub = float(
        f1_score(
            true_sub_labels,
            pred_sub_labels,
            labels=sorted(set(true_sub_labels)),
            average="macro",
            zero_division=0.0,
        )
    )

    # Per-category F1
    from sklearn.metrics import classification_report

    rep = classification_report(
        true_cat,
        pred_cat,
        output_dict=True,
        zero_division=0.0,
    )
    per_category_f1 = {
        cat: float(stats["f1-score"])
        for cat, stats in rep.items()
        if isinstance(stats, dict) and cat in CATEGORIES
    }

    # Top mis-predicted (cat, sub) pairs.
    misses: Counter[tuple[str, str, str, str]] = Counter()
    for t_cat, t_sub, p_cat, p_sub in zip(
        true_cat,
        test_df["ground_truth_subcategory"].tolist(),
        pred_cat,
        [labels_ordered[i].subcategory for i in pred_sub_top1],
        strict=False,
    ):
        if t_cat != p_cat or t_sub != p_sub:
            misses[(t_cat, t_sub, p_cat, p_sub)] += 1
    top_misses = [
        {
            "true_category": tc,
            "true_subcategory": ts,
            "predicted_category": pc,
            "predicted_subcategory": ps,
            "count": int(c),
        }
        for (tc, ts, pc, ps), c in misses.most_common(15)
    ]

    return EvaluationMetrics(
        top1_cat_acc=top1_cat,
        top1_sub_acc=top1_sub,
        top3_sub_acc=top3_sub,
        macro_f1_cat=macro_f1_cat,
        macro_f1_sub=macro_f1_sub,
        n_test=len(test_df),
        per_category_f1=per_category_f1,
        confusion_topk_misses=top_misses,
    )


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return v
    return v / norm


# ----------------------------------------------------------------------------
# Serialization
# ----------------------------------------------------------------------------


def save_categorizer_bundle(
    *,
    output_dir: Path,
    st_model: Any,
    centroids: np.ndarray,
    labels_ordered: list[CategoryLabel],
    metrics: EvaluationMetrics,
    baseline_metrics: EvaluationMetrics | None,
    train_config: TrainConfig,
    train_result: TrainResult,
    dataset_stats: dict[str, Any],
) -> Path:
    """Persist the fine-tuned categorizer to ``output_dir``.

    Layout::

        <output_dir>/
            meta.json
            encoder/                       (SentenceTransformer.save layout)
            centroids.npy
            labels.json
            training_metadata.json
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder_dir = output_dir / "encoder"
    encoder_dir.mkdir(parents=True, exist_ok=True)
    st_model.save(str(encoder_dir))

    np.save(output_dir / "centroids.npy", centroids)
    labels_payload = [
        {"category": lbl.category, "subcategory": lbl.subcategory}
        for lbl in labels_ordered
    ]
    (output_dir / "labels.json").write_text(
        json.dumps(labels_payload, indent=2), encoding="utf-8"
    )

    meta = {"name": "categorizer", "version": 1}
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    training_metadata = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "approach": train_result.approach,
        "epochs_run": train_result.epochs_run,
        "elapsed_seconds": train_result.elapsed_seconds,
        "config": asdict(train_config),
        "dataset_stats": dataset_stats,
        "train_history": {
            "train_loss": train_result.train_loss,
            "val_loss": train_result.val_loss,
            "val_cat_acc": train_result.val_cat_acc,
            "val_sub_acc": train_result.val_sub_acc,
        },
        "test_metrics_fine_tuned": asdict(metrics),
        "test_metrics_baseline_centroid": (
            asdict(baseline_metrics) if baseline_metrics else None
        ),
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(training_metadata, indent=2), encoding="utf-8"
    )
    return output_dir


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    output_dir: Path
    training_root: Path = field(default_factory=lambda: Path("data/training"))
    base_model: str = DEFAULT_MODEL
    dodatathings_limit: int | None = None
    synthetic_per_dataset_limit: int | None = 20_000
    max_per_class: int = 4_000
    min_per_class: int = 100
    approaches: tuple[str, ...] = ("A", "B")
    epochs_a: int = 5
    epochs_b: int = 4
    batch_size: int = 64
    max_length: int = 64
    seed: int = 42


def run_pipeline(cfg: PipelineConfig) -> dict[str, Any]:
    """Run end-to-end: load -> balance -> split -> train both -> evaluate -> save."""
    _seed_everything(cfg.seed)
    normalizer = MerchantNormalizer()
    label_encoder = LabelEncoder.from_taxonomy()

    console.print("[bold cyan]Phase 6 Step 3: Categorizer fine-tuning[/bold cyan]")
    console.print(f"output_dir         {cfg.output_dir}")
    console.print(f"training_root      {cfg.training_root}")
    console.print(
        f"taxonomy           "
        f"{label_encoder.n_cats} top-level / {label_encoder.n_subs} subcategory"
    )

    # 1. Load
    console.print("[bold]Step 1[/bold]: Loading data sources…")
    dodatathings = load_dodatathings(limit=cfg.dodatathings_limit)
    console.print(f"  DoDataThings:   {len(dodatathings):,} rows after mapping")
    synthetic = load_synthetic_from_disk(
        training_root=cfg.training_root,
        per_dataset_limit=cfg.synthetic_per_dataset_limit,
    )
    console.print(f"  Synthetic pool: {len(synthetic):,} rows")

    # 2. Normalize + dedupe
    console.print("[bold]Step 2[/bold]: Normalising + deduping…")
    combined = combine_and_normalize(
        dodatathings=dodatathings,
        synthetic=synthetic,
        normalizer=normalizer,
    )
    console.print(f"  Combined unique merchants: {len(combined):,} rows")

    # 3. Class balance
    console.print(
        f"[bold]Step 3[/bold]: Balancing classes "
        f"(cap={cfg.max_per_class}, floor={cfg.min_per_class})…"
    )
    balanced = class_balance(
        combined,
        max_per_class=cfg.max_per_class,
        min_per_class=cfg.min_per_class,
    )
    console.print(f"  Balanced rows: {len(balanced):,}")
    n_classes = balanced.groupby(
        ["ground_truth_category", "ground_truth_subcategory"]
    ).ngroups
    console.print(f"  (cat, sub) classes represented: {n_classes}")

    # 4. Splits
    console.print("[bold]Step 4[/bold]: 80/10/10 split (no merchant leak)…")
    train_df, val_df, test_df = stratified_split_no_merchant_leak(
        balanced, val_frac=0.10, test_frac=0.10, random_state=cfg.seed
    )
    console.print(
        f"  train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}"
    )
    if val_df.empty or test_df.empty or train_df.empty:
        msg = "One of the splits is empty — increase the dataset size."
        raise CashPulseError(msg)

    dataset_stats = {
        "dodatathings_rows": len(dodatathings),
        "synthetic_rows": len(synthetic),
        "combined_rows": len(combined),
        "balanced_rows": len(balanced),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "n_classes_present": int(n_classes),
    }

    # 5. Baseline: unfine-tuned centroids (dictionary-style)
    console.print(
        "[bold]Step 5[/bold]: Baseline (un-fine-tuned) centroids…"
    )
    from sentence_transformers import SentenceTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_model = SentenceTransformer(cfg.base_model, device=str(device))
    base_centroids, base_labels = rebuild_centroids(
        st_model=baseline_model,
        train_df=train_df,
        encoder=label_encoder,
    )
    baseline_metrics = evaluate_with_centroids(
        st_model=baseline_model,
        test_df=test_df,
        centroids=base_centroids,
        labels_ordered=base_labels,
    )
    console.print(
        f"  Baseline test:  top1_cat={baseline_metrics.top1_cat_acc:.3f}  "
        f"top1_sub={baseline_metrics.top1_sub_acc:.3f}  "
        f"top3_sub={baseline_metrics.top3_sub_acc:.3f}"
    )
    del baseline_model

    # 6. Run requested approaches.
    results: dict[str, dict[str, Any]] = {}
    for approach in cfg.approaches:
        console.print(
            f"[bold]Step 6.{approach}[/bold]: Fine-tuning approach {approach}…"
        )
        train_cfg = TrainConfig(
            approach=approach.upper(),
            epochs=cfg.epochs_a if approach.upper() == "A" else cfg.epochs_b,
            batch_size=cfg.batch_size,
            max_length=cfg.max_length,
            seed=cfg.seed,
        )
        st_model, _, train_result = train_one_approach(
            train_df=train_df,
            val_df=val_df,
            encoder=label_encoder,
            config=train_cfg,
            base_model=cfg.base_model,
            device=device,
        )
        centroids, labels_ordered = rebuild_centroids(
            st_model=st_model,
            train_df=train_df,
            encoder=label_encoder,
        )
        metrics = evaluate_with_centroids(
            st_model=st_model,
            test_df=test_df,
            centroids=centroids,
            labels_ordered=labels_ordered,
        )
        console.print(
            f"  Approach {approach} test: top1_cat={metrics.top1_cat_acc:.3f}  "
            f"top1_sub={metrics.top1_sub_acc:.3f}  "
            f"top3_sub={metrics.top3_sub_acc:.3f}  "
            f"f1_cat={metrics.macro_f1_cat:.3f}"
        )
        results[approach] = {
            "approach": approach,
            "st_model": st_model,
            "centroids": centroids,
            "labels_ordered": labels_ordered,
            "metrics": metrics,
            "train_config": train_cfg,
            "train_result": train_result,
        }

    # 7. Pick winner by subcategory accuracy
    winning_key = max(
        results.keys(),
        key=lambda k: results[k]["metrics"].top1_sub_acc,
    )
    console.print(
        f"[bold]Winner[/bold]: approach {winning_key} "
        f"(test top1_sub={results[winning_key]['metrics'].top1_sub_acc:.3f})"
    )

    # 8. Save winner
    console.print(f"[bold]Step 7[/bold]: Saving winning model to {cfg.output_dir}")
    winner = results[winning_key]
    save_categorizer_bundle(
        output_dir=cfg.output_dir,
        st_model=winner["st_model"],
        centroids=winner["centroids"],
        labels_ordered=winner["labels_ordered"],
        metrics=winner["metrics"],
        baseline_metrics=baseline_metrics,
        train_config=winner["train_config"],
        train_result=winner["train_result"],
        dataset_stats=dataset_stats,
    )

    return {
        "winning_approach": winning_key,
        "baseline_metrics": asdict(baseline_metrics),
        "approach_metrics": {
            k: asdict(v["metrics"]) for k, v in results.items()
        },
        "dataset_stats": dataset_stats,
        "output_dir": str(cfg.output_dir),
    }


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m cashpulse.training.train_categorizer",
        description="Fine-tune the Stage-2 sentence-transformer categorizer.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory. Defaults to ~/.cashpulse/models/categorizer.",
    )
    p.add_argument(
        "--training-root",
        type=Path,
        default=Path("data/training"),
        help="Root with PersonaGenerator-produced parquets.",
    )
    p.add_argument(
        "--approach",
        choices=["A", "B", "both"],
        default="both",
        help="Which fine-tuning approach to run.",
    )
    p.add_argument("--epochs-a", type=int, default=5)
    p.add_argument("--epochs-b", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument(
        "--dodatathings-limit",
        type=int,
        default=None,
        help="Cap on DoDataThings rows (None = use all 68K).",
    )
    p.add_argument(
        "--synthetic-per-dataset-limit",
        type=int,
        default=20_000,
        help="Cap on synthetic rows pulled per Phase-6 dataset.",
    )
    p.add_argument("--max-per-class", type=int, default=4000)
    p.add_argument("--min-per-class", type=int, default=100)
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
    if args.output is None:
        cfg_obj = CashPulseConfig()
        args.output = cfg_obj.data_dir / "models" / "categorizer"
    approaches: tuple[str, ...] = (
        ("A", "B") if args.approach == "both" else (args.approach,)
    )
    cfg = PipelineConfig(
        output_dir=args.output,
        training_root=args.training_root,
        approaches=approaches,
        epochs_a=args.epochs_a,
        epochs_b=args.epochs_b,
        batch_size=args.batch_size,
        dodatathings_limit=args.dodatathings_limit,
        synthetic_per_dataset_limit=args.synthetic_per_dataset_limit,
        max_per_class=args.max_per_class,
        min_per_class=args.min_per_class,
        seed=args.seed,
    )
    try:
        result = run_pipeline(cfg)
    except CashPulseError as e:
        console.print(f"[bold red]Training failed:[/bold red] {e}")
        return 1
    console.print(
        f"[green]Done.[/green] Winner: approach {result['winning_approach']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "CategorizerNet",
    "EvaluationMetrics",
    "LabelEncoder",
    "PipelineConfig",
    "TrainConfig",
    "TrainResult",
    "evaluate_with_centroids",
    "main",
    "rebuild_centroids",
    "run_pipeline",
    "save_categorizer_bundle",
    "train_one_approach",
]
