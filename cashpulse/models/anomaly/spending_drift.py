"""Spending-drift detector — autoencoder reconstruction error.

The architecture spec says:

    Input: 30-day category spend vector (N categories)
    Encoder: [N] -> [64] -> [32] -> [16] (latent)
    Decoder: [16] -> [32] -> [64] -> [N]
    Training: On first 6 months of data (establish "normal")
    Inference: Reconstruction error per category
    Alert: If reconstruction error for category X exceeds 2σ above
           historical mean → "spending drift detected"

We compute the input vector by rolling the user's per-category spending
into 30-day windows, then training an MLP autoencoder to reconstruct
them. After training, any category whose reconstruction error is more
than ``sigma_threshold`` standard deviations above its historical mean
gets flagged.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from cashpulse.categorize.taxonomy import CATEGORIES
from cashpulse.exceptions import CashPulseError
from cashpulse.models.base import CashPulseModel, ModelLoadError

logger = logging.getLogger(__name__)


DEFAULT_CATEGORIES: tuple[str, ...] = tuple(CATEGORIES.keys())


@dataclass(frozen=True, slots=True)
class SpendingDriftAlert:
    """One drift event flagged by the autoencoder.

    Attributes:
        category: The top-level category whose reconstruction error
            spiked.
        observed_amount: Dollar amount spent in the 30-day window.
        baseline_mean: Historical mean reconstruction error for the
            category.
        baseline_std: Historical std of reconstruction error.
        error: Latest reconstruction error.
        sigma: How many σ above the baseline the error landed.
        detected_at: Date this alert was raised.
        message: Human-readable summary.
    """

    category: str
    observed_amount: float
    baseline_mean: float
    baseline_std: float
    error: float
    sigma: float
    detected_at: date
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


class _AutoEncoder(nn.Module):
    """Plain MLP autoencoder used by :class:`SpendingDriftDetector`."""

    def __init__(
        self, n_features: int, hidden_dims: tuple[int, ...], latent_dim: int
    ) -> None:
        super().__init__()
        encoder_layers: list[nn.Module] = []
        prev = n_features
        for h in hidden_dims:
            encoder_layers.append(nn.Linear(prev, h))
            encoder_layers.append(nn.ReLU())
            prev = h
        encoder_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev, h))
            decoder_layers.append(nn.ReLU())
            prev = h
        decoder_layers.append(nn.Linear(prev, n_features))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = self.decoder(self.encoder(x))
        return result


class SpendingDriftDetector(CashPulseModel):
    """Autoencoder-based spending-drift anomaly detector.

    Args:
        categories: Ordered list of categories the model expects as
            features. Defaults to the top-level CashPulse taxonomy.
        window_days: Width of the rolling spend window. Defaults to 30.
        hidden_dims: Hidden-layer sizes for the encoder. Decoder mirrors
            this. Defaults to ``(64, 32)`` per the architecture spec.
        latent_dim: Bottleneck size. Defaults to 16.
        epochs: Number of training epochs.
        lr: Adam learning rate.
        batch_size: Training mini-batch size.
        sigma_threshold: Above this many σ of reconstruction error a
            category is flagged.
        random_state: PyTorch seed for reproducibility.
    """

    name: ClassVar[str] = "spending-drift"
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        categories: tuple[str, ...] = DEFAULT_CATEGORIES,
        window_days: int = 30,
        hidden_dims: tuple[int, ...] = (64, 32),
        latent_dim: int = 16,
        epochs: int = 200,
        lr: float = 1e-3,
        batch_size: int = 16,
        sigma_threshold: float = 2.0,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        if window_days < 7:
            raise ValueError("window_days must be >= 7")
        self.categories = tuple(categories)
        self.window_days = int(window_days)
        self.hidden_dims = tuple(hidden_dims)
        self.latent_dim = int(latent_dim)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.sigma_threshold = float(sigma_threshold)
        self.random_state = int(random_state)

        self._model: _AutoEncoder | None = None
        # Per-category training-set mean / std of reconstruction error.
        self._per_cat_mean_error: np.ndarray | None = None
        self._per_cat_std_error: np.ndarray | None = None
        # Feature scaler: divide each window by max-of-window-amount so
        # the autoencoder sees fractions per category. Avoids the model
        # learning the wrong thing when the user simply spends more.
        self._scale_max: float = 1.0

    # ------------------------------------------------------------------
    # Feature building
    # ------------------------------------------------------------------

    def _build_windows(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Build the (date, category) → 30-day-rolling-spend matrix."""
        required = {"date", "amount", "category"}
        missing = required - set(transactions.columns)
        if missing:
            msg = f"transactions is missing columns: {sorted(missing)}"
            raise ValueError(msg)
        df = transactions.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        outflows = df.loc[df["amount"] < 0].copy()
        if outflows.empty:
            return pd.DataFrame(columns=list(self.categories))
        outflows["spend"] = -outflows["amount"].astype("float64")
        outflows = outflows.dropna(subset=["category"])

        per_day = (
            outflows.groupby([outflows["date"], "category"])["spend"]
            .sum()
            .unstack(fill_value=0)  # type: ignore[call-overload]
            .astype("float64")
        )
        # Ensure every category column is present.
        for cat in self.categories:
            if cat not in per_day.columns:
                per_day[cat] = 0.0
        per_day = per_day[list(self.categories)]
        # Reindex to a continuous date range.
        full_index = pd.date_range(per_day.index.min(), per_day.index.max(), freq="D")
        per_day = per_day.reindex(full_index, fill_value=0.0).rename_axis("date")
        rolling = per_day.rolling(self.window_days, min_periods=1).sum()
        return rolling

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, transactions: pd.DataFrame) -> SpendingDriftDetector:
        """Train the autoencoder and record per-category baselines."""
        windows = self._build_windows(transactions)
        if windows.empty or len(windows) < self.window_days:
            msg = (
                f"Need at least {self.window_days} days of categorised "
                "outflows to fit"
            )
            raise CashPulseError(msg)

        x = windows.to_numpy(dtype=np.float64)
        scale = float(x.max()) if x.max() > 0 else 1.0
        x_scaled = x / scale
        self._scale_max = scale

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        n_features = x_scaled.shape[1]
        model = _AutoEncoder(
            n_features=n_features,
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
        )
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
        n = x_tensor.shape[0]
        for epoch in range(self.epochs):
            indices = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                batch = x_tensor[batch_idx]
                optimizer.zero_grad()
                recon = model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                optimizer.step()
            if epoch % 50 == 0:
                logger.debug(
                    "Spending drift epoch %d loss=%.4f", epoch, loss.item()
                )

        model.eval()
        with torch.no_grad():
            recon = model(x_tensor).numpy()
        errors = np.abs(recon - x_scaled)  # shape (n, n_features)

        self._model = model
        self._per_cat_mean_error = errors.mean(axis=0)
        self._per_cat_std_error = errors.std(axis=0) + 1e-6
        self._mark_fitted()
        logger.info(
            "Fit spending-drift autoencoder on %d windows (%d categories)",
            n,
            n_features,
        )
        return self

    # ------------------------------------------------------------------
    # Detect
    # ------------------------------------------------------------------

    def detect(
        self,
        transactions: pd.DataFrame,
        *,
        as_of: date | None = None,
    ) -> list[SpendingDriftAlert]:
        """Flag categories whose recent error exceeds the σ threshold.

        Args:
            transactions: Same schema as ``fit``.
            as_of: Which day's 30-day window to evaluate. Defaults to the
                most recent day in ``transactions``.

        Returns:
            Alerts sorted by descending σ.
        """
        self._require_fitted()
        if (
            self._model is None
            or self._per_cat_mean_error is None
            or self._per_cat_std_error is None
        ):  # pragma: no cover
            msg = "Detector missing internal state"
            raise CashPulseError(msg)

        windows = self._build_windows(transactions)
        if windows.empty:
            return []
        if as_of is None:
            as_of = windows.index.max().date()
        target_ts = pd.Timestamp(as_of)
        if target_ts not in windows.index:
            return []
        row = windows.loc[target_ts]
        x = row.to_numpy(dtype=np.float64) / self._scale_max
        x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        self._model.eval()
        with torch.no_grad():
            recon = self._model(x_tensor).numpy().flatten()
        errors = np.abs(recon - x)

        # Per-category σ above the baseline.
        sigmas = (errors - self._per_cat_mean_error) / self._per_cat_std_error
        alerts: list[SpendingDriftAlert] = []
        for i, cat in enumerate(self.categories):
            sigma = float(sigmas[i])
            if sigma < self.sigma_threshold:
                continue
            observed_amount = float(row[cat])
            alerts.append(
                SpendingDriftAlert(
                    category=cat,
                    observed_amount=observed_amount,
                    baseline_mean=float(self._per_cat_mean_error[i]),
                    baseline_std=float(self._per_cat_std_error[i]),
                    error=float(errors[i]),
                    sigma=sigma,
                    detected_at=as_of,
                    message=(
                        f"{cat} reconstruction error is {sigma:.1f} sigma "
                        f"above baseline "
                        f"(30-day spend ${observed_amount:,.2f})."
                    ),
                    metadata={"recon": float(recon[i] * self._scale_max)},
                )
            )
        alerts.sort(key=lambda a: a.sigma, reverse=True)
        return alerts

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        self._require_fitted()
        if (
            self._model is None
            or self._per_cat_mean_error is None
            or self._per_cat_std_error is None
        ):  # pragma: no cover
            msg = "Detector missing internal state"
            raise CashPulseError(msg)
        self._prepare_save_dir(path)
        torch.save(self._model.state_dict(), path / "weights.pt")
        np.save(path / "mean_error.npy", self._per_cat_mean_error)
        np.save(path / "std_error.npy", self._per_cat_std_error)
        (path / "config.json").write_text(
            json.dumps(
                {
                    "categories": list(self.categories),
                    "window_days": self.window_days,
                    "hidden_dims": list(self.hidden_dims),
                    "latent_dim": self.latent_dim,
                    "epochs": self.epochs,
                    "lr": self.lr,
                    "batch_size": self.batch_size,
                    "sigma_threshold": self.sigma_threshold,
                    "random_state": self.random_state,
                    "scale_max": self._scale_max,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> SpendingDriftDetector:
        cls._validate_meta(path)
        config_path = path / "config.json"
        if not config_path.exists():
            msg = f"Missing config.json in {path}"
            raise ModelLoadError(msg)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        instance = cls(
            categories=tuple(config["categories"]),
            window_days=int(config["window_days"]),
            hidden_dims=tuple(config["hidden_dims"]),
            latent_dim=int(config["latent_dim"]),
            epochs=int(config["epochs"]),
            lr=float(config["lr"]),
            batch_size=int(config["batch_size"]),
            sigma_threshold=float(config["sigma_threshold"]),
            random_state=int(config["random_state"]),
        )
        instance._scale_max = float(config["scale_max"])
        instance._per_cat_mean_error = np.load(path / "mean_error.npy")
        instance._per_cat_std_error = np.load(path / "std_error.npy")
        model = _AutoEncoder(
            n_features=len(instance.categories),
            hidden_dims=instance.hidden_dims,
            latent_dim=instance.latent_dim,
        )
        state_dict = torch.load(
            path / "weights.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state_dict)
        model.eval()
        instance._model = model
        instance._mark_fitted()
        return instance


__all__ = ["SpendingDriftAlert", "SpendingDriftDetector"]
