"""LSTM-Transformer cash-flow forecaster.

Architecture (faithful to the spec):

    Input: ``lookback_days`` of (calendar + continuous) feature vectors
      → Temporal embedding (per-calendar-field learned embeddings) +
        continuous-feature projection.
      → 2-layer LSTM encoder (default 128 hidden units).
      → Multi-Head Self-Attention (default 4 heads) over the LSTM outputs.
      → Pooled context → MLP prediction heads:
          * Point head: ``horizon_days`` daily values.
          * Quantile head: lower / upper bands at configured quantiles.

The model is trained with a combined MSE (point) + pinball (quantile) loss.

Training works directly off the per-day feature frame produced by Phase 3
(:class:`~cashpulse.features.RollingFeaturizer`). Two calendar features —
``day_of_week`` and ``day_of_month`` — are required because they're what
the temporal-embedding layer is built around. Other numeric columns are
optional and fed through a single linear projection.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from cashpulse.exceptions import CashPulseError
from cashpulse.models.base import CashPulseModel, ModelLoadError
from cashpulse.models.forecaster.prophet_xgb import ForecastResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Vocab:
    """Tiny vocab struct for calendar features (size + embed dim)."""

    day_of_week: int = 7
    day_of_month: int = 32  # 1-31, with 0 as a padding slot
    week_of_year: int = 54  # 1-53
    month: int = 13  # 1-12


class _TemporalEmbedding(nn.Module):
    """Learned embeddings for the four calendar features in the spec."""

    def __init__(self, vocab: _Vocab, embed_dim: int) -> None:
        super().__init__()
        self.day_of_week = nn.Embedding(vocab.day_of_week, embed_dim)
        self.day_of_month = nn.Embedding(vocab.day_of_month, embed_dim)
        self.week_of_year = nn.Embedding(vocab.week_of_year, embed_dim)
        self.month = nn.Embedding(vocab.month, embed_dim)

    def forward(self, calendar: torch.Tensor) -> torch.Tensor:
        """``calendar`` shape: ``(B, T, 4)`` int64."""
        dow = self.day_of_week(calendar[..., 0])
        dom = self.day_of_month(calendar[..., 1])
        woy = self.week_of_year(calendar[..., 2])
        mon = self.month(calendar[..., 3])
        return torch.cat([dow, dom, woy, mon], dim=-1)


class _LSTMTransformerNet(nn.Module):
    """LSTM encoder → multi-head attention → forecast heads."""

    def __init__(
        self,
        *,
        n_continuous: int,
        embed_dim: int,
        lstm_hidden: int,
        lstm_layers: int,
        attn_heads: int,
        horizon: int,
        n_quantiles: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = _TemporalEmbedding(_Vocab(), embed_dim=embed_dim)
        # Project continuous features into the same dim as embeddings so we
        # can concatenate cleanly.
        self.cont_proj = nn.Linear(n_continuous, embed_dim)
        input_dim = embed_dim * 4 + embed_dim  # 4 calendar embeds + cont
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=lstm_hidden,
            num_heads=attn_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.point_head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, horizon),
        )
        self.quantile_head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, horizon * n_quantiles),
        )
        self.horizon = horizon
        self.n_quantiles = n_quantiles

    def forward(
        self, calendar: torch.Tensor, continuous: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cal_emb = self.embedding(calendar)
        cont_emb = self.cont_proj(continuous)
        x = torch.cat([cal_emb, cont_emb], dim=-1)  # (B, T, F)
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out, need_weights=False)
        # Pool over time with a simple mean — the spec doesn't pin a
        # particular pooling strategy, and mean-pool is robust.
        context = attn_out.mean(dim=1)
        point = self.point_head(context)  # (B, horizon)
        quantiles = self.quantile_head(context)
        quantiles = quantiles.view(-1, self.horizon, self.n_quantiles)
        return point, quantiles


class LSTMTransformerForecaster(CashPulseModel):
    """Primary cash-flow forecaster: LSTM + attention with quantile heads.

    Args:
        target_col: Column to forecast.
        lookback_days: How many days of history each example uses.
            Architecture spec: 90 days.
        horizon_days: How many days into the future to predict.
        continuous_cols: Optional list of continuous feature columns.
            Defaults to ``("rolling_spend_7d", "rolling_spend_14d",
            "rolling_spend_30d", "rolling_income_7d",
            "rolling_income_14d", "rolling_income_30d")`` — falls back
            to whatever subset is present in the input DataFrame.
        lstm_hidden / lstm_layers: LSTM hyperparameters. Spec defaults
            128 / 2.
        attn_heads: Number of attention heads. Spec default 4.
        embed_dim: Per-calendar-field embedding dimension. The total
            temporal embedding is 4× this. Spec calls out a 32-dim total,
            so the per-field dim defaults to 8.
        epochs / lr / batch_size: Training hyperparameters.
        quantiles: Quantiles for the lower / upper bands.
        dropout: Regularisation dropout.
        random_state: PyTorch RNG seed.
    """

    name: ClassVar[str] = "lstm-transformer-forecaster"
    version: ClassVar[int] = 1

    _DEFAULT_CONTINUOUS_COLS: tuple[str, ...] = (
        "rolling_spend_7d",
        "rolling_spend_14d",
        "rolling_spend_30d",
        "rolling_income_7d",
        "rolling_income_14d",
        "rolling_income_30d",
    )

    def __init__(
        self,
        *,
        target_col: str = "daily_net_cashflow",
        lookback_days: int = 90,
        horizon_days: int = 30,
        continuous_cols: Sequence[str] | None = None,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        attn_heads: int = 4,
        embed_dim: int = 8,
        epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 8,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        dropout: float = 0.1,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        if lookback_days < 14:
            raise ValueError("lookback_days must be >= 14")
        if horizon_days < 1:
            raise ValueError("horizon_days must be >= 1")
        if not quantiles or any(q <= 0 or q >= 1 for q in quantiles):
            raise ValueError("quantiles must lie in (0, 1)")
        if lstm_hidden % attn_heads != 0:
            raise ValueError("lstm_hidden must be divisible by attn_heads")
        self.target_col = target_col
        self.lookback_days = int(lookback_days)
        self.horizon_days = int(horizon_days)
        self.continuous_cols = (
            tuple(continuous_cols)
            if continuous_cols is not None
            else self._DEFAULT_CONTINUOUS_COLS
        )
        self.lstm_hidden = int(lstm_hidden)
        self.lstm_layers = int(lstm_layers)
        self.attn_heads = int(attn_heads)
        self.embed_dim = int(embed_dim)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.quantiles = tuple(float(q) for q in sorted(quantiles))
        self.dropout = float(dropout)
        self.random_state = int(random_state)

        self._net: _LSTMTransformerNet | None = None
        self._cont_mean: np.ndarray | None = None
        self._cont_std: np.ndarray | None = None
        self._target_mean: float = 0.0
        self._target_std: float = 1.0
        self._actual_continuous_cols: tuple[str, ...] = ()
        self._history: pd.DataFrame | None = None
        # When True (set by fit_personas), :meth:`predict` normalises using
        # stats from the lookback window only (matching per-window training).
        self._per_persona_normalize: bool = False

    # ------------------------------------------------------------------
    # Input prep
    # ------------------------------------------------------------------

    def _resolve_continuous_cols(self, daily: pd.DataFrame) -> tuple[str, ...]:
        present = [c for c in self.continuous_cols if c in daily.columns]
        if not present:
            present = [
                c
                for c in daily.columns
                if c != self.target_col and pd.api.types.is_numeric_dtype(daily[c])
            ]
        return tuple(present[:8])  # cap to keep parameter count modest

    def _build_features(
        self, daily: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build calendar / continuous / target arrays from the daily frame."""
        if self.target_col not in daily.columns:
            msg = f"target_col {self.target_col!r} not in DataFrame columns"
            raise ValueError(msg)
        df = daily.copy()
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        ds: pd.DatetimeIndex = cast(pd.DatetimeIndex, df.index)
        calendar = np.column_stack(
            [
                ds.day_of_week.to_numpy(),
                ds.day.to_numpy(),
                ds.isocalendar().week.to_numpy(),
                ds.month.to_numpy(),
            ]
        ).astype(np.int64)

        cont_cols = self._resolve_continuous_cols(df)
        continuous = (
            df[list(cont_cols)].to_numpy(dtype=np.float64)
            if cont_cols
            else np.zeros((len(df), 1), dtype=np.float64)
        )
        if not cont_cols:
            cont_cols = ("__zero__",)
        self._actual_continuous_cols = tuple(cont_cols)

        target = df[self.target_col].to_numpy(dtype=np.float64)
        return calendar, continuous, target

    def _windows(
        self,
        calendar: np.ndarray,
        continuous: np.ndarray,
        target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Slide a window of ``lookback + horizon`` rows across the data."""
        n = len(calendar)
        total = self.lookback_days + self.horizon_days
        n_windows = n - total + 1
        if n_windows <= 0:
            msg = (
                f"Need at least {total} rows for one window "
                f"(have {n})"
            )
            raise CashPulseError(msg)
        cals = np.stack(
            [calendar[i : i + self.lookback_days] for i in range(n_windows)]
        )
        conts = np.stack(
            [continuous[i : i + self.lookback_days] for i in range(n_windows)]
        )
        targets = np.stack(
            [
                target[i + self.lookback_days : i + total]
                for i in range(n_windows)
            ]
        )
        return cals, conts, targets

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, daily: pd.DataFrame) -> LSTMTransformerForecaster:
        """Train on the per-day feature frame."""
        calendar, continuous, target = self._build_features(daily)
        cals, conts, targets = self._windows(calendar, continuous, target)

        # Normalise continuous features and the target.
        self._cont_mean = conts.reshape(-1, conts.shape[-1]).mean(axis=0)
        self._cont_std = (
            conts.reshape(-1, conts.shape[-1]).std(axis=0) + 1e-6
        )
        conts_norm = (conts - self._cont_mean) / self._cont_std
        self._target_mean = float(target.mean())
        self._target_std = float(target.std() + 1e-6)
        targets_norm = (targets - self._target_mean) / self._target_std

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        net = _LSTMTransformerNet(
            n_continuous=conts.shape[-1],
            embed_dim=self.embed_dim,
            lstm_hidden=self.lstm_hidden,
            lstm_layers=self.lstm_layers,
            attn_heads=self.attn_heads,
            horizon=self.horizon_days,
            n_quantiles=len(self.quantiles),
            dropout=self.dropout,
        )
        optimizer = optim.Adam(net.parameters(), lr=self.lr)

        cal_t = torch.tensor(cals, dtype=torch.long)
        cont_t = torch.tensor(conts_norm, dtype=torch.float32)
        tgt_t = torch.tensor(targets_norm, dtype=torch.float32)

        n_windows = cal_t.shape[0]
        for _epoch in range(self.epochs):
            indices = rng.permutation(n_windows)
            for start in range(0, n_windows, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                cb = cal_t[batch_idx]
                xb = cont_t[batch_idx]
                yb = tgt_t[batch_idx]
                optimizer.zero_grad()
                point, quants = net(cb, xb)
                loss = _combined_loss(point, quants, yb, self.quantiles)
                loss.backward()  # type: ignore[no-untyped-call]
                optimizer.step()

        self._net = net
        self._history = daily.copy()
        self._mark_fitted()
        return self

    # ------------------------------------------------------------------
    # Multi-persona fit (Phase 6)
    # ------------------------------------------------------------------

    def fit_personas(
        self,
        personas: Sequence[pd.DataFrame],
        *,
        val_personas: Sequence[pd.DataFrame] | None = None,
        epochs: int | None = None,
        max_lr: float | None = None,
        weight_decay: float = 1e-4,
        batch_size: int | None = None,
        grad_clip: float = 1.0,
        early_stop_patience: int = 10,
        device: torch.device | None = None,
        use_amp: bool = True,
        verbose: bool = False,
    ) -> LSTMTransformerForecaster:
        """Train on many personas with per-persona normalisation.

        Each input frame is the daily-feature output of one persona's
        :class:`~cashpulse.features.rolling_features.RollingFeaturizer`.
        Continuous features and the target are z-scored *within* each
        persona (so a high earner's $3K daily spend doesn't dominate the
        loss of a student persona), then all windows are concatenated
        into a single training pool.

        Args:
            personas: One daily-feature DataFrame per training persona.
            val_personas: Held-out personas used for early-stopping signal.
            epochs / max_lr / batch_size: Override the instance defaults
                only for this call. ``None`` keeps the constructor values.
            weight_decay: AdamW L2 penalty.
            grad_clip: Per-step gradient-norm cap.
            early_stop_patience: Epochs without val-loss improvement
                before bailing.
            device: Optional torch device. Defaults to ``cuda`` if
                available.
            use_amp: Mixed-precision training on CUDA.
            verbose: Print per-epoch metrics.

        Returns:
            ``self`` for chaining.
        """
        if not personas:
            raise CashPulseError("fit_personas: need at least one persona")
        n_epochs = int(epochs if epochs is not None else self.epochs)
        bs = int(batch_size if batch_size is not None else self.batch_size)
        lr = float(max_lr if max_lr is not None else self.lr)

        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        torch.manual_seed(self.random_state)

        # 1. Build per-persona windows.
        train_pack = _stack_persona_windows(self, personas)
        cals = train_pack.cals
        conts_norm = train_pack.conts_norm
        targets_norm = train_pack.targets_norm
        target_stds = train_pack.target_stds  # shape (n_personas,)
        n_continuous = conts_norm.shape[-1]

        val_pack = (
            _stack_persona_windows(self, val_personas)
            if val_personas
            else None
        )

        # 2. Pooled stats kept on the instance as a backup; predict()
        # ignores them when per_persona_normalize is True.
        self._cont_mean = np.zeros(n_continuous, dtype=np.float64)
        self._cont_std = np.ones(n_continuous, dtype=np.float64)
        # Pooled target stats from the de-normalised targets for fallback.
        self._target_mean = 0.0
        self._target_std = 1.0
        self._per_persona_normalize = True

        # 3. Build network + optimiser.
        net = _LSTMTransformerNet(
            n_continuous=n_continuous,
            embed_dim=self.embed_dim,
            lstm_hidden=self.lstm_hidden,
            lstm_layers=self.lstm_layers,
            attn_heads=self.attn_heads,
            horizon=self.horizon_days,
            n_quantiles=len(self.quantiles),
            dropout=self.dropout,
        ).to(device)
        optimizer = optim.AdamW(
            net.parameters(), lr=lr, weight_decay=weight_decay
        )
        steps_per_epoch = max(1, (cals.shape[0] + bs - 1) // bs)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            total_steps=steps_per_epoch * n_epochs,
            pct_start=0.1,
        )
        scaler = torch.amp.GradScaler(  # type: ignore[attr-defined]
            "cuda", enabled=use_amp and device.type == "cuda"
        )

        cal_t = torch.tensor(cals, dtype=torch.long, device=device)
        cont_t = torch.tensor(conts_norm, dtype=torch.float32, device=device)
        tgt_t = torch.tensor(targets_norm, dtype=torch.float32, device=device)

        if val_pack is not None:
            val_cal_t = torch.tensor(val_pack.cals, dtype=torch.long, device=device)
            val_cont_t = torch.tensor(
                val_pack.conts_norm, dtype=torch.float32, device=device
            )
            val_tgt_t = torch.tensor(
                val_pack.targets_norm, dtype=torch.float32, device=device
            )
        else:
            val_cal_t = None
            val_cont_t = None
            val_tgt_t = None

        rng = np.random.default_rng(self.random_state)
        n_windows = cal_t.shape[0]
        best_val_loss = float("inf")
        patience_counter = 0
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(n_epochs):
            net.train()
            indices = rng.permutation(n_windows)
            train_loss_sum = 0.0
            seen = 0
            for start in range(0, n_windows, bs):
                batch = indices[start : start + bs]
                cb = cal_t[batch]
                xb = cont_t[batch]
                yb = tgt_t[batch]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(  # type: ignore[attr-defined]
                    "cuda", enabled=use_amp and device.type == "cuda"
                ):
                    point, quants = net(cb, xb)
                    loss = _combined_loss(point, quants, yb, self.quantiles)
                scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                train_loss_sum += float(loss.item()) * cb.shape[0]
                seen += int(cb.shape[0])
            train_loss = train_loss_sum / max(1, seen)

            val_loss: float | None = None
            if (
                val_cal_t is not None
                and val_cont_t is not None
                and val_tgt_t is not None
            ):
                net.eval()
                with (
                    torch.no_grad(),
                    torch.amp.autocast(  # type: ignore[attr-defined]
                        "cuda", enabled=use_amp and device.type == "cuda"
                    ),
                ):
                    point, quants = net(val_cal_t, val_cont_t)
                    v_loss = _combined_loss(
                        point, quants, val_tgt_t, self.quantiles
                    )
                val_loss = float(v_loss.item())

            if verbose:
                msg = (
                    f"epoch {epoch + 1}/{n_epochs} "
                    f"train_loss={train_loss:.4f}"
                )
                if val_loss is not None:
                    msg += f" val_loss={val_loss:.4f}"
                logger.info(msg)

            if val_loss is not None:
                if val_loss + 1e-5 < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {
                        k: v.detach().clone() for k, v in net.state_dict().items()
                    }
                else:
                    patience_counter += 1
                    if patience_counter >= early_stop_patience:
                        if verbose:
                            logger.info(
                                "early stop after %d epochs (no val-loss "
                                "improvement for %d epochs)",
                                epoch + 1,
                                early_stop_patience,
                            )
                        break

        if best_state is not None:
            net.load_state_dict(best_state)
        # Keep a pooled target-std record for inference-time fallback only.
        if len(target_stds) > 0:
            self._target_std = float(np.mean(target_stds))
        self._net = net
        # Preserve a representative history frame so save() / load() keep
        # working — we use the last training persona.
        self._history = personas[-1].copy()
        self._mark_fitted()
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, history: pd.DataFrame | None = None) -> ForecastResult:
        """Forecast ``horizon_days`` ahead from the most recent ``lookback_days``."""
        self._require_fitted()
        if self._net is None or self._history is None:  # pragma: no cover
            msg = "Model missing state"
            raise CashPulseError(msg)
        source = history if history is not None else self._history
        calendar, continuous, target = self._build_features(source)
        if len(calendar) < self.lookback_days:
            msg = f"Need >= {self.lookback_days} rows for prediction"
            raise CashPulseError(msg)
        tail_cal = calendar[-self.lookback_days :]
        tail_cont = continuous[-self.lookback_days :]

        if self._per_persona_normalize:
            # Match fit_personas: normalise each inference window on its own
            # lookback slice, not the full history series.
            tail_target = target[-self.lookback_days :]
            cont_mean = tail_cont.mean(axis=0)
            cont_std = tail_cont.std(axis=0) + 1e-6
            target_mean = float(tail_target.mean())
            target_std = float(tail_target.std() + 1e-6)
        else:
            cont_mean = self._cont_mean
            cont_std = self._cont_std
            target_mean = self._target_mean
            target_std = self._target_std

        tail_cont = (tail_cont - cont_mean) / cont_std

        device = next(self._net.parameters()).device
        cal_t = torch.tensor(tail_cal[None, ...], dtype=torch.long, device=device)
        cont_t = torch.tensor(
            tail_cont[None, ...], dtype=torch.float32, device=device
        )
        self._net.eval()
        with torch.no_grad():
            point, quants = self._net(cal_t, cont_t)
        point = point.cpu().numpy().flatten() * target_std + target_mean
        quants = (
            quants.cpu().numpy().squeeze(0) * target_std + target_mean
        )

        last_date = pd.to_datetime(source.index).max()
        future_dates = pd.date_range(
            last_date + pd.Timedelta(days=1),
            periods=self.horizon_days,
            freq="D",
        )

        # Index quantiles by value so the band columns always come from
        # the correct outputs even if the user passes a non-standard set.
        quantile_lookup = dict(
            zip(self.quantiles, quants.T, strict=True)
        )
        lo = self.quantiles[0]
        hi = self.quantiles[-1]
        median = self.quantiles[(len(self.quantiles) - 1) // 2]
        predictions = pd.DataFrame(
            {
                "yhat": point,
                "yhat_median": quantile_lookup[median],
                "yhat_lower": quantile_lookup[lo],
                "yhat_upper": quantile_lookup[hi],
            },
            index=future_dates,
        )
        predictions.index.name = "date"
        return ForecastResult(
            predictions=predictions,
            history_end=last_date.date(),
            target_col=self.target_col,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        self._require_fitted()
        if (
            self._net is None
            or self._cont_mean is None
            or self._cont_std is None
            or self._history is None
        ):  # pragma: no cover
            msg = "Model missing state"
            raise CashPulseError(msg)
        self._prepare_save_dir(path)
        torch.save(self._net.state_dict(), path / "weights.pt")
        np.save(path / "cont_mean.npy", self._cont_mean)
        np.save(path / "cont_std.npy", self._cont_std)
        self._history.to_parquet(path / "history.parquet")
        config: dict[str, Any] = {
            "target_col": self.target_col,
            "lookback_days": self.lookback_days,
            "horizon_days": self.horizon_days,
            "continuous_cols": list(self.continuous_cols),
            "actual_continuous_cols": list(self._actual_continuous_cols),
            "lstm_hidden": self.lstm_hidden,
            "lstm_layers": self.lstm_layers,
            "attn_heads": self.attn_heads,
            "embed_dim": self.embed_dim,
            "epochs": self.epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "quantiles": list(self.quantiles),
            "dropout": self.dropout,
            "random_state": self.random_state,
            "target_mean": self._target_mean,
            "target_std": self._target_std,
            "per_persona_normalize": self._per_persona_normalize,
        }
        (path / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> LSTMTransformerForecaster:
        cls._validate_meta(path)
        config_path = path / "config.json"
        if not config_path.exists():
            msg = f"Missing config.json in {path}"
            raise ModelLoadError(msg)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        instance = cls(
            target_col=config["target_col"],
            lookback_days=int(config["lookback_days"]),
            horizon_days=int(config["horizon_days"]),
            continuous_cols=tuple(config["continuous_cols"]),
            lstm_hidden=int(config["lstm_hidden"]),
            lstm_layers=int(config["lstm_layers"]),
            attn_heads=int(config["attn_heads"]),
            embed_dim=int(config["embed_dim"]),
            epochs=int(config["epochs"]),
            lr=float(config["lr"]),
            batch_size=int(config["batch_size"]),
            quantiles=tuple(config["quantiles"]),
            dropout=float(config["dropout"]),
            random_state=int(config["random_state"]),
        )
        instance._target_mean = float(config["target_mean"])
        instance._target_std = float(config["target_std"])
        instance._per_persona_normalize = bool(
            config.get("per_persona_normalize", False)
        )
        instance._actual_continuous_cols = tuple(config["actual_continuous_cols"])
        instance._cont_mean = np.load(path / "cont_mean.npy")
        instance._cont_std = np.load(path / "cont_std.npy")

        n_continuous = len(instance._actual_continuous_cols)
        net = _LSTMTransformerNet(
            n_continuous=n_continuous,
            embed_dim=instance.embed_dim,
            lstm_hidden=instance.lstm_hidden,
            lstm_layers=instance.lstm_layers,
            attn_heads=instance.attn_heads,
            horizon=instance.horizon_days,
            n_quantiles=len(instance.quantiles),
            dropout=instance.dropout,
        )
        state_dict = torch.load(
            path / "weights.pt", map_location="cpu", weights_only=True
        )
        net.load_state_dict(state_dict)
        net.eval()
        instance._net = net
        instance._history = pd.read_parquet(path / "history.parquet")
        instance._history.index = pd.to_datetime(instance._history.index)
        instance._mark_fitted()
        return instance


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class _PersonaWindows:
    cals: np.ndarray            # (W, lookback, 4)
    conts_norm: np.ndarray      # (W, lookback, n_cont) z-scored per-persona
    targets_norm: np.ndarray    # (W, horizon) z-scored per-persona
    target_stds: list[float]    # per-persona target std (length n_personas)


def _stack_persona_windows(
    forecaster: LSTMTransformerForecaster,
    personas: Sequence[pd.DataFrame],
) -> _PersonaWindows:
    """Build per-persona normalised windows and stack them for batching."""
    cal_parts: list[np.ndarray] = []
    cont_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    target_stds: list[float] = []
    cont_dim: int | None = None
    for daily in personas:
        try:
            calendar, continuous, target = forecaster._build_features(daily)
        except (ValueError, CashPulseError) as e:  # pragma: no cover
            logger.warning("skipping persona during stacking: %s", e)
            continue
        try:
            cals, conts, targets = forecaster._windows(
                calendar, continuous, target
            )
        except CashPulseError:
            continue
        cont_mean = conts.reshape(-1, conts.shape[-1]).mean(axis=0)
        cont_std = conts.reshape(-1, conts.shape[-1]).std(axis=0) + 1e-6
        conts_norm = (conts - cont_mean) / cont_std
        target_flat = targets.reshape(-1)
        target_mean = float(target_flat.mean())
        target_std = float(target_flat.std() + 1e-6)
        targets_norm = (targets - target_mean) / target_std
        if cont_dim is None:
            cont_dim = conts_norm.shape[-1]
        elif conts_norm.shape[-1] != cont_dim:
            msg = (
                f"persona has {conts_norm.shape[-1]} continuous features "
                f"vs {cont_dim} expected"
            )
            raise CashPulseError(msg)
        cal_parts.append(cals)
        cont_parts.append(conts_norm)
        tgt_parts.append(targets_norm)
        target_stds.append(target_std)
    if not cal_parts:
        raise CashPulseError("no usable persona windows could be built")
    return _PersonaWindows(
        cals=np.concatenate(cal_parts, axis=0),
        conts_norm=np.concatenate(cont_parts, axis=0).astype(np.float32),
        targets_norm=np.concatenate(tgt_parts, axis=0).astype(np.float32),
        target_stds=target_stds,
    )


def _pinball_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    quantile: float,
) -> torch.Tensor:
    diff = targets - preds
    return torch.mean(torch.maximum(quantile * diff, (quantile - 1) * diff))


def _combined_loss(
    point: torch.Tensor,
    quants: torch.Tensor,
    targets: torch.Tensor,
    quantiles: Sequence[float],
) -> torch.Tensor:
    mse = nn.functional.mse_loss(point, targets)
    pinball = torch.zeros_like(mse)
    for i, q in enumerate(quantiles):
        pinball = pinball + _pinball_loss(quants[..., i], targets, q)
    return mse + pinball


__all__ = ["ForecastResult", "LSTMTransformerForecaster"]
