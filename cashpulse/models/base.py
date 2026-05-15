"""Common base class for Phase 4 models.

Every forecaster / anomaly detector / risk model implements the same
``name`` / ``version`` / ``save`` / ``load`` contract so the runner and
persistence layer can treat them uniformly. The actual ``fit`` / ``predict``
signatures are model-specific — different inputs and outputs are expected
across families (sequence forecasters vs anomaly scorers vs binary
classifiers), so the base class deliberately does not constrain them.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from cashpulse.exceptions import CashPulseError

logger = logging.getLogger(__name__)


class ModelSaveError(CashPulseError):
    """Raised when a model fails to persist to disk."""


class ModelLoadError(CashPulseError):
    """Raised when a model fails to load from disk."""


class CashPulseModel(ABC):
    """Shared interface for every Phase 4 model.

    Concrete subclasses must:

    * Set the class-level :attr:`name` and :attr:`version`.
    * Implement :meth:`save` (write weights / state to ``path``).
    * Implement :meth:`load` (classmethod that returns an instance).
    * Maintain ``is_fitted`` — at minimum, ``True`` once any model state
      has been learned.

    The serialisation conventions:

    * Each model writes a directory at ``path`` rather than a single file.
      Inside that directory, a file called ``meta.json`` records the model
      ``name`` and ``version`` so the loader can detect mismatches.
    * Subclasses are responsible for the actual artefact files
      (``.joblib`` for sklearn / XGBoost, ``.pt`` for PyTorch, ``.json``
      for purely-statistical detectors).

    Example skeleton::

        class MyModel(CashPulseModel):
            name = "my-model"
            version = 1

            def fit(self, df): ...
            def predict(self, df): ...
            def save(self, path: Path) -> None:
                self._prepare_save_dir(path)
                ...
            @classmethod
            def load(cls, path: Path) -> "MyModel":
                cls._validate_meta(path)
                ...
    """

    name: ClassVar[str] = ""
    version: ClassVar[int] = 1

    def __init__(self) -> None:
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # State flag
    # ------------------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        """Whether the model has any learned state."""
        return self._is_fitted

    def _mark_fitted(self) -> None:
        self._is_fitted = True

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            msg = f"{type(self).__name__} must be fit() before predict()/score()"
            raise CashPulseError(msg)

    # ------------------------------------------------------------------
    # Persistence helpers (subclasses use these to set up save/load dirs)
    # ------------------------------------------------------------------

    def _prepare_save_dir(self, path: Path) -> Path:
        """Create the model directory and write ``meta.json``.

        Returns the directory path so subclasses can drop their artefacts
        next to ``meta.json``.
        """
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            msg = f"Cannot create model directory {path}: {e}"
            raise ModelSaveError(msg) from e
        meta = {"name": self.name, "version": self.version}
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return path

    @classmethod
    def _validate_meta(cls, path: Path) -> None:
        """Verify the persisted model matches this class's name + version."""
        meta_path = path / "meta.json"
        if not meta_path.exists():
            msg = f"Missing meta.json in {path} — not a CashPulse model dir"
            raise ModelLoadError(msg)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            msg = f"Corrupt meta.json in {path}: {e}"
            raise ModelLoadError(msg) from e
        if meta.get("name") != cls.name:
            msg = (
                f"Model name mismatch: persisted={meta.get('name')!r}, "
                f"loader={cls.name!r}"
            )
            raise ModelLoadError(msg)
        persisted_version = meta.get("version")
        if persisted_version != cls.version:
            logger.warning(
                "Model %r loaded with version mismatch "
                "(persisted=%s, loader=%s)",
                cls.name,
                persisted_version,
                cls.version,
            )

    # ------------------------------------------------------------------
    # Abstract API
    # ------------------------------------------------------------------

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist this model's state to ``path`` (a directory).

        Subclasses should call :meth:`_prepare_save_dir` first to lay down
        ``meta.json``.
        """

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> CashPulseModel:
        """Re-hydrate a model from ``path``.

        Subclasses should call :meth:`_validate_meta` first to confirm the
        artefact is a match.
        """


__all__ = ["CashPulseModel", "ModelLoadError", "ModelSaveError"]
