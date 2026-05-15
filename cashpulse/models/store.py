"""File-system store for trained Phase 4 models.

Each :class:`~cashpulse.models.base.CashPulseModel` already knows how to
serialise itself; this store decides *where* the on-disk artefacts live
and provides a single uniform API for save / load / existence checks.

Layout::

    <root>/
        <model.name>/
            meta.json
            ... model-specific artefacts
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TypeVar

from cashpulse.models.base import CashPulseModel

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=CashPulseModel)


class ModelStore:
    """Read/write trained models from a root directory.

    Args:
        root: Directory under which each model gets its own subdirectory.
            Created on first use.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, model_name: str) -> Path:
        """Where on disk a model with the given ``name`` lives."""
        return self.root / model_name

    def exists(self, model_cls: type[CashPulseModel]) -> bool:
        """Has a model with ``model_cls.name`` been persisted?"""
        return (self.path_for(model_cls.name) / "meta.json").exists()

    def save(self, model: CashPulseModel) -> Path:
        """Persist ``model`` and return the directory written to."""
        target = self.path_for(model.name)
        model.save(target)
        logger.info("Saved %s -> %s", model.name, target)
        return target

    def load(self, model_cls: type[M]) -> M:
        """Re-hydrate a previously-saved model."""
        return model_cls.load(self.path_for(model_cls.name))  # type: ignore[return-value]


__all__ = ["ModelStore"]
