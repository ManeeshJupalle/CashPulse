"""Shared pytest fixtures for the CashPulse test suite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from cashpulse.config import CashPulseConfig


@pytest.fixture
def isolated_config(tmp_path: Path) -> CashPulseConfig:
    """A :class:`CashPulseConfig` whose data dir is a fresh temp directory.

    Tests that read or write to the local CashPulse database should depend on
    this fixture so they never touch the developer's real ``~/.cashpulse``.
    """
    cfg = CashPulseConfig(data_dir=tmp_path / "cashpulse_home")
    cfg.ensure_data_dir()
    return cfg


@pytest.fixture
def sample_data_dir() -> Path:
    """Path to the bundled sample bank-export fixtures."""
    return Path(__file__).parent.parent / "data" / "sample"


@pytest.fixture
def temp_csv(tmp_path: Path) -> Iterator[Path]:
    """A path inside ``tmp_path`` that test code can write a CSV to."""
    yield tmp_path / "sample.csv"
