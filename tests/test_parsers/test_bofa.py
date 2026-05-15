"""Tests for the Bank of America checking-account CSV parser."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cashpulse.config import CashPulseConfig
from cashpulse.ingest import coerce_to_unified, validate_unified
from cashpulse.ingest.csv_parsers.bofa import BankOfAmericaCheckingParser
from cashpulse.ingest.csv_parsers.chase import ChaseCheckingParser
from cashpulse.ingest.csv_reader import read_csv_with_fallback


@pytest.fixture
def bofa_df(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> pd.DataFrame:
    path = sample_data_dir / "bofa_checking.csv"
    df, _ = read_csv_with_fallback(path, isolated_config)
    return df


def test_bofa_detects_own_format(bofa_df: pd.DataFrame) -> None:
    assert BankOfAmericaCheckingParser().detect(bofa_df) >= 0.9


def test_bofa_rejects_chase_format(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    chase_df, _ = read_csv_with_fallback(
        sample_data_dir / "chase_checking.csv", isolated_config
    )
    assert BankOfAmericaCheckingParser().detect(chase_df) == 0.0


def test_chase_rejects_bofa_format(bofa_df: pd.DataFrame) -> None:
    # Cross-check: Chase parser must not steal a BoA file.
    assert ChaseCheckingParser().detect(bofa_df) == 0.0


def test_bofa_normalizes(bofa_df: pd.DataFrame) -> None:
    parser = BankOfAmericaCheckingParser()
    out = parser.normalize(bofa_df, source_file="bofa_checking.csv")
    out = coerce_to_unified(out)
    validate_unified(out)
    assert len(out) >= 50
    assert out["balance"].notna().all()


def test_bofa_unicode_minus_handled(
    tmp_path: Path, isolated_config: CashPulseConfig
) -> None:
    """BoA occasionally emits U+2212 (Unicode minus). The amount parser must
    treat it like ASCII '-'."""
    path = tmp_path / "minus.csv"
    path.write_text(
        "Date,Description,Amount,Running Bal.\n"
        "03/15/2026,WALMART,−5.00,100.00\n",
        encoding="utf-8",
    )
    df, _ = read_csv_with_fallback(path, isolated_config)
    out = BankOfAmericaCheckingParser().normalize(df, source_file=str(path))
    out = coerce_to_unified(out)
    assert out["amount"].iloc[0] == -5.0


def test_bofa_account_id_default(bofa_df: pd.DataFrame) -> None:
    out = BankOfAmericaCheckingParser().normalize(
        bofa_df, source_file="bofa_checking.csv"
    )
    assert (out["account_id"] == "bofa-checking").all()
