"""Tests for the Capital One CSV parser (separate Debit/Credit columns)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cashpulse.config import CashPulseConfig
from cashpulse.ingest import coerce_to_unified, validate_unified
from cashpulse.ingest.csv_parsers.capital_one import CapitalOneParser
from cashpulse.ingest.csv_parsers.chase import (
    ChaseCheckingParser,
    ChaseCreditCardParser,
)
from cashpulse.ingest.csv_reader import read_csv_with_fallback


@pytest.fixture
def capital_one_df(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> pd.DataFrame:
    path = sample_data_dir / "capital_one.csv"
    df, _ = read_csv_with_fallback(path, isolated_config)
    return df


def test_capital_one_detects_own_format(capital_one_df: pd.DataFrame) -> None:
    assert CapitalOneParser().detect(capital_one_df) >= 0.9


def test_capital_one_rejected_by_chase_parsers(capital_one_df: pd.DataFrame) -> None:
    assert ChaseCheckingParser().detect(capital_one_df) == 0.0
    assert ChaseCreditCardParser().detect(capital_one_df) == 0.0


def test_capital_one_normalizes(capital_one_df: pd.DataFrame) -> None:
    out = CapitalOneParser().normalize(capital_one_df, source_file="capital_one.csv")
    out = coerce_to_unified(out)
    validate_unified(out)
    assert len(out) >= 50
    # Credit card export: no balance
    assert out["balance"].isna().all()


def test_capital_one_debit_becomes_negative(capital_one_df: pd.DataFrame) -> None:
    out = CapitalOneParser().normalize(capital_one_df, source_file="capital_one.csv")
    chipotle = out[out["description"].str.contains("CHIPOTLE", case=False)]
    assert (chipotle["amount"] < 0).all()


def test_capital_one_credit_becomes_positive(capital_one_df: pd.DataFrame) -> None:
    out = CapitalOneParser().normalize(capital_one_df, source_file="capital_one.csv")
    payments = out[out["description"].str.contains("PAYMENT", case=False)]
    assert (payments["amount"] > 0).all()


def test_capital_one_account_id_from_card(capital_one_df: pd.DataFrame) -> None:
    out = CapitalOneParser().normalize(capital_one_df, source_file="capital_one.csv")
    # Cards in sample all end in 5824
    assert (out["account_id"] == "capital-one-5824").all()


def test_capital_one_account_id_explicit_overrides(
    capital_one_df: pd.DataFrame,
) -> None:
    out = CapitalOneParser().normalize(
        capital_one_df, source_file="capital_one.csv", account_id="my-card"
    )
    assert (out["account_id"] == "my-card").all()
