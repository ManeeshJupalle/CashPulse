"""Tests for the Chase checking + credit-card CSV parsers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cashpulse.config import CashPulseConfig
from cashpulse.ingest import coerce_to_unified, validate_unified
from cashpulse.ingest.csv_parsers.chase import (
    ChaseCheckingParser,
    ChaseCreditCardParser,
)
from cashpulse.ingest.csv_reader import read_csv_with_fallback


@pytest.fixture
def chase_checking_df(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> pd.DataFrame:
    path = sample_data_dir / "chase_checking.csv"
    df, _ = read_csv_with_fallback(path, isolated_config)
    return df


@pytest.fixture
def chase_credit_df(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> pd.DataFrame:
    path = sample_data_dir / "chase_credit.csv"
    df, _ = read_csv_with_fallback(path, isolated_config)
    return df


# ---------------------------------------------------------------------------
# Chase Checking
# ---------------------------------------------------------------------------


def test_chase_checking_detects_own_format(chase_checking_df: pd.DataFrame) -> None:
    score = ChaseCheckingParser().detect(chase_checking_df)
    assert score >= 0.9


def test_chase_checking_rejects_credit_card(chase_credit_df: pd.DataFrame) -> None:
    # The checking parser must NOT claim the credit-card export.
    assert ChaseCheckingParser().detect(chase_credit_df) == 0.0


def test_chase_checking_normalizes_to_unified(
    chase_checking_df: pd.DataFrame,
) -> None:
    parser = ChaseCheckingParser()
    out = parser.normalize(
        chase_checking_df, source_file="chase_checking.csv", account_id="acct-1"
    )
    out = coerce_to_unified(out)
    validate_unified(out)
    assert len(out) >= 50, "sample should have 50+ transactions"
    # Spans 2+ months
    span = out["date"].max() - out["date"].min()
    assert span.days >= 55
    # Negative for outflows, positive for income
    assert (out["amount"] < 0).any()
    assert (out["amount"] > 0).any()
    # Balance present
    assert out["balance"].notna().all()
    # raw_category populated from Type
    assert out["raw_category"].notna().any()


def test_chase_checking_account_id_fallback(chase_checking_df: pd.DataFrame) -> None:
    out = ChaseCheckingParser().normalize(
        chase_checking_df, source_file="chase_checking.csv"
    )
    assert (out["account_id"] == "chase-checking").all()


def test_chase_checking_preserves_long_descriptions(
    chase_checking_df: pd.DataFrame,
) -> None:
    out = ChaseCheckingParser().normalize(
        chase_checking_df, source_file="chase_checking.csv"
    )
    long = out[out["description"].str.len() > 70]
    assert len(long) >= 1, "sample includes a deliberately long description"


def test_chase_checking_includes_recurring_merchants(
    chase_checking_df: pd.DataFrame,
) -> None:
    out = ChaseCheckingParser().normalize(
        chase_checking_df, source_file="chase_checking.csv"
    )
    netflix_rows = out[out["description"].str.contains("NETFLIX", case=False)]
    assert len(netflix_rows) >= 2, "Netflix should appear monthly"


# ---------------------------------------------------------------------------
# Chase Credit Card
# ---------------------------------------------------------------------------


def test_chase_credit_detects_own_format(chase_credit_df: pd.DataFrame) -> None:
    score = ChaseCreditCardParser().detect(chase_credit_df)
    assert score >= 0.9


def test_chase_credit_rejects_checking(chase_checking_df: pd.DataFrame) -> None:
    assert ChaseCreditCardParser().detect(chase_checking_df) == 0.0


def test_chase_credit_normalizes_to_unified(chase_credit_df: pd.DataFrame) -> None:
    out = ChaseCreditCardParser().normalize(
        chase_credit_df, source_file="chase_credit.csv", account_id="cc-1"
    )
    out = coerce_to_unified(out)
    validate_unified(out)
    assert len(out) >= 50
    # Credit card payment rows are positive (Type=Payment)
    assert (out["amount"] > 0).any()
    # No balance column on credit card exports
    assert out["balance"].isna().all()
    # Category from bank
    assert out["raw_category"].notna().any()


def test_chase_credit_amount_signs_correct(chase_credit_df: pd.DataFrame) -> None:
    out = ChaseCreditCardParser().normalize(
        chase_credit_df, source_file="chase_credit.csv"
    )
    payments = out[out["description"].str.contains("PAYMENT", case=False)]
    purchases = out[out["description"].str.contains("CHIPOTLE", case=False)]
    assert (payments["amount"] > 0).all()
    assert (purchases["amount"] < 0).all()


def test_chase_credit_handles_blank_memo(chase_credit_df: pd.DataFrame) -> None:
    # The Memo column is mostly blank in the sample. The parser must not
    # explode when reading rows with empty memos.
    out = ChaseCreditCardParser().normalize(
        chase_credit_df, source_file="chase_credit.csv"
    )
    assert len(out) == len(chase_credit_df)
    assert not np.isnan(out["amount"]).any()
