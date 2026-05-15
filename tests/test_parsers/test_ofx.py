"""Tests for the OFX/QFX parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from cashpulse.exceptions import ParseError
from cashpulse.ingest import UNIFIED_COLUMNS, validate_unified
from cashpulse.ingest.ofx_parser import OFXParser


def test_ofx_parser_recognises_extensions(tmp_path: Path) -> None:
    parser = OFXParser()
    assert parser.can_parse(tmp_path / "statement.ofx")
    assert parser.can_parse(tmp_path / "STATEMENT.OFX")
    assert parser.can_parse(tmp_path / "statement.qfx")
    assert not parser.can_parse(tmp_path / "statement.csv")
    assert not parser.can_parse(tmp_path / "statement.txt")


def test_ofx_parses_sample(sample_data_dir: Path) -> None:
    parser = OFXParser()
    df = parser.parse(sample_data_dir / "wells_fargo.ofx")
    validate_unified(df)
    assert list(df.columns) == list(UNIFIED_COLUMNS)
    assert len(df) >= 20


def test_ofx_recurring_subscription_present(sample_data_dir: Path) -> None:
    df = OFXParser().parse(sample_data_dir / "wells_fargo.ofx")
    netflix = df[df["description"].str.contains("NETFLIX", case=False)]
    assert len(netflix) >= 2, "Netflix recurs monthly in the sample"


def test_ofx_payroll_is_positive(sample_data_dir: Path) -> None:
    df = OFXParser().parse(sample_data_dir / "wells_fargo.ofx")
    payroll = df[df["description"].str.contains("PAYROLL", case=False)]
    assert len(payroll) >= 2
    assert (payroll["amount"] > 0).all()


def test_ofx_rent_is_negative(sample_data_dir: Path) -> None:
    df = OFXParser().parse(sample_data_dir / "wells_fargo.ofx")
    rent = df[df["description"].str.contains("RENT", case=False)]
    assert (rent["amount"] < 0).all()


def test_ofx_account_id_derived_from_acctid(sample_data_dir: Path) -> None:
    df = OFXParser().parse(sample_data_dir / "wells_fargo.ofx")
    # Sample ACCTID is 1234567890 → last 4 = 7890
    assert (df["account_id"] == "ofx-7890").all()


def test_ofx_explicit_account_id_override(sample_data_dir: Path) -> None:
    df = OFXParser().parse(
        sample_data_dir / "wells_fargo.ofx", account_id="my-wells-checking"
    )
    assert (df["account_id"] == "my-wells-checking").all()


def test_ofx_balance_is_null(sample_data_dir: Path) -> None:
    """Per-transaction balance is not part of OFX; the parser leaves it NaN."""
    df = OFXParser().parse(sample_data_dir / "wells_fargo.ofx")
    assert df["balance"].isna().all()


def test_ofx_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="not found"):
        OFXParser().parse(tmp_path / "missing.ofx")


def test_ofx_garbage_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.ofx"
    bad.write_text("This is not an OFX file at all.", encoding="utf-8")
    with pytest.raises(ParseError, match="Cannot parse OFX"):
        OFXParser().parse(bad)


def test_ofx_description_merges_payee_and_memo(sample_data_dir: Path) -> None:
    df = OFXParser().parse(sample_data_dir / "wells_fargo.ofx")
    # The sample's "STARBUCKS" txn has both <NAME> and <MEMO>, so we should
    # see them combined.
    starbucks = df[df["description"].str.contains("STARBUCKS", case=False)].iloc[0]
    assert "SAN FRANCISCO" in starbucks["description"]
