"""Integration: feed every sample file through the auto-detecting registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import ParseError
from cashpulse.ingest import default_registry, validate_unified
from cashpulse.ingest.csv_parsers import builtin_csv_parsers
from cashpulse.ingest.csv_reader import read_csv_with_fallback


@pytest.mark.parametrize(
    ("filename", "expected_parser"),
    [
        ("chase_checking.csv", "chase-checking"),
        ("chase_credit.csv", "chase-credit"),
        ("bofa_checking.csv", "bofa-checking"),
        ("capital_one.csv", "capital-one"),
    ],
)
def test_registry_picks_correct_parser_for_each_sample(
    sample_data_dir: Path,
    isolated_config: CashPulseConfig,
    filename: str,
    expected_parser: str,
) -> None:
    registry = default_registry(min_confidence=0.5)
    df, _ = read_csv_with_fallback(sample_data_dir / filename, isolated_config)
    parser, confidence = registry.detect_parser(df)
    assert parser.name == expected_parser
    assert confidence >= 0.5


def test_registry_normalises_each_sample(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    registry = default_registry(min_confidence=0.5)
    for filename in (
        "chase_checking.csv",
        "chase_credit.csv",
        "bofa_checking.csv",
        "capital_one.csv",
    ):
        df, _ = read_csv_with_fallback(sample_data_dir / filename, isolated_config)
        out = registry.parse(df, source_file=filename)
        validate_unified(out)
        assert len(out) >= 50


def test_registry_raises_helpful_error_on_unknown_format(
    tmp_path: Path, isolated_config: CashPulseConfig
) -> None:
    path = tmp_path / "mystery.csv"
    path.write_text(
        "Mystery1,Mystery2,Mystery3\nfoo,bar,baz\nqux,quux,corge\n",
        encoding="utf-8",
    )
    df, _ = read_csv_with_fallback(path, isolated_config)
    registry = default_registry(min_confidence=0.5)
    with pytest.raises(ParseError, match="No parser matched"):
        registry.parse(df, source_file=str(path))


def test_builtin_csv_parsers_unique_names() -> None:
    parsers = builtin_csv_parsers()
    names = [p.name for p in parsers]
    assert len(names) == len(set(names)), f"Duplicate parser names: {names}"
    assert all(n for n in names), "Parser names must be non-empty"
