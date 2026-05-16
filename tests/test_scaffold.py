"""Smoke tests for the project scaffold (Step 1.1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

import cashpulse
from cashpulse.cli import main
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import (
    CashPulseError,
    ConfigError,
    ModelError,
    ParseError,
    SchemaError,
)


def test_version_string_is_pep440() -> None:
    assert isinstance(cashpulse.__version__, str)
    parts = cashpulse.__version__.split(".")
    assert all(p.isdigit() for p in parts), cashpulse.__version__


def test_exception_hierarchy() -> None:
    for sub in (ParseError, SchemaError, ModelError, ConfigError):
        assert issubclass(sub, CashPulseError)
    # Subclasses are distinct
    assert ParseError is not SchemaError  # type: ignore[comparison-overlap]


def test_config_defaults(tmp_path: Path) -> None:
    cfg = CashPulseConfig(data_dir=tmp_path / "home")
    assert cfg.database_path == tmp_path / "home" / "data.db"
    assert cfg.log_level == "INFO"
    assert cfg.strict is False
    assert 0.0 <= cfg.min_parser_confidence <= 1.0


def test_config_rejects_unknown_field(tmp_path: Path) -> None:
    with pytest.raises(Exception):  # noqa: B017 — Pydantic's ValidationError
        CashPulseConfig(data_dir=tmp_path, unknown_field=True)  # type: ignore[call-arg]


def test_config_log_level_normalised(tmp_path: Path) -> None:
    cfg = CashPulseConfig(data_dir=tmp_path, log_level="debug")
    assert cfg.log_level == "DEBUG"


def test_config_log_level_invalid(tmp_path: Path) -> None:
    with pytest.raises(Exception):  # noqa: B017
        CashPulseConfig(data_dir=tmp_path, log_level="LOUD")


def test_config_from_yaml_round_trip(tmp_path: Path) -> None:
    config_file = tmp_path / "cashpulse.yaml"
    config_file.write_text(
        "log_level: WARNING\nstrict: true\nmin_parser_confidence: 0.7\n",
        encoding="utf-8",
    )
    cfg = CashPulseConfig.from_yaml(config_file)
    assert cfg.log_level == "WARNING"
    assert cfg.strict is True
    assert cfg.min_parser_confidence == pytest.approx(0.7)


def test_config_from_yaml_invalid_root(tmp_path: Path) -> None:
    config_file = tmp_path / "bad.yaml"
    config_file.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        CashPulseConfig.from_yaml(config_file)


def test_cli_top_level_help() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "scan" in result.output
    assert "analyze" in result.output
    assert "report" in result.output


def test_cli_version_flag() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert cashpulse.__version__ in result.output


def test_cli_analyze_and_report_help_succeed(tmp_path: Path) -> None:
    """``analyze`` and ``report`` should at least surface ``--help`` cleanly.

    The full end-to-end behaviour of these commands is exercised by the
    CLI pipeline integration tests; here we only confirm the surface is
    wired and the help text mentions the operative concept.
    """
    runner = CliRunner()
    for cmd, expected_token in (
        ("analyze", "pipeline"),
        ("report", "report"),
    ):
        result = runner.invoke(main, [cmd, "--help"])
        assert result.exit_code == 0, result.output
        assert expected_token in result.output.lower()
