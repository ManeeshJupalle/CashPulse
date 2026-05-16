"""End-to-end tests for the ``scan`` pipeline and CLI (Step 1.6)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from cashpulse.cli import main
from cashpulse.config import CashPulseConfig
from cashpulse.db.store import TransactionStore
from cashpulse.exceptions import ParseError
from cashpulse.ingest.scan import (
    SUPPORTED_EXTENSIONS,
    discover_files,
    parse_file,
    run_scan,
)

# ---------------------------------------------------------------------------
# discover_files
# ---------------------------------------------------------------------------


def test_discover_files_recursive(sample_data_dir: Path) -> None:
    files = discover_files(sample_data_dir)
    suffixes = {p.suffix.lower() for p in files}
    assert suffixes.issubset(SUPPORTED_EXTENSIONS)
    assert any(p.suffix == ".csv" for p in files)
    assert any(p.suffix == ".ofx" for p in files)
    # Results are sorted
    assert files == sorted(files)


def test_discover_files_single_file(sample_data_dir: Path) -> None:
    target = sample_data_dir / "chase_checking.csv"
    assert discover_files(target) == [target]


def test_discover_files_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "data.txt"
    path.write_text("not a bank export", encoding="utf-8")
    with pytest.raises(ParseError, match="Unsupported file extension"):
        discover_files(path)


def test_discover_files_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="does not exist"):
        discover_files(tmp_path / "absent")


def test_discover_files_empty_directory(tmp_path: Path) -> None:
    target = tmp_path / "empty"
    target.mkdir()
    with pytest.raises(ParseError, match="No bank exports found"):
        discover_files(target)


# ---------------------------------------------------------------------------
# parse_file: dispatch
# ---------------------------------------------------------------------------


def test_parse_file_csv(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    df = parse_file(sample_data_dir / "chase_checking.csv", isolated_config)
    assert len(df) >= 50


def test_parse_file_ofx(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    df = parse_file(sample_data_dir / "wells_fargo.ofx", isolated_config)
    assert len(df) >= 20


def test_parse_file_empty_csv_raises(
    tmp_path: Path, isolated_config: CashPulseConfig
) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("Date,Description,Amount\n", encoding="utf-8")
    with pytest.raises(ParseError):
        parse_file(path, isolated_config)


# ---------------------------------------------------------------------------
# run_scan: end-to-end
# ---------------------------------------------------------------------------


def test_run_scan_against_sample_directory(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    result = run_scan(input_path=sample_data_dir, config=isolated_config)
    # Every sample file should parse cleanly
    assert len(result.files_processed) >= 5
    assert not result.files_failed
    assert len(result.transactions) > 200
    # Database now has rows
    assert isolated_config.database_path is not None
    store = TransactionStore(isolated_config.database_path)
    assert store.count() == result.rows_inserted
    assert store.count() == len(result.transactions)


def test_run_scan_idempotent(
    sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    first = run_scan(input_path=sample_data_dir, config=isolated_config)
    second = run_scan(input_path=sample_data_dir, config=isolated_config)
    # Second run shouldn't introduce new rows (SQL UNIQUE constraint catches them).
    assert second.rows_inserted == 0
    assert isolated_config.database_path is not None
    store = TransactionStore(isolated_config.database_path)
    assert store.count() == first.rows_inserted


def test_run_scan_unknown_file_skipped_when_lenient(
    tmp_path: Path, sample_data_dir: Path, isolated_config: CashPulseConfig
) -> None:
    workdir = tmp_path / "exports"
    workdir.mkdir()
    shutil.copy(sample_data_dir / "chase_checking.csv", workdir / "chase.csv")
    # Drop a CSV with unknown columns alongside it
    mystery = workdir / "mystery.csv"
    mystery.write_text(
        "Foo,Bar,Baz\nalpha,beta,gamma\ndelta,epsilon,zeta\n", encoding="utf-8"
    )
    result = run_scan(input_path=workdir, config=isolated_config)
    failed_names = {p.name for p, _ in result.files_failed}
    assert "mystery.csv" in failed_names
    assert any(p.name == "chase.csv" for p in result.files_processed)


def test_run_scan_strict_raises_on_bad_file(
    tmp_path: Path, sample_data_dir: Path
) -> None:
    workdir = tmp_path / "exports"
    workdir.mkdir()
    shutil.copy(sample_data_dir / "chase_checking.csv", workdir / "chase.csv")
    bad = workdir / "mystery.csv"
    bad.write_text("Foo,Bar,Baz\na,b,c\n", encoding="utf-8")
    strict_cfg = CashPulseConfig(data_dir=tmp_path / "home", strict=True)
    with pytest.raises(ParseError):
        run_scan(input_path=workdir, config=strict_cfg)


def test_run_scan_no_files_anywhere_raises(
    tmp_path: Path, isolated_config: CashPulseConfig
) -> None:
    workdir = tmp_path / "exports"
    workdir.mkdir()
    with pytest.raises(ParseError, match="No bank exports"):
        run_scan(input_path=workdir, config=isolated_config)


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------


def test_cli_scan_runs_against_sample(
    sample_data_dir: Path, tmp_path: Path
) -> None:
    runner = CliRunner()
    config_yaml = tmp_path / "cashpulse.yaml"
    config_yaml.write_text(
        f'data_dir: "{(tmp_path / "home").as_posix()}"\n', encoding="utf-8"
    )
    result = runner.invoke(
        main,
        ["--config", str(config_yaml), "scan", "--input", str(sample_data_dir)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert "Transactions" in result.output or "Files parsed" in result.output


def test_cli_scan_missing_input_fails() -> None:
    runner = CliRunner()
    result = runner.invoke(
        main, ["scan", "--input", "/nonexistent/path"], catch_exceptions=False
    )
    assert result.exit_code != 0


def test_cli_subprocess_smoke(sample_data_dir: Path, tmp_path: Path) -> None:
    """Run via the actual installed entry point, end-to-end."""
    config_yaml = tmp_path / "cashpulse.yaml"
    config_yaml.write_text(
        f'data_dir: "{(tmp_path / "home").as_posix()}"\n', encoding="utf-8"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cashpulse.cli",
            "--config",
            str(config_yaml),
            "scan",
            "--input",
            str(sample_data_dir),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert (tmp_path / "home" / "data.db").exists()
