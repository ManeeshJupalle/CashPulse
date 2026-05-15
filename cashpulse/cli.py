"""Click CLI for CashPulse.

Each top-level command maps to a pipeline stage:

* ``scan``       — parse and deduplicate input files, store in SQLite.
* ``categorize`` — label every stored transaction (rule engine + embedder).
* ``featurize``  — compute per-transaction + rolling-window features.
* ``train``      — train every Phase 4 model on the local store.
* ``predict``    — run the trained models and produce forecasts + alerts.
* ``analyze``    — one-shot wrapper that runs the full pipeline end-to-end.
* ``report``     — emit the financial vital-signs report (terminal or PDF).
* ``dashboard``  — launch the Streamlit dashboard against the local store.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler

from cashpulse import __version__
from cashpulse.config import CashPulseConfig
from cashpulse.exceptions import CashPulseError

console = Console()
logger = logging.getLogger("cashpulse.cli")


def _configure_logging(level: str) -> None:
    """Configure rich-backed logging for the CLI."""
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
        force=True,
    )


def _load_config(config_path: Path | None) -> CashPulseConfig:
    """Build a config from an optional YAML override file."""
    if config_path is None:
        return CashPulseConfig()
    return CashPulseConfig.from_yaml(config_path)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="cashpulse")
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a YAML config file.",
)
@click.option(
    "--log-level",
    type=click.Choice(
        ["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False
    ),
    default=None,
    help="Override log level.",
)
@click.option(
    "--strict/--no-strict",
    default=None,
    help="Fail loudly on recoverable issues (default: warn and continue).",
)
@click.pass_context
def main(
    ctx: click.Context,
    config_path: Path | None,
    log_level: str | None,
    strict: bool | None,
) -> None:
    """CashPulse — privacy-first personal cash flow analysis."""
    try:
        cfg = _load_config(config_path)
    except CashPulseError as e:
        console.print(f"[bold red]Config error:[/bold red] {e}")
        sys.exit(2)

    if log_level is not None:
        cfg = cfg.model_copy(update={"log_level": log_level.upper()})
    if strict is not None:
        cfg = cfg.model_copy(update={"strict": strict})

    _configure_logging(cfg.log_level)
    ctx.obj = cfg


@main.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="File or directory containing bank exports (.csv, .ofx, .qfx).",
)
@click.pass_obj
def scan(cfg: CashPulseConfig, input_path: Path) -> None:
    """Parse, deduplicate, and store bank exports."""
    # Import lazily so the CLI loads fast and tests for other commands don't
    # need every ingest dependency installed.
    from cashpulse.ingest.scan import run_scan

    try:
        run_scan(input_path=input_path, config=cfg, console=console)
    except CashPulseError as e:
        console.print(f"[bold red]Scan failed:[/bold red] {e}")
        sys.exit(1)


@main.command()
@click.option(
    "--threshold",
    "confidence_threshold",
    type=click.FloatRange(0.0, 1.0),
    default=0.7,
    show_default=True,
    help="Below this, classifications are flagged 'needs review'.",
)
@click.pass_obj
def categorize(cfg: CashPulseConfig, confidence_threshold: float) -> None:
    """Classify every stored transaction into a (category, subcategory) label."""
    from cashpulse.categorize.runner import run_categorize

    try:
        run_categorize(
            config=cfg,
            console=console,
            confidence_threshold=confidence_threshold,
        )
    except CashPulseError as e:
        console.print(f"[bold red]Categorize failed:[/bold red] {e}")
        sys.exit(1)


@main.command()
@click.pass_obj
def featurize(cfg: CashPulseConfig) -> None:
    """Compute per-transaction and rolling-window features; detect recurring
    charges and payday patterns."""
    from cashpulse.features.runner import run_featurize

    try:
        run_featurize(config=cfg, console=console)
    except CashPulseError as e:
        console.print(f"[bold red]Featurize failed:[/bold red] {e}")
        sys.exit(1)


@main.command()
@click.pass_obj
def train(cfg: CashPulseConfig) -> None:
    """Train every Phase 4 model on the local store."""
    from cashpulse.models.runner import run_train

    try:
        run_train(config=cfg, console=console)
    except CashPulseError as e:
        console.print(f"[bold red]Train failed:[/bold red] {e}")
        sys.exit(1)


@main.command()
@click.pass_obj
def predict(cfg: CashPulseConfig) -> None:
    """Run all trained models and produce forecasts + alerts."""
    from cashpulse.models.runner import run_predict

    try:
        run_predict(config=cfg, console=console)
    except CashPulseError as e:
        console.print(f"[bold red]Predict failed:[/bold red] {e}")
        sys.exit(1)


@main.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional file or directory containing fresh bank exports.",
)
@click.option(
    "--dashboard/--no-dashboard",
    default=False,
    help="Launch the Streamlit dashboard after analysis.",
)
@click.option(
    "--retrain/--no-retrain",
    default=False,
    help="Force a fresh training pass even if models already exist.",
)
@click.pass_obj
def analyze(
    cfg: CashPulseConfig,
    input_path: Path | None,
    dashboard: bool,
    retrain: bool,
) -> None:
    """Run full pipeline: ingest -> categorise -> features -> train -> predict.

    Renders the vital-signs panel to the terminal and optionally launches
    the Streamlit dashboard.
    """
    from cashpulse.output.runner import run_analyze

    try:
        run_analyze(
            config=cfg,
            input_path=input_path,
            retrain=retrain,
            console=console,
        )
    except CashPulseError as e:
        console.print(f"[bold red]Analyze failed:[/bold red] {e}")
        sys.exit(1)

    if dashboard:
        _launch_dashboard(cfg)


@main.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional file or directory containing fresh bank exports.",
)
@click.option(
    "--format",
    "report_format",
    type=click.Choice(["terminal", "pdf"], case_sensitive=False),
    default="terminal",
    help="Output format.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path for the rendered report.",
)
@click.pass_obj
def report(
    cfg: CashPulseConfig,
    input_path: Path | None,
    report_format: str,
    output: Path | None,
) -> None:
    """Generate the financial vital-signs report (terminal or PDF)."""
    from cashpulse.output.runner import run_report

    try:
        run_report(
            config=cfg,
            input_path=input_path,
            output=output,
            report_format=report_format,
            console=console,
        )
    except CashPulseError as e:
        console.print(f"[bold red]Report failed:[/bold red] {e}")
        sys.exit(1)


@main.command()
@click.pass_obj
def dashboard(cfg: CashPulseConfig) -> None:
    """Launch the Streamlit dashboard against the local data store."""
    _launch_dashboard(cfg)


def _launch_dashboard(cfg: CashPulseConfig) -> None:
    """Spawn ``streamlit run`` against the bundled dashboard app."""
    import shutil
    import subprocess

    from cashpulse.dashboard import app_entrypoint

    streamlit_bin = shutil.which("streamlit")
    if streamlit_bin is None:
        console.print(
            "[bold red]Streamlit is not installed in this environment.[/bold red]"
        )
        console.print("Install with: pip install streamlit")
        sys.exit(1)

    cfg.ensure_data_dir()
    env_path = str(cfg.data_dir)
    console.print(
        f"[cyan]Launching dashboard against data_dir={env_path}[/cyan]"
    )
    cmd = [
        streamlit_bin,
        "run",
        app_entrypoint(),
        "--",
        "--data-dir",
        env_path,
    ]
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
