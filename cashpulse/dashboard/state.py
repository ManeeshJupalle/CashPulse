"""Shared data-loading + caching for the Streamlit dashboard.

The pages share a single ``CashPulseConfig`` instance and a cached
:class:`DashboardData` snapshot containing categorised transactions,
daily features, recurring charges, payday patterns, and the latest
prediction outputs. Caching prevents every page navigation from
re-running the (relatively expensive) prediction pipeline.

This module is import-clean for unit tests (it does not import
``streamlit`` at module scope). The Streamlit-decorated wrappers live in
``app.py`` and call the plain Python helpers here.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from cashpulse.categorize.store import CategorizationStore
from cashpulse.config import CashPulseConfig
from cashpulse.features.feature_store import FeatureStore
from cashpulse.features.payday_detector import PaydayPattern
from cashpulse.features.recurrence_detector import RecurringCharge
from cashpulse.exceptions import CashPulseError
from cashpulse.models.runner import PredictResult, run_predict
from cashpulse.output.vital_signs import VitalSigns, compute_vital_signs

logger = logging.getLogger(__name__)


@dataclass
class DashboardData:
    """Bundle every artefact a dashboard page might want.

    Attributes:
        config: Active CashPulse config.
        transactions: Categorised transaction frame.
        daily: Daily feature frame, indexed by date.
        recurring: Detected recurring charges.
        payday_patterns: Detected payday patterns.
        predict_result: Latest model predictions.
        vital_signs: Computed vital signs.
    """

    config: CashPulseConfig
    transactions: pd.DataFrame = field(default_factory=pd.DataFrame)
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    recurring: list[RecurringCharge] = field(default_factory=list)
    payday_patterns: list[PaydayPattern] = field(default_factory=list)
    predict_result: PredictResult | None = None
    vital_signs: VitalSigns | None = None
    predict_error: str | None = None


def parse_cli_args(argv: list[str] | None = None) -> CashPulseConfig:
    """Parse extra Streamlit args passed via ``streamlit run app.py -- ...``.

    Supports ``--data-dir`` for pointing the dashboard at a non-default
    CashPulse data directory.
    """
    parser = argparse.ArgumentParser(
        prog="cashpulse-dashboard",
        description="CashPulse Streamlit dashboard",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override the CashPulse data directory.",
    )
    if argv is None:
        argv = sys.argv[1:]
    args, _ = parser.parse_known_args(argv)
    if args.data_dir is not None:
        return CashPulseConfig(data_dir=args.data_dir)
    return CashPulseConfig()


def load_dashboard_data(config: CashPulseConfig) -> DashboardData:
    """Load every artefact the dashboard pages depend on.

    Runs ``run_predict`` to refresh the in-memory prediction; this is
    safe because predict loads pre-trained models off disk (no
    re-training is triggered here).
    """
    data = DashboardData(config=config)
    db_path = config.database_path
    if db_path is None:
        return data
    if not db_path.exists():
        return data

    cat_store = CategorizationStore(db_path)
    feature_store = FeatureStore(db_path)
    data.transactions = cat_store.fetch_categorized_with_features()
    data.daily = feature_store.fetch_daily_features()
    data.recurring = feature_store.fetch_recurring_charges()
    data.payday_patterns = feature_store.fetch_payday_patterns()
    if data.transactions.empty:
        return data
    try:
        data.predict_result = run_predict(config=config)
    except CashPulseError as e:
        data.predict_error = str(e)
        logger.warning("Predict step failed in dashboard: %s", e)
        return data
    except Exception as e:
        data.predict_error = str(e)
        logger.warning("Predict step failed in dashboard: %s", e)
        return data
    data.vital_signs = compute_vital_signs(
        predict_result=data.predict_result,
        daily=data.daily,
        transactions=data.transactions,
        recurring_charges=data.recurring,
    )
    return data


__all__ = [
    "DashboardData",
    "load_dashboard_data",
    "parse_cli_args",
]
