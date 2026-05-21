"""Tests for the vital-signs aggregator."""

from __future__ import annotations

import pandas as pd

from cashpulse.models.runner import PredictResult
from cashpulse.output.vital_signs import (
    VitalSigns,
    compute_vital_signs,
    vital_signs_to_dict,
)


def test_compute_vital_signs_full(
    synthetic_daily: pd.DataFrame,
    synthetic_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=synthetic_predict_result,
        daily=synthetic_daily,
    )
    assert isinstance(vs, VitalSigns)
    assert vs.as_of == synthetic_predict_result.as_of
    assert vs.burn_rate_monthly > 0
    assert vs.overdraft_band == "moderate"
    assert vs.overdraft_probability == 0.42
    assert vs.forecast_envelope is not None
    # Forecast envelope is built from cumulative yhat starting at last balance.
    lower, mean, upper = vs.forecast_envelope
    assert lower < mean < upper
    # The lower band starts at start_balance + 30 * -100 — likely negative,
    # which means a cash crunch should be detected.
    assert vs.cash_crunch_date is not None


def test_compute_vital_signs_empty_inputs(
    empty_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=empty_predict_result,
        daily=pd.DataFrame(),
    )
    assert vs.burn_rate_monthly == 0.0
    assert vs.forecast_envelope is None
    assert vs.cash_crunch_date is None
    assert vs.overdraft_band == "unknown"


def test_top_alerts_sorted_by_severity(
    synthetic_daily: pd.DataFrame,
    synthetic_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=synthetic_predict_result,
        daily=synthetic_daily,
    )
    assert len(vs.top_alerts) <= 5
    severities = [a.severity for a in vs.top_alerts]
    assert severities == sorted(severities, reverse=True)
    if severities:
        assert severities[0] == max(severities)
    sources = {a.source for a in vs.top_alerts}
    assert sources == {"subscription", "lifestyle", "drift", "cashflow", "overdraft"}


def test_vital_signs_to_dict_round_trip(
    synthetic_daily: pd.DataFrame,
    synthetic_predict_result: PredictResult,
) -> None:
    vs = compute_vital_signs(
        predict_result=synthetic_predict_result,
        daily=synthetic_daily,
    )
    payload = vital_signs_to_dict(vs)
    assert payload["as_of"] == vs.as_of.isoformat()
    assert payload["overdraft_band"] == "moderate"
    assert isinstance(payload["top_alerts"], list)
    assert "deltas" in payload


def test_no_forecast_when_predict_result_missing_forecast(
    synthetic_daily: pd.DataFrame,
) -> None:
    pr = PredictResult(as_of=synthetic_daily.index.max().date())
    vs = compute_vital_signs(predict_result=pr, daily=synthetic_daily)
    assert vs.forecast_envelope is None
    assert vs.cash_crunch_date is None
