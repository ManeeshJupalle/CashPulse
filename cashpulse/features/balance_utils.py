"""Helpers for combined multi-account balance time series."""

from __future__ import annotations

import pandas as pd


def combined_eod_balance(
    transactions: pd.DataFrame,
    daily_index: pd.DatetimeIndex,
) -> pd.Series:
    """Build a per-day combined balance across all accounts.

    For each account we take the last non-null bank-reported balance each
    day, forward-fill that account's series across the calendar, then **sum**
    accounts so checking + savings reflect total liquid funds on days when
    only one account posted. When no balance column exists, we integrate
    signed cashflow **per account** and sum those cumulative balances.

    Args:
        transactions: Unified or categorised transaction frame with
            ``date``, ``amount``, and optionally ``balance`` and
            ``account_id``.
        daily_index: Calendar days to align the output to.

    Returns:
        Series indexed like ``daily_index`` (forward-filled after first
        observation).
    """
    if transactions.empty:
        return pd.Series(index=daily_index, dtype="float64")

    df = transactions.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if "account_id" not in df.columns:
        df["account_id"] = "default"

    if "balance" in df.columns and df["balance"].notna().any():
        valid = df.dropna(subset=["balance"]).sort_values(["date", "account_id"])
        wide = valid.pivot_table(
            index="date",
            columns="account_id",
            values="balance",
            aggfunc="last",
        )
        wide = wide.reindex(daily_index).ffill()
        combined = wide.sum(axis=1, min_count=1)
        return combined.astype("float64")

    # No balance column: per-account cumulative net, then sum.
    per_acct_daily: list[pd.Series] = []
    for _acct, group in df.groupby("account_id", sort=False):
        signed = group.groupby("date")["amount"].sum()
        signed = signed.reindex(daily_index, fill_value=0.0)
        per_acct_daily.append(signed.cumsum())
    if not per_acct_daily:
        return pd.Series(0.0, index=daily_index, dtype="float64")
    combined = sum(per_acct_daily)
    return combined.astype("float64")


__all__ = ["combined_eod_balance"]
