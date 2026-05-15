"""Synthetic persona generator for Phase 6 training + evaluation.

Produces realistic multi-month financial lives for 8 persona archetypes
(stable salaried, high earner, freelancer, paycheck-to-paycheck,
subscription zombie, couple, student, retiree). Output matches the
existing :class:`~cashpulse.ingest.base_parser.UnifiedTransaction` schema
so generated data flows straight through the rest of the pipeline.

Each generated persona returns:

* ``transactions``     — Unified-schema DataFrame (date, description,
  amount, balance, account_id, source_file, raw_category).
* ``ground_truth``     — Same row order, with the true
  ``(category, subcategory)``, ``is_recurring_ground_truth``, and an
  optional ``anomaly_label`` for evaluation.
* ``metadata``         — Persona config + opening balance + seed.
* ``overdraft_events`` — Dates the running balance dipped below zero.
* ``recurring_charges``— Ground-truth recurring streams.
* ``income_events``    — Ground-truth income schedule.

Bank-format descriptions are produced by wrapping merchants from
``data/merchants/merchants.json`` (1,082 entries) in one of several
realistic templates (``CHECKCARD``, ``ACH DEBIT``, ``SQ *``, etc.) with
randomized store numbers, locations, and transaction IDs.
"""

from __future__ import annotations

import calendar
import json
import logging
import random
import string
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cashpulse.categorize.taxonomy import CATEGORIES
from cashpulse.exceptions import CashPulseError
from cashpulse.ingest.base_parser import UNIFIED_COLUMNS

logger = logging.getLogger(__name__)


PERSONA_TYPES: tuple[str, ...] = (
    "salaried",
    "high_earner",
    "freelancer",
    "paycheck_to_paycheck",
    "subscription_zombie",
    "couple",
    "student",
    "retiree",
)

ANOMALY_TYPES: tuple[str, ...] = (
    "drift",
    "creep",
    "inflation",
    "overdraft",
    "cashflow",
)


# ----------------------------------------------------------------------------
# Location + description-templating constants
# ----------------------------------------------------------------------------

_CITIES_STATES: tuple[tuple[str, str], ...] = (
    ("AUSTIN", "TX"),
    ("CHICAGO", "IL"),
    ("SAN FRANCISCO", "CA"),
    ("NEW YORK", "NY"),
    ("BOSTON", "MA"),
    ("SEATTLE", "WA"),
    ("DENVER", "CO"),
    ("ATLANTA", "GA"),
    ("PORTLAND", "OR"),
    ("MIAMI", "FL"),
    ("PHOENIX", "AZ"),
    ("MINNEAPOLIS", "MN"),
    ("BROOKLYN", "NY"),
    ("OAKLAND", "CA"),
    ("NASHVILLE", "TN"),
)

# A few "synthetic" merchant pools for taxonomy slots the curated
# dictionary doesn't fully cover (specific landlords, government
# disbursements, etc.). Extend the JSON pool rather than replace it.
_SYNTHETIC_MERCHANT_BACKFILL: dict[tuple[str, str], tuple[str, ...]] = {
    ("Housing", "Rent/Mortgage"): (
        "GREYSTAR PROPERTY MGMT",
        "EQUITY RESIDENTIAL",
        "CAMDEN PROPERTY TRUST",
        "AVALONBAY COMMUNITIES",
        "RIVERSIDE APARTMENTS LLC",
        "OAKWOOD PROPERTY MGMT",
    ),
    ("Housing", "Utilities"): (
        "PG&E WEB ONLINE",
        "CON EDISON OF NY",
        "DUKE ENERGY",
        "DOMINION ENERGY",
        "COMCAST XFINITY",
        "VERIZON FIOS",
        "SPECTRUM INTERNET",
        "ATT INTERNET",
        "CITY WATER UTILITY",
    ),
    ("Income", "Salary/Wages"): (
        "ACME CORP PAYROLL",
        "GLOBEX INDUSTRIES PAYROLL",
        "INITECH PAYROLL",
        "STARK INDUSTRIES PAYROLL",
    ),
    ("Income", "Other Income"): (
        "SOCIAL SECURITY ADMIN",
        "US TREASURY 312",
        "STATE OF CA UNEMP",
        "PENSION BOA TRUST",
    ),
    ("Education", "Tuition"): (
        "UNIV OF TEXAS TUITION",
        "STATE U BURSAR",
        "COMMUNITY COLLEGE TUITION",
    ),
    ("Education", "Books/Supplies"): (
        "UNIV BOOKSTORE",
        "CHEGG TEXTBOOKS",
        "BARNES NOBLE COLLEGE",
        "BARNES NOBLE EDU",
    ),
    ("Health", "Insurance Premiums"): (
        "BLUE CROSS BLUE SHIELD",
        "AETNA INSURANCE",
        "UNITED HEALTHCARE",
        "KAISER PERMANENTE",
    ),
}


# ----------------------------------------------------------------------------
# Public data classes
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PersonaData:
    """Output of one :meth:`PersonaGenerator.generate` call.

    Attributes:
        transactions: Unified-schema DataFrame (one row per transaction).
        ground_truth: Same row count and order; carries the true
            ``(category, subcategory)``, ``is_recurring_ground_truth``,
            and ``anomaly_label`` for evaluation.
        metadata: Persona config + seed + anomalies applied.
        overdraft_events: Dates the running balance went below zero.
        recurring_charges: True recurring streams the generator scheduled.
        income_events: True income inflow schedule.
    """

    transactions: pd.DataFrame
    ground_truth: pd.DataFrame
    metadata: dict[str, Any]
    overdraft_events: list[date] = field(default_factory=list)
    recurring_charges: list[dict[str, Any]] = field(default_factory=list)
    income_events: list[dict[str, Any]] = field(default_factory=list)


# ----------------------------------------------------------------------------
# Internal event record
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class _Event:
    """One scheduled transaction before sorting + balance assignment."""

    timestamp: datetime
    merchant: str          # Raw merchant name (uppercase, no formatting)
    amount: float          # Signed: negative = outflow
    category: str          # Top-level taxonomy
    subcategory: str
    is_recurring: bool
    wrap_style: str        # Drives the description template
    anomaly_label: str | None = None


# ----------------------------------------------------------------------------
# Description formatters
# ----------------------------------------------------------------------------


def _rand_token(rng: random.Random, length: int) -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(rng.choices(alphabet, k=length))


def _format_description(event: _Event, rng: random.Random) -> str:
    """Wrap a merchant name in a realistic bank-export description."""
    name = event.merchant.upper().strip()
    style = event.wrap_style
    if style == "card":
        city, state = rng.choice(_CITIES_STATES)
        store = f"#{rng.randint(100, 99999)}"
        mmdd = event.timestamp.strftime("%m%d")
        return f"CHECKCARD {mmdd} {name} {store} {city} {state}"
    if style == "pos":
        city, state = rng.choice(_CITIES_STATES)
        store = f"#{rng.randint(100, 99999)}"
        return f"POS PURCHASE {name} {store} {city} {state}"
    if style == "online":
        tx = _rand_token(rng, 11)
        # Amazon-style with domain
        if "AMZN" in name or "AMAZON" in name:
            return f"AMZN MKTP US*{tx} AMZN.COM/BILL WA"
        domain = rng.choice(("COM", "NET", "ORG"))
        return f"{name}*{tx} {name}.{domain}"
    if style == "sq":
        city, state = rng.choice(_CITIES_STATES)
        return f"SQ *{name} {city} {state}"
    if style == "ach":
        return f"ACH DEBIT {name} AUTOPAY"
    if style == "dd":
        # Avoid double-tagging when the canonical name already contains
        # "DIRECT DEPOSIT" / "DIRECT DEP".
        if "DIRECT DEP" in name:
            return f"DD {name}"
        return f"DD DIRECT DEP {name}"
    if style == "sub":
        phone = (
            f"{rng.randint(800, 888)}-"
            f"{rng.randint(100, 999)}-"
            f"{rng.randint(1000, 9999)}"
        )
        state = rng.choice(_CITIES_STATES)[1]
        return f"{name} {phone} {state}"
    if style == "atm":
        bank = rng.choice(("CHASE", "BOFA", "WELLS", "CITI"))
        mmdd = event.timestamp.strftime("%m/%d")
        return f"ATM WITHDRAWAL {mmdd} {bank} ATM #{rng.randint(1000, 9999)}"
    if style == "venmo":
        first_last = rng.choice((
            "JANE D", "MIKE S", "ALEX P", "CHRIS L", "SAM R",
            "TAYLOR J", "PAT K", "JORDAN M",
        ))
        ref = rng.randint(10**9, 10**10 - 1)
        return f"VENMO PAYMENT {ref} {first_last}"
    if style == "transfer":
        ref = rng.randint(10**8, 10**9 - 1)
        return f"ONLINE TRANSFER TO SAVINGS REF#{ref}"
    if style == "check":
        ref = rng.randint(1000, 9999)
        return f"CHECK PAID #{ref} {name}"
    # Default: plain card.
    city, state = rng.choice(_CITIES_STATES)
    store = f"#{rng.randint(100, 99999)}"
    mmdd = event.timestamp.strftime("%m%d")
    return f"CHECKCARD {mmdd} {name} {store} {city} {state}"


# ----------------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------------


class PersonaGenerator:
    """Generate synthetic multi-month financial lives.

    Args:
        merchant_db_path: Path to the curated merchant JSON. Defaults to
            the ``data/merchants/merchants.json`` shipped with the
            repository.

    Example::

        gen = PersonaGenerator()
        persona = gen.generate("salaried", months=3, seed=42)
        print(persona.transactions.head())
    """

    def __init__(self, merchant_db_path: Path | str | None = None) -> None:
        if merchant_db_path is None:
            merchant_db_path = (
                Path(__file__).resolve().parents[2]
                / "data"
                / "merchants"
                / "merchants.json"
            )
        path = Path(merchant_db_path)
        if not path.exists():
            msg = f"Merchant DB not found at {path}"
            raise CashPulseError(msg)
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        self._merchant_pool: dict[tuple[str, str], list[str]] = (
            self._build_merchant_pool(raw["categories"])
        )
        # Top up taxonomy slots the curated dictionary doesn't fully cover.
        for key, names in _SYNTHETIC_MERCHANT_BACKFILL.items():
            pool = self._merchant_pool.setdefault(key, [])
            for n in names:
                if n not in pool:
                    pool.append(n)
        self._validate_taxonomy_alignment()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        persona_type: str,
        *,
        months: int = 12,
        anomalies: Sequence[str] | None = None,
        seed: int | None = None,
        start_date: date | None = None,
        account_id: str | None = None,
    ) -> PersonaData:
        """Generate ``months`` of synthetic transactions for ``persona_type``.

        Args:
            persona_type: One of :data:`PERSONA_TYPES`.
            months: Number of months to simulate (default 12).
            anomalies: Optional iterable of anomaly types to inject. Each
                must be in :data:`ANOMALY_TYPES`.
            seed: RNG seed for reproducibility.
            start_date: First simulated day. Defaults to ``2024-01-01``.
            account_id: Override the generated account identifier.

        Returns:
            :class:`PersonaData` with transactions + ground truth +
            metadata.
        """
        if persona_type not in PERSONA_TYPES:
            msg = (
                f"Unknown persona_type {persona_type!r}; "
                f"valid: {PERSONA_TYPES}"
            )
            raise CashPulseError(msg)
        anomalies = tuple(anomalies or ())
        for a in anomalies:
            if a not in ANOMALY_TYPES:
                msg = f"Unknown anomaly {a!r}; valid: {ANOMALY_TYPES}"
                raise CashPulseError(msg)
        if months < 1:
            raise CashPulseError("months must be >= 1")
        if start_date is None:
            start_date = date(2024, 1, 1)
        end_date = _add_months(start_date, months)
        seed_value = 42 if seed is None else int(seed)
        rng = random.Random(seed_value)
        np_rng = np.random.default_rng(seed_value)
        if account_id is None:
            account_id = f"synthetic-{persona_type}-{seed_value:04d}-checking"
        source_file = f"synthetic/{persona_type}_seed_{seed_value:04d}.csv"

        builder = _PERSONA_BUILDERS[persona_type]
        config, events, recurring, income_events = builder(
            self, rng, np_rng, start_date, end_date
        )
        events, anomaly_overdraft_dates = self._inject_anomalies(
            persona_type=persona_type,
            events=events,
            recurring=recurring,
            income_events=income_events,
            anomalies=anomalies,
            rng=rng,
            np_rng=np_rng,
            start_date=start_date,
            end_date=end_date,
        )

        events.sort(key=lambda e: e.timestamp)
        opening_balance = float(config["opening_balance"])
        df, gt_df, overdraft_events = self._assemble_dataframes(
            events,
            opening_balance=opening_balance,
            account_id=account_id,
            source_file=source_file,
            rng=rng,
        )
        # Anomaly-injected overdraft dates take precedence (already inside
        # `overdraft_events` from the balance walk, but make sure
        # explicit-injected ones are represented even on the very last day).
        for d in anomaly_overdraft_dates:
            if d not in overdraft_events:
                overdraft_events.append(d)
        overdraft_events.sort()

        metadata = {
            "persona_type": persona_type,
            "months": months,
            "seed": seed_value,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "anomalies": list(anomalies),
            "account_id": account_id,
            "source_file": source_file,
            "opening_balance": opening_balance,
            "config_label": config["label"],
        }
        return PersonaData(
            transactions=df,
            ground_truth=gt_df,
            metadata=metadata,
            overdraft_events=overdraft_events,
            recurring_charges=recurring,
            income_events=income_events,
        )

    # ------------------------------------------------------------------
    # Merchant pool
    # ------------------------------------------------------------------

    @staticmethod
    def _build_merchant_pool(
        categories: dict[str, dict[str, list[Any]]],
    ) -> dict[tuple[str, str], list[str]]:
        """Build (cat, sub) -> [canonical names].

        Aliases in the curated dictionary exist so the rule-engine can map
        merchant variants back to the canonical name. They are NOT valid
        standalone descriptions on their own ("PAYROLL", "DIRECT DEP"
        aren't realistic bank descriptions in isolation), so the
        synthesizer only emits canonical names.
        """
        pool: dict[tuple[str, str], list[str]] = {}
        for cat, subs in categories.items():
            for sub, entries in subs.items():
                names: list[str] = []
                for entry in entries:
                    if isinstance(entry, str):
                        names.append(entry)
                    elif isinstance(entry, dict):
                        names.append(str(entry["name"]))
                pool[(cat, sub)] = names
        return pool

    def _validate_taxonomy_alignment(self) -> None:
        """Every (cat, sub) the generator emits MUST exist in taxonomy."""
        unknown = []
        for cat, sub in self._merchant_pool:
            if cat not in CATEGORIES:
                unknown.append(f"{cat!r}")
                continue
            if sub not in CATEGORIES[cat]:
                unknown.append(f"{cat!r}/{sub!r}")
        # Don't fail — the merchant dictionary may carry niche entries. We
        # only emit events for keys we explicitly target in the builders,
        # which all live in taxonomy.py.
        if unknown:
            logger.debug(
                "Merchant pool has %d entries outside taxonomy: %s",
                len(unknown),
                ", ".join(unknown[:5]),
            )

    def _merchant(
        self,
        category: str,
        subcategory: str,
        rng: random.Random,
        *,
        fallback: str | None = None,
    ) -> str:
        """Pick a random merchant name from the pool for ``(cat, sub)``."""
        pool = self._merchant_pool.get((category, subcategory), [])
        if pool:
            return rng.choice(pool)
        if fallback is not None:
            return fallback
        return f"{subcategory.upper().replace('/', ' ')} VENDOR"

    # ------------------------------------------------------------------
    # Common event helpers used by persona builders
    # ------------------------------------------------------------------

    def _biweekly_paychecks(
        self,
        amount: float,
        *,
        stddev: float,
        start_date: date,
        end_date: date,
        np_rng: np.random.Generator,
        first_payday_offset_days: int = 5,
        subcategory: str = "Salary/Wages",
        merchant_pool: tuple[str, ...] = (),
        rng: random.Random | None = None,
    ) -> tuple[list[_Event], list[dict[str, Any]]]:
        """Schedule biweekly direct deposits. Returns events + income log."""
        events: list[_Event] = []
        log: list[dict[str, Any]] = []
        payday = start_date + timedelta(days=first_payday_offset_days)
        rng_eff = rng or random.Random(0)
        while payday < end_date:
            # Banks tend to push paydays earlier on weekends.
            shifted = payday
            if shifted.weekday() == 5:  # Sat
                shifted -= timedelta(days=1)
            elif shifted.weekday() == 6:  # Sun
                shifted -= timedelta(days=2)
            amt = float(np_rng.normal(amount, stddev))
            if amt < amount * 0.7:
                amt = amount * 0.95
            merchant = (
                rng_eff.choice(merchant_pool)
                if merchant_pool
                else self._merchant("Income", subcategory, rng_eff)
            )
            events.append(
                _Event(
                    timestamp=datetime.combine(shifted, datetime.min.time()),
                    merchant=merchant,
                    amount=round(amt, 2),
                    category="Income",
                    subcategory=subcategory,
                    is_recurring=True,
                    wrap_style="dd",
                )
            )
            log.append({
                "date": shifted,
                "amount": round(amt, 2),
                "category": "Income",
                "subcategory": subcategory,
                "merchant": merchant,
            })
            payday += timedelta(days=14)
        return events, log

    def _monthly_inflow(
        self,
        amount: float,
        *,
        stddev: float,
        start_date: date,
        end_date: date,
        day_of_month: int,
        np_rng: np.random.Generator,
        rng: random.Random,
        subcategory: str = "Salary/Wages",
        merchant: str | None = None,
        wrap_style: str = "dd",
        anomaly_label: str | None = None,
    ) -> tuple[list[_Event], list[dict[str, Any]]]:
        """One inflow per month on ``day_of_month`` (clamped to month length)."""
        events: list[_Event] = []
        log: list[dict[str, Any]] = []
        cursor = start_date.replace(day=1)
        while cursor < end_date:
            month_len = calendar.monthrange(cursor.year, cursor.month)[1]
            day = min(day_of_month, month_len)
            scheduled = cursor.replace(day=day)
            if start_date <= scheduled < end_date:
                amt = (
                    float(np_rng.normal(amount, stddev))
                    if stddev > 0
                    else float(amount)
                )
                amt = max(amt, 0.1)
                m = merchant or self._merchant("Income", subcategory, rng)
                events.append(
                    _Event(
                        timestamp=datetime.combine(scheduled, datetime.min.time()),
                        merchant=m,
                        amount=round(amt, 2),
                        category="Income",
                        subcategory=subcategory,
                        is_recurring=True,
                        wrap_style=wrap_style,
                        anomaly_label=anomaly_label,
                    )
                )
                log.append({
                    "date": scheduled,
                    "amount": round(amt, 2),
                    "category": "Income",
                    "subcategory": subcategory,
                    "merchant": m,
                })
            cursor = _next_month(cursor)
        return events, log

    def _recurring_outflow(
        self,
        *,
        merchant: str,
        amount: float,
        day_of_month: int,
        start_date: date,
        end_date: date,
        category: str,
        subcategory: str,
        wrap_style: str = "sub",
        starts_after: date | None = None,
        ends_before: date | None = None,
        amount_by_month: dict[int, float] | None = None,
    ) -> tuple[list[_Event], dict[str, Any]]:
        """A monthly recurring charge (rent, sub, gym, etc.).

        ``amount_by_month`` lets callers schedule price increases — keys
        are month indexes from ``start_date`` (0-based).
        """
        events: list[_Event] = []
        cursor = start_date.replace(day=1)
        month_idx = 0
        price_history: list[tuple[date, float]] = []
        while cursor < end_date:
            month_len = calendar.monthrange(cursor.year, cursor.month)[1]
            day = min(day_of_month, month_len)
            scheduled = cursor.replace(day=day)
            if starts_after is not None and scheduled < starts_after:
                cursor = _next_month(cursor)
                month_idx += 1
                continue
            if ends_before is not None and scheduled >= ends_before:
                break
            if start_date <= scheduled < end_date:
                amt = float(amount)
                if amount_by_month:
                    for m, price in sorted(amount_by_month.items()):
                        if month_idx >= m:
                            amt = float(price)
                events.append(
                    _Event(
                        timestamp=datetime.combine(scheduled, datetime.min.time()),
                        merchant=merchant,
                        amount=round(-abs(amt), 2),
                        category=category,
                        subcategory=subcategory,
                        is_recurring=True,
                        wrap_style=wrap_style,
                    )
                )
                price_history.append((scheduled, round(-abs(amt), 2)))
            cursor = _next_month(cursor)
            month_idx += 1
        recurring_record = {
            "merchant": merchant,
            "category": category,
            "subcategory": subcategory,
            "amount": -abs(amount),
            "period_days": 30,
            "occurrences": len(price_history),
            "price_history": price_history,
        }
        return events, recurring_record

    def _discretionary_stream(
        self,
        *,
        category: str,
        subcategory: str,
        monthly_min: float,
        monthly_max: float,
        txns_per_month_range: tuple[int, int],
        start_date: date,
        end_date: date,
        rng: random.Random,
        np_rng: np.random.Generator,
        weekend_bias: float = 0.5,
        wrap_style: str = "card",
        monthly_growth_factor: float = 1.0,
    ) -> list[_Event]:
        """Generate per-month sampled discretionary spending in a category."""
        events: list[_Event] = []
        cursor = start_date.replace(day=1)
        month_idx = 0
        while cursor < end_date:
            month_len = calendar.monthrange(cursor.year, cursor.month)[1]
            month_start = max(cursor, start_date)
            month_end = min(
                cursor + timedelta(days=month_len),
                end_date,
            )
            days_in_month = (month_end - month_start).days
            if days_in_month <= 0:
                cursor = _next_month(cursor)
                month_idx += 1
                continue
            growth = monthly_growth_factor**month_idx
            month_budget = float(
                np_rng.uniform(monthly_min, monthly_max) * growth
            )
            n_txns = rng.randint(*txns_per_month_range)
            n_txns = max(1, n_txns)
            split = _sample_split(n_txns, np_rng)
            amounts = [month_budget * frac for frac in split]
            for amt in amounts:
                offset_days = self._sample_offset_day(
                    days_in_month, rng, weekend_bias, month_start
                )
                txn_date = month_start + timedelta(days=offset_days)
                if not (start_date <= txn_date < end_date):
                    continue
                merchant = self._merchant(category, subcategory, rng)
                events.append(
                    _Event(
                        timestamp=datetime.combine(
                            txn_date,
                            datetime.min.time().replace(hour=rng.randint(7, 22)),
                        ),
                        merchant=merchant,
                        amount=round(-abs(amt), 2),
                        category=category,
                        subcategory=subcategory,
                        is_recurring=False,
                        wrap_style=wrap_style,
                    )
                )
            cursor = _next_month(cursor)
            month_idx += 1
        return events

    @staticmethod
    def _sample_offset_day(
        days_in_month: int,
        rng: random.Random,
        weekend_bias: float,
        month_start: date,
    ) -> int:
        """Pick a day-of-month offset, optionally biased toward weekends."""
        if weekend_bias <= 0.5:
            return rng.randint(0, days_in_month - 1)
        # Build a small weight vector that favours weekends.
        weights: list[float] = []
        for d in range(days_in_month):
            day = month_start + timedelta(days=d)
            weights.append(2.0 if day.weekday() >= 5 else 1.0)
        chosen = rng.choices(range(days_in_month), weights=weights, k=1)[0]
        return chosen

    # ------------------------------------------------------------------
    # Anomaly injection
    # ------------------------------------------------------------------

    def _inject_anomalies(
        self,
        *,
        persona_type: str,
        events: list[_Event],
        recurring: list[dict[str, Any]],
        income_events: list[dict[str, Any]],
        anomalies: tuple[str, ...],
        rng: random.Random,
        np_rng: np.random.Generator,
        start_date: date,
        end_date: date,
    ) -> tuple[list[_Event], list[date]]:
        explicit_overdraft_dates: list[date] = []
        if not anomalies:
            return events, explicit_overdraft_dates

        for anomaly in anomalies:
            if anomaly == "drift":
                events = self._inject_drift(events, start_date, end_date, rng)
            elif anomaly == "creep":
                events = self._inject_creep(
                    events, recurring, start_date, end_date, rng
                )
            elif anomaly == "inflation":
                events = self._inject_inflation(
                    events, income_events, start_date, end_date, np_rng
                )
            elif anomaly == "overdraft":
                events, dates = self._inject_overdraft(
                    events, income_events, start_date, end_date, rng
                )
                explicit_overdraft_dates.extend(dates)
            elif anomaly == "cashflow":
                events = self._inject_cashflow_anomaly(
                    events, start_date, end_date, rng, np_rng
                )
        return events, explicit_overdraft_dates

    def _inject_drift(
        self,
        events: list[_Event],
        start_date: date,
        end_date: date,
        rng: random.Random,
    ) -> list[_Event]:
        """Slowly inflate one category 5-8% per month over 4+ months."""
        target_category, target_sub = rng.choice((
            ("Food", "Dining Out"),
            ("Food", "Coffee Shops"),
            ("Shopping", "Clothing"),
            ("Food", "Delivery/Takeout"),
        ))
        monthly_growth = 1.0 + rng.uniform(0.05, 0.08)
        for ev in events:
            if ev.category != target_category or ev.subcategory != target_sub:
                continue
            month_idx = _months_between(start_date, ev.timestamp.date())
            factor = monthly_growth**month_idx
            ev.amount = round(ev.amount * factor, 2)
            ev.anomaly_label = "drift"
        return events

    def _inject_creep(
        self,
        events: list[_Event],
        recurring: list[dict[str, Any]],
        start_date: date,
        end_date: date,
        rng: random.Random,
    ) -> list[_Event]:
        """Bump 2-3 subscriptions by $1-3 and add 1-2 new ones never cancelled."""
        # Pick recurring outflows in the subscription category.
        sub_streams = [
            r for r in recurring
            if r["category"] == "Subscriptions & Recurring"
        ]
        rng.shuffle(sub_streams)
        bumped = sub_streams[: min(3, len(sub_streams))]
        bump_amounts = {
            r["merchant"]: round(rng.uniform(1.0, 3.0), 2) for r in bumped
        }
        bump_after_month = {
            r["merchant"]: rng.randint(2, 5) for r in bumped
        }
        for ev in events:
            if ev.category != "Subscriptions & Recurring":
                continue
            if ev.merchant not in bump_amounts:
                continue
            month_idx = _months_between(start_date, ev.timestamp.date())
            if month_idx >= bump_after_month[ev.merchant]:
                ev.amount = round(ev.amount - bump_amounts[ev.merchant], 2)
                ev.anomaly_label = "creep"

        # Add 1-2 new subscriptions that start mid-window and never end.
        n_new = rng.randint(1, 2)
        for _ in range(n_new):
            sub_options = (
                ("Streaming", rng.uniform(8.99, 16.99)),
                ("Software/SaaS", rng.uniform(9.99, 29.99)),
                ("Memberships", rng.uniform(25.0, 89.0)),
            )
            subcategory, amount = rng.choice(sub_options)
            merchant = self._merchant(
                "Subscriptions & Recurring", subcategory, rng
            )
            start_after = start_date + timedelta(
                days=rng.randint(60, 180)
            )
            new_events, record = self._recurring_outflow(
                merchant=merchant,
                amount=amount,
                day_of_month=rng.randint(8, 25),
                start_date=start_date,
                end_date=end_date,
                category="Subscriptions & Recurring",
                subcategory=subcategory,
                starts_after=start_after,
            )
            for ev in new_events:
                ev.anomaly_label = "creep"
            events.extend(new_events)
            recurring.append(record)
        return events

    def _inject_inflation(
        self,
        events: list[_Event],
        income_events: list[dict[str, Any]],
        start_date: date,
        end_date: date,
        np_rng: np.random.Generator,
    ) -> list[_Event]:
        """+15% income at month 6; dining +40%, shopping +35% afterwards."""
        bump_after = _add_months(start_date, 6)
        for ev in events:
            if ev.timestamp.date() < bump_after:
                continue
            if ev.category == "Income":
                ev.amount = round(ev.amount * 1.15, 2)
                ev.anomaly_label = "inflation"
                continue
            if ev.category == "Food" and ev.subcategory in (
                "Dining Out", "Coffee Shops", "Delivery/Takeout",
            ):
                ev.amount = round(ev.amount * 1.40, 2)
                ev.anomaly_label = "inflation"
            elif ev.category == "Shopping":
                ev.amount = round(ev.amount * 1.35, 2)
                ev.anomaly_label = "inflation"
        # Update income log
        for inc in income_events:
            if inc["date"] >= bump_after:
                inc["amount"] = round(inc["amount"] * 1.15, 2)
        return events

    def _inject_overdraft(
        self,
        events: list[_Event],
        income_events: list[dict[str, Any]],
        start_date: date,
        end_date: date,
        rng: random.Random,
    ) -> tuple[list[_Event], list[date]]:
        """Stack expenses 2-3 days before a payday to push balance negative."""
        if not income_events:
            return events, []
        # Pick 2-3 paydays to stress, skipping the very first one.
        candidates = [inc["date"] for inc in income_events[1:]]
        rng.shuffle(candidates)
        targets = candidates[: min(3, len(candidates))]
        engineered_dates: list[date] = []
        for payday in targets:
            stress_day = payday - timedelta(days=rng.randint(2, 3))
            # Pile on 3 large card charges that day.
            for _ in range(rng.randint(3, 4)):
                subcategory = rng.choice(("Groceries", "Dining Out"))
                category = "Food"
                merchant = self._merchant(category, subcategory, rng)
                amount = -round(rng.uniform(80.0, 220.0), 2)
                events.append(
                    _Event(
                        timestamp=datetime.combine(
                            stress_day,
                            datetime.min.time().replace(hour=rng.randint(8, 21)),
                        ),
                        merchant=merchant,
                        amount=amount,
                        category=category,
                        subcategory=subcategory,
                        is_recurring=False,
                        wrap_style="card",
                        anomaly_label="overdraft",
                    )
                )
            engineered_dates.append(stress_day)
        return events, engineered_dates

    def _inject_cashflow_anomaly(
        self,
        events: list[_Event],
        start_date: date,
        end_date: date,
        rng: random.Random,
        np_rng: np.random.Generator,
    ) -> list[_Event]:
        """Random burst day with 3x normal spend or a missing income."""
        # Burst day: pick a random day, add 5-8 small card charges.
        total_days = (end_date - start_date).days
        burst_day = start_date + timedelta(days=rng.randint(15, max(16, total_days - 10)))
        for _ in range(rng.randint(5, 8)):
            merchant = self._merchant("Food", "Coffee Shops", rng)
            amount = -round(rng.uniform(8.0, 18.0), 2)
            events.append(
                _Event(
                    timestamp=datetime.combine(
                        burst_day,
                        datetime.min.time().replace(hour=rng.randint(7, 22)),
                    ),
                    merchant=merchant,
                    amount=amount,
                    category="Food",
                    subcategory="Coffee Shops",
                    is_recurring=False,
                    wrap_style="sq",
                    anomaly_label="cashflow",
                )
            )
        # 3x spend day: pick another day, big single charge.
        spike_day = start_date + timedelta(days=rng.randint(20, max(21, total_days - 5)))
        merchant = self._merchant("Shopping", "Electronics", rng)
        events.append(
            _Event(
                timestamp=datetime.combine(
                    spike_day,
                    datetime.min.time().replace(hour=rng.randint(10, 20)),
                ),
                merchant=merchant,
                amount=-round(rng.uniform(450.0, 1200.0), 2),
                category="Shopping",
                subcategory="Electronics",
                is_recurring=False,
                wrap_style="online",
                anomaly_label="cashflow",
            )
        )
        return events

    # ------------------------------------------------------------------
    # Assemble final DataFrames + balance walk
    # ------------------------------------------------------------------

    def _assemble_dataframes(
        self,
        events: Sequence[_Event],
        *,
        opening_balance: float,
        account_id: str,
        source_file: str,
        rng: random.Random,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[date]]:
        rows: list[dict[str, Any]] = []
        gt_rows: list[dict[str, Any]] = []
        balance = float(opening_balance)
        overdraft_seen: set[date] = set()
        overdraft_events: list[date] = []
        for ev in events:
            description = _format_description(ev, rng)
            balance = round(balance + ev.amount, 2)
            rows.append({
                "date": pd.Timestamp(ev.timestamp),
                "description": description,
                "amount": float(ev.amount),
                "balance": float(balance),
                "account_id": account_id,
                "source_file": source_file,
                "raw_category": None,
            })
            gt_rows.append({
                "ground_truth_category": ev.category,
                "ground_truth_subcategory": ev.subcategory,
                "is_recurring_ground_truth": bool(ev.is_recurring),
                "anomaly_label": ev.anomaly_label,
            })
            if balance < 0 and ev.timestamp.date() not in overdraft_seen:
                overdraft_seen.add(ev.timestamp.date())
                overdraft_events.append(ev.timestamp.date())

        df = pd.DataFrame(rows, columns=list(UNIFIED_COLUMNS))
        df["date"] = pd.to_datetime(df["date"])
        df["amount"] = df["amount"].astype("float64")
        df["balance"] = df["balance"].astype("float64")
        df["raw_category"] = df["raw_category"].astype("object")
        gt_df = pd.DataFrame(gt_rows)
        return df, gt_df, overdraft_events


# ----------------------------------------------------------------------------
# Per-persona builders
# ----------------------------------------------------------------------------


def _build_salaried(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[
    dict[str, Any],
    list[_Event],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Stable salaried — $55K/yr biweekly, modest discretionary, savings."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []

    income_events, income_log = gen._biweekly_paychecks(
        amount=2115.0,
        stddev=40.0,
        start_date=start_date,
        end_date=end_date,
        np_rng=np_rng,
        rng=rng,
    )
    events.extend(income_events)

    rent_events, rent_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Rent/Mortgage", rng),
        amount=1200.0,
        day_of_month=1,
        start_date=start_date,
        end_date=end_date,
        category="Housing",
        subcategory="Rent/Mortgage",
        wrap_style="ach",
    )
    events.extend(rent_events)
    recurring.append(rent_rec)

    utilities_events, util_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Utilities", rng),
        amount=150.0,
        day_of_month=18,
        start_date=start_date,
        end_date=end_date,
        category="Housing",
        subcategory="Utilities",
        wrap_style="ach",
    )
    events.extend(utilities_events)
    recurring.append(util_rec)

    subs = (
        ("NETFLIX", 15.49, "Streaming", 14),
        ("SPOTIFY USA", 10.99, "Streaming", 7),
        ("EQUINOX GYM", 35.0, "Memberships", 5),
        ("ICLOUD STORAGE", 2.99, "Cloud Storage", 22),
    )
    for merchant, amount, subcat, dom in subs:
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant,
            amount=amount,
            day_of_month=dom,
            start_date=start_date,
            end_date=end_date,
            category="Subscriptions & Recurring",
            subcategory=subcat,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Groceries",
        monthly_min=300.0, monthly_max=400.0,
        txns_per_month_range=(5, 8),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        weekend_bias=0.8,
        wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Dining Out",
        monthly_min=150.0, monthly_max=250.0,
        txns_per_month_range=(4, 8),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        weekend_bias=0.8,
        wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Coffee Shops",
        monthly_min=40.0, monthly_max=90.0,
        txns_per_month_range=(8, 16),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        wrap_style="sq",
    ))
    events.extend(gen._discretionary_stream(
        category="Transportation", subcategory="Fuel",
        monthly_min=120.0, monthly_max=180.0,
        txns_per_month_range=(3, 5),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Shopping", subcategory="Clothing",
        monthly_min=50.0, monthly_max=200.0,
        txns_per_month_range=(1, 3),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        wrap_style="online",
    ))
    events.extend(gen._discretionary_stream(
        category="Financial", subcategory="Savings Transfer",
        monthly_min=200.0, monthly_max=400.0,
        txns_per_month_range=(1, 1),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        wrap_style="transfer",
    ))

    config = {"label": "Stable Salaried $55K", "opening_balance": 2500.0}
    return config, events, recurring, income_log


def _build_high_earner(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[_Event], list[dict[str, Any]], list[dict[str, Any]]]:
    """High earner $120K — premium subs, rent bump at month 8."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []

    income_events, income_log = gen._monthly_inflow(
        amount=7200.0, stddev=120.0,
        start_date=start_date, end_date=end_date,
        day_of_month=1,
        np_rng=np_rng, rng=rng,
    )
    events.extend(income_events)

    # Rent: $2400 → $2600 at month 8 (lease renewal).
    bump_after = _add_months(start_date, 8)
    rent_landlord = gen._merchant("Housing", "Rent/Mortgage", rng)
    rent_part1, rent_rec1 = gen._recurring_outflow(
        merchant=rent_landlord, amount=2400.0,
        day_of_month=1,
        start_date=start_date, end_date=bump_after,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="ach",
    )
    rent_part2, rent_rec2 = gen._recurring_outflow(
        merchant=rent_landlord, amount=2600.0,
        day_of_month=1,
        start_date=bump_after, end_date=end_date,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="ach",
    )
    events.extend(rent_part1)
    events.extend(rent_part2)
    recurring.append({**rent_rec1, "occurrences": rent_rec1["occurrences"] + rent_rec2["occurrences"]})

    util_events, util_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Utilities", rng),
        amount=220.0, day_of_month=15,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Utilities", wrap_style="ach",
    )
    events.extend(util_events)
    recurring.append(util_rec)

    subs = (
        ("NETFLIX PREMIUM", 22.99, "Streaming", 14),
        ("SPOTIFY PREMIUM", 10.99, "Streaming", 4),
        ("APPLE ONE PREMIER", 32.95, "Streaming", 9),
        ("NYTIMES", 17.00, "News/Media", 18),
        ("ADOBE CC", 54.99, "Software/SaaS", 3),
        ("CHATGPT PLUS", 20.00, "Software/SaaS", 20),
        ("EQUINOX", 89.0, "Memberships", 5),
    )
    for merchant, amount, subcat, dom in subs:
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant, amount=amount, day_of_month=dom,
            start_date=start_date, end_date=end_date,
            category="Subscriptions & Recurring", subcategory=subcat,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    # Discretionary trends UP each quarter.
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Dining Out",
        monthly_min=500.0, monthly_max=800.0,
        txns_per_month_range=(8, 14),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        weekend_bias=0.7, wrap_style="card",
        monthly_growth_factor=1.03,
    ))
    events.extend(gen._discretionary_stream(
        category="Shopping", subcategory="Clothing",
        monthly_min=400.0, monthly_max=700.0,
        txns_per_month_range=(3, 6),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng,
        wrap_style="online",
        monthly_growth_factor=1.025,
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Groceries",
        monthly_min=450.0, monthly_max=650.0,
        txns_per_month_range=(6, 10),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, weekend_bias=0.8, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Travel", subcategory="Hotels/Lodging",
        monthly_min=0.0, monthly_max=600.0,
        txns_per_month_range=(0, 2),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="online",
    ))
    events.extend(gen._discretionary_stream(
        category="Financial", subcategory="Investment Transfer",
        monthly_min=800.0, monthly_max=1500.0,
        txns_per_month_range=(1, 1),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="transfer",
    ))

    config = {"label": "High Earner $120K", "opening_balance": 8000.0}
    return config, events, recurring, income_log


def _build_freelancer(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[_Event], list[dict[str, Any]], list[dict[str, Any]]]:
    """Freelancer — log-normal monthly income, seasonal swing."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []
    income_log: list[dict[str, Any]] = []

    # Income: 3-5 small client payments per month with log-normal sum.
    cursor = start_date.replace(day=1)
    while cursor < end_date:
        month_index = _months_between(start_date, cursor)
        # Q1 slow (months 0-2), Q4 strong (months 9-11) — assume start in Jan.
        season_factor = 0.7 if month_index % 12 < 3 else (
            1.3 if month_index % 12 >= 9 else 1.0
        )
        target_monthly = float(np_rng.lognormal(mean=np.log(5000.0), sigma=0.4))
        target_monthly *= season_factor
        n_payments = rng.randint(3, 5)
        weights = np_rng.dirichlet(np.ones(n_payments))
        for w in weights:
            offset = rng.randint(0, 27)
            day = cursor + timedelta(days=offset)
            if not (start_date <= day < end_date):
                continue
            amount = round(float(target_monthly * w), 2)
            if amount < 50:
                continue
            merchant = gen._merchant("Income", "Freelance/Contract", rng)
            events.append(
                _Event(
                    timestamp=datetime.combine(day, datetime.min.time()),
                    merchant=merchant,
                    amount=amount,
                    category="Income",
                    subcategory="Freelance/Contract",
                    is_recurring=False,
                    wrap_style="dd",
                )
            )
            income_log.append({
                "date": day, "amount": amount,
                "category": "Income", "subcategory": "Freelance/Contract",
                "merchant": merchant,
            })
        cursor = _next_month(cursor)

    # Sort income events so anomaly injection (overdraft) can target the
    # next-payday calendar correctly.
    income_log.sort(key=lambda x: x["date"])

    rent_events, rent_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Rent/Mortgage", rng),
        amount=1450.0, day_of_month=1,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="ach",
    )
    events.extend(rent_events)
    recurring.append(rent_rec)

    for merchant, amount, subcat, dom in (
        ("NETFLIX", 15.49, "Streaming", 14),
        ("SPOTIFY USA", 10.99, "Streaming", 7),
        ("ADOBE CC", 54.99, "Software/SaaS", 3),
    ):
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant, amount=amount, day_of_month=dom,
            start_date=start_date, end_date=end_date,
            category="Subscriptions & Recurring", subcategory=subcat,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Groceries",
        monthly_min=250.0, monthly_max=400.0,
        txns_per_month_range=(5, 9),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, weekend_bias=0.7, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Coffee Shops",
        monthly_min=80.0, monthly_max=150.0,
        txns_per_month_range=(15, 22),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="sq",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Dining Out",
        monthly_min=200.0, monthly_max=400.0,
        txns_per_month_range=(6, 12),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Transportation", subcategory="Rideshare",
        monthly_min=80.0, monthly_max=180.0,
        txns_per_month_range=(8, 14),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="online",
    ))

    config = {"label": "Freelancer (irregular income)", "opening_balance": 4000.0}
    return config, events, recurring, income_log


def _build_paycheck_to_paycheck(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[_Event], list[dict[str, Any]], list[dict[str, Any]]]:
    """Paycheck-to-paycheck $38K — biweekly, low balance, prone to overdraft."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []

    income_events, income_log = gen._biweekly_paychecks(
        amount=1460.0, stddev=30.0,
        start_date=start_date, end_date=end_date,
        np_rng=np_rng, rng=rng,
    )
    events.extend(income_events)

    rent_events, rent_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Rent/Mortgage", rng),
        amount=950.0, day_of_month=1,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="check",
    )
    events.extend(rent_events)
    recurring.append(rent_rec)

    util_events, util_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Utilities", rng),
        amount=110.0, day_of_month=20,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Utilities", wrap_style="ach",
    )
    events.extend(util_events)
    recurring.append(util_rec)

    for merchant, amount, subcat, dom in (
        ("NETFLIX", 9.99, "Streaming", 16),
        ("METRO PCS WIRELESS", 50.0, "Utilities", 22),
    ):
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant, amount=amount, day_of_month=dom,
            start_date=start_date, end_date=end_date,
            category=(
                "Subscriptions & Recurring"
                if subcat == "Streaming" else "Housing"
            ),
            subcategory=subcat,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Groceries",
        monthly_min=200.0, monthly_max=320.0,
        txns_per_month_range=(4, 7),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, weekend_bias=0.6, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Delivery/Takeout",
        monthly_min=60.0, monthly_max=140.0,
        txns_per_month_range=(3, 6),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Transportation", subcategory="Fuel",
        monthly_min=80.0, monthly_max=140.0,
        txns_per_month_range=(2, 4),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Financial", subcategory="ATM Withdrawals",
        monthly_min=40.0, monthly_max=120.0,
        txns_per_month_range=(2, 4),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="atm",
    ))

    config = {
        "label": "Paycheck-to-Paycheck $38K",
        "opening_balance": 450.0,
    }
    return config, events, recurring, income_log


def _build_subscription_zombie(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[_Event], list[dict[str, Any]], list[dict[str, Any]]]:
    """Subscription zombie — 15+ subscriptions, several with gradual hikes."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []

    income_events, income_log = gen._monthly_inflow(
        amount=3900.0, stddev=50.0,
        start_date=start_date, end_date=end_date,
        day_of_month=15, np_rng=np_rng, rng=rng,
    )
    events.extend(income_events)

    rent_events, rent_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Rent/Mortgage", rng),
        amount=1500.0, day_of_month=1,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="ach",
    )
    events.extend(rent_events)
    recurring.append(rent_rec)

    # 16 subscriptions, some with price increases.
    subs = [
        ("NETFLIX", 15.49, "Streaming", 14, {6: 17.99}),
        ("HULU", 11.99, "Streaming", 8, None),
        ("DISNEY PLUS", 7.99, "Streaming", 12, {4: 10.99}),
        ("HBO MAX", 15.99, "Streaming", 9, None),
        ("APPLE TV PLUS", 9.99, "Streaming", 11, None),
        ("PEACOCK TV", 5.99, "Streaming", 17, None),
        ("PARAMOUNT PLUS", 11.99, "Streaming", 21, None),
        ("SPOTIFY USA", 10.99, "Streaming", 4, None),
        ("APPLE MUSIC", 10.99, "Streaming", 6, None),
        ("YOUTUBE PREMIUM", 13.99, "Streaming", 19, {7: 15.99}),
        ("AUDIBLE", 14.95, "News/Media", 13, None),
        ("NYT DIGITAL", 17.0, "News/Media", 22, None),
        ("MEDIUM", 5.0, "News/Media", 24, None),
        ("PLANET FITNESS", 22.99, "Memberships", 5, None),
        ("CLASSPASS", 89.0, "Memberships", 26, None),
        ("ICLOUD STORAGE", 9.99, "Cloud Storage", 23, None),
        ("DROPBOX PLUS", 11.99, "Cloud Storage", 18, None),
    ]
    for merchant, amount, subcat, dom, bumps in subs:
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant, amount=amount, day_of_month=dom,
            start_date=start_date, end_date=end_date,
            category="Subscriptions & Recurring", subcategory=subcat,
            amount_by_month=bumps,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Groceries",
        monthly_min=300.0, monthly_max=420.0,
        txns_per_month_range=(5, 8),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, weekend_bias=0.7, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Dining Out",
        monthly_min=180.0, monthly_max=350.0,
        txns_per_month_range=(6, 12),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))

    config = {"label": "Subscription Zombie $65K", "opening_balance": 3000.0}
    return config, events, recurring, income_log


def _build_couple(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[_Event], list[dict[str, Any]], list[dict[str, Any]]]:
    """Couple — two biweekly income streams offset by a week."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []

    # Partner A: biweekly $2800
    a_events, a_log = gen._biweekly_paychecks(
        amount=2800.0, stddev=60.0,
        start_date=start_date, end_date=end_date,
        first_payday_offset_days=5, np_rng=np_rng, rng=rng,
        merchant_pool=("ACME CORP PAYROLL", "ALPHA INDUSTRIES PAYROLL"),
    )
    events.extend(a_events)

    # Partner B: biweekly $2600 offset by 7 days
    b_events, b_log = gen._biweekly_paychecks(
        amount=2600.0, stddev=50.0,
        start_date=start_date, end_date=end_date,
        first_payday_offset_days=12, np_rng=np_rng, rng=rng,
        merchant_pool=("BETA CORP PAYROLL", "GAMMA TECH PAYROLL"),
    )
    events.extend(b_events)
    income_log = sorted(a_log + b_log, key=lambda x: x["date"])

    rent_events, rent_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Rent/Mortgage", rng),
        amount=2200.0, day_of_month=1,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="ach",
    )
    events.extend(rent_events)
    recurring.append(rent_rec)

    util_events, util_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Utilities", rng),
        amount=240.0, day_of_month=15,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Utilities", wrap_style="ach",
    )
    events.extend(util_events)
    recurring.append(util_rec)

    for merchant, amount, subcat, dom in (
        ("NETFLIX", 22.99, "Streaming", 14),
        ("SPOTIFY DUO", 14.99, "Streaming", 7),
        ("ICLOUD FAMILY", 9.99, "Cloud Storage", 22),
        ("PELOTON APP", 24.0, "Memberships", 12),
    ):
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant, amount=amount, day_of_month=dom,
            start_date=start_date, end_date=end_date,
            category="Subscriptions & Recurring", subcategory=subcat,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    # Discretionary, ~1.7x the salaried baseline.
    for category, subcat, lo, hi, tx_lo, tx_hi, style in (
        ("Food", "Groceries", 500.0, 700.0, 6, 10, "card"),
        ("Food", "Dining Out", 350.0, 600.0, 8, 14, "card"),
        ("Food", "Coffee Shops", 80.0, 160.0, 12, 22, "sq"),
        ("Transportation", "Fuel", 200.0, 320.0, 4, 7, "card"),
        ("Shopping", "Clothing", 200.0, 400.0, 3, 6, "online"),
        ("Shopping", "Home Goods", 100.0, 280.0, 2, 5, "online"),
        ("Financial", "Savings Transfer", 800.0, 1400.0, 1, 2, "transfer"),
    ):
        events.extend(gen._discretionary_stream(
            category=category, subcategory=subcat,
            monthly_min=lo, monthly_max=hi,
            txns_per_month_range=(tx_lo, tx_hi),
            start_date=start_date, end_date=end_date,
            rng=rng, np_rng=np_rng, weekend_bias=0.7, wrap_style=style,
        ))

    config = {"label": "Couple Joint $140K combined", "opening_balance": 6000.0}
    return config, events, recurring, income_log


def _build_student(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[_Event], list[dict[str, Any]], list[dict[str, Any]]]:
    """College student — irregular part-time + semester spikes."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []
    income_log: list[dict[str, Any]] = []

    # Part-time: weekly-ish inflows around $250-400.
    cursor = start_date
    while cursor < end_date:
        offset = rng.randint(0, 7)
        day = cursor + timedelta(days=offset)
        if start_date <= day < end_date:
            amt = round(float(np_rng.normal(320.0, 60.0)), 2)
            if amt < 100:
                amt = 200.0
            merchant = gen._merchant("Income", "Salary/Wages", rng)
            events.append(
                _Event(
                    timestamp=datetime.combine(day, datetime.min.time()),
                    merchant=merchant, amount=amt,
                    category="Income", subcategory="Salary/Wages",
                    is_recurring=False, wrap_style="dd",
                )
            )
            income_log.append({
                "date": day, "amount": amt,
                "category": "Income", "subcategory": "Salary/Wages",
                "merchant": merchant,
            })
        cursor += timedelta(days=7)

    # Tuition spikes in Aug and Jan if those months fall in the window.
    cursor = start_date.replace(day=1)
    while cursor < end_date:
        if cursor.month in (1, 8):
            tuition_day = cursor.replace(day=min(15, calendar.monthrange(cursor.year, cursor.month)[1]))
            if start_date <= tuition_day < end_date:
                events.append(
                    _Event(
                        timestamp=datetime.combine(tuition_day, datetime.min.time()),
                        merchant=gen._merchant("Education", "Tuition", rng),
                        amount=-round(float(np_rng.uniform(3000.0, 5000.0)), 2),
                        category="Education", subcategory="Tuition",
                        is_recurring=True, wrap_style="ach",
                    )
                )
                events.append(
                    _Event(
                        timestamp=datetime.combine(
                            tuition_day + timedelta(days=2),
                            datetime.min.time(),
                        ),
                        merchant=gen._merchant("Education", "Books/Supplies", rng),
                        amount=-round(float(np_rng.uniform(200.0, 400.0)), 2),
                        category="Education", subcategory="Books/Supplies",
                        is_recurring=False, wrap_style="online",
                    )
                )
        cursor = _next_month(cursor)

    rent_events, rent_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Rent/Mortgage", rng),
        amount=650.0, day_of_month=1,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="check",
    )
    events.extend(rent_events)
    recurring.append(rent_rec)

    for merchant, amount, subcat, dom in (
        ("SPOTIFY STUDENT", 5.99, "Streaming", 7),
        ("HULU STUDENT", 1.99, "Streaming", 14),
    ):
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant, amount=amount, day_of_month=dom,
            start_date=start_date, end_date=end_date,
            category="Subscriptions & Recurring", subcategory=subcat,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Dining Out",
        monthly_min=150.0, monthly_max=280.0,
        txns_per_month_range=(8, 14),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Delivery/Takeout",
        monthly_min=80.0, monthly_max=180.0,
        txns_per_month_range=(5, 10),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Groceries",
        monthly_min=120.0, monthly_max=220.0,
        txns_per_month_range=(3, 6),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Transportation", subcategory="Rideshare",
        monthly_min=40.0, monthly_max=100.0,
        txns_per_month_range=(4, 8),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="online",
    ))

    config = {"label": "College Student $15K part-time", "opening_balance": 1500.0}
    return config, events, recurring, income_log


def _build_retiree(
    gen: PersonaGenerator,
    rng: random.Random,
    np_rng: np.random.Generator,
    start_date: date,
    end_date: date,
) -> tuple[dict[str, Any], list[_Event], list[dict[str, Any]], list[dict[str, Any]]]:
    """Retiree — Social Security + pension, low stable spending."""
    events: list[_Event] = []
    recurring: list[dict[str, Any]] = []

    ss_events, ss_log = gen._monthly_inflow(
        amount=1800.0, stddev=0.0,
        start_date=start_date, end_date=end_date,
        day_of_month=3,
        np_rng=np_rng, rng=rng,
        subcategory="Other Income",
        merchant="SOCIAL SECURITY ADMIN",
        wrap_style="dd",
    )
    events.extend(ss_events)
    pension_events, pension_log = gen._monthly_inflow(
        amount=1700.0, stddev=10.0,
        start_date=start_date, end_date=end_date,
        day_of_month=1,
        np_rng=np_rng, rng=rng,
        subcategory="Other Income",
        merchant="PENSION FUND DEPOSIT",
        wrap_style="dd",
    )
    events.extend(pension_events)
    income_log = sorted(ss_log + pension_log, key=lambda x: x["date"])

    mortgage_events, mort_rec = gen._recurring_outflow(
        merchant="WELLS FARGO MORTGAGE",
        amount=1100.0, day_of_month=5,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Rent/Mortgage", wrap_style="ach",
    )
    events.extend(mortgage_events)
    recurring.append(mort_rec)

    util_events, util_rec = gen._recurring_outflow(
        merchant=gen._merchant("Housing", "Utilities", rng),
        amount=180.0, day_of_month=20,
        start_date=start_date, end_date=end_date,
        category="Housing", subcategory="Utilities", wrap_style="ach",
    )
    events.extend(util_events)
    recurring.append(util_rec)

    health_events, health_rec = gen._recurring_outflow(
        merchant=gen._merchant("Health", "Insurance Premiums", rng),
        amount=180.0, day_of_month=10,
        start_date=start_date, end_date=end_date,
        category="Health", subcategory="Insurance Premiums", wrap_style="ach",
    )
    events.extend(health_events)
    recurring.append(health_rec)

    for merchant, amount, subcat, dom in (
        ("AARP MEMBERSHIP", 4.99, "Memberships", 14),
        ("ROKU CHANNEL", 7.99, "Streaming", 9),
    ):
        sub_events, sub_rec = gen._recurring_outflow(
            merchant=merchant, amount=amount, day_of_month=dom,
            start_date=start_date, end_date=end_date,
            category="Subscriptions & Recurring", subcategory=subcat,
        )
        events.extend(sub_events)
        recurring.append(sub_rec)

    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Groceries",
        monthly_min=260.0, monthly_max=360.0,
        txns_per_month_range=(5, 8),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, weekend_bias=0.4, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Health", subcategory="Pharmacy",
        monthly_min=80.0, monthly_max=160.0,
        txns_per_month_range=(2, 4),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Health", subcategory="Medical/Dental/Vision",
        monthly_min=40.0, monthly_max=200.0,
        txns_per_month_range=(0, 2),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Food", subcategory="Dining Out",
        monthly_min=70.0, monthly_max=160.0,
        txns_per_month_range=(3, 6),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))
    events.extend(gen._discretionary_stream(
        category="Transportation", subcategory="Fuel",
        monthly_min=40.0, monthly_max=90.0,
        txns_per_month_range=(2, 3),
        start_date=start_date, end_date=end_date,
        rng=rng, np_rng=np_rng, wrap_style="card",
    ))

    config = {"label": "Retiree on Fixed Income $42K", "opening_balance": 12000.0}
    return config, events, recurring, income_log


# Registry of persona builders. Each builder accepts
# (generator, rng, np_rng, start_date, end_date) and returns
# (config, events, recurring, income_events).
_PERSONA_BUILDERS = {
    "salaried": _build_salaried,
    "high_earner": _build_high_earner,
    "freelancer": _build_freelancer,
    "paycheck_to_paycheck": _build_paycheck_to_paycheck,
    "subscription_zombie": _build_subscription_zombie,
    "couple": _build_couple,
    "student": _build_student,
    "retiree": _build_retiree,
}


# ----------------------------------------------------------------------------
# Date helpers
# ----------------------------------------------------------------------------


def _add_months(d: date, months: int) -> date:
    """Return ``d`` + ``months``, clamping day-of-month to the new month."""
    month = d.month - 1 + months
    year = d.year + month // 12
    month = month % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _next_month(d: date) -> date:
    return _add_months(d.replace(day=1), 1)


def _months_between(start: date, target: date) -> int:
    """Number of whole months from ``start`` to ``target`` (clipped at 0)."""
    months = (target.year - start.year) * 12 + (target.month - start.month)
    return max(0, months)


def _sample_split(n: int, np_rng: np.random.Generator) -> list[float]:
    """Return ``n`` fractions summing to ~1.0 via a Dirichlet draw."""
    fractions = np_rng.dirichlet(np.ones(n))
    return [float(x) for x in fractions]


__all__ = [
    "ANOMALY_TYPES",
    "PERSONA_TYPES",
    "PersonaData",
    "PersonaGenerator",
]
