"""Tests for the merchant description normaliser.

The normaliser's job is to make ``MerchantDatabase`` lookups easier, not to
produce some platonic-ideal short merchant name. Tests focus on:

* Obvious noise gets stripped (dates, store numbers, state codes, phone
  numbers, reference IDs).
* The signal — the merchant's actual name — survives.
* The result is idempotent.
"""

from __future__ import annotations

import re

import pytest

from cashpulse.categorize.normalizer import MerchantNormalizer


@pytest.fixture
def normalizer() -> MerchantNormalizer:
    return MerchantNormalizer()


# ---------------------------------------------------------------------------
# Signal preservation: known merchant tokens survive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "must_contain"),
    [
        ("CHECKCARD 0301 WALMART SUPERCENTER #1342 AUSTIN TX", ["WALMART"]),
        ("WHOLEFDS MKT #10312 AUSTIN TX", ["WHOLEFDS", "MKT"]),
        ("STARBUCKS STORE 24091 AUSTIN TX", ["STARBUCKS"]),
        ("SHELL OIL 57544102001 AUSTIN TX", ["SHELL", "OIL"]),
        ("NETFLIX.COM 866-579-7172 CA", ["NETFLIX"]),
        ("AMAZON.COM*ML19P34Z2 AMZN.COM/BILL", ["AMAZON"]),
        ("SPOTIFY USA 877-778-9176", ["SPOTIFY"]),
        ("DOORDASH*PANDAEXPRESS WWW.DOORDASH.COM CA", ["DOORDASH"]),
        ("APL*ITUNES.COM/BILL 866-712-7753 CA", ["ITUNES"]),
        ("HULU 877-485-8587 CA", ["HULU"]),
        ("PEET'S COFFEE #1042 MINNEAPOLIS MN", ["PEET", "COFFEE"]),
        ("BP#3458193 SHELL 7-ELEVEN MINNEAPOLIS MN", ["SHELL", "ELEVEN"]),
        ("CHEVRON 0099234 AUSTIN TX", ["CHEVRON"]),
        ("GAMMA TECH PAYROLL DES:DIRECT DEP", ["GAMMA", "PAYROLL"]),
        ("GEICO AUTO PAYMENT 800-841-3000", ["GEICO"]),
        ("CRUNCH FITNESS MEMBERSHIP", ["CRUNCH", "FITNESS"]),
        ("LE PAIN QUOTIDIEN PARIS FR FOREIGN TXN FEE 0.85", ["LE", "PAIN", "QUOTIDIEN"]),
    ],
)
def test_normalizer_preserves_merchant_signal(
    normalizer: MerchantNormalizer, raw: str, must_contain: list[str]
) -> None:
    out = normalizer.normalize(raw)
    for token in must_contain:
        assert token in out, f"Lost {token!r} in {raw!r} -> {out!r}"


# ---------------------------------------------------------------------------
# Noise stripping: obvious junk disappears
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "CHECKCARD 0301 WALMART AUSTIN TX",
        "NETFLIX.COM 866-579-7172 CA",
        "WHOLEFDS MKT #10312 AUSTIN TX",
        "STARBUCKS STORE 24091 AUSTIN TX",
        "AMAZON.COM*ML19P34Z2 AMZN.COM/BILL",
    ],
)
def test_normalizer_strips_store_numbers(
    normalizer: MerchantNormalizer, raw: str
) -> None:
    out = normalizer.normalize(raw)
    assert not re.search(r"#\d", out)


def test_normalizer_strips_phone_numbers(normalizer: MerchantNormalizer) -> None:
    out = normalizer.normalize("SPOTIFY USA 877-778-9176")
    assert "877" not in out
    assert "9176" not in out


def test_normalizer_strips_card_prefix(normalizer: MerchantNormalizer) -> None:
    out = normalizer.normalize("CHECKCARD 0301 WALMART AUSTIN TX")
    assert "CHECKCARD" not in out
    assert "0301" not in out


def test_normalizer_strips_state_code(normalizer: MerchantNormalizer) -> None:
    out = normalizer.normalize("STARBUCKS AUSTIN TX")
    assert " TX" not in out
    assert out.split()[-1] not in {"TX", "AUSTIN"}


def test_normalizer_strips_foreign_txn_fee(normalizer: MerchantNormalizer) -> None:
    out = normalizer.normalize("LE PAIN QUOTIDIEN PARIS FR FOREIGN TXN FEE 0.85")
    assert "FEE" not in out
    assert "FOREIGN" not in out
    assert "LE PAIN QUOTIDIEN" in out


def test_normalizer_strips_url_path(normalizer: MerchantNormalizer) -> None:
    out = normalizer.normalize("AMAZON.COM*ML19P34Z2 AMZN.COM/BILL")
    assert "/BILL" not in out
    assert "ML19P34Z2" not in out


def test_normalizer_strips_long_numbers(normalizer: MerchantNormalizer) -> None:
    out = normalizer.normalize("SHELL OIL 57544102001 AUSTIN TX")
    assert "57544102001" not in out


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_normalizer_empty_input(normalizer: MerchantNormalizer) -> None:
    assert normalizer.normalize("") == ""
    assert normalizer.normalize("   ") == ""


def test_normalizer_uppercases(normalizer: MerchantNormalizer) -> None:
    assert normalizer.normalize("Whole Foods") == "WHOLE FOODS"


def test_normalizer_collapses_whitespace(normalizer: MerchantNormalizer) -> None:
    assert normalizer.normalize("WHOLE    FOODS    MARKET") == "WHOLE FOODS MARKET"


def test_normalizer_no_change_for_canonical(normalizer: MerchantNormalizer) -> None:
    assert normalizer.normalize("STARBUCKS") == "STARBUCKS"
    assert normalizer.normalize("NETFLIX") == "NETFLIX"


def test_normalizer_idempotent(normalizer: MerchantNormalizer) -> None:
    """Normalising the output of a previous normalisation produces the same string."""
    raw = "CHECKCARD 0301 WALMART SUPERCENTER #1342 AUSTIN TX"
    once = normalizer.normalize(raw)
    twice = normalizer.normalize(once)
    assert once == twice


# ---------------------------------------------------------------------------
# Verbose output exposes intermediate steps
# ---------------------------------------------------------------------------


def test_normalizer_verbose_records_each_step(
    normalizer: MerchantNormalizer,
) -> None:
    result = normalizer.normalize_verbose("CHECKCARD 0301 WALMART AUSTIN TX")
    step_names = [name for name, _ in result.steps]
    for required in ("input", "card_prefix", "location", "final"):
        assert required in step_names
    assert "WALMART" in result.normalized
