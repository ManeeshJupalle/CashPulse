"""Merchant-description normaliser.

Banks decorate every transaction description with noise: card-action
prefixes (``CHECKCARD 0423``), store numbers (``#10312``), location codes
(``AUSTIN TX``), phone numbers, transaction reference IDs, URL fragments,
foreign-transaction fees, and so on. The downstream rule engine needs a
canonical merchant string so its fuzzy lookup can hit the right cell in the
merchant dictionary.

Example::

    "CHECKCARD 0423 WHOLEFDS MKT #10312 AUSTIN TX"
    --> "WHOLEFDS MKT"

    "AMAZON.COM*ML19P34Z2 AMZN.COM/BILL"
    --> "AMAZON.COM AMZN.COM"

The normaliser is a regex-driven pipeline plus a token-based location
stripper. Each rule is named so it can be debugged independently via
:meth:`MerchantNormalizer.normalize_verbose`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Common card / transaction prefixes that contain no merchant signal.
_CARD_PREFIXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^CHECKCARD\s+\d{2,4}\s+", re.IGNORECASE),
    re.compile(r"^DEBIT\s+CARD\s+PURCHASE\s+", re.IGNORECASE),
    re.compile(r"^POS\s+(PURCHASE|DEBIT|CREDIT)\s+\d*\s*", re.IGNORECASE),
    re.compile(r"^PURCHASE\s+(AUTHORIZED\s+ON\s+\d{2}/\d{2}\s+)?", re.IGNORECASE),
    re.compile(
        r"^RECURRING\s+PAYMENT\s+(AUTHORIZED\s+ON\s+\d{2}/\d{2}\s+)?",
        re.IGNORECASE,
    ),
    re.compile(r"^ACH\s+(DEBIT|CREDIT|PAYMENT)\s+", re.IGNORECASE),
    re.compile(r"^ONLINE\s+TRANSFER\s+TO\s+", re.IGNORECASE),
    re.compile(r"^ONLINE\s+TRANSFER\s+FROM\s+", re.IGNORECASE),
)

# US state codes used at end of card-descriptor strings (and a few common
# country codes that show up in foreign-transaction lines).
_US_STATES: frozenset[str] = frozenset(
    {
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
        "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
        "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
        "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
        "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
        # Country codes for foreign-transaction lines.
        "FR", "FRA", "UK", "GB", "CN", "JP",
    }
)

# Inline date stamps that some banks embed (MM/DD or MM/DD/YY).
_INLINE_DATES: re.Pattern[str] = re.compile(
    r"\b\d{2}[/-]\d{2}(?:[/-]\d{2,4})?\b"
)

# US phone numbers in any common format.
_PHONE_NUMBERS: re.Pattern[str] = re.compile(
    r"\b(?:\d{3}[-.\s]?\d{3}[-.\s]?\d{4}|\(\d{3}\)\s?\d{3}[-.\s]?\d{4})\b"
)

# Transaction reference IDs: 6+ char tokens with BOTH digits AND letters.
_REFERENCE_IDS: re.Pattern[str] = re.compile(
    r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6,}\b"
)

# "POLICY NW-12345" style policy/account numbers.
_POLICY_REFS: re.Pattern[str] = re.compile(
    r"\bPOLICY\s+[A-Z]+[-]?\d+\b", re.IGNORECASE
)

# Store numbers (``#1342``, ``# 04230``).
_STORE_NUMBERS: re.Pattern[str] = re.compile(r"#\s*\d+")

# Bare 4+ digit run that's not part of a phone or store number.
_BARE_LONG_NUMBERS: re.Pattern[str] = re.compile(r"\b\d{4,}\b")

# Foreign-transaction fee suffixes some banks tack on.
_FOREIGN_FEE: re.Pattern[str] = re.compile(
    r"\s+FOREIGN\s+TXN\s+FEE\s+[\d.]+\s*$", re.IGNORECASE
)

# URL fragments — strip the path part. We keep the domain so the fuzzy
# matcher can still see ``NETFLIX.COM`` etc.
_URL_PATH: re.Pattern[str] = re.compile(r"/[A-Z0-9/_.-]+", re.IGNORECASE)
_WWW_PREFIX: re.Pattern[str] = re.compile(r"\bWWW\.", re.IGNORECASE)
_HTTP_PREFIX: re.Pattern[str] = re.compile(r"\bHTTPS?://", re.IGNORECASE)

# Asterisks separate sub-fields in card descriptors. The relationship between
# the two sides varies (sometimes merchant*id, sometimes prefix*merchant), so
# we just split them into separate tokens and let the other rules decide.

# Common ACH descriptor key/value pairs. The value side often runs to
# end-of-string or until the next descriptor key, so we strip greedily.
_ACH_DESCRIPTORS: re.Pattern[str] = re.compile(
    r"\s+(?:DES|CO ID|IDX|INDN|REF|TRN|NTE)\s*:\s*.*?"
    r"(?=\s+(?:DES|CO ID|ID|IDX|INDN|REF|TRN|NTE)\s*:|$)",
    re.IGNORECASE,
)
_ACH_ID: re.Pattern[str] = re.compile(
    r"\s+ID\s*:\s*\S+", re.IGNORECASE
)

# Bank-internal filler words that occasionally appear after the merchant.
_TRAILING_FILLERS: tuple[str, ...] = (
    "RECURRING",
    "AUTOPAY",
    "BILLPAY",
    "AUTOMATIC",
    "EXTERNAL",
    "ELECTRONIC",
)


@dataclass(frozen=True)
class NormalizationResult:
    """Output of :meth:`MerchantNormalizer.normalize_verbose`.

    Attributes:
        original: Raw description as received.
        normalized: Canonical merchant string after every rule has run.
        steps: Intermediate strings after each named rule; useful when
            debugging "why didn't this match?" issues.
    """

    original: str
    normalized: str
    steps: tuple[tuple[str, str], ...]


def _strip_trailing_location(s: str) -> str:
    """Drop ``[CITY] STATE`` suffix from the end of a card-descriptor string.

    Token-based to keep the logic readable. Rules:

    * If the last token is not a US state code, leave the string alone.
    * If exactly two tokens (merchant + state), drop just the state.
    * If the second-to-last token contains a ``.`` it's a URL or
      merchant-domain marker (e.g. ``ITUNES.COM``) — leave it and strip only
      the state.
    * Otherwise drop the state plus the single preceding token (assumed
      one-word city — multi-word cities like ``"ROUND ROCK"`` will lose
      their second word, acceptable noise).
    """
    tokens = s.split()
    if not tokens or tokens[-1].upper() not in _US_STATES:
        return s
    if len(tokens) == 1:
        return s
    if len(tokens) == 2:
        return tokens[0]
    if "." in tokens[-2]:
        return " ".join(tokens[:-1])
    return " ".join(tokens[:-2])


def _strip_trailing_filler(s: str) -> str:
    """Drop trailing filler words like ``RECURRING`` / ``AUTOPAY``."""
    tokens = s.split()
    while tokens and tokens[-1].upper() in _TRAILING_FILLERS:
        tokens.pop()
    return " ".join(tokens)


class MerchantNormalizer:
    """Convert raw bank descriptions to canonical merchant strings.

    Stateless and safe to share across threads. Reuse a single instance
    rather than constructing one per transaction.
    """

    def normalize(self, description: str) -> str:
        """Return the canonical merchant string for ``description``.

        Empty / whitespace-only input returns the empty string rather than
        raising — callers should treat that as ``Uncategorized``.
        """
        if not description or not description.strip():
            return ""
        return self.normalize_verbose(description).normalized

    def normalize_verbose(self, description: str) -> NormalizationResult:
        """Same as :meth:`normalize`, but also reports per-rule intermediates."""
        s = description.strip()
        steps: list[tuple[str, str]] = [("input", s)]

        s = s.upper()
        steps.append(("upper", s))

        for pattern in _CARD_PREFIXES:
            s = pattern.sub("", s, count=1).strip()
        steps.append(("card_prefix", s))

        # ACH descriptor key/value pairs (DES:..., INDN:..., REF:..., etc.).
        s = _ACH_DESCRIPTORS.sub("", s).strip()
        s = _ACH_ID.sub("", s).strip()
        steps.append(("ach_fields", s))

        s = _FOREIGN_FEE.sub("", s).strip()
        steps.append(("foreign_fee", s))

        s = _PHONE_NUMBERS.sub("", s).strip()
        steps.append(("phone", s))

        s = _HTTP_PREFIX.sub("", s)
        s = _WWW_PREFIX.sub("", s)
        s = _URL_PATH.sub("", s).strip()
        steps.append(("url", s))

        s = s.replace("*", " ").strip()
        steps.append(("asterisk", s))

        s = _STORE_NUMBERS.sub("", s).strip()
        steps.append(("store_numbers", s))

        s = _POLICY_REFS.sub("", s).strip()
        s = _INLINE_DATES.sub("", s).strip()
        steps.append(("dates_policies", s))

        s = _REFERENCE_IDS.sub("", s).strip()
        steps.append(("ref_ids", s))

        s = _BARE_LONG_NUMBERS.sub("", s).strip()
        steps.append(("long_numbers", s))

        s = _strip_trailing_location(re.sub(r"\s+", " ", s))
        steps.append(("location", s))

        s = _strip_trailing_filler(s)
        steps.append(("filler", s))

        # Final tidy-up: strip trailing punctuation, collapse whitespace.
        s = re.sub(r"[,.\-_\s]+$", "", s).strip()
        s = re.sub(r"\s+", " ", s)
        steps.append(("final", s))

        return NormalizationResult(
            original=description,
            normalized=s,
            steps=tuple(steps),
        )


__all__ = ["MerchantNormalizer", "NormalizationResult"]
