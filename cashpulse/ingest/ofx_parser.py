"""OFX / QFX bank-export parser.

OFX (Open Financial Exchange) ships in two on-wire forms:

* **OFX 1.x** — SGML-flavoured key/value blocks, plain ASCII or Windows-1252.
* **OFX 2.x** — well-formed XML with an OFX header.

Both encode the same structure: one or more accounts, each with a statement
that contains a list of ``<STMTTRN>`` transactions. The :mod:`ofxparse`
library handles both dialects; we walk its parsed object graph and emit rows
in the unified schema.

Unlike the CSV parsers, this parser dispatches by file extension rather than
by inspecting a pre-parsed DataFrame — OFX is not table-shaped on disk.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from ofxparse import OfxParser as _OfxParser

from cashpulse.exceptions import ParseError
from cashpulse.ingest.base_parser import coerce_to_unified, validate_unified

logger = logging.getLogger(__name__)


class OFXParser:
    """Parser for OFX 1.x and OFX 2.x (also ``.qfx``) bank exports.

    Example:
        >>> parser = OFXParser()
        >>> parser.can_parse(Path("statement.ofx"))
        True
        >>> df = parser.parse(Path("statement.ofx"))  # doctest: +SKIP

    Attributes:
        name: Stable identifier used in registry logs.
        SUPPORTED_EXTENSIONS: File extensions this parser handles.
    """

    name: str = "ofx"
    SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".ofx", ".qfx"})

    def can_parse(self, path: Path) -> bool:
        """Return True if ``path`` has an OFX-style extension."""
        return path.suffix.lower() in self.SUPPORTED_EXTENSIONS

    def parse(
        self,
        path: Path,
        *,
        account_id: str | None = None,
    ) -> pd.DataFrame:
        """Parse an OFX/QFX file into a unified-schema DataFrame.

        Args:
            path: Path to the OFX or QFX file.
            account_id: Optional caller-supplied account identifier. If
                ``None``, one is derived per-account from the OFX
                ``ACCTID`` (last 4 digits).

        Returns:
            DataFrame conforming to the unified schema. Contains rows from
            every account in the file.

        Raises:
            ParseError: If the file is malformed or contains no
                transactions.
        """
        if not path.exists():
            msg = f"OFX file not found: {path}"
            raise ParseError(msg)

        try:
            with path.open("rb") as f:
                ofx = _OfxParser.parse(f)
        except Exception as e:
            msg = f"Cannot parse OFX file {path}: {e}"
            raise ParseError(msg) from e

        accounts = self._extract_accounts(ofx)
        if not accounts:
            msg = f"OFX file contains no accounts: {path}"
            raise ParseError(msg)

        rows: list[dict[str, Any]] = []
        for account in accounts:
            acct_id = self._resolve_account_id(account, account_id)
            statement = getattr(account, "statement", None)
            if statement is None:
                logger.warning("Account %r has no statement", acct_id)
                continue
            for txn in statement.transactions or []:
                rows.append(
                    self._txn_to_row(txn, acct_id=acct_id, source_file=str(path))
                )

        if not rows:
            msg = f"OFX file contains no transactions: {path}"
            raise ParseError(msg)

        df = pd.DataFrame(rows)
        normalized = coerce_to_unified(df)
        validate_unified(normalized)
        return normalized

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_accounts(ofx: object) -> list[object]:
        """Return ``ofx.accounts`` or ``[ofx.account]`` — old ofxparse used both."""
        accounts = getattr(ofx, "accounts", None)
        if accounts:
            return list(accounts)
        single = getattr(ofx, "account", None)
        return [single] if single is not None else []

    @classmethod
    def _resolve_account_id(cls, account: object, override: str | None) -> str:
        if override is not None:
            return override
        raw = getattr(account, "account_id", None) or getattr(account, "number", None)
        if raw:
            suffix = str(raw)[-4:]
            return f"ofx-{suffix}"
        return "ofx-unknown"

    @staticmethod
    def _txn_to_row(
        txn: object, *, acct_id: str, source_file: str
    ) -> dict[str, Any]:
        # ofxparse populates either `payee` or `memo` (sometimes both). Prefer
        # the more descriptive of the two, falling back to whichever is set.
        payee = getattr(txn, "payee", "") or ""
        memo = getattr(txn, "memo", "") or ""
        description = " - ".join(p for p in (payee, memo) if p).strip()
        if not description:
            description = getattr(txn, "type", None) or "OFX TRANSACTION"

        raw_amount = getattr(txn, "amount", None)
        if raw_amount is None:
            msg = f"OFX transaction missing amount: {txn!r}"
            raise ParseError(msg)
        amount = float(raw_amount)

        date_val = getattr(txn, "date", None)
        if date_val is None:
            msg = f"OFX transaction missing date: {txn!r}"
            raise ParseError(msg)
        if isinstance(date_val, datetime) and date_val.tzinfo is not None:
            date_val = date_val.astimezone(timezone.utc).replace(tzinfo=None)

        raw_category = getattr(txn, "type", None)

        return {
            "date": date_val,
            "description": description,
            "amount": amount,
            "balance": float("nan"),
            "account_id": acct_id,
            "source_file": source_file,
            "raw_category": raw_category if raw_category else None,
        }


__all__ = ["OFXParser"]
