"""SQLite schema definitions for CashPulse."""

from __future__ import annotations

# A composite UNIQUE constraint on the natural key (date, amount, description,
# account_id) lets re-running ``scan`` over the same export files be a no-op:
# pandas-deduplicated input still triggers a SQL-level rejection if it slipped
# through dataframe-level checks.
TRANSACTIONS_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS transactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    date            TEXT    NOT NULL,
    description     TEXT    NOT NULL,
    amount          REAL    NOT NULL,
    balance         REAL,
    account_id      TEXT    NOT NULL,
    source_file     TEXT    NOT NULL,
    raw_category    TEXT,
    inserted_at     TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE (date, amount, description, account_id)
);
"""

# Active-learning corrections — one row per (normalized_merchant). When the
# user re-categorises the same merchant later, the row is REPLACEd (latest
# correction wins).
CORRECTIONS_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS corrections (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    normalized_merchant     TEXT    NOT NULL UNIQUE,
    category                TEXT    NOT NULL,
    subcategory             TEXT    NOT NULL,
    original_category       TEXT,
    original_subcategory    TEXT,
    original_confidence     REAL,
    original_source         TEXT,
    corrected_at            TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

# Categorizer output, one row per transaction. The transaction_id FK is
# intentionally ON DELETE CASCADE so dropping a transaction also drops its
# label — re-running ``scan`` then ``categorize`` is always coherent.
TRANSACTION_CATEGORIES_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS transaction_categories (
    transaction_id          INTEGER PRIMARY KEY,
    category                TEXT    NOT NULL,
    subcategory             TEXT    NOT NULL,
    confidence              REAL    NOT NULL,
    source                  TEXT    NOT NULL,
    normalized_merchant     TEXT,
    needs_review            INTEGER NOT NULL DEFAULT 0,
    classified_at           TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE CASCADE
);
"""

# Phase 3 — per-transaction features.
TRANSACTION_FEATURES_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS transaction_features (
    transaction_id                  INTEGER PRIMARY KEY,
    day_of_week                     INTEGER NOT NULL,
    day_of_month                    INTEGER NOT NULL,
    week_of_year                    INTEGER NOT NULL,
    month                           INTEGER NOT NULL,
    is_weekend                      INTEGER NOT NULL,
    is_payday_proximity             INTEGER NOT NULL,
    is_recurring                    INTEGER NOT NULL,
    merchant_frequency              INTEGER NOT NULL,
    amount_zscore                   REAL    NOT NULL,
    time_since_last_same_merchant   INTEGER NOT NULL,
    computed_at                     TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE CASCADE
);
"""

# Phase 3 — rolling per-day features. Category-share columns are stored as
# JSON to keep the schema stable when the taxonomy evolves.
DAILY_FEATURES_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS daily_features (
    date                            TEXT    PRIMARY KEY,
    daily_net_cashflow              REAL    NOT NULL,
    daily_spend                     REAL    NOT NULL,
    daily_income                    REAL    NOT NULL,
    rolling_spend_7d                REAL    NOT NULL,
    rolling_spend_14d               REAL    NOT NULL,
    rolling_spend_30d               REAL    NOT NULL,
    rolling_income_7d               REAL    NOT NULL,
    rolling_income_14d              REAL    NOT NULL,
    rolling_income_30d              REAL    NOT NULL,
    rolling_balance_trend_7d        REAL    NOT NULL,
    rolling_balance_trend_14d       REAL    NOT NULL,
    rolling_balance_trend_30d       REAL    NOT NULL,
    spend_velocity                  REAL    NOT NULL,
    burn_rate_acceleration          REAL    NOT NULL,
    savings_rate_30d                REAL    NOT NULL,
    subscription_burden_ratio       REAL    NOT NULL,
    emergency_runway_days           REAL,
    income_regularity_score         REAL    NOT NULL,
    balance                         REAL,
    category_shares_json            TEXT    NOT NULL DEFAULT '{}',
    computed_at                     TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

# Phase 3 — detected recurring charges. Price history is JSON-encoded
# ``[[iso_date, amount], ...]``.
RECURRING_CHARGES_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS recurring_charges (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id              TEXT    NOT NULL,
    merchant                TEXT    NOT NULL,
    category                TEXT,
    subcategory             TEXT,
    amount                  REAL    NOT NULL,
    period_days             INTEGER NOT NULL,
    period_label            TEXT    NOT NULL,
    confidence              REAL    NOT NULL,
    amount_cv               REAL    NOT NULL,
    trend                   TEXT    NOT NULL,
    next_expected_date      TEXT,
    price_history_json      TEXT    NOT NULL DEFAULT '[]',
    detected_at             TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE (account_id, merchant)
);
"""

# Phase 3 — payday cadence per account.
PAYDAY_PATTERNS_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS payday_patterns (
    account_id              TEXT    PRIMARY KEY,
    pattern                 TEXT    NOT NULL,
    typical_days_json       TEXT    NOT NULL DEFAULT '[]',
    average_amount          REAL    NOT NULL,
    median_interval_days    REAL    NOT NULL,
    confidence              REAL    NOT NULL,
    next_payday             TEXT,
    payday_dates_json       TEXT    NOT NULL DEFAULT '[]',
    detected_at             TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_txn_date ON transactions(date);",
    "CREATE INDEX IF NOT EXISTS idx_txn_account ON transactions(account_id);",
    "CREATE INDEX IF NOT EXISTS idx_txn_source ON transactions(source_file);",
    "CREATE INDEX IF NOT EXISTS idx_corrections_merchant "
    "ON corrections(normalized_merchant);",
    "CREATE INDEX IF NOT EXISTS idx_txn_categories_category "
    "ON transaction_categories(category, subcategory);",
    "CREATE INDEX IF NOT EXISTS idx_txn_categories_review "
    "ON transaction_categories(needs_review);",
    "CREATE INDEX IF NOT EXISTS idx_recurring_account "
    "ON recurring_charges(account_id);",
)


def init_statements() -> tuple[str, ...]:
    """All DDL statements needed to bring an empty database to current schema."""
    return (
        TRANSACTIONS_SCHEMA,
        CORRECTIONS_SCHEMA,
        TRANSACTION_CATEGORIES_SCHEMA,
        TRANSACTION_FEATURES_SCHEMA,
        DAILY_FEATURES_SCHEMA,
        RECURRING_CHARGES_SCHEMA,
        PAYDAY_PATTERNS_SCHEMA,
        *INDEXES,
    )


__all__ = [
    "CORRECTIONS_SCHEMA",
    "DAILY_FEATURES_SCHEMA",
    "INDEXES",
    "PAYDAY_PATTERNS_SCHEMA",
    "RECURRING_CHARGES_SCHEMA",
    "TRANSACTIONS_SCHEMA",
    "TRANSACTION_CATEGORIES_SCHEMA",
    "TRANSACTION_FEATURES_SCHEMA",
    "init_statements",
]
