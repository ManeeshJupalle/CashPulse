# CashPulse — Architecture & Feature Spec

> Personal cash flow forecasting and financial anomaly detection ML pipeline.
> Privacy-first. Local-only. No bank API keys required.

---

## Problem Statement

51% of Americans live paycheck to paycheck. Consumers underestimate subscription spending by $133/month on average. 70M+ gig workers can't predict their next cash crunch. Banks profit from overdraft fees and have zero incentive to warn you. Existing budgeting tools are rearview mirrors — they tell you what already happened.

**CashPulse predicts what's coming and catches what you missed.**

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         CashPulse Pipeline                         │
│                                                                     │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌─────────┐ │
│  │  Ingest  │──▶│  Categorize  │──▶│   Feature     │──▶│  Model  │ │
│  │  Layer   │   │  Engine      │   │   Engine      │   │  Layer  │ │
│  └──────────┘   └──────────────┘   └──────────────┘   └─────────┘ │
│       │                                                     │       │
│       ▼                                                     ▼       │
│  ┌──────────┐                                        ┌──────────┐  │
│  │  Parser  │                                        │  Output   │  │
│  │  Zoo     │                                        │  Layer    │  │
│  └──────────┘                                        └──────────┘  │
│                                                           │         │
│                              ┌────────────────────────────┤         │
│                              ▼              ▼             ▼         │
│                        ┌─────────┐   ┌──────────┐  ┌──────────┐   │
│                        │ Anomaly │   │ Forecast │  │  Report  │   │
│                        │ Alerts  │   │ Charts   │  │ Vitals   │   │
│                        └─────────┘   └──────────┘  └──────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Phase 1 — Data Ingestion Layer

### Supported Formats
- **CSV** (Chase, Bank of America, Wells Fargo, Capital One, Amex, Discover, Citi — each has its own column schema)
- **OFX/QFX** (Open Financial Exchange — standard bank export)
- **QIF** (Quicken Interchange Format — legacy but still exported)
- **PDF bank statements** (OCR fallback via Tesseract + tabula-py for table extraction)

### Parser Zoo Architecture

Each bank's CSV export has different column names, date formats, and sign conventions (some use negative for debits, some have separate debit/credit columns). The Parser Zoo handles this.

```python
# Abstract parser interface
class BankParser(ABC):
    @abstractmethod
    def detect(self, df: pd.DataFrame) -> float:
        """Return confidence score 0-1 that this parser handles this file."""

    @abstractmethod
    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with unified schema."""

# Unified schema every parser outputs:
UNIFIED_SCHEMA = {
    "date": "datetime64[ns]",
    "description": "str",          # Raw merchant/description string
    "amount": "float64",            # Negative = outflow, positive = inflow
    "balance": "float64 | null",    # Post-transaction balance (if available)
    "account_id": "str",            # User-assigned or auto-generated
    "source_file": "str",
    "raw_category": "str | null",   # Bank's own category (if provided)
}
```

**Auto-detection**: Run all parsers' `detect()` methods, pick highest confidence. If ambiguous, prompt user. New bank formats can be added by implementing one class.

### Multi-Account Aggregation
Users export CSVs from checking, savings, credit cards. CashPulse merges them into a unified transaction ledger with deduplication (same date + amount + description within ±1 day window = likely duplicate from linked accounts).

---

## Phase 2 — Transaction Categorization Engine

### Architecture: Hybrid Three-Stage Classifier

**Stage 1 — Deterministic Rule Engine (catches ~60-70%)**
```
Merchant normalization → Lookup in curated merchant database
"CHECKCARD 0423 WHOLEFDS MKT 10312" → normalize → "WHOLE FOODS MARKET" → Groceries
```
- Strip dates, card numbers, location codes, transaction IDs
- Fuzzy match against merchant dictionary (~10K common merchants)
- Direct map to category

**Stage 2 — Fine-Tuned Sentence Transformer (catches ~25-30%)**
- Base model: `all-MiniLM-L6-v2` (384-dim embeddings, fast inference)
- Fine-tune on labeled transaction description → category pairs
- Training data: combination of public datasets + synthetic data generation
- For novel/ambiguous descriptions, generate embedding → cosine similarity against category centroids → classify with confidence score

```python
# Transaction embedding pipeline
class TransactionEmbedder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.category_centroids = {}  # category -> mean embedding

    def embed(self, description: str) -> np.ndarray:
        cleaned = self.normalizer.clean(description)
        return self.model.encode(cleaned)

    def classify(self, description: str) -> Tuple[str, float]:
        emb = self.embed(description)
        similarities = {
            cat: cosine_similarity(emb, centroid)
            for cat, centroid in self.category_centroids.items()
        }
        best_cat = max(similarities, key=similarities.get)
        return best_cat, similarities[best_cat]
```

**Stage 3 — Active Learning Loop (continuous improvement)**
- Transactions with confidence < 0.7 get flagged for user review
- User corrections feed back into the model as fine-tuning data
- Personal category centroids shift over time to match user's categorization style
- Model stores per-user correction history in local SQLite

### Category Taxonomy (default, user-customizable)
```
Income
├── Salary/Wages
├── Freelance/Contract
├── Investment Returns
├── Refunds
└── Other Income

Housing
├── Rent/Mortgage
├── Utilities (Electric, Gas, Water, Internet)
├── Insurance (Home/Renters)
└── Maintenance/Repairs

Transportation
├── Fuel
├── Public Transit
├── Rideshare (Uber/Lyft)
├── Auto Insurance
├── Parking/Tolls
└── Vehicle Maintenance

Food
├── Groceries
├── Dining Out
├── Coffee Shops
├── Delivery/Takeout
└── Alcohol/Bars

Subscriptions & Recurring
├── Streaming (Video, Music, Gaming)
├── Software/SaaS
├── Memberships (Gym, Clubs)
├── News/Media
└── Cloud Storage

Health
├── Insurance Premiums
├── Medical/Dental/Vision
├── Pharmacy
└── Fitness

Financial
├── Savings Transfer
├── Investment Transfer
├── Loan Payments
├── Credit Card Payments
├── Fees & Interest
└── ATM Withdrawals

Shopping
├── Clothing
├── Electronics
├── Home Goods
├── Personal Care
└── Gifts

Education
├── Tuition
├── Books/Supplies
└── Courses/Training

Travel
├── Flights
├── Hotels/Lodging
├── Car Rental
└── Activities

Miscellaneous
├── Charity/Donations
├── Pet Expenses
├── Childcare
└── Uncategorized
```

---

## Phase 3 — Feature Engineering Engine

This is the core differentiator. Raw transactions become rich temporal features.

### Per-Transaction Features
| Feature | Description |
|---------|-------------|
| `amount` | Transaction amount (signed) |
| `day_of_week` | 0-6 encoding |
| `day_of_month` | 1-31 |
| `week_of_year` | 1-52 |
| `is_weekend` | Boolean |
| `is_payday_proximity` | Days since/until detected payday |
| `category` | From categorization engine |
| `is_recurring` | Detected recurring pattern |
| `merchant_frequency` | How often this merchant appears historically |
| `amount_zscore` | Z-score of amount within category |
| `time_since_last_same_merchant` | Days since last transaction at same merchant |

### Rolling Window Features (computed per day)
| Feature | Windows |
|---------|---------|
| `daily_net_cashflow` | Sum of all transactions per day |
| `rolling_spend_{7,14,30}d` | Rolling sum of outflows |
| `rolling_income_{7,14,30}d` | Rolling sum of inflows |
| `rolling_balance_trend_{7,14,30}d` | Linear regression slope of balance |
| `spend_velocity` | Rate of change of spending |
| `income_regularity_score` | Variance of income timing |
| `category_spend_ratio_{cat}` | % of total spend per category over window |
| `subscription_burden_ratio` | Recurring charges / total income |
| `savings_rate_{30d}` | (Income - Spending) / Income over 30 days |
| `emergency_runway_days` | Current balance / avg daily spend |
| `burn_rate_acceleration` | 2nd derivative of cumulative spend |

### Recurring Transaction Detection
```python
class RecurrenceDetector:
    """
    Detects recurring transactions using periodicity analysis.

    Algorithm:
    1. Group transactions by normalized merchant name
    2. Compute inter-transaction intervals
    3. Fit to candidate periods: weekly(7), biweekly(14),
       monthly(28-31), quarterly(~91), annual(~365)
    4. Score periodicity using circular variance
    5. Track amount stability (coefficient of variation)
    6. Flag as recurring if periodicity_score > 0.7
       AND amount_cv < 0.15
    """

    def detect(self, transactions: pd.DataFrame) -> List[RecurringCharge]:
        # Returns list of detected subscriptions with:
        # - merchant, category, amount, period, confidence
        # - price_history: list of (date, amount) tuples
        # - trend: "stable" | "increasing" | "decreasing"
        ...
```

### Payday Detection
- Cluster large inflows by day-of-month
- Detect biweekly vs. monthly vs. semi-monthly patterns
- Confidence score based on regularity
- Used as anchor for cash flow forecasting

---

## Phase 4 — Model Layer

### 4A. Cash Flow Forecasting

**Primary Model: LSTM-Transformer Hybrid**

```
Architecture:
  Input: 90-day lookback window of daily feature vectors
  ┌──────────────────────────────────────┐
  │  Temporal Embedding Layer            │
  │  (day_of_week, day_of_month,         │
  │   week_of_year, is_payday_proximity) │
  │  → 32-dim learned embeddings         │
  └──────────┬───────────────────────────┘
             ▼
  ┌──────────────────────────────────────┐
  │  LSTM Encoder (2 layers, 128 units)  │
  │  Captures sequential spending        │
  │  patterns and income cadence         │
  └──────────┬───────────────────────────┘
             ▼
  ┌──────────────────────────────────────┐
  │  Multi-Head Self-Attention (4 heads) │
  │  Captures long-range dependencies    │
  │  (e.g., quarterly bills, annual      │
  │   subscriptions)                     │
  └──────────┬───────────────────────────┘
             ▼
  ┌──────────────────────────────────────┐
  │  Prediction Heads (parallel)         │
  │  ├─ Point forecast (30-day daily)    │
  │  ├─ Prediction intervals (quantile)  │
  │  └─ P(overdraft) within 7/14/30 days │
  └──────────────────────────────────────┘
```

**Why LSTM-Transformer Hybrid:**
- LSTM captures the sequential nature of spending behavior (order matters)
- Transformer attention captures long-range periodic patterns (quarterly insurance, annual subscriptions)
- Quantile regression heads give prediction intervals, not just point estimates — critical for financial planning ("you'll have between $420 and $1,200 in 14 days")

**Training Strategy:**
- Self-supervised on user's own data: train on months 1-N, validate on month N+1
- Minimum viable data: 3 months of transactions (~90 days)
- Ideal: 12+ months for seasonal pattern capture
- Walk-forward validation to prevent data leakage

**Fallback Model: Prophet + XGBoost Ensemble**
- For users with < 3 months of data
- Prophet handles seasonality and trend decomposition
- XGBoost handles feature-rich prediction with categorical features
- Ensemble via stacking (meta-learner combines both predictions)

### 4B. Anomaly Detection Engine

**Multi-Signal Anomaly Detection** — not just one model, but an ensemble of specialized detectors.

#### Detector 1: Spending Drift (Autoencoder)
```
Purpose: Detect slow, invisible category-level spending increases

Architecture:
  Input: 30-day category spend vector (N categories)
  Encoder: [N] → [64] → [32] → [16] (latent)
  Decoder: [16] → [32] → [64] → [N]

  Training: On first 6 months of data (establish "normal")
  Inference: Reconstruction error per category
  Alert: If reconstruction error for category X exceeds
         2σ above historical mean → "spending drift detected"

Example alert:
  "Your Dining Out spending has gradually increased 34% over
   the last 3 months ($340→$385→$456). This added ~$116/mo
   vs. your baseline."
```

#### Detector 2: Subscription Creep (Time-Series Rules + Statistical)
```
Purpose: Catch gradual price increases in recurring charges

Algorithm:
  1. From RecurrenceDetector, get all recurring charges
  2. For each, track amount over time
  3. Compute price change events (amount differs > $0.50)
  4. Alert on:
     - Any individual price increase
     - Cumulative increase across ALL subscriptions per quarter
     - New recurring charges (appeared 3+ times)
     - Zombie subscriptions (recurring charge, no corresponding
       usage signal — e.g., gym membership but no nearby
       transactions suggesting gym visits)

Example alert:
  "3 subscriptions raised prices this quarter:
   Netflix +$2, Spotify +$1, Disney+ +$2.
   Combined impact: +$60/year."
```

#### Detector 3: Cash Flow Anomaly (Isolation Forest)
```
Purpose: Detect unusual daily cash flow patterns

Features per day:
  [net_cashflow, transaction_count, max_single_spend,
   category_entropy, deviation_from_day_of_week_mean,
   deviation_from_day_of_month_mean]

Model: Isolation Forest (n_estimators=200, contamination=0.02)
Training: Rolling 90-day window

Catches:
  - Unusually high spending days
  - Missing expected income (payday didn't arrive)
  - Abnormal transaction frequency
  - Suspicious patterns (many small charges = potential fraud)
```

#### Detector 4: Lifestyle Inflation (Regression)
```
Purpose: Detect when spending scales with income increases

Method:
  - Track income changes over 6-month windows
  - Track corresponding spending changes per category
  - Compute income elasticity of spending per category
  - Alert when discretionary categories have elasticity > 1.0
    (spending growing faster than income)

Example alert:
  "Your income increased 12% over the last 6 months,
   but Shopping spending increased 31% and Dining Out
   increased 28%. Your savings rate dropped from 15% to 8%."
```

#### Detector 5: Overdraft Risk Predictor (Gradient Boosted)
```
Purpose: Predict P(balance < 0) within next 7/14/30 days

Model: XGBoost classifier
Features:
  - Current balance
  - Days until next detected payday
  - Upcoming known recurring charges (from RecurrenceDetector)
  - Rolling spend rate
  - Historical same-period spending
  - Day-of-month effects (rent due, etc.)

Output: Risk score 0-1 with interpretable feature contributions
        (SHAP values for explainability)

Example alert:
  "⚠️ 73% chance your checking drops below $0 in 11 days.
   Key factors: rent due in 5 days ($1,450), next payday
   in 13 days, current balance $1,680."
```

---

## Phase 5 — Output Layer

### 5A. Financial Vital Signs Report

Generated on every run. A single-page health snapshot.

```
╔══════════════════════════════════════════════════════════════╗
║                   CASHPULSE VITAL SIGNS                     ║
║                   Report: May 2026                          ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  💰 Burn Rate          $3,240/mo  (▲ 6% vs 3-mo avg)       ║
║  📈 Savings Rate       11.2%      (▼ from 14.8%)           ║
║  🔄 Subscription Load  $187/mo    (12.4% of income)        ║
║  🛡️  Emergency Runway   18.3 days  (▼ from 24.1 days)      ║
║  📊 Income Regularity   0.87       (HIGH — stable)          ║
║  ⚡ Overdraft Risk      LOW        (next 30 days)           ║
║                                                              ║
║  ANOMALIES DETECTED: 3                                       ║
║  ├─ Dining Out drift: +$116/mo vs baseline                  ║
║  ├─ 2 subscription price increases: +$36/yr                 ║
║  └─ Lifestyle inflation: Shopping elasticity 2.1x           ║
║                                                              ║
║  30-DAY FORECAST                                             ║
║  Balance projection: $1,420 — $2,890 (80% CI)              ║
║  Next cash crunch risk: June 3 (rent + insurance overlap)   ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
```

### 5B. Interactive Dashboard (Streamlit)

Pages:
1. **Overview** — Vital signs + 30-day forecast chart with confidence bands
2. **Cash Flow** — Daily balance projection, income/expense stacked bars
3. **Categories** — Spend breakdown, month-over-month trends per category
4. **Subscriptions** — All detected recurring charges, price histories, zombie flags
5. **Anomalies** — Timeline of detected anomalies with explanations and severity
6. **Forecast** — Interactive what-if scenarios ("what if I cancel Netflix + gym?")

### 5C. CLI Mode
```bash
# Quick scan
cashpulse scan --input ~/Downloads/chase_*.csv --months 6

# Full analysis with dashboard
cashpulse analyze --input ./data/ --output ./report/ --dashboard

# Export report
cashpulse report --input ./data/ --format pdf --output vitals.pdf
```

---

## Tech Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| **Language** | Python 3.11+ | ML ecosystem, pandas, scikit-learn |
| **Data Processing** | pandas, polars (for large datasets) | polars for speed on 100K+ transactions |
| **Categorization** | sentence-transformers, scikit-learn | Hybrid approach: embeddings + traditional ML |
| **Time Series** | PyTorch (LSTM-Transformer) | Custom architecture, full control |
| **Forecasting Fallback** | Prophet, XGBoost | Battle-tested, works with limited data |
| **Anomaly Detection** | PyTorch (autoencoder), scikit-learn (Isolation Forest, XGBoost) | Multi-model ensemble |
| **Explainability** | SHAP | Feature importance for predictions |
| **Database** | SQLite | Local-only, zero-config, portable |
| **Dashboard** | Streamlit | Rapid prototyping, interactive |
| **CLI** | Click | Clean CLI interface |
| **PDF Reports** | matplotlib + reportlab | Exportable vital signs reports |
| **Testing** | pytest, hypothesis | Property-based testing for parsers |
| **Packaging** | pip (PyPI) | `pip install cashpulse` |

---

## Data Privacy Architecture

```
┌─────────────────────────────────────────┐
│           User's Machine                │
│                                         │
│  CSV files ──▶ CashPulse ──▶ SQLite DB  │
│                    │                    │
│                    ▼                    │
│              Local Models               │
│         (no network calls)              │
│                    │                    │
│                    ▼                    │
│           Reports & Dashboard           │
│                                         │
│  ❌ No cloud uploads                    │
│  ❌ No API keys required                │
│  ❌ No telemetry                        │
│  ❌ No bank credentials                 │
│  ✅ Everything runs locally             │
│  ✅ Data stays on your machine          │
│  ✅ Models train on your data only      │
└─────────────────────────────────────────┘
```

---

## End-User Use Cases

### Use Case 1: The Paycheck-to-Paycheck Worker
**Problem**: Lives in constant anxiety about whether they'll make it to next payday.
**CashPulse delivers**: 30-day balance forecast with confidence intervals. "You'll have $340-$720 by May 28th. Rent is due June 1 ($1,450). Payday is June 3. ⚠️ You'll be short ~$730 for 3 days."
**Action**: User can plan ahead — pick up extra shifts, delay a purchase, or move money from savings.

### Use Case 2: The Subscription Zombie Victim
**Problem**: Paying for 14 subscriptions, using 6. Doesn't realize spending has crept up $87/month over 2 years.
**CashPulse delivers**: Complete subscription inventory with usage inference, price history tracking, and cumulative creep calculation.
**Action**: Cancel unused subscriptions and save $1,044/year.

### Use Case 3: The Lifestyle Inflator
**Problem**: Got a raise 8 months ago. Savings rate somehow went from 18% to 5%. Doesn't know where the money went.
**CashPulse delivers**: Lifestyle inflation detector shows exact categories where spending scaled with income. "Dining Out: +$280/mo. Shopping: +$190/mo. Your raise was $600/mo — 78% was absorbed by lifestyle inflation."
**Action**: Conscious reallocation. User decides to cap Dining and redirect to investments.

### Use Case 4: The Freelancer / Gig Worker
**Problem**: Income varies $2K-$8K/month. Can't plan. Can't get a mortgage because income looks unstable.
**CashPulse delivers**: Income regularity scoring, seasonal pattern detection ("your Q1 is always slow"), cash runway projections. Generates income stability reports that could support loan applications.
**Action**: Build a 3-month buffer during peak months. Know exactly when lean periods hit.

### Use Case 5: The "Where Did My Money Go?" Person
**Problem**: Makes good money, has nothing to show for it. Can't figure out the leak.
**CashPulse delivers**: Category-level spending analysis with drift detection. Highlights the 2-3 categories silently eating the budget. Shows compounding effect ("$12/day on coffee + lunch = $4,380/year").
**Action**: Targeted cuts on high-impact, low-value spending.

### Use Case 6: The Couple Merging Finances
**Problem**: Two people, multiple accounts, no unified view. Arguments about who spends what.
**CashPulse delivers**: Multi-account aggregation with per-account and combined views. Shared category breakdowns. Joint forecast.
**Action**: Data-driven money conversations instead of feelings-based arguments.

---

## Build Phases

### Phase 1: Foundation (Week 1-2)
- [ ] Parser Zoo: Chase, BoA, Wells Fargo, Capital One, Amex CSV parsers
- [ ] OFX/QFX parser
- [ ] Unified schema and deduplication
- [ ] SQLite storage layer
- [ ] CLI skeleton with Click

### Phase 2: Categorization (Week 2-3)
- [ ] Merchant normalization pipeline
- [ ] Curated merchant dictionary (top 10K merchants)
- [ ] Rule engine (Stage 1)
- [ ] Sentence transformer integration (Stage 2)
- [ ] Active learning loop with SQLite feedback store
- [ ] Category taxonomy with user customization

### Phase 3: Feature Engineering (Week 3-4)
- [ ] Per-transaction feature extraction
- [ ] Rolling window feature computation
- [ ] Recurring transaction detector
- [ ] Payday detector
- [ ] Feature store (computed features → SQLite)

### Phase 4: Models (Week 4-6)
- [ ] LSTM-Transformer cash flow forecaster
- [ ] Prophet + XGBoost fallback ensemble
- [ ] Autoencoder for spending drift
- [ ] Isolation Forest for cash flow anomalies
- [ ] Subscription creep detector
- [ ] Lifestyle inflation detector
- [ ] Overdraft risk predictor with SHAP
- [ ] Walk-forward validation framework

### Phase 5: Output & Polish (Week 6-8)
- [ ] Financial vital signs generator
- [ ] Streamlit dashboard (6 pages)
- [ ] PDF report export
- [ ] CLI completion (scan, analyze, report commands)
- [ ] Comprehensive test suite
- [ ] README with demo GIF
- [ ] PyPI packaging
- [ ] GitHub release

---

## Evaluation Metrics

| Model | Metric | Target |
|-------|--------|--------|
| Categorization | Accuracy (top-1) | > 92% |
| Categorization | Accuracy (top-3) | > 98% |
| Cash Flow Forecast | MAE (7-day) | < 8% of avg daily balance |
| Cash Flow Forecast | MAE (30-day) | < 15% of avg daily balance |
| Overdraft Prediction | AUC-ROC | > 0.85 |
| Overdraft Prediction | Precision @ 80% recall | > 0.70 |
| Anomaly Detection | Precision | > 0.80 (minimize false alarms) |
| Recurring Detection | F1-Score | > 0.90 |

---

## Competitive Differentiation

| Feature | Mint/Monarch | YNAB | Rocket Money | CashPulse |
|---------|-------------|------|-------------|-----------|
| Transaction categorization | ✅ (Plaid) | ✅ (rules) | ✅ (Plaid) | ✅ (hybrid ML) |
| Cash flow forecasting | ❌ | ❌ | ❌ | ✅ (LSTM-Transformer) |
| Subscription detection | Basic | ❌ | ✅ | ✅ (with price tracking) |
| Subscription price creep | ❌ | ❌ | ❌ | ✅ |
| Spending drift detection | ❌ | ❌ | ❌ | ✅ (autoencoder) |
| Lifestyle inflation alert | ❌ | ❌ | ❌ | ✅ |
| Overdraft prediction | ❌ | ❌ | ❌ | ✅ (with explainability) |
| Privacy (local-only) | ❌ | ❌ | ❌ | ✅ |
| Open source | ❌ | ❌ | ❌ | ✅ |
| Bank API required | ✅ | ✅ | ✅ | ❌ |
| Free | ❌ | ❌ | ❌ | ✅ |

---

## Repository Structure
```
cashpulse/
├── README.md
├── pyproject.toml
├── cashpulse/
│   ├── __init__.py
│   ├── cli.py                    # Click CLI
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── base_parser.py        # ABC + unified schema
│   │   ├── csv_parsers/
│   │   │   ├── chase.py
│   │   │   ├── bofa.py
│   │   │   ├── wells_fargo.py
│   │   │   ├── capital_one.py
│   │   │   ├── amex.py
│   │   │   └── discover.py
│   │   ├── ofx_parser.py
│   │   ├── pdf_parser.py
│   │   └── deduplicator.py
│   ├── categorize/
│   │   ├── __init__.py
│   │   ├── normalizer.py         # Merchant string cleaning
│   │   ├── merchant_db.py        # Curated merchant dictionary
│   │   ├── rule_engine.py        # Stage 1: deterministic rules
│   │   ├── embedder.py           # Stage 2: sentence transformer
│   │   ├── classifier.py         # Combined classifier
│   │   └── active_learner.py     # Stage 3: feedback loop
│   ├── features/
│   │   ├── __init__.py
│   │   ├── transaction_features.py
│   │   ├── rolling_features.py
│   │   ├── recurrence_detector.py
│   │   ├── payday_detector.py
│   │   └── feature_store.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── forecaster/
│   │   │   ├── lstm_transformer.py
│   │   │   ├── prophet_xgb.py
│   │   │   └── ensemble.py
│   │   ├── anomaly/
│   │   │   ├── spending_drift.py     # Autoencoder
│   │   │   ├── cashflow_anomaly.py   # Isolation Forest
│   │   │   ├── subscription_creep.py
│   │   │   ├── lifestyle_inflation.py
│   │   │   └── overdraft_risk.py     # XGBoost + SHAP
│   │   └── training/
│   │       ├── walk_forward.py
│   │       └── hyperparameter.py
│   ├── output/
│   │   ├── __init__.py
│   │   ├── vital_signs.py
│   │   ├── report_generator.py
│   │   └── pdf_export.py
│   ├── dashboard/
│   │   ├── app.py                # Streamlit entry
│   │   ├── pages/
│   │   │   ├── overview.py
│   │   │   ├── cashflow.py
│   │   │   ├── categories.py
│   │   │   ├── subscriptions.py
│   │   │   ├── anomalies.py
│   │   │   └── scenarios.py
│   │   └── components/
│   │       ├── charts.py
│   │       └── widgets.py
│   └── db/
│       ├── __init__.py
│       ├── schema.py
│       └── store.py
├── data/
│   ├── merchants/                # Curated merchant dictionary
│   └── sample/                   # Sample CSV for testing
├── models/                       # Saved model weights
├── tests/
│   ├── test_parsers/
│   ├── test_categorize/
│   ├── test_features/
│   ├── test_models/
│   └── conftest.py
└── docs/
    ├── architecture.md
    └── user-guide.md
```
