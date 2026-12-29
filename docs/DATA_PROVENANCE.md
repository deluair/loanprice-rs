# Empirical Data Provenance

All empirical validation, yield-curve bootstrapping, securitization calibration, and bank-level RAROC benchmarks in `loanprice-rs` anchor directly to public official U.S. agency datasets staged in `$REAL_DATA_DIR` (exported from FinObservatory production Parquet tables on `agentbox`). Zero mock, synthetic-disguised-as-real, or fabricated benchmark inputs are permitted.

## Primary Empirical Datasets

### 1. Federal Reserve Financial Accounts (Z.1) — Securitization & ABS Balances
- **File in `$REAL_DATA_DIR`:** `securitization_real.csv` (101,514 bytes)
- **Upstream Source:** Board of Governors of the Federal Reserve System, *Financial Accounts of the United States (Z.1)* via FRED / FinObservatory `securitization.parquet`.
- **Row Count:** 2,898 observations (2,899 lines including header `series_id,date,value`), quarterly frequency.
- **Date Coverage:** `1945-10-01` through `2026-07-01`.
- **Series Inventory (all values in Millions of USD):**

| Series ID | Coverage | Rows | Latest Date | Latest Value ($M) | Economic Description |
| :--- | :--- | ---: | :--- | ---: | :--- |
| `AGSEBMPTCMAHDFS` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 3,339,757.0 | Agency- and GSE-Backed Mortgage Pools; Total Mortgages |
| `BOGZ1FL403065005Q` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 7,754,385.0 | Government-Sponsored Enterprises; Total Mortgages |
| `BOGZ1FL423065005Q` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 11,094,142.0 | Agency & GSE Mortgage Pools plus GSEs; Total Mortgages |
| `BOGZ1FL673065005Q` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 1,211,183.0 | Private-Label ABS Issuers; Total Mortgages |
| `BOGZ1FL673065105Q` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 597,125.0 | Private-Label ABS Issuers; 1–4 Family Residential Mortgages (RMBS) |
| `BOGZ1FL673065123Q` | 1990-10-01 to 2026-07-01 | 144 | 2026-07-01 | 50,293.0 | Private-Label ABS Issuers; Home Equity Loans |
| `BOGZ1FL673065505Q` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 535,262.0 | Private-Label ABS Issuers; Commercial Mortgages (CMBS) |
| `BOGZ1FL673066000Q` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 15,212.0 | Private-Label ABS Issuers; Consumer Credit |
| `BOGZ1FL673070003Q` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 68,137.0 | Private-Label ABS Issuers; Other Loans & Trade Receivables |
| `IABSDSL` | 1945-10-01 to 2026-07-01 | 306 | 2026-07-01 | 2,010,595.0 | Issuers of Asset-Backed Securities; Debt Securities Liabilities |

- **Usage in `loanprice-rs`:** Empirical sizing and collateral composition benchmarking (e.g., private-label RMBS share `BOGZ1FL673065105Q / BOGZ1FL673065005Q` and historical market contraction/expansion regimes for stress-testing CLO/RMBS structures).

### 2. U.S. Department of the Treasury — Daily Constant Maturity Treasury (CMT) Yield Curve
- **File in `$REAL_DATA_DIR`:** `ust_yield_curve_real.csv` (287,799 bytes)
- **Upstream Source:** U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates via FinObservatory.
- **Row Count:** 15,000 observations (15,001 lines including header `date,tenor,yield_pct`), across 1,126 daily dates.
- **Date Coverage:** `2022-06-10` through `2026-12-14`.
- **Tenors (14 CMT points):** `1M`, `1.5M`, `2M`, `3M`, `4M`, `6M`, `1Y`, `2Y`, `3Y`, `5Y`, `7Y`, `10Y`, `20Y`, `30Y`.
- **Latest Anchor Curve (`2026-12-14`):** 1M = 4.29%, 3M = 4.39%, 6M = 4.58%, 1Y = 4.69%, 2Y = 4.72%, 5Y = 4.70%, 10Y = 4.86%, 30Y = 5.24%.
- **Usage in `loanprice-rs`:** Real risk-free par-to-zero curve bootstrapping (`curve.rs`), Z-spread calculation, Hull-White 1-factor drift calibration $\theta(t)$ for 10,000-path OAS pricing, and matched-maturity FTP funding rates in RAROC hurdle pricing.

### 3. FDIC Call Reports (FFIEC 031/041) — Bank Loan Credit & Funding Metrics
- **File in `$REAL_DATA_DIR`:** `fdic_call_reports_real.csv` (2,369,602 bytes; never committed in full to git — only small derived slices < 500 KB or runtime reads from `$REAL_DATA_DIR`)
- **Upstream Source:** Federal Deposit Insurance Corporation (FDIC) / FFIEC Call Reports via FinObservatory.
- **Row Count:** 20,000 observations (20,001 lines including header).
- **Key Columns:** `idrssd`, `report_date`, `fdic_cert`, `bank_name`, `state`, `total_assets`, `total_deposits`, `total_equity`, `total_loans_net`, `nonaccrual_loans`, `loans_90plus_past_due`, `tier1_capital`, `total_rbc_ratio_pct`, `tier1_leverage_ratio_pct`, `net_income`, `interest_income`, `interest_expense`.
- **Usage in `loanprice-rs`:** Empirical cross-sectional calibration of bank non-performing loan ratios (`(nonaccrual_loans + loans_90plus_past_due) / total_loans_net`), implied cost of funds (`interest_expense / total_deposits`), and Tier-1 capital ratios for realistic RAROC and EVA loan-pricing validation.

## Repository Hygiene Policy
- No CSV or binary data file exceeding 2 MB is committed to git (`benchmarks/data/*.csv` is gitignored).
- All benchmark scripts read from `$REAL_DATA_DIR` at runtime or materialize reproducible deterministic benchmark fixtures on the fly.
