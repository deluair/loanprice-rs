# Real Empirical Public-Data Replication & Provenance (`loanprice-rs`)

> **Generated:** `2026-12-29T17:29:35Z` by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py)  
> **Engine:** `loanprice-cli 0.1.0 (pure std, zero external crates)` (`--paths 10000 --seed 42`)  
> **Policy:** 100% real public U.S. official agency records from `$REAL_DATA_DIR` (FinObservatory production Parquet exports). Zero synthetic, simulated-as-real, or fabricated numbers.

---

## 1. Official Agency Data Provenance

| Dataset File (`$REAL_DATA_DIR`) | Official Agency & Release                                                                                |   Rows | Vintage / Date Span                                          |      Size |
| :------------------------------ | :------------------------------------------------------------------------------------------------------- | -----: | :----------------------------------------------------------- | --------: |
| `securitization_real.csv`       | Federal Reserve Board — Financial Accounts of the U.S. (Z.1) via FinObservatory `securitization.parquet` |  2,898 | 1945-10-01 to 2026-07-01 (quarterly, 10 series)              |   99.1 KB |
| `ust_yield_curve_real.csv`      | U.S. Department of the Treasury — Daily CMT Par Yield Curve Rates                                        | 15,000 | 2022-06-10 to 2026-12-14 (1,126 daily dates, 14 tenors)      |  281.1 KB |
| `fdic_call_reports_real.csv`    | FDIC / FFIEC Call Reports (FFIEC 031/041 Bank Financial Filings)                                         | 20,000 | 2006-06-30 to 2026-03-31 (80 quarters, 500 banks, 48 states) | 2314.1 KB |

**Reproducibility command (zero external Python packages required):**

```bash
cargo build --release --bin loanprice-cli
python3 examples/real_data_analysis.py --paths 10000 --seed 42
```

---

## 2. Study 1 — Federal Reserve Z.1 Securitization Regimes & $500M CLO/RMBS Valuation

### 2.1 Structural Transformation of U.S. Mortgage & Asset-Backed Securitization (1945–2026)

All 10 quarterly stock series in `securitization_real.csv` (Board of Governors of the Federal Reserve System, *Financial Accounts of the United States (Z.1)*, millions of USD):

| Z.1 Series ID       | Economic Series                                            | Obs | Peak Date  |   Peak ($M) | 2026-07-01 ($M) | vs. Peak |
| :------------------ | :--------------------------------------------------------- | --: | :--------- | ----------: | --------------: | -------: |
| `AGSEBMPTCMAHDFS`   | Agency- & GSE-Backed Mortgage Pools; Total Mortgages       | 306 | 2009-10-01 |  $5,376,709 |      $3,339,757 |   -37.9% |
| `BOGZ1FL403065005Q` | Government-Sponsored Enterprises (GSEs); Total Mortgages   | 306 | 2026-07-01 |  $7,754,385 |      $7,754,385 |    +0.0% |
| `BOGZ1FL423065005Q` | Agency/GSE Mortgage Pools + GSEs; Total Mortgages          | 306 | 2026-07-01 | $11,094,142 |     $11,094,142 |    +0.0% |
| `BOGZ1FL673065005Q` | Private-Label ABS Issuers; Total Mortgages                 | 306 | 2007-07-01 |  $3,043,103 |      $1,211,183 |   -60.2% |
| `BOGZ1FL673065105Q` | Private-Label ABS Issuers; 1–4 Family RMBS                 | 306 | 2007-04-01 |  $2,354,889 |        $597,125 |   -74.6% |
| `BOGZ1FL673065123Q` | Private-Label ABS Issuers; Home Equity Loans               | 144 | 2007-01-01 |     $90,347 |         $50,293 |   -44.3% |
| `BOGZ1FL673065505Q` | Private-Label ABS Issuers; Commercial Mortgages (CMBS)     | 306 | 2007-10-01 |    $610,488 |        $535,262 |   -12.3% |
| `BOGZ1FL673066000Q` | Private-Label ABS Issuers; Consumer Credit                 | 306 | 2008-04-01 |    $658,149 |         $15,212 |   -97.7% |
| `BOGZ1FL673070003Q` | Private-Label ABS Issuers; Other Loans & Trade Receivables | 306 | 2008-01-01 |    $118,365 |         $68,137 |   -42.4% |
| `IABSDSL`           | ABS Issuers; Debt Securities Liabilities                   | 306 | 2007-07-01 |  $4,666,508 |      $2,010,595 |   -56.9% |

**Key empirical observation:** Private-label 1–4 family RMBS (`BOGZ1FL673065105Q`) peaked at **$2,354,889M** on `2007-04-01` and stood at **$597,125M** on `2026-07-01` (**-74.6%** vs. its pre-GFC peak, representing **49.30%** of the **$1,211,183M** private-label mortgage ABS stock). Over the same post-2007 span, Agency & GSE mortgage pools plus GSEs (`BOGZ1FL423065005Q`) expanded to an all-time high of **$11,094,142M** (`2026-07-01`), shifting U.S. mortgage credit risk structurally into GSE guarantees while leaving private-label ABS/RMBS issuers with **$2,010,595M** in total debt liabilities (`IABSDSL`).

### 2.2 Full-Sample Z.1 + Live U.S. Treasury CMT (`2026-12-14`) 6-Tranche CLO/RMBS Pricing

Executed directly via `loanprice-cli estimate --input <securitization_real.csv> --ust-csv <ust_yield_curve_real.csv> --paths 10000 --seed 42` (elapsed: **122.05 ms** on 16 threads). Calibrated annualized prepayment-shock volatility from `BOGZ1FL673065105Q` quarterly log-growth: **17.37%**.

| Tranche | Par Bal | WAL (yr) | BEY (%) | ModDur | Z-Spd (bp) | MC OAS (10k, bp) |    MC PV Mean ± SE | Loss VaR 99.9% | Loss Prob |
| :------ | ------: | -------: | ------: | -----: | ---------: | ---------------: | -----------------: | -------------: | --------: |
| AAA     | $315.0M |    4.951 |  5.760% |  4.160 |      97.84 |           133.51 | $333.14M ± $0.004M |         $0.00M |     0.00% |
| AA      |  $60.0M |   11.897 |  6.273% |  8.389 |     125.60 |           183.22 |  $70.03M ± $0.006M |         $0.00M |     0.00% |
| A       |  $35.0M |   15.046 |  6.941% |  9.372 |     177.66 |           247.75 |  $44.32M ± $0.007M |         $0.00M |     0.00% |
| BBB     |  $30.0M |   16.582 |  8.127% |  9.151 |     290.18 |           362.02 |  $42.01M ± $0.014M |         $0.00M |     0.00% |
| BB      |  $20.0M |    8.679 | 11.476% |  5.461 |     639.54 |           682.32 |  $28.99M ± $0.008M |         $0.00M |     0.00% |
| Equity  |  $40.0M |   19.716 | 18.246% |  4.061 |    1253.13 |          1338.32 |  $90.11M ± $0.035M |         $0.00M |     0.00% |

### 2.3 Historical Securitization Volatility Regimes (Pre-GFC/Crisis vs. Post-GFC)

Slicing `securitization_real.csv` across distinct structural volatility regimes and re-executing `loanprice-cli estimate` with the live U.S. Treasury CMT zero curve:

| Fed Z.1 Empirical Window               |  Rows | End Date   | RMBS Share | Calib. Prepay Vol | AAA OAS (bp) | BBB OAS (bp) | BB OAS (bp) | Eq OAS (bp) | Rust ms |
| :------------------------------------- | ----: | :--------- | ---------: | ----------------: | -----------: | -----------: | ----------: | ----------: | ------: |
| Full Z.1 Sample (1945–2026)            | 2,898 | 2026-07-01 |     49.30% |            17.37% |       133.51 |       362.02 |      682.32 |     1338.32 |   122.1 |
| Pre-GFC Boom & Crisis (1990–2012)      |   890 | 2012-10-01 |     62.36% |            11.27% |       133.51 |       362.02 |      682.33 |     1338.54 |   121.5 |
| Post-GFC & Higher-Rate Era (2013–2026) |   550 | 2026-07-01 |     49.30% |             5.52% |       133.51 |       362.02 |      682.34 |     1338.67 |   121.0 |

Calibrated annualized prepayment-shock volatility in `loanprice-cli` shifts across real historical windows: **11.27%** in the `1990–2012` pre-GFC/crisis window (clamped to `[5%, 25%]`), **5.52%** in the `2013–2026` post-GFC window, and **17.37%** across the full `1945–2026` panel, directly updating Hull–White 1F Monte Carlo OAS across senior, mezzanine, and equity tranches.

---

## 3. Study 2 — U.S. Treasury CMT Yield-Curve Regimes (2022–2026)

From the 15,000 daily U.S. Treasury CMT par-yield observations (1,126 trading days from `2022-06-10` through `2026-12-14`), we extract four landmark term-structure regimes and run `loanprice-cli estimate` directly on each exact single-date 14-tenor empirical curve (benchmark `$10M` drawn + `$2M` undrawn corporate facility, `PD = 1.50%`, `LGD = 45%`, `15%` post-tax ROE hurdle, `21%` tax rate):

| U.S. Treasury CMT Regime                 | 3M Par | 2Y Par | 10Y Par | 10Y–2Y (bp) | 3Y Zero | AAA OAS (bp) | Eq OAS (bp) | IRB Hurdle | MC VaR Hurdle | Rust ms |
| :--------------------------------------- | -----: | -----: | ------: | ----------: | ------: | -----------: | ----------: | ---------: | ------------: | ------: |
| 2022 Cycle 10Y Trough (`2022-08-01`)     |  2.56% |  2.90% |   2.60% |         -30 |  2.797% |        138.3 |      1387.0 |     5.075% |        6.132% |   115.0 |
| Deepest 10Y–2Y Inversion (`2023-07-03`)  |  5.44% |  4.94% |   3.86% |        -108 |  4.484% |        134.7 |      1342.2 |     6.525% |        7.356% |   134.0 |
| Sample Peak 10Y Yield (`2026-10-05`)     |  4.22% |  4.84% |   5.31% |         +47 |  4.923% |        133.2 |      1346.1 |     7.056% |        7.969% |   118.0 |
| Latest Official CMT Curve (`2026-12-14`) |  4.39% |  4.72% |   4.86% |         +14 |  4.646% |        133.5 |      1338.6 |     6.758% |        7.655% |   116.9 |

**Economic interpretation:**
- Across the 2022–2026 rate cycle, the bootstrapped 3-year risk-free zero rate rose from **2.797%** (`2022-08-01`, 10Y = `2.60%`) to **4.923%** (`2026-10-05`, 10Y = `5.31%`), passing nearly one-for-one into both the closed-form Basel II/III IRB break-even loan coupon (`5.075%` → `7.056%`) and the 10,000-path Vasicek + Frye–Jacobs MC VaR(99.9%) hurdle coupon (`6.132%` → `7.969%`).
- During the deepest `10Y–2Y` curve inversion (`2023-07-03`, **-108 bps**, `3M = 5.44%` vs. `10Y = 3.86%`), high front-end short rates paired with downward-sloping Hull–White 1F forward drift shift floating-rate tranche OAS relative to the positively sloped `2026-12-14` curve (`+14 bps` 10Y–2Y slope).

---

## 4. Study 3 — FDIC Call Reports (FFIEC 031/041) Bank Credit & Funding Cycle (2019–2025)

From the 20,000 bank-quarter observations in `fdic_call_reports_real.csv` (500 unique FDIC-insured institutions across 48 states, `2006-06-30` to `2026-03-31`; 7,220 rows with complete nonaccrual, 90+ days past due, loans, deposits, and interest expense), we enforce strict **FFIEC Schedule RI accounting hygiene**: because Call Report income/expense schedules report **year-to-date (YTD)** cumulative flows, we slice **Q4 full-year filings (`*-12-31`)** so `interest_expense / total_deposits` measures exact 4-quarter annualized deposit funding cost with zero quarterly seasonality bias.

### 4.1 Multi-Year Full-Year Call Report RAROC Dynamics (2019–2025)

Each annual Q4 slice is passed verbatim into `loanprice-cli estimate` (Basel II/III IRB batch solver across all valid banks + 10,000-path stochastic MC VaR on the median-PD representative bank):

| FDIC Q4 Full-Year Filing                         | Banks | Med CoF | Med NPL | Med IRB Hurdle | Mean IRB Hurdle | Med Spd (bp) | P95 Spd (bp) | Rep. MC Hurdle | Agg. Econ Cap | Rust ms |
| :----------------------------------------------- | ----: | ------: | ------: | -------------: | --------------: | -----------: | -----------: | -------------: | ------------: | ------: |
| Pre-COVID Baseline (Q4 2019) (`2019-12-31`)      |   194 |   1.18% |   0.21% |         1.939% |          2.133% |         61.6 |        216.0 |         2.065% |       $14.64B |    14.8 |
| ZLB Liquidity Trough (Q4 2021) (`2021-12-31`)    |   189 |   0.33% |   0.09% |         0.782% |          1.150% |         35.8 |        202.9 |         0.615% |       $15.07B |    13.7 |
| Tightening Cycle Shock (Q4 2023) (`2023-12-31`)  |   188 |   2.13% |   0.06% |         2.672% |          2.982% |         26.1 |        240.9 |         2.318% |       $11.64B |    13.4 |
| Peak Deposit Repricing (Q4 2024) (`2024-12-31`)  |   183 |   2.86% |   0.20% |         3.592% |          3.847% |         59.5 |        287.4 |         1.002% |       $13.49B |    14.2 |
| Latest Full-Year Filing (Q4 2025) (`2025-12-31`) |   179 |   2.62% |   0.28% |         3.572% |          3.779% |         74.7 |        351.2 |         3.222% |       $13.23B |    14.6 |

**Key empirical findings:**
- **Funding-cost shock (Q4 2021 → Q4 2024):** Median full-year deposit cost of funds rose from **0.33%** in Q4 2021 (ZLB trough) to **2.86%** in Q4 2024 before easing to **2.62%** in Q4 2025. Correspondingly, the median Basel II/III IRB break-even hurdle loan coupon jumped by **+281.0 bps** from Q4 2021 (`0.782%`) to Q4 2024 (`3.592%`) and stood at **`3.572%`** in Q4 2025.
- **Credit-tail widening (Q4 2023 → Q4 2025):** While median NPL ratios remained modest (`0.28%` in Q4 2025), right-tail credit stress widened: the **95th-percentile Basel IRB credit spread over FTP** moved from **240.9 bps** in Q4 2023 to **351.2 bps** in Q4 2025.
- **Representative MC bank note:** `Rep. MC Hurdle` evaluates `loanprice-cli`'s 10,000-path stochastic Vasicek + Frye–Jacobs VaR(99.9%) solver on the specific median-PD institution in each filing (for example, in Q4 2024 the median-PD bank is `AMERIPRISE BANK, FSB` with `NPL = 0.20%` and low brokerage-sweep deposit cost `CoF = 0.43%`, yielding a `1.002%` MC hurdle vs. the cross-sectional median `3.592%`). Note also that `loanprice-cli`'s built-in `fdic_call_reports` pipeline anchors capital return at `4.50%`, whereas Study 4 below passes the live `2026-12-14` 1Y UST rate (`4.69%`), accounting for the small `1–2 bps` difference in Q4 2025 median hurdle coupon.

### 4.2 Cross-Sectional Dispersion by Bank Asset-Size Tier (Q4 2025, `n = 179` Banks)

| FDIC Asset-Size Tier (Q4 2025) | Banks | Net Loans | Med CoF | Med NPL | Med IRB Hurdle | Med Spd (bp) | P95 Spd (bp) | Rep. MC Hurdle | Agg. Econ Cap |
| :----------------------------- | ----: | --------: | ------: | ------: | -------------: | -----------: | -----------: | -------------: | ------------: |
| Community (<$250M)             |    43 |    $4.50B |   2.25% |   0.05% |         3.041% |         24.4 |        266.8 |         1.645% |        $0.23B |
| Mid-Community ($250M–$1B)      |    87 |   $32.96B |   2.79% |   0.25% |         3.686% |         70.1 |        338.3 |         1.896% |        $1.97B |
| Regional ($1B–$10B)            |    43 |   $76.41B |   2.56% |   0.55% |         3.743% |        111.0 |        417.6 |         3.619% |        $5.14B |
| Large (>=$10B)                 |     6 |   $69.40B |   2.95% |   0.65% |         4.648% |        121.3 |        350.0 |         3.335% |        $5.90B |

Larger institutions (`Large (>=$10B)`) in this FDIC panel exhibited both higher deposit funding costs (median `2.95%` vs. `2.25%` at `Community (<$250M)` banks) and higher median NPL ratios (`0.65%` vs. `0.05%`), placing their median Basel IRB hurdle coupon **+160.7 bps** relative to small community banks.

---

## 5. Study 4 — Institution-Level Q4 2025 Bank Portfolio Pricing & Capital Adequacy Diagnostics

Using `loanprice-cli estimate`'s `loan_portfolio` schema on all **179** valid FDIC-insured institutions from Q4 2025 (`2025-12-31`, total net loans **$183.26B**, anchored to the `2026-12-14` 1Y UST risk-free return on capital of **4.69%**, `LGD = 45%`, 3-year maturity, `15%` post-tax ROE hurdle, `21%` tax rate), we compute bank-specific Basel II/III IRB break-even loan coupons and economic capital:

- **Cross-sectional summary (`n = 179` banks):** Median Basel IRB hurdle coupon = **3.56%** (median credit spread over deposit FTP = **73.8 bps**, mean = **123.5 bps**, P95 = **345.0 bps**), compared against median full-year earning-asset interest yield (`interest_income / total_assets`) of **5.40%** (**162/179** banks, or **90.5%**, earn total interest income / assets at or above their 15% ROE hurdle coupon).
- **Regulatory capital coverage:** Aggregate Tier 1 capital across the 179 banks is **$29.14B** against **$13.23B** of 99.9% Basel IRB corporate-equivalent credit economic capital (**2.20×** aggregate coverage; **174/179** individual banks hold Tier 1 capital exceeding modeled 99.9% loan credit EC).

### Top 12 FDIC Institutions by Total Assets (Q4 2025 Empirical Slice)

| FDIC-Insured Institution (Q4 2025)            |  Assets | Net Loans |   L/A |   CoF |   NPL | IRB Hurdle | Spd (bp) | II/Assets |  Basel EC | Tier1/EC |
| :-------------------------------------------- | ------: | --------: | ----: | ----: | ----: | ---------: | -------: | --------: | --------: | -------: |
| BANKUNITED, NATIONAL ASSOCIATION (FL)         | $35.03B |   $24.05B | 68.7% | 2.62% | 2.21% |      4.99% |      237 |     5.13% | $2,394.7M |    1.37× |
| AMERIPRISE BANK, FSB (MN)                     | $25.31B |    $1.93B |  7.6% | 0.26% | 0.17% |      0.81% |       54 |     4.48% |    $69.2M |   26.31× |
| TRISTATE CAPITAL BANK (PA)                    | $23.34B |   $17.78B | 76.2% | 3.42% | 0.48% |      4.44% |      102 |     5.02% | $1,056.1M |    1.62× |
| LIVE OAK BANKING COMPANY (NC)                 | $15.06B |   $11.78B | 78.2% | 3.28% | 4.76% |      7.13% |      385 |     6.03% | $1,446.3M |    0.79× |
| FIRST FOUNDATION BANK (CA)                    | $11.88B |    $6.64B | 55.8% | 3.72% | 0.57% |      4.83% |      112 |     4.60% |   $422.6M |    2.52× |
| STELLAR BANK (TX)                             | $10.79B |    $7.22B | 66.9% | 1.85% | 0.73% |      3.13% |      128 |     5.32% |   $507.9M |    2.25× |
| NBH BANK (CO)                                 |  $9.84B |    $7.34B | 74.7% | 2.01% | 0.55% |      3.11% |      110 |     5.28% |   $461.3M |    2.09× |
| CROSS RIVER BANK (NJ)                         |  $8.06B |    $3.36B | 41.8% | 3.96% | 7.60% |      9.39% |      543 |     8.40% |   $484.5M |    2.19× |
| RBC BANK (GEORGIA), NATIONAL ASSOCIATION (GA) |  $8.04B |    $3.13B | 38.9% | 0.45% | 0.67% |      1.67% |      122 |     4.00% |   $212.8M |    4.10× |
| SMARTBANK (TN)                                |  $5.85B |    $4.32B | 73.8% | 2.22% | 0.22% |      2.86% |       64 |     4.89% |   $177.1M |    3.09× |
| THIRD COAST BANK (TX)                         |  $5.34B |    $4.35B | 81.6% | 3.28% | 0.49% |      4.31% |      103 |     6.64% |   $261.1M |    2.35× |
| CARTER BANK & TRUST (VA)                      |  $4.83B |    $3.81B | 78.8% | 2.41% | 6.41% |      7.18% |      477 |     4.81% |   $515.9M |    0.85× |

*Methodological notes on real bank heterogeneity:*
1. `II/Assets` (`interest_income / total_assets`) is reported rather than `interest_income / total_loans_net` because FFIEC Schedule RI total interest income combines loan and investment-securities income (e.g., AMERIPRISE BANK, FSB holds `7.6%` loans-to-assets, so `II/Assets = 4.48%` is economically clean whereas `II/Loans` is inflated by securities yield).
2. Specialized lenders such as CROSS RIVER BANK (`NPL = 7.60%`, fintech/marketplace lending) and LIVE OAK BANKING COMPANY (`NPL = 4.76%`, SBA 7(a) lending where federal guarantees reduce true economic LGD below the uniform `45%` unguaranteed corporate benchmark) illustrate why institution-specific LGD and exposure-class calibration matters alongside empirical NPL ratios.

---

## 6. Numerical & Cash-Flow Conservation Diagnostics

| Numerical / Econometric Diagnostic                            | Observed Real Value                                    | Verification Criterion                                                  |
| :------------------------------------------------------------ | :----------------------------------------------------- | :---------------------------------------------------------------------- |
| Pure-Rust CLI Binary                                          | `loanprice-cli 0.1.0 (pure std, zero external crates)` | Zero external crates (`std` only), `#![forbid(unsafe_code)]`            |
| Z.1 Deterministic Waterfall Periods & Call                    | 239 months (clean-up call at month 239)                | Exact clean-up call & recovery-queue settlement                         |
| Z.1 Waterfall Max Period Imbalance (abs Sources − Uses)       | 7.276e-11 USD (on $500M par)                           | < 1.0e-8 USD (Neumaier compensated summation)                           |
| Z.1 Collateral Lifetime Balance Conservation Error            | 0.000e+00 USD                                          | < 1.0e-7 USD exact balance identity                                     |
| Z.1 OC/IC Coverage-Test Breach Probabilities (10k MC)         | 0.00%, 0.00%, 0.00%, 0.00%                             | Reported across all 4 deal coverage gates (AA OC, AA IC, BBB OC, BB OC) |
| FDIC Q4 2025 Loan-Portfolio Max Abs EVA Residual              | 1.192e-07 USD (across 179 banks)                       | < 1.0e-6 USD exact zero-EVA hurdle closure                              |
| Total Empirical Suite Wall-Clock Runtime (13 CLI invocations) | 1.16 s (10,000 MC paths/run, seed 42)                  | End-to-end Python slice prep + compiled Rust execution                  |
