# loanprice-rs

**Risk-Adjusted Loan Pricing (RAROC), Effective Interest Rate & Multi-Tranche CLO/RMBS Waterfall Engine in Pure Base Rust**

`loanprice-rs` is a zero-dependency (`std`-only) Rust library and CLI for structured-credit cash-flow projection, fixed-income analytics, multi-factor Option-Adjusted Spread (OAS) simulation, and Risk-Adjusted Return on Capital (RAROC) / Economic Value Added (EVA) loan pricing.

---

## Overview

Pricing a multi-tranche CLO or RMBS deal—or solving a loan's break-even RAROC hurdle coupon under correlated rate and default risk—creates a tight computational bottleneck in empirical banking research and production risk desks:

- **Deterministic path:** 360 monthly periods of collateral prepayment (PSA/CPR, Richard–Roll S-curve with burnout), default (SDA/CDR, Vasicek factor-conditioned MDR), FIFO lag-adjusted recovery pipelines (fixed or Frye–Jacobs 2012 correlated LGD), interest/principal waterfalls across AAA/AA/A/BBB/BB/Equity tranches, exact algebraic Overcollateralization (OC) and Interest Coverage (IC) diversion cures, mezzanine PIK capitalization, turbo amortization, and clean-up/optional calls.
- **Analytics & curve layer:** U.S. Treasury CMT par-to-zero bootstrapping, safeguarded Brent–Dekker and Newton–Brent root-finding, IFRS 9 / ASC 310-20 Effective Interest Rate (EIR) / IRR, Weighted Average Life (WAL), Macaulay/Modified/Effective Duration & Convexity, DV01, Yield-to-Worst (YTW), and static Z-spread.
- **Stochastic layer:** 10,000 correlated antithetic Monte Carlo paths of short rates (Vasicek, CIR full-truncation Euler, Hull–White 1F G1++), AR(1) systematic credit health, and prepayment shocks, yielding path-dependent tranche PV distributions, tail losses, trigger-breach probabilities, exact OAS, and Basel II/III IRB ASRF vs. Monte Carlo VaR/Expected Shortfall RAROC hurdle pricing.

### Why Pure Base Rust (Zero External Dependencies)

`crates/loanprice-core/Cargo.toml` contains an empty `[dependencies]` section—strictly Rust `std` with `#![forbid(unsafe_code)]` and zero `.unwrap()`, `.expect()`, or `panic!()` calls in library or CLI code. `crates/loanprice-cli/Cargo.toml` depends solely on `loanprice-core`.

- **Auditability:** All linear algebra (Cholesky, LU with partial pivoting, QR), special functions (`erfc`, `normal_inv_cdf`, incomplete beta, Student-$t$), Neumaier/Welford accumulators, `SplitMix64` + `Xoshiro256++` PRNGs, RFC-4180 CSV parser, JSON serializer, and CLI argument handling live in inspectable workspace source files.
- **Reproducibility & longevity:** Builds offline with `cargo build --release`—no registry fetches, no version churn, and zero supply-chain drift for academic replication packages, SR 11-7 model-risk reviews, or air-gapped central-bank environments.
- **Deterministic multi-core execution:** Per-path PRNG stream splitting under `std::thread::scope` guarantees bit-for-bit identical output across arbitrary thread counts on the same architecture and `libm`.

---

## Live Measured Benchmarks

All timings and empirical outputs below are populated exclusively from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T17:43:20Z`, seed `42`, uncapped across all engines).

**Scale workload (`benchmarks/data/scale.csv`):** 2,898 quarterly observations of Federal Reserve Financial Accounts (Z.1) securitization series (`1945-10-01` to `2026-07-01`) anchored to the 14-tenor U.S. Treasury CMT yield curve (`2026-12-14`), running the canonical 6-tranche `$500M` CLO/RMBS structure (AAA `$315M`, AA `$60M`, A `$35M`, BBB `$30M`, BB `$20M`, Equity `$40M`) over 360 monthly periods × **10,000 antithetic Monte Carlo paths** (OAS per tranche) plus analytic and 10,000-path stochastic RAROC hurdle solvers. Protocol: 1 cold run + 3 warm runs (median reported).

### Scale Benchmark (10,000 Paths, `scale.csv`)

| Host | Arch / Threads | Engine | Cold (ms) | Warm Median (ms) | Min–Max (ms) | Throughput (paths/s) | Same-Host Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `b2` | Linux x86_64, AMD Ryzen 7 6800H (16T) | **Rust (`loanprice-cli`)** | 74.82 | **77.19** | 71.69–96.20 | 129,547 | **1.00×** |
| `b2` | Linux x86_64, AMD Ryzen 7 6800H | Python 3.12.3 + NumPy 2.6.0 / SciPy | 896.76 | 895.60 | 893.22–937.72 | 11,166 | **11.60×** slower |
| `m4` | macOS ARM64 (10T) | **Rust (`loanprice-cli`)** | 69.64 | **69.80** | 69.02–70.77 | 143,270 | **1.00×** |
| `m4` | macOS ARM64 | Python 3.12.13 + NumPy 2.6.0 / SciPy | 581.39 | 569.06 | 567.09–576.33 | 17,573 | **8.15×** slower |
| `mm4` | macOS ARM64 (10T) | **Rust (`loanprice-cli`)** | 105.83 | **110.34** | 99.45–115.67 | 90,628 | **1.00×** |
| `mm4` | macOS ARM64 | StataNow 19.5 SE (Mata, uncapped) | 5,899.00 | 5,242.00 | 5,225.00–5,715.00 | 1,908 | **47.51×** slower |
| `ms5` | macOS ARM64 (18T) | **Rust (`loanprice-cli`)** | 28.02 | **27.63** | 27.51–27.97 | 361,928 | 2.79× faster than `b2` |
| `m5` | macOS ARM64 | R 4.6.2 (`r_m5`) & Rust (`rust_m5`) | — | — | — | — | **Failed (`r_rc = -1`)** |

- **Missing `m5` / R 4.6.2 run (`r_rc = -1`):** In [`benchmarks/results.json`](benchmarks/results.json), both `engines.r_m5` and `engines.rust_m5` are `null` because the fleet staging push to `m5` aborted (`rsync(1786): error: /Users/ratna/scratch/rust-econ-fleet/stage/loanprice-rs/benchmarks/.python_results.json.0RmSZ1p2Zv: open (2) in /Users/ratna: No such file or directory`). All other hosts (`primary_rc = 0`, `stata_rc = 0`, `m4_rc = 0`, `ms5_rc = 0`) completed cleanly.
- **Single-thread vs. multi-thread scaling (from `threads_scaling` in `results.json`):**
  - `b2` (`16T` vs `1T`): `531.23 ms` (`538.43 ms` cold) → `77.19 ms` (**`6.88×`** scaling; even `1T` Rust is `1.69×` faster than vectorized NumPy at `895.60 ms` on `b2`).
  - `m4` (`10T` vs `1T`): `361.02 ms` (`365.56 ms` cold) → `69.80 ms` (**`5.17×`** scaling).
  - `mm4` (`10T` vs `1T`): `435.63 ms` (`440.37 ms` cold) → `110.34 ms` (**`3.95×`** scaling; `1T` Rust is `12.03×` faster than StataNow 19.5 SE on `mm4`).
  - `ms5` (`18T` vs `1T`): `279.37 ms` (`280.51 ms` cold) → `27.63 ms` (**`10.11×`** scaling).
- **Memory footprint:** Python peak RSS on `b2` was `396.01 MB` (`python_b2.peak_rss_mb`; `python_m4` logs macOS `ru_maxrss` in KiB as `439392.0`, ≈ `429.09 MiB`).

### Parity Suite Timings (1,000 Paths + Stress & YTW, `parity.csv`)

| Engine (Host) | Full `parity` Elapsed (ms) | `parity_bench` Warm Median (ms) | Speedup vs. Rust (`b2`, full `parity`) |
| :--- | ---: | ---: | ---: |
| **Rust (`b2`, 16T)** | **11.10** | — | **1.00×** |
| Python 3.12.13 (`m4`) | 112.60 | 91.85 | 10.15× slower |
| Python 3.12.3 (`b2`) | 172.45 | 156.24 | **15.54×** slower |
| StataNow 19.5 SE (`mm4`) | 640.00 | 615.00 | 57.67× slower |
| R 4.6.2 (`m5`) | — | — | Failed (`r_rc = -1`, `r_m5 = null`) |

### Empirical Benchmark Outputs (`rust_b2`, `scale.csv`)

Empirical Z.1 anchor (`2,898` rows through `2026-07-01`): private-label RMBS `$597,125M` of `$1,211,183M` private-label mortgages (`49.30%` share), ABS liabilities `$2,010,595M`, calibrated annualized prepayment-shock volatility `17.37%`. Deterministic waterfall executed `239` periods (called at month `239`) with max period imbalance `$7.28e-11` and collateral balance conservation error `0.0`.

| Tranche | Initial Balance ($M) | WAL (yr) | BEY (%) | ModDur | Z-Spread (bps) | MC OAS (bps, 10k) | MC PV Mean ($M) | Principal Loss ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AAA | 315.0 | 4.9512 | 5.7605% | 4.1600 | 96.78 | 133.50 | 333.14 | 0 |
| AA | 60.0 | 11.8969 | 6.2730% | 8.3891 | 129.37 | 183.26 | 70.03 | 0 |
| A | 35.0 | 15.0461 | 6.9408% | 9.3716 | 185.33 | 247.82 | 44.33 | 0 |
| BBB | 30.0 | 16.5817 | 8.1268% | 9.1510 | 298.46 | 362.10 | 42.08 | 0 |
| BB | 20.0 | 8.6785 | 11.4762% | 5.4605 | 639.37 | 682.32 | 28.99 | 0 |
| Equity | 40.0 | 19.7158 | 18.2459% | 4.0608 | 1,258.73 | 1,337.46 | 90.23 | 0 |

**RAROC Break-Even Hurdle Coupon (`15.00%` post-tax ROE hurdle, `EAD = $11.0M`, `rho = 0.1767`, `MA = 1.2972`):**

- **Analytic Basel II/III IRB ASRF** (`1` iteration): coupon `6.7666%` (`+211.20 bps` over FTP), EIR `7.2325%`, EL `$74,250.00`, EC `$985,672.87`.
- **10,000-path Stochastic MC VaR (`99.9%`)** (`6` iterations): coupon `7.6643%` (`+300.96 bps` over FTP), EIR `8.1947%`, EL `$42,364.26` (`SE = $398.18`), EC `$816,161.68`, VaR `$935,123.27`, ES `$1,078,161.58`.

---

## Mathematical Formulation & Implemented Estimators

Full derivations and edge-case specifications are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Collateral Prepayment, Default & Lagged Recovery (`collateral.rs`)

Annualized CPR and CDR convert to monthly Single Monthly Mortality (SMM) and Monthly Default Rate (MDR) via `expm1`/`ln1p` to preserve full precision for small rates:

$$\text{SMM}_t = -\operatorname{expm1}\!\left(\frac{\ln(1 - \text{CPR}_t)}{12}\right), \qquad \text{MDR}_t = -\operatorname{expm1}\!\left(\frac{\ln(1 - \text{CDR}_t)}{12}\right).$$

- **Prepayment:** Constant CPR, PSA ramp (`min(m_PSA * 0.06 * min(a_t / 30, 1), 1 - 1e-12)`), explicit monthly vector, or Richard–Roll refinancing S-curve with burnout factor $(B_{t-1}/B_0)^{\lambda_{\text{bo}}}$.
- **Default:** Constant CDR, piecewise Standard Default Assumption (SDA, peak `0.0060 * m_SDA` in months 31–60), explicit monthly vector, or Vasicek single-factor conditional default $\text{MDR}_t(Y_t) = \Phi((\Phi^{-1}(p_0) - \sqrt{\rho_c}\,Y_t)/\sqrt{1 - \rho_c})$.
- **Recovery & LGD:** FIFO recovery queue of lag $L$ months with fixed LGD or Frye–Jacobs (2012) systematic LGD:

$$\text{LGD}_t(Y_t) = \frac{\Phi\!\left(\Phi^{-1}(\text{MDR}_t(Y_t)) - k\right)}{\text{MDR}_t(Y_t)}, \qquad k = \frac{\Phi^{-1}(p_0) - \Phi^{-1}(p_0 \cdot \text{LGD}_0)}{\sqrt{1 - \rho_c}}.$$

- **Level-pay principal recursion (cancellation-free):**

$$P^{\text{sched}}_t = B^{\text{surv}}_t \cdot \frac{c_t}{\operatorname{expm1}\!\left(n_t \ln(1 + c_t)\right)}, \qquad P^{\text{prep}}_t = \left(B^{\text{surv}}_t - P^{\text{sched}}_t\right) \text{SMM}_t.$$

### 2. Multi-Tranche CLO/RMBS Waterfall (`waterfall.rs`)

At each period $t$, senior fees and rated class interest ($j = 0, \dots, M-2$) execute sequentially with mezzanine PIK capitalization for deferrable classes. Coverage tests attached to class $k$ divert interest proceeds to redeem senior tranches $0, \dots, k$ sequentially using exact algebraic cures:

$$x^{\text{OC,req}}_{k, t} = \max\!\left(0,\; \text{OC\_Den}_{k, t} - \frac{\text{OC\_Num}_t}{\tau^{\text{OC}}_k}\right), \qquad \Delta I_{k, t} = \max\!\left(0,\; \text{IC\_Den}_{k, t} - \frac{\text{IC\_Num}_t}{\tau^{\text{IC}}_k}\right),$$

where $\text{OC\_Num}_t = B_t + A^{\text{prin}}_t + h_{\text{def}} Q^{\text{rec}}_t$ and IC cure steps sequentially across senior classes $j = 0, \dots, k$ to extinguish $\Delta I_{k,t}$ at each tranche's coupon $c_{j,t}$. Excess interest then funds reserve replenishment, optional turbo amortization, and Equity residual; principal proceeds cure unpaid senior shortfalls before sequential debt redemption and Equity residual. Every period checks $|\text{Sources} - \text{Uses}| < 10^{-10}$ via Neumaier compensated summation.

### 3. Curve Bootstrapping, Root-Finding & Fixed-Income Analytics (`curve.rs`, `analytics.rs`)

- **Par-to-zero bootstrapping:** Log-linear discount interpolation (and monotone cubic Hermite per Fritsch–Carlson 1980) over UST CMT semi-annual par quotes; closed-form at grid-aligned tenors, safeguarded Brent–Newton for intermediate coupon dates.
- **EIR / IRR:** Parameterized in $u = \ln(1 + r_m)$ to enforce $r_m > -1$ unconditionally; reports monthly $r_m$, nominal $12 r_m$, Bond-Equivalent Yield $2\operatorname{expm1}(6\ln(1+r_m))$, and Effective Annual Rate $\operatorname{expm1}(12\ln(1+r_m))$.
- **WAL, Duration, Convexity, DV01, YTW, Z-spread:** Full analytic sensitivities plus optional cash-flow-reprojected effective duration/convexity under parallel shifts $\pm\Delta y$, Yield-to-Worst sweep over optional/clean-up call dates, and static Z-spread over the bootstrapped zero curve.

### 4. Stochastic Short-Rate Simulation & OAS (`stochastic.rs`)

Correlated Cholesky innovations $(W^r, W^c, W^p)$ drive Vasicek (1977), CIR (1985, full-truncation Euler per Lord–Koekkoek–Van Dijk 2010), or Hull–White 1F (1990, G1++ exact initial-curve fit) short rates alongside an AR(1) systematic credit factor. Accumulating the cross-path vector $\bar{w}_t = \frac{1}{N} \sum_{p=1}^N CF_{p,t} D_{p,t}$ via Neumaier summation reduces the OAS solve to an exact, strictly convex 1D Newton–Brent root-find:

$$\overline{PV}(s_{\text{OAS}}) = \sum_{t=1}^{T_{\text{end}}} \bar{w}_t \, e^{-s_{\text{OAS}} t \Delta t} = P_{\text{mkt}}.$$

### 5. RAROC, Economic Capital & EVA Hurdle Solver (`raroc.rs`)

$$\text{RANI}_{\text{post}}(c) = (1 - \tau)\!\left[\text{Rev}(c) + r_k \cdot \text{EC} - r_f A_{\text{drawn}} - (o \cdot E + O_{\text{fix}}) - \text{EL}\right],$$

$$\text{RAROC}_{\text{post}}(c) = \frac{\text{RANI}_{\text{post}}(c)}{\text{EC}}, \qquad \text{EVA}(c) = \left(\text{RAROC}_{\text{post}}(c) - r_h\right) \cdot \text{EC}.$$

- **Basel II/III IRB ASRF (BCBS CRE31):** All 5 exposure classes (`Corporate`, `SmeCorporate`, `ResidentialMortgage`, `QualifyingRevolving`, `OtherRetail`) with maturity adjustment $\text{MA}(\text{PD}, M)$:

$$K(\text{PD}, \text{LGD}, M, \alpha) = \left[\text{LGD} \cdot \Phi\!\left(\frac{\Phi^{-1}(\text{PD}) + \sqrt{\rho}\,\Phi^{-1}(\alpha)}{\sqrt{1 - \rho}}\right) - \text{PD} \cdot \text{LGD}\right] \cdot \text{MA}(\text{PD}, M).$$

- **Monte Carlo Economic Capital:** Type-7 linear-interpolated $\widehat{\text{VaR}}_\alpha$ and Acerbi–Tasche (2002) finite-sample Expected Shortfall $\widehat{\text{ES}}_\alpha$ across 10,000 correlated paths; Common Random Numbers (CRN) Brent solver drives $|\text{EVA}_{\text{MC}}(c^*)| < 10^{-10} A_{\text{drawn}}$.

### Academic References

- **Fabozzi, F. J., & Kothari, V. (2008).** *Introduction to Securitization.* John Wiley & Sons.
- **Saunders, A., & Cornett, M. M. (2020).** *Financial Institutions Management: A Risk Management Approach* (10th ed.). McGraw-Hill Education.
- **Resti, A., & Sironi, A. (2007).** *Risk Management and Shareholders' Value in Banking: From Risk Measurement Models to Capital Allocation Policies.* John Wiley & Sons.
- Vasicek, O. A. (1977), *J. Financ. Econ.*, 5(2), 177–188; Vasicek, O. A. (2002), *Risk*, 15(12), 160–162.
- Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985), *Econometrica*, 53(2), 385–407.
- Hull, J., & White, A. (1990), *Rev. Financ. Stud.*, 3(4), 573–592.
- Frye, J., & Jacobs, M. (2012), *J. Credit Risk*, 8(1), 109–140.
- Acerbi, C., & Tasche, D. (2002), *J. Bank. Financ.*, 26(7), 1487–1503.
- Basel Committee on Banking Supervision (BCBS), *CRE31: Internal Ratings-Based Approach*.
- Brent, R. P. (1973), *Algorithms for Minimization without Derivatives*, Prentice-Hall.
- Lord, R., Koekkoek, R., & Van Dijk, D. (2010), *Quant. Finance*, 10(2), 177–194.
- Welford, B. P. (1962), *Technometrics*, 4(3), 419–420; Neumaier, A. (1974), *ZAMM*, 54(1), 39–51.
- Blackman, D., & Vigna, S. (2021), *ACM Trans. Math. Softw.*, 47(4), 1–32.

Empirical agency data provenance (Fed Z.1 `securitization_real.csv`, U.S. Treasury CMT `ust_yield_curve_real.csv`, FDIC Call Reports `fdic_call_reports_real.csv`) is documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

---

## Quick Start

### Build from Source (Zero External Crates)

```bash
cargo build --release
```

### CLI Commands

```bash
# Self-contained synthetic CLO/RMBS + RAROC demonstration
./target/release/loanprice-cli demo --threads 8 --paths 10000

# Run full estimator on empirical Fed Z.1, UST CMT, FDIC, loan-portfolio, or key/value CSV
./target/release/loanprice-cli estimate --input benchmarks/data/scale.csv --paths 10000 --seed 42 --output out.json

# Exact deterministic & seeded parity suite (curve bootstrap, waterfall, OC/IC stress, YTW, RAROC)
./target/release/loanprice-cli parity --input benchmarks/data/parity.csv --paths 1000 --seed 42 --output parity.json

# Cold + warm end-to-end benchmark (1 cold + R warm runs, median timing)
./target/release/loanprice-cli bench --input benchmarks/data/scale.csv --runs 3 --paths 10000 --seed 42 --output bench.json

# Direct module commands
./target/release/loanprice-cli spec-summary
./target/release/loanprice-cli waterfall --index-rate 0.045
./target/release/loanprice-cli monte-carlo --paths 10000 --seed 42
./target/release/loanprice-cli raroc --paths 10000 --pd 0.015 --lgd 0.45 --hurdle 0.15
```

### Rust Library API

Add `loanprice-core = { path = "crates/loanprice-core" }` to your `Cargo.toml`:

```rust
use loanprice_core::analytics::{analyze_tranche, RootSolverConfig};
use loanprice_core::raroc::{
    solve_raroc_hurdle_coupon_analytic, ExposureClass, LoanAmortization, LoanExposureSpec,
};
use loanprice_core::waterfall::{canonical_clo_500m_benchmark_deal, run_waterfall};
use loanprice_core::Result;

fn main() -> Result<()> {
    // 1. Canonical $500M 6-tranche CLO/RMBS deterministic waterfall
    let deal = canonical_clo_500m_benchmark_deal();
    let wf = run_waterfall(&deal, Some(&[0.045]), None)?;
    let aaa = analyze_tranche(&deal, &wf, 0, None, RootSolverConfig::default())?;
    println!(
        "AAA WAL = {:.4} yr | BEY = {:.4}% | ModDur = {:.4} | MaxImbal = {:.2e}",
        aaa.wal_years,
        aaa.irr.bond_equivalent_yield * 100.0,
        aaa.duration_convexity.modified_duration,
        wf.max_period_imbalance
    );

    // 2. Closed-form Basel II/III IRB RAROC break-even hurdle coupon
    let loan = LoanExposureSpec {
        drawn_principal: 10_000_000.0,
        undrawn_commitment: 2_000_000.0,
        ccf: 0.50,
        coupon_rate: 0.075,
        maturity_years: 3.0,
        amortization: LoanAmortization::LevelPay,
        origination_fee_rate: 0.0050,
        commitment_fee_rate: 0.0025,
        transaction_cost: 15_000.0,
        funding_rate: 0.047,
        operating_cost_rate: 0.0035,
        fixed_operating_cost: 12_000.0,
        pd: 0.015,
        lgd: 0.45,
        asset_correlation_override: None,
        exposure_class: ExposureClass::Corporate,
        capital_return_rate: 0.045,
        tax_rate: 0.21,
        hurdle_rate: 0.15,
        confidence_level: 0.999,
    };
    let hurdle = solve_raroc_hurdle_coupon_analytic(&loan)?;
    println!(
        "Hurdle coupon = {:.4}% (+{:.2} bps over FTP) | EVA residual = {:.2e}",
        hurdle.breakeven_coupon * 100.0,
        hurdle.credit_spread_over_ftp_bps,
        hurdle.eva_residual
    );
    Ok(())
}
```

---

## Python, R & Stata Wrappers (Zero Extra Crates)

After building `loanprice-cli` (`cargo build --release`), Economics and Finance researchers can call the compiled Rust engine directly from Python, R, or Stata—no PyO3, no Cython, no Rcpp, and no SSC packages required. All wrappers auto-discover `loanprice-cli` via `LOANPRICE_CLI`, `$CARGO_TARGET_DIR/{release,debug}`, `./target/{release,debug}`, or `PATH`.

### Python ([`wrappers/python/loanprice_py.py`](wrappers/python/loanprice_py.py))

Marshals NumPy arrays, dicts, pandas DataFrames, or CSV paths automatically and returns typed dataclasses with `numpy.ndarray` vectors (`python3 -m doctest wrappers/python/loanprice_py.py` runs the embedded doctest suite):

```python
import sys
sys.path.insert(0, "wrappers/python")
import numpy as np
import loanprice_py as lp

# Batch-price a loan portfolio (analytic Basel II/III IRB RAROC)
port = lp.price_loan_portfolio({
    "loan_id": ["CORP_IG", "SME_5Y"],
    "drawn_principal": np.array([10_000_000.0, 5_000_000.0]),
    "pd": np.array([0.015, 0.008]),
    "lgd": np.array([0.45, 0.35]),
    "exposure_class": ["corporate", "sme"],
}, paths=0)
print(port.breakeven_coupon, port.credit_spread_over_ftp_bps, port.economic_capital)

# Deterministic CLO/RMBS waterfall + 10,000-path OAS & RAROC hurdle
wf = lp.waterfall(index_rate=0.045)
mc = lp.monte_carlo(paths=10_000, seed=42)
rr = lp.raroc(pd=0.015, lgd=0.45, hurdle=0.15, paths=2_000, seed=42)
```

### R ([`wrappers/r/loanprice.R`](wrappers/r/loanprice.R))

Marshals `data.frame`, `data.table`, or named parameter lists via `data.table::fwrite()` and parses JSON using a built-in base-R parser (uses `jsonlite` if installed) into tidy R lists and `data.frame`s:

```r
source("wrappers/r/loanprice.R")

loans <- data.frame(
  loan_id = c("CORP_IG", "SME_5Y"),
  drawn_principal = c(10e6, 5e6),
  pd = c(0.015, 0.008),
  lgd = c(0.45, 0.35),
  exposure_class = c("corporate", "sme"),
  stringsAsFactors = FALSE
)
port <- loanprice_portfolio(loans, paths = 0L)   # returns tidy list with $loans data.frame
wf   <- loanprice_waterfall(index_rate = 0.045)  # $tranches data.frame
rr   <- loanprice_raroc(pd = 0.015, lgd = 0.45, hurdle = 0.15, paths = 2000L)
```

### Stata ([`wrappers/stata/loanprice.ado`](wrappers/stata/loanprice.ado))

Exports active observations to a temporary CSV (`export delimited`), invokes `loanprice-cli` via `shell`, parses JSON in built-in Mata, and stores all scalars, macros, and matrices in both `e()` and `r()`:

```stata
adopath ++ "wrappers/stata"

* 1. Analytic & Monte Carlo RAROC hurdle coupon (stores e() and r() scalars)
loanprice, mode(raroc) pd(0.015) lgd(0.45) hurdle(0.15) paths(2000)
display e(breakeven_coupon) "  " e(spread_bps) "  " r(economic_capital)

* 2. Parallel loan-portfolio pricing from active dataset + generated variables
loanprice drawn_principal pd lgd, paths(0) generate(lp_) replace
matrix list e(loans)

* 3. Deterministic waterfall & stochastic OAS matrices
loanprice, mode(waterfall) indexrate(0.045)
matrix list e(tranches)
```

---

## Numerical Parity & Local Verification

Evaluated directly against [`benchmarks/results.json`](benchmarks/results.json) using the comparators in [`benchmarks/compare_parity.py`](benchmarks/compare_parity.py) (parity tolerance `1e-10` on rates, ratios, WAL, IRR/EIR, duration/convexity, Z-spread, YTW, OC/IC dates & cures, RAROC, and per-$1-par normalized dollar cash flows; Monte Carlo statistical tolerance `|z| <= 4.5` across independent PRNG streams):

| Comparison | Deterministic Checks | Max Normalized Abs Diff (Worst Field) | MC Statistical Checks | Max `|z|`-Score (Worst Metric) |
| :--- | :---: | :--- | :---: | :--- |
| Rust (`b2`) vs. Python 3.12.3 / NumPy 2.6.0 / SciPy (`b2`) | **258 / 258 PASS** | `3.411e-13` (`tranche_AA.analytic_convexity`, rel `3.896e-15`) | **37 / 37 PASS** | `1.1993` (`parity_mc_Equity.oas_bps`) |
| Rust (`b2`) vs. Python 3.12.13 / NumPy 2.6.0 / SciPy (`m4`) | **258 / 258 PASS** | `3.411e-13` (`tranche_AA.analytic_convexity`, rel `3.896e-15`) | **37 / 37 PASS** | `1.1993` (`parity_mc_Equity.oas_bps`) |
| Rust (`b2`) vs. StataNow 19.5 SE (`mm4`) | **258 / 258 PASS** | `6.821e-13` (`tranche_BBB.analytic_convexity`, rel `5.835e-15`) | **37 / 37 PASS** | `0.7905` (`parity_mc_Equity.pv_mean`) |
| Rust (`b2`) vs. R 4.6.2 (`m5`) | — | Skipped in `results.json` (`r_m5 = null`, `r_rc = -1` rsync failure) | — | — |

**Cross-architecture Rust determinism (`benchmarks/results.json`):**
- ARM64 macOS hosts (`rust_m4` 10T, `rust_mm4` 10T, `rust_ms5` 18T): **bit-for-bit identical** (`0.0` diff across all JSON estimate fields regardless of thread count).
- x86_64 Linux (`rust_b2`) vs. ARM64 macOS (`rust_m4`): deterministic waterfall max diff `5.684e-14` (`tranches[2].z_spread_bps`), analytic & MC RAROC max diff `0.0`, and MC waterfall max diff `7.451e-09` (`tranches[1].oas_price_residual`; `oas_bps` max diff `5.684e-14`).

### Run Local CI Gate

This repository contains zero `.github/workflows/` files. All verification runs locally via [`scripts/verify.sh`](scripts/verify.sh):

```bash
bash scripts/verify.sh
```

The gate checks: (1) zero files under `.github/workflows/`, (2) `cargo fmt --all -- --check`, (3) `cargo clippy --workspace --all-targets -- -D warnings`, and (4) `cargo test --workspace --release`. To re-run the Python vs. Rust parity comparator locally (295 deterministic checks including `parity_bench` + 37 MC checks):

```bash
python3 benchmarks/compare_parity.py
```

See [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) for the Stage 7 adversarial numerical, econometric, and benchmark-fairness audit, [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md) for full real-data agency analyses, and [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md) for the Monte Carlo size/power study (`examples/phd_replication.rs`).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. single-core scaling:** Multi-core Rust outperforms StataNow 19.5 SE on `mm4` by **`47.51×`** (`110.34 ms` vs `5,242.00 ms`) and vectorized NumPy/SciPy by **`8.15×`** (`m4`: `69.80 ms` vs `569.06 ms`) to **`11.60×`** (`b2`: `77.19 ms` vs `895.60 ms`). Even on a single thread on `b2`, Rust (`531.23 ms`) beats vectorized NumPy (`895.60 ms`) by **`1.69×`** while executing full per-path Neumaier conservation checks and AR(1) state updates; adding `std::thread::scope` adds another **`6.88×`** on `b2` (`16T`) and **`10.11×`** on `ms5` (`18T`, `27.63 ms`) with zero lock contention and without materializing full $N \times T \times M$ cash-flow tensors in RAM.
- **Missing `m5` / R 4.6.2 measurement in current run:** `benchmarks/results.json` (`2026-12-29T17:43:20Z`) recorded `r_rc = -1` (`r_m5 = null`, `rust_m5 = null`) due to a transient `rsync` staging error pushing to `m5`, so R 4.6.2 timings and parity are not claimed for this snapshot.
- **Cross-architecture `libm` rounding:** Bit-for-bit reproducibility holds across thread counts on the same ISA/`libm` (`10T == 18T` on ARM64 macOS). Between x86_64 glibc `libm` and Apple ARM64 `libm`, transcendental functions (`exp`, `ln`, `expm1`) differ by ~1 ULP (`5.68e-14` deterministic Z-spread, `7.45e-09` OAS price residual).
- **Flat-yield YTW tie-breaking:** For floating-rate tranches priced exactly at par (`1.00`) under a constant index rate (`AAA`, `AA`, `A`, `BBB` in `parity.csv`), theoretical BEY is flat across candidate call dates (`|diff| <= 3.33e-16`). Solvers can select different tied `worst_month` indices while agreeing on `ytw_bey` to machine precision. Non-par tranches (e.g., premium `Senior` at `1.04`, `BB`, `Equity`) identify the exact worst call month uniquely.
- **Independent PRNG streams across languages:** Rust (`Xoshiro256++`), NumPy (`PCG64`), R (`Mersenne-Twister`), and Stata (`kiss32`/`mt64`) do not share a cross-language uniform stream; Monte Carlo outputs are therefore validated statistically via z-scores against combined MC standard errors rather than bitwise equality.
- **Domain boundaries:** The Basel II/III IRB maturity-adjustment denominator $1 - 1.5\,b(\text{PD})$ crosses zero at $\text{PD} \approx 2.927 \times 10^{-6}$ (guarded explicitly with `LoanpriceError::NumericalInstability`; well below the Basel `3e-4` PD floor). CIR short-rate simulation uses full-truncation Euler when the Feller condition $2\kappa\theta < \sigma^2$ is violated.
- **License:** MIT ([`LICENSE`](LICENSE)).

---

## Repository Layout

```text
loanprice-rs/
├── Cargo.toml                  # Workspace (opt-level 3, fat LTO, codegen-units = 1)
├── crates/
│   ├── loanprice-core/         # Zero-dependency core library (std only, #![forbid(unsafe_code)])
│   │   └── src/                # error, rng, linalg, io, collateral, waterfall, curve, analytics, stochastic, raroc
│   └── loanprice-cli/          # Zero-dependency CLI depending solely on loanprice-core
├── examples/
│   ├── phd_replication.rs      # Monte Carlo size/power study & policy counterfactuals
│   └── real_data_analysis.py   # Empirical replication across Z.1, UST CMT, and FDIC Call Reports
├── wrappers/
│   ├── python/loanprice_py.py  # Zero-extra-crate Python + NumPy wrapper with doctests & example
│   ├── r/loanprice.R           # R wrapper (`data.table::fwrite` + base-R JSON parser -> tidy data.frame/list)
│   └── stata/loanprice.ado     # Stata `.ado` command (temp CSV + `shell` + Mata JSON -> `e()`/`r()` scalars)
├── benchmarks/                 # Python, R 4.6.2, StataNow 19.5 SE oracles, compare_parity.py, results.json
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical specification & citations
│   ├── DATA_PROVENANCE.md      # Agency sources, row counts & coverage for $REAL_DATA_DIR
│   ├── EMPIRICAL_RESULTS.md    # Real-data empirical findings (Z.1, UST CMT, FDIC)
│   ├── PHD_GUIDE.md            # PhD econometrics & banking research replication guide
│   └── AUDIT_REPORT.md         # Stage 7 adversarial audit & fairness verification
└── scripts/verify.sh           # Local CI gate (no .github/workflows/)
```
