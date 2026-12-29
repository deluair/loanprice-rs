# Stage 7 Adversarial Numerical, Econometric & Fairness Audit Report (`loanprice-rs`)

**Audit Date:** 2026-12-29  
**Scope:** Full line-by-line review of `docs/MATH_SPEC.md`, `docs/DATA_PROVENANCE.md`, `crates/loanprice-core/src/*.rs`, `crates/loanprice-cli/src/main.rs`, `crates/loanprice-core/Cargo.toml`, `crates/loanprice-cli/Cargo.toml`, `benchmarks/generate_data.py`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, `benchmarks/compare_parity.py`, and `scripts/verify.sh`.

---

## 1. Executive Verdict

- **Overall Status:** **PASS** after fixing **8 numerical, domain-safety, and benchmark-fairness defects** discovered during the audit and verifying all fixes with new regression tests and cross-language parity runs.
- **Zero-Dependency & Safety Gate:** **PASS**
  - `crates/loanprice-core/Cargo.toml`: empty `[dependencies]` (pure Rust `std` only), `#![forbid(unsafe_code)]`.
  - `crates/loanprice-cli/Cargo.toml`: depends strictly on `loanprice-core` (zero external crates), `#![forbid(unsafe_code)]`.
  - `grep` over `crates/loanprice-core/src/` and `crates/loanprice-cli/src/`: **0** occurrences of `.unwrap()`, `.expect()`, `panic!`, `todo!`, or `unimplemented!`.
  - `.github/workflows/`: **0** files (local verification via `scripts/verify.sh`).
- **Local Verification (`bash scripts/verify.sh`):** **PASS** — `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and **57/57** release tests (`6` CLI + `10` core verification + `41` integration & adversarial regression tests).
- **Cross-Language Parity (`benchmarks/compare_parity.py`):** **PASS**
  - **Rust vs. Python (NumPy/SciPy):** `295/295` deterministic checks pass within `1e-10` (max normalized abs diff `2.84e-13`, max relative diff `3.25e-15`); `37/37` Monte Carlo checks pass (max z-score `1.20 <= 4.5`).
  - **Rust vs. StataNow 19.5 SE:** `259/259` deterministic checks pass (max normalized abs diff `6.54e-13`); `37/37` Monte Carlo checks pass (max z-score `0.79 <= 4.5`).

---

## 2. Bugs Found and Fixed Directly in Code

| # | File & Routine | Defect Identified | Root Cause & Impact | Fix Applied & Regression Verification |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `crates/loanprice-core/src/linalg.rs` (`student_t_inv_cdf`) | Crash (`InvalidInput`) for ultra-deep tails $p \le 10^{-17}$; suboptimal heavy-tail initial bracket | Computed `normal_inv_cdf(1.0 - q)` where `1.0 - 1e-20 == 1.0` in IEEE-754 `f64`, failing domain check `p < 1.0`. Also omitted $+\frac{\nu+1}{2}\ln\nu$ in the asymptotic tail guess $x \approx (C / (\nu q))^{1/\nu}$. | Replaced with exact lower-tail symmetry `(-normal_inv_cdf(q)?).max(1.0)` and exact $\ln C = \text{ln\_norm} + \frac{\nu+1}{2}\ln\nu$. Verified at $p \in \{10^{-25}, 10^{-20}, 10^{-15}\}$ vs. SciPy `t.ppf` (`rel < 1e-11`). |
| 2 | `crates/loanprice-core/src/linalg.rs` (`regularized_incomplete_beta`, `student_t_cdf`, `student_t_inv_cdf`) | ~5 digits lost on large-$\nu$ Student-$t$ ($\nu = 10^6$: `rel = 8.78e-11`) | Two compounding cancellations: (a) `ln_gamma(a + 0.5) - ln_gamma(a)` subtracted two $6\times 10^6$ values; (b) passing `x = df / (df + t^2)` lost 6 digits in `1.0 - x`. | Added `ln_gamma_ratio_half(a)` using the odd-power Stirling series $\frac{1}{2}\ln a - \frac{1}{8a} + \frac{1}{192a^3} - \frac{1}{640a^5}$ for $a \ge 500$ (accurate $< 10^{-16}$) and `regularized_incomplete_beta_pair(x, 1-x, a, b)` taking exact $1-x = t^2/(df+t^2)$. Verified `student_t_inv_cdf(0.975, 1e6)` to `< 1e-11` rel error vs. SciPy. |
| 3 | `crates/loanprice-core/src/linalg.rs` (`bivariate_normal_cdf`) | Up to 9 digits of catastrophic cancellation for $\rho \le -0.925$ with deep negative-$\rho$ tails | Evaluated `normal_cdf(k_eff) - normal_cdf(h_eff)` when both $h_{\text{eff}}, k_{\text{eff}} > 0$ (subtracting two values near `1.0`, e.g., at $x = -6, y = 7, \rho = -0.95$). | Used exact tail symmetry `normal_cdf(-h_eff) - normal_cdf(-k_eff)` whenever `h_eff > 0.0`. Verified 10 high-correlation cases ($\rho \in \{\pm 0.95, \pm 0.99\}$) including `(-6, 7, -0.95)` and `(-6, 7, -0.99)` vs. SciPy `multivariate_normal.cdf` (`abs < 1e-15` or `rel < 1e-11`). |
| 4 | `crates/loanprice-core/src/linalg.rs` (`Matrix::matvec_into`, `dot_product_unrolled4`) | Silent `NaN`/`Inf` propagation in public vector kernels | Unlike `Matrix::from_row_major`, `lu_solve`, and `qr_solve_least_squares`, public `matvec_into` and `dot_product_unrolled4` did not reject non-finite vector entries. | Added explicit finiteness checks on public `matvec_into` and `dot_product_unrolled4` while keeping internal `dot_unrolled4_raw` unchecked for validated hot loops. |
| 5 | `crates/loanprice-core/src/raroc.rs` (`basel_maturity_adjustment`) | Division by zero and negative maturity adjustment for $\text{PD} \le 2.927 \times 10^{-6}$ | The Basel IRB denominator $1 - 1.5\,b(\text{PD})$ crosses zero at $\text{PD}_{\text{crit}} = \exp((0.11852 - \sqrt{2/3})/0.05478) \approx 2.927 \times 10^{-6}$, turning negative below it while validation only checked $\text{PD} \in (0, 1)$. | Guarded `denom <= 1e-12` and returned `Err(LoanpriceError::NumericalInstability)` with diagnostic message citing the valid domain ($\text{PD} > 2.93 \times 10^{-6}$; Basel floor `3e-4`). |
| 6 | `crates/loanprice-core/src/stochastic.rs` & `crates/loanprice-core/src/raroc.rs` (Hull–White G1++ shift) | Catastrophic cancellation in $(1 - e^{-\kappa t})/\kappa$ for small $\kappa$ | Evaluated `(sigma^2 / (2 * kappa^2)) * (1 - exp(-kappa * t))^2`, losing precision as $\kappa \to 0^+$. | Rewrote as `0.5 * sigma * sigma * (-(-kappa * t).exp_m1() / kappa)^2`, smoothly recovering the exact Bachelier limit $\frac{1}{2}\sigma^2 t^2$ down to $\kappa = 10^{-7}$. |
| 7 | `crates/loanprice-core/src/analytics.rs` (`compute_duration_convexity`) | Potential `Inf`/`NaN` return on extreme negative yields near `-1.0` | Checked `price.is_finite()` but did not guard `macaulay_duration`, `modified_duration`, `analytic_convexity`, and `dv01` against overflow when `1 + r_m -> 0+`. | Added finiteness guard returning `Err(LoanpriceError::NumericalInstability)` on overflow. |
| 8 | `crates/loanprice-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/compare_parity.py` | Double CSV read in Rust CLI; dead line in Python; ungated RAROC MC z-score in comparator | (a) `execute_estimation_pipeline` parsed `securitization_z1` CSV twice from disk; (b) `bench_python.py` had a dead duplicate `tranche_cf` init; (c) `compare_parity.py` computed `raroc_mc_scale["el_z_score"]` without gating `status` PASS/FAIL. | (a) Added `calibrate_from_securitization_table(&table)` for single-pass disk read matching Python/R/Stata; (b) removed dead line; (c) added RAROC MC expected-loss z-score checks to formal `mc_checks` PASS/FAIL gate for Python and external (Stata/R) crosschecks. |

---

## 3. Mathematical & Statistical Rigor Verification Summary

Every core derivation in `docs/MATH_SPEC.md` was verified line-by-line against the Rust implementation:

1. **Degrees-of-Freedom & Moments:** `WelfordStats` uses exact Bessel $N - 1$ denominator (`m2 / (count - 1)`) and Chan–Golub–LeVeque parallel merge; `calibrate_from_securitization_table`, Python (`ddof=1`), R (`stats::sd`), and Stata (`summarize`) all use $N - 1$ consistently.
2. **Collateral Recursion & Conservation:** `cpr_to_smm` / `cdr_to_mdr` use `-expm1(ln1p(-x)/12)`; level-pay scheduled principal uses `wac_m / expm1(rem_n * ln1p(wac_m))` avoiding `PMT - I` cancellation; FIFO lag recovery queue and `prev_pipe_rec` on clean-up call conserve lifetime collateral balance (`balance_conservation_error < 1e-7` on `$500M` notional).
3. **Waterfall OC/IC Triggers & Conservation:** Exact algebraic OC cure $x^{\text{OC}} = \max(0, \text{OC\_Den} - \text{OC\_Num}/\tau^{\text{OC}})$ and piecewise-linear sequential IC cure (including zero-coupon senior tranches ahead of paying mezzanine tranches) verified; period-by-period `|Sources - Uses|` checked via Neumaier compensated `sources.diff(uses)` (`max_period_imbalance < 1e-9`).
4. **Curve Bootstrapping & Root Finding:** Log-linear discount bootstrapping reprices every UST CMT par coupon bond to `< 1e-12`; IRR parameterizes in $u = \ln(1 + r_m)$ (preserving $r_m > -1$ unconditionally); OAS reduces exactly to 1D Newton–Brent over cross-path Neumaier-accumulated $\bar{w}_t = \frac{1}{N}\sum_p CF_{p,t} D_{p,t}$.
5. **RAROC Dimensional & Regulatory Consistency:** Basel II/III IRB asset correlations (`Corporate`, `SmeCorporate`, `ResidentialMortgage`, `QualifyingRevolving`, `OtherRetail`) and maturity adjustment match BCBS CRE31; Monte Carlo RAROC maintains consistent flow/stock units (annualized income/EL divided by mean annuity factor $\overline{AF}$ vs. balance-sheet stock `EC = VaR(PV Loss) - E[PV Loss]`), exact Type-7 quantile and Acerbi–Tasche (2002) finite-sample Expected Shortfall, and CRN Brent hurdle solving.
6. **Empirical Data Provenance:** Verified every row count, date bound, and latest series value in `docs/DATA_PROVENANCE.md` directly against `$REAL_DATA_DIR/securitization_real.csv` (2,898 rows, 10 Fed Z.1 series, `1945-10-01` to `2026-07-01`) and `$REAL_DATA_DIR/ust_yield_curve_real.csv` (15,000 rows, 14 CMT tenors, `2022-06-10` to `2026-12-14`).

---

## 4. Benchmark Fairness Audit (Rust vs. Python vs. R vs. StataNow)

| Dimension | Rust (`loanprice-cli`) | Python (`bench_python.py`) | R (`bench_r.R`) | StataNow (`bench_stata.do`) | Fair? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Parity Dataset | `benchmarks/data/parity.csv` (430 rows) | Exact same file | Exact same file | Exact same file | Yes |
| Scale Dataset | `benchmarks/data/scale.csv` (2,898 rows) | Exact same file | Exact same file | Exact same file | Yes |
| Parity / Scale MC Paths | `1,000` / `10,000` (antithetic, seed `42`) | `1,000` / `10,000` (antithetic, seed `42`) | `1,000` / `10,000` (antithetic, seed `42`) | `1,000` / `10,000` (antithetic, seed `42`) | Yes |
| Warm Timing Runs | 1 cold + 3 warm (median) | 1 cold + 3 warm (median) | 1 cold + 3 warm (median) | 1 cold + 3 warm (median) | Yes |
| Root-Finder Tol (RAROC MC) | `tol_x = 1e-12` (`brent_root`) | `xtol = 1e-12` (`brentq`) | `tol = 1e-12` (`uniroot`) | `xtol = 1e-12` (`brent_solve`) | Yes |
| Per-Path Conservation Check | Yes (Neumaier on every path/period) | Deterministic only | Deterministic only | Deterministic only | Conservative toward Rust |
| Unused AR(1) Credit Update in SDA Deal | Computed on every path | Omitted (not used by SDA) | Omitted (not used by SDA) | Omitted (not used by SDA) | Conservative toward Rust |

Note: `Rscript` and `stata-se` are not installed on this audit host; `benchmarks/bench_r.R` and `benchmarks/bench_stata.do` were audited line-by-line for mathematical and tolerance equivalence, and the pre-existing `benchmarks/stata_results.json` artifact was cross-validated automatically by `compare_parity.py`.

---

## 5. Final Verified Benchmark & Parity Metrics

- **Deterministic Parity (Rust vs. Python):** `295/295 PASS`, `max_normalized_abs_diff = 2.842e-13` (worst field: `tranche_AA.analytic_convexity`, `rel_diff = 3.246e-15`). Three par-priced floating-rate tranches (`AA`, `A`, `BBB`) have constant theoretical BEY across all call dates (`|bey_diff| <= 3.33e-16`), logged transparently in `ytw_flat_yield_ties`; all non-tied tranches (`BB`, `Equity`, and premium `Senior` at 104) match exact worst call month.
- **Deterministic Parity (Rust vs. StataNow 19.5 SE):** `259/259 PASS`, `max_normalized_abs_diff = 6.537e-13`.
- **Monte Carlo Cross-Validation (independent PRNG streams):**
  - Rust vs. Python: `37/37 PASS`, `mc_max_z_score = 1.199` (CLO/RMBS PV/WAL/OAS + RAROC MC EL `z = 0.924`).
  - Rust vs. StataNow 19.5 SE: `37/37 PASS`, `mc_max_z_score = 0.790`.
- **Wall-Clock Performance (10,000-path full scale benchmark on `scale.csv`):**
  - **Rust (16 threads):** `117.34 ms` median (`131.67 ms` cold, `85,222 paths/s`)
  - **Rust (1 thread):** `975.02 ms` median (`10,256 paths/s`)
  - **Python (NumPy/SciPy vectorized):** `906.54 ms` median (`958.95 ms` cold, `11,031 paths/s`, peak RSS `396.2 MB`) — **Rust 16T speedup: `7.73x`** (parity `11.29x`: `13.30 ms` vs `150.07 ms`)
  - **StataNow 19.5 SE (artifact):** `5,152.0 ms` median — **Rust 16T speedup: `43.91x`** (`5.28x` at 1 thread)
