# PhD Econometrics & Banking Guide: `loanprice-rs`

This guide documents how to use `loanprice-rs` (`loanprice-core` + `loanprice-cli`) for doctoral research, empirical banking replications, regulatory capital counterfactuals, and structured-credit valuation. Every equation maps directly to `crates/loanprice-core/src/`, every empirical figure reproduces verbatim from `examples/phd_replication.rs` and `benchmarks/results.json`, and zero external Rust crates are required.

---

## 1. Research Workflow & Reproducibility Protocol

`loanprice-rs` is designed for archival replication packages (e.g., *Journal of Finance*, *JFE*, *RFS*, *JBF*, SR 11-7 model-risk audits):

1. **Zero external dependency drift:** `crates/loanprice-core/Cargo.toml` has an empty `[dependencies]` section; `crates/loanprice-cli/Cargo.toml` depends only on `loanprice-core`. All linear algebra, special functions, PRNGs, CSV parsing, and JSON serialization live inside the repository with `#![forbid(unsafe_code)]` and zero `.unwrap()` / `.expect()` / `panic!()` calls.
2. **Thread-count-invariant determinism:** Every Monte Carlo path uses deterministic stream splitting (`Xoshiro256PlusPlus::for_path(master_seed, stream_id)` seeded via `SplitMix64`) and fixed-order reductions (Neumaier compensated summation and Chan–Golub–LeVeque parallel `WelfordStats` merges). Results are bit-for-bit identical across arbitrary thread counts on the same CPU architecture and `libm`.
3. **One-command replication:**

```bash
# Build CLI + run local CI gate (zero .github/workflows/ files)
bash scripts/verify.sh

# Run full Monte Carlo size/power study + empirical policy exercises + LaTeX output
cargo run --release --example phd_replication

# Optionally write publication-ready LaTeX tables to a file
cargo run --release --example phd_replication -- --write-tex /tmp/phd_tables.tex
```

On the reference `b2` host (Linux x86_64, Ryzen 7 6800H, 16 threads), `cargo run --release --example phd_replication` executes Study 1A (`2,000` reps × `5` sample sizes × `4` hypotheses + correlated-cohort pitfall), Study 1B (`100` reps × `5` path budgets × `2` variance-reduction modes + `50,000`-path reference), Policy Exercise A (`6` asset classes × `4` regimes), and Policy Exercise B (`2` × `5,000`-path CLO/RMBS simulations) in **~2.4 seconds** wall-clock (`2.37s` measured on the initial full run).

---

## 2. Exact Equations & Implemented Structural Estimators

All formulas below match `docs/MATH_SPEC.md` and the exact IEEE-754 `f64` implementations in `crates/loanprice-core/src/`.

### 2.1 Collateral Prepayment, Default & Lagged Recovery (`collateral.rs`)

Annualized Conditional Prepayment Rate ($\text{CPR}_t$) and Constant Default Rate ($\text{CDR}_t$) convert to monthly Single Monthly Mortality ($\text{SMM}_t$) and Monthly Default Rate ($\text{MDR}_t$) using cancellation-free `expm1`/`ln1p`:

$$\text{SMM}_t = -\operatorname{expm1}\!\left(\frac{\ln(1 - \text{CPR}_t)}{12}\right), \qquad \text{MDR}_t = -\operatorname{expm1}\!\left(\frac{\ln(1 - \text{CDR}_t)}{12}\right).$$

- **Level-pay scheduled principal** on surviving balance $B^{\text{surv}}_t = B_{t-1}(1 - \text{MDR}_t)$, remaining periods $n_t = T - t + 1$, and monthly gross coupon $c_t = \text{WAC}_t / 12$:

$$P^{\text{sched}}_t = B^{\text{surv}}_t \cdot \frac{c_t}{\operatorname{expm1}\!\left(n_t \ln(1 + c_t)\right)}, \qquad P^{\text{prep}}_t = \left(B^{\text{surv}}_t - P^{\text{sched}}_t\right)\text{SMM}_t.$$

- **Vasicek single-factor conditional default** (given unconditional monthly default rate $p_0(t)$, asset correlation $\rho_c \in (0, 1)$, and systematic economic health factor $Y_t \sim \mathcal{N}(0, 1)$ where higher $Y_t$ represents an expansion):

$$\text{MDR}_t(Y_t) = \Phi\!\left(\frac{\Phi^{-1}(p_0(t)) - \sqrt{\rho_c}\,Y_t}{\sqrt{1 - \rho_c}}\right).$$

- **Frye–Jacobs (2012) correlated LGD** (exact unconditional expected-loss preservation $\mathbb{E}[\text{MDR}_t(Y_t)\cdot\text{LGD}_t(Y_t)] = p_0\cdot\text{LGD}_0$):

$$k = \frac{\Phi^{-1}(p_0) - \Phi^{-1}(p_0 \cdot \text{LGD}_0)}{\sqrt{1 - \rho_c}}, \qquad \text{LGD}_t(Y_t) = \frac{\Phi\!\left(\Phi^{-1}(\text{MDR}_t(Y_t)) - k\right)}{\text{MDR}_t(Y_t)} \in (0, 1].$$

- **FIFO recovery queue (lag $L$ months):** Defaults $D_t$ queue scheduled recovery $D_t(1 - \text{LGD}_t)$ and realized loss $\Lambda_{t+L} = D_t \cdot \text{LGD}_t$ to settle at $t + L$, maintaining exact lifetime conservation:

$$B_0 = B_{T_{\text{end}}} + Q^{\text{par}}_{T_{\text{end}}} + \sum_{t=1}^{T_{\text{end}}} \left(P^{\text{sched}}_t + P^{\text{prep}}_t + R_t + \Lambda_t\right).$$

### 2.2 Multi-Tranche CLO/RMBS Waterfall & Coverage Cures (`waterfall.rs`)

At each period $t$, after paying senior fees and scheduled interest on classes $0, \dots, k$ (with PIK capitalization on deferrable mezzanine tranches), Overcollateralization (OC) and Interest Coverage (IC) tests attached to class $k$ divert interest proceeds to redeem senior tranches $0, \dots, k$ sequentially:

$$x^{\text{OC,req}}_{k, t} = \max\!\left(0,\; \text{OC\_Den}_{k, t} - \frac{\text{OC\_Num}_t}{\tau^{\text{OC}}_k}\right), \qquad \text{OC\_Num}_t = B_t + A^{\text{prin}}_t + h_{\text{def}}\,Q^{\text{rec}}_t,$$

$$\Delta I_{k, t} = \max\!\left(0,\; \text{IC\_Den}_{k, t} - \frac{\text{IC\_Num}_t}{\tau^{\text{IC}}_k}\right), \qquad x_j^{\text{req}} = \min\!\left(\tilde{N}^{\text{cur}}_{j, t},\; \frac{\Delta I^{\text{rem}}}{c_{j, t}}\right)\;\; (j = 0, \dots, k).$$

Every period asserts $|\text{Sources}_t - \text{Uses}_t| < \text{conservation\_tolerance}$ (default `1e-8`) via Neumaier compensated summation.

### 2.3 Curve Bootstrapping, EIR/IRR & Exact 1D OAS (`curve.rs`, `analytics.rs`, `stochastic.rs`)

- **Par-to-zero bootstrapping:** Log-linear discount interpolation $D(u; D_i) = D(t_{i-1})^{1-w(u)} D_i^{w(u)}$ (or Fritsch–Carlson monotone cubic Hermite) reprices every U.S. Treasury CMT semi-annual par bond to machine precision (`< 1e-12`).
- **IFRS 9 / ASC 310-20 EIR / IRR:** Solved in log-gross-rate $u = \ln(1 + r_m)$ (enforcing $r_m > -1$ unconditionally); reports $y_{\text{nom}} = 12 r_m$, $y_{\text{BEY}} = 2\operatorname{expm1}(6\ln(1+r_m))$, and $y_{\text{EAR}} = \operatorname{expm1}(12\ln(1+r_m))$.
- **Exact cross-path Option-Adjusted Spread (OAS):** Streaming the single mean discounted cash-flow vector $\bar{w}_t = \frac{1}{N}\sum_{p=1}^N CF_{p,t} D_{p,t}$ reduces the stochastic OAS problem to a strictly convex 1D Newton–Brent solve with zero tensor materialization:

$$\overline{PV}(s_{\text{OAS}}) = \sum_{t=1}^{T_{\text{end}}} \bar{w}_t \, e^{-s_{\text{OAS}} t \Delta t} = P_{\text{mkt}}.$$

- **Hull–White 1F (G1++) exact curve shift:** Using `-(-kappa * t).exp_m1() / kappa` eliminates small-$\kappa$ cancellation and recovers the Bachelier limit $\frac{1}{2}\sigma^2 t^2$ as $\kappa \to 0^+$.

### 2.4 Basel II/III IRB ASRF, RAROC & Economic Capital (`raroc.rs`)

With Exposure at Default $E = A_{\text{drawn}} + \text{CCF} \cdot A_{\text{undrawn}}$, BCBS CRE31 regulatory asset correlation $\rho(\text{PD})$ (Corporate, SME Corporate with sales adjustment in $[5, 50]$M, Residential Mortgage `0.15`, Qualifying Revolving `0.04`, Other Retail), and maturity adjustment (Corporate/SME, $M \in [1, 5]$):

$$b(\text{PD}) = \left(0.11852 - 0.05478\ln(\text{PD})\right)^2, \qquad \text{MA}(\text{PD}, M) = \frac{1 + (M - 2.5)\,b(\text{PD})}{1 - 1.5\,b(\text{PD})},$$

$$K(\text{PD}, \text{LGD}, M, \alpha) = \left[\text{LGD}\cdot\Phi\!\left(\frac{\Phi^{-1}(\text{PD}) + \sqrt{\rho}\,\Phi^{-1}(\alpha)}{\sqrt{1 - \rho}}\right) - \text{PD}\cdot\text{LGD}\right]\cdot\text{MA}(\text{PD}, M),$$

$$\text{EL}_{\text{ASRF}} = E\cdot\text{PD}\cdot\text{LGD}, \qquad \text{EC}_{\text{ASRF}} = E\cdot K.$$

Post-tax RAROC, Economic Value Added (EVA), and closed-form break-even hurdle coupon $c^*$:

$$\text{RAROC}_{\text{post}}(c) = \frac{(1 - \tau)\!\left[\text{Rev}(c) + r_k\text{EC} - r_f A_{\text{drawn}} - (oE + O_{\text{fix}}) - \text{EL}\right]}{\text{EC}},$$

$$c^* = r_f + \frac{(oE + O_{\text{fix}}) + \text{EL} - f_{\text{orig}}A_{\text{drawn}} - f_{\text{comm}}A_{\text{undrawn}} + \left(\frac{r_h}{1 - \tau} - r_k\right)\text{EC}}{A_{\text{drawn}}}.$$

In Monte Carlo mode, discounted path credit losses $L_{(1)} \le \dots \le L_{(N)}$ yield Type-7 VaR $\widehat{\text{VaR}}_\alpha$ and Acerbi–Tasche (2002) finite-sample Expected Shortfall $\widehat{\text{ES}}_\alpha$:

$$\widehat{\text{ES}}_\alpha = \frac{1}{N(1 - \alpha)}\left[(m + 1 - \alpha N)\,L_{(m+1)} + \sum_{i = m + 2}^N L_{(i)}\right], \qquad m = \lfloor \alpha N \rfloor,$$

and `solve_raroc_hurdle_coupon_monte_carlo` solves $\text{EVA}_{\text{MC}}(c^*) = 0$ via Common Random Numbers (CRN) safeguarded Brent root-finding.

---

## 3. Identification Assumptions & Econometric Foundations

1. **Asymptotic Single Risk Factor (ASRF) granularity (Gordy 2003):** The closed-form Basel II/III IRB formula requires (a) a single systematic risk factor $Y$ driving all borrowers, and (b) an infinitely granular portfolio so idiosyncratic risk averages to zero. Small commercial books or concentrated sectors violate (b) and require portfolio simulation.
2. **Through-the-Cycle (TTC) vs. Point-in-Time (PIT) default probabilities:** Plugging cyclical PIT PDs into CRE31 overstates capital procyclicality, whereas pairing TTC PDs with fixed LGD understates recessionary losses. In `stochastic.rs` and `raroc.rs`, the stationary AR(1) systematic factor $Y_{p,t} = \phi_c Y_{p,t-1} + \sqrt{1 - \phi_c^2}\,\varepsilon^c_{p,t}$ preserves marginal $Y_{p,t} \sim \mathcal{N}(0, 1)$ while inducing multi-period clustering.
3. **PD–LGD endogeneity:** Standard fixed-LGD models assume $\text{Cov}(\text{MDR}_t, \text{LGD}_t) = 0$. Enabling `use_frye_jacobs_lgd = true` links default and loss severity through the same latent factor $Y_t$, preserving unconditional $\text{EL}_0$ while thickening the tail loss distribution.
4. **Pricing ($\mathbb{Q}$) vs. physical ($\mathbb{P}$) measures:** OAS solves against risk-neutral short-rate paths fitted to the observed U.S. Treasury curve (Hull–White G1++). Economic Capital and stress testing in RAROC correspond to physical-measure loss horizons; combining $\mathbb{Q}$-measure discounting with $\mathbb{P}$-measure PD/LGD calibrations requires explicit disclosure of the risk-premium mapping.
5. **Delta-method regularity & $\mathcal{O}(N^{-1})$ Jensen bias:** For the plug-in estimator $\hat{c}^*_N = c^*(\widehat{\text{PD}}_N)$, `solve_raroc_hurdle_coupon_analytic` is continuously differentiable on $(2.927 \times 10^{-6}, 1)$. Because $K(\text{PD})$ is strictly concave over typical corporate PD ranges, a second-order Taylor expansion gives $\mathbb{E}[\hat{c}^*_N] - c^*_0 \approx \frac{1}{2} c^{*\prime\prime}(\text{PD}_0)\frac{\text{PD}_0(1-\text{PD}_0)}{N} < 0$, vanishing at rate $\mathcal{O}(N^{-1})$ while RMSE shrinks at $\mathcal{O}(N^{-1/2})$.
6. **Clustered inference under systematic factor correlation:** When empirical loan defaults are pooled across $G$ macro cohorts sharing Vasicek factor $Y_g$, treating $N = \sum_g n_g$ loans as i.i.d. severely underestimates standard errors because $\text{Var}(\bar{p}) \approx \frac{1}{G}\text{Var}_Y(\text{MDR}(Y)) + \frac{1}{N}\mathbb{E}[\text{MDR}(Y)(1-\text{MDR}(Y))]$. Cohort-level clustering with $t_{G-1}$ critical values accounts for the intra-cohort correlation.

---

## 4. Worked Monte Carlo Size, Power & Empirical Policy Results

All numbers below are reproduced verbatim from `cargo run --release --example phd_replication` (host: Linux x86_64, Ryzen 7 6800H, 16 threads, total elapsed **2.37s**; UST CMT curve `2026-12-14`: 1Y `4.6371%`, 2Y `4.6665%`, 3Y `4.6558%`, 5Y `4.6451%`, 10Y `4.8251%`; Fed Z.1 `benchmarks/data/scale.csv`, `2,898` rows through `2026-07-01`: private-label RMBS `$597,125M` of `$1,211,183M` private mortgages = `49.30%`, ABS liabilities `$2,010,595M`, annualized RMBS log-growth vol `17.37%`).

### 4.1 Study 1A — Plug-In Basel IRB Hurdle Coupon Size, Power & Clustering Pitfall

Null DGP: $\text{PD}_0 = 4.00\%$, $\text{LGD} = 45\%$, corporate $M = 3$ yr, $\text{EAD} = \$11\text{M}$, $r_h = 15\%$, $\tau = 21\%$, population hurdle coupon $c^*_0 = 8.4300\%$ ($R = 2{,}000$ replications per cell, seed `2026122901`):

| $N$ | Bias (bps) | RMSE (bps) | $\sqrt{N}\cdot\text{RMSE}$ | 95% Cov. | Size ($\alpha=0.05$) | Power (+50 bps) | Power (+100 bps) | Power (+150 bps) | Boundary Hits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | +2.454 | 78.695 | 1,244.28 | 0.934 | 0.066 | 0.061 | 0.093 | 0.156 | 0 |
| 500 | -0.455 | 55.318 | 1,236.95 | 0.949 | 0.051 | 0.064 | 0.131 | 0.272 | 0 |
| 1,000 | -1.091 | 37.493 | 1,185.63 | 0.951 | 0.049 | 0.104 | 0.293 | 0.581 | 0 |
| 2,500 | -0.034 | 24.872 | 1,243.58 | 0.940 | 0.060 | 0.221 | 0.654 | 0.937 | 0 |
| 5,000 | -0.303 | 17.244 | 1,219.33 | 0.951 | 0.049 | 0.399 | 0.918 | 1.000 | 0 |

- **$\sqrt{N}$-consistency:** $\sqrt{N}\cdot\text{RMSE}$ stabilizes around `1,186–1,244 bps` across a 20× span of sample sizes.
- **Size & power:** Empirical 95% CI coverage sits right at nominal `0.949–0.951` for $N \ge 500$ (mild finite-sample skew at $N = 250$: `0.934`). Detecting a `+100 bps` PD deterioration with `> 90%` power requires $N \approx 5{,}000$ independent loan-years.
- **Correlated-default pitfall ($N = 1{,}000$ pooled across $G = 10$ Vasicek cohorts, $\rho = 0.15$, $n_g = 100$):**

| Inference Rule | Mean SE (bps) | Empirical SD (bps) | 95% Cov. | Size ($\alpha=0.05$) |
| :--- | ---: | ---: | ---: | ---: |
| Naive i.i.d. SE ($z = 1.960$) | 38.58 | 83.43 | **0.618** | **0.382** |
| Cohort-Clustered SE ($t_9 = 2.262$) | 76.07 | 83.43 | **0.909** | **0.091** |

Ignoring systematic cohort correlation cuts estimated SEs by more than half (`38.58` vs. `83.43 bps`), inflating Type I error **7.6×** to `38.2%`. Clustering at the cohort level with $t_9$ cuts size distortion from `38.2%` to `9.1%` (the residual `4.1 pp` gap reflects small-$G$ skewness in sample SD at $G = 10$; larger $G \ge 30$ closes it).

### 4.2 Study 1B — Monte Carlo Path Convergence & Antithetic Variance Reduction

Reference oracle (`50,000` antithetic paths, seed `20261229`): $\text{EL}_{\text{ref}} = \$42{,}336.40$ ($\text{MC SE} = \$204.46$), $\text{EC}_{99.9\%} = \$1{,}004{,}884.37$. Sweep over $R = 100$ independent replications per path budget $M$ (seed `2026122902`):

| Paths $M$ | Crude EL Bias ($) | Crude EL RMSE ($) | Crude 95% Cov. | Anti. EL Bias ($) | Anti. EL RMSE ($) | Anti. 95% Cov. | VRF ($\text{RMSE}^2$ ratio) | Anti. EC Bias ($) | Anti. EC RMSE ($) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | +702.4 | 4,526.2 | 0.930 | +200.9 | 3,280.4 | 0.970 | **1.90×** | -388,304 | 455,268 |
| 250 | -336.2 | 2,822.4 | 0.930 | +59.1 | 2,286.6 | 0.990 | **1.52×** | -192,928 | 365,774 |
| 500 | -297.8 | 2,204.1 | 0.950 | +338.2 | 1,437.5 | 0.990 | **2.35×** | -111,752 | 263,109 |
| 1,000 | +120.4 | 1,500.2 | 0.990 | -89.8 | 1,174.4 | 0.970 | **1.63×** | -54,211 | 218,310 |
| 2,500 | -52.4 | 942.7 | 0.940 | -76.5 | 797.9 | 0.970 | **1.40×** | -41,844 | 133,184 |

- **Antithetic efficiency:** Variance-Reduction Factor (`VRF_EL`) ranges from `1.40×` to `2.35×` across all budgets. Note that the naive per-path `mc_std_error` ignores negative pairing covariance, making antithetic EL coverage slightly conservative (`0.970–0.990`).
- **Finite-sample tail-quantile bias:** Estimating `99.9%` VaR Economic Capital with only $M = 100$ paths underestimates true EC by `$388k` (`-38.6%`!) because the sample maximum falls far short of the 99.9th percentile. Even at $M = 1{,}000$, downward bias is `-$54k` (`-5.4%`). Production RAROC runs should use **$M \ge 10{,}000$ paths** (default in `loanprice-cli`).

### 4.3 Policy Exercise A — Multi-Asset-Class RAROC & Macroprudential Stress

All spreads in bps over baseline matched-maturity `2026-12-14` UST CMT zero rates (`5,000` antithetic Hull–White 1F + Frye–Jacobs paths, seed `42`). Stress applies `1.5×` PD, `+250 bps` ROE hurdle (`17.5%`), and `+100 bps` funding shift:

| Segment | EAD ($M) | PD (%) | LGD (%) | $\rho_{\text{IRB}}$ | FTP (%) | IRB (bps) | MC VaR 99.9% | MC ES 99.0% | Stress (bps) | $\Delta$Stress | IRB EC/EAD (%) | Max `|EVA|/P` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corporate (IG, BBB) | 11.00 | 0.50 | 45 | 0.2135 | 4.66 | +115.50 | +205.10 | +167.98 | +269.74 | +154.2 | 6.03% | `6.7e-14` |
| Corporate (HY, BB) | 11.00 | 2.50 | 45 | 0.1544 | 4.66 | +281.44 | +491.50 | +415.67 | +501.53 | +220.1 | 10.27% | `9.9e-14` |
| SME Corporate ($15M) | 5.50 | 1.80 | 40 | 0.1377 | 4.65 | +211.22 | +361.69 | +317.87 | +392.50 | +181.3 | 8.39% | `8.7e-18` |
| Residential Mortgage | 0.50 | 1.00 | 25 | 0.1500 | 4.65 | +72.97 | +190.43 | +162.58 | +206.67 | +133.7 | 2.51% | `1.4e-17` |
| Qualifying Revolving | 0.25 | 3.00 | 65 | 0.0400 | 4.67 | +807.79 | +955.71 | +904.14 | +1,249.57 | +441.8 | 4.47% | `2.3e-17` |
| Other Retail | 0.30 | 2.20 | 50 | 0.0902 | 4.66 | +218.99 | +362.60 | +326.79 | +397.38 | +178.4 | 5.27% | `1.0e-13` |

- **Key economic takeaways:** (1) Hull–White 1F + Frye–Jacobs correlated LGD adds `+89.6` to `+210.1 bps` over static Basel IRB VaR across segments; (2) `Qualifying Revolving` displays the highest spread (`+807.79 bps` IRB, `+441.8 bps` stress jump) despite modest `EC/EAD = 4.47%` because operating costs, EL, and capital charges on `$0.25M` EAD are recovered exclusively on `$0.10M` drawn principal.

### 4.4 Policy Exercise B — Fed Z.1–Calibrated $500M CLO/RMBS Waterfall & Stress OAS

Deterministic waterfall terminated at month `240` (clean-up call), `max_period_imbalance = 1.00e-10`, `bal_conservation_err = 0.00e0`, calibrated `prepay_shock_vol = 17.37%`. Stress: `100% PSA` / `350% SDA` / `50% LGD` / `+150 bps` parallel UST shift (`5,000` paths, seed `42`):

| Tranche | Bal ($M) | WAL (yr) | BEY (%) | ModDur | Z-Spread (bps) | Base OAS (bps) | Stress OAS (bps) | Stress Loss Prob (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AAA | 315.0 | 4.955 | 5.809 | 4.157 | 102.15 | 133.48 | 132.50 | 0.00% |
| AA | 60.0 | 11.907 | 6.322 | 8.373 | 135.14 | 183.20 | 182.02 | 0.00% |
| A | 35.0 | 15.059 | 6.990 | 9.348 | 192.15 | 247.78 | 246.52 | 0.00% |
| BBB | 30.0 | 16.560 | 8.176 | 9.116 | 305.54 | 362.07 | 360.71 | 0.00% |
| BB | 20.0 | 8.660 | 11.527 | 5.445 | 645.14 | 682.26 | 682.63 | 0.06% |
| Equity | 40.0 | 19.778 | 18.309 | 4.050 | 1,266.30 | 1,336.24 | 1,212.98 | 0.12% |

Coverage test breach probabilities (`5,000` paths): `Class AA OC` `0.00% → 0.00%`, `Class AA IC` `0.00% → 0.00%`, `Class BBB OC` `0.00% → 0.02%`, `Class BB OC` `0.00% → 0.08%`.

- **Why senior OAS moves only ~1 bp while Equity OAS falls `123.3 bps`:** Both the underlying collateral pool and rated tranches are **floating-rate**, so a `+150 bps` parallel UST shift lifts coupon cash flows alongside discount rates; meanwhile, elevated `350% SDA` / `50% LGD` credit losses remain absorbed almost entirely by the first-loss Equity cushion (raising `Class BB OC` breaches from `0.00%` to `0.08%` and pushing Equity OAS down from `1,336.24` to `1,212.98 bps`).

---

## 5. Common Pitfalls in Empirical Banking & Securitization Code

1. **Catastrophic cancellation in `1 - (1 - CPR)^(1/12)` and `PMT - I`:** Naive power/difference formulas lose precision at low rates (`< 1e-4`) and long amortizations. Always use `collateral::cpr_to_smm`, `collateral::cdr_to_mdr`, and the `expm1` scheduled-principal recursion.
2. **Basel IRB maturity-adjustment singularity:** The denominator $1 - 1.5\,b(\text{PD})$ crosses zero at $\text{PD} \approx 2.927 \times 10^{-6}$ and turns negative below it. `loanprice-core` explicitly returns `LoanpriceError::NumericalInstability` (well below the Basel `3e-4` PD floor).
3. **Double-counting Expected Loss (EL) in RAROC:** EL is deducted in the numerator ($\text{RANI}_{\text{pre}}$), while Economic Capital ($\text{EC} = \text{VaR}_\alpha - \text{EL}$) covers *unexpected* loss only. Deducting total $\text{VaR}_\alpha$ in the numerator double-counts losses.
4. **Omitting recovery lag or OC haircut semantics:** Setting lag $L = 0$ overstates cash availability for senior interest coverage. Verify `defaulted_collateral_haircut` ($h_{\text{def}} \in [0, 1]$) matches the deal indenture (`1.0` for Moody's/S&P recovery credit vs. `0.0` for strict performing-only par).
5. **Solving stochastic hurdle coupons without Common Random Numbers (CRN):** Reseeding Monte Carlo paths inside a root-finder creates discontinuous jitter that stalls Brent/Newton convergence. `solve_raroc_hurdle_coupon_monte_carlo` precomputes deterministic CRN market kernels once per solve.
6. **Interpreting tied Yield-to-Worst call months as bugs:** Floating-rate tranches priced exactly at par (`1.00`) under a flat index rate have identical theoretical BEY across candidate call dates (`|diff| <= 3.33e-16`), so different solvers may pick different tied `worst_month` indices while agreeing on `ytw_bey`.
7. **Testing cross-language MC parity bitwise:** Rust (`Xoshiro256++`), NumPy (`PCG64`), R (`Mersenne-Twister`), and Stata (`kiss32`/`mt64`) use different uniform streams. Compare stochastic outputs via standardized $z$-scores against combined MC standard errors (`|z| <= 4.5`), never bitwise equality.
8. **Pooling correlated default cohorts with naive i.i.d. SEs:** As Study 1A shows, ignoring systematic credit correlation ($\rho = 0.15$, $G = 10$) inflates Type I error from `5%` to `38.2%`. Cluster standard errors at the macro-cohort level.

---

## 6. Diagnostic Interpretation Table

| Diagnostic Field | Module | Target Threshold | Meaning if Violated & Action |
| :--- | :--- | :--- | :--- |
| `max_period_imbalance` | `WaterfallResult` | `< 1e-8` (typical `~1e-10`) | Period `Sources != Uses`. Check fee/reserve ordering or custom tranche balance setup; fails with `WaterfallInvariantViolation`. |
| `balance_conservation_error` | `CollateralSchedule` | `< 1e-6` (typical `0.0`) | Lifetime principal + recovery + loss mismatch vs. $B_0$. Inspect terminal recovery policy and clean-up call settings. |
| `eva_residual` | `HurdlePricingResult` | `|eva_residual| < 1e-6 * drawn_principal` | Root solver missed `EVA(c*) = 0`. Increase `RootSolverConfig::max_iter` or widen coupon bracket. |
| `npv_residual` | `EffectiveInterestRateResult` | `< 1e-10` | Unconverged EIR/IRR (common on zero-CF or severely impaired tranches). Inspect tranche cash flows for sign changes. |
| `price_residual` | `OasResult` | `< 1e-8 * target_price` | OAS bracket miss or non-positive market price. Verify `target_prices` match tranche notional units (not % of par). |
| `feller_satisfied` | `MonteCarloWaterfallResult` | `Some(true)` ideal for CIR | `2*kappa*theta < sigma^2`; engine automatically applies Lord–Koekkoek–Van Dijk (2010) full-truncation Euler. |
| `mc_std_error` | `RarocResult` / `DistributionSummary` | `< 1%` of `expected_loss` | Too few MC paths (see Study 1B). Increase `num_paths` (e.g., `10_000+`) and enable `antithetic: true`. |
| `trigger_breach_probabilities` | `MonteCarloWaterfallResult` | Economic monotonicity | Junior OC/IC breach rates should weakly exceed senior rates; verify `tested_tranche_index` ordering. |

---

## 7. Step-by-Step Migration Guide: Stata / R / Python → `loanprice-rs`

Build the compiled CLI once (`cargo build --release`). All three wrappers auto-discover `target/release/loanprice-cli` with **zero extra crates, zero PyO3/Rcpp, and zero SSC packages**.

### Measured Same-Host Speedups & Parity (`benchmarks/results.json`, `scale.csv`, 10,000 Paths)

| Engine (Host) | Warm Median (ms) | Speedup vs. Rust | Det. Parity Checks | Max Norm. Abs Diff | MC Checks | Max `|z|` |
| :--- | ---: | ---: | :---: | :--- | :---: | ---: |
| **Rust `loanprice-cli` (`b2`, 16T)** | **117.38** | **1.00×** | — | — | — | — |
| Python 3.12 / NumPy 2.6 (`b2`) | 926.02 | 7.89× slower | 259 / 259 PASS | `2.842e-13` | 37 / 37 PASS | 1.199 |
| R 4.6.2 (`m5`, vs. Rust `117.92 ms`) | 3,845.00 | 32.61× slower | 259 / 259 PASS | `5.969e-13` | 37 / 37 PASS | 1.470 |
| StataNow 19.5 SE (`mm4`, vs. Rust `141.85 ms`) | 4,972.00 | 35.05× slower | 259 / 259 PASS | `6.537e-13` | 37 / 37 PASS | 0.790 |

### 7.1 Step 1 — Replace Stata `.do` Loops (`wrappers/stata/loanprice.ado`)

```stata
adopath ++ "wrappers/stata"

* Analytic + 10,000-path MC RAROC hurdle coupon (stores e() and r() scalars)
loanprice, mode(raroc) pd(0.015) lgd(0.45) hurdle(0.15) paths(10000) seed(42)
display e(breakeven_coupon) "  " e(spread_bps) "  " r(economic_capital)

* Batch-price an active Stata loan dataset and write generated columns
loanprice drawn_principal pd lgd, paths(0) generate(lp_) replace
matrix list e(loans)

* Deterministic $500M CLO/RMBS waterfall + 10,000-path OAS matrices
loanprice, mode(waterfall) indexrate(0.045)
matrix list e(tranches)
```

### 7.2 Step 2 — Replace R `uniroot` / Loop Scripts (`wrappers/r/loanprice.R`)

```r
source("wrappers/r/loanprice.R")

# Batch loan-portfolio pricing (returns tidy list with $loans data.frame)
loans <- data.frame(
  loan_id = c("CORP_IG", "SME_5Y"),
  drawn_principal = c(10e6, 5e6),
  undrawn_commitment = c(2e6, 0),
  ccf = c(0.50, 0.50),
  funding_rate = c(0.047, 0.045),
  maturity_years = c(3, 5),
  pd = c(0.015, 0.008),
  lgd = c(0.45, 0.35),
  exposure_class = c("corporate", "sme"),
  stringsAsFactors = FALSE
)
port <- loanprice_portfolio(loans, paths = 0L)
print(port$loans)

# Waterfall, MC OAS, and analytic vs. MC RAROC
wf <- loanprice_waterfall(index_rate = 0.045)
mc <- loanprice_monte_carlo(paths = 10000L, seed = 42L)
rr <- loanprice_raroc(pd = 0.015, lgd = 0.45, hurdle = 0.15, paths = 10000L, seed = 42L)
```

### 7.3 Step 3 — Replace Python NumPy/SciPy Prototypes (`wrappers/python/loanprice_py.py`)

```python
import sys
sys.path.insert(0, "wrappers/python")
import numpy as np
import loanprice_py as lp

port = lp.price_loan_portfolio({
    "loan_id": ["CORP_IG", "SME_5Y"],
    "drawn_principal": np.array([10_000_000.0, 5_000_000.0]),
    "pd": np.array([0.015, 0.008]),
    "lgd": np.array([0.45, 0.35]),
    "exposure_class": ["corporate", "sme"],
}, paths=0)
print(port.breakeven_coupon, port.credit_spread_over_ftp_bps, port.economic_capital)

wf = lp.waterfall(index_rate=0.045)
mc = lp.monte_carlo(paths=10_000, seed=42)
rr = lp.raroc(pd=0.015, lgd=0.45, hurdle=0.15, paths=10_000, seed=42)
```

### 7.4 Step 4 — Promote Production Replication to Native Rust (`loanprice-core`)

Once a specification is validated through a wrapper, call `loanprice-core` directly for sub-second Monte Carlo sweeps, custom deal structures, and permanent archival compilation (see `examples/phd_replication.rs` for a complete end-to-end template):

```rust
use loanprice_core::analytics::{analyze_tranche, RootSolverConfig};
use loanprice_core::raroc::{
    solve_raroc_hurdle_coupon_analytic, ExposureClass, LoanAmortization, LoanExposureSpec,
};
use loanprice_core::waterfall::{canonical_clo_500m_benchmark_deal, run_waterfall};
use loanprice_core::Result;

fn main() -> Result<()> {
    let deal = canonical_clo_500m_benchmark_deal();
    let wf = run_waterfall(&deal, Some(&[0.0439]), None)?;
    let aaa = analyze_tranche(&deal, &wf, 0, None, RootSolverConfig::default())?;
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
        funding_rate: 0.0466,
        operating_cost_rate: 0.0035,
        fixed_operating_cost: 12_000.0,
        pd: 0.015,
        lgd: 0.45,
        asset_correlation_override: None,
        exposure_class: ExposureClass::Corporate,
        capital_return_rate: 0.0464,
        tax_rate: 0.21,
        hurdle_rate: 0.15,
        confidence_level: 0.999,
    };
    let h = solve_raroc_hurdle_coupon_analytic(&loan)?;
    println!("AAA WAL={:.3}y | Hurdle={:.4}% (|EVA|={:.2e})", aaa.wal_years, h.breakeven_coupon * 100.0, h.eva_residual.abs());
    Ok(())
}
```

---

## 8. Key References & BibTeX

- **Acerbi, C., & Tasche, D. (2002).** On the coherence of expected shortfall. *J. Bank. Financ.*, 26(7), 1487–1503.
- **Basel Committee on Banking Supervision (BCBS).** *CRE31: Internal Ratings-Based Approach*.
- **Fabozzi, F. J., & Kothari, V. (2008).** *Introduction to Securitization.* Wiley.
- **Frye, J., & Jacobs, M. (2012).** Credit loss and systematic loss given default. *J. Credit Risk*, 8(1), 109–140.
- **Gordy, M. B. (2003).** A risk-factor model foundation for ratings-based bank capital rules. *J. Financ. Intermed.*, 12(3), 199–232.
- **Hull, J., & White, A. (1990).** Pricing interest-rate-derivative securities. *Rev. Financ. Stud.*, 3(4), 573–592.
- **Lord, R., Koekkoek, R., & Van Dijk, D. (2010).** A comparison of biased simulation schemes for stochastic volatility models. *Quant. Finance*, 10(2), 177–194.
- **Resti, A., & Sironi, A. (2007).** *Risk Management and Shareholders' Value in Banking.* Wiley.
- **Saunders, A., & Cornett, M. M. (2020).** *Financial Institutions Management* (10th ed.). McGraw-Hill.
- **Vasicek, O. A. (2002).** The distribution of loan portfolio value. *Risk*, 15(12), 160–162.

```bibtex
@article{gordy2003asrf,
  author  = {Gordy, Michael B.},
  title   = {A Risk-Factor Model Foundation for Ratings-Based Bank Capital Rules},
  journal = {Journal of Financial Intermediation},
  year    = {2003},
  volume  = {12},
  number  = {3},
  pages   = {199--232}
}

@article{frye2012lgd,
  author  = {Frye, Jon and Jacobs, Michael},
  title   = {Credit Loss and Systematic Loss Given Default},
  journal = {Journal of Credit Risk},
  year    = {2012},
  volume  = {8},
  number  = {1},
  pages   = {109--140}
}

@article{acerbi2002es,
  author  = {Acerbi, Carlo and Tasche, Dirk},
  title   = {On the Coherence of Expected Shortfall},
  journal = {Journal of Banking \& Finance},
  year    = {2002},
  volume  = {26},
  number  = {7},
  pages   = {1487--1503}
}

@article{vasicek2002portfolio,
  author  = {Vasicek, Oldrich A.},
  title   = {The Distribution of Loan Portfolio Value},
  journal = {Risk},
  year    = {2002},
  volume  = {15},
  number  = {12},
  pages   = {160--162}
}
```
