# Mathematical Specification: `loanprice-rs`

**Risk-Adjusted Loan Pricing (RAROC), Effective Interest Rate (EIR), Fixed-Income Analytics, and Multi-Tranche CLO/RMBS Waterfall Engine in Pure Base Rust**

---

## 1. Notation, Conventions, and Numerical Precision Standards

All computations execute in IEEE-754 double precision (`f64`, machine epsilon $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.220446 \times 10^{-16}$). No external crates are used anywhere in `loanprice-core` or `loanprice-cli`.

| Symbol | Domain / Dimension | Definition |
| :--- | :--- | :--- |
| $T \in \mathbb{N}$ | Scalar (default $360$) | Scheduled collateral maturity horizon in months ($\Delta t = 1/12$ yr) |
| $L \in \mathbb{Z}_{\ge 0}$ | Scalar | Default recovery lag in months |
| $T_{\text{end}}$ | Scalar | Final waterfall period ($T + L$ under `CollectPostMaturity`, else $T$) |
| $M \in \mathbb{N}$ | Scalar (e.g., $6$) | Number of tranches: rated classes $j \in \{0, \dots, M-2\}$ plus equity $j = M-1$ |
| $N \in \mathbb{N}$ | Scalar (default $10{,}000$) | Number of Monte Carlo simulation paths |
| $B_t$ | $\mathbb{R}_{\ge 0}$ | Performing collateral balance at end of month $t$ ($B_0 > 0$) |
| $\mathbf{C}_j$ | $\mathbb{R}^{T_{\text{end}}}$ | Total monthly cash-flow vector paid to tranche $j$ |
| $\Sigma, \mathbf{L}$ | $\mathbb{R}^{3 \times 3}$ | Correlation matrix and lower-triangular Cholesky factor ($\Sigma = \mathbf{L}\mathbf{L}^\top$) |
| $\Phi(\cdot), \phi(\cdot)$ | $\mathbb{R} \to (0,1), \mathbb{R}_{>0}$ | Standard normal CDF and PDF; $\Phi^{-1}(\cdot)$ its inverse |

### 1.1 Numerical Stability Requirements
1. **Compensated Summation (Neumaier 1974 / Kahan 1965):** All cash-flow conservation totals across $T \le 480$ periods and Monte Carlo expectations across $N = 10{,}000$ paths use Neumaier compensated summation:
   $$t = s + x_i, \qquad c \leftarrow c + \begin{cases} (s - t) + x_i, & |s| \ge |x_i|, \\ (x_i - t) + s, & |s| < |x_i|, \end{cases} \qquad s \leftarrow t,$$
   returning $s + c$. This eliminates catastrophic drift and enforces period-by-period and lifetime cash-flow conservation $|\text{Sources} - \text{Uses}| < 10^{-10}$ on $500\text{M}$ notionals.
2. **Online Moments & Parallel Reduction (Welford 1962 / Chan–Golub–LeVeque 1979):** Sample mean $\bar{x}$, unbiased sample variance $s^2 = \frac{1}{N-1}\sum_{i=1}^N (x_i - \bar{x})^2$ (exact Bessel degrees-of-freedom correction $N - 1$), and Monte Carlo standard error $\text{SE} = s / \sqrt{N}$ are accumulated via Welford's one-pass recursion per worker thread and combined across threads using Chan's exact parallel merge identity:
   $$\delta = \bar{x}_B - \bar{x}_A, \quad n_{AB} = n_A + n_B, \quad \bar{x}_{AB} = \bar{x}_A + \delta \frac{n_B}{n_{AB}}, \quad M_{2,AB} = M_{2,A} + M_{2,B} + \delta^2 \frac{n_A n_B}{n_{AB}}.$$
3. **Log-Sum-Exp Stability:** For any vector $\mathbf{v} \in \mathbb{R}^K$, letting $m = \max_k v_k$:
   $$\operatorname{LSE}(\mathbf{v}) = m + \ln\!\left(\sum_{k=1}^{K} \exp(v_k - m)\right),$$
   preventing overflow and underflow in log-likelihoods, soft-max weights, and discount-factor aggregations.
4. **Small-Rate Compounding Stability:** Monthly rate conversions and annualized yields use `f64::ln_1p` and `f64::exp_m1` (`expm1`) rather than naive $(1+x)^k - 1$ to preserve full 53-bit significand precision for small rates ($< 10^{-4}$).
5. **High-Precision Normal CDF & Inverse CDF:**
   - $\Phi(x) = \frac{1}{2}\operatorname{erfc}(-x / \sqrt{2})$ computes $\operatorname{erfc}(z)$ for $z \ge 0$ using a strictly positive-term power series $\operatorname{erf}(z) = \frac{2}{\sqrt{\pi}} e^{-z^2} z \sum_{n=0}^{\infty} \frac{(2z^2)^n}{(2n+1)!!}$ on $[0, 1.2]$ (zero subtractive cancellation) and Laplace's continued fraction $\operatorname{erfc}(z) = \frac{e^{-z^2}}{\sqrt{\pi}} \cfrac{1}{z + \cfrac{1/2}{z + \cfrac{1}{z + \cfrac{3/2}{z + \dots}}}}$ via modified Lentz evaluation for $z > 1.2$, achieving relative accuracy $< 2 \times 10^{-15}$ across the entire real line and $< 10^{-15}$ across extreme tails ($x = \pm 8$ and Basel IRB $\alpha = 0.999$).
   - $\Phi^{-1}(p)$ for $p \in (0, 1)$ exploits exact tail symmetry $q = \min(p, 1-p) \le 0.5$, initializes $z_0 = -\Phi^{-1}(q)$ via Abramowitz & Stegun (1964) Eq. 26.2.23 (max error $4.5 \times 10^{-4}$), and executes cubically convergent Halley refinement on $g(z) = \frac{1}{2}\operatorname{erfc}(z/\sqrt{2}) - q = 0$:
     $$u_k = \frac{g(z_k)}{-\phi(z_k)}, \qquad z_{k+1} = z_k - \frac{u_k}{1 + \frac{1}{2} z_k u_k},$$
     reaching full IEEE-754 accuracy ($|\Phi(x) - p| < 10^{-15}$) within 2–3 iterations.
6. **Linear Algebra:**
   - Dense Cholesky factorization $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ ($n \times n$) validates symmetry ($|A_{ij} - A_{ji}| \le 10^{-12}(1 + \max(|A_{ij}|, |A_{ji}|))$) and strict positive definiteness ($L_{ii}^2 > 10^{-15} \max_k |A_{kk}|$), returning `LoanpriceError::NotPositiveDefinite` otherwise. Complexity: $\mathcal{O}(n^3/3)$.
   - Dense LU factorization with partial pivoting ($\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$) selects maximal column pivot $|U_{rk}|$ at step $k$, rejects singular matrices with $|U_{kk}| \le 10^{-14} \|\mathbf{A}\|_\infty$, and solves $\mathbf{A}\mathbf{x} = \mathbf{b}$ via forward/back substitution in $\mathcal{O}(2n^3/3)$.

---

## 2. Collateral Pool Cash-Flow Engine: Prepayment, Default & Lagged Recovery

Following Fabozzi & Kothari (2008, Ch. 2–5), consider a collateral pool of initial par balance $B_0 > 0$, original term $T_{\text{orig}}$, remaining maturity $T = \text{WAM} \in \mathbb{N}$, initial seasoning age $a_0 = \text{WALA} \in \mathbb{Z}_{\ge 0}$, gross annualized coupon $\text{WAC}_t$ (fixed or floating $r^{\text{idx}}_t + s_{\text{pool}}$ subject to floor/cap), annual servicing fee rate $f_s \ge 0$, and annual trustee/administrative fee rate $f_a \ge 0$.

### 2.1 Monthly Prepayment Models (CPR $\leftrightarrow$ SMM)

Annualized Conditional Prepayment Rate $\text{CPR}_t \in [0, 1)$ converts to Single Monthly Mortality $\text{SMM}_t$:
$$\text{SMM}_t = 1 - (1 - \text{CPR}_t)^{1/12} = -\operatorname{expm1}\!\left(\frac{\ln(1 - \text{CPR}_t)}{12}\right), \qquad \text{CPR}_t = -\operatorname{expm1}\!\left(12 \ln(1 - \text{SMM}_t)\right).$$

Four prepayment specifications are supported at seasoning age $a_t = a_0 + t$:
1. **Constant CPR:** $\text{CPR}_t = c_0 \in [0, 1)$.
2. **PSA Standard Benchmark:** For multiplier $m_{\text{PSA}} \ge 0$ (e.g., $1.0 = 100\%$ PSA, $1.5 = 150\%$ PSA), ramp length $R$ (standard $30$ months), and terminal rate $c_{\max}$ (standard $0.06$):
   $$\text{CPR}^{\text{PSA}}_t = \min\!\left(m_{\text{PSA}} \cdot c_{\max} \cdot \min\!\left(\frac{a_t}{R},\, 1\right),\, 1 - 10^{-12}\right).$$
3. **Deterministic Vector CPR:** Explicit monthly schedule $\{\text{CPR}_t\}_{t=1}^T$ (last entry held constant if $t$ exceeds vector length).
4. **Refinancing Incentive & Burnout S-Curve (Richard–Roll / Fabozzi):** For stochastic paths with prevailing mortgage/refinancing rate $r^{\text{refi}}_t$, incentive $I_t = \text{WAC}_t - r^{\text{refi}}_t$, midpoint $\mu$, slope $\gamma > 0$, and burnout exponent $\lambda_{\text{bo}} \ge 0$:
   $$b_t = \left(\frac{B_{t-1}}{B_0}\right)^{\lambda_{\text{bo}}}, \qquad \text{CPR}_t = \operatorname{clamp}\!\left(b_t \left[\text{CPR}_{\text{base}} + \frac{\text{CPR}_{\text{max}} - \text{CPR}_{\text{base}}}{1 + \exp(-\gamma(I_t - \mu))}\right],\; 0,\; 1 - 10^{-12}\right).$$

### 2.2 Monthly Default Models (CDR $\leftrightarrow$ MDR)

Annualized Constant Default Rate $\text{CDR}_t \in [0, 1)$ converts to Monthly Default Rate $\text{MDR}_t$:
$$\text{MDR}_t = 1 - (1 - \text{CDR}_t)^{1/12} = -\operatorname{expm1}\!\left(\frac{\ln(1 - \text{CDR}_t)}{12}\right), \qquad \text{CDR}_t = -\operatorname{expm1}\!\left(12 \ln(1 - \text{MDR}_t)\right).$$

Four default specifications are supported:
1. **Constant CDR:** $\text{CDR}_t = d_0 \in [0, 1)$.
2. **SDA (Standard Default Assumption):** For seasoning age $a_t = a_0 + t$ and multiplier $m_{\text{SDA}} \ge 0$ ($1.0 = 100\%$ SDA):
   $$\text{CDR}^{\text{100\% SDA}}(a) = \begin{cases}
     0.0002 \, a, & 1 \le a \le 30, \\
     0.0060, & 31 \le a \le 60, \\
     0.0060 - 0.000095\,(a - 60), & 61 \le a \le 120, \\
     0.0003, & a \ge 121,
   \end{cases}$$
   $$\text{CDR}^{\text{SDA}}_t = \min\!\left(m_{\text{SDA}} \cdot \text{CDR}^{\text{100\% SDA}}(a_t),\, 1 - 10^{-12}\right).$$
   Boundary continuity check: $\text{CDR}^{\text{100\% SDA}}(30) = 0.0060$, $\text{CDR}^{\text{100\% SDA}}(60) = 0.0060$, $\text{CDR}^{\text{100\% SDA}}(120) = 0.0060 - 60(0.000095) = 0.0003$.
3. **Deterministic Vector CDR:** Explicit monthly schedule $\{\text{CDR}_t\}_{t=1}^T$.
4. **Vasicek Dynamic Factor-Conditioned Default:** Driven by unconditional monthly default rate $p_0(t) = \text{MDR}^{\text{base}}_t$, asset correlation $\rho_c \in (0, 1)$, and systematic economic health factor $Y_t \sim \mathcal{N}(0, 1)$:
   $$\text{MDR}_t(Y_t) = \Phi\!\left(\frac{\Phi^{-1}(p_0(t)) - \sqrt{\rho_c}\, Y_t}{\sqrt{1 - \rho_c}}\right).$$
   Unconditional expectation identity: $\mathbb{E}_{Y_t}[\text{MDR}_t(Y_t)] = p_0(t)$ exactly.

### 2.3 Lag-Adjusted LGD Recovery Pipeline

Let $L \in \mathbb{Z}_{\ge 0}$ be the recovery lag in months and $\text{LGD}_t \in [0, 1]$ be the Loss Given Default associated with period-$t$ defaults:
- **Fixed LGD:** $\text{LGD}_t = \overline{\text{LGD}}$.
- **Frye–Jacobs (2012) Systematic Correlated LGD:** Given unconditional monthly default probability $p_0$, unconditional $\text{LGD}_0$, asset correlation $\rho_c$, and conditional $\text{MDR}_t(Y_t) > 0$:
  $$\text{EL}_0 = p_0 \cdot \text{LGD}_0, \qquad k = \frac{\Phi^{-1}(p_0) - \Phi^{-1}(\text{EL}_0)}{\sqrt{1 - \rho_c}} \ge 0,$$
  $$\text{LGD}_t(Y_t) = \frac{\Phi\!\left(\Phi^{-1}(\text{MDR}_t(Y_t)) - k\right)}{\text{MDR}_t(Y_t)} \in (0, 1].$$
  Because $k \ge 0$ and $\Phi$ is strictly increasing, $\text{LGD}_t(Y_t) \in (0, 1]$ holds unconditionally, and $\mathbb{E}[\text{MDR}_t(Y_t) \cdot \text{LGD}_t(Y_t)] = \text{EL}_0$ holds identically.

When collateral balance $D_t$ defaults in period $t$:
- Scheduled recovery cash inflow $R^{\text{in}}_{t+L} = D_t (1 - \text{LGD}_t)$ and realized liquidation loss $\Lambda_{t+L} = D_t \cdot \text{LGD}_t$ enter a FIFO recovery queue of depth $L$ and settle at period $t + L$.
- At period $t$, cash recovery received is $R_t = R^{\text{in}}_t$ (zero for $t \le L$).
- **Pipeline state** at end of period $t$:
  $$Q^{\text{par}}_t = \sum_{k = \max(1, t - L + 1)}^{\min(t, T)} D_k, \qquad Q^{\text{rec}}_t = \sum_{k = \max(1, t - L + 1)}^{\min(t, T)} D_k (1 - \text{LGD}_k).$$
- **Terminal Handling:**
  - `CollectPostMaturity`: Horizon extends to $T_{\text{end}} = T + L$; for $t \in \{T+1, \dots, T+L\}$, $B_t = D_t = P^{\text{sched}}_t = P^{\text{prep}}_t = I^{\text{gross}}_t = 0$, while queued recoveries $R_t$ and realized losses $\Lambda_t$ clear cleanly.
  - `SettleAtMaturity`: Horizon ends at $T_{\text{end}} = T$; any remaining pipeline expected recoveries $Q^{\text{rec}}_T$ are settled at $t = T$ (multiplied by a terminal settlement factor $\eta \in [0, 1]$, default $1.0$, with remainder recognized as realized loss).

### 2.4 Exact Period-by-Period Collateral Recursion

For each period $t = 1, \dots, T$ with beginning performing balance $B_{t-1}$ and remaining periods $n_t = T - t + 1$, monthly gross coupon $c_t = \text{WAC}_t / 12$:

1. **Defaults:**
   $$D_t = B_{t-1} \cdot \text{MDR}_t, \qquad B^{\text{surv}}_t = B_{t-1} - D_t.$$
2. **Gross Collateral Interest & Senior Fees:**
   $$I^{\text{gross}}_t = B^{\text{surv}}_t \cdot c_t, \qquad F^{\text{serv}}_t = B_{t-1} \cdot \frac{f_s}{12}, \qquad F^{\text{admin}}_t = B_{t-1} \cdot \frac{f_a}{12}.$$
   *(Note: servicing and trustee fees accrue on beginning performing balance $B_{t-1}$; gross interest accrues on non-defaulted surviving balance $B^{\text{surv}}_t$.)*
3. **Scheduled Principal:**
   $$P^{\text{sched}}_t = \begin{cases}
     0, & t \le T_{\text{IO}} \text{ or (Bullet and } t < T), \\
     B^{\text{surv}}_t, & t = T, \\
     B^{\text{surv}}_t \cdot \dfrac{c_t}{\operatorname{expm1}\!\left(n_t \ln(1 + c_t)\right)}, & \text{LevelPay},\; t > T_{\text{IO}},\; t < T,\; c_t > 0, \\
     \dfrac{B^{\text{surv}}_t}{n_t}, & \text{LevelPay},\; t > T_{\text{IO}},\; t < T,\; c_t = 0.
   \end{cases}$$
   *(The `expm1` denominator form is algebraically identical to $\text{PMT}_t - I^{\text{gross}}_t$ and eliminates floating-point cancellation when $n_t$ is large or $c_t$ is small.)*
4. **Voluntary Prepayment:**
   $$P^{\text{prep}}_t = \begin{cases}
     \left(B^{\text{surv}}_t - P^{\text{sched}}_t\right) \cdot \text{SMM}_t, & t < T, \\
     0, & t = T.
   \end{cases}$$
5. **Ending Performing Balance & Total Proceeds:**
   $$B_t = B^{\text{surv}}_t - P^{\text{sched}}_t - P^{\text{prep}}_t, \qquad A^{\text{prin}}_t = P^{\text{sched}}_t + P^{\text{prep}}_t + R_t.$$
6. **Exact Lifetime Balance Conservation Invariant:**
   $$B_0 = B_{T_{\text{end}}} + Q^{\text{par}}_{T_{\text{end}}} + \sum_{t=1}^{T_{\text{end}}} \left(P^{\text{sched}}_t + P^{\text{prep}}_t + R_t + \Lambda_t\right).$$
   Complexity: $\mathcal{O}(T_{\text{end}})$ per path.

---

## 3. Multi-Tranche CLO / RMBS Waterfall Engine

A securitization structure consists of $M$ tranches ordered by strict seniority $j = 0, 1, \dots, M-1$:
- Rated debt tranches $j \in \{0, \dots, M-2\}$ (canonical 5-debt + 1-equity $500\text{M}$ benchmark: AAA, AA, A, BBB, BB, plus Equity $j = 5$).
- Initial par balances $N_{j, 0} > 0$ satisfying $\sum_{j=0}^{M-1} N_{j,0} = B_0$ (or overcollateralized if $\sum_{j=0}^{M-2} N_{j,0} < B_0$, with equity holding the par residual $B_0 - \sum_{j=0}^{M-2} N_{j,0}$).
- Each rated tranche $j$ has:
  - Coupon specification: fixed $c_{j,t} = r_j / 12$, or floating $c_{j,t} = \operatorname{clamp}(r^{\text{idx}}_t + s_j,\, r^{\text{floor}}_j,\, r^{\text{cap}}_j) / 12$.
  - Deferrability flag (`deferrable: bool`): `false` for senior classes (e.g., AAA, AA); `true` for mezzanine PIK-able classes (e.g., A, BBB, BB).
  - Beginning principal balance $N_{j,t-1}$ and cumulative capitalized PIK balance $K_{j,t-1}$ ($K_{j,t-1} \equiv 0$ if non-deferrable). Carrying balance is $\tilde{N}_{j,t-1} = N_{j,t-1} + K_{j,t-1}$.

### 3.1 Coverage Tests: Overcollateralization (OC) & Interest Coverage (IC)

A set of coverage tests $\mathcal{T}$ is attached to rated classes $k \in \{0, \dots, M-2\}$. At period $t$, when evaluating a test for class $k$ inside the Interest Waterfall (after class $k$ interest has been processed, before class $k+1$ receives interest):

#### 3.1.1 Overcollateralization (OC) Ratio & Exact Algebraic Cure
Let $\tilde{N}^{\text{cur}}_{j, t}$ denote the current carrying balance of tranche $j$ (reflecting any diversion paydowns already executed at strictly more senior test gates $k' < k$ in the same period $t$), and let $h_{\text{def}} \in [0, 1]$ be the CLO defaulted-collateral credit weight on expected pipeline recoveries $Q^{\text{rec}}_t$ (default $h_{\text{def}} = 1.0$, i.e., Moody's/S&P recovery-value credit; $0.0$ for strict performing-only par):
$$\text{OC\_Num}_t = B_t + A^{\text{prin}}_t + h_{\text{def}} \cdot Q^{\text{rec}}_t, \qquad \text{OC\_Den}_{k, t} = \sum_{j=0}^{k} \tilde{N}^{\text{cur}}_{j, t}.$$
If $\text{OC\_Den}_{k, t} = 0$, the test trivially passes ($\text{OC}_{k, t} = +\infty$). Otherwise:
$$\text{OC}_{k, t} = \frac{\text{OC\_Num}_t}{\text{OC\_Den}_{k, t}}.$$
A breach occurs if $\text{OC}_{k, t} < \tau^{\text{OC}}_k$. Diverting interest proceeds $x \ge 0$ to redeem senior tranches $0, \dots, k$ sequentially reduces $\text{OC\_Den}_{k, t}$ to $\text{OC\_Den}_{k, t} - x$ while leaving $\text{OC\_Num}_t$ invariant. Solving the exact cure inequality:
$$\frac{\text{OC\_Num}_t}{\text{OC\_Den}_{k, t} - x} \ge \tau^{\text{OC}}_k \iff x \ge \text{OC\_Den}_{k, t} - \frac{\text{OC\_Num}_t}{\tau^{\text{OC}}_k}.$$
Hence the exact required OC cure diversion is:
$$x^{\text{OC,req}}_{k, t} = \max\!\left(0,\; \text{OC\_Den}_{k, t} - \frac{\text{OC\_Num}_t}{\tau^{\text{OC}}_k}\right),$$
and the actual diverted interest is $x^{\text{OC}}_{k, t} = \min\!\left(I^{\text{rem}}_t,\; x^{\text{OC,req}}_{k, t},\; \text{OC\_Den}_{k, t}\right)$, applied sequentially to pay down tranches $j = 0, 1, \dots, k$ (reducing $K^{\text{cur}}_{j,t}$ first, then $N^{\text{cur}}_{j,t}$).

#### 3.1.2 Interest Coverage (IC) Ratio & Exact Sequential Cure
Net interest available for debt service is $\text{IC\_Num}_t = \max(I^{\text{gross}}_t - F^{\text{serv}}_t - F^{\text{admin}}_t,\, 0)$, and cumulative current interest due on classes $0, \dots, k$ (recomputed on current carrying balances $\tilde{N}^{\text{cur}}_{j,t}$) is:
$$\text{IC\_Den}_{k, t} = \sum_{j=0}^{k} \tilde{N}^{\text{cur}}_{j, t} \cdot c_{j, t}.$$
If $\text{IC\_Den}_{k, t} = 0$, the test trivially passes. Otherwise $\text{IC}_{k, t} = \text{IC\_Num}_t / \text{IC\_Den}_{k, t}$, and a breach occurs if $\text{IC}_{k, t} < \tau^{\text{IC}}_k$.

The excess interest obligation to eliminate is:
$$\Delta I_{k, t} = \max\!\left(0,\; \text{IC\_Den}_{k, t} - \frac{\text{IC\_Num}_t}{\tau^{\text{IC}}_k}\right).$$
Because redeeming $x_j$ of tranche $j$ eliminates $c_{j, t} x_j$ of periodic interest burden, the exact piecewise-linear sequential cure across $j = 0, 1, \dots, k$ initializes $\Delta I^{\text{rem}} = \Delta I_{k, t}$ and for each $j$ with $c_{j, t} > 0$:
$$x_j^{\text{req}} = \min\!\left(\tilde{N}^{\text{cur}}_{j, t},\; \frac{\Delta I^{\text{rem}}}{c_{j, t}}\right), \qquad \Delta I^{\text{rem}} \leftarrow \Delta I^{\text{rem}} - c_{j, t}\, x_j^{\text{req}}.$$
Total required IC cure is $x^{\text{IC,req}}_{k, t} = \sum_{j=0}^k x_j^{\text{req}}$, and actual diverted interest is $x^{\text{IC}}_{k, t} = \min(I^{\text{rem}}_t,\, x^{\text{IC,req}}_{k, t})$, applied sequentially to $j = 0, \dots, k$.

When both OC and IC tests exist for class $k$, OC is evaluated and cured first, updating $\tilde{N}^{\text{cur}}_{j, t}$ and $I^{\text{rem}}_t$; IC is then evaluated on the post-OC balances and cured if still breached.

### 3.2 Complete Interest & Principal Waterfall Priority Order

At each period $t = 1, \dots, T_{\text{end}}$:

#### Phase A — Clean-Up Call / Optional Redemption Check
Before executing waterfalls, if a call is active at period $t$ (either explicit call exercise at $t = t_{\text{call}}$ or automatic clean-up call when $B_{t-1} / B_0 \le \phi_{\text{call}}$ and $t > 1$):
- Collateral is liquidated at par $B_{t-1}$ plus accrued interest $I^{\text{gross}}_t$ (and any settled recovery proceeds $R_t$ plus pipeline settlement $\eta Q^{\text{rec}}_t$), setting $A^{\text{prin}}_t \leftarrow B_{t-1} + R_t + \eta Q^{\text{rec}}_t$, $B_t = 0$, $D_t = P^{\text{prep}}_t = 0$, and terminating the deal after period $t$'s waterfall completes.

#### Phase B — Interest Waterfall (Pool $I^{\text{rem}}_t \leftarrow I^{\text{gross}}_t + \text{ReserveDraw}_t$)
1. **Senior Fees:** Pay trustee/admin fee $F^{\text{admin}}_t$ and servicing fee $F^{\text{serv}}_t$ sequentially from $I^{\text{rem}}_t$. Track any unpaid fee shortfall $U^{\text{fee}}_t$.
2. **Rated Classes ($j = 0, 1, \dots, M-2$ in strict seniority order):**
   a. **Current Interest:** $I^{\text{due}}_{j, t} = \tilde{N}_{j, t-1} \cdot c_{j, t}$. Pay $I^{\text{paid}}_{j, t} = \min(I^{\text{rem}}_t, I^{\text{due}}_{j, t})$; $I^{\text{rem}}_t \leftarrow I^{\text{rem}}_t - I^{\text{paid}}_{j, t}$.
      - If $I^{\text{short}}_{j, t} = I^{\text{due}}_{j, t} - I^{\text{paid}}_{j, t} > 0$:
        - If `deferrable == true`: defer and capitalize $\Delta K_{j, t} = I^{\text{short}}_{j, t}$ (added to $K^{\text{cur}}_{j, t}$).
        - If `deferrable == false`: record senior unpaid interest shortfall $U^{\text{int}}_{j, t} = I^{\text{short}}_{j, t}$ to be cured first in Phase C.
   b. **Prior PIK Cure (if class $j$ is deferrable and $K_{j, t-1} > 0$):** Pay $\min(I^{\text{rem}}_t, K_{j, t-1})$ toward prior capitalized PIK before subordinate classes receive interest (standard CLO priority).
   c. **Class $j$ Coverage Tests:** Evaluate OC and IC tests attached to class $j$; divert interest proceeds to redeem senior tranches $0, \dots, j$ sequentially per Section 3.1.
3. **Reserve Account Replenishment (if configured):** Top up reserve account toward target balance $R^*_t$ from $I^{\text{rem}}_t$.
4. **Turbo Amortization:** If `turbo.enabled` and $t \ge t_{\text{turbo}}$ (and, if `activate_on_oc_breach_only`, at least one OC/IC test breached in period $t$), allocate $I^{\text{turbo}}_t = \omega_{\text{turbo}} \cdot I^{\text{rem}}_t$ to redeem `target_tranche_indices` sequentially (reducing PIK then principal), returning any unused surplus after target tranches reach zero back to $I^{\text{rem}}_t$.
5. **Equity Residual Interest Distribution:** Pay all remaining $I^{\text{rem}}_t$ to Equity tranche $j = M - 1$.

#### Phase C — Principal Waterfall (Pool $P^{\text{rem}}_t \leftarrow A^{\text{prin}}_t$)
1. **Senior Shortfall Cure:** Cover unpaid senior fees $U^{\text{fee}}_t$ and unpaid non-deferrable senior interest shortfalls $U^{\text{int}}_{j, t}$ ($j = 0, \dots, M-2$) from $P^{\text{rem}}_t$.
2. **Sequential Rated Tranche Principal Paydown:** For $j = 0, 1, \dots, M-2$:
   - Pay down remaining PIK $K^{\text{cur}}_{j, t}$ first, then principal $N^{\text{cur}}_{j, t}$, up to $P^{\text{rem}}_t$:
     $$P^{\text{reg}}_{j, t} = \min\!\left(P^{\text{rem}}_t,\; \tilde{N}^{\text{cur}}_{j, t}\right), \qquad P^{\text{rem}}_t \leftarrow P^{\text{rem}}_t - P^{\text{reg}}_{j, t}.$$
3. **Equity Residual Principal Distribution:** Pay remaining $P^{\text{rem}}_t$ to Equity tranche $j = M - 1$.

#### Phase D — Cash-Flow Conservation Audit
In every period $t$, total sources must equal total uses to within $10^{-10}$:
$$I^{\text{gross}}_t + A^{\text{prin}}_t + \text{ReserveDraw}_t = F^{\text{paid}}_t + \text{ReserveDeposit}_t + \sum_{j=0}^{M-1} \left(I^{\text{paid,total}}_{j, t} + P^{\text{reg}}_{j, t} + P^{\text{div}}_{j, t} + P^{\text{turbo}}_{j, t}\right).$$
Complexity: $\mathcal{O}(T_{\text{end}} \cdot M)$ per path.

---

## 4. Zero-Curve Bootstrapping, Root-Finding & Fixed-Income Analytics

### 4.1 US Treasury CMT Par-to-Zero Curve Bootstrapping

Given ordered par yield quotes $\{(t_i, y_i)\}_{i=1}^{K}$ with $0 < t_1 < \dots < t_K$ (e.g., the 14 real US Treasury CMT tenors from `1M` to `30Y` in `ust_yield_curve_real.csv`), quoted as semi-annual bond-equivalent par rates:
- For maturities $t_i \le 0.5$ yr (zero-coupon bill region):
  $$D(t_i) = \left(1 + \frac{y_i}{2}\right)^{-2 t_i}, \qquad z(t_i) = -\frac{\ln D(t_i)}{t_i}.$$
- For maturities $t_i > 0.5$ yr with semi-annual coupon $c_i = y_i / 2$ paid on grid $u_m = 0.5 m$ ($m = 1, \dots, m_i$, where $u_{m_i} = t_i$):
  $$1 = \sum_{u_m \le t_{i-1}} c_i D(u_m) + \sum_{t_{i-1} < u_m < t_i} c_i D_{\text{interp}}(u_m;\, D_i) + (1 + c_i) D_i.$$
  Under **log-linear discount interpolation** between $t_{i-1}$ and $t_i$:
  $$D_{\text{interp}}(u;\, D_i) = D(t_{i-1})^{1 - w(u)} \, D_i^{w(u)}, \qquad w(u) = \frac{u - t_{i-1}}{t_i - t_{i-1}} \in (0, 1).$$
  When no coupon date lies strictly inside $(t_{i-1}, t_i)$, the closed-form bootstrap is:
  $$D_i = \frac{1 - c_i \sum_{u_m < t_i} D(u_m)}{1 + c_i}.$$
  When intermediate coupon dates exist (e.g., bootstrapping 5Y from 3Y, or 10Y from 7Y, or 30Y from 20Y), $g(D_i)$ is strictly increasing on $(0, 1]$ with $g(0) < 0$ and $g(1) > 0$; Brent–Newton solves $g(D_i) = 0$ to tolerance $10^{-14}$ in $\le 8$ iterations.
- **Monotone Cubic Hermite (Fritsch–Carlson 1980)** interpolation is also supported on zero rates $z(t)$ or log-discounts $\ln D(t)$ for smooth forward curves $f(0, t) = -\frac{d}{dt}\ln D(t)$ in Hull-White calibration.

### 4.2 Safeguarded Newton–Brent Root Finder

For solving smooth scalar equations $f(x) = 0$ on $[a, b]$ with $f(a) f(b) \le 0$:
1. **Brent–Dekker (1973):** Combines inverse quadratic interpolation, secant steps, and bisection using Brent's five step-acceptance conditions. Guaranteed convergence with $|x_{k+1} - x^*| \le \text{tol}_x$ or $|f(x)| \le \text{tol}_f$ (defaults $\text{tol}_x = 10^{-12}$, $\text{tol}_f = 10^{-14}$, `max_iter = 200`).
2. **Hybrid Newton–Brent:** Maintains bracket $[a, b]$ with $f(a) f(b) \le 0$. Computes candidate Newton iterate $x_{\text{N}} = x_k - f(x_k) / f'(x_k)$ whenever $|f'(x_k)| > 10^{-15}$. Accepts $x_{\text{N}}$ if it lies strictly inside $(a, b)$ and satisfies $|2 f(x_k)| < |\Delta x_{\text{prev}} \cdot f'(x_k)|$ (guaranteed contraction); otherwise falls back to a safeguarded Brent/bisection step. Achieves quadratic convergence in 4–7 iterations for IRR, Z-spread, OAS, and RAROC hurdle coupons while remaining immune to divergence.

### 4.3 Effective Interest Rate (EIR / IRR)

For initial cash outflow $P_0 > 0$ (for a loan under IFRS 9 / ASC 310-20: $P_0 = \text{Principal} \cdot (1 - \phi_{\text{orig}}) + C_{\text{tx}}$; for a securitization tranche: purchase price $P_0 = p_{\text{issue}} \cdot N_{j,0}$) and monthly cash inflows $\{CF_t\}_{t=1}^{T_{\text{end}}}$:
$$f(r_m) = -P_0 + \sum_{t=1}^{T_{\text{end}}} CF_t (1 + r_m)^{-t} = 0, \qquad f'(r_m) = -\sum_{t=1}^{T_{\text{end}}} t\, CF_t (1 + r_m)^{-t-1}.$$
Domain: $r_m \in (-1 + 10^{-9},\, +\infty)$. Negative IRRs (impaired junior tranches) are bracketed cleanly via geometric expansion toward $-1 + \epsilon$. Reported annualized equivalents:
$$y_{\text{nom}} = 12 r_m, \qquad y_{\text{BEY}} = 2 \operatorname{expm1}\!\left(6 \ln(1 + r_m)\right), \qquad y_{\text{EAR}} = \operatorname{expm1}\!\left(12 \ln(1 + r_m)\right).$$

### 4.4 Weighted Average Life (WAL), Duration, Convexity & DV01

- **Weighted Average Life (years):**
  $$\text{WAL}_j = \frac{\sum_{t=1}^{T_{\text{end}}} (t / 12) \cdot P^{\text{paid}}_{j, t}}{\sum_{t=1}^{T_{\text{end}}} P^{\text{paid}}_{j, t}},$$
  where $P^{\text{paid}}_{j, t} = P^{\text{reg}}_{j, t} + P^{\text{div}}_{j, t} + P^{\text{turbo}}_{j, t}$ is total principal cash returned to tranche $j$ in month $t$.
- **Macaulay Duration, Modified Duration, Analytic Convexity & DV01** (at periodic monthly yield $r_m$, nominal yield $y = 12 r_m$, price $P(r_m) = \sum_t CF_t (1+r_m)^{-t}$):
  $$D_{\text{Mac}} = \frac{1}{P} \sum_{t=1}^{T_{\text{end}}} \frac{t}{12} \frac{CF_t}{(1+r_m)^t}, \qquad D_{\text{Mod}} = \frac{D_{\text{Mac}}}{1 + r_m},$$
  $$C_{\text{analytic}} = \frac{1}{P (1 + r_m)^2} \sum_{t=1}^{T_{\text{end}}} \frac{t(t+1)}{144} \frac{CF_t}{(1+r_m)^t}, \qquad \text{DV01} = P \cdot D_{\text{Mod}} \cdot 10^{-4}.$$
- **Effective Duration & Effective Convexity** (with full cash-flow re-projection under parallel yield-curve shifts $\pm \Delta y$, default $\Delta y = 10\text{ bps} = 10^{-3}$):
  $$D_{\text{eff}} = \frac{P(-\Delta y) - P(+\Delta y)}{2 P_0 \Delta y}, \qquad C_{\text{eff}} = \frac{P(-\Delta y) - 2 P_0 + P(+\Delta y)}{P_0 (\Delta y)^2}.$$

### 4.5 Yield-to-Worst (YTW)

Given candidate call/termination dates $\mathcal{C} = \{t_{\text{opt}}, t_{\text{cleanup}}, T_{\text{end}}\}$ (including every permissible optional redemption month $t_c \ge t_{\text{non-call}}$ and scheduled maturity):
$$\text{YTW} = \min_{t_c \in \mathcal{C}} y_{\text{BEY}}(t_c), \qquad t^* = \arg\min_{t_c \in \mathcal{C}} y_{\text{BEY}}(t_c),$$
where $y_{\text{BEY}}(t_c)$ solves the exact IRR equation for the waterfall truncated with par collateral call execution at $t_c$.

### 4.6 Z-Spread and Option-Adjusted Spread (OAS)

- **Z-Spread ($s_Z$):** Given bootstrapped zero curve $z(t)$ (continuous compounding) and tranche market price $P_{\text{mkt}}$:
  $$P_{\text{mkt}} = \sum_{t=1}^{T_{\text{end}}} CF_t \cdot \exp\!\left(-\left(z(t/12) + s_Z\right)\frac{t}{12}\right),$$
  solved for $s_Z$ via safeguarded Newton–Brent using exact derivative $\frac{\partial P}{\partial s_Z} = -\sum_t (t/12) CF_t \exp(-(z(t/12)+s_Z)t/12) < 0$.
- **Option-Adjusted Spread ($s_{\text{OAS}}$):** Across $N = 10{,}000$ stochastic paths $p = 1, \dots, N$ with path-dependent short rates $r_{p, t}$, path discount factors $D_{p, t} = \exp(-\sum_{k=1}^t r_{p, k} \Delta t)$, and path-recomputed tranche cash flows $CF_{p, t}$:
  $$\overline{PV}(s) = \frac{1}{N} \sum_{p=1}^{N} \sum_{t=1}^{T_{\text{end}}} CF_{p, t} \, D_{p, t} \, e^{-s t \Delta t} = \sum_{t=1}^{T_{\text{end}}} \bar{w}_t \, e^{-s t \Delta t}, \qquad \bar{w}_t \equiv \frac{1}{N} \sum_{p=1}^{N} CF_{p, t} \, D_{p, t}.$$
  Because $CF_{p, t} D_{p, t}$ is invariant to $s$, accumulating the single vector $\bar{\mathbf{w}} \in \mathbb{R}^{T_{\text{end}}}$ via Neumaier summation during the parallel Monte Carlo pass reduces the OAS solve $\overline{PV}(s_{\text{OAS}}) = P_{\text{mkt}}$ to an exact, strictly convex 1D Newton–Brent root-find in $\mathcal{O}(T_{\text{end}})$ per iteration (zero approximation error!).

---

## 5. Multi-Factor Stochastic Simulation Engine ($N = 10{,}000$ Paths)

### 5.1 Correlated Innovations & Variance Reduction

Let $\Sigma \in \mathbb{R}^{3 \times 3}$ be the positive-definite correlation matrix of $(W^r, W^c, W^p)$ (short rate, systematic credit health, prepayment shock), factored via Cholesky $\Sigma = \mathbf{L}\mathbf{L}^\top$. For each path $p \in \{0, \dots, N-1\}$:
- **Deterministic Parallel Stream Splitting:** Each path pair $k = \lfloor p / 2 \rfloor$ is seeded deterministically via `SplitMix64(master_seed ^ (k * 0x9E37_79B9_7F4A_7C15))` into an independent `Xoshiro256PlusPlus` generator. Thus single-threaded and multi-threaded (`std::thread::scope`) runs produce **bit-for-bit identical** paths regardless of CPU core count!
- **Antithetic Variates:** When `antithetic = true`, path $2k$ draws standard normals $\mathbf{Z}_{k,t} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_3)$ and sets $\boldsymbol{\varepsilon}_{2k,t} = \mathbf{L}\mathbf{Z}_{k,t}$; path $2k+1$ uses $-\boldsymbol{\varepsilon}_{2k,t}$.
- **Credit Factor Persistence:** Systematic macro-credit factor follows stationary AR(1):
  $$Y_{p, t} = \phi_c Y_{p, t-1} + \sqrt{1 - \phi_c^2}\,\varepsilon^c_{p, t}, \qquad Y_{p, 0} \sim \mathcal{N}(0, 1), \qquad \phi_c \in [0, 1),$$
  preserving marginal distribution $Y_{p, t} \sim \mathcal{N}(0, 1)$ at every month $t$ so unconditional Vasicek default and Frye–Jacobs LGD expectations remain exact.

### 5.2 Short-Rate SDEs ($\Delta t = 1/12$)

1. **Vasicek (1977):** $dr_t = \kappa(\theta - r_t)\,dt + \sigma\,dW^r_t$. Exact transition:
   $$r_t = r_{t-1} e^{-\kappa \Delta t} + \theta(1 - e^{-\kappa \Delta t}) + \sigma \sqrt{\frac{1 - e^{-2\kappa \Delta t}}{2\kappa}} \, \varepsilon^r_t.$$
2. **Cox–Ingersoll–Ross (1985):** $dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW^r_t$. Full-truncation Euler (Lord–Koekkoek–Van Dijk 2010):
   $$\tilde{r}_t = \tilde{r}_{t-1} + \kappa(\theta - \tilde{r}_{t-1}^+)\Delta t + \sigma\sqrt{\tilde{r}_{t-1}^+ \Delta t}\,\varepsilon^r_t, \qquad r_t = \max(\tilde{r}_t, 0).$$
3. **Hull–White 1-Factor (1990) (Brigo–Mercurio G1++ Exact Shift):** $r_t = x_t + \alpha(t)$ where:
   $$x_t = x_{t-1} e^{-\kappa \Delta t} + \sigma \sqrt{\frac{1 - e^{-2\kappa \Delta t}}{2\kappa}} \, \varepsilon^r_t, \qquad x_0 = 0, \qquad \alpha(t) = f(0, t) + \frac{\sigma^2}{2\kappa^2}\left(1 - e^{-\kappa t}\right)^2,$$
   matching the initial empirical US Treasury zero curve $D(0, t)$ analytically.

### 5.3 Algorithmic Complexity
For $N$ paths, $T_{\text{end}}$ months, $M$ tranches, and $P$ CPU threads via `std::thread::scope`:
- Wall-clock time: $\mathcal{O}\!\left(\frac{N \cdot T_{\text{end}} \cdot M}{P}\right)$.
- Peak memory: $\mathcal{O}(P \cdot T_{\text{end}} \cdot M + N \cdot M)$ (streaming per-path cash flows into Welford/Kahan accumulators and per-tranche scalar arrays without storing $N \times T_{\text{end}} \times M$ full tables in RAM).

---

## 6. Risk-Adjusted Loan Pricing (RAROC), EVA & Hurdle Rate Solver

Following Saunders & Cornett (2020, Ch. 10–11) and Resti & Sironi (2007, Ch. 19–22):

### 6.1 Facility Cash-Flow & Exposure Structure
For a loan/credit facility with drawn principal $A_{\text{drawn}} > 0$, undrawn commitment $A_{\text{undrawn}} \ge 0$, credit conversion factor $\text{CCF} \in [0, 1]$, Exposure at Default $E = A_{\text{drawn}} + \text{CCF} \cdot A_{\text{undrawn}}$, contractual annual coupon $c$, annualized origination fee rate $f_{\text{orig}}$, commitment fee rate $f_{\text{comm}}$, matched-maturity FTP funding rate $r_f$, operating cost rate $o$ (plus fixed annual cost $O_{\text{fix}}$), return on allocated capital $r_k$, corporate tax rate $\tau \in [0, 1)$, and target hurdle ROE $r_h > 0$:

$$\text{Rev}(c) = c \cdot A_{\text{drawn}} + f_{\text{orig}} \cdot A_{\text{drawn}} + f_{\text{comm}} \cdot A_{\text{undrawn}},$$
$$\text{RANI}_{\text{pre}}(c) = \text{Rev}(c) + r_k \cdot \text{EC} - r_f \cdot A_{\text{drawn}} - (o \cdot E + O_{\text{fix}}) - \text{EL},$$
$$\text{RANI}_{\text{post}}(c) = (1 - \tau) \cdot \text{RANI}_{\text{pre}}(c),$$
$$\text{RAROC}_{\text{pre}}(c) = \frac{\text{RANI}_{\text{pre}}(c)}{\text{EC}}, \qquad \text{RAROC}_{\text{post}}(c) = \frac{\text{RANI}_{\text{post}}(c)}{\text{EC}},$$
$$\text{EVA}(c) = \text{RANI}_{\text{post}}(c) - r_h \cdot \text{EC} = \left(\text{RAROC}_{\text{post}}(c) - r_h\right) \cdot \text{EC}.$$

### 6.2 Economic Capital Models

#### 6.2.1 Analytic Basel II/III IRB ASRF (Vasicek 1991, 2002; BCBS CRE31)
Asset correlation $\rho(\text{PD})$ by regulatory exposure class:
- **Corporate:** $\rho(\text{PD}) = 0.12\, \psi_{50}(\text{PD}) + 0.24\,(1 - \psi_{50}(\text{PD}))$, where $\psi_\lambda(p) = \frac{1 - e^{-\lambda p}}{1 - e^{-\lambda}}$.
- **SME Corporate** (sales $S$ in millions, clamped to $[5, 50]$): $\rho_{\text{SME}}(\text{PD}, S) = \rho_{\text{corp}}(\text{PD}) - 0.04 \left(1 - \frac{\operatorname{clamp}(S, 5, 50) - 5}{45}\right)$.
- **Residential Mortgage:** $\rho = 0.15$.
- **Qualifying Revolving Retail:** $\rho = 0.04$.
- **Other Retail:** $\rho(\text{PD}) = 0.03\, \psi_{35}(\text{PD}) + 0.16\,(1 - \psi_{35}(\text{PD}))$.

Maturity adjustment (for Corporate / SME, effective maturity $M \in [1, 5]$; $\text{MA} = 1$ for retail/mortgage):
$$b(\text{PD}) = \left(0.11852 - 0.05478 \ln(\text{PD})\right)^2, \qquad \text{MA}(\text{PD}, M) = \frac{1 + (M - 2.5)\, b(\text{PD})}{1 - 1.5\, b(\text{PD})}.$$

Capital charge per unit EAD at confidence level $\alpha \in (0.5, 1)$ (default $\alpha = 0.999$):
$$K(\text{PD}, \text{LGD}, M, \alpha) = \left[\text{LGD} \cdot \Phi\!\left(\frac{\Phi^{-1}(\text{PD}) + \sqrt{\rho}\,\Phi^{-1}(\alpha)}{\sqrt{1 - \rho}}\right) - \text{PD} \cdot \text{LGD}\right] \cdot \text{MA}(\text{PD}, M),$$
$$\text{EL}_{\text{ASRF}} = E \cdot \text{PD} \cdot \text{LGD}, \qquad \text{EC}_{\text{ASRF}} = E \cdot K.$$

#### 6.2.2 Stochastic Monte Carlo Economic Capital ($N = 10{,}000$ Correlated Rate/Default Paths)
Along each path $p \in \{1, \dots, N\}$, simulate the correlated short rate $r_{p,t}$ (driving stochastic funding spread / discounting), systematic credit factor $Y_{p,t}$, conditional default hazard $\text{MDR}_{p,t}(Y_{p,t})$, and conditional recovery $\text{LGD}_{p,t}(Y_{p,t})$ across the loan's monthly schedule $t = 1, \dots, T_{\text{loan}}$.

Let $L_p \ge 0$ be the discounted present value of credit loss on path $p$, and sort $L_{(1)} \le L_{(2)} \le \dots \le L_{(N)}$:
- **Expected Loss:** $\widehat{\text{EL}} = \frac{1}{N} \sum_{p=1}^N L_p$ (with Bessel SE $s_L / \sqrt{N}$).
- **Value-at-Risk ($\widehat{\text{VaR}}_\alpha$):** Type-7 linear interpolation at index $h = \alpha (N - 1)$, $i = \lfloor h \rfloor$, $g = h - i$:
  $$\widehat{\text{VaR}}_\alpha = (1 - g) L_{(i+1)} + g L_{(i+2)}$$
  (using 1-based order-statistic notation).
- **Expected Shortfall / CVaR ($\widehat{\text{ES}}_\alpha$, Acerbi & Tasche 2002 exact finite-sample estimator):** Let $m = \lfloor \alpha N \rfloor$:
  $$\widehat{\text{ES}}_\alpha = \frac{1}{N(1 - \alpha)} \left[ (m + 1 - \alpha N)\, L_{(m+1)} + \sum_{i = m + 2}^{N} L_{(i)} \right].$$
- **Economic Capital:**
  $$\text{EC}_{\text{VaR}} = \max(\widehat{\text{VaR}}_\alpha - \widehat{\text{EL}},\, 0), \qquad \text{EC}_{\text{ES}} = \max(\widehat{\text{ES}}_\alpha - \widehat{\text{EL}},\, 0).$$

### 6.3 Break-Even Hurdle Coupon Solver

Find $c^*$ such that $\text{EVA}(c^*) = 0 \iff \text{RAROC}_{\text{post}}(c^*) = r_h$:
- **Analytic Closed Form (exact when $\text{EC}$ is independent of $c$):**
  $$c^* = r_f + \frac{(o \cdot E + O_{\text{fix}}) + \text{EL} - f_{\text{orig}} A_{\text{drawn}} - f_{\text{comm}} A_{\text{undrawn}} + \left(\frac{r_h}{1 - \tau} - r_k\right) \text{EC}}{A_{\text{drawn}}}.$$
- **Stochastic Multi-Period Hurdle Solver (10,000 paths with Common Random Numbers):**
  When contractual coupon $c$ alters the loan's amortization schedule, monthly interest cash flows, effective exposure at default, and discounted net income across the $N = 10{,}000$ paths, $\text{EVA}_{\text{MC}}(c)$ is evaluated with fixed Common Random Numbers (CRN) and solved via safeguarded Brent–Newton to $|\text{EVA}_{\text{MC}}(c^*)| < 10^{-10} \cdot A_{\text{drawn}}$ and $|c_{k+1} - c_k| < 10^{-12}$.

---

## 7. Edge Cases & Validation Invariants

Every public API validates inputs up front and returns `Err(LoanpriceError::...)` rather than panicking:
- `NaN`, `±∞`, negative notionals, rates outside valid bounds ($\text{CPR}, \text{CDR} \notin [0, 1)$, $\text{LGD} \notin [0, 1]$, $\text{PD} \notin (0, 1)$, $\rho \notin [0, 1)$, $\tau \notin [0, 1)$, $\alpha \notin (0.5, 1)$).
- Zero-maturity ($T = 0$) or zero-tranche structures ($M = 0$), non-monotonic yield curve tenors, or non-positive-definite correlation matrices $\Sigma$.
- Zero-coupon ($c_t = 0$) amortizing loans (graceful linear principal $B^{\text{surv}}_t / n_t$ fallback).
- Impaired junior/equity tranches with negative IRR ($r_m \in (-1, 0)$) or zero cash flows (returns `Err(LoanpriceError::BracketFailure)`).
- Division by zero in OC/IC denominators when senior tranches are fully paid off (ratio treated as $+\infty$, test passes).
- Non-integer Feller condition in CIR ($2\kappa\theta < \sigma^2$) handled safely via full-truncation Euler with warning/metadata flag.

---

## 8. Academic References

1. **Fabozzi, F. J., & Kothari, V. (2008).** *Introduction to Securitization.* John Wiley & Sons. (Primary authority for PSA/SMM, SDA/MDR, RMBS/CLO cash-flow waterfalls, OC/IC coverage triggers, WAL, BEY, and OAS.)
2. **Saunders, A., & Cornett, M. M. (2020).** *Financial Institutions Management: A Risk Management Approach* (10th ed.). McGraw-Hill Education. (Primary authority for RAROC loan pricing, risk-adjusted return measurement, funding costs, and bank capital allocation.)
3. **Resti, A., & Sironi, A. (2007).** *Risk Management and Shareholders' Value in Banking: From Risk Measurement Models to Capital Allocation Policies.* John Wiley & Sons. (Primary authority for Economic Capital, EVA, RAROC hurdle pricing, Basel II/III IRB ASRF, and credit VaR/ES.)
4. **Vasicek, O. A. (1977).** An equilibrium characterization of the term structure. *Journal of Financial Economics*, 5(2), 177–188.
5. **Vasicek, O. A. (2002).** The distribution of loan portfolio value. *Risk*, 15(12), 160–162.
6. **Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985).** A theory of the term structure of interest rates. *Econometrica*, 53(2), 385–407.
7. **Hull, J., & White, A. (1990).** Pricing interest-rate-derivative securities. *Review of Financial Studies*, 3(4), 573–592.
8. **Frye, J., & Jacobs, M. (2012).** Credit loss and systematic loss given default. *Journal of Credit Risk*, 8(1), 109–140.
9. **Acerbi, C., & Tasche, D. (2002).** On the coherence of expected shortfall. *Journal of Banking & Finance*, 26(7), 1487–1503.
10. **Basel Committee on Banking Supervision (BCBS).** *Calculation of RWA for Credit Risk (CRE31: Internal Ratings-Based Approach).* Bank for International Settlements.
11. **Brent, R. P. (1973).** *Algorithms for Minimization without Derivatives.* Prentice-Hall.
12. **Lord, R., Koekkoek, R., & Van Dijk, D. (2010).** A comparison of biased simulation schemes for stochastic volatility models. *Quantitative Finance*, 10(2), 177–194.
13. **Fritsch, F. N., & Carlson, R. E. (1980).** Monotone piecewise cubic interpolation. *SIAM Journal on Numerical Analysis*, 17(2), 238–246.
14. **Abramowitz, M., & Stegun, I. A. (1964).** *Handbook of Mathematical Functions* (Eq. 26.2.23 & Section 7.1). National Bureau of Standards; **Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007).** *Numerical Recipes* (3rd ed., modified Lentz continued fraction).
15. **Blackman, D., & Vigna, S. (2021).** Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4), 1–32.
16. **Welford, B. P. (1962).** Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420; **Neumaier, A. (1974).** Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. *ZAMM*, 54(1), 39–51.
