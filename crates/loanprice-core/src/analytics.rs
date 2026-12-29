//! Safeguarded Brent–Dekker & Newton–Brent root-finding, Effective Interest Rate (EIR/IRR),
//! Weighted Average Life (WAL), Macaulay/Modified/Effective Duration & Convexity,
//! Yield-to-Worst (YTW), and static Z-spread analytics (see `docs/MATH_SPEC.md`, Section 4).

use std::thread;

use crate::collateral::project_collateral_pool;
use crate::curve::ZeroCurve;
use crate::error::{LoanpriceError, Result};
use crate::linalg::NeumaierAccumulator;
use crate::waterfall::{DealSpec, WaterfallPrecomputed, WaterfallResult, WaterfallWorkspace};

/// Stopping tolerances and iteration budget for 1D scalar root-finding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootSolverConfig {
    /// Absolute/relative bracket tolerance `tol_x`.
    pub tol_x: f64,
    /// Residual function tolerance `|f(x)| <= tol_f`.
    pub tol_f: f64,
    /// Maximum solver iterations.
    pub max_iter: usize,
}

impl Default for RootSolverConfig {
    fn default() -> Self {
        Self {
            tol_x: 1e-12,
            tol_f: 1e-14,
            max_iter: 200,
        }
    }
}

impl RootSolverConfig {
    /// Validate solver tolerances and iteration limit.
    pub fn validate(&self) -> Result<()> {
        if !self.tol_x.is_finite() || self.tol_x <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "tol_x",
                "tol_x must be finite and strictly positive",
            ));
        }
        if !self.tol_f.is_finite() || self.tol_f <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "tol_f",
                "tol_f must be finite and strictly positive",
            ));
        }
        if self.max_iter == 0 {
            return Err(LoanpriceError::invalid_input(
                "max_iter",
                "max_iter must be positive",
            ));
        }
        Ok(())
    }
}

/// Converged solution metadata returned by [`brent_root`] and [`newton_brent_root`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootSolution {
    /// Converged root `x*`.
    pub root: f64,
    /// Residual `f(x*)` at convergence.
    pub residual: f64,
    /// Iterations executed.
    pub iterations: usize,
}

/// Effective Interest Rate (IFRS 9 / ASC 310-20) and Internal Rate of Return summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveInterestRateResult {
    /// Exact monthly periodic rate `r_m > -1`.
    pub periodic_rate: f64,
    /// Nominal annualized rate `12 * r_m`.
    pub nominal_annual_rate: f64,
    /// US MBS/ABS Bond-Equivalent Yield `2 * ((1 + r_m)^6 - 1)`.
    pub bond_equivalent_yield: f64,
    /// Effective Annual Rate `(1 + r_m)^12 - 1`.
    pub effective_annual_rate: f64,
    /// NPV residual `-P_0 + sum CF_t / (1 + r_m)^t` at convergence.
    pub npv_residual: f64,
    /// Root-finder iterations required.
    pub iterations: usize,
}

/// Interest-rate sensitivity metrics: Macaulay, Modified, and Effective Duration & Convexity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DurationConvexityResult {
    /// Macaulay duration in years.
    pub macaulay_duration: f64,
    /// Modified duration with respect to nominal monthly yield (`D_Mac / (1 + r_m)`).
    pub modified_duration: f64,
    /// Option-adjusted / cash-flow-reprojected effective duration (if computed).
    pub effective_duration: Option<f64>,
    /// Analytic convexity in `years^2`.
    pub analytic_convexity: f64,
    /// Option-adjusted effective convexity in `years^2` (if computed).
    pub effective_convexity: Option<f64>,
    /// Dollar value of a 1 bp parallel yield increase (`P * D_Mod * 1e-4`).
    pub dv01: f64,
}

/// Termination event realizing the minimum yield in a Yield-to-Worst sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorstScenario {
    /// Tranche runs to full scheduled maturity without call.
    Maturity,
    /// Tranche redeemed via optional call at the specified 1-based month.
    OptionalCall(u32),
    /// Tranche redeemed via clean-up call at the specified 1-based month.
    CleanupCall(u32),
}

/// Yield-to-Worst (YTW) evaluation across optional calls, clean-up call, and maturity.
#[derive(Debug, Clone, PartialEq)]
pub struct YieldToWorstResult {
    /// Minimum Bond-Equivalent Yield across all candidate termination dates.
    pub ytw_bey: f64,
    /// Effective Annual Rate corresponding to the worst scenario.
    pub ytw_ear: f64,
    /// 1-based termination month yielding the minimum yield.
    pub worst_month: u32,
    /// Classification of the worst-case termination event.
    pub worst_scenario: WorstScenario,
    /// Pair `(termination_month, bey)` for every evaluated candidate scenario.
    pub scenario_yields: Vec<(u32, f64)>,
}

/// Consolidated deterministic fixed-income analytics for a single securitization tranche.
#[derive(Debug, Clone, PartialEq)]
pub struct TrancheAnalytics {
    /// Tranche identifier.
    pub tranche_name: String,
    /// Principal-weighted average life in years.
    pub wal_years: f64,
    /// IRR / Effective Interest Rate at the tranche's issue/market price.
    pub irr: EffectiveInterestRateResult,
    /// Duration, convexity, and DV01 at the tranche's IRR.
    pub duration_convexity: DurationConvexityResult,
    /// Yield-to-Worst summary if call candidates were evaluated.
    pub ytw: Option<YieldToWorstResult>,
    /// Static zero-volatility spread over the risk-free curve in basis points (if curve provided).
    pub z_spread_bps: Option<f64>,
    /// Cumulative interest cash paid (including PIK repaid).
    pub total_interest: f64,
    /// Cumulative principal cash repaid (regular + diversion + turbo).
    pub total_principal: f64,
    /// Unpaid principal balance at deal termination (`N_{j, end}`).
    pub principal_loss: f64,
    /// Principal loss severity `principal_loss / initial_balance`.
    pub loss_severity: f64,
}

/// Brent–Dekker (1973) safeguarded derivative-free root finder on `[a, b]` with `f(a) * f(b) <= 0`.
pub fn brent_root<F>(mut f: F, a: f64, b: f64, config: RootSolverConfig) -> Result<RootSolution>
where
    F: FnMut(f64) -> f64,
{
    config.validate()?;
    if !a.is_finite() || !b.is_finite() || a >= b {
        return Err(LoanpriceError::invalid_input(
            "bracket",
            format!("require finite a < b, got [{a}, {b}]"),
        ));
    }

    let mut xa = a;
    let mut xb = b;
    let mut fa = f(xa);
    let mut fb = f(xb);
    if !fa.is_finite() || !fb.is_finite() {
        return Err(LoanpriceError::NumericalInstability {
            context: "brent_root",
            message: format!("non-finite endpoint values: f({a})={fa}, f({b})={fb}"),
        });
    }
    if fa.abs() <= config.tol_f {
        return Ok(RootSolution {
            root: xa,
            residual: fa,
            iterations: 0,
        });
    }
    if fb.abs() <= config.tol_f {
        return Ok(RootSolution {
            root: xb,
            residual: fb,
            iterations: 0,
        });
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(LoanpriceError::BracketFailure {
            solver: "brent_root",
            a,
            b,
            fa,
            fb,
        });
    }

    let mut xc = xb;
    let mut fc = fb;
    let mut d = xb - xa;
    let mut e = d;

    for iter in 1..=config.max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            xc = xa;
            fc = fa;
            d = xb - xa;
            e = d;
        }
        if fc.abs() < fb.abs() {
            xa = xb;
            xb = xc;
            xc = xa;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * xb.abs() + 0.5 * config.tol_x;
        let xm = 0.5 * (xc - xb);
        if xm.abs() <= tol1 || fb.abs() <= config.tol_f {
            return Ok(RootSolution {
                root: xb,
                residual: fb,
                iterations: iter,
            });
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if (xa - xc).abs() == 0.0 {
                // Secant step
                (2.0 * xm * s, 1.0 - s)
            } else {
                // Inverse quadratic interpolation
                let q_r = fa / fc;
                let r_r = fb / fc;
                let p_val = s * (2.0 * xm * q_r * (q_r - r_r) - (xb - xa) * (r_r - 1.0));
                let q_val = (q_r - 1.0) * (r_r - 1.0) * (s - 1.0);
                (p_val, q_val)
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        xa = xb;
        fa = fb;
        if d.abs() > tol1 {
            xb += d;
        } else {
            xb += tol1.copysign(xm);
        }
        fb = f(xb);
        if !fb.is_finite() {
            return Err(LoanpriceError::NumericalInstability {
                context: "brent_root",
                message: format!("non-finite function evaluation at x={xb}"),
            });
        }
    }

    Err(LoanpriceError::ConvergenceFailure {
        solver: "brent_root",
        iterations: config.max_iter,
        last_residual: fb.abs(),
    })
}

/// Safeguarded hybrid Newton–Raphson solver with automatic bisection/Brent fallback on `[a, b]`.
pub fn newton_brent_root<F>(
    mut f_and_df: F,
    x0: f64,
    a: f64,
    b: f64,
    config: RootSolverConfig,
) -> Result<RootSolution>
where
    F: FnMut(f64) -> (f64, f64),
{
    config.validate()?;
    if !a.is_finite() || !b.is_finite() || !x0.is_finite() || a >= b {
        return Err(LoanpriceError::invalid_input(
            "bracket",
            format!("require finite a < b and finite x0, got [{a}, {b}], x0={x0}"),
        ));
    }

    let (fa, _) = f_and_df(a);
    let (fb, _) = f_and_df(b);
    if !fa.is_finite() || !fb.is_finite() {
        return Err(LoanpriceError::NumericalInstability {
            context: "newton_brent_root",
            message: format!("non-finite endpoint values: f({a})={fa}, f({b})={fb}"),
        });
    }
    if fa.abs() <= config.tol_f {
        return Ok(RootSolution {
            root: a,
            residual: fa,
            iterations: 0,
        });
    }
    if fb.abs() <= config.tol_f {
        return Ok(RootSolution {
            root: b,
            residual: fb,
            iterations: 0,
        });
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(LoanpriceError::BracketFailure {
            solver: "newton_brent_root",
            a,
            b,
            fa,
            fb,
        });
    }

    // Orient bracket so f(xl) < 0 and f(xh) > 0
    let (mut xl, mut xh) = if fa < 0.0 { (a, b) } else { (b, a) };
    let mut rts = if x0 > a && x0 < b { x0 } else { 0.5 * (a + b) };
    let mut dx_old = (b - a).abs();
    let mut dx = dx_old;
    let (mut f_val, mut df_val) = f_and_df(rts);
    if !f_val.is_finite() {
        return Err(LoanpriceError::NumericalInstability {
            context: "newton_brent_root",
            message: format!("non-finite evaluation at x0={rts}"),
        });
    }

    for iter in 1..=config.max_iter {
        if f_val.abs() <= config.tol_f {
            return Ok(RootSolution {
                root: rts,
                residual: f_val,
                iterations: iter,
            });
        }

        let out_of_range = ((rts - xh) * df_val - f_val) * ((rts - xl) * df_val - f_val) >= 0.0;
        let slow_step = (2.0 * f_val).abs() > (dx_old * df_val).abs();
        let bad_deriv = !df_val.is_finite() || df_val.abs() <= 1e-15;

        if out_of_range || slow_step || bad_deriv {
            // Tighten bracket with current evaluation before bisecting so iter 1 never re-evaluates x0.
            if f_val < 0.0 {
                xl = rts;
            } else {
                xh = rts;
            }
            dx_old = dx;
            dx = 0.5 * (xh - xl);
            rts = xl + dx;
            if (xl - rts).abs() == 0.0 {
                let (res, _) = f_and_df(rts);
                return Ok(RootSolution {
                    root: rts,
                    residual: res,
                    iterations: iter,
                });
            }
        } else {
            dx_old = dx;
            dx = f_val / df_val;
            let prev = rts;
            rts -= dx;
            if (prev - rts).abs() == 0.0 {
                let (res, _) = f_and_df(rts);
                return Ok(RootSolution {
                    root: rts,
                    residual: res,
                    iterations: iter,
                });
            }
        }

        let (next_f, next_df) = f_and_df(rts);
        if !next_f.is_finite() {
            return Err(LoanpriceError::NumericalInstability {
                context: "newton_brent_root",
                message: format!("non-finite evaluation at x={rts}"),
            });
        }
        f_val = next_f;
        df_val = next_df;

        if dx.abs() <= config.tol_x * (1.0 + rts.abs()) || f_val.abs() <= config.tol_f {
            return Ok(RootSolution {
                root: rts,
                residual: f_val,
                iterations: iter,
            });
        }

        if f_val < 0.0 {
            xl = rts;
        } else {
            xh = rts;
        }
    }

    Err(LoanpriceError::ConvergenceFailure {
        solver: "newton_brent_root",
        iterations: config.max_iter,
        last_residual: f_val.abs(),
    })
}

/// Solve monthly IRR / yield given an upfront purchase outflow `initial_outflow > 0`
/// and subsequent monthly cash inflows.
pub fn solve_irr(
    initial_outflow: f64,
    monthly_cash_flows: &[f64],
    config: RootSolverConfig,
) -> Result<EffectiveInterestRateResult> {
    config.validate()?;
    if !initial_outflow.is_finite() || initial_outflow <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "initial_outflow",
            "initial_outflow must be finite and positive",
        ));
    }
    if monthly_cash_flows.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "monthly_cash_flows",
            "cash-flow series must not be empty",
        ));
    }
    if monthly_cash_flows.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "monthly_cash_flows",
            "cash-flow series contains non-finite value",
        ));
    }

    let has_positive = monthly_cash_flows.iter().any(|&cf| cf > 0.0);
    if !has_positive {
        let sum_cf = {
            let mut acc = NeumaierAccumulator::new();
            for &cf in monthly_cash_flows {
                acc.add(cf);
            }
            acc.sum()
        };
        return Err(LoanpriceError::BracketFailure {
            solver: "solve_irr",
            a: -1.0,
            b: 10.0,
            fa: sum_cf - initial_outflow,
            fb: -initial_outflow,
        });
    }

    // Parameterize in u = ln(1 + r_m) so (1 + r_m)^(-t) = exp(-t * u) and r_m > -1 always.
    // 4x-unrolled block-reanchored discount evaluation reduces exp() calls by 32x while preserving
    // full IEEE-754 accuracy via periodic re-anchoring and Neumaier block accumulation.
    let eval_u = |u: f64| -> (f64, f64) {
        let mut f_acc = NeumaierAccumulator::new();
        let mut df_acc = NeumaierAccumulator::new();
        f_acc.add(-initial_outflow);

        let d1 = (-u).exp();
        let d2 = d1 * d1;
        let d3 = d2 * d1;
        let d4 = d2 * d2;

        let (chunks, rem) = monthly_cash_flows.as_chunks::<4>();
        let mut anchor = 1.0_f64;
        for (c_idx, c) in chunks.iter().enumerate() {
            let base = c_idx * 4;
            if c_idx > 0 {
                if c_idx % 8 == 0 {
                    anchor = (-(base as f64) * u).exp();
                } else {
                    anchor *= d4;
                }
            }
            let pv0 = c[0] * (anchor * d1);
            let pv1 = c[1] * (anchor * d2);
            let pv2 = c[2] * (anchor * d3);
            let pv3 = c[3] * (anchor * d4);
            f_acc.add((pv0 + pv1) + (pv2 + pv3));

            let t0 = (base + 1) as f64;
            let df_blk = (-t0 * pv0 + -(t0 + 1.0) * pv1) + (-(t0 + 2.0) * pv2 + -(t0 + 3.0) * pv3);
            df_acc.add(df_blk);
        }

        let rem_start = chunks.len() * 4;
        for (k, &cf) in rem.iter().enumerate() {
            if cf == 0.0 {
                continue;
            }
            let t = (rem_start + k + 1) as f64;
            let pv = cf * (-t * u).exp();
            f_acc.add(pv);
            df_acc.add(-t * pv);
        }
        (f_acc.sum(), df_acc.sum())
    };

    let t_max = monthly_cash_flows.len() as f64;
    let max_abs_cf = monthly_cash_flows
        .iter()
        .fold(initial_outflow, |acc, &v| acc.max(v.abs()));
    let log_headroom = (690.0 - max_abs_cf.max(1.0).ln() - t_max.ln().max(0.0)).max(1.0);
    let u_min_safe = -(log_headroom / t_max).min(20.0); // keeps t * cf * exp(-t * u) strictly finite
    let (f0, _) = eval_u(0.0);

    let sol = if f0.abs() <= config.tol_f {
        RootSolution {
            root: 0.0,
            residual: f0,
            iterations: 0,
        }
    } else if f0 > 0.0 {
        let mut lo = 0.0_f64;
        let mut hi = 0.01_f64;
        let mut f_hi = eval_u(hi).0;
        while f_hi > 0.0 && hi < 50.0 {
            lo = hi;
            hi *= 2.0;
            f_hi = eval_u(hi).0;
        }
        if f_hi > 0.0 {
            return Err(LoanpriceError::BracketFailure {
                solver: "solve_irr",
                a: lo.exp_m1(),
                b: hi.exp_m1(),
                fa: eval_u(lo).0,
                fb: f_hi,
            });
        }
        newton_brent_root(eval_u, 0.5 * (lo + hi), lo, hi, config)?
    } else {
        // Negative IRR (impaired tranche): search u < 0 down to u_min_safe
        let mut hi = 0.0_f64;
        let mut lo = -0.005_f64;
        if lo < u_min_safe {
            lo = u_min_safe;
        }
        let mut f_lo = eval_u(lo).0;
        while f_lo < 0.0 && lo > u_min_safe {
            hi = lo;
            lo = (lo * 2.0).max(u_min_safe);
            f_lo = eval_u(lo).0;
        }
        if f_lo < 0.0 {
            return Err(LoanpriceError::BracketFailure {
                solver: "solve_irr",
                a: lo.exp_m1(),
                b: hi.exp_m1(),
                fa: f_lo,
                fb: eval_u(hi).0,
            });
        }
        newton_brent_root(eval_u, 0.5 * (lo + hi), lo, hi, config)?
    };

    let u = sol.root;
    let periodic_rate = u.exp_m1();
    let nominal_annual_rate = 12.0 * periodic_rate;
    let bond_equivalent_yield = 2.0 * (6.0 * u).exp_m1();
    let effective_annual_rate = (12.0 * u).exp_m1();
    let (npv_residual, _) = eval_u(u);

    Ok(EffectiveInterestRateResult {
        periodic_rate,
        nominal_annual_rate,
        bond_equivalent_yield,
        effective_annual_rate,
        npv_residual,
        iterations: sol.iterations,
    })
}

/// Solve IFRS 9 / ASC 310-20 Effective Interest Rate (EIR) net of origination fee points
/// and direct transaction costs (`P_0 = principal * (1 - origination_fee_rate) + transaction_cost`).
pub fn solve_loan_eir(
    principal: f64,
    origination_fee_rate: f64,
    transaction_cost: f64,
    monthly_cash_flows: &[f64],
    config: RootSolverConfig,
) -> Result<EffectiveInterestRateResult> {
    if !principal.is_finite()
        || principal <= 0.0
        || !origination_fee_rate.is_finite()
        || !transaction_cost.is_finite()
    {
        return Err(LoanpriceError::invalid_input(
            "loan_eir",
            "principal, origination_fee_rate, and transaction_cost must be finite with principal > 0",
        ));
    }
    let net_outflow = principal * (1.0 - origination_fee_rate) + transaction_cost;
    solve_irr(net_outflow, monthly_cash_flows, config)
}

/// Compute exact Weighted Average Life (WAL) in years from monthly principal repayments.
pub fn compute_wal(monthly_principal_paid: &[f64]) -> Result<f64> {
    if monthly_principal_paid.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "monthly_principal_paid",
            "principal series must not be empty",
        ));
    }
    let mut weighted = NeumaierAccumulator::new();
    let mut total = NeumaierAccumulator::new();
    for (i, &p) in monthly_principal_paid.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            return Err(LoanpriceError::invalid_input(
                "monthly_principal_paid",
                format!(
                    "principal at period {} must be finite and non-negative, got {p}",
                    i + 1
                ),
            ));
        }
        let t_years = ((i + 1) as f64) / 12.0;
        weighted.add(t_years * p);
        total.add(p);
    }
    let denom = total.sum();
    if denom <= 0.0 {
        return Ok(0.0);
    }
    Ok(weighted.sum() / denom)
}

/// Compute Macaulay Duration, Modified Duration, Analytic Convexity, and DV01
/// for a monthly cash-flow series at monthly periodic yield `monthly_yield > -1`.
pub fn compute_duration_convexity(
    monthly_cash_flows: &[f64],
    monthly_yield: f64,
) -> Result<DurationConvexityResult> {
    if monthly_cash_flows.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "monthly_cash_flows",
            "cash-flow series must not be empty",
        ));
    }
    if !monthly_yield.is_finite() || monthly_yield <= -1.0 {
        return Err(LoanpriceError::invalid_input(
            "monthly_yield",
            "monthly_yield must be finite and > -1",
        ));
    }
    let u = monthly_yield.ln_1p();
    let mut pv_acc = NeumaierAccumulator::new();
    let mut mac_acc = NeumaierAccumulator::new();
    let mut conv_acc = NeumaierAccumulator::new();

    for &cf in monthly_cash_flows {
        if !cf.is_finite() {
            return Err(LoanpriceError::invalid_input(
                "monthly_cash_flows",
                "cash-flow series contains non-finite value",
            ));
        }
    }

    let d1 = (-u).exp();
    let d2 = d1 * d1;
    let d3 = d2 * d1;
    let d4 = d2 * d2;
    let inv12 = 1.0 / 12.0;
    let inv144 = 1.0 / 144.0;

    let (chunks, rem) = monthly_cash_flows.as_chunks::<4>();
    let mut anchor = 1.0_f64;
    for (c_idx, c) in chunks.iter().enumerate() {
        let base = c_idx * 4;
        if c_idx > 0 {
            if c_idx % 8 == 0 {
                anchor = (-(base as f64) * u).exp();
            } else {
                anchor *= d4;
            }
        }
        let pv0 = c[0] * (anchor * d1);
        let pv1 = c[1] * (anchor * d2);
        let pv2 = c[2] * (anchor * d3);
        let pv3 = c[3] * (anchor * d4);
        pv_acc.add((pv0 + pv1) + (pv2 + pv3));

        let t0 = (base + 1) as f64;
        let t1 = t0 + 1.0;
        let t2 = t0 + 2.0;
        let t3 = t0 + 3.0;
        mac_acc.add(((t0 * pv0 + t1 * pv1) + (t2 * pv2 + t3 * pv3)) * inv12);
        conv_acc.add(
            ((t0 * (t0 + 1.0) * pv0 + t1 * (t1 + 1.0) * pv1)
                + (t2 * (t2 + 1.0) * pv2 + t3 * (t3 + 1.0) * pv3))
                * inv144,
        );
    }

    let rem_start = chunks.len() * 4;
    for (k, &cf) in rem.iter().enumerate() {
        let t = (rem_start + k + 1) as f64;
        let pv = cf * (-t * u).exp();
        pv_acc.add(pv);
        mac_acc.add((t * inv12) * pv);
        conv_acc.add((t * (t + 1.0) * inv144) * pv);
    }

    let price = pv_acc.sum();
    if !price.is_finite() || price <= 0.0 {
        return Err(LoanpriceError::NumericalInstability {
            context: "compute_duration_convexity",
            message: format!("present value must be positive, got {price}"),
        });
    }
    let one_plus_r = 1.0 + monthly_yield;
    let macaulay_duration = mac_acc.sum() / price;
    let modified_duration = macaulay_duration / one_plus_r;
    let analytic_convexity = conv_acc.sum() / (price * one_plus_r * one_plus_r);
    let dv01 = price * modified_duration * 1e-4;
    if !macaulay_duration.is_finite()
        || !modified_duration.is_finite()
        || !analytic_convexity.is_finite()
        || !dv01.is_finite()
    {
        return Err(LoanpriceError::NumericalInstability {
            context: "compute_duration_convexity",
            message: "duration or convexity overflowed IEEE-754 f64 range".to_string(),
        });
    }

    Ok(DurationConvexityResult {
        macaulay_duration,
        modified_duration,
        effective_duration: None,
        analytic_convexity,
        effective_convexity: None,
        dv01,
    })
}

/// Compute effective duration, effective convexity, and effective DV01 from central-difference
/// repriced bond values under a parallel curve shift `shift_decimal` (e.g., `0.0010` for 10 bps).
pub fn compute_effective_duration_convexity(
    price_base: f64,
    price_down: f64,
    price_up: f64,
    shift_decimal: f64,
) -> Result<(f64, f64, f64)> {
    if !price_base.is_finite()
        || price_base <= 0.0
        || !price_down.is_finite()
        || !price_up.is_finite()
        || !shift_decimal.is_finite()
        || shift_decimal <= 0.0
    {
        return Err(LoanpriceError::invalid_input(
            "effective_duration",
            "prices and shift_decimal must be finite with price_base > 0 and shift_decimal > 0",
        ));
    }
    let eff_dur = (price_down - price_up) / (2.0 * price_base * shift_decimal);
    let eff_conv =
        (price_down - 2.0 * price_base + price_up) / (price_base * shift_decimal * shift_decimal);
    let eff_dv01 = price_base * eff_dur * 1e-4;
    Ok((eff_dur, eff_conv, eff_dv01))
}

/// Solve static zero-volatility spread (`Z-spread`, continuously compounded decimal)
/// over `curve` matching `market_price`.
pub fn compute_z_spread(
    monthly_cash_flows: &[f64],
    market_price: f64,
    curve: &ZeroCurve,
    config: RootSolverConfig,
) -> Result<f64> {
    config.validate()?;
    curve.validate()?;
    if monthly_cash_flows.is_empty() || !market_price.is_finite() || market_price <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "z_spread",
            "require non-empty cash flows and positive finite market_price",
        ));
    }
    if monthly_cash_flows.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "monthly_cash_flows",
            "cash-flow series contains non-finite value",
        ));
    }

    let base_discounts = curve.monthly_discount_factors(monthly_cash_flows.len())?;
    let weighted_cfs: Vec<f64> = monthly_cash_flows
        .iter()
        .zip(base_discounts.iter())
        .map(|(&cf, &d)| cf * d)
        .collect();

    let sol =
        solve_spread_over_discounted_cf(&weighted_cfs, market_price, config, "compute_z_spread")?;
    Ok(sol.root)
}

/// Shared exact Newton–Brent spread solver for `sum_t w_t * exp(-s * t / 12) = target_price`.
pub(crate) fn solve_spread_over_discounted_cf(
    discounted_cfs: &[f64],
    target_price: f64,
    config: RootSolverConfig,
    solver_name: &'static str,
) -> Result<RootSolution> {
    let eval_s = |s: f64| -> (f64, f64) {
        let mut f_acc = NeumaierAccumulator::new();
        let mut df_acc = NeumaierAccumulator::new();
        f_acc.add(-target_price);

        let inv12 = 1.0 / 12.0;
        let step_u = s * inv12;
        let d1 = (-step_u).exp();
        let d2 = d1 * d1;
        let d3 = d2 * d1;
        let d4 = d2 * d2;

        let (chunks, rem) = discounted_cfs.as_chunks::<4>();
        let mut anchor = 1.0_f64;
        for (c_idx, c) in chunks.iter().enumerate() {
            let base = c_idx * 4;
            if c_idx > 0 {
                if c_idx % 8 == 0 {
                    anchor = (-(base as f64) * step_u).exp();
                } else {
                    anchor *= d4;
                }
            }
            let p0 = c[0] * (anchor * d1);
            let p1 = c[1] * (anchor * d2);
            let p2 = c[2] * (anchor * d3);
            let p3 = c[3] * (anchor * d4);
            f_acc.add((p0 + p1) + (p2 + p3));

            let t0 = (base + 1) as f64;
            let df_blk =
                ((t0 * p0 + (t0 + 1.0) * p1) + ((t0 + 2.0) * p2 + (t0 + 3.0) * p3)) * (-inv12);
            df_acc.add(df_blk);
        }

        let rem_start = chunks.len() * 4;
        for (k, &w) in rem.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let t_yr = ((rem_start + k + 1) as f64) * inv12;
            let term = w * (-s * t_yr).exp();
            f_acc.add(term);
            df_acc.add(-t_yr * term);
        }
        (f_acc.sum(), df_acc.sum())
    };

    let t_max_yr = (discounted_cfs.len() as f64) / 12.0;
    let max_abs_w = discounted_cfs
        .iter()
        .fold(target_price, |acc, &v| acc.max(v.abs()));
    let log_headroom = (690.0 - max_abs_w.max(1.0).ln() - t_max_yr.max(1.0).ln()).max(1.0);
    let s_min_safe = -(log_headroom / t_max_yr.max(1.0)).min(20.0);
    let (f0, _) = eval_s(0.0);

    if f0.abs() <= config.tol_f {
        return Ok(RootSolution {
            root: 0.0,
            residual: f0,
            iterations: 0,
        });
    }

    let (lo, hi) = if f0 > 0.0 {
        let mut a = 0.0_f64;
        let mut b = 0.02_f64;
        let mut fb = eval_s(b).0;
        while fb > 0.0 && b < 50.0 {
            a = b;
            b *= 2.0;
            fb = eval_s(b).0;
        }
        if fb > 0.0 {
            return Err(LoanpriceError::BracketFailure {
                solver: solver_name,
                a,
                b,
                fa: eval_s(a).0,
                fb,
            });
        }
        (a, b)
    } else {
        let mut b = 0.0_f64;
        let mut a = (-0.02_f64).max(s_min_safe);
        let mut fa = eval_s(a).0;
        while fa < 0.0 && a > s_min_safe {
            b = a;
            a = (a * 2.0).max(s_min_safe);
            fa = eval_s(a).0;
        }
        if fa < 0.0 {
            return Err(LoanpriceError::BracketFailure {
                solver: solver_name,
                a,
                b,
                fa,
                fb: eval_s(b).0,
            });
        }
        (a, b)
    };

    newton_brent_root(eval_s, 0.5 * (lo + hi), lo, hi, config)
}

/// Compute Yield-to-Worst (YTW) across `candidate_call_months`, clean-up call, and full maturity.
pub fn compute_yield_to_worst(
    deal: &DealSpec,
    tranche_index: usize,
    market_price: f64,
    index_rates: Option<&[f64]>,
    candidate_call_months: &[u32],
    config: RootSolverConfig,
) -> Result<YieldToWorstResult> {
    deal.validate()?;
    config.validate()?;
    if tranche_index >= deal.tranches.len() {
        return Err(LoanpriceError::invalid_input(
            "tranche_index",
            "tranche_index out of bounds",
        ));
    }
    if !market_price.is_finite() || market_price <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "market_price",
            "market_price must be finite and positive",
        ));
    }

    let horizon = deal.collateral.total_horizon_months();
    let mut evaluated: Vec<(u32, WorstScenario, EffectiveInterestRateResult)> = Vec::new();

    // Project the deterministic collateral schedule ONCE and reuse precomputed metadata + workspace.
    let base_collateral = project_collateral_pool(&deal.collateral, index_rates)?;
    let pre_wf = WaterfallPrecomputed::new(deal)?;
    let mut wf_ws = WaterfallWorkspace::new(&pre_wf);
    let mut cfs_buf = Vec::with_capacity(base_collateral.periods.len());

    // 1. Natural deal run (cleanup call if triggered, else scheduled maturity)
    let natural = wf_ws.run_deterministic_from_collateral_into(
        deal,
        &pre_wf,
        &base_collateral,
        index_rates,
        None,
        false,
    )?;
    cfs_buf.clear();
    cfs_buf.extend(
        natural.tranche_cash_flows[tranche_index]
            .iter()
            .map(|p| p.total_cash_flow),
    );
    let nat_irr = solve_irr(market_price, &cfs_buf, config)?;
    let (nat_month, nat_scenario) = match natural.call_executed_month {
        Some(m) => (m, WorstScenario::CleanupCall(m)),
        None => (
            natural.collateral.periods.len() as u32,
            WorstScenario::Maturity,
        ),
    };
    evaluated.push((nat_month, nat_scenario, nat_irr));

    // If natural run triggered a cleanup call, also evaluate pure maturity without cleanup call or cloning deal.
    if natural.call_executed_month.is_some() {
        let mat_res = wf_ws.run_deterministic_from_collateral_into(
            deal,
            &pre_wf,
            &base_collateral,
            index_rates,
            None,
            true,
        )?;
        cfs_buf.clear();
        cfs_buf.extend(
            mat_res.tranche_cash_flows[tranche_index]
                .iter()
                .map(|p| p.total_cash_flow),
        );
        let mat_irr = solve_irr(market_price, &cfs_buf, config)?;
        evaluated.push((
            mat_res.collateral.periods.len() as u32,
            WorstScenario::Maturity,
            mat_irr,
        ));
    }

    // 2. Candidate optional call months (parallelized via std::thread::scope when >= 4 scenarios)
    let mut call_months: Vec<u32> = candidate_call_months
        .iter()
        .copied()
        .filter(|&m| m >= 1 && m <= horizon)
        .collect();
    if call_months.is_empty() {
        if let Some(opt_m) = deal.call_spec.optional_redemption_month {
            if opt_m >= 1 && opt_m <= horizon {
                call_months.push(opt_m);
            }
        }
    }
    call_months.sort_unstable();
    call_months.dedup();

    if call_months.len() >= 4 {
        let default_threads = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let num_threads = default_threads.min(call_months.len()).max(1);
        let base_chunk = call_months.len() / num_threads;
        let rem = call_months.len() % num_threads;
        let coll_ref = &base_collateral;
        let months_ref = &call_months;
        let pre_wf_ref = &pre_wf;

        let chunk_evals: Vec<Result<Vec<(u32, WorstScenario, EffectiveInterestRateResult)>>> =
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(num_threads);
                let mut start = 0_usize;
                for t_idx in 0..num_threads {
                    let c_len = base_chunk + usize::from(t_idx < rem);
                    let slice = &months_ref[start..start + c_len];
                    handles.push(scope.spawn(move || {
                        let mut local_ws = WaterfallWorkspace::new(pre_wf_ref);
                        let mut local_cfs = Vec::with_capacity(coll_ref.periods.len());
                        let mut local = Vec::with_capacity(slice.len());
                        for &m in slice {
                            let res = local_ws.run_deterministic_from_collateral_into(
                                deal,
                                pre_wf_ref,
                                coll_ref,
                                index_rates,
                                Some(m),
                                false,
                            )?;
                            local_cfs.clear();
                            local_cfs.extend(
                                res.tranche_cash_flows[tranche_index]
                                    .iter()
                                    .map(|p| p.total_cash_flow),
                            );
                            let irr = solve_irr(market_price, &local_cfs, config)?;
                            local.push((m, WorstScenario::OptionalCall(m), irr));
                        }
                        Ok(local)
                    }));
                    start += c_len;
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    match h.join() {
                        Ok(r) => out.push(r),
                        Err(_) => out.push(Err(LoanpriceError::NumericalInstability {
                            context: "compute_yield_to_worst",
                            message: "worker thread panicked during parallel YTW sweep".to_string(),
                        })),
                    }
                }
                out
            });
        for ch in chunk_evals {
            evaluated.extend(ch?);
        }
    } else {
        for m in call_months {
            let res = wf_ws.run_deterministic_from_collateral_into(
                deal,
                &pre_wf,
                &base_collateral,
                index_rates,
                Some(m),
                false,
            )?;
            cfs_buf.clear();
            cfs_buf.extend(
                res.tranche_cash_flows[tranche_index]
                    .iter()
                    .map(|p| p.total_cash_flow),
            );
            let irr = solve_irr(market_price, &cfs_buf, config)?;
            evaluated.push((m, WorstScenario::OptionalCall(m), irr));
        }
    }

    let mut worst_idx = 0_usize;
    for i in 1..evaluated.len() {
        if evaluated[i].2.bond_equivalent_yield < evaluated[worst_idx].2.bond_equivalent_yield {
            worst_idx = i;
        }
    }
    let (worst_month, worst_scenario, worst_irr) = evaluated[worst_idx];
    let mut scenario_yields: Vec<(u32, f64)> = evaluated
        .iter()
        .map(|(m, _, irr)| (*m, irr.bond_equivalent_yield))
        .collect();
    scenario_yields.sort_by_key(|&(m, _)| m);

    Ok(YieldToWorstResult {
        ytw_bey: worst_irr.bond_equivalent_yield,
        ytw_ear: worst_irr.effective_annual_rate,
        worst_month,
        worst_scenario,
        scenario_yields,
    })
}

/// Compute consolidated WAL, IRR, Duration/Convexity, Z-spread, and loss analytics for one tranche.
pub fn analyze_tranche(
    deal: &DealSpec,
    result: &WaterfallResult,
    tranche_index: usize,
    curve: Option<&ZeroCurve>,
    config: RootSolverConfig,
) -> Result<TrancheAnalytics> {
    deal.validate()?;
    config.validate()?;
    if tranche_index >= deal.tranches.len() || tranche_index >= result.tranche_cash_flows.len() {
        return Err(LoanpriceError::invalid_input(
            "tranche_index",
            "tranche_index out of bounds",
        ));
    }
    if let Some(c) = curve {
        c.validate()?;
    }

    let tr = &deal.tranches[tranche_index];
    let periods = &result.tranche_cash_flows[tranche_index];
    if periods.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "result",
            "tranche cash-flow schedule is empty",
        ));
    }

    let mut total_cfs = Vec::with_capacity(periods.len());
    let mut prin_cfs = Vec::with_capacity(periods.len());
    let mut int_acc = NeumaierAccumulator::new();
    let mut prin_acc = NeumaierAccumulator::new();

    for p in periods {
        total_cfs.push(p.total_cash_flow);
        let prin = p.regular_principal_paid + p.diversion_principal_paid + p.turbo_principal_paid;
        prin_cfs.push(prin);
        int_acc.add(p.interest_paid + p.pik_paid);
        prin_acc.add(prin);
    }

    let purchase_price = tr.issue_price * tr.initial_balance;
    let wal_years = compute_wal(&prin_cfs)?;
    let irr = solve_irr(purchase_price, &total_cfs, config)?;
    let duration_convexity = compute_duration_convexity(&total_cfs, irr.periodic_rate)?;
    let z_spread_bps = match curve {
        Some(c) => Some(compute_z_spread(&total_cfs, purchase_price, c, config)? * 10_000.0),
        None => None,
    };
    let principal_loss = periods
        .last()
        .map_or(tr.initial_balance, |p| p.ending_balance);
    let loss_severity = principal_loss / tr.initial_balance;

    Ok(TrancheAnalytics {
        tranche_name: tr.name.clone(),
        wal_years,
        irr,
        duration_convexity,
        ytw: None,
        z_spread_bps,
        total_interest: int_acc.sum(),
        total_principal: prin_acc.sum(),
        principal_loss,
        loss_severity,
    })
}

/// Analyze all tranches of `deal` in parallel across `std::thread::scope`, optionally computing
/// Yield-to-Worst across `candidate_call_months` for each tranche.
pub fn analyze_all_tranches_parallel(
    deal: &DealSpec,
    result: &WaterfallResult,
    curve: Option<&ZeroCurve>,
    index_rates: Option<&[f64]>,
    candidate_call_months: Option<&[u32]>,
    num_threads: Option<usize>,
    config: RootSolverConfig,
) -> Result<Vec<TrancheAnalytics>> {
    deal.validate()?;
    config.validate()?;
    if let Some(c) = curve {
        c.validate()?;
    }
    if num_threads == Some(0) {
        return Err(LoanpriceError::invalid_input(
            "num_threads",
            "num_threads must be >= 1 when specified",
        ));
    }

    let m = deal.tranches.len();
    let default_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let threads = num_threads.unwrap_or(default_threads).min(m).max(1);

    if threads == 1 {
        let mut out = Vec::with_capacity(m);
        for j in 0..m {
            let mut a = analyze_tranche(deal, result, j, curve, config)?;
            if let Some(calls) = candidate_call_months {
                let price = deal.tranches[j].issue_price * deal.tranches[j].initial_balance;
                a.ytw = Some(compute_yield_to_worst(
                    deal,
                    j,
                    price,
                    index_rates,
                    calls,
                    config,
                )?);
            }
            out.push(a);
        }
        return Ok(out);
    }

    let base_chunk = m / threads;
    let rem = m % threads;
    let chunk_results: Vec<Result<Vec<TrancheAnalytics>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        let mut start = 0_usize;
        for t_idx in 0..threads {
            let len = base_chunk + usize::from(t_idx < rem);
            let end = start + len;
            handles.push(scope.spawn(move || -> Result<Vec<TrancheAnalytics>> {
                let mut local = Vec::with_capacity(len);
                for j in start..end {
                    let mut a = analyze_tranche(deal, result, j, curve, config)?;
                    if let Some(calls) = candidate_call_months {
                        let price = deal.tranches[j].issue_price * deal.tranches[j].initial_balance;
                        a.ytw = Some(compute_yield_to_worst(
                            deal,
                            j,
                            price,
                            index_rates,
                            calls,
                            config,
                        )?);
                    }
                    local.push(a);
                }
                Ok(local)
            }));
            start = end;
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(r) => out.push(r),
                Err(_) => out.push(Err(LoanpriceError::NumericalInstability {
                    context: "analyze_all_tranches_parallel",
                    message: "worker thread panicked during parallel tranche analysis".to_string(),
                })),
            }
        }
        out
    });

    let mut all = Vec::with_capacity(m);
    for cr in chunk_results {
        all.extend(cr?);
    }
    Ok(all)
}
