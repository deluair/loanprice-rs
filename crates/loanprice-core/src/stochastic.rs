//! Multi-factor stochastic scenario generator (Vasicek, CIR, Hull-White 1F + correlated
//! Vasicek credit factor & prepayment shocks), parallel `std::thread::scope` Monte Carlo
//! securitization waterfall engine (10,000 paths), and exact Option-Adjusted Spread (OAS) solver
//! (see `docs/MATH_SPEC.md`, Sections 4.6 and 5).

use std::thread;

use crate::analytics::{solve_spread_over_discounted_cf, RootSolverConfig};
use crate::collateral::{
    CollateralPeriodValues, CollateralPrecomputed, CollateralRingState, PoolCouponSpec,
    TerminalRecoveryPolicy,
};
use crate::curve::ZeroCurve;
use crate::error::{LoanpriceError, Result};
use crate::linalg::{var_and_expected_shortfall_presorted, NeumaierAccumulator, WelfordStats};
use crate::rng::{CorrelatedNormalSampler, Xoshiro256PlusPlus};
use crate::waterfall::{DealSpec, WaterfallPrecomputed, WaterfallWorkspace};

/// Short-rate stochastic differential equation specification.
#[derive(Debug, Clone, PartialEq)]
pub enum ShortRateModel {
    /// Vasicek (1977) Ornstein–Uhlenbeck model: `dr = kappa (theta - r) dt + sigma dW`.
    Vasicek {
        /// Initial short rate `r_0`.
        r0: f64,
        /// Mean-reversion speed `kappa >= 0`.
        kappa: f64,
        /// Long-run mean short rate `theta`.
        theta: f64,
        /// Annualized short-rate volatility `sigma >= 0`.
        sigma: f64,
    },
    /// Cox–Ingersoll–Ross (1985) square-root diffusion via full-truncation Euler.
    Cir {
        /// Initial short rate `r_0 >= 0`.
        r0: f64,
        /// Mean-reversion speed `kappa >= 0`.
        kappa: f64,
        /// Long-run mean `theta >= 0`.
        theta: f64,
        /// Volatility parameter `sigma >= 0`.
        sigma: f64,
    },
    /// Hull–White 1-factor (1990) exact G1++ shift model matching `initial_curve`.
    HullWhite {
        /// Mean-reversion speed `kappa > 0`.
        kappa: f64,
        /// Annualized volatility `sigma >= 0`.
        sigma: f64,
        /// Initial empirical risk-free [`ZeroCurve`] (e.g., bootstrapped US Treasury CMT curve).
        initial_curve: ZeroCurve,
    },
}

impl ShortRateModel {
    /// Validate short-rate SDE parameters.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Vasicek {
                r0,
                kappa,
                theta,
                sigma,
            } => {
                if !r0.is_finite()
                    || !kappa.is_finite()
                    || !theta.is_finite()
                    || !sigma.is_finite()
                    || *kappa < 0.0
                    || *sigma < 0.0
                {
                    return Err(LoanpriceError::invalid_input(
                        "short_rate",
                        "Vasicek requires finite parameters with kappa >= 0 and sigma >= 0",
                    ));
                }
            }
            Self::Cir {
                r0,
                kappa,
                theta,
                sigma,
            } => {
                if !r0.is_finite()
                    || !kappa.is_finite()
                    || !theta.is_finite()
                    || !sigma.is_finite()
                    || *r0 < 0.0
                    || *kappa < 0.0
                    || *theta < 0.0
                    || *sigma < 0.0
                {
                    return Err(LoanpriceError::invalid_input(
                        "short_rate",
                        "CIR requires finite non-negative r0, kappa, theta, sigma",
                    ));
                }
            }
            Self::HullWhite {
                kappa,
                sigma,
                initial_curve,
            } => {
                if !kappa.is_finite() || *kappa <= 0.0 || !sigma.is_finite() || *sigma < 0.0 {
                    return Err(LoanpriceError::invalid_input(
                        "short_rate",
                        "HullWhite requires kappa > 0 and sigma >= 0",
                    ));
                }
                initial_curve.validate()?;
            }
        }
        Ok(())
    }

    /// Check the CIR Feller condition `2 * kappa * theta >= sigma^2` (`None` for non-CIR models).
    pub fn feller_satisfied(&self) -> Option<bool> {
        match self {
            Self::Cir {
                kappa,
                theta,
                sigma,
                ..
            } => Some(2.0 * kappa * theta >= sigma * sigma),
            _ => None,
        }
    }
}

/// Configuration for the 3-factor correlated Monte Carlo market simulation engine.
#[derive(Debug, Clone, PartialEq)]
pub struct StochasticMarketConfig {
    /// Number of simulation paths (e.g., `10_000`).
    pub num_paths: usize,
    /// Monthly simulation horizon (e.g., `360` or `T + lag`).
    pub horizon_months: u32,
    /// Master deterministic 64-bit RNG seed.
    pub seed: u64,
    /// Whether to pair paths `2k` and `2k+1` using antithetic Gaussian variates.
    pub antithetic: bool,
    /// Explicit worker thread count (`None` uses `std::thread::available_parallelism`).
    pub num_threads: Option<usize>,
    /// Short-rate diffusion model.
    pub short_rate: ShortRateModel,
    /// Correlation between short-rate and systematic credit health shocks (`rho_rc`).
    pub corr_rate_credit: f64,
    /// Correlation between short-rate and prepayment behavioral shocks (`rho_rp`).
    pub corr_rate_prepay: f64,
    /// Correlation between systematic credit health and prepayment shocks (`rho_cp`).
    pub corr_credit_prepay: f64,
    /// Monthly AR(1) persistence `phi_c in [0, 1)` of the systematic credit factor `Y_t`.
    pub credit_ar1_phi: f64,
    /// Idiosyncratic prepayment shock volatility applied multiplicatively/log-normally.
    pub prepay_shock_vol: f64,
    /// Spread added to short rate to proxy prevailing refinancing mortgage rate `r_refi`.
    pub mortgage_spread_over_short: f64,
}

impl StochasticMarketConfig {
    /// Validate path count, correlation positive-definiteness, AR(1) persistence, and short-rate model.
    pub fn validate(&self) -> Result<()> {
        if self.num_paths == 0 {
            return Err(LoanpriceError::invalid_input(
                "num_paths",
                "num_paths must be positive",
            ));
        }
        if self.horizon_months == 0 {
            return Err(LoanpriceError::invalid_input(
                "horizon_months",
                "horizon_months must be positive",
            ));
        }
        if self.num_threads == Some(0) {
            return Err(LoanpriceError::invalid_input(
                "num_threads",
                "num_threads must be >= 1 when specified",
            ));
        }
        self.short_rate.validate()?;
        let _ = CorrelatedNormalSampler::from_three_factor_corr(
            self.corr_rate_credit,
            self.corr_rate_prepay,
            self.corr_credit_prepay,
        )?;
        if !self.credit_ar1_phi.is_finite()
            || self.credit_ar1_phi < 0.0
            || self.credit_ar1_phi >= 1.0
        {
            return Err(LoanpriceError::invalid_input(
                "credit_ar1_phi",
                "credit_ar1_phi must lie in [0, 1)",
            ));
        }
        if !self.prepay_shock_vol.is_finite() || self.prepay_shock_vol < 0.0 {
            return Err(LoanpriceError::invalid_input(
                "prepay_shock_vol",
                "prepay_shock_vol must be finite and non-negative",
            ));
        }
        if !self.mortgage_spread_over_short.is_finite() {
            return Err(LoanpriceError::invalid_input(
                "mortgage_spread_over_short",
                "mortgage_spread_over_short must be finite",
            ));
        }
        Ok(())
    }
}

/// Single simulated monthly market path across `1..=horizon_months`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioPath {
    /// Deterministic path index.
    pub path_id: u64,
    /// Annualized short rate `r_{p, t}` at each month.
    pub short_rates: Vec<f64>,
    /// Cumulative stochastic discount factor `D_{p, t} = exp(-sum_{k<=t} r_{p,k} dt)`.
    pub discount_factors: Vec<f64>,
    /// Simulated prevailing mortgage/refinancing rate `r^{refi}_{p, t}`.
    pub refi_rates: Vec<f64>,
    /// Stationary systematic credit health factor `Y_{p, t} ~ N(0, 1)`.
    pub credit_factors: Vec<f64>,
    /// Correlated behavioral prepayment shocks `eps^p_{p, t}`.
    pub prepay_shocks: Vec<f64>,
}

/// Cross-path Monte Carlo distributional statistics with exact Bessel DOF and tail risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistributionSummary {
    /// Sample path count `N`.
    pub num_paths: usize,
    /// Sample mean across `N` paths.
    pub mean: f64,
    /// Sample standard deviation using `N - 1` Bessel degrees of freedom.
    pub std_dev: f64,
    /// Monte Carlo standard error `std_dev / sqrt(N)`.
    pub std_error: f64,
    /// Sample minimum.
    pub min: f64,
    /// 1st percentile.
    pub p01: f64,
    /// 5th percentile.
    pub p05: f64,
    /// Median (50th percentile).
    pub p50: f64,
    /// 95th percentile.
    pub p95: f64,
    /// 99th percentile.
    pub p99: f64,
    /// Sample maximum.
    pub max: f64,
    /// 99.9% Value-at-Risk quantile.
    pub var_999: f64,
    /// 99.9% coherent Expected Shortfall (Acerbi & Tasche 2002).
    pub es_999: f64,
}

/// Exact Option-Adjusted Spread (OAS) solver output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OasResult {
    /// Continuous annualized OAS in decimal units.
    pub oas_decimal: f64,
    /// OAS in basis points (`oas_decimal * 10_000`).
    pub oas_bps: f64,
    /// Expected model PV at converged OAS.
    pub model_price: f64,
    /// Target observed market price.
    pub target_price: f64,
    /// Pricing residual `model_price - target_price`.
    pub price_residual: f64,
    /// Newton–Brent solver iterations.
    pub iterations: usize,
}

/// Per-tranche Monte Carlo valuation, WAL, loss, and OAS summary.
#[derive(Debug, Clone, PartialEq)]
pub struct TrancheMonteCarloSummary {
    /// Tranche name.
    pub tranche_name: String,
    /// Cross-path distribution of risk-neutral present value (at OAS = 0).
    pub present_value: DistributionSummary,
    /// Cross-path distribution of realized WAL in years.
    pub wal_years: DistributionSummary,
    /// Cross-path distribution of terminal unpaid principal loss.
    pub principal_loss: DistributionSummary,
    /// Fraction of paths experiencing strictly positive principal loss.
    pub loss_probability: f64,
    /// Solved Option-Adjusted Spread summary (if target market prices were supplied).
    pub oas: Option<OasResult>,
    /// Exact cross-path mean discounted cash flow `w_bar_t = (1/N) sum_p CF_{p,t} D_{p,t}`.
    pub mean_discounted_cash_flows: Vec<f64>,
}

/// Aggregate multi-core Monte Carlo securitization simulation result.
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloWaterfallResult {
    /// Total simulated paths `N`.
    pub num_paths: usize,
    /// Deterministic seed used.
    pub seed: u64,
    /// Per-tranche distributional summaries and OAS results.
    pub tranches: Vec<TrancheMonteCarloSummary>,
    /// Empirical probability (fraction of paths) that each OC/IC coverage test breaches at least once.
    pub trigger_breach_probabilities: Vec<f64>,
    /// CIR Feller condition diagnostic (`None` for Vasicek/Hull-White).
    pub feller_satisfied: Option<bool>,
}

/// Precomputed invariant market scenario parameters shared read-only across worker threads.
struct ScenarioPrecomputed {
    horizon: usize,
    l00: f64,
    l10: f64,
    l11: f64,
    l20: f64,
    l21: f64,
    l22: f64,
    hw_shifts: Option<Vec<f64>>,
    phi_c: f64,
    sqrt_1m_phi2: f64,
    prepay_vol: f64,
    prepay_drift: f64,
    r0_init: f64,
    exp_k: f64,
    vol_step: f64,
}

impl ScenarioPrecomputed {
    fn new(config: &StochasticMarketConfig, sampler: &CorrelatedNormalSampler) -> Result<Self> {
        if sampler.dim() != 3 {
            return Err(LoanpriceError::DimensionMismatch {
                expected: "3-factor CorrelatedNormalSampler".to_string(),
                actual: format!("{}-factor sampler", sampler.dim()),
            });
        }
        let l = sampler.cholesky_factor();
        let l00 = l.get(0, 0)?;
        let l10 = l.get(1, 0)?;
        let l11 = l.get(1, 1)?;
        let l20 = l.get(2, 0)?;
        let l21 = l.get(2, 1)?;
        let l22 = l.get(2, 2)?;

        let horizon = config.horizon_months as usize;
        let dt = 1.0 / 12.0;

        let hw_shifts: Option<Vec<f64>> = match &config.short_rate {
            ShortRateModel::HullWhite {
                kappa,
                sigma,
                initial_curve,
            } => {
                let fwds = initial_curve.precompute_forward_grid(dt, horizon)?;
                let mut shifts = Vec::with_capacity(horizon);
                let half_sig2 = 0.5 * sigma * sigma;
                for (idx, &fwd) in fwds.iter().enumerate() {
                    let t_cur = ((idx + 1) as f64) * dt;
                    // Use -expm1(-kappa*t)/kappa to eliminate cancellation for small kappa.
                    let term = -(-kappa * t_cur).exp_m1() / kappa;
                    shifts.push(fwd + half_sig2 * term * term);
                }
                Some(shifts)
            }
            _ => None,
        };

        let phi_c = config.credit_ar1_phi;
        let sqrt_1m_phi2 = (1.0 - phi_c * phi_c).sqrt();
        let prepay_vol = config.prepay_shock_vol;
        let prepay_drift = -0.5 * prepay_vol * prepay_vol;

        let (r0_init, exp_k, vol_step) = match &config.short_rate {
            ShortRateModel::Vasicek {
                r0, kappa, sigma, ..
            } => {
                let ek = (-kappa * dt).exp();
                let vs = if *kappa > 1e-12 {
                    sigma * ((-2.0 * kappa * dt).exp_m1().abs() / (2.0 * kappa)).sqrt()
                } else {
                    sigma * dt.sqrt()
                };
                (*r0, ek, vs)
            }
            ShortRateModel::Cir { r0, .. } => (*r0, 0.0, 0.0),
            ShortRateModel::HullWhite { kappa, sigma, .. } => {
                let ek = (-kappa * dt).exp();
                let vs = sigma * ((-2.0 * kappa * dt).exp_m1().abs() / (2.0 * kappa)).sqrt();
                (0.0, ek, vs)
            }
        };

        Ok(Self {
            horizon,
            l00,
            l10,
            l11,
            l20,
            l21,
            l22,
            hw_shifts,
            phi_c,
            sqrt_1m_phi2,
            prepay_vol,
            prepay_drift,
            r0_init,
            exp_k,
            vol_step,
        })
    }
}

/// Thread-local reusable buffers for zero-allocation stochastic scenario generation.
struct ScenarioWorkspace {
    short_rates: Vec<f64>,
    discount_factors: Vec<f64>,
    refi_rates: Vec<f64>,
    credit_factors: Vec<f64>,
    prepay_shocks: Vec<f64>,
}

impl ScenarioWorkspace {
    fn new(horizon: usize) -> Self {
        Self {
            short_rates: vec![0.0_f64; horizon],
            discount_factors: vec![0.0_f64; horizon],
            refi_rates: vec![0.0_f64; horizon],
            credit_factors: vec![0.0_f64; horizon],
            prepay_shocks: vec![0.0_f64; horizon],
        }
    }
}

fn generate_scenario_into(
    config: &StochasticMarketConfig,
    pre: &ScenarioPrecomputed,
    path_id: u64,
    negate_normals: bool,
    ws: &mut ScenarioWorkspace,
) {
    let dt = 1.0 / 12.0;
    let stream_id = if config.antithetic {
        path_id / 2
    } else {
        path_id
    };
    let mut rng = Xoshiro256PlusPlus::for_path(config.seed, stream_id);
    let sign = if negate_normals { -1.0 } else { 1.0 };

    let mut y = sign * rng.next_standard_normal();
    let mut r_state = pre.r0_init;
    let mut cum_r_dt = NeumaierAccumulator::new();
    let hw_ref = pre.hw_shifts.as_deref();

    for m in 0..pre.horizon {
        let z0 = sign * rng.next_standard_normal();
        let z1 = sign * rng.next_standard_normal();
        let z2 = sign * rng.next_standard_normal();

        let eps_r = pre.l00 * z0;
        let eps_c = pre.l10 * z0 + pre.l11 * z1;
        let eps_p = pre.l20 * z0 + pre.l21 * z1 + pre.l22 * z2;

        let r_t = match &config.short_rate {
            ShortRateModel::Vasicek { theta, .. } => {
                r_state = r_state * pre.exp_k + theta * (1.0 - pre.exp_k) + pre.vol_step * eps_r;
                r_state
            }
            ShortRateModel::Cir {
                kappa,
                theta,
                sigma,
                ..
            } => {
                let r_pos = r_state.max(0.0);
                r_state =
                    r_state + kappa * (theta - r_pos) * dt + sigma * (r_pos * dt).sqrt() * eps_r;
                r_state.max(0.0)
            }
            ShortRateModel::HullWhite { .. } => {
                r_state = r_state * pre.exp_k + pre.vol_step * eps_r;
                let shift = hw_ref.map_or(0.0, |v| v[m]);
                r_state + shift
            }
        };

        cum_r_dt.add(r_t * dt);
        let df_t = (-cum_r_dt.sum()).exp();
        let refi_t = (r_t + config.mortgage_spread_over_short).max(0.0001);
        y = pre.phi_c * y + pre.sqrt_1m_phi2 * eps_c;
        let p_shock = if pre.prepay_vol > 0.0 {
            pre.prepay_vol * eps_p + pre.prepay_drift
        } else {
            0.0
        };

        ws.short_rates[m] = r_t;
        ws.discount_factors[m] = df_t;
        ws.refi_rates[m] = refi_t;
        ws.credit_factors[m] = y;
        ws.prepay_shocks[m] = p_shock;
    }
}

/// Generate a single deterministic stochastic market scenario path for `path_id`.
pub fn generate_scenario_path(
    config: &StochasticMarketConfig,
    sampler: &CorrelatedNormalSampler,
    path_id: u64,
    negate_normals: bool,
) -> Result<ScenarioPath> {
    config.validate()?;
    let pre = ScenarioPrecomputed::new(config, sampler)?;
    let mut ws = ScenarioWorkspace::new(pre.horizon);
    generate_scenario_into(config, &pre, path_id, negate_normals, &mut ws);
    Ok(ScenarioPath {
        path_id,
        short_rates: ws.short_rates,
        discount_factors: ws.discount_factors,
        refi_rates: ws.refi_rates,
        credit_factors: ws.credit_factors,
        prepay_shocks: ws.prepay_shocks,
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_fused_path_period(
    deal: &DealSpec,
    pre_coll: &CollateralPrecomputed,
    pre_wf: &WaterfallPrecomputed,
    coll_state: &mut CollateralRingState,
    wf_ws: &mut WaterfallWorkspace,
    period: u32,
    m_idx: usize,
    r_t: f64,
    df_t: f64,
    refi_t: f64,
    y_t: f64,
    p_shock: f64,
    eta_call: f64,
    disc_cf_sums_flat: &mut [f64],
) -> Result<bool> {
    let beg_bal = coll_state.beginning_balance();
    let triggered_call = if let Some(cleanup_factor) = deal.call_spec.cleanup_call_factor {
        period > 1 && beg_bal > 0.0 && (beg_bal * pre_coll.inv_init_bal) <= cleanup_factor
    } else {
        false
    };

    let p_vals = if triggered_call {
        let annual_wac = match deal.collateral.coupon {
            PoolCouponSpec::Fixed { annual_wac } => annual_wac,
            PoolCouponSpec::Floating { spread, floor, cap } => {
                let mut rate = (r_t + spread).max(floor);
                if let Some(c) = cap {
                    rate = rate.min(c);
                }
                rate.max(0.0)
            }
        };
        let (_, prev_pipe_rec) = coll_state.prev_pipeline();
        let scheduled_principal = beg_bal * deal.call_spec.call_price_factor;
        let recovery_inflow = eta_call * prev_pipe_rec;
        CollateralPeriodValues {
            gross_interest: beg_bal * (annual_wac * (1.0 / 12.0)),
            servicing_fee: beg_bal * pre_coll.serv_rate_m,
            trustee_fee: beg_bal * pre_coll.trust_rate_m,
            total_principal_proceeds: scheduled_principal + recovery_inflow,
            ending_balance: 0.0,
            pipeline_expected_recovery: 0.0,
        }
    } else {
        coll_state.step_mc_period(
            &deal.collateral,
            pre_coll,
            period,
            m_idx,
            r_t,
            refi_t,
            y_t,
            p_shock,
        )?
    };

    let is_last = triggered_call || period == pre_coll.t_end;
    wf_ws.step_mc_period(
        deal,
        pre_wf,
        p_vals,
        period,
        m_idx,
        r_t,
        df_t,
        is_last,
        disc_cf_sums_flat,
    )?;
    Ok(triggered_call || period == pre_coll.t_end)
}

/// Fused single-pass execution of one path (or antithetic pair) with zero intermediate
/// `ScenarioPath` or `CollateralPeriodCashFlow` allocations and halved Box–Muller draws.
#[allow(clippy::too_many_arguments)]
fn run_fused_mc_unit(
    deal: &DealSpec,
    market: &StochasticMarketConfig,
    pre_scen: &ScenarioPrecomputed,
    pre_coll: &CollateralPrecomputed,
    pre_wf: &WaterfallPrecomputed,
    coll_a: &mut CollateralRingState,
    coll_b: &mut CollateralRingState,
    wf_a: &mut WaterfallWorkspace,
    wf_b: &mut WaterfallWorkspace,
    stream_id: u64,
    has_antithetic_pair: bool,
    disc_cf_sums_flat: &mut [f64],
    pv_a: &mut [f64],
    wal_a: &mut [f64],
    loss_a: &mut [f64],
    pv_b: &mut [f64],
    wal_b: &mut [f64],
    loss_b: &mut [f64],
    trigger_breach_counts: &mut [usize],
) -> Result<()> {
    const DT: f64 = 1.0 / 12.0;
    let t_end = pre_coll.t_end as usize;
    let hw_ref = pre_scen.hw_shifts.as_deref();
    let eta_call = match deal.collateral.terminal_recovery {
        TerminalRecoveryPolicy::SettleAtMaturity { settlement_factor } => settlement_factor,
        TerminalRecoveryPolicy::CollectPostMaturity => 1.0,
    };
    let mut rng = Xoshiro256PlusPlus::for_path(market.seed, stream_id);
    let y0 = rng.next_standard_normal();

    let (mut y_a, mut y_b) = (y0, -y0);
    let (mut r_a, mut r_b) = (pre_scen.r0_init, pre_scen.r0_init);
    let mut cum_a = NeumaierAccumulator::new();
    let mut cum_b = NeumaierAccumulator::new();

    coll_a.reset(deal.collateral.initial_balance, pre_coll.lag);
    wf_a.reset_mc_path(deal);
    let mut alive_a = true;

    let mut alive_b = has_antithetic_pair;
    if alive_b {
        coll_b.reset(deal.collateral.initial_balance, pre_coll.lag);
        wf_b.reset_mc_path(deal);
    }

    let one_m_exp_k = 1.0 - pre_scen.exp_k;
    let has_prepay_vol = pre_scen.prepay_vol > 0.0;
    let model_kind = match &market.short_rate {
        ShortRateModel::HullWhite { .. } => 0_u8,
        ShortRateModel::Vasicek { .. } => 1_u8,
        ShortRateModel::Cir { .. } => 2_u8,
    };
    let (vas_theta, cir_kappa, cir_theta, cir_sigma) = match &market.short_rate {
        ShortRateModel::Vasicek { theta, .. } => (*theta, 0.0, 0.0, 0.0),
        ShortRateModel::Cir {
            kappa,
            theta,
            sigma,
            ..
        } => (0.0, *kappa, *theta, *sigma),
        ShortRateModel::HullWhite { .. } => (0.0, 0.0, 0.0, 0.0),
    };

    for m_idx in 0..t_end {
        if !alive_a && !alive_b {
            break;
        }
        let z0 = rng.next_standard_normal();
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();

        let eps_r = pre_scen.l00 * z0;
        let eps_c = pre_scen.l10 * z0 + pre_scen.l11 * z1;
        let eps_p = pre_scen.l20 * z0 + pre_scen.l21 * z1 + pre_scen.l22 * z2;

        let period = (m_idx as u32) + 1;

        if alive_a {
            let r_t = match model_kind {
                0 => {
                    r_a = r_a * pre_scen.exp_k + pre_scen.vol_step * eps_r;
                    r_a + hw_ref.map_or(0.0, |v| v[m_idx])
                }
                1 => {
                    r_a =
                        r_a * pre_scen.exp_k + vas_theta * one_m_exp_k + pre_scen.vol_step * eps_r;
                    r_a
                }
                _ => {
                    let r_pos = r_a.max(0.0);
                    r_a = r_a
                        + cir_kappa * (cir_theta - r_pos) * DT
                        + cir_sigma * (r_pos * DT).sqrt() * eps_r;
                    r_a.max(0.0)
                }
            };
            cum_a.add(r_t * DT);
            let df_t = (-cum_a.sum()).exp();
            let refi_t = (r_t + market.mortgage_spread_over_short).max(0.0001);
            y_a = pre_scen.phi_c * y_a + pre_scen.sqrt_1m_phi2 * eps_c;
            let p_shock = if has_prepay_vol {
                pre_scen.prepay_vol * eps_p + pre_scen.prepay_drift
            } else {
                0.0
            };

            let done = step_fused_path_period(
                deal,
                pre_coll,
                pre_wf,
                coll_a,
                wf_a,
                period,
                m_idx,
                r_t,
                df_t,
                refi_t,
                y_a,
                p_shock,
                eta_call,
                disc_cf_sums_flat,
            )?;
            if done {
                wf_a.finalize_mc_path(pre_wf, pv_a, wal_a, loss_a, trigger_breach_counts);
                alive_a = false;
            }
        }

        if alive_b {
            let r_t = match model_kind {
                0 => {
                    r_b = r_b * pre_scen.exp_k - pre_scen.vol_step * eps_r;
                    r_b + hw_ref.map_or(0.0, |v| v[m_idx])
                }
                1 => {
                    r_b =
                        r_b * pre_scen.exp_k + vas_theta * one_m_exp_k - pre_scen.vol_step * eps_r;
                    r_b
                }
                _ => {
                    let r_pos = r_b.max(0.0);
                    r_b = r_b + cir_kappa * (cir_theta - r_pos) * DT
                        - cir_sigma * (r_pos * DT).sqrt() * eps_r;
                    r_b.max(0.0)
                }
            };
            cum_b.add(r_t * DT);
            let df_t = (-cum_b.sum()).exp();
            let refi_t = (r_t + market.mortgage_spread_over_short).max(0.0001);
            y_b = pre_scen.phi_c * y_b - pre_scen.sqrt_1m_phi2 * eps_c;
            let p_shock = if has_prepay_vol {
                pre_scen.prepay_vol * (-eps_p) + pre_scen.prepay_drift
            } else {
                0.0
            };

            let done = step_fused_path_period(
                deal,
                pre_coll,
                pre_wf,
                coll_b,
                wf_b,
                period,
                m_idx,
                r_t,
                df_t,
                refi_t,
                y_b,
                p_shock,
                eta_call,
                disc_cf_sums_flat,
            )?;
            if done {
                wf_b.finalize_mc_path(pre_wf, pv_b, wal_b, loss_b, trigger_breach_counts);
                alive_b = false;
            }
        }
    }
    Ok(())
}

/// Run the full multi-core (`std::thread::scope`) Monte Carlo CLO/RMBS waterfall across
/// `market.num_paths` correlated rate/credit/prepayment paths, optionally solving OAS per tranche.
pub fn run_monte_carlo_waterfall(
    deal: &DealSpec,
    market: &StochasticMarketConfig,
    target_prices: Option<&[f64]>,
    solver_cfg: RootSolverConfig,
) -> Result<MonteCarloWaterfallResult> {
    deal.validate()?;
    market.validate()?;
    solver_cfg.validate()?;
    if let Some(prices) = target_prices {
        if prices.len() != deal.tranches.len() {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("{} target tranche prices", deal.tranches.len()),
                actual: format!("{} prices", prices.len()),
            });
        }
        if prices.iter().any(|p| !p.is_finite() || *p <= 0.0) {
            return Err(LoanpriceError::invalid_input(
                "target_prices",
                "all target tranche prices must be finite and positive",
            ));
        }
    }

    let eff_horizon = market
        .horizon_months
        .max(deal.collateral.total_horizon_months());
    let mut market_eff = market.clone();
    market_eff.horizon_months = eff_horizon;

    let sampler = CorrelatedNormalSampler::from_three_factor_corr(
        market_eff.corr_rate_credit,
        market_eff.corr_rate_prepay,
        market_eff.corr_credit_prepay,
    )?;

    let pre_scen = ScenarioPrecomputed::new(&market_eff, &sampler)?;
    let pre_coll = CollateralPrecomputed::new(&deal.collateral)?;
    let pre_wf = WaterfallPrecomputed::new(deal)?;

    let num_paths = market_eff.num_paths;
    let num_tranches = pre_wf.m;
    let num_tests = pre_wf.num_tests;
    let horizon_len = eff_horizon as usize;

    let default_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let num_threads = market_eff
        .num_threads
        .unwrap_or(default_threads)
        .min(num_paths)
        .max(1);

    // Fixed-size deterministic blocks (64 paths = 32 antithetic pairs) keep worker
    // `block_cf` strictly L1-resident as plain `f64` while guaranteeing bit-for-bit
    // identical `to_bits()` reductions across ANY thread count (1, 2, 4, 8, 16+).
    const BLOCK_PATHS: usize = 64;
    const BLOCK_PAIRS: usize = BLOCK_PATHS / 2;
    let use_antithetic = market_eff.antithetic;
    let block_unit = if use_antithetic {
        BLOCK_PAIRS
    } else {
        BLOCK_PATHS
    };
    let num_units = if use_antithetic {
        num_paths.div_ceil(2)
    } else {
        num_paths
    };
    let num_blocks = num_units.div_ceil(block_unit);
    let eff_threads = num_threads.min(num_blocks).max(1);
    let base_blocks = num_blocks / eff_threads;
    let rem_blocks = num_blocks % eff_threads;
    let cf_block_len = horizon_len * num_tranches;

    struct WorkerAccum {
        chunk_len: usize,
        pv_flat: Vec<f64>,
        wal_flat: Vec<f64>,
        loss_flat: Vec<f64>,
        loss_counts: Vec<usize>,
        block_cf_flat: Vec<f64>,
        trigger_breach_counts: Vec<usize>,
    }

    let worker_results: Vec<Result<WorkerAccum>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(eff_threads);
        let mut block_start = 0_usize;
        let market_ref = &market_eff;
        let pre_scen_ref = &pre_scen;
        let pre_coll_ref = &pre_coll;
        let pre_wf_ref = &pre_wf;

        for t_idx in 0..eff_threads {
            let n_blk = base_blocks + usize::from(t_idx < rem_blocks);
            let block_end = block_start + n_blk;
            let u_start = block_start * block_unit;
            let u_end = (block_end * block_unit).min(num_units);
            let p_start = if use_antithetic { u_start * 2 } else { u_start };
            let p_end = if use_antithetic {
                (u_end * 2).min(num_paths)
            } else {
                u_end
            };
            let chunk_len = p_end - p_start;

            handles.push(scope.spawn(move || -> Result<WorkerAccum> {
                let mut pv_flat = vec![0.0_f64; num_tranches * chunk_len];
                let mut wal_flat = vec![0.0_f64; num_tranches * chunk_len];
                let mut loss_flat = vec![0.0_f64; num_tranches * chunk_len];
                let mut loss_counts = vec![0_usize; num_tranches];
                let mut block_cf_flat = vec![0.0_f64; n_blk * cf_block_len];
                let mut active_cf = vec![0.0_f64; cf_block_len];
                let mut trigger_breach_counts = vec![0_usize; num_tests];

                // Compact fused workspaces allocated ONCE per worker thread.
                let mut coll_a = CollateralRingState::new(pre_coll_ref);
                let mut coll_b = CollateralRingState::new(pre_coll_ref);
                let mut wf_a = WaterfallWorkspace::new_for_mc(deal, pre_wf_ref);
                let mut wf_b = WaterfallWorkspace::new_for_mc(deal, pre_wf_ref);
                let mut pv_a = vec![0.0_f64; num_tranches];
                let mut wal_a = vec![0.0_f64; num_tranches];
                let mut loss_a = vec![0.0_f64; num_tranches];
                let mut pv_b = vec![0.0_f64; num_tranches];
                let mut wal_b = vec![0.0_f64; num_tranches];
                let mut loss_b = vec![0.0_f64; num_tranches];

                for local_b in 0..n_blk {
                    let g_blk = block_start + local_b;
                    let bu_start = g_blk * block_unit;
                    let bu_end = (bu_start + block_unit).min(num_units);
                    active_cf.fill(0.0);

                    if use_antithetic {
                        for u_idx in bu_start..bu_end {
                            let global_p = u_idx * 2;
                            let local_a = global_p - p_start;
                            let has_pair = global_p + 1 < num_paths;

                            run_fused_mc_unit(
                                deal,
                                market_ref,
                                pre_scen_ref,
                                pre_coll_ref,
                                pre_wf_ref,
                                &mut coll_a,
                                &mut coll_b,
                                &mut wf_a,
                                &mut wf_b,
                                u_idx as u64,
                                has_pair,
                                &mut active_cf,
                                &mut pv_a,
                                &mut wal_a,
                                &mut loss_a,
                                &mut pv_b,
                                &mut wal_b,
                                &mut loss_b,
                                &mut trigger_breach_counts,
                            )?;

                            for j in 0..num_tranches {
                                let dst = j * chunk_len + local_a;
                                pv_flat[dst] = pv_a[j];
                                wal_flat[dst] = wal_a[j];
                                let loss = loss_a[j];
                                loss_flat[dst] = loss;
                                if loss > 1e-8 {
                                    loss_counts[j] += 1;
                                }
                            }
                            if has_pair {
                                let local_b_p = local_a + 1;
                                for j in 0..num_tranches {
                                    let dst = j * chunk_len + local_b_p;
                                    pv_flat[dst] = pv_b[j];
                                    wal_flat[dst] = wal_b[j];
                                    let loss = loss_b[j];
                                    loss_flat[dst] = loss;
                                    if loss > 1e-8 {
                                        loss_counts[j] += 1;
                                    }
                                }
                            }
                        }
                    } else {
                        for p_idx in bu_start..bu_end {
                            let local_i = p_idx - p_start;
                            run_fused_mc_unit(
                                deal,
                                market_ref,
                                pre_scen_ref,
                                pre_coll_ref,
                                pre_wf_ref,
                                &mut coll_a,
                                &mut coll_b,
                                &mut wf_a,
                                &mut wf_b,
                                p_idx as u64,
                                false,
                                &mut active_cf,
                                &mut pv_a,
                                &mut wal_a,
                                &mut loss_a,
                                &mut pv_b,
                                &mut wal_b,
                                &mut loss_b,
                                &mut trigger_breach_counts,
                            )?;

                            for j in 0..num_tranches {
                                let dst = j * chunk_len + local_i;
                                pv_flat[dst] = pv_a[j];
                                wal_flat[dst] = wal_a[j];
                                let loss = loss_a[j];
                                loss_flat[dst] = loss;
                                if loss > 1e-8 {
                                    loss_counts[j] += 1;
                                }
                            }
                        }
                    }

                    let blk_dst = local_b * cf_block_len;
                    block_cf_flat[blk_dst..blk_dst + cf_block_len].copy_from_slice(&active_cf);
                }

                Ok(WorkerAccum {
                    chunk_len,
                    pv_flat,
                    wal_flat,
                    loss_flat,
                    loss_counts,
                    block_cf_flat,
                    trigger_breach_counts,
                })
            }));
            block_start = block_end;
        }

        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            let joined = handle
                .join()
                .map_err(|_| LoanpriceError::NumericalInstability {
                    context: "run_monte_carlo_waterfall",
                    message: "worker thread panicked during Monte Carlo simulation".to_string(),
                });
            match joined {
                Ok(res) => results.push(res),
                Err(e) => results.push(Err(e)),
            }
        }
        results
    });

    // Deterministic fixed-block merge (b = 0..num_blocks) guarantees bit-for-bit identical output across thread counts.
    let total_samples = num_tranches * num_paths;
    let mut all_pv_flat = vec![0.0_f64; total_samples];
    let mut all_wal_flat = vec![0.0_f64; total_samples];
    let mut all_loss_flat = vec![0.0_f64; total_samples];
    let mut merged_loss_counts = vec![0_usize; num_tranches];
    let mut merged_disc_cf_flat = vec![NeumaierAccumulator::new(); cf_block_len];
    let mut merged_breaches = vec![0_usize; num_tests];

    let mut path_cursor = 0_usize;
    for res in worker_results {
        let acc = res?;
        let c_len = acc.chunk_len;
        for k in 0..num_tests {
            merged_breaches[k] += acc.trigger_breach_counts[k];
        }
        for j in 0..num_tranches {
            let dst_start = j * num_paths + path_cursor;
            let src_start = j * c_len;
            all_pv_flat[dst_start..dst_start + c_len]
                .copy_from_slice(&acc.pv_flat[src_start..src_start + c_len]);
            all_wal_flat[dst_start..dst_start + c_len]
                .copy_from_slice(&acc.wal_flat[src_start..src_start + c_len]);
            all_loss_flat[dst_start..dst_start + c_len]
                .copy_from_slice(&acc.loss_flat[src_start..src_start + c_len]);
            merged_loss_counts[j] += acc.loss_counts[j];
        }
        for blk_chunk in acc.block_cf_flat.chunks_exact(cf_block_len) {
            for (dst, &src) in merged_disc_cf_flat.iter_mut().zip(blk_chunk.iter()) {
                dst.add(src);
            }
        }
        path_cursor += c_len;
    }

    let nf = num_paths as f64;
    let mut tranches = Vec::with_capacity(num_tranches);
    for j in 0..num_tranches {
        let pv_slice = &mut all_pv_flat[j * num_paths..(j + 1) * num_paths];
        let wal_slice = &mut all_wal_flat[j * num_paths..(j + 1) * num_paths];
        let loss_slice = &mut all_loss_flat[j * num_paths..(j + 1) * num_paths];

        let mut pv_welford = WelfordStats::new();
        for &v in pv_slice.iter() {
            pv_welford.push(v);
        }
        let mut wal_welford = WelfordStats::new();
        for &v in wal_slice.iter() {
            wal_welford.push(v);
        }
        let mut loss_welford = WelfordStats::new();
        for &v in loss_slice.iter() {
            loss_welford.push(v);
        }

        let pv_summary = summarize_distribution(pv_slice, &pv_welford)?;
        let wal_summary = summarize_distribution(wal_slice, &wal_welford)?;
        let loss_summary = summarize_distribution(loss_slice, &loss_welford)?;

        let mut mean_disc_cf = Vec::with_capacity(horizon_len);
        for t in 0..horizon_len {
            mean_disc_cf.push(merged_disc_cf_flat[t * num_tranches + j].sum() / nf);
        }
        let oas = match target_prices {
            Some(prices) => Some(solve_oas_from_mean_discounted_cf(
                &mean_disc_cf,
                prices[j],
                solver_cfg,
            )?),
            None => None,
        };
        tranches.push(TrancheMonteCarloSummary {
            tranche_name: deal.tranches[j].name.clone(),
            present_value: pv_summary,
            wal_years: wal_summary,
            principal_loss: loss_summary,
            loss_probability: (merged_loss_counts[j] as f64) / nf,
            oas,
            mean_discounted_cash_flows: mean_disc_cf,
        });
    }

    let trigger_breach_probabilities: Vec<f64> =
        merged_breaches.iter().map(|&c| (c as f64) / nf).collect();

    Ok(MonteCarloWaterfallResult {
        num_paths,
        seed: market_eff.seed,
        tranches,
        trigger_breach_probabilities,
        feller_satisfied: market_eff.short_rate.feller_satisfied(),
    })
}

/// Solve exact Option-Adjusted Spread `s_OAS` such that
/// `sum_{t=1}^T mean_discounted_cf[t-1] * exp(-s * t / 12) = target_price`.
pub fn solve_oas_from_mean_discounted_cf(
    mean_discounted_cf: &[f64],
    target_price: f64,
    config: RootSolverConfig,
) -> Result<OasResult> {
    config.validate()?;
    if mean_discounted_cf.is_empty() || !target_price.is_finite() || target_price <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "oas",
            "require non-empty mean_discounted_cf and positive finite target_price",
        ));
    }
    if mean_discounted_cf.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "mean_discounted_cf",
            "mean_discounted_cf contains non-finite value",
        ));
    }

    let sol = solve_spread_over_discounted_cf(
        mean_discounted_cf,
        target_price,
        config,
        "solve_oas_from_mean_discounted_cf",
    )?;
    let oas_decimal = sol.root;
    let mut model_acc = NeumaierAccumulator::new();
    for (i, &w) in mean_discounted_cf.iter().enumerate() {
        let t_yr = ((i + 1) as f64) / 12.0;
        model_acc.add(w * (-oas_decimal * t_yr).exp());
    }
    let model_price = model_acc.sum();
    Ok(OasResult {
        oas_decimal,
        oas_bps: oas_decimal * 10_000.0,
        model_price,
        target_price,
        price_residual: model_price - target_price,
        iterations: sol.iterations,
    })
}

fn summarize_distribution(
    samples: &mut [f64],
    welford: &WelfordStats,
) -> Result<DistributionSummary> {
    if samples.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "samples",
            "cannot summarize empty distribution",
        ));
    }
    samples.sort_by(f64::total_cmp);
    let q = |alpha: f64| -> f64 {
        let n = samples.len();
        if n == 1 {
            return samples[0];
        }
        let h = alpha * ((n - 1) as f64);
        let lo = (h.floor() as usize).min(n - 1);
        let hi = (lo + 1).min(n - 1);
        let g = h - (lo as f64);
        (1.0 - g) * samples[lo] + g * samples[hi]
    };
    let (var_999, es_999) = var_and_expected_shortfall_presorted(samples, 0.999)?;
    Ok(DistributionSummary {
        num_paths: samples.len(),
        mean: welford.mean(),
        std_dev: welford.sample_std_dev(),
        std_error: welford.std_error(),
        min: samples[0],
        p01: q(0.01),
        p05: q(0.05),
        p50: q(0.50),
        p95: q(0.95),
        p99: q(0.99),
        max: samples[samples.len() - 1],
        var_999,
        es_999,
    })
}
