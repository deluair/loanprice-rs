//! Risk-Adjusted Loan Pricing (RAROC), Basel II/III IRB ASRF & Monte Carlo Economic Capital,
//! Economic Value Added (EVA), and Break-Even Hurdle Coupon Solver
//! (see `docs/MATH_SPEC.md`, Section 6; Saunders & Cornett 2020; Resti & Sironi 2007).

use std::thread;

use crate::analytics::{brent_root, solve_loan_eir, RootSolverConfig};
use crate::collateral::{cdr_to_mdr, powi_m1};
use crate::error::{LoanpriceError, Result};
use crate::linalg::{
    dot_unrolled4_raw, normal_cdf, normal_inv_cdf, var_and_expected_shortfall_with_scratch,
    NeumaierAccumulator, WelfordStats,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::stochastic::ShortRateModel;

/// Basel II/III IRB regulatory asset class governing asset correlation `rho(PD)` and maturity adjustment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExposureClass {
    /// Large corporate, sovereign, or bank exposure (`rho` in `[0.12, 0.24]`, maturity-adjusted).
    Corporate,
    /// Small/medium enterprise corporate exposure with firm-size correlation adjustment (`sales in [5, 50] M`).
    SmeCorporate {
        /// Borrower annual sales in millions of currency units.
        annual_sales_millions: f64,
    },
    /// Residential mortgage retail exposure (`rho = 0.15`, `MA = 1`).
    ResidentialMortgage,
    /// Qualifying revolving retail exposure (`rho = 0.04`, `MA = 1`).
    QualifyingRevolving,
    /// Other retail exposure (`rho` in `[0.03, 0.16]`, `MA = 1`).
    OtherRetail,
}

/// Contractual principal amortization structure for a priced loan facility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoanAmortization {
    /// Full principal repaid at final maturity.
    Bullet,
    /// Level monthly total payment (interest + principal).
    LevelPay,
    /// Equal monthly principal installments plus interest on declining balance.
    LinearPrincipal,
}

/// Methodology used to determine allocated Economic Capital (`EC`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EconomicCapitalMethod {
    /// Closed-form Basel II/III IRB Asymptotic Single Risk Factor (Vasicek) capital at `confidence`.
    BaselIrbAsrf {
        /// Solvency confidence level `alpha in (0.5, 1)` (Basel standard `0.999`).
        confidence: f64,
    },
    /// Monte Carlo Value-at-Risk minus Expected Loss across `N` stochastic paths.
    MonteCarloVar {
        /// VaR confidence level `alpha in (0.5, 1)` (e.g., `0.999`).
        confidence: f64,
    },
    /// Monte Carlo coherent Expected Shortfall (CVaR) minus Expected Loss across `N` stochastic paths.
    MonteCarloExpectedShortfall {
        /// ES confidence level `alpha in (0.5, 1)` (e.g., `0.99` or `0.999`).
        confidence: f64,
    },
}

/// Complete commercial/retail loan or credit facility specification for RAROC & EVA pricing.
#[derive(Debug, Clone, PartialEq)]
pub struct LoanExposureSpec {
    /// Drawn loan principal notional `A_drawn > 0`.
    pub drawn_principal: f64,
    /// Undrawn revolving commitment `A_undrawn >= 0`.
    pub undrawn_commitment: f64,
    /// Credit Conversion Factor `CCF in [0, 1]` applied to `undrawn_commitment`.
    pub ccf: f64,
    /// Contractual annualized loan coupon rate `c`.
    pub coupon_rate: f64,
    /// Effective contractual maturity `M > 0` in years.
    pub maturity_years: f64,
    /// Principal repayment profile.
    pub amortization: LoanAmortization,
    /// Annualized origination fee rate earned on `drawn_principal` (e.g., `0.0050`).
    pub origination_fee_rate: f64,
    /// Annual commitment fee rate earned on `undrawn_commitment` (e.g., `0.0025`).
    pub commitment_fee_rate: f64,
    /// Direct upfront origination transaction cost (currency units, for IFRS 9 EIR).
    pub transaction_cost: f64,
    /// Matched-maturity Funds Transfer Pricing (FTP) annual funding rate `r_f`.
    pub funding_rate: f64,
    /// Variable operating/servicing cost rate applied to EAD (e.g., `0.0040`).
    pub operating_cost_rate: f64,
    /// Fixed annual administrative/underwriting cost (currency units).
    pub fixed_operating_cost: f64,
    /// Through-the-cycle / 1-year Probability of Default `PD in (0, 1)`.
    pub pd: f64,
    /// Loss Given Default `LGD in (0, 1]`.
    pub lgd: f64,
    /// Optional explicit override for asset correlation `rho in (0, 1)`.
    pub asset_correlation_override: Option<f64>,
    /// Basel IRB asset class (used when `asset_correlation_override` is `None`).
    pub exposure_class: ExposureClass,
    /// Risk-free investment return `r_k` earned on allocated Economic Capital.
    pub capital_return_rate: f64,
    /// Corporate marginal tax rate `tau in [0, 1)`.
    pub tax_rate: f64,
    /// Target post-tax equity hurdle rate (cost of equity `r_h > 0`, e.g., `0.15`).
    pub hurdle_rate: f64,
    /// Default solvency confidence level `alpha in (0.5, 1)` (Basel standard `0.999`).
    pub confidence_level: f64,
}

impl LoanExposureSpec {
    /// Compute Exposure at Default `EAD = drawn_principal + ccf * undrawn_commitment`.
    #[inline]
    pub fn ead(&self) -> f64 {
        self.drawn_principal + self.ccf * self.undrawn_commitment
    }

    /// Validate all facility pricing, risk, and regulatory bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.drawn_principal.is_finite() || self.drawn_principal <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "drawn_principal",
                "drawn_principal must be finite and positive",
            ));
        }
        if !self.undrawn_commitment.is_finite() || self.undrawn_commitment < 0.0 {
            return Err(LoanpriceError::invalid_input(
                "undrawn_commitment",
                "undrawn_commitment must be finite and non-negative",
            ));
        }
        if !self.ccf.is_finite() || !(0.0..=1.0).contains(&self.ccf) {
            return Err(LoanpriceError::invalid_input(
                "ccf",
                "ccf must lie in [0, 1]",
            ));
        }
        if !self.coupon_rate.is_finite() || self.coupon_rate < 0.0 {
            return Err(LoanpriceError::invalid_input(
                "coupon_rate",
                "coupon_rate must be finite and non-negative",
            ));
        }
        if !self.maturity_years.is_finite() || self.maturity_years <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "maturity_years",
                "maturity_years must be finite and positive",
            ));
        }
        for (name, val) in [
            ("origination_fee_rate", self.origination_fee_rate),
            ("commitment_fee_rate", self.commitment_fee_rate),
            ("transaction_cost", self.transaction_cost),
            ("operating_cost_rate", self.operating_cost_rate),
            ("fixed_operating_cost", self.fixed_operating_cost),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(LoanpriceError::invalid_input(
                    name,
                    "fee/cost parameter must be finite and non-negative",
                ));
            }
        }
        if !self.funding_rate.is_finite() || !self.capital_return_rate.is_finite() {
            return Err(LoanpriceError::invalid_input(
                "funding_rate",
                "funding_rate and capital_return_rate must be finite",
            ));
        }
        if !self.pd.is_finite() || self.pd <= 0.0 || self.pd >= 1.0 {
            return Err(LoanpriceError::invalid_input(
                "pd",
                format!("PD must lie strictly in (0, 1), got {}", self.pd),
            ));
        }
        if !self.lgd.is_finite() || self.lgd <= 0.0 || self.lgd > 1.0 {
            return Err(LoanpriceError::invalid_input(
                "lgd",
                format!("LGD must lie in (0, 1], got {}", self.lgd),
            ));
        }
        if let Some(rho) = self.asset_correlation_override {
            if !rho.is_finite() || rho <= 0.0 || rho >= 1.0 {
                return Err(LoanpriceError::invalid_input(
                    "asset_correlation_override",
                    "asset_correlation_override must lie strictly in (0, 1)",
                ));
            }
        }
        if let ExposureClass::SmeCorporate {
            annual_sales_millions,
        } = self.exposure_class
        {
            if !annual_sales_millions.is_finite() || annual_sales_millions <= 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "annual_sales_millions",
                    "SME annual_sales_millions must be finite and positive",
                ));
            }
        }
        if !self.tax_rate.is_finite() || !(0.0..1.0).contains(&self.tax_rate) {
            return Err(LoanpriceError::invalid_input(
                "tax_rate",
                "tax_rate must lie in [0, 1)",
            ));
        }
        if !self.hurdle_rate.is_finite() || self.hurdle_rate <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "hurdle_rate",
                "hurdle_rate must be finite and positive",
            ));
        }
        if !self.confidence_level.is_finite()
            || self.confidence_level <= 0.5
            || self.confidence_level >= 1.0
        {
            return Err(LoanpriceError::invalid_input(
                "confidence_level",
                "confidence_level must lie in (0.5, 1)",
            ));
        }
        Ok(())
    }
}

/// Configuration for 10,000-path stochastic rate/default RAROC & EVA hurdle pricing.
#[derive(Debug, Clone, PartialEq)]
pub struct StochasticRarocConfig {
    /// Number of Monte Carlo rate/default paths (default `10_000`).
    pub num_paths: usize,
    /// Deterministic master PRNG seed (held constant across CRN hurdle-solver iterations).
    pub seed: u64,
    /// Whether to use antithetic variate pairing.
    pub antithetic: bool,
    /// Optional worker thread override (`None` uses all available cores).
    pub num_threads: Option<usize>,
    /// Short-rate diffusion driving stochastic FTP funding and discounting.
    pub short_rate: ShortRateModel,
    /// Correlation between short-rate and systematic credit health shocks (`rho_rc`).
    pub corr_rate_credit: f64,
    /// Monthly AR(1) persistence `phi_c in [0, 1)` of systematic credit factor.
    pub credit_ar1_phi: f64,
    /// If `true`, apply Frye–Jacobs systematic correlated LGD; otherwise hold LGD fixed.
    pub use_frye_jacobs_lgd: bool,
    /// Economic capital rule (VaR or Expected Shortfall over simulated credit losses).
    pub ec_method: EconomicCapitalMethod,
}

impl StochasticRarocConfig {
    /// Validate stochastic RAROC simulation parameters.
    pub fn validate(&self) -> Result<()> {
        if self.num_paths == 0 {
            return Err(LoanpriceError::invalid_input(
                "num_paths",
                "num_paths must be positive",
            ));
        }
        if self.num_threads == Some(0) {
            return Err(LoanpriceError::invalid_input(
                "num_threads",
                "num_threads must be >= 1 when specified",
            ));
        }
        self.short_rate.validate()?;
        if !self.corr_rate_credit.is_finite() || !(-1.0..=1.0).contains(&self.corr_rate_credit) {
            return Err(LoanpriceError::invalid_input(
                "corr_rate_credit",
                "corr_rate_credit must lie in [-1, 1]",
            ));
        }
        if !self.credit_ar1_phi.is_finite()
            || self.credit_ar1_phi < 0.0
            || self.credit_ar1_phi >= 1.0
        {
            return Err(LoanpriceError::invalid_input(
                "credit_ar1_phi",
                "credit_ar1_phi must lie in [0, 1)",
            ));
        }
        let conf = match self.ec_method {
            EconomicCapitalMethod::BaselIrbAsrf { confidence }
            | EconomicCapitalMethod::MonteCarloVar { confidence }
            | EconomicCapitalMethod::MonteCarloExpectedShortfall { confidence } => confidence,
        };
        if !conf.is_finite() || conf <= 0.5 || conf >= 1.0 {
            return Err(LoanpriceError::invalid_input(
                "confidence",
                "economic capital confidence must lie in (0.5, 1)",
            ));
        }
        Ok(())
    }
}

/// Basel II/III IRB ASRF regulatory/economic capital decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaselIrbCapitalResult {
    /// Exposure at Default (`EAD`).
    pub ead: f64,
    /// Regulatory/override asset correlation `rho`.
    pub asset_correlation: f64,
    /// Maturity adjustment multiplier `MA(PD, M)`.
    pub maturity_adjustment: f64,
    /// Unexpected-loss capital ratio `K`.
    pub capital_ratio_k: f64,
    /// Expected loss `EL = EAD * PD * LGD`.
    pub expected_loss: f64,
    /// Allocated Economic Capital `EC = EAD * K`.
    pub economic_capital: f64,
    /// Basel Risk-Weighted Assets `RWA = 12.5 * EC`.
    pub risk_weighted_assets: f64,
}

/// Complete RAROC & Economic Value Added (EVA) profitability breakdown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RarocResult {
    /// Exposure at Default (`EAD`).
    pub ead: f64,
    /// Annualized or expected interest revenue.
    pub interest_income: f64,
    /// Annualized fee revenue (origination + commitment fees).
    pub fee_income: f64,
    /// Return earned on allocated Economic Capital (`r_k * EC`).
    pub capital_return: f64,
    /// Matched-maturity FTP funding cost.
    pub funding_cost: f64,
    /// Operating and servicing cost.
    pub operating_cost: f64,
    /// Expected credit loss (`EL`).
    pub expected_loss: f64,
    /// Pre-tax risk-adjusted net income (`RANI_pre`).
    pub pre_tax_net_income: f64,
    /// After-tax risk-adjusted net income (`RANI_post = (1 - tau) * RANI_pre`).
    pub after_tax_net_income: f64,
    /// Allocated Economic Capital (`EC`).
    pub economic_capital: f64,
    /// Asset correlation `rho` used in capital calculation.
    pub asset_correlation: f64,
    /// Maturity adjustment multiplier `MA`.
    pub maturity_adjustment: f64,
    /// Pre-tax RAROC (`RANI_pre / EC`).
    pub raroc_pre_tax: f64,
    /// After-tax RAROC (`RANI_post / EC`).
    pub raroc_after_tax: f64,
    /// Economic Value Added (`RANI_post - hurdle_rate * EC`).
    pub eva: f64,
    /// Contractual loan Effective Annual Interest Rate (IFRS 9 EIR), if computed.
    pub eir_ear: Option<f64>,
    /// Simulated loss Value-at-Risk (Monte Carlo mode only).
    pub var_loss: Option<f64>,
    /// Simulated loss Expected Shortfall (Monte Carlo mode only).
    pub es_loss: Option<f64>,
    /// Monte Carlo standard error of expected loss (Monte Carlo mode only).
    pub mc_std_error: Option<f64>,
}

/// Output of the break-even RAROC hurdle loan-pricing solver (`EVA(c*) = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HurdlePricingResult {
    /// Solved contractual break-even annual loan coupon `c*`.
    pub breakeven_coupon: f64,
    /// Implied credit spread over matched-maturity FTP funding in basis points.
    pub credit_spread_over_ftp_bps: f64,
    /// Achieved post-tax RAROC at `c*` (matches `spec.hurdle_rate`).
    pub achieved_raroc_after_tax: f64,
    /// EVA residual at `c*` (`|EVA(c*)| <= tol`).
    pub eva_residual: f64,
    /// Loan Effective Annual Interest Rate (EIR) at `c*`, if computed.
    pub eir_at_hurdle: Option<f64>,
    /// Root-finder iterations executed (`1` for closed-form analytic solution).
    pub iterations: usize,
    /// Full [`RarocResult`] evaluated at `c*`.
    pub raroc_breakdown: RarocResult,
}

/// Compute Basel II/III IRB asset correlation `rho(PD)` for `class`.
pub fn basel_asset_correlation(pd: f64, class: ExposureClass) -> Result<f64> {
    if !pd.is_finite() || pd <= 0.0 || pd >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "pd",
            format!("PD must lie strictly in (0, 1), got {pd}"),
        ));
    }
    match class {
        ExposureClass::Corporate => {
            let psi = (-(-50.0 * pd).exp_m1()) / (-(-50.0_f64).exp_m1());
            Ok(0.12 * psi + 0.24 * (1.0 - psi))
        }
        ExposureClass::SmeCorporate {
            annual_sales_millions,
        } => {
            if !annual_sales_millions.is_finite() || annual_sales_millions <= 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "annual_sales_millions",
                    "SME annual_sales_millions must be finite and positive",
                ));
            }
            let psi = (-(-50.0 * pd).exp_m1()) / (-(-50.0_f64).exp_m1());
            let rho_corp = 0.12 * psi + 0.24 * (1.0 - psi);
            let s = annual_sales_millions.clamp(5.0, 50.0);
            Ok(rho_corp - 0.04 * (1.0 - (s - 5.0) / 45.0))
        }
        ExposureClass::ResidentialMortgage => Ok(0.15),
        ExposureClass::QualifyingRevolving => Ok(0.04),
        ExposureClass::OtherRetail => {
            let psi = (-(-35.0 * pd).exp_m1()) / (-(-35.0_f64).exp_m1());
            Ok(0.03 * psi + 0.16 * (1.0 - psi))
        }
    }
}

/// Compute Basel II/III IRB maturity adjustment multiplier `MA(PD, M)`.
pub fn basel_maturity_adjustment(
    pd: f64,
    maturity_years: f64,
    class: ExposureClass,
) -> Result<f64> {
    if !pd.is_finite()
        || pd <= 0.0
        || pd >= 1.0
        || !maturity_years.is_finite()
        || maturity_years <= 0.0
    {
        return Err(LoanpriceError::invalid_input(
            "maturity_adjustment",
            "PD must lie in (0, 1) and maturity_years must be positive",
        ));
    }
    match class {
        ExposureClass::ResidentialMortgage
        | ExposureClass::QualifyingRevolving
        | ExposureClass::OtherRetail => Ok(1.0),
        ExposureClass::Corporate | ExposureClass::SmeCorporate { .. } => {
            let m = maturity_years.clamp(1.0, 5.0);
            let b_root = 0.11852 - 0.05478 * pd.ln();
            let b = b_root * b_root;
            let denom = 1.0 - 1.5 * b;
            if !denom.is_finite() || denom <= 1e-12 {
                return Err(LoanpriceError::NumericalInstability {
                    context: "basel_maturity_adjustment",
                    message: format!(
                        "Basel IRB maturity denominator (1 - 1.5*b(PD)) is non-positive ({denom:.3e}) for PD={pd:.3e}; valid domain requires PD > 2.93e-6"
                    ),
                });
            }
            Ok((1.0 + (m - 2.5) * b) / denom)
        }
    }
}

/// Compute closed-form Basel II/III IRB ASRF Economic Capital and RWA for a facility.
pub fn basel_irb_capital(spec: &LoanExposureSpec) -> Result<BaselIrbCapitalResult> {
    spec.validate()?;
    let asset_correlation = match spec.asset_correlation_override {
        Some(rho) => rho,
        None => basel_asset_correlation(spec.pd, spec.exposure_class)?,
    };
    let maturity_adjustment =
        basel_maturity_adjustment(spec.pd, spec.maturity_years, spec.exposure_class)?;

    let z_pd = normal_inv_cdf(spec.pd)?;
    let z_alpha = normal_inv_cdf(spec.confidence_level)?;
    let cond_pd =
        normal_cdf((z_pd + asset_correlation.sqrt() * z_alpha) / (1.0 - asset_correlation).sqrt());
    let capital_ratio_k =
        ((spec.lgd * cond_pd - spec.pd * spec.lgd) * maturity_adjustment).max(0.0);

    let ead = spec.ead();
    let expected_loss = ead * spec.pd * spec.lgd;
    let economic_capital = ead * capital_ratio_k;
    let risk_weighted_assets = 12.5 * economic_capital;

    Ok(BaselIrbCapitalResult {
        ead,
        asset_correlation,
        maturity_adjustment,
        capital_ratio_k,
        expected_loss,
        economic_capital,
        risk_weighted_assets,
    })
}

/// Evaluate single-facility analytic RAROC and EVA using Basel IRB ASRF Economic Capital.
pub fn evaluate_raroc_analytic(spec: &LoanExposureSpec) -> Result<RarocResult> {
    spec.validate()?;
    let cap = basel_irb_capital(spec)?;
    if cap.economic_capital <= 0.0 {
        return Err(LoanpriceError::NumericalInstability {
            context: "evaluate_raroc_analytic",
            message: "economic capital must be strictly positive for RAROC division".to_string(),
        });
    }

    let interest_income = spec.coupon_rate * spec.drawn_principal;
    let fee_income = spec.origination_fee_rate * spec.drawn_principal
        + spec.commitment_fee_rate * spec.undrawn_commitment;
    let capital_return = spec.capital_return_rate * cap.economic_capital;
    let funding_cost = spec.funding_rate * spec.drawn_principal;
    let operating_cost = spec.operating_cost_rate * cap.ead + spec.fixed_operating_cost;
    let expected_loss = cap.expected_loss;

    let pre_tax_net_income = interest_income + fee_income + capital_return
        - funding_cost
        - operating_cost
        - expected_loss;
    let after_tax_net_income = (1.0 - spec.tax_rate) * pre_tax_net_income;
    let raroc_pre_tax = pre_tax_net_income / cap.economic_capital;
    let raroc_after_tax = after_tax_net_income / cap.economic_capital;
    let eva = after_tax_net_income - spec.hurdle_rate * cap.economic_capital;
    let eir_ear = compute_facility_eir(spec, spec.coupon_rate);

    Ok(RarocResult {
        ead: cap.ead,
        interest_income,
        fee_income,
        capital_return,
        funding_cost,
        operating_cost,
        expected_loss,
        pre_tax_net_income,
        after_tax_net_income,
        economic_capital: cap.economic_capital,
        asset_correlation: cap.asset_correlation,
        maturity_adjustment: cap.maturity_adjustment,
        raroc_pre_tax,
        raroc_after_tax,
        eva,
        eir_ear,
        var_loss: None,
        es_loss: None,
        mc_std_error: None,
    })
}

/// Evaluate stochastic RAROC and EVA across `mc_cfg.num_paths` correlated rate/default paths
/// using `std::thread::scope` parallelism.
pub fn evaluate_raroc_monte_carlo(
    spec: &LoanExposureSpec,
    mc_cfg: &StochasticRarocConfig,
) -> Result<RarocResult> {
    spec.validate()?;
    mc_cfg.validate()?;
    let paths = simulate_raroc_market_paths(spec, mc_cfg)?;
    let mut ws = RarocEvalWorkspace::new(mc_cfg.num_paths, paths.horizon_months);
    evaluate_raroc_on_paths_ws(spec, mc_cfg, spec.coupon_rate, &paths, &mut ws, true)
}

/// Solve closed-form Basel IRB ASRF break-even hurdle loan coupons across a batch of
/// loan facilities in parallel via `std::thread::scope`.
pub fn solve_raroc_batch_analytic_parallel(
    specs: &[LoanExposureSpec],
    num_threads: Option<usize>,
) -> Result<Vec<HurdlePricingResult>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    if num_threads == Some(0) {
        return Err(LoanpriceError::invalid_input(
            "num_threads",
            "num_threads must be >= 1 when specified",
        ));
    }
    let default_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let threads = num_threads
        .unwrap_or(default_threads)
        .min(specs.len())
        .max(1);
    if threads == 1 {
        let mut out = Vec::with_capacity(specs.len());
        for s in specs {
            out.push(solve_raroc_hurdle_coupon_analytic(s)?);
        }
        return Ok(out);
    }

    let base_chunk = specs.len() / threads;
    let remainder = specs.len() % threads;
    let chunk_results: Vec<Result<Vec<HurdlePricingResult>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        let mut start = 0_usize;
        for t_idx in 0..threads {
            let len = base_chunk + usize::from(t_idx < remainder);
            let slice = &specs[start..start + len];
            handles.push(scope.spawn(move || -> Result<Vec<HurdlePricingResult>> {
                let mut local = Vec::with_capacity(slice.len());
                for s in slice {
                    local.push(solve_raroc_hurdle_coupon_analytic(s)?);
                }
                Ok(local)
            }));
            start += len;
        }
        let mut res = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(r) => res.push(r),
                Err(_) => res.push(Err(LoanpriceError::NumericalInstability {
                    context: "solve_raroc_batch_analytic_parallel",
                    message: "worker thread panicked during parallel RAROC batch".to_string(),
                })),
            }
        }
        res
    });

    let mut all = Vec::with_capacity(specs.len());
    for cr in chunk_results {
        all.extend(cr?);
    }
    Ok(all)
}

/// Solve the closed-form analytic break-even loan coupon `c*` satisfying `EVA(c*) = 0`.
pub fn solve_raroc_hurdle_coupon_analytic(spec: &LoanExposureSpec) -> Result<HurdlePricingResult> {
    spec.validate()?;
    let cap = basel_irb_capital(spec)?;
    let operating_cost = spec.operating_cost_rate * cap.ead + spec.fixed_operating_cost;
    let fee_income = spec.origination_fee_rate * spec.drawn_principal
        + spec.commitment_fee_rate * spec.undrawn_commitment;
    let required_pre_tax_cap_spread =
        spec.hurdle_rate / (1.0 - spec.tax_rate) - spec.capital_return_rate;

    let breakeven_coupon = spec.funding_rate
        + (operating_cost + cap.expected_loss - fee_income
            + required_pre_tax_cap_spread * cap.economic_capital)
            / spec.drawn_principal;

    if !breakeven_coupon.is_finite() || breakeven_coupon < 0.0 {
        return Err(LoanpriceError::NumericalInstability {
            context: "solve_raroc_hurdle_coupon_analytic",
            message: format!("computed non-physical breakeven coupon {breakeven_coupon}"),
        });
    }

    let mut solved_spec = spec.clone();
    solved_spec.coupon_rate = breakeven_coupon;
    let raroc_breakdown = evaluate_raroc_analytic(&solved_spec)?;

    Ok(HurdlePricingResult {
        breakeven_coupon,
        credit_spread_over_ftp_bps: (breakeven_coupon - spec.funding_rate) * 10_000.0,
        achieved_raroc_after_tax: raroc_breakdown.raroc_after_tax,
        eva_residual: raroc_breakdown.eva,
        eir_at_hurdle: raroc_breakdown.eir_ear,
        iterations: 1,
        raroc_breakdown,
    })
}

/// Solve the break-even loan coupon `c*` across `mc_cfg.num_paths` correlated stochastic
/// rate/default paths using Common Random Numbers (CRN) and safeguarded Brent root-finding.
pub fn solve_raroc_hurdle_coupon_monte_carlo(
    spec: &LoanExposureSpec,
    mc_cfg: &StochasticRarocConfig,
    solver_cfg: RootSolverConfig,
) -> Result<HurdlePricingResult> {
    spec.validate()?;
    mc_cfg.validate()?;
    solver_cfg.validate()?;

    // Precompute deterministic CRN market paths once in parallel and allocate reusable workspace.
    let paths = simulate_raroc_market_paths(spec, mc_cfg)?;
    let mut ws = RarocEvalWorkspace::new(mc_cfg.num_paths, paths.horizon_months);

    let lo = 0.0_f64;
    let f_lo = evaluate_raroc_on_paths_ws(spec, mc_cfg, lo, &paths, &mut ws, false)?.eva;

    let mut hi = (spec.funding_rate.max(0.02) + 0.15).max(0.20);
    let mut f_hi = evaluate_raroc_on_paths_ws(spec, mc_cfg, hi, &paths, &mut ws, false)?.eva;
    while f_hi < 0.0 && hi < 5.0 {
        hi *= 2.0;
        f_hi = evaluate_raroc_on_paths_ws(spec, mc_cfg, hi, &paths, &mut ws, false)?.eva;
    }
    if (f_lo > 0.0 && f_hi > 0.0) || (f_lo < 0.0 && f_hi < 0.0) {
        return Err(LoanpriceError::BracketFailure {
            solver: "solve_raroc_hurdle_coupon_monte_carlo",
            a: lo,
            b: hi,
            fa: f_lo,
            fb: f_hi,
        });
    }

    let scaled_cfg = RootSolverConfig {
        tol_x: solver_cfg.tol_x,
        tol_f: (solver_cfg.tol_f * spec.drawn_principal).max(1e-12),
        max_iter: solver_cfg.max_iter,
    };

    let mut eval_error: Option<LoanpriceError> = None;
    let sol_res = brent_root(
        |c| match evaluate_raroc_on_paths_ws(spec, mc_cfg, c, &paths, &mut ws, false) {
            Ok(res) => res.eva,
            Err(e) => {
                eval_error = Some(e);
                f64::NAN
            }
        },
        lo,
        hi,
        scaled_cfg,
    );
    if let Some(e) = eval_error.take() {
        return Err(e);
    }
    let sol = sol_res?;

    let breakeven_coupon = sol.root;
    let raroc_breakdown =
        evaluate_raroc_on_paths_ws(spec, mc_cfg, breakeven_coupon, &paths, &mut ws, true)?;

    Ok(HurdlePricingResult {
        breakeven_coupon,
        credit_spread_over_ftp_bps: (breakeven_coupon - spec.funding_rate) * 10_000.0,
        achieved_raroc_after_tax: raroc_breakdown.raroc_after_tax,
        eva_residual: raroc_breakdown.eva,
        eir_at_hurdle: raroc_breakdown.eir_ear,
        iterations: sol.iterations,
        raroc_breakdown,
    })
}

/// Precomputed per-path stochastic credit loss weights and cross-path monthly discount/funding
/// expectation kernels for zero-allocation CRN hurdle solving.
struct SimulatedRarocPaths {
    horizon_months: usize,
    asset_correlation: f64,
    maturity_adjustment: f64,
    /// Flattened `[path * horizon + month]` incremental loss weight `D_{p,t} * dQ_{p,t} * LGD_{p,t}`.
    disc_loss_weights: Vec<f64>,
    /// Cross-path monthly survival-discounted weight `W_cf[m] = (1/N) sum_p D_{p,m} * S_{p,m} * dt`.
    mean_w_cf: Vec<f64>,
    /// Cross-path monthly funding-weighted discount `W_rf[m] = (1/N) sum_p D_{p,m} * S_{p,m} * dt * r^fund_{p,m}`.
    mean_w_rf: Vec<f64>,
    /// Mean annuity factor `(1/N) sum_p sum_t D_{p,t} * dt`.
    mean_annuity_factor: f64,
}

#[derive(Debug, Clone, Copy)]
struct CachedScheduleRisk {
    mean_loss: f64,
    mc_se_ann: f64,
    economic_capital: f64,
    var_loss: Option<f64>,
    es_loss: Option<f64>,
}

/// Reusable workspace buffers avoiding all heap allocations across Brent hurdle-solver iterations.
struct RarocEvalWorkspace {
    beg_bals: Vec<f64>,
    ead_buf: Vec<f64>,
    losses_buf: Vec<f64>,
    sort_buf: Vec<f64>,
    cached_fixed_schedule_risk: Option<CachedScheduleRisk>,
}

impl RarocEvalWorkspace {
    fn new(num_paths: usize, horizon: usize) -> Self {
        Self {
            beg_bals: vec![0.0_f64; horizon],
            ead_buf: vec![0.0_f64; horizon],
            losses_buf: vec![0.0_f64; num_paths],
            sort_buf: Vec::with_capacity(num_paths),
            cached_fixed_schedule_risk: None,
        }
    }
}

fn initial_short_rate(model: &ShortRateModel) -> Result<f64> {
    match model {
        ShortRateModel::Vasicek { r0, .. } | ShortRateModel::Cir { r0, .. } => Ok(*r0),
        ShortRateModel::HullWhite { initial_curve, .. } => initial_curve.zero_rate(1.0 / 12.0),
    }
}

fn simulate_raroc_market_paths(
    spec: &LoanExposureSpec,
    mc_cfg: &StochasticRarocConfig,
) -> Result<SimulatedRarocPaths> {
    let horizon = ((spec.maturity_years * 12.0).round() as usize).max(1);
    let dt = 1.0 / 12.0;
    let num_paths = mc_cfg.num_paths;

    let asset_correlation = match spec.asset_correlation_override {
        Some(rho) => rho,
        None => basel_asset_correlation(spec.pd, spec.exposure_class)?,
    };
    let maturity_adjustment =
        basel_maturity_adjustment(spec.pd, spec.maturity_years, spec.exposure_class)?;
    let p0_monthly = cdr_to_mdr(spec.pd)?;
    let z0_vasicek = normal_inv_cdf(p0_monthly)?;
    let sqrt_rho = asset_correlation.sqrt();
    let sqrt_1m_rho = (1.0 - asset_correlation).sqrt();
    let inv_sqrt_1m_rho = 1.0 / sqrt_1m_rho;
    let a_vas = z0_vasicek * inv_sqrt_1m_rho;
    let b_vas = sqrt_rho * inv_sqrt_1m_rho;
    let fj_k = if mc_cfg.use_frye_jacobs_lgd {
        let el0 = p0_monthly * spec.lgd;
        (z0_vasicek - normal_inv_cdf(el0)?) * inv_sqrt_1m_rho
    } else {
        0.0
    };
    let ftp_spread = spec.funding_rate - initial_short_rate(&mc_cfg.short_rate)?;

    let hw_shifts: Option<Vec<f64>> = match &mc_cfg.short_rate {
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

    let corr_rc = mc_cfg.corr_rate_credit;
    let sqrt_1m_corr2 = (1.0 - corr_rc * corr_rc).max(0.0).sqrt();
    let phi_c = mc_cfg.credit_ar1_phi;
    let sqrt_1m_phi2 = (1.0 - phi_c * phi_c).sqrt();

    // Fixed-size deterministic block reduction (64 paths/block):
    // 64x less RAM than storing full [num_paths x horizon] w_cf/w_rf grids while remaining
    // 100% bit-for-bit identical across ANY thread count (1, 2, 4, 8, 16+).
    const BLOCK_PATHS: usize = 64;
    let num_blocks = num_paths.div_ceil(BLOCK_PATHS);

    let default_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let num_threads = mc_cfg
        .num_threads
        .unwrap_or(default_threads)
        .min(num_blocks)
        .max(1);
    let base_blocks = num_blocks / num_threads;
    let rem_blocks = num_blocks % num_threads;

    let total_elems = num_paths * horizon;
    let mut disc_loss_weights = vec![0.0_f64; total_elems];
    let mut block_w_cf = vec![NeumaierAccumulator::new(); num_blocks * horizon];
    let mut block_w_rf = vec![NeumaierAccumulator::new(); num_blocks * horizon];
    let mut block_af = vec![NeumaierAccumulator::new(); num_blocks];

    let (r0_init, exp_k_const, vol_step_const) = match &mc_cfg.short_rate {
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

    let (model_kind, vas_theta, cir_kappa, cir_theta, cir_sigma) = match &mc_cfg.short_rate {
        ShortRateModel::Vasicek { theta, .. } => (0_u8, *theta, 0.0, 0.0, 0.0),
        ShortRateModel::Cir {
            kappa,
            theta,
            sigma,
            ..
        } => (1_u8, 0.0, *kappa, *theta, *sigma),
        ShortRateModel::HullWhite { .. } => (2_u8, 0.0, 0.0, 0.0, 0.0),
    };
    let one_m_exp_k = 1.0 - exp_k_const;
    let use_antithetic = mc_cfg.antithetic;
    let use_fj = mc_cfg.use_frye_jacobs_lgd;
    let fixed_lgd = spec.lgd;

    let worker_statuses: Vec<Result<()>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        let mut block_start = 0_usize;
        let hw_ref = hw_shifts.as_deref();
        let mut rem_lw = disc_loss_weights.as_mut_slice();
        let mut rem_bwcf = block_w_cf.as_mut_slice();
        let mut rem_bwrf = block_w_rf.as_mut_slice();
        let mut rem_baf = block_af.as_mut_slice();

        for t_idx in 0..num_threads {
            let n_blk = base_blocks + usize::from(t_idx < rem_blocks);
            let block_end = block_start + n_blk;
            let p_start = block_start * BLOCK_PATHS;
            let p_end = (block_end * BLOCK_PATHS).min(num_paths);
            let p_count = p_end - p_start;

            let (lw_slice, next_lw) = rem_lw.split_at_mut(p_count * horizon);
            let (bwcf_slice, next_bwcf) = rem_bwcf.split_at_mut(n_blk * horizon);
            let (bwrf_slice, next_bwrf) = rem_bwrf.split_at_mut(n_blk * horizon);
            let (baf_slice, next_baf) = rem_baf.split_at_mut(n_blk);
            rem_lw = next_lw;
            rem_bwcf = next_bwcf;
            rem_bwrf = next_bwrf;
            rem_baf = next_baf;

            handles.push(scope.spawn(move || -> Result<()> {
                for (local_b, af_blk) in baf_slice.iter_mut().enumerate().take(n_blk) {
                    let g_block = block_start + local_b;
                    let bp_start = g_block * BLOCK_PATHS;
                    let bp_end = (bp_start + BLOCK_PATHS).min(num_paths);
                    let blk_base = local_b * horizon;
                    let wcf_blk = &mut bwcf_slice[blk_base..blk_base + horizon];
                    let wrf_blk = &mut bwrf_slice[blk_base..blk_base + horizon];

                    if use_antithetic {
                        let mut p_idx = bp_start;
                        while p_idx < bp_end {
                            let local_a = p_idx - p_start;
                            let has_pair = p_idx + 1 < bp_end;
                            let stream_id = (p_idx / 2) as u64;
                            let mut rng = Xoshiro256PlusPlus::for_path(mc_cfg.seed, stream_id);
                            let y0 = rng.next_standard_normal();

                            let mut y_a = y0;
                            let mut r_a = r0_init;
                            let mut cum_a = NeumaierAccumulator::new();
                            let mut surv_a = 1.0_f64;
                            let mut af_a = NeumaierAccumulator::new();
                            let row_a = local_a * horizon;

                            let mut y_b = -y0;
                            let mut r_b = r0_init;
                            let mut cum_b = NeumaierAccumulator::new();
                            let mut surv_b = 1.0_f64;
                            let mut af_b = NeumaierAccumulator::new();
                            let row_b = (local_a + 1) * horizon;

                            for m in 0..horizon {
                                let z0 = rng.next_standard_normal();
                                let z1 = rng.next_standard_normal();
                                let eps_c = corr_rc * z0 + sqrt_1m_corr2 * z1;

                                // Path A (+z)
                                let r_ta = match model_kind {
                                    0 => {
                                        r_a = r_a * exp_k_const
                                            + vas_theta * one_m_exp_k
                                            + vol_step_const * z0;
                                        r_a
                                    }
                                    1 => {
                                        let rp = r_a.max(0.0);
                                        r_a = r_a
                                            + cir_kappa * (cir_theta - rp) * dt
                                            + cir_sigma * (rp * dt).sqrt() * z0;
                                        r_a.max(0.0)
                                    }
                                    _ => {
                                        r_a = r_a * exp_k_const + vol_step_const * z0;
                                        r_a + hw_ref.map_or(0.0, |v| v[m])
                                    }
                                };
                                cum_a.add(r_ta * dt);
                                let df_a = (-cum_a.sum()).exp();
                                af_a.add(df_a * dt);
                                y_a = phi_c * y_a + sqrt_1m_phi2 * eps_c;
                                let arg_a = a_vas - b_vas * y_a;
                                let mdr_a = normal_cdf(arg_a).clamp(0.0, 1.0 - 1e-12);
                                let lgd_a = if use_fj {
                                    if mdr_a <= 1e-15 {
                                        0.0
                                    } else if mdr_a >= 1.0 - 1e-15 {
                                        1.0
                                    } else {
                                        (normal_cdf(arg_a - fj_k) / mdr_a).clamp(0.0, 1.0)
                                    }
                                } else {
                                    fixed_lgd
                                };
                                let dq_a = surv_a * mdr_a;
                                surv_a *= 1.0 - mdr_a;
                                let w_cf_a = df_a * surv_a * dt;
                                lw_slice[row_a + m] = df_a * dq_a * lgd_a;
                                wcf_blk[m].add(w_cf_a);
                                wrf_blk[m].add(w_cf_a * (r_ta + ftp_spread));

                                // Path B (-z)
                                if has_pair {
                                    let r_tb = match model_kind {
                                        0 => {
                                            r_b = r_b * exp_k_const + vas_theta * one_m_exp_k
                                                - vol_step_const * z0;
                                            r_b
                                        }
                                        1 => {
                                            let rp = r_b.max(0.0);
                                            r_b = r_b + cir_kappa * (cir_theta - rp) * dt
                                                - cir_sigma * (rp * dt).sqrt() * z0;
                                            r_b.max(0.0)
                                        }
                                        _ => {
                                            r_b = r_b * exp_k_const - vol_step_const * z0;
                                            r_b + hw_ref.map_or(0.0, |v| v[m])
                                        }
                                    };
                                    cum_b.add(r_tb * dt);
                                    let df_b = (-cum_b.sum()).exp();
                                    af_b.add(df_b * dt);
                                    y_b = phi_c * y_b - sqrt_1m_phi2 * eps_c;
                                    let arg_b = a_vas - b_vas * y_b;
                                    let mdr_b = normal_cdf(arg_b).clamp(0.0, 1.0 - 1e-12);
                                    let lgd_b = if use_fj {
                                        if mdr_b <= 1e-15 {
                                            0.0
                                        } else if mdr_b >= 1.0 - 1e-15 {
                                            1.0
                                        } else {
                                            (normal_cdf(arg_b - fj_k) / mdr_b).clamp(0.0, 1.0)
                                        }
                                    } else {
                                        fixed_lgd
                                    };
                                    let dq_b = surv_b * mdr_b;
                                    surv_b *= 1.0 - mdr_b;
                                    let w_cf_b = df_b * surv_b * dt;
                                    lw_slice[row_b + m] = df_b * dq_b * lgd_b;
                                    wcf_blk[m].add(w_cf_b);
                                    wrf_blk[m].add(w_cf_b * (r_tb + ftp_spread));
                                }
                            }
                            af_blk.add(af_a.sum());
                            if has_pair {
                                af_blk.add(af_b.sum());
                            }
                            p_idx += 2;
                        }
                    } else {
                        for p_idx in bp_start..bp_end {
                            let local_p = p_idx - p_start;
                            let mut rng = Xoshiro256PlusPlus::for_path(mc_cfg.seed, p_idx as u64);

                            let mut y = rng.next_standard_normal();
                            let mut r_state = r0_init;
                            let mut cum_r_dt = NeumaierAccumulator::new();
                            let mut surv = 1.0_f64;
                            let mut path_af = NeumaierAccumulator::new();
                            let row_base = local_p * horizon;

                            for m in 0..horizon {
                                let z0 = rng.next_standard_normal();
                                let z1 = rng.next_standard_normal();
                                let eps_c = corr_rc * z0 + sqrt_1m_corr2 * z1;

                                let r_t = match model_kind {
                                    0 => {
                                        r_state = r_state * exp_k_const
                                            + vas_theta * one_m_exp_k
                                            + vol_step_const * z0;
                                        r_state
                                    }
                                    1 => {
                                        let r_pos = r_state.max(0.0);
                                        r_state = r_state
                                            + cir_kappa * (cir_theta - r_pos) * dt
                                            + cir_sigma * (r_pos * dt).sqrt() * z0;
                                        r_state.max(0.0)
                                    }
                                    _ => {
                                        r_state = r_state * exp_k_const + vol_step_const * z0;
                                        r_state + hw_ref.map_or(0.0, |v| v[m])
                                    }
                                };

                                cum_r_dt.add(r_t * dt);
                                let df_t = (-cum_r_dt.sum()).exp();
                                path_af.add(df_t * dt);

                                y = phi_c * y + sqrt_1m_phi2 * eps_c;
                                let arg = a_vas - b_vas * y;
                                let mdr_t = normal_cdf(arg).clamp(0.0, 1.0 - 1e-12);
                                let lgd_t = if use_fj {
                                    if mdr_t <= 1e-15 {
                                        0.0
                                    } else if mdr_t >= 1.0 - 1e-15 {
                                        1.0
                                    } else {
                                        (normal_cdf(arg - fj_k) / mdr_t).clamp(0.0, 1.0)
                                    }
                                } else {
                                    fixed_lgd
                                };

                                let dq_t = surv * mdr_t;
                                surv *= 1.0 - mdr_t;

                                let w_cf = df_t * surv * dt;
                                lw_slice[row_base + m] = df_t * dq_t * lgd_t;
                                wcf_blk[m].add(w_cf);
                                wrf_blk[m].add(w_cf * (r_t + ftp_spread));
                            }
                            af_blk.add(path_af.sum());
                        }
                    }
                }
                Ok(())
            }));
            block_start = block_end;
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            let joined = h.join().map_err(|_| LoanpriceError::NumericalInstability {
                context: "simulate_raroc_market_paths",
                message: "worker thread panicked during RAROC simulation".to_string(),
            });
            match joined {
                Ok(r) => out.push(r),
                Err(e) => out.push(Err(e)),
            }
        }
        out
    });

    for status in worker_statuses {
        status?;
    }

    // Deterministic block-order reduction (b = 0..num_blocks) guarantees bit-for-bit invariance across thread counts!
    let nf = num_paths as f64;
    let mut total_af = NeumaierAccumulator::new();
    for &b_acc in &block_af {
        total_af.merge(b_acc);
    }

    let mut w_cf_accs = vec![NeumaierAccumulator::new(); horizon];
    let mut w_rf_accs = vec![NeumaierAccumulator::new(); horizon];
    for b in 0..num_blocks {
        let base = b * horizon;
        for m in 0..horizon {
            w_cf_accs[m].merge(block_w_cf[base + m]);
            w_rf_accs[m].merge(block_w_rf[base + m]);
        }
    }
    let mean_w_cf: Vec<f64> = w_cf_accs.iter().map(|a| a.sum() / nf).collect();
    let mean_w_rf: Vec<f64> = w_rf_accs.iter().map(|a| a.sum() / nf).collect();

    Ok(SimulatedRarocPaths {
        horizon_months: horizon,
        asset_correlation,
        maturity_adjustment,
        disc_loss_weights,
        mean_w_cf,
        mean_w_rf,
        mean_annuity_factor: total_af.sum() / nf,
    })
}

fn fill_scheduled_beginning_balances(
    drawn_principal: f64,
    coupon_rate: f64,
    horizon_months: usize,
    amortization: LoanAmortization,
    balances_out: &mut [f64],
) {
    let mut bal = drawn_principal;
    let r_m = coupon_rate / 12.0;

    for (m, slot) in balances_out.iter_mut().enumerate().take(horizon_months) {
        *slot = bal;
        let rem = (horizon_months - m) as f64;
        let prin = if m + 1 == horizon_months {
            bal
        } else {
            match amortization {
                LoanAmortization::Bullet => 0.0,
                LoanAmortization::LinearPrincipal => drawn_principal / (horizon_months as f64),
                LoanAmortization::LevelPay => {
                    if r_m > 0.0 {
                        let denom = powi_m1(r_m, (horizon_months - m) as u32);
                        (bal * (r_m / denom)).min(bal)
                    } else {
                        bal / rem
                    }
                }
            }
        };
        bal = (bal - prin).max(0.0);
    }
}

fn scheduled_beginning_balances(
    drawn_principal: f64,
    coupon_rate: f64,
    horizon_months: usize,
    amortization: LoanAmortization,
) -> Vec<f64> {
    let mut balances = vec![0.0_f64; horizon_months];
    fill_scheduled_beginning_balances(
        drawn_principal,
        coupon_rate,
        horizon_months,
        amortization,
        &mut balances,
    );
    balances
}

fn evaluate_raroc_on_paths_ws(
    spec: &LoanExposureSpec,
    mc_cfg: &StochasticRarocConfig,
    coupon_rate: f64,
    paths: &SimulatedRarocPaths,
    ws: &mut RarocEvalWorkspace,
    compute_eir: bool,
) -> Result<RarocResult> {
    let num_paths = mc_cfg.num_paths;
    let horizon = paths.horizon_months;
    let af = paths.mean_annuity_factor;
    if !af.is_finite() || af <= 0.0 {
        return Err(LoanpriceError::NumericalInstability {
            context: "evaluate_raroc_on_paths",
            message: format!("invalid mean annuity factor {af}"),
        });
    }

    fill_scheduled_beginning_balances(
        spec.drawn_principal,
        coupon_rate,
        horizon,
        spec.amortization,
        &mut ws.beg_bals,
    );
    let undrawn_ead = spec.ccf * spec.undrawn_commitment;
    for m in 0..horizon {
        ws.ead_buf[m] = ws.beg_bals[m] + undrawn_ead;
    }

    let schedule_is_coupon_invariant = !matches!(spec.amortization, LoanAmortization::LevelPay);

    let risk = if let (true, Some(cached)) =
        (schedule_is_coupon_invariant, ws.cached_fixed_schedule_risk)
    {
        cached
    } else {
        // Compute per-path discounted loss via 4x-unrolled dot product (parallelized for large grids).
        let total_ops = num_paths * horizon;
        let default_threads = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let num_threads = mc_cfg
            .num_threads
            .unwrap_or(default_threads)
            .min(num_paths)
            .max(1);

        if num_threads > 1 && total_ops >= 2_000_000 {
            let base_chunk = num_paths / num_threads;
            let remainder = num_paths % num_threads;
            let ead_ref = &ws.ead_buf[..horizon];
            let lw_all = &paths.disc_loss_weights;
            let mut rem_losses = ws.losses_buf.as_mut_slice();
            thread::scope(|scope| {
                let mut start = 0_usize;
                for t_idx in 0..num_threads {
                    let chunk_len = base_chunk + usize::from(t_idx < remainder);
                    let (out_slice, next_out) = rem_losses.split_at_mut(chunk_len);
                    rem_losses = next_out;
                    let lw_slice = &lw_all[start * horizon..(start + chunk_len) * horizon];
                    scope.spawn(move || {
                        for (i, slot) in out_slice.iter_mut().enumerate() {
                            let row = &lw_slice[i * horizon..(i + 1) * horizon];
                            *slot = dot_unrolled4_raw(row, ead_ref);
                        }
                    });
                    start += chunk_len;
                }
            });
        } else {
            let ead_ref = &ws.ead_buf[..horizon];
            for (p, slot) in ws.losses_buf.iter_mut().enumerate() {
                let row = &paths.disc_loss_weights[p * horizon..(p + 1) * horizon];
                *slot = dot_unrolled4_raw(row, ead_ref);
            }
        }

        let mut loss_stats = WelfordStats::new();
        for &l_val in &ws.losses_buf {
            loss_stats.push(l_val);
        }
        let mean_loss = loss_stats.mean();
        let mc_se_ann = loss_stats.std_error() / af;

        let (economic_capital, var_loss, es_loss) = match mc_cfg.ec_method {
            EconomicCapitalMethod::BaselIrbAsrf { confidence } => {
                let mut s_tmp = spec.clone();
                s_tmp.confidence_level = confidence;
                let cap = basel_irb_capital(&s_tmp)?;
                let (v, es) = var_and_expected_shortfall_with_scratch(
                    &ws.losses_buf,
                    &mut ws.sort_buf,
                    confidence,
                )?;
                (cap.economic_capital, Some(v), Some(es))
            }
            EconomicCapitalMethod::MonteCarloVar { confidence } => {
                let (v, es) = var_and_expected_shortfall_with_scratch(
                    &ws.losses_buf,
                    &mut ws.sort_buf,
                    confidence,
                )?;
                ((v - mean_loss).max(0.0), Some(v), Some(es))
            }
            EconomicCapitalMethod::MonteCarloExpectedShortfall { confidence } => {
                let (v, es) = var_and_expected_shortfall_with_scratch(
                    &ws.losses_buf,
                    &mut ws.sort_buf,
                    confidence,
                )?;
                ((es - mean_loss).max(0.0), Some(v), Some(es))
            }
        };

        let computed = CachedScheduleRisk {
            mean_loss,
            mc_se_ann,
            economic_capital,
            var_loss,
            es_loss,
        };
        if schedule_is_coupon_invariant {
            ws.cached_fixed_schedule_risk = Some(computed);
        }
        computed
    };

    let CachedScheduleRisk {
        mean_loss: mean_pv_loss,
        mc_se_ann,
        economic_capital,
        var_loss,
        es_loss,
    } = risk;

    if economic_capital <= 0.0 {
        return Err(LoanpriceError::NumericalInstability {
            context: "evaluate_raroc_monte_carlo",
            message: "economic capital evaluated to zero; cannot compute RAROC".to_string(),
        });
    }

    // Exact cross-path PV expectations via 4x-unrolled dot products against pre-reduced monthly kernels
    let bals = &ws.beg_bals[..horizon];
    let eads = &ws.ead_buf[..horizon];
    let w_cf = &paths.mean_w_cf[..horizon];
    let w_rf = &paths.mean_w_rf[..horizon];

    let pv_bal_wcf = dot_unrolled4_raw(w_cf, bals);
    let pv_ead_wcf = dot_unrolled4_raw(w_cf, eads);
    let sum_wcf = crate::linalg::sum_unrolled4(w_cf);
    let pv_fund_mean = dot_unrolled4_raw(w_rf, bals);

    let pv_int_mean = coupon_rate * pv_bal_wcf;
    let pv_fee_mean = spec.origination_fee_rate * pv_bal_wcf
        + (spec.commitment_fee_rate * spec.undrawn_commitment) * sum_wcf;
    let pv_op_mean = spec.operating_cost_rate * pv_ead_wcf + spec.fixed_operating_cost * sum_wcf;

    let interest_income = pv_int_mean / af;
    let fee_income = pv_fee_mean / af;
    let funding_cost = pv_fund_mean / af;
    let operating_cost = pv_op_mean / af;
    let expected_loss = mean_pv_loss / af;
    let capital_return = spec.capital_return_rate * economic_capital;

    let pre_tax_net_income = interest_income + fee_income + capital_return
        - funding_cost
        - operating_cost
        - expected_loss;
    let after_tax_net_income = (1.0 - spec.tax_rate) * pre_tax_net_income;
    let raroc_pre_tax = pre_tax_net_income / economic_capital;
    let raroc_after_tax = after_tax_net_income / economic_capital;
    let eva = after_tax_net_income - spec.hurdle_rate * economic_capital;
    let eir_ear = if compute_eir {
        compute_facility_eir_from_bals(spec, coupon_rate, bals)
    } else {
        None
    };

    Ok(RarocResult {
        ead: spec.ead(),
        interest_income,
        fee_income,
        capital_return,
        funding_cost,
        operating_cost,
        expected_loss,
        pre_tax_net_income,
        after_tax_net_income,
        economic_capital,
        asset_correlation: paths.asset_correlation,
        maturity_adjustment: paths.maturity_adjustment,
        raroc_pre_tax,
        raroc_after_tax,
        eva,
        eir_ear,
        var_loss,
        es_loss,
        mc_std_error: Some(mc_se_ann),
    })
}

fn compute_facility_eir_from_bals(
    spec: &LoanExposureSpec,
    coupon_rate: f64,
    bals: &[f64],
) -> Option<f64> {
    let horizon = bals.len();
    let r_m = coupon_rate / 12.0;
    let mut cfs = Vec::with_capacity(horizon);
    for m in 0..horizon {
        let beg = bals[m];
        let next = if m + 1 < horizon { bals[m + 1] } else { 0.0 };
        let prin = (beg - next).max(0.0);
        let interest = beg * r_m;
        cfs.push(prin + interest);
    }
    solve_loan_eir(
        spec.drawn_principal,
        spec.origination_fee_rate,
        spec.transaction_cost,
        &cfs,
        RootSolverConfig::default(),
    )
    .ok()
    .map(|res| res.effective_annual_rate)
}

fn compute_facility_eir(spec: &LoanExposureSpec, coupon_rate: f64) -> Option<f64> {
    let horizon = ((spec.maturity_years * 12.0).round() as usize).max(1);
    let bals = scheduled_beginning_balances(
        spec.drawn_principal,
        coupon_rate,
        horizon,
        spec.amortization,
    );
    compute_facility_eir_from_bals(spec, coupon_rate, &bals)
}
