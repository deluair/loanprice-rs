//! Underlying collateral pool specification and monthly cash-flow projection engine:
//! PSA/CPR prepayment, SDA/CDR default, and lag-adjusted LGD recovery pipeline
//! (see `docs/MATH_SPEC.md`, Section 2; Fabozzi & Kothari 2008).

use crate::error::{LoanpriceError, Result};
use crate::linalg::{normal_cdf, normal_inv_cdf, NeumaierAccumulator};

/// Gross interest coupon specification for the collateral pool.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoolCouponSpec {
    /// Fixed annual weighted-average coupon (WAC) as a decimal (e.g., `0.0675`).
    Fixed {
        /// Annualized gross WAC.
        annual_wac: f64,
    },
    /// Floating annual coupon `clamp(index_rate + spread, floor, cap)`.
    Floating {
        /// Annual spread over reference index (e.g., `0.0375` for SOFR + 375 bps).
        spread: f64,
        /// Contractual index/coupon floor as a decimal.
        floor: f64,
        /// Optional contractual coupon cap as a decimal.
        cap: Option<f64>,
    },
}

/// Principal amortization profile of the underlying collateral loans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmortizationType {
    /// Standard level-pay fully amortizing fixed/variable mortgage schedule.
    LevelPay,
    /// Interest-only for `io_months`, then level-pay amortizing over remaining term.
    InterestOnlyThenAmortizing {
        /// Number of initial interest-only months.
        io_months: u32,
    },
    /// Interest-only until maturity with 100% balloon principal at month `remaining_term_months`
    /// (typical of leveraged corporate CLO loans).
    Bullet,
}

/// Voluntary prepayment speed model converting seasoning/rates to monthly SMM.
#[derive(Debug, Clone, PartialEq)]
pub enum PrepaymentModel {
    /// Constant annualized Conditional Prepayment Rate `CPR in [0, 1)`.
    ConstantCpr(f64),
    /// Public Securities Association (PSA) ramp benchmark (`multiplier = 1.0` => 100% PSA).
    Psa {
        /// PSA speed multiplier (e.g., `1.0` for 100% PSA, `1.5` for 150% PSA).
        multiplier: f64,
        /// Ramp duration in seasoning months (standard `30`).
        ramp_months: u32,
        /// Terminal 100% PSA annualized CPR (standard `0.06`).
        peak_cpr: f64,
    },
    /// Explicit monthly annualized CPR schedule (last entry held flat if shorter than horizon).
    VectorCpr(Vec<f64>),
    /// Richard–Roll / Fabozzi refinancing incentive S-curve with pool-factor burnout.
    RefinanceBurnout {
        /// Baseline turnover CPR as a decimal (e.g., `0.04`).
        base_cpr: f64,
        /// Asymptotic maximum refinancing CPR as a decimal (e.g., `0.45`).
        max_cpr: f64,
        /// Incentive midpoint `mu` in decimal rate units (e.g., `0.0075` = 75 bps).
        refi_midpoint: f64,
        /// Logistic steepness `gamma > 0` (e.g., `120.0`).
        refi_sensitivity: f64,
        /// Pool-factor burnout exponent `lambda_bo >= 0`.
        burnout_exponent: f64,
    },
}

/// Credit default hazard model converting seasoning/factors to monthly MDR.
#[derive(Debug, Clone, PartialEq)]
pub enum DefaultModel {
    /// Constant annualized Constant Default Rate `CDR in [0, 1)`.
    ConstantCdr(f64),
    /// Standard Default Assumption (SDA) curve (`multiplier = 1.0` => 100% SDA).
    Sda {
        /// SDA speed multiplier (e.g., `1.0` for 100% SDA, `2.0` for 200% SDA).
        multiplier: f64,
    },
    /// Explicit monthly annualized CDR schedule.
    VectorCdr(Vec<f64>),
    /// Vasicek systematic factor-conditioned default model preserving exact unconditional CDR.
    VasicekDynamic {
        /// Unconditional annualized CDR `in (0, 1)`.
        base_cdr: f64,
        /// Asset correlation `rho_c in (0, 1)`.
        asset_correlation: f64,
    },
}

/// Recovery severity and liquidation timing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RecoveryModel {
    /// Fixed Loss Given Default `lgd in [0, 1]` with `lag_months` liquidation lag.
    FixedLgd {
        /// Loss Given Default (`1 - recovery_rate`).
        lgd: f64,
        /// Recovery cash-inflow lag in months (`0` for immediate recovery).
        lag_months: u32,
    },
    /// Frye–Jacobs (2012) systematic-factor correlated LGD preserving exact unconditional EL.
    FryeJacobsLgd {
        /// Unconditional monthly default probability `p0 in (0, 1)`.
        unconditional_mdr: f64,
        /// Unconditional LGD `in (0, 1)`.
        unconditional_lgd: f64,
        /// Asset correlation `rho_c in (0, 1)`.
        asset_correlation: f64,
        /// Recovery cash-inflow lag in months.
        lag_months: u32,
    },
}

/// Disposition policy for defaults still inside the recovery lag queue at scheduled maturity `T`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TerminalRecoveryPolicy {
    /// Extend waterfall horizon to `T + lag_months` to collect all queued recoveries cleanly.
    CollectPostMaturity,
    /// Terminate strictly at month `T`, settling queued expected recoveries at `settlement_factor`.
    SettleAtMaturity {
        /// Fraction of queued expected recovery collected at maturity (`1.0` = par of expected recovery).
        settlement_factor: f64,
    },
}

/// Complete collateral pool specification for RMBS or CLO cash-flow projection.
#[derive(Debug, Clone, PartialEq)]
pub struct CollateralPoolSpec {
    /// Initial performing par balance `B_0 > 0`.
    pub initial_balance: f64,
    /// Gross collateral interest rate specification.
    pub coupon: PoolCouponSpec,
    /// Annual servicing fee rate accrued on beginning performing balance (e.g., `0.0025`).
    pub servicing_fee_rate: f64,
    /// Annual trustee/administration fee rate accrued on beginning performing balance (e.g., `0.0005`).
    pub trustee_fee_rate: f64,
    /// Original contractual loan term in months (e.g., `360`).
    pub original_term_months: u32,
    /// Remaining contractual maturity WAM in months (e.g., `360`).
    pub remaining_term_months: u32,
    /// Initial weighted-average loan age WALA in months (e.g., `0`).
    pub seasoning_months: u32,
    /// Principal amortization profile.
    pub amortization: AmortizationType,
    /// Voluntary prepayment speed model.
    pub prepayment: PrepaymentModel,
    /// Credit default hazard model.
    pub default_model: DefaultModel,
    /// Recovery severity and lag model.
    pub recovery: RecoveryModel,
    /// Disposition policy for pipeline recoveries at maturity.
    pub terminal_recovery: TerminalRecoveryPolicy,
}

impl CollateralPoolSpec {
    /// Validate all collateral pool parameters and bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.initial_balance.is_finite() || self.initial_balance <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "initial_balance",
                format!(
                    "initial_balance must be finite and positive, got {}",
                    self.initial_balance
                ),
            ));
        }
        if self.remaining_term_months == 0 {
            return Err(LoanpriceError::invalid_input(
                "remaining_term_months",
                "remaining_term_months must be positive",
            ));
        }
        if self.original_term_months < self.remaining_term_months {
            return Err(LoanpriceError::invalid_input(
                "original_term_months",
                "original_term_months must be >= remaining_term_months",
            ));
        }
        if !self.servicing_fee_rate.is_finite() || self.servicing_fee_rate < 0.0 {
            return Err(LoanpriceError::invalid_input(
                "servicing_fee_rate",
                "servicing_fee_rate must be finite and non-negative",
            ));
        }
        if !self.trustee_fee_rate.is_finite() || self.trustee_fee_rate < 0.0 {
            return Err(LoanpriceError::invalid_input(
                "trustee_fee_rate",
                "trustee_fee_rate must be finite and non-negative",
            ));
        }
        match self.coupon {
            PoolCouponSpec::Fixed { annual_wac } => {
                if !annual_wac.is_finite() || annual_wac < 0.0 {
                    return Err(LoanpriceError::invalid_input(
                        "annual_wac",
                        "annual_wac must be finite and non-negative",
                    ));
                }
            }
            PoolCouponSpec::Floating { spread, floor, cap } => {
                if !spread.is_finite() || !floor.is_finite() {
                    return Err(LoanpriceError::invalid_input(
                        "coupon",
                        "floating coupon spread and floor must be finite",
                    ));
                }
                if let Some(c) = cap {
                    if !c.is_finite() || c < floor {
                        return Err(LoanpriceError::invalid_input(
                            "cap",
                            "floating coupon cap must be finite and >= floor",
                        ));
                    }
                }
            }
        }
        match &self.prepayment {
            PrepaymentModel::ConstantCpr(cpr) => {
                if !cpr.is_finite() || *cpr < 0.0 || *cpr >= 1.0 {
                    return Err(LoanpriceError::invalid_input(
                        "prepayment",
                        "ConstantCpr must lie in [0, 1)",
                    ));
                }
            }
            PrepaymentModel::Psa {
                multiplier,
                ramp_months,
                peak_cpr,
            } => {
                if !multiplier.is_finite() || *multiplier < 0.0 || *ramp_months == 0 {
                    return Err(LoanpriceError::invalid_input(
                        "prepayment",
                        "PSA multiplier must be non-negative and ramp_months > 0",
                    ));
                }
                if !peak_cpr.is_finite() || *peak_cpr < 0.0 || *peak_cpr >= 1.0 {
                    return Err(LoanpriceError::invalid_input(
                        "peak_cpr",
                        "PSA peak_cpr must lie in [0, 1)",
                    ));
                }
            }
            PrepaymentModel::VectorCpr(vec) => {
                if vec.is_empty() || vec.iter().any(|c| !c.is_finite() || *c < 0.0 || *c >= 1.0) {
                    return Err(LoanpriceError::invalid_input(
                        "prepayment",
                        "VectorCpr must be non-empty with all entries in [0, 1)",
                    ));
                }
            }
            PrepaymentModel::RefinanceBurnout {
                base_cpr,
                max_cpr,
                refi_midpoint,
                refi_sensitivity,
                burnout_exponent,
            } => {
                if !base_cpr.is_finite()
                    || !max_cpr.is_finite()
                    || !refi_midpoint.is_finite()
                    || !refi_sensitivity.is_finite()
                    || !burnout_exponent.is_finite()
                    || *base_cpr < 0.0
                    || *max_cpr < *base_cpr
                    || *max_cpr >= 1.0
                    || *refi_sensitivity <= 0.0
                    || *burnout_exponent < 0.0
                {
                    return Err(LoanpriceError::invalid_input(
                        "prepayment",
                        "invalid RefinanceBurnout parameters",
                    ));
                }
            }
        }
        match &self.default_model {
            DefaultModel::ConstantCdr(cdr) => {
                if !cdr.is_finite() || *cdr < 0.0 || *cdr >= 1.0 {
                    return Err(LoanpriceError::invalid_input(
                        "default_model",
                        "ConstantCdr must lie in [0, 1)",
                    ));
                }
            }
            DefaultModel::Sda { multiplier } => {
                if !multiplier.is_finite() || *multiplier < 0.0 {
                    return Err(LoanpriceError::invalid_input(
                        "default_model",
                        "SDA multiplier must be finite and non-negative",
                    ));
                }
            }
            DefaultModel::VectorCdr(vec) => {
                if vec.is_empty() || vec.iter().any(|d| !d.is_finite() || *d < 0.0 || *d >= 1.0) {
                    return Err(LoanpriceError::invalid_input(
                        "default_model",
                        "VectorCdr must be non-empty with all entries in [0, 1)",
                    ));
                }
            }
            DefaultModel::VasicekDynamic {
                base_cdr,
                asset_correlation,
            } => {
                if !base_cdr.is_finite()
                    || *base_cdr <= 0.0
                    || *base_cdr >= 1.0
                    || !asset_correlation.is_finite()
                    || *asset_correlation <= 0.0
                    || *asset_correlation >= 1.0
                {
                    return Err(LoanpriceError::invalid_input(
                        "default_model",
                        "VasicekDynamic requires base_cdr and asset_correlation strictly in (0, 1)",
                    ));
                }
            }
        }
        match self.recovery {
            RecoveryModel::FixedLgd { lgd, .. } => {
                if !lgd.is_finite() || !(0.0..=1.0).contains(&lgd) {
                    return Err(LoanpriceError::invalid_input(
                        "lgd",
                        "FixedLgd lgd must lie in [0, 1]",
                    ));
                }
            }
            RecoveryModel::FryeJacobsLgd {
                unconditional_mdr,
                unconditional_lgd,
                asset_correlation,
                ..
            } => {
                if !unconditional_mdr.is_finite()
                    || unconditional_mdr <= 0.0
                    || unconditional_mdr >= 1.0
                    || !unconditional_lgd.is_finite()
                    || unconditional_lgd <= 0.0
                    || unconditional_lgd >= 1.0
                    || !asset_correlation.is_finite()
                    || asset_correlation <= 0.0
                    || asset_correlation >= 1.0
                {
                    return Err(LoanpriceError::invalid_input(
                        "recovery",
                        "FryeJacobsLgd parameters must lie strictly in (0, 1)",
                    ));
                }
            }
        }
        if let TerminalRecoveryPolicy::SettleAtMaturity { settlement_factor } =
            self.terminal_recovery
        {
            if !settlement_factor.is_finite() || !(0.0..=1.0).contains(&settlement_factor) {
                return Err(LoanpriceError::invalid_input(
                    "settlement_factor",
                    "settlement_factor must lie in [0, 1]",
                ));
            }
        }
        Ok(())
    }

    /// Return the configured recovery lag in months.
    pub const fn recovery_lag_months(&self) -> u32 {
        match self.recovery {
            RecoveryModel::FixedLgd { lag_months, .. }
            | RecoveryModel::FryeJacobsLgd { lag_months, .. } => lag_months,
        }
    }

    /// Total projection horizon `T_end` accounting for terminal recovery policy.
    pub const fn total_horizon_months(&self) -> u32 {
        match self.terminal_recovery {
            TerminalRecoveryPolicy::CollectPostMaturity => {
                self.remaining_term_months + self.recovery_lag_months()
            }
            TerminalRecoveryPolicy::SettleAtMaturity { .. } => self.remaining_term_months,
        }
    }
}

/// Exact single-month collateral cash-flow record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollateralPeriodCashFlow {
    /// 1-based payment period index.
    pub period: u32,
    /// Pool seasoning age `WALA + period`.
    pub seasoning_age: u32,
    /// Performing balance at start of month `B_{t-1}`.
    pub beginning_balance: f64,
    /// Realized Single Monthly Mortality rate `SMM_t`.
    pub smm: f64,
    /// Realized Monthly Default Rate `MDR_t`.
    pub mdr: f64,
    /// Realized Loss Given Default `LGD_t` assigned to defaults occurring in month `t`.
    pub lgd: f64,
    /// Newly defaulted collateral principal `D_t = B_{t-1} * MDR_t`.
    pub default_amount: f64,
    /// Surviving non-defaulted collateral balance `B_surv = B_{t-1} - D_t`.
    pub surviving_balance: f64,
    /// Gross collateral interest collected on `B_surv`.
    pub gross_interest: f64,
    /// Senior servicing fee accrued on `B_{t-1}`.
    pub servicing_fee: f64,
    /// Senior trustee/administrative fee accrued on `B_{t-1}`.
    pub trustee_fee: f64,
    /// Scheduled amortization principal `P_sched`.
    pub scheduled_principal: f64,
    /// Voluntary prepayment principal `P_prep`.
    pub prepayment_principal: f64,
    /// Lagged recovery cash inflow received in month `t` from defaults in month `t - L`.
    pub recovery_inflow: f64,
    /// Liquidation loss recognized in month `t` upon resolution of defaults from month `t - L`.
    pub realized_loss: f64,
    /// Total principal proceeds entering the waterfall: `P_sched + P_prep + R_t`.
    pub total_principal_proceeds: f64,
    /// Performing balance at end of month `B_t`.
    pub ending_balance: f64,
    /// Total defaulted par still pending in the recovery lag queue `Q_par`.
    pub pipeline_default_par: f64,
    /// Expected future recovery value pending in the recovery lag queue `Q_rec`.
    pub pipeline_expected_recovery: f64,
}

/// Complete collateral schedule and lifetime balance conservation summary.
#[derive(Debug, Clone, PartialEq)]
pub struct CollateralSchedule {
    /// Monthly collateral cash flows from period `1` to `T_end`.
    pub periods: Vec<CollateralPeriodCashFlow>,
    /// Cumulative gross collateral interest collected.
    pub total_interest: f64,
    /// Cumulative scheduled principal collected.
    pub total_scheduled_principal: f64,
    /// Cumulative voluntary prepayments collected.
    pub total_prepayments: f64,
    /// Cumulative defaulted collateral par.
    pub total_defaults: f64,
    /// Cumulative recovery cash inflows received.
    pub total_recoveries: f64,
    /// Cumulative realized liquidation losses.
    pub total_realized_losses: f64,
    /// Absolute lifetime balance conservation residual `|B_0 - (B_end + Q_end + sum(P + R + Loss))|`.
    pub balance_conservation_error: f64,
}

/// Convert annualized CPR `in [0, 1)` to Single Monthly Mortality `SMM = -expm1(ln(1 - CPR) / 12)`.
pub fn cpr_to_smm(cpr: f64) -> Result<f64> {
    if !cpr.is_finite() || !(0.0..1.0).contains(&cpr) {
        return Err(LoanpriceError::invalid_input(
            "cpr",
            format!("CPR must lie in [0, 1), got {cpr}"),
        ));
    }
    Ok(-((-cpr).ln_1p() / 12.0).exp_m1())
}

/// Convert Single Monthly Mortality `SMM in [0, 1)` to annualized CPR.
pub fn smm_to_cpr(smm: f64) -> Result<f64> {
    if !smm.is_finite() || !(0.0..1.0).contains(&smm) {
        return Err(LoanpriceError::invalid_input(
            "smm",
            format!("SMM must lie in [0, 1), got {smm}"),
        ));
    }
    Ok(-(12.0 * (-smm).ln_1p()).exp_m1())
}

/// Convert annualized CDR `in [0, 1)` to Monthly Default Rate `MDR = -expm1(ln(1 - CDR) / 12)`.
pub fn cdr_to_mdr(cdr: f64) -> Result<f64> {
    if !cdr.is_finite() || !(0.0..1.0).contains(&cdr) {
        return Err(LoanpriceError::invalid_input(
            "cdr",
            format!("CDR must lie in [0, 1), got {cdr}"),
        ));
    }
    Ok(-((-cdr).ln_1p() / 12.0).exp_m1())
}

/// Convert Monthly Default Rate `MDR in [0, 1)` to annualized CDR.
pub fn mdr_to_cdr(mdr: f64) -> Result<f64> {
    if !mdr.is_finite() || !(0.0..1.0).contains(&mdr) {
        return Err(LoanpriceError::invalid_input(
            "mdr",
            format!("MDR must lie in [0, 1), got {mdr}"),
        ));
    }
    Ok(-(12.0 * (-mdr).ln_1p()).exp_m1())
}

/// Evaluate annualized PSA CPR at `seasoning_month >= 1`.
pub fn psa_cpr(
    seasoning_month: u32,
    multiplier: f64,
    ramp_months: u32,
    peak_cpr: f64,
) -> Result<f64> {
    if seasoning_month == 0 || ramp_months == 0 {
        return Err(LoanpriceError::invalid_input(
            "seasoning_month",
            "seasoning_month and ramp_months must be positive",
        ));
    }
    if !multiplier.is_finite()
        || multiplier < 0.0
        || !peak_cpr.is_finite()
        || !(0.0..1.0).contains(&peak_cpr)
    {
        return Err(LoanpriceError::invalid_input(
            "psa",
            "invalid PSA multiplier or peak_cpr",
        ));
    }
    let ramp = (f64::from(seasoning_month) / f64::from(ramp_months)).min(1.0);
    Ok((multiplier * peak_cpr * ramp).min(1.0 - 1e-12))
}

/// Evaluate annualized Standard Default Assumption (SDA) CDR at `seasoning_month >= 1`.
pub fn sda_cdr(seasoning_month: u32, multiplier: f64) -> Result<f64> {
    if seasoning_month == 0 {
        return Err(LoanpriceError::invalid_input(
            "seasoning_month",
            "seasoning_month must be positive",
        ));
    }
    if !multiplier.is_finite() || multiplier < 0.0 {
        return Err(LoanpriceError::invalid_input(
            "multiplier",
            "SDA multiplier must be finite and non-negative",
        ));
    }
    let base_100 = if seasoning_month <= 30 {
        0.0002 * f64::from(seasoning_month)
    } else if seasoning_month <= 60 {
        0.0060
    } else if seasoning_month <= 120 {
        0.0060 - 0.000_095 * f64::from(seasoning_month - 60)
    } else {
        0.0003
    };
    Ok((multiplier * base_100).min(1.0 - 1e-12))
}

/// Evaluate Vasicek single-factor conditional Monthly Default Rate `MDR(Y)` given
/// unconditional monthly default probability `p0 in (0, 1)`, asset correlation `rho in (0, 1)`,
/// and systematic economic health factor `Y ~ N(0, 1)` (higher `Y` = healthier economy, lower MDR).
pub fn vasicek_conditional_mdr(
    unconditional_mdr: f64,
    asset_correlation: f64,
    credit_factor: f64,
) -> Result<f64> {
    if !unconditional_mdr.is_finite() || unconditional_mdr <= 0.0 || unconditional_mdr >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "unconditional_mdr",
            format!("unconditional_mdr must lie in (0, 1), got {unconditional_mdr}"),
        ));
    }
    if !asset_correlation.is_finite() || asset_correlation <= 0.0 || asset_correlation >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "asset_correlation",
            format!("asset_correlation must lie in (0, 1), got {asset_correlation}"),
        ));
    }
    if !credit_factor.is_finite() {
        return Err(LoanpriceError::invalid_input(
            "credit_factor",
            "credit_factor must be finite",
        ));
    }
    let z0 = normal_inv_cdf(unconditional_mdr)?;
    let arg = (z0 - asset_correlation.sqrt() * credit_factor) / (1.0 - asset_correlation).sqrt();
    Ok(normal_cdf(arg).clamp(0.0, 1.0 - 1e-12))
}

/// Evaluate Frye–Jacobs (2012) systematic-factor correlated LGD preserving exact
/// unconditional expected loss `E[MDR(Y) * LGD(Y)] = p0 * LGD_0`.
pub fn frye_jacobs_lgd(
    unconditional_mdr: f64,
    unconditional_lgd: f64,
    asset_correlation: f64,
    conditional_mdr: f64,
) -> Result<f64> {
    if !unconditional_mdr.is_finite() || unconditional_mdr <= 0.0 || unconditional_mdr >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "unconditional_mdr",
            "unconditional_mdr must lie in (0, 1)",
        ));
    }
    if !unconditional_lgd.is_finite() || unconditional_lgd <= 0.0 || unconditional_lgd >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "unconditional_lgd",
            "unconditional_lgd must lie in (0, 1)",
        ));
    }
    if !asset_correlation.is_finite() || asset_correlation <= 0.0 || asset_correlation >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "asset_correlation",
            "asset_correlation must lie in (0, 1)",
        ));
    }
    if !conditional_mdr.is_finite() || !(0.0..=1.0).contains(&conditional_mdr) {
        return Err(LoanpriceError::invalid_input(
            "conditional_mdr",
            "conditional_mdr must lie in [0, 1]",
        ));
    }
    if conditional_mdr <= 1e-15 {
        return Ok(0.0);
    }
    if conditional_mdr >= 1.0 - 1e-15 {
        return Ok(1.0);
    }
    let el0 = unconditional_mdr * unconditional_lgd;
    let k = (normal_inv_cdf(unconditional_mdr)? - normal_inv_cdf(el0)?)
        / (1.0 - asset_correlation).sqrt();
    let z_mdr = normal_inv_cdf(conditional_mdr)?;
    Ok((normal_cdf(z_mdr - k) / conditional_mdr).clamp(0.0, 1.0))
}

/// Evaluate gross annualized collateral coupon at period index `period_idx` (0-based).
pub(crate) fn pool_annual_wac(
    coupon: PoolCouponSpec,
    index_rates: Option<&[f64]>,
    period_idx: usize,
) -> Result<f64> {
    match coupon {
        PoolCouponSpec::Fixed { annual_wac } => Ok(annual_wac),
        PoolCouponSpec::Floating { spread, floor, cap } => {
            let idx_rate = match index_rates {
                Some(rates) => {
                    if rates.is_empty() {
                        return Err(LoanpriceError::invalid_input(
                            "index_rates",
                            "index_rates must not be empty when provided",
                        ));
                    }
                    let r = rates[period_idx.min(rates.len() - 1)];
                    if !r.is_finite() {
                        return Err(LoanpriceError::invalid_input(
                            "index_rates",
                            "index_rates contains non-finite value",
                        ));
                    }
                    r
                }
                None => 0.0,
            };
            let mut rate = (idx_rate + spread).max(floor);
            if let Some(c) = cap {
                rate = rate.min(c);
            }
            Ok(rate.max(0.0))
        }
    }
}

/// Project deterministic monthly collateral cash flows over `1..=T_end`.
pub fn project_collateral_pool(
    spec: &CollateralPoolSpec,
    index_rates: Option<&[f64]>,
) -> Result<CollateralSchedule> {
    spec.validate()?;
    project_collateral_internal(spec, index_rates, None, None, None)
}

/// Project path-dependent collateral cash flows given simulated monthly index rates,
/// refinancing rates, systematic credit factors, and prepayment shocks.
pub fn project_collateral_pool_stochastic(
    spec: &CollateralPoolSpec,
    index_rates: &[f64],
    refi_rates: &[f64],
    credit_factors: &[f64],
    prepay_shocks: &[f64],
) -> Result<CollateralSchedule> {
    spec.validate()?;
    let min_len = spec.remaining_term_months as usize;
    for (name, slice) in [
        ("index_rates", index_rates),
        ("refi_rates", refi_rates),
        ("credit_factors", credit_factors),
        ("prepay_shocks", prepay_shocks),
    ] {
        if slice.len() < min_len {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("{name} length >= {min_len}"),
                actual: format!("length {}", slice.len()),
            });
        }
        if slice.iter().any(|v| !v.is_finite()) {
            return Err(LoanpriceError::invalid_input(
                name,
                format!("{name} contains non-finite value"),
            ));
        }
    }
    project_collateral_internal(
        spec,
        Some(index_rates),
        Some(refi_rates),
        Some(credit_factors),
        Some(prepay_shocks),
    )
}

/// Precomputed collateral model constants and deterministic hazard schedules
/// eliminating redundant special-function evaluations across Monte Carlo paths.
pub(crate) struct CollateralPrecomputed {
    term: u32,
    lag: u32,
    t_end: u32,
    queue_len: usize,
    det_mdr: Option<Vec<f64>>,
    vasicek_params: Option<(f64, f64, f64)>, // (p0, z0/sqrt(1-rho), sqrt(rho)/sqrt(1-rho))
    fj_params: Option<(f64, f64)>,           // (unconditional_lgd, k)
    det_base_cpr: Option<Vec<f64>>,
    det_unshocked_smm: Option<Vec<f64>>,
    fixed_level_pay_factors: Option<Vec<f64>>,
}

impl CollateralPrecomputed {
    pub(crate) fn new(spec: &CollateralPoolSpec) -> Result<Self> {
        spec.validate()?;
        let term = spec.remaining_term_months;
        let lag = spec.recovery_lag_months();
        let t_end = spec.total_horizon_months();
        let queue_len = (term + lag + 2) as usize;
        let term_len = term as usize;

        let (det_mdr, vasicek_params) = match &spec.default_model {
            DefaultModel::ConstantCdr(cdr) => {
                let m = cdr_to_mdr(*cdr)?;
                (Some(vec![m; term_len]), None)
            }
            DefaultModel::Sda { multiplier } => {
                let mut v = Vec::with_capacity(term_len);
                for period in 1..=term {
                    let cdr = sda_cdr(spec.seasoning_months + period, *multiplier)?;
                    v.push(cdr_to_mdr(cdr)?);
                }
                (Some(v), None)
            }
            DefaultModel::VectorCdr(vec_cdr) => {
                let mut v = Vec::with_capacity(term_len);
                for idx in 0..term_len {
                    let cdr = vec_cdr[idx.min(vec_cdr.len() - 1)];
                    v.push(cdr_to_mdr(cdr)?);
                }
                (Some(v), None)
            }
            DefaultModel::VasicekDynamic {
                base_cdr,
                asset_correlation,
            } => {
                let p0 = cdr_to_mdr(*base_cdr)?;
                let z0 = normal_inv_cdf(p0)?;
                let inv_sqrt_1m_rho = 1.0 / (1.0 - asset_correlation).sqrt();
                let a_vas = z0 * inv_sqrt_1m_rho;
                let b_vas = asset_correlation.sqrt() * inv_sqrt_1m_rho;
                (None, Some((p0, a_vas, b_vas)))
            }
        };

        let fj_params = match spec.recovery {
            RecoveryModel::FixedLgd { .. } => None,
            RecoveryModel::FryeJacobsLgd {
                unconditional_mdr,
                unconditional_lgd,
                asset_correlation,
                ..
            } => {
                let el0 = unconditional_mdr * unconditional_lgd;
                let k = (normal_inv_cdf(unconditional_mdr)? - normal_inv_cdf(el0)?)
                    / (1.0 - asset_correlation).sqrt();
                Some((unconditional_lgd, k))
            }
        };

        let (det_base_cpr, det_unshocked_smm) = match &spec.prepayment {
            PrepaymentModel::ConstantCpr(c) => {
                let smm = cpr_to_smm(*c)?;
                (Some(vec![*c; term_len]), Some(vec![smm; term_len]))
            }
            PrepaymentModel::Psa {
                multiplier,
                ramp_months,
                peak_cpr,
            } => {
                let mut cprs = Vec::with_capacity(term_len);
                let mut smms = Vec::with_capacity(term_len);
                for period in 1..=term {
                    let c = psa_cpr(
                        spec.seasoning_months + period,
                        *multiplier,
                        *ramp_months,
                        *peak_cpr,
                    )?;
                    cprs.push(c);
                    smms.push(cpr_to_smm(c)?);
                }
                (Some(cprs), Some(smms))
            }
            PrepaymentModel::VectorCpr(vec_cpr) => {
                let mut cprs = Vec::with_capacity(term_len);
                let mut smms = Vec::with_capacity(term_len);
                for idx in 0..term_len {
                    let c = vec_cpr[idx.min(vec_cpr.len() - 1)];
                    cprs.push(c);
                    smms.push(cpr_to_smm(c)?);
                }
                (Some(cprs), Some(smms))
            }
            PrepaymentModel::RefinanceBurnout { .. } => (None, None),
        };

        let fixed_level_pay_factors = match (spec.coupon, spec.amortization) {
            (
                PoolCouponSpec::Fixed { annual_wac },
                AmortizationType::LevelPay | AmortizationType::InterestOnlyThenAmortizing { .. },
            ) => {
                let monthly_wac = annual_wac / 12.0;
                let ln1p_wac = monthly_wac.ln_1p();
                let mut factors = Vec::with_capacity(term_len);
                for period in 1..=term {
                    let rem_n = f64::from(term - period + 1);
                    let f = if period == term {
                        1.0
                    } else if monthly_wac > 0.0 {
                        (monthly_wac / (rem_n * ln1p_wac).exp_m1()).min(1.0)
                    } else {
                        1.0 / rem_n
                    };
                    factors.push(f);
                }
                Some(factors)
            }
            _ => None,
        };

        Ok(Self {
            term,
            lag,
            t_end,
            queue_len,
            det_mdr,
            vasicek_params,
            fj_params,
            det_base_cpr,
            det_unshocked_smm,
            fixed_level_pay_factors,
        })
    }
}

/// Thread-local reusable flat buffers for zero-allocation collateral pool projection.
pub(crate) struct CollateralWorkspace {
    sched_par: Vec<f64>,
    sched_rec: Vec<f64>,
    sched_loss: Vec<f64>,
    pub(crate) periods: Vec<CollateralPeriodCashFlow>,
}

impl CollateralWorkspace {
    pub(crate) fn new(pre: &CollateralPrecomputed) -> Self {
        Self {
            sched_par: vec![0.0_f64; pre.queue_len],
            sched_rec: vec![0.0_f64; pre.queue_len],
            sched_loss: vec![0.0_f64; pre.queue_len],
            periods: Vec::with_capacity(pre.t_end as usize),
        }
    }
}

/// Summary totals returned by [`project_collateral_into_workspace`].
pub(crate) struct CollateralTotals {
    pub(crate) total_interest: f64,
    pub(crate) total_scheduled_principal: f64,
    pub(crate) total_prepayments: f64,
    pub(crate) total_defaults: f64,
    pub(crate) total_recoveries: f64,
    pub(crate) total_realized_losses: f64,
    pub(crate) balance_conservation_error: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_collateral_into_workspace(
    spec: &CollateralPoolSpec,
    pre: &CollateralPrecomputed,
    ws: &mut CollateralWorkspace,
    index_rates: Option<&[f64]>,
    refi_rates: Option<&[f64]>,
    credit_factors: Option<&[f64]>,
    prepay_shocks: Option<&[f64]>,
    cleanup_stop_factor: Option<f64>,
) -> Result<CollateralTotals> {
    let term = pre.term;
    let lag = pre.lag;
    let t_end = pre.t_end;
    let queue_len = pre.queue_len;

    if let Some(rates) = index_rates {
        if rates.is_empty() {
            return Err(LoanpriceError::invalid_input(
                "index_rates",
                "index_rates must not be empty when provided",
            ));
        }
        if rates.iter().any(|r| !r.is_finite()) {
            return Err(LoanpriceError::invalid_input(
                "index_rates",
                "index_rates contains non-finite value",
            ));
        }
    }

    ws.sched_par[..queue_len].fill(0.0);
    ws.sched_rec[..queue_len].fill(0.0);
    ws.sched_loss[..queue_len].fill(0.0);
    ws.periods.clear();

    let mut bal = spec.initial_balance;
    let mut cum_depletion = NeumaierAccumulator::new();

    let mut total_interest = NeumaierAccumulator::new();
    let mut total_sched = NeumaierAccumulator::new();
    let mut total_prep = NeumaierAccumulator::new();
    let mut total_defaults = NeumaierAccumulator::new();
    let mut total_recoveries = NeumaierAccumulator::new();
    let mut total_losses = NeumaierAccumulator::new();

    let inv_init_bal = 1.0 / spec.initial_balance;
    let serv_rate_m = spec.servicing_fee_rate / 12.0;
    let trust_rate_m = spec.trustee_fee_rate / 12.0;

    for period in 1..=t_end {
        let idx = (period - 1) as usize;
        let seasoning_age = spec.seasoning_months + period;
        let beginning_balance = bal;

        if let Some(cleanup_factor) = cleanup_stop_factor {
            if period > 1
                && beginning_balance > 0.0
                && (beginning_balance * inv_init_bal) <= cleanup_factor
            {
                ws.periods.push(CollateralPeriodCashFlow {
                    period,
                    seasoning_age,
                    beginning_balance,
                    smm: 0.0,
                    mdr: 0.0,
                    lgd: 0.0,
                    default_amount: 0.0,
                    surviving_balance: beginning_balance,
                    gross_interest: 0.0,
                    servicing_fee: 0.0,
                    trustee_fee: 0.0,
                    scheduled_principal: 0.0,
                    prepayment_principal: 0.0,
                    recovery_inflow: 0.0,
                    realized_loss: 0.0,
                    total_principal_proceeds: 0.0,
                    ending_balance: 0.0,
                    pipeline_default_par: 0.0,
                    pipeline_expected_recovery: 0.0,
                });
                break;
            }
        }

        let (
            smm,
            mdr,
            lgd,
            default_amount,
            surviving_balance,
            gross_interest,
            servicing_fee,
            trustee_fee,
            scheduled_principal,
            prepayment_principal,
            ending_balance,
        ) = if period <= term && beginning_balance > 0.0 {
            let annual_wac = match spec.coupon {
                PoolCouponSpec::Fixed { annual_wac } => annual_wac,
                PoolCouponSpec::Floating { spread, floor, cap } => {
                    let idx_rate = index_rates.map_or(0.0, |rates| rates[idx.min(rates.len() - 1)]);
                    let mut rate = (idx_rate + spread).max(floor);
                    if let Some(c) = cap {
                        rate = rate.min(c);
                    }
                    rate.max(0.0)
                }
            };
            let monthly_wac = annual_wac / 12.0;

            let (mdr, vasicek_arg) = if let Some(det) = &pre.det_mdr {
                (det[idx], None)
            } else if let Some((p0, a_vas, b_vas)) = pre.vasicek_params {
                match credit_factors {
                    Some(cf) => {
                        let arg = a_vas - b_vas * cf[idx];
                        (normal_cdf(arg).clamp(0.0, 1.0 - 1e-12), Some(arg))
                    }
                    None => (p0, None),
                }
            } else {
                (0.0, None)
            };

            let lgd = match spec.recovery {
                RecoveryModel::FixedLgd { lgd, .. } => lgd,
                RecoveryModel::FryeJacobsLgd { .. } => {
                    if let Some((uncond_lgd, k)) = pre.fj_params {
                        if credit_factors.is_some() {
                            if mdr <= 1e-15 {
                                0.0
                            } else if mdr >= 1.0 - 1e-15 {
                                1.0
                            } else {
                                let z_mdr = match vasicek_arg {
                                    Some(arg) => arg,
                                    None => normal_inv_cdf(mdr)?,
                                };
                                (normal_cdf(z_mdr - k) / mdr).clamp(0.0, 1.0)
                            }
                        } else {
                            uncond_lgd
                        }
                    } else {
                        0.0
                    }
                }
            };

            let shock = prepay_shocks.map_or(0.0, |s| s[idx]);
            let smm = if shock == 0.0 {
                if let Some(unshocked) = &pre.det_unshocked_smm {
                    unshocked[idx]
                } else {
                    let cpr = eval_refi_burnout_cpr(
                        &spec.prepayment,
                        annual_wac,
                        beginning_balance * inv_init_bal,
                        refi_rates,
                        index_rates,
                        idx,
                    );
                    -((-cpr).ln_1p() / 12.0).exp_m1()
                }
            } else {
                let base_cpr = if let Some(base) = &pre.det_base_cpr {
                    base[idx]
                } else {
                    eval_refi_burnout_cpr(
                        &spec.prepayment,
                        annual_wac,
                        beginning_balance * inv_init_bal,
                        refi_rates,
                        index_rates,
                        idx,
                    )
                };
                let cpr = (base_cpr * shock.exp()).clamp(0.0, 1.0 - 1e-12);
                -((-cpr).ln_1p() / 12.0).exp_m1()
            };

            let default_amount = beginning_balance * mdr;
            let surviving_balance = (beginning_balance - default_amount).max(0.0);

            let settle_p = (period + lag) as usize;
            let rec_in = default_amount * (1.0 - lgd);
            let loss_in = default_amount * lgd;
            ws.sched_par[settle_p] += default_amount;
            ws.sched_rec[settle_p] += rec_in;
            ws.sched_loss[settle_p] += loss_in;

            let gross_interest = surviving_balance * monthly_wac;
            let servicing_fee = beginning_balance * serv_rate_m;
            let trustee_fee = beginning_balance * trust_rate_m;

            let remaining_n = f64::from(term - period + 1);
            let scheduled_principal = if period == term {
                surviving_balance
            } else {
                match spec.amortization {
                    AmortizationType::Bullet => 0.0,
                    AmortizationType::InterestOnlyThenAmortizing { io_months }
                        if period <= io_months =>
                    {
                        0.0
                    }
                    AmortizationType::LevelPay
                    | AmortizationType::InterestOnlyThenAmortizing { .. } => {
                        if let Some(factors) = &pre.fixed_level_pay_factors {
                            surviving_balance * factors[idx]
                        } else if monthly_wac > 0.0 {
                            let denom = (remaining_n * monthly_wac.ln_1p()).exp_m1();
                            (surviving_balance * (monthly_wac / denom)).min(surviving_balance)
                        } else {
                            surviving_balance / remaining_n
                        }
                    }
                }
            };

            let prepayment_principal = if period < term {
                ((surviving_balance - scheduled_principal).max(0.0)) * smm
            } else {
                0.0
            };

            cum_depletion.add(default_amount);
            cum_depletion.add(scheduled_principal);
            cum_depletion.add(prepayment_principal);
            let ending_balance = if period == term {
                0.0
            } else {
                (spec.initial_balance - cum_depletion.sum()).max(0.0)
            };

            (
                smm,
                mdr,
                lgd,
                default_amount,
                surviving_balance,
                gross_interest,
                servicing_fee,
                trustee_fee,
                scheduled_principal,
                prepayment_principal,
                ending_balance,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let mut recovery_inflow = ws.sched_rec[period as usize];
        let mut realized_loss = ws.sched_loss[period as usize];

        let (pipeline_default_par, pipeline_expected_recovery) = match spec.terminal_recovery {
            TerminalRecoveryPolicy::SettleAtMaturity { settlement_factor } if period == term => {
                let mut rem_par = NeumaierAccumulator::new();
                let mut rem_rec = NeumaierAccumulator::new();
                let mut rem_loss = NeumaierAccumulator::new();
                for k in ((period + 1) as usize)..queue_len {
                    rem_par.add(ws.sched_par[k]);
                    rem_rec.add(ws.sched_rec[k]);
                    rem_loss.add(ws.sched_loss[k]);
                    ws.sched_par[k] = 0.0;
                    ws.sched_rec[k] = 0.0;
                    ws.sched_loss[k] = 0.0;
                }
                let settled_rec = settlement_factor * rem_rec.sum();
                let settled_loss = rem_par.sum() - settled_rec;
                recovery_inflow += settled_rec;
                realized_loss += settled_loss;
                (0.0, 0.0)
            }
            _ => {
                let mut pipe_par = NeumaierAccumulator::new();
                let mut pipe_rec = NeumaierAccumulator::new();
                let start = (period + 1) as usize;
                let end = ((period + lag) as usize).min(queue_len - 1);
                for k in start..=end {
                    pipe_par.add(ws.sched_par[k]);
                    pipe_rec.add(ws.sched_rec[k]);
                }
                (pipe_par.sum(), pipe_rec.sum())
            }
        };

        let total_principal_proceeds = scheduled_principal + prepayment_principal + recovery_inflow;

        total_interest.add(gross_interest);
        total_sched.add(scheduled_principal);
        total_prep.add(prepayment_principal);
        total_defaults.add(default_amount);
        total_recoveries.add(recovery_inflow);
        total_losses.add(realized_loss);

        ws.periods.push(CollateralPeriodCashFlow {
            period,
            seasoning_age,
            beginning_balance,
            smm,
            mdr,
            lgd,
            default_amount,
            surviving_balance,
            gross_interest,
            servicing_fee,
            trustee_fee,
            scheduled_principal,
            prepayment_principal,
            recovery_inflow,
            realized_loss,
            total_principal_proceeds,
            ending_balance,
            pipeline_default_par,
            pipeline_expected_recovery,
        });

        bal = ending_balance;
    }

    let end_bal = ws
        .periods
        .last()
        .map_or(spec.initial_balance, |p| p.ending_balance);
    let end_pipe = ws.periods.last().map_or(0.0, |p| p.pipeline_default_par);
    let mut accounted = NeumaierAccumulator::new();
    accounted.add(end_bal);
    accounted.add(end_pipe);
    accounted.add(total_sched.sum());
    accounted.add(total_prep.sum());
    accounted.add(total_recoveries.sum());
    accounted.add(total_losses.sum());
    let balance_conservation_error = (spec.initial_balance - accounted.sum()).abs();

    Ok(CollateralTotals {
        total_interest: total_interest.sum(),
        total_scheduled_principal: total_sched.sum(),
        total_prepayments: total_prep.sum(),
        total_defaults: total_defaults.sum(),
        total_recoveries: total_recoveries.sum(),
        total_realized_losses: total_losses.sum(),
        balance_conservation_error,
    })
}

#[inline]
fn eval_refi_burnout_cpr(
    prepayment: &PrepaymentModel,
    annual_wac: f64,
    pool_factor: f64,
    refi_rates: Option<&[f64]>,
    index_rates: Option<&[f64]>,
    idx: usize,
) -> f64 {
    match prepayment {
        PrepaymentModel::RefinanceBurnout {
            base_cpr,
            max_cpr,
            refi_midpoint,
            refi_sensitivity,
            burnout_exponent,
        } => {
            let refi = match refi_rates {
                Some(rr) => rr[idx],
                None => match index_rates {
                    Some(ir) if !ir.is_empty() => ir[idx.min(ir.len() - 1)],
                    _ => annual_wac,
                },
            };
            let incentive = annual_wac - refi;
            let z = refi_sensitivity * (incentive - refi_midpoint);
            let logistic = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            };
            let burnout = pool_factor.powf(*burnout_exponent);
            (burnout * (base_cpr + (max_cpr - base_cpr) * logistic)).clamp(0.0, 1.0 - 1e-12)
        }
        _ => 0.0,
    }
}

fn project_collateral_internal(
    spec: &CollateralPoolSpec,
    index_rates: Option<&[f64]>,
    refi_rates: Option<&[f64]>,
    credit_factors: Option<&[f64]>,
    prepay_shocks: Option<&[f64]>,
) -> Result<CollateralSchedule> {
    let pre = CollateralPrecomputed::new(spec)?;
    let mut ws = CollateralWorkspace::new(&pre);
    let totals = project_collateral_into_workspace(
        spec,
        &pre,
        &mut ws,
        index_rates,
        refi_rates,
        credit_factors,
        prepay_shocks,
        None,
    )?;
    Ok(CollateralSchedule {
        periods: ws.periods,
        total_interest: totals.total_interest,
        total_scheduled_principal: totals.total_scheduled_principal,
        total_prepayments: totals.total_prepayments,
        total_defaults: totals.total_defaults,
        total_recoveries: totals.total_recoveries,
        total_realized_losses: totals.total_realized_losses,
        balance_conservation_error: totals.balance_conservation_error,
    })
}
