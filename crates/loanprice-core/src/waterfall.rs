//! Multi-tranche CLO / RMBS waterfall engine with AAA/AA/A/BBB/BB/Equity capital structure,
//! Overcollateralization (OC) and Interest Coverage (IC) diversion triggers,
//! mezzanine PIK deferral, turbo amortization, and clean-up / optional calls
//! (see `docs/MATH_SPEC.md`, Section 3; Fabozzi & Kothari 2008).

use crate::collateral::{
    pool_annual_wac, project_collateral_pool, AmortizationType, CollateralPeriodCashFlow,
    CollateralPoolSpec, CollateralSchedule, DefaultModel, PoolCouponSpec, PrepaymentModel,
    RecoveryModel, TerminalRecoveryPolicy,
};
use crate::error::{LoanpriceError, Result};
use crate::linalg::NeumaierAccumulator;

/// Standard securitization tranche seniority classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TrancheSeniority {
    /// Super-senior / AAA rated notes.
    Aaa,
    /// Senior mezzanine / AA rated notes.
    Aa,
    /// Mezzanine / A rated notes.
    A,
    /// Mezzanine / BBB rated notes.
    Bbb,
    /// Junior mezzanine / BB rated notes.
    Bb,
    /// Subordinated / B rated notes.
    B,
    /// Unrated Equity / First-loss residual certificate.
    Equity,
    /// Custom seniority rank (smaller = more senior).
    Custom(u8),
}

/// Tranche interest coupon formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrancheCoupon {
    /// Fixed annual coupon rate as a decimal (e.g., `0.055`).
    Fixed(f64),
    /// Floating annual coupon `clamp(index_rate + spread, floor, cap)`.
    Floating {
        /// Contractual spread over reference rate as a decimal (e.g., `0.0145` = +145 bps).
        spread: f64,
        /// Contractual coupon floor.
        floor: f64,
        /// Optional contractual coupon cap.
        cap: Option<f64>,
    },
    /// Residual equity claim receiving all remaining excess interest and principal.
    ResidualEquity,
}

/// Specification of a single tranche in a CLO/RMBS capital structure.
#[derive(Debug, Clone, PartialEq)]
pub struct TrancheSpec {
    /// Human-readable tranche identifier (e.g., `"AAA"`, `"BBB"`, `"Equity"`).
    pub name: String,
    /// Seniority label.
    pub seniority: TrancheSeniority,
    /// Initial par notional balance `N_{j,0} > 0`.
    pub initial_balance: f64,
    /// Coupon formula (fixed, floating, or residual equity).
    pub coupon: TrancheCoupon,
    /// Whether unpaid interest capitalizes into deferred PIK (`true` for mezzanine A/BBB/BB).
    pub deferrable: bool,
    /// Issue/market price as a fraction of par (e.g., `1.0` for par, `0.985` for 98.5).
    pub issue_price: f64,
    /// Whether this tranche is eligible to receive excess-spread turbo paydowns.
    pub turbo_eligible: bool,
}

/// Coverage test family for CLO/RMBS structural credit enhancement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageTestType {
    /// Overcollateralization ratio test: `AdjustedCollateralPar / CumulativeSeniorDebt >= trigger_ratio`.
    Overcollateralization,
    /// Interest Coverage ratio test: `NetCollateralInterest / CumulativeSeniorInterestDue >= trigger_ratio`.
    InterestCoverage,
}

/// Specification of an OC or IC diversion trigger attached to a rated tranche boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageTestSpec {
    /// Descriptive test label (e.g., `"Class A/B OC Test"`, `"Class BB IC Test"`).
    pub name: String,
    /// Whether this is an OC or IC test.
    pub test_type: CoverageTestType,
    /// Inclusive zero-based tranche index boundary `k` (covers classes `0..=k`).
    pub tested_tranche_index: usize,
    /// Minimum required coverage ratio (e.g., `1.22` for 122% OC, `1.20` for 120% IC).
    pub trigger_ratio: f64,
    /// Weight `h_def in [0, 1]` applied to queued expected recoveries in the OC numerator.
    pub defaulted_collateral_haircut: f64,
}

/// Excess-spread turbo amortization configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct TurboAmortizationSpec {
    /// Master switch enabling turbo excess-spread redirection.
    pub enabled: bool,
    /// First period (1-based) in which turbo amortization may activate.
    pub start_month: u32,
    /// Ordered tranche indices targeted sequentially by turbo paydowns.
    pub target_tranche_indices: Vec<usize>,
    /// Fraction `omega_turbo in [0, 1]` of remaining excess interest redirected to turbo paydown.
    pub excess_spread_share: f64,
    /// If `true`, turbo triggers only in periods where at least one OC/IC test breached.
    pub activate_on_oc_breach_only: bool,
}

/// Optional cash reserve account supporting senior fees and interest shortfalls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReserveAccountSpec {
    /// Initial funded reserve balance at closing (`t = 0`).
    pub initial_balance: f64,
    /// Minimum fixed floor balance of the reserve account.
    pub target_balance: f64,
    /// Target balance expressed as a fraction of current performing collateral balance.
    pub target_factor_of_collateral: f64,
}

/// Clean-up call and optional redemption terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CallSpec {
    /// Automatic clean-up call threshold as a fraction of initial collateral balance (e.g., `Some(0.10)`).
    pub cleanup_call_factor: Option<f64>,
    /// First eligible optional redemption month (end of non-call period, e.g., `Some(24)`).
    pub optional_redemption_month: Option<u32>,
    /// Liquidation price multiplier on performing collateral when called (standard `1.0` = par).
    pub call_price_factor: f64,
}

/// Complete multi-tranche CLO/RMBS deal specification.
#[derive(Debug, Clone, PartialEq)]
pub struct DealSpec {
    /// Deal name / identifier.
    pub name: String,
    /// Underlying collateral pool parameters.
    pub collateral: CollateralPoolSpec,
    /// Ordered tranches from most senior (`0`) to residual equity (`M - 1`).
    pub tranches: Vec<TrancheSpec>,
    /// Coverage tests evaluated inside the Interest Waterfall.
    pub coverage_tests: Vec<CoverageTestSpec>,
    /// Turbo amortization parameters.
    pub turbo: TurboAmortizationSpec,
    /// Optional cash reserve account.
    pub reserve: Option<ReserveAccountSpec>,
    /// Clean-up and optional call rules.
    pub call_spec: CallSpec,
    /// Maximum tolerated period conservation residual `|sources - uses|` (default `1e-8`).
    pub conservation_tolerance: f64,
}

impl DealSpec {
    /// Validate collateral, tranche ordering, coverage test indices, turbo rules, and call rules.
    pub fn validate(&self) -> Result<()> {
        self.collateral.validate()?;
        if self.tranches.is_empty() {
            return Err(LoanpriceError::invalid_input(
                "tranches",
                "deal must contain at least one tranche",
            ));
        }
        let m = self.tranches.len();
        for (idx, tr) in self.tranches.iter().enumerate() {
            if !tr.initial_balance.is_finite() || tr.initial_balance <= 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "initial_balance",
                    format!("tranche `{}` initial_balance must be positive", tr.name),
                ));
            }
            if !tr.issue_price.is_finite() || tr.issue_price <= 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "issue_price",
                    format!("tranche `{}` issue_price must be positive", tr.name),
                ));
            }
            if matches!(tr.coupon, TrancheCoupon::ResidualEquity) && idx + 1 != m {
                return Err(LoanpriceError::invalid_input(
                    "tranches",
                    format!(
                        "ResidualEquity tranche `{}` must be the final tranche",
                        tr.name
                    ),
                ));
            }
            match tr.coupon {
                TrancheCoupon::Fixed(r) => {
                    if !r.is_finite() || r < 0.0 {
                        return Err(LoanpriceError::invalid_input(
                            "coupon",
                            format!(
                                "tranche `{}` fixed coupon must be finite and non-negative",
                                tr.name
                            ),
                        ));
                    }
                }
                TrancheCoupon::Floating { spread, floor, cap } => {
                    if !spread.is_finite() || !floor.is_finite() {
                        return Err(LoanpriceError::invalid_input(
                            "coupon",
                            format!("tranche `{}` floating spread/floor must be finite", tr.name),
                        ));
                    }
                    if let Some(c) = cap {
                        if !c.is_finite() || c < floor {
                            return Err(LoanpriceError::invalid_input(
                                "coupon",
                                format!("tranche `{}` cap must be finite and >= floor", tr.name),
                            ));
                        }
                    }
                }
                TrancheCoupon::ResidualEquity => {}
            }
        }
        for test in &self.coverage_tests {
            if test.tested_tranche_index >= m {
                return Err(LoanpriceError::invalid_input(
                    "coverage_tests",
                    format!(
                        "test `{}` tested_tranche_index {} out of bounds (M={m})",
                        test.name, test.tested_tranche_index
                    ),
                ));
            }
            if matches!(
                self.tranches[test.tested_tranche_index].coupon,
                TrancheCoupon::ResidualEquity
            ) {
                return Err(LoanpriceError::invalid_input(
                    "coverage_tests",
                    format!(
                        "test `{}` cannot attach to ResidualEquity tranche",
                        test.name
                    ),
                ));
            }
            if !test.trigger_ratio.is_finite() || test.trigger_ratio <= 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "trigger_ratio",
                    format!("test `{}` trigger_ratio must be positive", test.name),
                ));
            }
            if !test.defaulted_collateral_haircut.is_finite()
                || !(0.0..=1.0).contains(&test.defaulted_collateral_haircut)
            {
                return Err(LoanpriceError::invalid_input(
                    "defaulted_collateral_haircut",
                    format!(
                        "test `{}` defaulted_collateral_haircut must lie in [0, 1]",
                        test.name
                    ),
                ));
            }
        }
        if !self.turbo.excess_spread_share.is_finite()
            || !(0.0..=1.0).contains(&self.turbo.excess_spread_share)
        {
            return Err(LoanpriceError::invalid_input(
                "turbo",
                "excess_spread_share must lie in [0, 1]",
            ));
        }
        for &idx in &self.turbo.target_tranche_indices {
            if idx >= m {
                return Err(LoanpriceError::invalid_input(
                    "turbo",
                    format!("turbo target_tranche_index {idx} out of bounds (M={m})"),
                ));
            }
        }
        if let Some(res) = self.reserve {
            if !res.initial_balance.is_finite() || res.initial_balance < 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "reserve.initial_balance",
                    "reserve initial_balance must be finite and non-negative",
                ));
            }
            if !res.target_balance.is_finite() || res.target_balance < 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "reserve.target_balance",
                    "reserve target_balance must be finite and non-negative",
                ));
            }
            if !res.target_factor_of_collateral.is_finite() || res.target_factor_of_collateral < 0.0
            {
                return Err(LoanpriceError::invalid_input(
                    "reserve.target_factor_of_collateral",
                    "reserve target_factor_of_collateral must be finite and non-negative",
                ));
            }
        }
        if let Some(cf) = self.call_spec.cleanup_call_factor {
            if !cf.is_finite() || !(0.0..1.0).contains(&cf) {
                return Err(LoanpriceError::invalid_input(
                    "cleanup_call_factor",
                    "cleanup_call_factor must lie in [0, 1)",
                ));
            }
        }
        if !self.call_spec.call_price_factor.is_finite() || self.call_spec.call_price_factor <= 0.0
        {
            return Err(LoanpriceError::invalid_input(
                "call_price_factor",
                "call_price_factor must be finite and positive",
            ));
        }
        if !self.conservation_tolerance.is_finite() || self.conservation_tolerance <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "conservation_tolerance",
                "conservation_tolerance must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Exact single-month cash-flow accounting record for one tranche.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranchePeriodCashFlow {
    /// 1-based payment period index.
    pub period: u32,
    /// Beginning tranche par balance `N_{j, t-1}`.
    pub beginning_balance: f64,
    /// Beginning cumulative deferred/capitalized PIK balance `K_{j, t-1}`.
    pub beginning_pik_balance: f64,
    /// Annualized coupon rate active during period `t`.
    pub coupon_rate_annual: f64,
    /// Scheduled current interest due on `(N_{j,t-1} + K_{j,t-1})`.
    pub interest_due: f64,
    /// Current interest actually paid from interest/principal waterfalls.
    pub interest_paid: f64,
    /// Interest shortfall capitalized into deferred PIK during period `t`.
    pub pik_capitalized: f64,
    /// Prior capitalized PIK balance paid down during period `t`.
    pub pik_paid: f64,
    /// Any remaining unpaid non-deferrable senior interest shortfall after Phase C.
    pub unpaid_senior_shortfall: f64,
    /// Regular sequential principal repaid from the Principal Waterfall.
    pub regular_principal_paid: f64,
    /// Principal repaid via OC/IC interest diversion cures.
    pub diversion_principal_paid: f64,
    /// Principal repaid via excess-spread turbo amortization.
    pub turbo_principal_paid: f64,
    /// Ending tranche par balance `N_{j, t}`.
    pub ending_balance: f64,
    /// Ending cumulative PIK balance `K_{j, t}`.
    pub ending_pik_balance: f64,
    /// Total cash received by tranche investors in period `t`.
    pub total_cash_flow: f64,
}

/// Evaluation trace for a single OC or IC coverage test in a given period.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriggerPeriodState {
    /// 1-based period index.
    pub period: u32,
    /// Zero-based index into `DealSpec::coverage_tests`.
    pub test_index: usize,
    /// OC or IC test family.
    pub test_type: CoverageTestType,
    /// Inclusive tested tranche index boundary.
    pub tested_tranche_index: usize,
    /// Coverage numerator (`OC_Num` or `IC_Num`).
    pub numerator: f64,
    /// Coverage denominator (`OC_Den` or `IC_Den`).
    pub denominator: f64,
    /// Computed ratio (`f64::INFINITY` when denominator is zero).
    pub ratio: f64,
    /// Contractual threshold `tau`.
    pub threshold: f64,
    /// Whether `ratio < threshold`.
    pub breached: bool,
    /// Exact algebraic diversion cure required to restore `ratio >= threshold`.
    pub cure_amount_required: f64,
    /// Actual interest proceeds diverted to senior principal paydown in this period.
    pub diverted_interest: f64,
}

/// Complete output of a deterministic or single-path CLO/RMBS waterfall execution.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterfallResult {
    /// Underlying realized collateral schedule (truncated at call month if called).
    pub collateral: CollateralSchedule,
    /// Per-tranche period cash flows indexed as `tranche_cash_flows[tranche_idx][period_idx]`.
    pub tranche_cash_flows: Vec<Vec<TranchePeriodCashFlow>>,
    /// Period-by-period OC/IC coverage test evaluations.
    pub trigger_history: Vec<TriggerPeriodState>,
    /// First period (1-based) in which each configured coverage test breached (`None` if never).
    pub first_breach_period: Vec<Option<u32>>,
    /// Total number of periods each configured coverage test breached.
    pub breach_counts: Vec<u32>,
    /// Period in which clean-up or optional call executed, if any.
    pub call_executed_month: Option<u32>,
    /// Maximum absolute single-period conservation residual `max_t |Sources_t - Uses_t|`.
    pub max_period_imbalance: f64,
    /// Lifetime signed difference `TotalSources - TotalUses`.
    pub total_sources_minus_uses: f64,
}

/// Execute the complete multi-tranche CLO/RMBS waterfall directly from a [`DealSpec`].
pub fn run_waterfall(
    deal: &DealSpec,
    index_rates: Option<&[f64]>,
    forced_call_month: Option<u32>,
) -> Result<WaterfallResult> {
    deal.validate()?;
    let collateral = project_collateral_pool(&deal.collateral, index_rates)?;
    run_waterfall_from_collateral(deal, &collateral, index_rates, forced_call_month)
}

/// Precomputed deal metadata using flat CSR coverage-test indexing (zero nested vectors).
pub(crate) struct WaterfallPrecomputed {
    pub(crate) m: usize,
    pub(crate) equity_idx: Option<usize>,
    pub(crate) num_rated: usize,
    pub(crate) num_tests: usize,
    pub(crate) init_bal: Vec<f64>,
    test_indices_flat: Vec<usize>,
    test_offsets: Vec<usize>,
}

impl WaterfallPrecomputed {
    pub(crate) fn new(deal: &DealSpec) -> Result<Self> {
        deal.validate()?;
        let m = deal.tranches.len();
        let equity_idx = deal
            .tranches
            .iter()
            .position(|t| matches!(t.coupon, TrancheCoupon::ResidualEquity));
        let num_rated = equity_idx.unwrap_or(m);
        let num_tests = deal.coverage_tests.len();
        let init_bal: Vec<f64> = deal.tranches.iter().map(|t| t.initial_balance).collect();

        // Build flat CSR layout for coverage tests per rated tranche (OC strictly before IC).
        let mut test_indices_flat = Vec::with_capacity(num_tests);
        let mut test_offsets = Vec::with_capacity(num_rated + 1);
        test_offsets.push(0);
        for j in 0..num_rated {
            for (idx, test) in deal.coverage_tests.iter().enumerate() {
                if test.tested_tranche_index == j
                    && test.test_type == CoverageTestType::Overcollateralization
                {
                    test_indices_flat.push(idx);
                }
            }
            for (idx, test) in deal.coverage_tests.iter().enumerate() {
                if test.tested_tranche_index == j
                    && test.test_type == CoverageTestType::InterestCoverage
                {
                    test_indices_flat.push(idx);
                }
            }
            test_offsets.push(test_indices_flat.len());
        }

        Ok(Self {
            m,
            equity_idx,
            num_rated,
            num_tests,
            init_bal,
            test_indices_flat,
            test_offsets,
        })
    }

    #[inline]
    pub(crate) fn tests_for_tranche(&self, j: usize) -> &[usize] {
        let start = self.test_offsets[j];
        let end = self.test_offsets[j + 1];
        &self.test_indices_flat[start..end]
    }
}

/// Cache-line-packed per-tranche state for fused zero-allocation Monte Carlo stepping.
#[derive(Debug, Clone, Copy)]
struct TrancheMcState {
    init_bal: f64,
    cur_bal: f64,
    cum_prin_paid: NeumaierAccumulator,
    cur_pik: f64,
    monthly_coupon: f64,
    int_paid: f64,
    pik_paid: f64,
    unpaid_senior_int: f64,
    reg_prin_paid: f64,
    div_prin_paid: f64,
    turbo_prin_paid: f64,
    pv_acc: NeumaierAccumulator,
    wal_w_acc: NeumaierAccumulator,
    wal_t_acc: NeumaierAccumulator,
    coupon: TrancheCoupon,
    deferrable: bool,
}

impl TrancheMcState {
    fn from_spec(spec: &TrancheSpec) -> Self {
        Self {
            init_bal: spec.initial_balance,
            cur_bal: spec.initial_balance,
            cum_prin_paid: NeumaierAccumulator::new(),
            cur_pik: 0.0,
            monthly_coupon: 0.0,
            int_paid: 0.0,
            pik_paid: 0.0,
            unpaid_senior_int: 0.0,
            reg_prin_paid: 0.0,
            div_prin_paid: 0.0,
            turbo_prin_paid: 0.0,
            pv_acc: NeumaierAccumulator::new(),
            wal_w_acc: NeumaierAccumulator::new(),
            wal_t_acc: NeumaierAccumulator::new(),
            coupon: spec.coupon,
            deferrable: spec.deferrable,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.cur_bal = self.init_bal;
        self.cum_prin_paid = NeumaierAccumulator::new();
        self.cur_pik = 0.0;
        self.pv_acc = NeumaierAccumulator::new();
        self.wal_w_acc = NeumaierAccumulator::new();
        self.wal_t_acc = NeumaierAccumulator::new();
    }
}

/// Thread-local reusable flat buffers for zero-allocation Monte Carlo and deterministic waterfall execution.
pub(crate) struct WaterfallWorkspace {
    mc_state: Vec<TrancheMcState>,
    cur_bal: Vec<f64>,
    cum_prin_paid: Vec<NeumaierAccumulator>,
    cur_pik: Vec<f64>,
    beg_bal: Vec<f64>,
    beg_pik: Vec<f64>,
    annual_coupons: Vec<f64>,
    monthly_coupons: Vec<f64>,
    int_due: Vec<f64>,
    int_paid: Vec<f64>,
    pik_cap: Vec<f64>,
    pik_paid: Vec<f64>,
    unpaid_senior_int: Vec<f64>,
    reg_prin_paid: Vec<f64>,
    div_prin_paid: Vec<f64>,
    turbo_prin_paid: Vec<f64>,
    breach_counts: Vec<u32>,
    reserve_bal: f64,
}

impl WaterfallWorkspace {
    pub(crate) fn new(pre: &WaterfallPrecomputed) -> Self {
        let m = pre.m;
        Self {
            mc_state: Vec::new(),
            cur_bal: vec![0.0_f64; m],
            cum_prin_paid: vec![NeumaierAccumulator::new(); m],
            cur_pik: vec![0.0_f64; m],
            beg_bal: vec![0.0_f64; m],
            beg_pik: vec![0.0_f64; m],
            annual_coupons: vec![0.0_f64; m],
            monthly_coupons: vec![0.0_f64; m],
            int_due: vec![0.0_f64; m],
            int_paid: vec![0.0_f64; m],
            pik_cap: vec![0.0_f64; m],
            pik_paid: vec![0.0_f64; m],
            unpaid_senior_int: vec![0.0_f64; m],
            reg_prin_paid: vec![0.0_f64; m],
            div_prin_paid: vec![0.0_f64; m],
            turbo_prin_paid: vec![0.0_f64; m],
            breach_counts: vec![0_u32; pre.num_tests],
            reserve_bal: 0.0,
        }
    }

    pub(crate) fn new_for_mc(deal: &DealSpec, pre: &WaterfallPrecomputed) -> Self {
        let mc_state = deal
            .tranches
            .iter()
            .map(TrancheMcState::from_spec)
            .collect();
        Self {
            mc_state,
            cur_bal: Vec::new(),
            cum_prin_paid: Vec::new(),
            cur_pik: Vec::new(),
            beg_bal: Vec::new(),
            beg_pik: Vec::new(),
            annual_coupons: Vec::new(),
            monthly_coupons: Vec::new(),
            int_due: Vec::new(),
            int_paid: Vec::new(),
            pik_cap: Vec::new(),
            pik_paid: Vec::new(),
            unpaid_senior_int: Vec::new(),
            reg_prin_paid: Vec::new(),
            div_prin_paid: Vec::new(),
            turbo_prin_paid: Vec::new(),
            breach_counts: vec![0_u32; pre.num_tests],
            reserve_bal: 0.0,
        }
    }

    #[inline]
    pub(crate) fn reset_mc_path(&mut self, deal: &DealSpec) {
        for ts in &mut self.mc_state {
            ts.reset();
        }
        self.breach_counts.fill(0);
        self.reserve_bal = deal.reserve.map_or(0.0, |r| r.initial_balance);
    }

    /// Execute one fused Monte Carlo waterfall period in-place with zero allocations and zero `memset` calls.
    ///
    /// Accumulates mean discounted cash flows into L1-resident `[p_idx * m + j]` `f64` layout.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn step_mc_period(
        &mut self,
        deal: &DealSpec,
        pre: &WaterfallPrecomputed,
        p: crate::collateral::CollateralPeriodValues,
        period: u32,
        p_idx: usize,
        idx_rate: f64,
        df: f64,
        is_last_period: bool,
        disc_cf_sums_flat: &mut [f64],
    ) -> Result<()> {
        let m = pre.m;
        let num_rated = pre.num_rated;
        let equity_idx = pre.equity_idx;
        let inv_12 = 1.0 / 12.0;

        let cf_row_base = p_idx * m;
        let cf_row = &mut disc_cf_sums_flat[cf_row_base..cf_row_base + m];
        let ts = &mut self.mc_state[..m];

        let mut any_div = false;
        let mut any_turbo = false;
        let mut any_senior_shortfall = false;
        let mut any_pik_active = false;

        for st in ts.iter_mut() {
            st.int_paid = 0.0;
            st.pik_paid = 0.0;
            st.reg_prin_paid = 0.0;
            st.monthly_coupon = tranche_annual_coupon_from_rate(st.coupon, idx_rate) * inv_12;
        }

        let mut i_rem_acc = NeumaierAccumulator::new();
        i_rem_acc.add(p.gross_interest);
        let mut reserve_draw = 0.0_f64;
        let mut reserve_deposit = 0.0_f64;

        let reserve_target = match deal.reserve {
            Some(r) => {
                if is_last_period || p.ending_balance <= 1e-12 {
                    0.0
                } else {
                    r.target_balance
                        .max(r.target_factor_of_collateral * p.ending_balance)
                }
            }
            None => 0.0,
        };

        if deal.reserve.is_some() && self.reserve_bal > reserve_target {
            let release = self.reserve_bal - reserve_target;
            self.reserve_bal -= release;
            reserve_draw += release;
            i_rem_acc.add(release);
        }

        let total_fees_due = p.trustee_fee + p.servicing_fee;
        let i_cur = i_rem_acc.sum().max(0.0);
        if i_cur < total_fees_due && self.reserve_bal > 0.0 {
            let draw = (total_fees_due - i_cur).min(self.reserve_bal);
            self.reserve_bal -= draw;
            reserve_draw += draw;
            i_rem_acc.add(draw);
        }
        let admin_paid = i_rem_acc.sum().max(0.0).min(p.trustee_fee);
        i_rem_acc.add(-admin_paid);
        let serv_paid = i_rem_acc.sum().max(0.0).min(p.servicing_fee);
        i_rem_acc.add(-serv_paid);
        let mut fees_paid = admin_paid + serv_paid;
        let mut unpaid_fee = (total_fees_due - fees_paid).max(0.0);

        let mut any_test_breached = false;
        let oc_base_num = p.ending_balance + p.total_principal_proceeds;
        let ic_num = (p.gross_interest - p.servicing_fee - p.trustee_fee).max(0.0);

        for j in 0..num_rated {
            let (deferrable, beg_pik_j, carrying_beg, mc_j) = {
                let st = &ts[j];
                (
                    st.deferrable,
                    st.cur_pik,
                    st.cur_bal + st.cur_pik,
                    st.monthly_coupon,
                )
            };
            if beg_pik_j > 0.0 {
                any_pik_active = true;
            }
            let due_j = carrying_beg * mc_j;

            let i_now = i_rem_acc.sum().max(0.0);
            if !deferrable && i_now < due_j && self.reserve_bal > 0.0 {
                let draw = (due_j - i_now).min(self.reserve_bal);
                self.reserve_bal -= draw;
                reserve_draw += draw;
                i_rem_acc.add(draw);
            }
            let paid = i_rem_acc.sum().max(0.0).min(due_j);
            i_rem_acc.add(-paid);
            ts[j].int_paid += paid;

            let shortfall = (due_j - paid).max(0.0);
            if shortfall > 0.0 {
                if deferrable {
                    ts[j].cur_pik += shortfall;
                    any_pik_active = true;
                } else {
                    if !any_senior_shortfall {
                        for st in ts.iter_mut() {
                            st.unpaid_senior_int = 0.0;
                        }
                        any_senior_shortfall = true;
                    }
                    ts[j].unpaid_senior_int += shortfall;
                }
            }

            if deferrable && beg_pik_j > 0.0 {
                let i_after_int = i_rem_acc.sum().max(0.0);
                if i_after_int > 0.0 {
                    let st = &mut ts[j];
                    let cure_pik = i_after_int.min(beg_pik_j).min(st.cur_pik);
                    i_rem_acc.add(-cure_pik);
                    st.cur_pik -= cure_pik;
                    st.pik_paid += cure_pik;
                }
            }

            for &test_idx in pre.tests_for_tranche(j) {
                let test = &deal.coverage_tests[test_idx];
                match test.test_type {
                    CoverageTestType::Overcollateralization => {
                        let numerator = oc_base_num
                            + test.defaulted_collateral_haircut * p.pipeline_expected_recovery;
                        let mut den_acc = NeumaierAccumulator::new();
                        for st in &ts[..=j] {
                            den_acc.add(st.cur_bal + st.cur_pik);
                        }
                        let denominator = den_acc.sum();
                        if denominator > 1e-15 && (numerator / denominator) < test.trigger_ratio {
                            if !any_div {
                                for st in ts.iter_mut() {
                                    st.div_prin_paid = 0.0;
                                }
                                any_div = true;
                            }
                            apply_oc_breach_mc_cold(
                                &mut ts[..=j],
                                &mut self.breach_counts[test_idx],
                                numerator,
                                denominator,
                                test.trigger_ratio,
                                &mut i_rem_acc,
                            );
                            any_test_breached = true;
                        }
                    }
                    CoverageTestType::InterestCoverage => {
                        let mut den_acc = NeumaierAccumulator::new();
                        for st in &ts[..=j] {
                            den_acc.add((st.cur_bal + st.cur_pik) * st.monthly_coupon);
                        }
                        let denominator = den_acc.sum();
                        if denominator > 1e-15 && (ic_num / denominator) < test.trigger_ratio {
                            if !any_div {
                                for st in ts.iter_mut() {
                                    st.div_prin_paid = 0.0;
                                }
                                any_div = true;
                            }
                            apply_ic_breach_mc_cold(
                                &mut ts[..=j],
                                &mut self.breach_counts[test_idx],
                                ic_num,
                                denominator,
                                test.trigger_ratio,
                                &mut i_rem_acc,
                            );
                            any_test_breached = true;
                        }
                    }
                }
            }
        }

        let i_for_res = i_rem_acc.sum().max(0.0);
        if deal.reserve.is_some() && self.reserve_bal < reserve_target && i_for_res > 0.0 {
            let dep = i_for_res.min(reserve_target - self.reserve_bal);
            self.reserve_bal += dep;
            reserve_deposit += dep;
            i_rem_acc.add(-dep);
        }

        if deal.turbo.enabled
            && period >= deal.turbo.start_month
            && (!deal.turbo.activate_on_oc_breach_only || any_test_breached)
        {
            let i_for_turbo = i_rem_acc.sum().max(0.0);
            if i_for_turbo > 0.0 {
                for st in ts.iter_mut() {
                    st.turbo_prin_paid = 0.0;
                }
                any_turbo = true;
                let turbo_budget = deal.turbo.excess_spread_share * i_for_turbo;
                let mut turbo_rem = turbo_budget;
                for &target_idx in &deal.turbo.target_tranche_indices {
                    if turbo_rem <= 0.0 {
                        break;
                    }
                    if target_idx >= num_rated {
                        continue;
                    }
                    let st = &mut ts[target_idx];
                    if st.cur_pik > 0.0 {
                        let dp = turbo_rem.min(st.cur_pik);
                        st.cur_pik -= dp;
                        st.pik_paid += dp;
                        turbo_rem -= dp;
                    }
                    if turbo_rem > 0.0 && st.cur_bal > 0.0 {
                        let dn = turbo_rem.min(st.cur_bal);
                        st.cum_prin_paid.add(dn);
                        st.cur_bal = (st.init_bal - st.cum_prin_paid.sum()).max(0.0);
                        st.turbo_prin_paid += dn;
                        turbo_rem -= dn;
                    }
                }
                i_rem_acc.add(-(turbo_budget - turbo_rem));
            }
        }

        let i_tail = i_rem_acc.sum().max(0.0);
        let mut unallocated_excess = 0.0_f64;
        if let Some(eq_idx) = equity_idx {
            ts[eq_idx].int_paid += i_tail;
        } else {
            unallocated_excess += i_tail;
        }

        let mut p_rem_acc = NeumaierAccumulator::new();
        p_rem_acc.add(p.total_principal_proceeds);

        if unpaid_fee > 0.0 {
            let p_avail = p_rem_acc.sum().max(0.0);
            if p_avail > 0.0 {
                let cure = p_avail.min(unpaid_fee);
                p_rem_acc.add(-cure);
                fees_paid += cure;
                unpaid_fee -= cure;
            }
        }
        let _ = unpaid_fee;
        if any_senior_shortfall {
            for st in &mut ts[..num_rated] {
                if st.unpaid_senior_int > 0.0 {
                    let p_avail = p_rem_acc.sum().max(0.0);
                    if p_avail > 0.0 {
                        let cure = p_avail.min(st.unpaid_senior_int);
                        p_rem_acc.add(-cure);
                        st.int_paid += cure;
                        st.unpaid_senior_int -= cure;
                    }
                }
            }
        }

        for st in &mut ts[..num_rated] {
            let mut p_avail = p_rem_acc.sum().max(0.0);
            if p_avail <= 0.0 {
                break;
            }
            if any_pik_active && st.cur_pik > 0.0 {
                let dp = p_avail.min(st.cur_pik);
                st.cur_pik -= dp;
                st.pik_paid += dp;
                p_rem_acc.add(-dp);
                p_avail = p_rem_acc.sum().max(0.0);
            }
            if p_avail > 0.0 && st.cur_bal > 0.0 {
                let dn = p_avail.min(st.cur_bal);
                st.cum_prin_paid.add(dn);
                st.cur_bal = (st.init_bal - st.cum_prin_paid.sum()).max(0.0);
                st.reg_prin_paid += dn;
                p_rem_acc.add(-dn);
            }
        }

        let p_tail = p_rem_acc.sum().max(0.0);
        if let Some(eq_idx) = equity_idx {
            let eq = &mut ts[eq_idx];
            eq.reg_prin_paid += p_tail;
            eq.cum_prin_paid.add(p_tail);
            eq.cur_bal = (eq.init_bal - eq.cum_prin_paid.sum()).max(0.0);
        } else {
            unallocated_excess += p_tail;
        }

        let mut sources = NeumaierAccumulator::new();
        sources.add(p.gross_interest);
        sources.add(p.total_principal_proceeds);
        sources.add(reserve_draw);

        let mut uses = NeumaierAccumulator::new();
        uses.add(fees_paid);
        uses.add(reserve_deposit);
        uses.add(unallocated_excess);

        let t_years = ((p_idx + 1) as f64) * inv_12;

        for (st, cf_slot) in ts.iter_mut().zip(cf_row.iter_mut()) {
            let ip = st.int_paid;
            let pp = st.pik_paid;
            let rp = st.reg_prin_paid;
            let dp = if any_div { st.div_prin_paid } else { 0.0 };
            let tp = if any_turbo { st.turbo_prin_paid } else { 0.0 };

            let prin = rp + dp + tp;
            let total_cf = if pp == 0.0 && dp == 0.0 && tp == 0.0 {
                ip + rp
            } else {
                let mut cf_acc = NeumaierAccumulator::new();
                cf_acc.add(ip);
                cf_acc.add(pp);
                cf_acc.add(rp);
                cf_acc.add(dp);
                cf_acc.add(tp);
                cf_acc.sum()
            };

            uses.add(ip);
            if pp != 0.0 {
                uses.add(pp);
            }
            uses.add(rp);
            if dp != 0.0 {
                uses.add(dp);
            }
            if tp != 0.0 {
                uses.add(tp);
            }

            let dcf = total_cf * df;
            st.pv_acc.add(dcf);
            *cf_slot += dcf;

            if prin != 0.0 {
                st.wal_w_acc.add(t_years * prin);
                st.wal_t_acc.add(prin);
            }
        }

        let signed_diff = sources.diff(uses);
        if signed_diff.abs() > deal.conservation_tolerance {
            return report_invariant_violation_cold(
                period,
                signed_diff,
                deal.conservation_tolerance,
            );
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn finalize_mc_path(
        &self,
        pre: &WaterfallPrecomputed,
        pv_out: &mut [f64],
        wal_out: &mut [f64],
        loss_out: &mut [f64],
        trigger_breach_counts: &mut [usize],
    ) {
        for (dst, &bc) in trigger_breach_counts
            .iter_mut()
            .zip(self.breach_counts.iter())
        {
            if bc > 0 {
                *dst += 1;
            }
        }
        for (j, st) in self.mc_state[..pre.m].iter().enumerate() {
            pv_out[j] = st.pv_acc.sum();
            let denom = st.wal_t_acc.sum();
            wal_out[j] = if denom <= 0.0 {
                0.0
            } else {
                st.wal_w_acc.sum() / denom
            };
            loss_out[j] = st.cur_bal;
        }
    }

    /// Execute the deterministic multi-tranche waterfall against a pre-computed collateral schedule,
    /// reusing scratch buffers stored on `self` (zero per-scenario scratch Vec allocations).
    pub(crate) fn run_deterministic_from_collateral_into(
        &mut self,
        deal: &DealSpec,
        pre: &WaterfallPrecomputed,
        collateral: &CollateralSchedule,
        index_rates: Option<&[f64]>,
        forced_call_month: Option<u32>,
        disable_cleanup: bool,
    ) -> Result<WaterfallResult> {
        let m = pre.m;
        let equity_idx = pre.equity_idx;
        let num_rated = pre.num_rated;
        let num_tests = pre.num_tests;
        let init_bal = &pre.init_bal;

        self.cur_bal.copy_from_slice(init_bal);
        self.cum_prin_paid.fill(NeumaierAccumulator::new());
        self.cur_pik.fill(0.0);
        self.reserve_bal = deal.reserve.map_or(0.0, |r| r.initial_balance);

        let mut tranche_cash_flows: Vec<Vec<TranchePeriodCashFlow>> = (0..m)
            .map(|_| Vec::with_capacity(collateral.periods.len()))
            .collect();
        let mut trigger_history: Vec<TriggerPeriodState> =
            Vec::with_capacity(collateral.periods.len() * num_tests);
        let mut first_breach_period: Vec<Option<u32>> = vec![None; num_tests];
        self.breach_counts.fill(0);

        let mut realized_periods: Vec<CollateralPeriodCashFlow> =
            Vec::with_capacity(collateral.periods.len());
        let mut call_executed_month: Option<u32> = None;

        let mut max_period_imbalance = 0.0_f64;
        let mut total_sources_acc = NeumaierAccumulator::new();
        let mut total_uses_acc = NeumaierAccumulator::new();

        let mut prev_pipe_par = 0.0_f64;
        let mut prev_pipe_rec = 0.0_f64;
        let cleanup_factor = if disable_cleanup {
            None
        } else {
            deal.call_spec.cleanup_call_factor
        };

        for (p_idx, raw_p) in collateral.periods.iter().enumerate() {
            let period = raw_p.period;

            // Phase A — Clean-Up Call / Optional Redemption Check
            let triggered_call = if let Some(forced) = forced_call_month {
                period == forced
            } else if let Some(cf) = cleanup_factor {
                period > 1
                    && raw_p.beginning_balance > 0.0
                    && (raw_p.beginning_balance / deal.collateral.initial_balance) <= cf
            } else {
                false
            };

            let p = if triggered_call {
                call_executed_month = Some(period);
                let wac = pool_annual_wac(deal.collateral.coupon, index_rates, p_idx)?;
                let gross_interest = raw_p.beginning_balance * (wac / 12.0);
                let servicing_fee =
                    raw_p.beginning_balance * (deal.collateral.servicing_fee_rate / 12.0);
                let trustee_fee =
                    raw_p.beginning_balance * (deal.collateral.trustee_fee_rate / 12.0);
                let eta = match deal.collateral.terminal_recovery {
                    TerminalRecoveryPolicy::SettleAtMaturity { settlement_factor } => {
                        settlement_factor
                    }
                    TerminalRecoveryPolicy::CollectPostMaturity => 1.0,
                };
                let scheduled_principal =
                    raw_p.beginning_balance * deal.call_spec.call_price_factor;
                let recovery_inflow = eta * prev_pipe_rec;
                let realized_loss = (prev_pipe_par - recovery_inflow).max(0.0);
                CollateralPeriodCashFlow {
                    period,
                    seasoning_age: raw_p.seasoning_age,
                    beginning_balance: raw_p.beginning_balance,
                    smm: 0.0,
                    mdr: 0.0,
                    lgd: 0.0,
                    default_amount: 0.0,
                    surviving_balance: raw_p.beginning_balance,
                    gross_interest,
                    servicing_fee,
                    trustee_fee,
                    scheduled_principal,
                    prepayment_principal: 0.0,
                    recovery_inflow,
                    realized_loss,
                    total_principal_proceeds: scheduled_principal + recovery_inflow,
                    ending_balance: 0.0,
                    pipeline_default_par: 0.0,
                    pipeline_expected_recovery: 0.0,
                }
            } else {
                *raw_p
            };

            realized_periods.push(p);

            for j in 0..m {
                self.beg_bal[j] = self.cur_bal[j];
                self.beg_pik[j] = self.cur_pik[j];
                self.int_due[j] = 0.0;
                self.int_paid[j] = 0.0;
                self.pik_cap[j] = 0.0;
                self.pik_paid[j] = 0.0;
                self.unpaid_senior_int[j] = 0.0;
                self.reg_prin_paid[j] = 0.0;
                self.div_prin_paid[j] = 0.0;
                self.turbo_prin_paid[j] = 0.0;

                let ann_rate = tranche_annual_coupon(deal.tranches[j].coupon, index_rates, p_idx);
                self.annual_coupons[j] = ann_rate;
                self.monthly_coupons[j] = ann_rate / 12.0;
            }

            let mut i_rem_acc = NeumaierAccumulator::new();
            i_rem_acc.add(p.gross_interest);
            let mut reserve_draw = 0.0_f64;
            let mut reserve_deposit = 0.0_f64;

            let is_last_period = triggered_call || p_idx + 1 == collateral.periods.len();
            let reserve_target = match deal.reserve {
                Some(r) => {
                    if is_last_period || p.ending_balance <= 1e-12 {
                        0.0
                    } else {
                        r.target_balance
                            .max(r.target_factor_of_collateral * p.ending_balance)
                    }
                }
                None => 0.0,
            };

            if deal.reserve.is_some() && self.reserve_bal > reserve_target {
                let release = self.reserve_bal - reserve_target;
                self.reserve_bal -= release;
                reserve_draw += release;
                i_rem_acc.add(release);
            }

            let total_fees_due = p.trustee_fee + p.servicing_fee;
            let i_cur = i_rem_acc.sum().max(0.0);
            if i_cur < total_fees_due && self.reserve_bal > 0.0 {
                let draw = (total_fees_due - i_cur).min(self.reserve_bal);
                self.reserve_bal -= draw;
                reserve_draw += draw;
                i_rem_acc.add(draw);
            }
            let admin_paid = i_rem_acc.sum().max(0.0).min(p.trustee_fee);
            i_rem_acc.add(-admin_paid);
            let serv_paid = i_rem_acc.sum().max(0.0).min(p.servicing_fee);
            i_rem_acc.add(-serv_paid);
            let mut fees_paid = admin_paid + serv_paid;
            let mut unpaid_fee = (total_fees_due - fees_paid).max(0.0);

            let mut any_test_breached = false;

            for j in 0..num_rated {
                let tr = &deal.tranches[j];
                let carrying_beg = self.beg_bal[j] + self.beg_pik[j];
                self.int_due[j] = carrying_beg * self.monthly_coupons[j];

                let i_now = i_rem_acc.sum().max(0.0);
                if !tr.deferrable && i_now < self.int_due[j] && self.reserve_bal > 0.0 {
                    let draw = (self.int_due[j] - i_now).min(self.reserve_bal);
                    self.reserve_bal -= draw;
                    reserve_draw += draw;
                    i_rem_acc.add(draw);
                }
                let paid = i_rem_acc.sum().max(0.0).min(self.int_due[j]);
                i_rem_acc.add(-paid);
                self.int_paid[j] += paid;

                let shortfall = (self.int_due[j] - paid).max(0.0);
                if shortfall > 0.0 {
                    if tr.deferrable {
                        self.pik_cap[j] += shortfall;
                        self.cur_pik[j] += shortfall;
                    } else {
                        self.unpaid_senior_int[j] += shortfall;
                    }
                }

                let i_after_int = i_rem_acc.sum().max(0.0);
                if tr.deferrable && self.beg_pik[j] > 0.0 && i_after_int > 0.0 {
                    let cure_pik = i_after_int.min(self.beg_pik[j]).min(self.cur_pik[j]);
                    i_rem_acc.add(-cure_pik);
                    self.cur_pik[j] -= cure_pik;
                    self.pik_paid[j] += cure_pik;
                }

                for &test_idx in pre.tests_for_tranche(j) {
                    let test = &deal.coverage_tests[test_idx];
                    match test.test_type {
                        CoverageTestType::Overcollateralization => {
                            let numerator = p.ending_balance
                                + p.total_principal_proceeds
                                + test.defaulted_collateral_haircut * p.pipeline_expected_recovery;
                            let mut den_acc = NeumaierAccumulator::new();
                            for u in 0..=j {
                                den_acc.add(self.cur_bal[u] + self.cur_pik[u]);
                            }
                            let denominator = den_acc.sum();
                            let (ratio, breached, cure_req, diverted) = if denominator <= 1e-15 {
                                (f64::INFINITY, false, 0.0, 0.0)
                            } else {
                                let r = numerator / denominator;
                                if r < test.trigger_ratio {
                                    let req =
                                        (denominator - numerator / test.trigger_ratio).max(0.0);
                                    let budget = i_rem_acc.sum().max(0.0).min(req).min(denominator);
                                    let applied = DiversionBuffers {
                                        init_bal,
                                        cum_prin_paid: &mut self.cum_prin_paid,
                                        cur_pik: &mut self.cur_pik,
                                        cur_bal: &mut self.cur_bal,
                                        pik_paid: &mut self.pik_paid,
                                        div_prin_paid: &mut self.div_prin_paid,
                                    }
                                    .apply(budget, 0..=j);
                                    i_rem_acc.add(-applied);
                                    (r, true, req, applied)
                                } else {
                                    (r, false, 0.0, 0.0)
                                }
                            };
                            if breached {
                                any_test_breached = true;
                                self.breach_counts[test_idx] += 1;
                                if first_breach_period[test_idx].is_none() {
                                    first_breach_period[test_idx] = Some(period);
                                }
                            }
                            trigger_history.push(TriggerPeriodState {
                                period,
                                test_index: test_idx,
                                test_type: test.test_type,
                                tested_tranche_index: j,
                                numerator,
                                denominator,
                                ratio,
                                threshold: test.trigger_ratio,
                                breached,
                                cure_amount_required: cure_req,
                                diverted_interest: diverted,
                            });
                        }
                        CoverageTestType::InterestCoverage => {
                            let numerator =
                                (p.gross_interest - p.servicing_fee - p.trustee_fee).max(0.0);
                            let mut den_acc = NeumaierAccumulator::new();
                            for u in 0..=j {
                                den_acc.add(
                                    (self.cur_bal[u] + self.cur_pik[u]) * self.monthly_coupons[u],
                                );
                            }
                            let denominator = den_acc.sum();
                            let (ratio, breached, cure_req, diverted) = if denominator <= 1e-15 {
                                (f64::INFINITY, false, 0.0, 0.0)
                            } else {
                                let r = numerator / denominator;
                                if r < test.trigger_ratio {
                                    let mut delta_i =
                                        (denominator - numerator / test.trigger_ratio).max(0.0);
                                    let mut req_acc = NeumaierAccumulator::new();
                                    for u in 0..=j {
                                        let cu = self.monthly_coupons[u];
                                        let carry = self.cur_bal[u] + self.cur_pik[u];
                                        if carry > 0.0 && delta_i > 0.0 {
                                            if cu > 0.0 {
                                                let xu = carry.min(delta_i / cu);
                                                req_acc.add(xu);
                                                delta_i = (delta_i - cu * xu).max(0.0);
                                            } else {
                                                let junior_paying = ((u + 1)..=j).any(|v| {
                                                    self.monthly_coupons[v] > 0.0
                                                        && (self.cur_bal[v] + self.cur_pik[v]) > 0.0
                                                });
                                                if junior_paying {
                                                    req_acc.add(carry);
                                                }
                                            }
                                        }
                                    }
                                    let req = req_acc.sum();
                                    let budget = i_rem_acc.sum().max(0.0).min(req);
                                    let applied = DiversionBuffers {
                                        init_bal,
                                        cum_prin_paid: &mut self.cum_prin_paid,
                                        cur_pik: &mut self.cur_pik,
                                        cur_bal: &mut self.cur_bal,
                                        pik_paid: &mut self.pik_paid,
                                        div_prin_paid: &mut self.div_prin_paid,
                                    }
                                    .apply(budget, 0..=j);
                                    i_rem_acc.add(-applied);
                                    (r, true, req, applied)
                                } else {
                                    (r, false, 0.0, 0.0)
                                }
                            };
                            if breached {
                                any_test_breached = true;
                                self.breach_counts[test_idx] += 1;
                                if first_breach_period[test_idx].is_none() {
                                    first_breach_period[test_idx] = Some(period);
                                }
                            }
                            trigger_history.push(TriggerPeriodState {
                                period,
                                test_index: test_idx,
                                test_type: test.test_type,
                                tested_tranche_index: j,
                                numerator,
                                denominator,
                                ratio,
                                threshold: test.trigger_ratio,
                                breached,
                                cure_amount_required: cure_req,
                                diverted_interest: diverted,
                            });
                        }
                    }
                }
            }

            let i_for_res = i_rem_acc.sum().max(0.0);
            if deal.reserve.is_some() && self.reserve_bal < reserve_target && i_for_res > 0.0 {
                let dep = i_for_res.min(reserve_target - self.reserve_bal);
                self.reserve_bal += dep;
                reserve_deposit += dep;
                i_rem_acc.add(-dep);
            }

            let i_for_turbo = i_rem_acc.sum().max(0.0);
            if deal.turbo.enabled
                && period >= deal.turbo.start_month
                && i_for_turbo > 0.0
                && (!deal.turbo.activate_on_oc_breach_only || any_test_breached)
            {
                let turbo_budget = deal.turbo.excess_spread_share * i_for_turbo;
                let mut turbo_rem = turbo_budget;
                for &target_idx in &deal.turbo.target_tranche_indices {
                    if turbo_rem <= 0.0 {
                        break;
                    }
                    if target_idx >= num_rated {
                        continue;
                    }
                    if self.cur_pik[target_idx] > 0.0 {
                        let dp = turbo_rem.min(self.cur_pik[target_idx]);
                        self.cur_pik[target_idx] -= dp;
                        self.pik_paid[target_idx] += dp;
                        turbo_rem -= dp;
                    }
                    if turbo_rem > 0.0 && self.cur_bal[target_idx] > 0.0 {
                        let dn = turbo_rem.min(self.cur_bal[target_idx]);
                        self.cum_prin_paid[target_idx].add(dn);
                        self.cur_bal[target_idx] =
                            (init_bal[target_idx] - self.cum_prin_paid[target_idx].sum()).max(0.0);
                        self.turbo_prin_paid[target_idx] += dn;
                        turbo_rem -= dn;
                    }
                }
                let turbo_used = turbo_budget - turbo_rem;
                i_rem_acc.add(-turbo_used);
            }

            let i_tail = i_rem_acc.sum().max(0.0);
            let mut unallocated_excess = 0.0_f64;
            if let Some(eq_idx) = equity_idx {
                self.int_paid[eq_idx] += i_tail;
            } else {
                unallocated_excess += i_tail;
            }

            let mut p_rem_acc = NeumaierAccumulator::new();
            p_rem_acc.add(p.total_principal_proceeds);

            if unpaid_fee > 0.0 {
                let p_avail = p_rem_acc.sum().max(0.0);
                if p_avail > 0.0 {
                    let cure = p_avail.min(unpaid_fee);
                    p_rem_acc.add(-cure);
                    fees_paid += cure;
                    unpaid_fee -= cure;
                }
            }
            let _ = unpaid_fee;
            for j in 0..num_rated {
                if self.unpaid_senior_int[j] > 0.0 {
                    let p_avail = p_rem_acc.sum().max(0.0);
                    if p_avail > 0.0 {
                        let cure = p_avail.min(self.unpaid_senior_int[j]);
                        p_rem_acc.add(-cure);
                        self.int_paid[j] += cure;
                        self.unpaid_senior_int[j] -= cure;
                    }
                }
            }

            for j in 0..num_rated {
                let mut p_avail = p_rem_acc.sum().max(0.0);
                if p_avail <= 0.0 {
                    break;
                }
                if self.cur_pik[j] > 0.0 {
                    let dp = p_avail.min(self.cur_pik[j]);
                    self.cur_pik[j] -= dp;
                    self.pik_paid[j] += dp;
                    p_rem_acc.add(-dp);
                    p_avail = p_rem_acc.sum().max(0.0);
                }
                if p_avail > 0.0 && self.cur_bal[j] > 0.0 {
                    let dn = p_avail.min(self.cur_bal[j]);
                    self.cum_prin_paid[j].add(dn);
                    self.cur_bal[j] = (init_bal[j] - self.cum_prin_paid[j].sum()).max(0.0);
                    self.reg_prin_paid[j] += dn;
                    p_rem_acc.add(-dn);
                }
            }

            let p_tail = p_rem_acc.sum().max(0.0);
            if let Some(eq_idx) = equity_idx {
                self.reg_prin_paid[eq_idx] += p_tail;
                self.cum_prin_paid[eq_idx].add(p_tail);
                self.cur_bal[eq_idx] =
                    (init_bal[eq_idx] - self.cum_prin_paid[eq_idx].sum()).max(0.0);
            } else {
                unallocated_excess += p_tail;
            }

            let mut sources = NeumaierAccumulator::new();
            sources.add(p.gross_interest);
            sources.add(p.total_principal_proceeds);
            sources.add(reserve_draw);

            let mut uses = NeumaierAccumulator::new();
            uses.add(fees_paid);
            uses.add(reserve_deposit);
            uses.add(unallocated_excess);

            for j in 0..m {
                uses.add(self.int_paid[j]);
                uses.add(self.pik_paid[j]);
                uses.add(self.reg_prin_paid[j]);
                uses.add(self.div_prin_paid[j]);
                uses.add(self.turbo_prin_paid[j]);

                let mut cf_acc = NeumaierAccumulator::new();
                cf_acc.add(self.int_paid[j]);
                cf_acc.add(self.pik_paid[j]);
                cf_acc.add(self.reg_prin_paid[j]);
                cf_acc.add(self.div_prin_paid[j]);
                cf_acc.add(self.turbo_prin_paid[j]);
                let total_cf = cf_acc.sum();

                tranche_cash_flows[j].push(TranchePeriodCashFlow {
                    period,
                    beginning_balance: self.beg_bal[j],
                    beginning_pik_balance: self.beg_pik[j],
                    coupon_rate_annual: self.annual_coupons[j],
                    interest_due: self.int_due[j],
                    interest_paid: self.int_paid[j],
                    pik_capitalized: self.pik_cap[j],
                    pik_paid: self.pik_paid[j],
                    unpaid_senior_shortfall: self.unpaid_senior_int[j],
                    regular_principal_paid: self.reg_prin_paid[j],
                    diversion_principal_paid: self.div_prin_paid[j],
                    turbo_principal_paid: self.turbo_prin_paid[j],
                    ending_balance: self.cur_bal[j],
                    ending_pik_balance: self.cur_pik[j],
                    total_cash_flow: total_cf,
                });
            }

            let signed_diff = sources.diff(uses);
            let abs_diff = signed_diff.abs();
            if abs_diff > max_period_imbalance {
                max_period_imbalance = abs_diff;
            }
            if abs_diff > deal.conservation_tolerance {
                return Err(LoanpriceError::WaterfallInvariantViolation {
                    period,
                    imbalance: signed_diff,
                    tolerance: deal.conservation_tolerance,
                });
            }
            total_sources_acc.merge(sources);
            total_uses_acc.merge(uses);

            prev_pipe_par = p.pipeline_default_par;
            prev_pipe_rec = p.pipeline_expected_recovery;

            if triggered_call {
                break;
            }
        }

        let finalized_collateral = if call_executed_month.is_some() {
            summarize_collateral_periods(deal.collateral.initial_balance, realized_periods)
        } else {
            collateral.clone()
        };

        Ok(WaterfallResult {
            collateral: finalized_collateral,
            tranche_cash_flows,
            trigger_history,
            first_breach_period,
            breach_counts: self.breach_counts.clone(),
            call_executed_month,
            max_period_imbalance,
            total_sources_minus_uses: total_sources_acc.diff(total_uses_acc),
        })
    }
}

/// Execute the multi-tranche waterfall against a pre-computed [`CollateralSchedule`].
pub fn run_waterfall_from_collateral(
    deal: &DealSpec,
    collateral: &CollateralSchedule,
    index_rates: Option<&[f64]>,
    forced_call_month: Option<u32>,
) -> Result<WaterfallResult> {
    let pre = WaterfallPrecomputed::new(deal)?;
    if collateral.periods.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "collateral",
            "collateral schedule must contain at least one period",
        ));
    }
    if let Some(m) = forced_call_month {
        if m == 0 {
            return Err(LoanpriceError::invalid_input(
                "forced_call_month",
                "forced_call_month must be >= 1",
            ));
        }
    }
    if let Some(rates) = index_rates {
        if rates.is_empty() || rates.iter().any(|v| !v.is_finite()) {
            return Err(LoanpriceError::invalid_input(
                "index_rates",
                "index_rates must be non-empty and finite when provided",
            ));
        }
    }
    let mut ws = WaterfallWorkspace::new(&pre);
    ws.run_deterministic_from_collateral_into(
        deal,
        &pre,
        collateral,
        index_rates,
        forced_call_month,
        false,
    )
}

#[inline]
fn tranche_annual_coupon_from_rate(coupon: TrancheCoupon, idx_rate: f64) -> f64 {
    match coupon {
        TrancheCoupon::Fixed(r) => r,
        TrancheCoupon::Floating { spread, floor, cap } => {
            let mut rate = (idx_rate + spread).max(floor);
            if let Some(c) = cap {
                rate = rate.min(c);
            }
            rate.max(0.0)
        }
        TrancheCoupon::ResidualEquity => 0.0,
    }
}

fn tranche_annual_coupon(
    coupon: TrancheCoupon,
    index_rates: Option<&[f64]>,
    period_idx: usize,
) -> f64 {
    let idx_rate = index_rates.map_or(0.0, |rates| rates[period_idx.min(rates.len() - 1)]);
    tranche_annual_coupon_from_rate(coupon, idx_rate)
}

#[cold]
#[inline(never)]
fn apply_oc_breach_mc_cold(
    ts: &mut [TrancheMcState],
    breach_count: &mut u32,
    numerator: f64,
    denominator: f64,
    trigger_ratio: f64,
    i_rem_acc: &mut NeumaierAccumulator,
) {
    let req = (denominator - numerator / trigger_ratio).max(0.0);
    let budget = i_rem_acc.sum().max(0.0).min(req).min(denominator);
    let mut rem = budget;
    for st in ts.iter_mut() {
        if rem <= 0.0 {
            break;
        }
        if st.cur_pik > 0.0 {
            let dp = rem.min(st.cur_pik);
            st.cur_pik -= dp;
            st.pik_paid += dp;
            rem -= dp;
        }
        if rem > 0.0 && st.cur_bal > 0.0 {
            let dn = rem.min(st.cur_bal);
            st.cum_prin_paid.add(dn);
            st.cur_bal = (st.init_bal - st.cum_prin_paid.sum()).max(0.0);
            st.div_prin_paid += dn;
            rem -= dn;
        }
    }
    i_rem_acc.add(-(budget - rem));
    *breach_count += 1;
}

#[cold]
#[inline(never)]
fn apply_ic_breach_mc_cold(
    ts: &mut [TrancheMcState],
    breach_count: &mut u32,
    numerator: f64,
    denominator: f64,
    trigger_ratio: f64,
    i_rem_acc: &mut NeumaierAccumulator,
) {
    let mut delta_i = (denominator - numerator / trigger_ratio).max(0.0);
    let mut req_acc = NeumaierAccumulator::new();
    let j_len = ts.len();
    for u in 0..j_len {
        let cu = ts[u].monthly_coupon;
        let carry = ts[u].cur_bal + ts[u].cur_pik;
        if carry > 0.0 && delta_i > 0.0 {
            if cu > 0.0 {
                let xu = carry.min(delta_i / cu);
                req_acc.add(xu);
                delta_i = (delta_i - cu * xu).max(0.0);
            } else {
                let junior_paying = ts[(u + 1)..j_len]
                    .iter()
                    .any(|st| st.monthly_coupon > 0.0 && (st.cur_bal + st.cur_pik) > 0.0);
                if junior_paying {
                    req_acc.add(carry);
                }
            }
        }
    }
    let req = req_acc.sum();
    let budget = i_rem_acc.sum().max(0.0).min(req);
    let mut rem = budget;
    for st in ts.iter_mut() {
        if rem <= 0.0 {
            break;
        }
        if st.cur_pik > 0.0 {
            let dp = rem.min(st.cur_pik);
            st.cur_pik -= dp;
            st.pik_paid += dp;
            rem -= dp;
        }
        if rem > 0.0 && st.cur_bal > 0.0 {
            let dn = rem.min(st.cur_bal);
            st.cum_prin_paid.add(dn);
            st.cur_bal = (st.init_bal - st.cum_prin_paid.sum()).max(0.0);
            st.div_prin_paid += dn;
            rem -= dn;
        }
    }
    i_rem_acc.add(-(budget - rem));
    *breach_count += 1;
}

#[cold]
#[inline(never)]
fn report_invariant_violation_cold(period: u32, imbalance: f64, tolerance: f64) -> Result<()> {
    Err(LoanpriceError::WaterfallInvariantViolation {
        period,
        imbalance,
        tolerance,
    })
}

struct DiversionBuffers<'a> {
    init_bal: &'a [f64],
    cum_prin_paid: &'a mut [NeumaierAccumulator],
    cur_pik: &'a mut [f64],
    cur_bal: &'a mut [f64],
    pik_paid: &'a mut [f64],
    div_prin_paid: &'a mut [f64],
}

impl DiversionBuffers<'_> {
    fn apply(self, budget: f64, range: std::ops::RangeInclusive<usize>) -> f64 {
        let mut rem = budget;
        for u in range {
            if rem <= 0.0 {
                break;
            }
            if self.cur_pik[u] > 0.0 {
                let dp = rem.min(self.cur_pik[u]);
                self.cur_pik[u] -= dp;
                self.pik_paid[u] += dp;
                rem -= dp;
            }
            if rem > 0.0 && self.cur_bal[u] > 0.0 {
                let dn = rem.min(self.cur_bal[u]);
                self.cum_prin_paid[u].add(dn);
                self.cur_bal[u] = (self.init_bal[u] - self.cum_prin_paid[u].sum()).max(0.0);
                self.div_prin_paid[u] += dn;
                rem -= dn;
            }
        }
        budget - rem
    }
}

fn summarize_collateral_periods(
    initial_balance: f64,
    periods: Vec<CollateralPeriodCashFlow>,
) -> CollateralSchedule {
    let mut total_interest = NeumaierAccumulator::new();
    let mut total_sched = NeumaierAccumulator::new();
    let mut total_prep = NeumaierAccumulator::new();
    let mut total_defaults = NeumaierAccumulator::new();
    let mut total_recoveries = NeumaierAccumulator::new();
    let mut total_losses = NeumaierAccumulator::new();
    for p in &periods {
        total_interest.add(p.gross_interest);
        total_sched.add(p.scheduled_principal);
        total_prep.add(p.prepayment_principal);
        total_defaults.add(p.default_amount);
        total_recoveries.add(p.recovery_inflow);
        total_losses.add(p.realized_loss);
    }
    let end_bal = periods.last().map_or(initial_balance, |p| p.ending_balance);
    let end_pipe = periods.last().map_or(0.0, |p| p.pipeline_default_par);
    let mut accounted = NeumaierAccumulator::new();
    accounted.add(end_bal);
    accounted.add(end_pipe);
    accounted.add(total_sched.sum());
    accounted.add(total_prep.sum());
    accounted.add(total_recoveries.sum());
    accounted.add(total_losses.sum());
    CollateralSchedule {
        periods,
        total_interest: total_interest.sum(),
        total_scheduled_principal: total_sched.sum(),
        total_prepayments: total_prep.sum(),
        total_defaults: total_defaults.sum(),
        total_recoveries: total_recoveries.sum(),
        total_realized_losses: total_losses.sum(),
        balance_conservation_error: (initial_balance - accounted.sum()).abs(),
    }
}

/// Construct the canonical $500M 5-debt + equity (AAA/AA/A/BBB/BB/Equity), 360-month
/// benchmark CLO/RMBS structure with PSA prepayment, SDA default, 6-month LGD lag,
/// OC/IC diversion triggers, and turbo amortization.
pub fn canonical_clo_500m_benchmark_deal() -> DealSpec {
    let initial_balance = 500_000_000.0;
    DealSpec {
        name: "Canonical $500M 5-Tranche CLO/RMBS Benchmark".to_string(),
        collateral: CollateralPoolSpec {
            initial_balance,
            coupon: PoolCouponSpec::Floating {
                spread: 0.0375,
                floor: 0.0500,
                cap: Some(0.1400),
            },
            servicing_fee_rate: 0.0025,
            trustee_fee_rate: 0.0005,
            original_term_months: 360,
            remaining_term_months: 360,
            seasoning_months: 0,
            amortization: AmortizationType::LevelPay,
            prepayment: PrepaymentModel::Psa {
                multiplier: 1.5,
                ramp_months: 30,
                peak_cpr: 0.06,
            },
            default_model: DefaultModel::Sda { multiplier: 1.5 },
            recovery: RecoveryModel::FixedLgd {
                lgd: 0.40,
                lag_months: 6,
            },
            terminal_recovery: TerminalRecoveryPolicy::CollectPostMaturity,
        },
        tranches: vec![
            TrancheSpec {
                name: "AAA".to_string(),
                seniority: TrancheSeniority::Aaa,
                initial_balance: 315_000_000.0, // 63.0%
                coupon: TrancheCoupon::Floating {
                    spread: 0.0135,
                    floor: 0.0135,
                    cap: None,
                },
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
            TrancheSpec {
                name: "AA".to_string(),
                seniority: TrancheSeniority::Aa,
                initial_balance: 60_000_000.0, // 12.0%
                coupon: TrancheCoupon::Floating {
                    spread: 0.0185,
                    floor: 0.0185,
                    cap: None,
                },
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
            TrancheSpec {
                name: "A".to_string(),
                seniority: TrancheSeniority::A,
                initial_balance: 35_000_000.0, // 7.0%
                coupon: TrancheCoupon::Floating {
                    spread: 0.0250,
                    floor: 0.0250,
                    cap: None,
                },
                deferrable: true,
                issue_price: 1.0,
                turbo_eligible: false,
            },
            TrancheSpec {
                name: "BBB".to_string(),
                seniority: TrancheSeniority::Bbb,
                initial_balance: 30_000_000.0, // 6.0%
                coupon: TrancheCoupon::Floating {
                    spread: 0.0365,
                    floor: 0.0365,
                    cap: None,
                },
                deferrable: true,
                issue_price: 1.0,
                turbo_eligible: true,
            },
            TrancheSpec {
                name: "BB".to_string(),
                seniority: TrancheSeniority::Bb,
                initial_balance: 20_000_000.0, // 4.0%
                coupon: TrancheCoupon::Floating {
                    spread: 0.0650,
                    floor: 0.0650,
                    cap: None,
                },
                deferrable: true,
                issue_price: 0.98,
                turbo_eligible: true,
            },
            TrancheSpec {
                name: "Equity".to_string(),
                seniority: TrancheSeniority::Equity,
                initial_balance: 40_000_000.0, // 8.0%
                coupon: TrancheCoupon::ResidualEquity,
                deferrable: false,
                issue_price: 0.95,
                turbo_eligible: false,
            },
        ],
        coverage_tests: vec![
            CoverageTestSpec {
                name: "Class AA OC Test".to_string(),
                test_type: CoverageTestType::Overcollateralization,
                tested_tranche_index: 1,
                trigger_ratio: 1.22,
                defaulted_collateral_haircut: 1.0,
            },
            CoverageTestSpec {
                name: "Class AA IC Test".to_string(),
                test_type: CoverageTestType::InterestCoverage,
                tested_tranche_index: 1,
                trigger_ratio: 1.20,
                defaulted_collateral_haircut: 1.0,
            },
            CoverageTestSpec {
                name: "Class BBB OC Test".to_string(),
                test_type: CoverageTestType::Overcollateralization,
                tested_tranche_index: 3,
                trigger_ratio: 1.08,
                defaulted_collateral_haircut: 1.0,
            },
            CoverageTestSpec {
                name: "Class BB OC Test".to_string(),
                test_type: CoverageTestType::Overcollateralization,
                tested_tranche_index: 4,
                trigger_ratio: 1.04,
                defaulted_collateral_haircut: 1.0,
            },
        ],
        turbo: TurboAmortizationSpec {
            enabled: true,
            start_month: 61,
            target_tranche_indices: vec![4, 3],
            excess_spread_share: 0.50,
            activate_on_oc_breach_only: false,
        },
        reserve: Some(ReserveAccountSpec {
            initial_balance: 2_500_000.0,
            target_balance: 1_000_000.0,
            target_factor_of_collateral: 0.005,
        }),
        call_spec: CallSpec {
            cleanup_call_factor: Some(0.10),
            optional_redemption_month: Some(24),
            call_price_factor: 1.0,
        },
        conservation_tolerance: 1e-8,
    }
}
