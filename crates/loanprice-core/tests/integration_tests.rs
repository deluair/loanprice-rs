//! Comprehensive Stage 6 integration and property test suite for `loanprice-core`.
//!
//! Covers:
//! 1. Exact closed-form analytical solutions (checked to 1e-10 or tighter).
//! 2. Finite-difference verification of analytical sensitivities/derivatives.
//! 3. Monte Carlo unbiasedness and confidence-interval coverage on synthetic DGPs.
//! 4. Numerical invariance (scaling, row permutation, multi-thread bit determinism).
//! 5. Edge cases, rank-deficient/singular inputs, NaN/Inf rejection, and real empirical datasets.

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use loanprice_core::analytics::{
    analyze_all_tranches_parallel, analyze_tranche, brent_root, compute_duration_convexity,
    compute_effective_duration_convexity, compute_wal, compute_yield_to_worst, compute_z_spread,
    newton_brent_root, solve_irr, solve_loan_eir, RootSolverConfig, WorstScenario,
};
use loanprice_core::collateral::{
    cdr_to_mdr, cpr_to_smm, frye_jacobs_lgd, mdr_to_cdr, project_collateral_pool,
    project_collateral_pool_stochastic, psa_cpr, sda_cdr, smm_to_cpr, vasicek_conditional_mdr,
    AmortizationType, CollateralPoolSpec, DefaultModel, PoolCouponSpec, PrepaymentModel,
    RecoveryModel, TerminalRecoveryPolicy,
};
use loanprice_core::curve::{
    bootstrap_par_curve, zero_curve_from_ust_points, InterpolationMethod, ParYieldQuote, ZeroCurve,
};
use loanprice_core::io::{
    load_fdic_call_reports_csv, load_securitization_csv, load_ust_yield_curve_csv, parse_csv,
    parse_csv_reader, read_csv_file, write_csv_file, JsonValue,
};
use loanprice_core::linalg::{
    bivariate_normal_cdf, chi2_cdf, cholesky_lower, dot_product_unrolled4, empirical_quantile,
    f_dist_cdf, jacobi_eigen_symmetric, ln_gamma, log_sum_exp, lu_solve, neumaier_sum,
    normal_inv_cdf, normal_pdf, qr_householder, qr_solve_least_squares, regularized_gamma_p,
    regularized_incomplete_beta, student_t_cdf, student_t_inv_cdf, sum_unrolled4,
    var_and_expected_shortfall, Matrix, NeumaierAccumulator, WelfordStats,
};
use loanprice_core::raroc::{
    basel_asset_correlation, basel_irb_capital, basel_maturity_adjustment, evaluate_raroc_analytic,
    evaluate_raroc_monte_carlo, solve_raroc_batch_analytic_parallel,
    solve_raroc_hurdle_coupon_analytic, solve_raroc_hurdle_coupon_monte_carlo,
    EconomicCapitalMethod, ExposureClass, LoanAmortization, LoanExposureSpec,
    StochasticRarocConfig,
};
use loanprice_core::rng::{CorrelatedNormalSampler, Xoshiro256PlusPlus};
use loanprice_core::stochastic::{
    generate_scenario_path, run_monte_carlo_waterfall, solve_oas_from_mean_discounted_cf,
    ShortRateModel, StochasticMarketConfig,
};
use loanprice_core::waterfall::{
    canonical_clo_500m_benchmark_deal, run_waterfall, CallSpec, CoverageTestSpec, CoverageTestType,
    DealSpec, ReserveAccountSpec, TrancheCoupon, TrancheSeniority, TrancheSpec,
    TurboAmortizationSpec,
};
use loanprice_core::LoanpriceError;

fn max_matrix_diff(a: &Matrix, b: &Matrix) -> f64 {
    assert_eq!(a.rows(), b.rows());
    assert_eq!(a.cols(), b.cols());
    a.as_slice()
        .iter()
        .zip(b.as_slice().iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn temp_file_path(prefix: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    env::temp_dir().join(format!("{prefix}_{}_{nanos}.{ext}", process::id()))
}

fn sample_corporate_loan() -> LoanExposureSpec {
    LoanExposureSpec {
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
    }
}

fn sample_ust_quotes() -> Vec<ParYieldQuote> {
    vec![
        ParYieldQuote {
            maturity_years: 0.25,
            par_yield: 0.0439,
            frequency: 2,
        },
        ParYieldQuote {
            maturity_years: 0.50,
            par_yield: 0.0458,
            frequency: 2,
        },
        ParYieldQuote {
            maturity_years: 1.0,
            par_yield: 0.0469,
            frequency: 2,
        },
        ParYieldQuote {
            maturity_years: 2.0,
            par_yield: 0.0472,
            frequency: 2,
        },
        ParYieldQuote {
            maturity_years: 5.0,
            par_yield: 0.0470,
            frequency: 2,
        },
        ParYieldQuote {
            maturity_years: 10.0,
            par_yield: 0.0486,
            frequency: 2,
        },
        ParYieldQuote {
            maturity_years: 30.0,
            par_yield: 0.0524,
            frequency: 2,
        },
    ]
}

// ============================================================================
// SECTION A: Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

#[test]
fn exact_closed_form_level_pay_collateral_amortization() {
    let b0 = 25_000_000.0;
    let wac = 0.06;
    let r = wac / 12.0; // 0.005 exact
    let n = 120_u32;
    let spec = CollateralPoolSpec {
        initial_balance: b0,
        coupon: PoolCouponSpec::Fixed { annual_wac: wac },
        servicing_fee_rate: 0.0024,
        trustee_fee_rate: 0.0006,
        original_term_months: n,
        remaining_term_months: n,
        seasoning_months: 0,
        amortization: AmortizationType::LevelPay,
        prepayment: PrepaymentModel::ConstantCpr(0.0),
        default_model: DefaultModel::ConstantCdr(0.0),
        recovery: RecoveryModel::FixedLgd {
            lgd: 0.40,
            lag_months: 0,
        },
        terminal_recovery: TerminalRecoveryPolicy::CollectPostMaturity,
    };
    let sched = project_collateral_pool(&spec, None).expect("level pay projection");
    assert_eq!(sched.periods.len(), n as usize);
    assert!(sched.balance_conservation_error < 1e-10);

    let pmt = b0 * r / (1.0 - (1.0 + r).powi(-(n as i32)));
    for (idx, p) in sched.periods.iter().enumerate() {
        let t = (idx + 1) as i32;
        let expected_beg =
            b0 * (1.0 - (1.0 + r).powi(t - 1 - (n as i32))) / (1.0 - (1.0 + r).powi(-(n as i32)));
        let expected_end = if t == n as i32 {
            0.0
        } else {
            b0 * (1.0 - (1.0 + r).powi(t - (n as i32))) / (1.0 - (1.0 + r).powi(-(n as i32)))
        };
        assert!((p.beginning_balance - expected_beg).abs() <= 1e-12 * b0);
        assert!((p.ending_balance - expected_end).abs() <= 1e-12 * b0);
        assert!((p.gross_interest + p.scheduled_principal - pmt).abs() <= 1e-12 * b0);
        assert!((p.servicing_fee - expected_beg * 0.0002).abs() <= 1e-12 * b0);
        assert!((p.trustee_fee - expected_beg * 0.00005).abs() <= 1e-12 * b0);
    }
    assert!((sched.total_scheduled_principal - b0).abs() <= 1e-11 * b0);
}

#[test]
fn exact_closed_form_bullet_and_io_amortization() {
    let b0 = 10_000_000.0;
    let wac = 0.072;
    let bullet_spec = CollateralPoolSpec {
        initial_balance: b0,
        coupon: PoolCouponSpec::Fixed { annual_wac: wac },
        servicing_fee_rate: 0.0,
        trustee_fee_rate: 0.0,
        original_term_months: 36,
        remaining_term_months: 36,
        seasoning_months: 0,
        amortization: AmortizationType::Bullet,
        prepayment: PrepaymentModel::ConstantCpr(0.0),
        default_model: DefaultModel::ConstantCdr(0.0),
        recovery: RecoveryModel::FixedLgd {
            lgd: 0.4,
            lag_months: 0,
        },
        terminal_recovery: TerminalRecoveryPolicy::CollectPostMaturity,
    };
    let bullet = project_collateral_pool(&bullet_spec, None).expect("bullet");
    for period in bullet.periods.iter().take(35) {
        assert_eq!(period.scheduled_principal, 0.0);
        assert!((period.gross_interest - b0 * (wac / 12.0)).abs() < 1e-10);
    }
    assert!((bullet.periods[35].scheduled_principal - b0).abs() < 1e-10);
    assert!(bullet.periods[35].ending_balance.abs() < 1e-10);

    let io_spec = CollateralPoolSpec {
        amortization: AmortizationType::InterestOnlyThenAmortizing { io_months: 12 },
        ..bullet_spec
    };
    let io = project_collateral_pool(&io_spec, None).expect("io");
    for period in io.periods.iter().take(12) {
        assert_eq!(period.scheduled_principal, 0.0);
        assert!((period.ending_balance - b0).abs() < 1e-10);
    }
    assert!(io.periods[12].scheduled_principal > 0.0);
    assert!(io.periods[35].ending_balance.abs() < 1e-10);
    assert!((io.total_scheduled_principal - b0).abs() < 1e-8);
}

#[test]
fn exact_closed_form_prepay_default_conversions_and_psa_sda() {
    for &c in &[0.0, 1e-7, 0.005, 0.06, 0.25, 0.75] {
        let smm = cpr_to_smm(c).expect("smm");
        let exact_smm = 1.0 - (1.0 - c).powf(1.0 / 12.0);
        assert!((smm - exact_smm).abs() < 1e-15);
        assert!((smm_to_cpr(smm).expect("roundtrip cpr") - c).abs() < 1e-14);

        let mdr = cdr_to_mdr(c).expect("mdr");
        assert!((mdr - exact_smm).abs() < 1e-15);
        assert!((mdr_to_cdr(mdr).expect("roundtrip cdr") - c).abs() < 1e-14);
    }

    assert!((psa_cpr(1, 1.0, 30, 0.06).expect("psa 1") - 0.002).abs() < 1e-15);
    assert!((psa_cpr(15, 2.0, 30, 0.06).expect("psa 15") - 0.06).abs() < 1e-15);
    assert!((psa_cpr(30, 1.75, 30, 0.06).expect("psa 30") - 0.105).abs() < 1e-15);
    assert!((psa_cpr(180, 1.75, 30, 0.06).expect("psa 180") - 0.105).abs() < 1e-15);

    assert!((sda_cdr(1, 1.0).expect("sda 1") - 0.0002).abs() < 1e-15);
    assert!((sda_cdr(30, 1.0).expect("sda 30") - 0.0060).abs() < 1e-15);
    assert!((sda_cdr(31, 1.0).expect("sda 31") - 0.0060).abs() < 1e-15);
    assert!((sda_cdr(60, 1.0).expect("sda 60") - 0.0060).abs() < 1e-15);
    assert!((sda_cdr(90, 1.0).expect("sda 90") - 0.00315).abs() < 1e-15);
    assert!((sda_cdr(120, 1.0).expect("sda 120") - 0.0003).abs() < 1e-15);
    assert!((sda_cdr(240, 2.5).expect("sda 240") - 0.00075).abs() < 1e-15);
}

#[test]
fn exact_closed_form_par_bond_irr_eir_and_negative_irr() {
    let cfg = RootSolverConfig::default();
    let par = 100_000.0;
    let rm = 0.005;
    let mut cfs = vec![par * rm; 60];
    cfs[59] += par;

    let irr = solve_irr(par, &cfs, cfg).expect("par irr");
    assert!((irr.periodic_rate - rm).abs() < 1e-13);
    assert!((irr.nominal_annual_rate - 0.06).abs() < 1e-12);
    assert!((irr.bond_equivalent_yield - 2.0 * ((1.0 + rm).powi(6) - 1.0)).abs() < 1e-12);
    assert!((irr.effective_annual_rate - ((1.0 + rm).powi(12) - 1.0)).abs() < 1e-12);
    assert!(irr.npv_residual.abs() < 1e-9);

    // 1-period exact closed-form IFRS 9 EIR: P_0 = principal*(1 - fee) + tx_cost
    let cf_1m = [101_000.0];
    let eir = solve_loan_eir(100_000.0, 0.02, 500.0, &cf_1m, cfg).expect("1m eir");
    let expected_p0 = 100_000.0 * 0.98 + 500.0; // 98,500
    let expected_rm = 101_000.0 / expected_p0 - 1.0;
    assert!((eir.periodic_rate - expected_rm).abs() < 1e-13);

    // 1-period exact negative IRR: 75,000 returned on 100,000 outlay => r_m = -0.25
    let neg = solve_irr(100_000.0, &[75_000.0], cfg).expect("neg irr");
    assert!((neg.periodic_rate - (-0.25)).abs() < 1e-12);
}

#[test]
fn exact_closed_form_zero_coupon_duration_convexity_and_wal() {
    let n = 60; // 5 years
    let mut cfs = vec![0.0; n];
    cfs[n - 1] = 1_000.0;
    let rm = 0.004;
    let dc = compute_duration_convexity(&cfs, rm).expect("zero coupon dc");

    let t_yrs = 5.0;
    let expected_mac = t_yrs;
    let expected_mod = t_yrs / (1.0 + rm);
    let expected_conv = (60.0 * 61.0 / 144.0) / ((1.0 + rm) * (1.0 + rm));
    let price = 1_000.0 / (1.0 + rm).powi(60);
    let expected_dv01 = price * expected_mod * 1e-4;

    assert!((dc.macaulay_duration - expected_mac).abs() < 1e-12);
    assert!((dc.modified_duration - expected_mod).abs() < 1e-12);
    assert!((dc.analytic_convexity - expected_conv).abs() < 1e-12);
    assert!((dc.dv01 - expected_dv01).abs() < 1e-12);

    // Exact WAL check: 30% at month 6 (0.5y), 70% at month 24 (2.0y) => 1.55y
    let mut prin = vec![0.0; 24];
    prin[5] = 30.0;
    prin[23] = 70.0;
    let wal = compute_wal(&prin).expect("wal");
    assert!((wal - 1.55).abs() < 1e-14);
}

#[test]
fn exact_closed_form_z_spread_and_curve_forward_identities() {
    let cfg = RootSolverConfig::default();
    let z0 = 0.035;
    let flat = ZeroCurve::flat(z0).expect("flat curve");
    let rm = 0.005;
    let mut cfs = vec![1_000.0 * rm; 36];
    cfs[35] += 1_000.0;

    // Par price with continuous yield y_cont = 12 * ln(1 + rm) => exact Z-spread = y_cont - z0
    let zs = compute_z_spread(&cfs, 1_000.0, &flat, cfg).expect("z_spread");
    let expected_zs = 12.0 * rm.ln_1p() - z0;
    assert!((zs - expected_zs).abs() < 1e-12);

    // Curve bootstrapping par-repricing and forward telescope identity across all 3 interpolators
    let quotes = sample_ust_quotes();
    for interp in [
        InterpolationMethod::LogLinearDiscount,
        InterpolationMethod::LinearZero,
        InterpolationMethod::MonotoneCubicHermite,
    ] {
        let curve = bootstrap_par_curve(&quotes, interp).expect("bootstrap");
        if interp == InterpolationMethod::LogLinearDiscount {
            for q in &quotes {
                if q.maturity_years > 0.5 {
                    let n_c = (q.maturity_years * 2.0).round() as usize;
                    let c = q.par_yield / 2.0;
                    let mut pv = 0.0;
                    for k in 1..=n_c {
                        let t = (k as f64) * 0.5;
                        let cf = if k == n_c { 1.0 + c } else { c };
                        pv += cf * curve.discount_factor(t).expect("df");
                    }
                    assert!(
                        (pv - 1.0).abs() < 1e-12,
                        "interp={interp:?} tenor={}",
                        q.maturity_years
                    );
                }
            }
        }
        let ll_curve =
            bootstrap_par_curve(&quotes, InterpolationMethod::LogLinearDiscount).unwrap();
        for q in &quotes {
            assert!(
                (curve.discount_factor(q.maturity_years).unwrap()
                    - ll_curve.discount_factor(q.maturity_years).unwrap())
                .abs()
                    < 1e-14
            );
        }
        let d1 = curve.discount_factor(1.5).expect("d1");
        let d2 = curve.discount_factor(7.5).expect("d2");
        let f12 = curve.forward_rate(1.5, 7.5).expect("f12");
        assert!((d2 - d1 * (-f12 * 6.0).exp()).abs() < 1e-14);

        let shifted = curve.parallel_shift(25.0).expect("shift");
        assert!(
            (shifted.zero_rate(5.0).unwrap() - curve.zero_rate(5.0).unwrap() - 0.0025).abs()
                < 1e-13
        );

        let mdfs = curve.monthly_discount_factors(12).expect("mdfs");
        assert_eq!(mdfs.len(), 12);
        assert!((mdfs[11] - curve.discount_factor(1.0).unwrap()).abs() < 1e-14);
    }
}

#[test]
fn exact_closed_form_oc_ic_cure_pik_reserve_turbo_and_calls() {
    let deal = DealSpec {
        name: "Exact Algebraic Waterfall Features".to_string(),
        collateral: CollateralPoolSpec {
            initial_balance: 100_000_000.0,
            coupon: PoolCouponSpec::Fixed { annual_wac: 0.10 },
            servicing_fee_rate: 0.0025,
            trustee_fee_rate: 0.0005,
            original_term_months: 60,
            remaining_term_months: 60,
            seasoning_months: 0,
            amortization: AmortizationType::Bullet,
            prepayment: PrepaymentModel::ConstantCpr(0.0),
            default_model: DefaultModel::ConstantCdr(0.06),
            recovery: RecoveryModel::FixedLgd {
                lgd: 0.50,
                lag_months: 2,
            },
            terminal_recovery: TerminalRecoveryPolicy::CollectPostMaturity,
        },
        tranches: vec![
            TrancheSpec {
                name: "AAA".to_string(),
                seniority: TrancheSeniority::Aaa,
                initial_balance: 70_000_000.0,
                coupon: TrancheCoupon::Fixed(0.05),
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
            TrancheSpec {
                name: "BBB".to_string(),
                seniority: TrancheSeniority::Bbb,
                initial_balance: 20_000_000.0,
                coupon: TrancheCoupon::Fixed(0.08),
                deferrable: true,
                issue_price: 1.0,
                turbo_eligible: true,
            },
            TrancheSpec {
                name: "Equity".to_string(),
                seniority: TrancheSeniority::Equity,
                initial_balance: 10_000_000.0,
                coupon: TrancheCoupon::ResidualEquity,
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
        ],
        coverage_tests: vec![
            CoverageTestSpec {
                name: "AAA OC".to_string(),
                test_type: CoverageTestType::Overcollateralization,
                tested_tranche_index: 0,
                trigger_ratio: 1.43, // Breaches quickly due to 6% CDR
                defaulted_collateral_haircut: 1.0,
            },
            CoverageTestSpec {
                name: "AAA+BBB IC".to_string(),
                test_type: CoverageTestType::InterestCoverage,
                tested_tranche_index: 1,
                trigger_ratio: 1.90,
                defaulted_collateral_haircut: 1.0,
            },
        ],
        turbo: TurboAmortizationSpec {
            enabled: true,
            start_month: 2,
            target_tranche_indices: vec![1],
            excess_spread_share: 0.50,
            activate_on_oc_breach_only: false,
        },
        reserve: Some(ReserveAccountSpec {
            initial_balance: 500_000.0,
            target_balance: 500_000.0,
            target_factor_of_collateral: 0.005,
        }),
        call_spec: CallSpec {
            cleanup_call_factor: Some(0.15),
            optional_redemption_month: Some(36),
            call_price_factor: 1.0,
        },
        conservation_tolerance: 1e-8,
    };

    let wf = run_waterfall(&deal, None, None).expect("waterfall with all features");
    assert!(wf.max_period_imbalance < 1e-8);
    assert!(wf.total_sources_minus_uses.abs() < 1e-7);
    assert_eq!(wf.collateral.periods.len(), 62);

    // Explicit optional redemption call at month 36
    let wf_call = run_waterfall(&deal, None, Some(36)).expect("optional call at 36");
    assert_eq!(wf_call.call_executed_month, Some(36));
    assert_eq!(wf_call.collateral.periods.len(), 36);
    assert!(wf_call.max_period_imbalance < 1e-8);

    // Check exact algebraic OC cure formula at period 1
    let oc_p1 = wf
        .trigger_history
        .iter()
        .find(|t| t.period == 1 && t.test_index == 0)
        .expect("oc p1");
    assert!(oc_p1.breached);
    let expected_req = (oc_p1.denominator - oc_p1.numerator / oc_p1.threshold).max(0.0);
    assert!((oc_p1.cure_amount_required - expected_req).abs() < 1e-8);
    if (oc_p1.diverted_interest - oc_p1.cure_amount_required).abs() < 1e-8 {
        let post_oc = oc_p1.numerator / (oc_p1.denominator - oc_p1.diverted_interest);
        assert!((post_oc - oc_p1.threshold).abs() < 1e-11);
    }

    // Verify PIK capitalization or turbo paydown occurred on BBB
    let total_turbo_bbb: f64 = wf.tranche_cash_flows[1]
        .iter()
        .map(|p| p.turbo_principal_paid)
        .sum();
    let total_pik_bbb: f64 = wf.tranche_cash_flows[1]
        .iter()
        .map(|p| p.pik_capitalized)
        .sum();
    assert!(total_turbo_bbb > 0.0 || total_pik_bbb > 0.0);

    // Premium optional call YTW must pick month 12 when called at 12, 24, 36
    let mut no_turbo_deal = deal.clone();
    no_turbo_deal.turbo.enabled = false;
    let ytw = compute_yield_to_worst(
        &no_turbo_deal,
        0,
        70_000_000.0 * 1.03,
        None,
        &[12, 24, 36],
        RootSolverConfig::default(),
    )
    .expect("ytw");
    assert_eq!(ytw.worst_scenario, WorstScenario::OptionalCall(12));
}

#[test]
fn exact_closed_form_basel_irb_correlations_maturity_and_raroc_hurdle() {
    let pd: f64 = 0.02;
    let psi50 = (1.0 - (-50.0 * pd).exp()) / (1.0 - (-50.0_f64).exp());
    let expected_corp = 0.12 * psi50 + 0.24 * (1.0 - psi50);
    assert!(
        (basel_asset_correlation(pd, ExposureClass::Corporate).unwrap() - expected_corp).abs()
            < 1e-14
    );

    let expected_sme_25 = expected_corp - 0.04 * (1.0 - (25.0 - 5.0) / 45.0);
    assert!(
        (basel_asset_correlation(
            pd,
            ExposureClass::SmeCorporate {
                annual_sales_millions: 25.0
            }
        )
        .unwrap()
            - expected_sme_25)
            .abs()
            < 1e-14
    );
    assert!(
        (basel_asset_correlation(
            pd,
            ExposureClass::SmeCorporate {
                annual_sales_millions: 100.0
            }
        )
        .unwrap()
            - expected_corp)
            .abs()
            < 1e-14
    );
    assert!(
        (basel_asset_correlation(pd, ExposureClass::ResidentialMortgage).unwrap() - 0.15).abs()
            < 1e-15
    );
    assert!(
        (basel_asset_correlation(pd, ExposureClass::QualifyingRevolving).unwrap() - 0.04).abs()
            < 1e-15
    );

    let psi35 = (1.0 - (-35.0 * pd).exp()) / (1.0 - (-35.0_f64).exp());
    let expected_other = 0.03 * psi35 + 0.16 * (1.0 - psi35);
    assert!(
        (basel_asset_correlation(pd, ExposureClass::OtherRetail).unwrap() - expected_other).abs()
            < 1e-14
    );

    let b = (0.11852 - 0.05478 * pd.ln()).powi(2);
    let expected_ma = (1.0 + (3.5 - 2.5) * b) / (1.0 - 1.5 * b);
    assert!(
        (basel_maturity_adjustment(pd, 3.5, ExposureClass::Corporate).unwrap() - expected_ma).abs()
            < 1e-14
    );
    assert!(
        (basel_maturity_adjustment(pd, 10.0, ExposureClass::OtherRetail).unwrap() - 1.0).abs()
            < 1e-15
    );

    let spec = sample_corporate_loan();
    let cap = basel_irb_capital(&spec).unwrap();
    let hurdle = solve_raroc_hurdle_coupon_analytic(&spec).unwrap();
    let op_cost = spec.operating_cost_rate * cap.ead + spec.fixed_operating_cost;
    let fees = spec.origination_fee_rate * spec.drawn_principal
        + spec.commitment_fee_rate * spec.undrawn_commitment;
    let exact_c = spec.funding_rate
        + (op_cost + cap.expected_loss - fees
            + (spec.hurdle_rate / (1.0 - spec.tax_rate) - spec.capital_return_rate)
                * cap.economic_capital)
            / spec.drawn_principal;

    assert!((hurdle.breakeven_coupon - exact_c).abs() < 1e-14);
    assert!(hurdle.eva_residual.abs() < 1e-8);
    assert!((hurdle.achieved_raroc_after_tax - spec.hurdle_rate).abs() < 1e-13);
}

#[test]
fn exact_closed_form_special_functions_and_linear_algebra() {
    // 1. Matrix arithmetic + Cholesky + LU + Householder QR normal equations + Jacobi
    let a = Matrix::from_row_major(3, 3, vec![4.0, 1.0, -1.0, 1.0, 3.0, 0.5, -1.0, 0.5, 2.5])
        .expect("spd");
    let l = cholesky_lower(&a).expect("cholesky");
    let llt = l.matmul(&l.transpose().unwrap()).unwrap();
    assert!(max_matrix_diff(&llt, &a) < 1e-14);

    let rhs = vec![1.0, 2.0, -3.0];
    let x_lu = lu_solve(&a, &rhs).expect("lu");
    let ax = a.matvec(&x_lu).expect("matvec");
    for i in 0..3 {
        assert!((ax[i] - rhs[i]).abs() < 1e-14);
    }

    let design =
        Matrix::from_row_major(5, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0])
            .unwrap();
    let y = vec![1.0, 3.0, 5.0, 7.0, 9.0]; // Exact y = 1 + 2x
    let (q, r) = qr_householder(&design).unwrap();
    assert!(max_matrix_diff(&q.matmul(&r).unwrap(), &design) < 1e-13);
    let beta = qr_solve_least_squares(&design, &y).unwrap();
    assert!((beta[0] - 1.0).abs() < 1e-13);
    assert!((beta[1] - 2.0).abs() < 1e-13);

    // Normal equations X^T (y - X beta) == 0
    let resid: Vec<f64> = y
        .iter()
        .zip(design.matvec(&beta).unwrap().iter())
        .map(|(yi, yhi)| yi - yhi)
        .collect();
    let xt_r = design.transpose().unwrap().matvec(&resid).unwrap();
    assert!(xt_r.iter().all(|v| v.abs() < 1e-12));

    let (evals, evecs) = jacobi_eigen_symmetric(&a, 1e-14, 100).unwrap();
    let trace_a = a.get(0, 0).unwrap() + a.get(1, 1).unwrap() + a.get(2, 2).unwrap();
    assert!((neumaier_sum(&evals) - trace_a).abs() < 1e-13);
    let ortho = evecs.transpose().unwrap().matmul(&evecs).unwrap();
    assert!(max_matrix_diff(&ortho, &Matrix::identity(3).unwrap()) < 1e-13);
    assert!((sum_unrolled4(&evals) - trace_a).abs() < 1e-13);

    // 2. Special functions
    assert!((ln_gamma(6.0).unwrap() - 120.0_f64.ln()).abs() < 1e-14);
    assert!(
        (regularized_gamma_p(2.0, 3.0).unwrap() - (1.0 - 4.0 * (-3.0_f64).exp())).abs() < 1e-14
    );
    assert!((chi2_cdf(6.0, 4.0).unwrap() - (1.0 - 4.0 * (-3.0_f64).exp())).abs() < 1e-14);
    assert!((regularized_incomplete_beta(0.25, 2.0, 1.0).unwrap() - 0.0625).abs() < 1e-14);
    assert!((student_t_cdf(1.0, 1.0).unwrap() - 0.75).abs() < 1e-14);
    let t_q = student_t_inv_cdf(0.95, 8.0).unwrap();
    assert!((student_t_cdf(t_q, 8.0).unwrap() - 0.95).abs() < 1e-12);
    assert!(
        (f_dist_cdf(4.0, 1.0, 15.0).unwrap() - (2.0 * student_t_cdf(2.0, 15.0).unwrap() - 1.0))
            .abs()
            < 1e-13
    );
    assert!(
        (bivariate_normal_cdf(0.0, 0.0, 0.5).unwrap() - (0.25 + (0.5_f64).asin() / (2.0 * PI)))
            .abs()
            < 1e-13
    );

    // 3. Exact Acerbi-Tasche ES for [1, 2, ..., 100] at alpha = 0.95 (m = 95 => avg of 96..=100 = 98.0)
    let losses: Vec<f64> = (1..=100).map(|i| i as f64).collect();
    let (var95, es95) = var_and_expected_shortfall(&losses, 0.95).unwrap();
    assert!((var95 - 95.05).abs() < 1e-12);
    assert!((es95 - 98.0).abs() < 1e-12);
}

#[test]
fn exact_closed_form_vasicek_and_frye_jacobs_quadrature_identities() {
    let p0 = 0.0025;
    let lgd0 = 0.42;
    let rho = 0.22;
    let n_grid = 2_400;
    let y_min = -9.0;
    let y_max = 9.0;
    let dy = (y_max - y_min) / (n_grid as f64);

    let mut mdr_acc = NeumaierAccumulator::new();
    let mut el_acc = NeumaierAccumulator::new();
    for i in 0..=n_grid {
        let y = y_min + (i as f64) * dy;
        let w = if i == 0 || i == n_grid { 0.5 * dy } else { dy } * normal_pdf(y);
        let mdr = vasicek_conditional_mdr(p0, rho, y).unwrap();
        let lgd = frye_jacobs_lgd(p0, lgd0, rho, mdr).unwrap();
        mdr_acc.add(w * mdr);
        el_acc.add(w * mdr * lgd);
    }
    assert!((mdr_acc.sum() - p0).abs() < 1e-12);
    assert!((el_acc.sum() - p0 * lgd0).abs() < 1e-12);
}

// ============================================================================
// SECTION B: Finite-Difference Verification of Analytical Derivatives/Hessians
// ============================================================================

#[test]
fn finite_diff_duration_and_convexity_first_and_second_derivatives() {
    let mut cfs = vec![400.0; 120];
    cfs[119] += 100_000.0;
    let y_ann = 0.048;
    let rm = y_ann / 12.0;
    let dc = compute_duration_convexity(&cfs, rm).expect("dc");

    let price_at = |r_annual: f64| -> f64 {
        let r_m = r_annual / 12.0;
        let mut acc = NeumaierAccumulator::new();
        for (i, &cf) in cfs.iter().enumerate() {
            acc.add(cf * (1.0 + r_m).powi(-((i + 1) as i32)));
        }
        acc.sum()
    };

    let dy = 1e-5;
    let p0 = price_at(y_ann);
    let p_dn = price_at(y_ann - dy);
    let p_up = price_at(y_ann + dy);
    let (fd_dur, fd_conv, fd_dv01) =
        compute_effective_duration_convexity(p0, p_dn, p_up, dy).expect("fd");

    assert!(
        (dc.modified_duration - fd_dur).abs() < 1e-7,
        "analytic={} vs fd={}",
        dc.modified_duration,
        fd_dur
    );
    assert!(
        (dc.analytic_convexity - fd_conv).abs() < 1e-4,
        "analytic={} vs fd={}",
        dc.analytic_convexity,
        fd_conv
    );
    assert!((dc.dv01 - fd_dv01).abs() / dc.dv01.abs() < 1e-7);
}

#[test]
fn finite_diff_zero_curve_instantaneous_forward_rates() {
    let quotes = sample_ust_quotes();
    let h = 1e-5;
    let test_tenors = [0.75, 1.5, 3.25, 7.5, 18.0];

    for interp in [
        InterpolationMethod::LogLinearDiscount,
        InterpolationMethod::LinearZero,
        InterpolationMethod::MonotoneCubicHermite,
    ] {
        let curve = bootstrap_par_curve(&quotes, interp).expect("bootstrap");
        for &t in &test_tenors {
            let analytic_fwd = curve.instantaneous_forward_rate(t).expect("inst fwd");
            let ln_d_up = curve.discount_factor(t + h).unwrap().ln();
            let ln_d_dn = curve.discount_factor(t - h).unwrap().ln();
            let fd_fwd = -(ln_d_up - ln_d_dn) / (2.0 * h);
            assert!(
                (analytic_fwd - fd_fwd).abs() < 1e-7,
                "interp={interp:?} t={t}: analytic={analytic_fwd} vs fd={fd_fwd}"
            );
        }
    }
}

#[test]
fn finite_diff_z_spread_and_oas_pv_derivatives() {
    let cfg = RootSolverConfig::default();
    let curve = bootstrap_par_curve(&sample_ust_quotes(), InterpolationMethod::LogLinearDiscount)
        .expect("curve");
    let mut cfs = vec![420.0; 48];
    cfs[47] += 100_000.0;

    let z_sp = compute_z_spread(&cfs, 98_500.0, &curve, cfg).expect("z_spread");
    let pv_z = |s: f64| -> f64 {
        let mut acc = NeumaierAccumulator::new();
        for (i, &cf) in cfs.iter().enumerate() {
            let t = ((i + 1) as f64) / 12.0;
            let zt = curve.zero_rate(t).unwrap();
            acc.add(cf * (-(zt + s) * t).exp());
        }
        acc.sum()
    };
    let analytic_dpv_ds = |s: f64| -> f64 {
        let mut acc = NeumaierAccumulator::new();
        for (i, &cf) in cfs.iter().enumerate() {
            let t = ((i + 1) as f64) / 12.0;
            let zt = curve.zero_rate(t).unwrap();
            acc.add(-t * cf * (-(zt + s) * t).exp());
        }
        acc.sum()
    };
    let h = 1e-6;
    let fd_deriv = (pv_z(z_sp + h) - pv_z(z_sp - h)) / (2.0 * h);
    assert!((analytic_dpv_ds(z_sp) - fd_deriv).abs() < 1e-5);

    // OAS PV first and second derivatives on mean_discounted_cf
    let mean_disc: Vec<f64> = cfs
        .iter()
        .enumerate()
        .map(|(i, &cf)| cf * curve.discount_factor(((i + 1) as f64) / 12.0).unwrap())
        .collect();
    let oas = solve_oas_from_mean_discounted_cf(&mean_disc, 98_500.0, cfg).expect("oas");
    assert!((oas.oas_decimal - z_sp).abs() < 1e-10);

    let pv_oas = |s: f64| -> f64 {
        mean_disc
            .iter()
            .enumerate()
            .map(|(i, &w)| w * (-s * ((i + 1) as f64) / 12.0).exp())
            .sum()
    };
    let s0 = oas.oas_decimal;
    let d1_analytic: f64 = mean_disc
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let t = ((i + 1) as f64) / 12.0;
            -t * w * (-s0 * t).exp()
        })
        .sum();
    let d2_analytic: f64 = mean_disc
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let t = ((i + 1) as f64) / 12.0;
            t * t * w * (-s0 * t).exp()
        })
        .sum();
    let hs = 1e-5;
    let d1_fd = (pv_oas(s0 + hs) - pv_oas(s0 - hs)) / (2.0 * hs);
    let d2_fd = (pv_oas(s0 + hs) - 2.0 * pv_oas(s0) + pv_oas(s0 - hs)) / (hs * hs);
    assert!((d1_analytic - d1_fd).abs() / d1_analytic.abs() < 1e-7);
    assert!((d2_analytic - d2_fd).abs() / d2_analytic.abs() < 1e-5);
}

#[test]
fn finite_diff_raroc_eva_coupon_gradient_analytic_and_mc() {
    let spec = sample_corporate_loan();
    let h = 1e-6;
    let mut spec_up = spec.clone();
    spec_up.coupon_rate += h;
    let mut spec_dn = spec.clone();
    spec_dn.coupon_rate -= h;

    let eva_up = evaluate_raroc_analytic(&spec_up).unwrap().eva;
    let eva_dn = evaluate_raroc_analytic(&spec_dn).unwrap().eva;
    let fd_grad = (eva_up - eva_dn) / (2.0 * h);
    let exact_grad = (1.0 - spec.tax_rate) * spec.drawn_principal;
    assert!((fd_grad - exact_grad).abs() < 1e-5);

    // Monte Carlo CRN finite-difference monotonicity and smoothness check on Bullet loan
    let mut bullet = spec.clone();
    bullet.amortization = LoanAmortization::Bullet;
    bullet.maturity_years = 1.0;
    let mc_cfg = StochasticRarocConfig {
        num_paths: 400,
        seed: 77,
        antithetic: true,
        num_threads: Some(2),
        short_rate: ShortRateModel::Vasicek {
            r0: 0.045,
            kappa: 0.2,
            theta: 0.045,
            sigma: 0.01,
        },
        corr_rate_credit: -0.2,
        credit_ar1_phi: 0.8,
        use_frye_jacobs_lgd: true,
        ec_method: EconomicCapitalMethod::MonteCarloVar { confidence: 0.99 },
    };
    let mut b_up = bullet.clone();
    b_up.coupon_rate += h;
    let mut b_dn = bullet.clone();
    b_dn.coupon_rate -= h;
    let mc_up = evaluate_raroc_monte_carlo(&b_up, &mc_cfg).unwrap();
    let mc_dn = evaluate_raroc_monte_carlo(&b_dn, &mc_cfg).unwrap();
    let mc_fd_grad = (mc_up.eva - mc_dn.eva) / (2.0 * h);
    assert!(mc_fd_grad > 0.0);
    // Bullet MC EVA sensitivity is close to (1 - tau) * A_drawn * survival * DF
    assert!((mc_fd_grad - exact_grad).abs() / exact_grad < 0.10);
}

#[test]
fn finite_diff_newton_brent_and_irr_derivative() {
    let cfg = RootSolverConfig::default();
    let f = |x: f64| -> f64 { x.powi(3) - 2.0 * x - 5.0 };
    let df_analytic = |x: f64| -> f64 { 3.0 * x.powi(2) - 2.0 };
    let h = 1e-6;
    for &x in &[1.0, 1.5, 2.0, 2.5, 3.0] {
        let fd = (f(x + h) - f(x - h)) / (2.0 * h);
        assert!((df_analytic(x) - fd).abs() < 1e-7);
    }

    let b_sol = brent_root(f, 1.0, 3.0, cfg).expect("brent");
    let nb_sol = newton_brent_root(|x| (f(x), df_analytic(x)), 2.0, 1.0, 3.0, cfg).expect("nb");
    assert!((b_sol.root - nb_sol.root).abs() < 1e-12);
    assert!(nb_sol.residual.abs() < 1e-14);
}

// ============================================================================
// SECTION C: Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ============================================================================

#[test]
fn mc_unbiasedness_and_ci_coverage_vasicek_bond_pricing() {
    // Exact discrete-time Vasicek zero-coupon bond price for D_M = exp(-dt * sum_{k=1}^M r_k)
    let r0: f64 = 0.045;
    let kappa: f64 = 0.30;
    let theta: f64 = 0.055;
    let sigma: f64 = 0.015;
    let horizon_months = 60_u32;
    let dt = 1.0 / 12.0;
    let exp_k = (-kappa * dt).exp();
    let vol_step = sigma * ((1.0 - (-2.0 * kappa * dt).exp()) / (2.0 * kappa)).sqrt();

    let mut mu_m = 0.0_f64;
    let mut var_m = 0.0_f64;
    for k in 1..=(horizon_months as i32) {
        let ek = (-f64::from(k) * kappa * dt).exp();
        mu_m += dt * (r0 * ek + theta * (1.0 - ek));
    }
    for j in 1..=(horizon_months as i32) {
        let rem = f64::from(horizon_months as i32 - j + 1);
        let w_j = dt * vol_step * (1.0 - (-rem * kappa * dt).exp()) / (1.0 - exp_k);
        var_m += w_j * w_j;
    }
    let exact_price = (-mu_m + 0.5 * var_m).exp();

    let sampler = CorrelatedNormalSampler::from_three_factor_corr(0.0, 0.0, 0.0).unwrap();
    let n_reps = 30_usize;
    let paths_per_rep = 250_usize; // 125 antithetic pairs per rep
    let mut covered = 0_usize;
    let mut grand_stats = WelfordStats::new();

    for rep in 0..n_reps {
        let cfg = StochasticMarketConfig {
            num_paths: paths_per_rep,
            horizon_months,
            seed: 10_000 + rep as u64,
            antithetic: true,
            num_threads: Some(1),
            short_rate: ShortRateModel::Vasicek {
                r0,
                kappa,
                theta,
                sigma,
            },
            corr_rate_credit: 0.0,
            corr_rate_prepay: 0.0,
            corr_credit_prepay: 0.0,
            credit_ar1_phi: 0.5,
            prepay_shock_vol: 0.0,
            mortgage_spread_over_short: 0.0,
        };
        let mut rep_stats = WelfordStats::new();
        for p in 0..(paths_per_rep / 2) {
            let path_a = generate_scenario_path(&cfg, &sampler, (2 * p) as u64, false).unwrap();
            let path_b = generate_scenario_path(&cfg, &sampler, (2 * p + 1) as u64, true).unwrap();
            let pair_avg = 0.5 * (path_a.discount_factors[59] + path_b.discount_factors[59]);
            rep_stats.push(pair_avg);
            grand_stats.push(pair_avg);
        }
        let ci_half = 1.96 * rep_stats.std_error();
        if (rep_stats.mean() - exact_price).abs() <= ci_half {
            covered += 1;
        }
    }

    let z_grand = (grand_stats.mean() - exact_price).abs() / grand_stats.std_error();
    assert!(
        z_grand < 3.5,
        "Vasicek bond price MC bias detected: mean={} exact={} se={} z={z_grand}",
        grand_stats.mean(),
        exact_price,
        grand_stats.std_error()
    );
    assert!(covered >= 24, "95% CI coverage too low: {covered}/{n_reps}");
}

#[test]
fn mc_unbiasedness_and_ci_coverage_hull_white_zero_curve() {
    let curve = bootstrap_par_curve(&sample_ust_quotes(), InterpolationMethod::LogLinearDiscount)
        .expect("ust curve");
    let exact_df_5y = curve.discount_factor(5.0).unwrap();
    let sampler = CorrelatedNormalSampler::from_three_factor_corr(0.0, 0.0, 0.0).unwrap();

    let n_reps = 20_usize;
    let pairs_per_rep = 120_usize;
    let mut covered = 0_usize;
    let mut grand = WelfordStats::new();

    for rep in 0..n_reps {
        let cfg = StochasticMarketConfig {
            num_paths: pairs_per_rep * 2,
            horizon_months: 60,
            seed: 50_000 + rep as u64,
            antithetic: true,
            num_threads: Some(1),
            short_rate: ShortRateModel::HullWhite {
                kappa: 0.15,
                sigma: 0.012,
                initial_curve: curve.clone(),
            },
            corr_rate_credit: 0.0,
            corr_rate_prepay: 0.0,
            corr_credit_prepay: 0.0,
            credit_ar1_phi: 0.5,
            prepay_shock_vol: 0.0,
            mortgage_spread_over_short: 0.0,
        };
        let mut rep_stats = WelfordStats::new();
        for p in 0..pairs_per_rep {
            let a = generate_scenario_path(&cfg, &sampler, (2 * p) as u64, false).unwrap();
            let b = generate_scenario_path(&cfg, &sampler, (2 * p + 1) as u64, true).unwrap();
            let avg = 0.5 * (a.discount_factors[59] + b.discount_factors[59]);
            rep_stats.push(avg);
            grand.push(avg);
        }
        if (rep_stats.mean() - exact_df_5y).abs() <= 1.96 * rep_stats.std_error() {
            covered += 1;
        }
    }
    let z = (grand.mean() - exact_df_5y).abs() / grand.std_error();
    assert!(z < 3.5, "HW 5Y DF bias: z={z}");
    assert!(
        covered >= 16,
        "HW 95% CI coverage too low: {covered}/{n_reps}"
    );
}

#[test]
fn mc_unbiasedness_and_ci_coverage_vasicek_credit_and_frye_jacobs() {
    let p0 = 0.004;
    let lgd0 = 0.45;
    let rho = 0.18;
    let target_el = p0 * lgd0;
    let sampler = CorrelatedNormalSampler::from_three_factor_corr(-0.2, -0.3, 0.1).unwrap();
    let curve = ZeroCurve::flat(0.045).unwrap();

    let n_reps = 40_usize;
    let pairs_per_rep = 200_usize;
    let mut covered_mdr = 0_usize;
    let mut covered_el = 0_usize;
    let mut grand_mdr = WelfordStats::new();
    let mut grand_el = WelfordStats::new();

    for rep in 0..n_reps {
        let cfg = StochasticMarketConfig {
            num_paths: pairs_per_rep * 2,
            horizon_months: 12,
            seed: 90_000 + rep as u64,
            antithetic: true,
            num_threads: Some(1),
            short_rate: ShortRateModel::HullWhite {
                kappa: 0.15,
                sigma: 0.01,
                initial_curve: curve.clone(),
            },
            corr_rate_credit: -0.2,
            corr_rate_prepay: -0.3,
            corr_credit_prepay: 0.1,
            credit_ar1_phi: 0.75,
            prepay_shock_vol: 0.05,
            mortgage_spread_over_short: 0.015,
        };
        let mut rep_mdr = WelfordStats::new();
        let mut rep_el = WelfordStats::new();
        for p in 0..pairs_per_rep {
            let a = generate_scenario_path(&cfg, &sampler, (2 * p) as u64, false).unwrap();
            let b = generate_scenario_path(&cfg, &sampler, (2 * p + 1) as u64, true).unwrap();
            let y_a = a.credit_factors[5];
            let y_b = b.credit_factors[5];
            let mdr_a = vasicek_conditional_mdr(p0, rho, y_a).unwrap();
            let mdr_b = vasicek_conditional_mdr(p0, rho, y_b).unwrap();
            let lgd_a = frye_jacobs_lgd(p0, lgd0, rho, mdr_a).unwrap();
            let lgd_b = frye_jacobs_lgd(p0, lgd0, rho, mdr_b).unwrap();

            let mdr_avg = 0.5 * (mdr_a + mdr_b);
            let el_avg = 0.5 * (mdr_a * lgd_a + mdr_b * lgd_b);
            rep_mdr.push(mdr_avg);
            rep_el.push(el_avg);
            grand_mdr.push(mdr_avg);
            grand_el.push(el_avg);
        }
        if (rep_mdr.mean() - p0).abs() <= 1.96 * rep_mdr.std_error() {
            covered_mdr += 1;
        }
        if (rep_el.mean() - target_el).abs() <= 1.96 * rep_el.std_error() {
            covered_el += 1;
        }
    }
    assert!((grand_mdr.mean() - p0).abs() / grand_mdr.std_error() < 3.5);
    assert!((grand_el.mean() - target_el).abs() / grand_el.std_error() < 3.5);
    assert!(covered_mdr >= 32, "MDR CI coverage {covered_mdr}/{n_reps}");
    assert!(covered_el >= 32, "EL CI coverage {covered_el}/{n_reps}");
}

#[test]
fn mc_correlated_3factor_covariance_and_antithetic_variance_reduction() {
    let rho_rc = -0.30;
    let rho_rp = -0.40;
    let rho_cp = 0.25;
    let sampler = CorrelatedNormalSampler::from_three_factor_corr(rho_rc, rho_rp, rho_cp).unwrap();
    let mut rng = Xoshiro256PlusPlus::from_seed(20261229);

    let n = 40_000_usize;
    let mut sum_sq = [0.0_f64; 3];
    let mut sum_01 = 0.0_f64;
    let mut sum_02 = 0.0_f64;
    let mut sum_12 = 0.0_f64;
    for _ in 0..(n / 2) {
        let (a, b) = sampler.sample_antithetic_pair(&mut rng).unwrap();
        for z in [a, b] {
            sum_sq[0] += z[0] * z[0];
            sum_sq[1] += z[1] * z[1];
            sum_sq[2] += z[2] * z[2];
            sum_01 += z[0] * z[1];
            sum_02 += z[0] * z[2];
            sum_12 += z[1] * z[2];
        }
    }
    let nf = n as f64;
    assert!((sum_sq[0] / nf - 1.0).abs() < 0.02);
    assert!((sum_sq[1] / nf - 1.0).abs() < 0.02);
    assert!((sum_sq[2] / nf - 1.0).abs() < 0.02);
    assert!((sum_01 / nf - rho_rc).abs() < 0.02);
    assert!((sum_02 / nf - rho_rp).abs() < 0.02);
    assert!((sum_12 / nf - rho_cp).abs() < 0.02);

    // Antithetic variance reduction check across independent seeds on Equity PV estimator
    let deal = canonical_clo_500m_benchmark_deal();
    let curve = ZeroCurve::flat(0.045).unwrap();
    let mut anti_means = WelfordStats::new();
    let mut plain_means = WelfordStats::new();
    for s in 0..16_u64 {
        let base = StochasticMarketConfig {
            num_paths: 64,
            horizon_months: deal.collateral.total_horizon_months(),
            seed: 7000 + s,
            antithetic: true,
            num_threads: Some(2),
            short_rate: ShortRateModel::HullWhite {
                kappa: 0.15,
                sigma: 0.012,
                initial_curve: curve.clone(),
            },
            corr_rate_credit: rho_rc,
            corr_rate_prepay: rho_rp,
            corr_credit_prepay: rho_cp,
            credit_ar1_phi: 0.85,
            prepay_shock_vol: 0.10,
            mortgage_spread_over_short: 0.018,
        };
        let mut non_anti = base.clone();
        non_anti.antithetic = false;

        let mc_anti =
            run_monte_carlo_waterfall(&deal, &base, None, RootSolverConfig::default()).unwrap();
        let mc_plain =
            run_monte_carlo_waterfall(&deal, &non_anti, None, RootSolverConfig::default()).unwrap();
        anti_means.push(mc_anti.tranches[5].present_value.mean);
        plain_means.push(mc_plain.tranches[5].present_value.mean);
    }
    assert!(
        anti_means.sample_variance() < plain_means.sample_variance(),
        "anti var={} >= plain var={}",
        anti_means.sample_variance(),
        plain_means.sample_variance()
    );
}

#[test]
fn mc_raroc_convergence_to_analytic_and_ci_coverage() {
    // On a 1-year bullet loan with zero rate vol and fixed LGD, discounted credit loss mean
    // should closely track analytical EL * exp(-r0 * 0.5) within Monte Carlo SE.
    let mut spec = sample_corporate_loan();
    spec.amortization = LoanAmortization::Bullet;
    spec.maturity_years = 1.0;
    spec.undrawn_commitment = 0.0;
    spec.pd = 0.03;
    spec.lgd = 0.50;

    let r0: f64 = 0.04;
    let n_reps = 15_usize;
    let mut covered = 0_usize;
    let mut grand_el = WelfordStats::new();
    let theoretical_disc_el = spec.drawn_principal * spec.pd * spec.lgd * (-r0 * 0.5).exp();

    for rep in 0..n_reps {
        let mc_cfg = StochasticRarocConfig {
            num_paths: 600,
            seed: 4242 + rep as u64,
            antithetic: true,
            num_threads: Some(2),
            short_rate: ShortRateModel::Vasicek {
                r0,
                kappa: 0.2,
                theta: r0,
                sigma: 0.0,
            },
            corr_rate_credit: 0.0,
            credit_ar1_phi: 0.0,
            use_frye_jacobs_lgd: false,
            ec_method: EconomicCapitalMethod::MonteCarloVar { confidence: 0.99 },
        };
        let res = evaluate_raroc_monte_carlo(&spec, &mc_cfg).unwrap();
        let se = res.mc_std_error.unwrap();
        grand_el.push(res.expected_loss);
        // Allow modest discretization delta (~1.5% for 12-step MDR approximation) + 2.5*SE
        if (res.expected_loss - theoretical_disc_el).abs() <= 2.5 * se + 0.02 * theoretical_disc_el
        {
            covered += 1;
        }
    }
    assert!(covered >= 12, "MC RAROC EL coverage={covered}/{n_reps}");
    assert!(
        (grand_el.mean() - theoretical_disc_el).abs() / theoretical_disc_el < 0.03,
        "mean={} vs theory={theoretical_disc_el}",
        grand_el.mean()
    );
}

// ============================================================================
// SECTION D: Numerical Invariance Tests (Scaling, Permutation, Multi-Thread)
// ============================================================================

#[test]
fn invariance_notional_scaling_waterfall_and_analytics() {
    let base_deal = canonical_clo_500m_benchmark_deal();
    let rates = vec![0.045; base_deal.collateral.total_horizon_months() as usize];
    let curve = ZeroCurve::flat(0.045).unwrap();
    let cfg = RootSolverConfig::default();

    let wf_base = run_waterfall(&base_deal, Some(&rates), None).unwrap();
    let an_base = analyze_all_tranches_parallel(
        &base_deal,
        &wf_base,
        Some(&curve),
        Some(&rates),
        Some(&[24, 36]),
        Some(2),
        cfg,
    )
    .unwrap();

    for &scale in &[0.01_f64, 100.0_f64] {
        let mut scaled = base_deal.clone();
        scaled.collateral.initial_balance *= scale;
        for tr in &mut scaled.tranches {
            tr.initial_balance *= scale;
        }
        if let Some(ref mut res) = scaled.reserve {
            res.initial_balance *= scale;
            res.target_balance *= scale;
        }
        scaled.conservation_tolerance *= scale.max(1.0);

        let wf_s = run_waterfall(&scaled, Some(&rates), None).unwrap();
        let an_s = analyze_all_tranches_parallel(
            &scaled,
            &wf_s,
            Some(&curve),
            Some(&rates),
            Some(&[24, 36]),
            Some(2),
            cfg,
        )
        .unwrap();

        assert_eq!(wf_base.call_executed_month, wf_s.call_executed_month);
        assert_eq!(wf_base.first_breach_period, wf_s.first_breach_period);
        assert_eq!(wf_base.breach_counts, wf_s.breach_counts);

        for (a, b) in an_base.iter().zip(an_s.iter()) {
            assert!((a.wal_years - b.wal_years).abs() < 1e-11);
            assert!((a.irr.effective_annual_rate - b.irr.effective_annual_rate).abs() < 1e-11);
            assert!(
                (a.duration_convexity.modified_duration - b.duration_convexity.modified_duration)
                    .abs()
                    < 1e-10
            );
            assert!((a.loss_severity - b.loss_severity).abs() < 1e-11);
            if let (Some(za), Some(zb)) = (a.z_spread_bps, b.z_spread_bps) {
                assert!((za - zb).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn invariance_notional_scaling_raroc_hurdle_coupon() {
    let base = sample_corporate_loan();
    let base_res = solve_raroc_hurdle_coupon_analytic(&base).unwrap();

    for &scale in &[0.05_f64, 50.0_f64] {
        let mut s = base.clone();
        s.drawn_principal *= scale;
        s.undrawn_commitment *= scale;
        s.transaction_cost *= scale;
        s.fixed_operating_cost *= scale;
        let res = solve_raroc_hurdle_coupon_analytic(&s).unwrap();
        assert!((res.breakeven_coupon - base_res.breakeven_coupon).abs() < 1e-13);
        assert!(
            (res.credit_spread_over_ftp_bps - base_res.credit_spread_over_ftp_bps).abs() < 1e-10
        );
        assert!(
            (res.raroc_breakdown.economic_capital
                - base_res.raroc_breakdown.economic_capital * scale)
                .abs()
                < 1e-6
        );
    }
}

#[test]
fn invariance_row_permutation_quantiles_var_es_and_batch_raroc() {
    let orig: Vec<f64> = (0..128)
        .map(|i| ((i as f64) * 0.37).sin().abs() * 50.0)
        .collect();
    // Deterministic permutation via index stride coprime to 128
    let mut perm = Vec::with_capacity(orig.len());
    for i in 0..orig.len() {
        perm.push(orig[(i * 37 + 11) % orig.len()]);
    }

    let (var_a, es_a) = var_and_expected_shortfall(&orig, 0.95).unwrap();
    let (var_b, es_b) = var_and_expected_shortfall(&perm, 0.95).unwrap();
    assert!((var_a - var_b).abs() < 1e-12);
    assert!((es_a - es_b).abs() < 1e-12);

    let mut orig_c = orig.clone();
    let mut perm_c = perm.clone();
    let q_a = empirical_quantile(&mut orig_c, 0.73).unwrap();
    let q_b = empirical_quantile(&mut perm_c, 0.73).unwrap();
    assert!((q_a - q_b).abs() < 1e-12);

    // WelfordStats permutation invariance (within floating-point tolerance)
    let mut w_a = WelfordStats::new();
    let mut w_b = WelfordStats::new();
    for &v in &orig {
        w_a.push(v);
    }
    for &v in &perm {
        w_b.push(v);
    }
    assert!((w_a.mean() - w_b.mean()).abs() < 1e-12);
    assert!((w_a.sample_variance() - w_b.sample_variance()).abs() < 1e-11);

    // Parallel batch RAROC row permutation invariance
    let specs: Vec<LoanExposureSpec> = (1..=16)
        .map(|k| {
            let mut s = sample_corporate_loan();
            s.pd = 0.003 * (k as f64);
            s.drawn_principal = 1_000_000.0 * (k as f64);
            s
        })
        .collect();
    let perm_idx: Vec<usize> = (0..16).map(|i| (i * 5 + 3) % 16).collect();
    let specs_perm: Vec<LoanExposureSpec> =
        perm_idx.iter().map(|&idx| specs[idx].clone()).collect();

    let res_orig = solve_raroc_batch_analytic_parallel(&specs, Some(3)).unwrap();
    let res_perm = solve_raroc_batch_analytic_parallel(&specs_perm, Some(3)).unwrap();
    for (pos, &orig_i) in perm_idx.iter().enumerate() {
        assert_eq!(
            res_perm[pos].breakeven_coupon.to_bits(),
            res_orig[orig_i].breakeven_coupon.to_bits()
        );
    }
}

#[test]
fn invariance_multithread_vs_singlethread_bit_determinism_waterfall_mc() {
    let deal = canonical_clo_500m_benchmark_deal();
    let curve =
        bootstrap_par_curve(&sample_ust_quotes(), InterpolationMethod::LogLinearDiscount).unwrap();
    let target_prices: Vec<f64> = deal
        .tranches
        .iter()
        .map(|t| t.issue_price * t.initial_balance)
        .collect();
    let cfg = RootSolverConfig::default();

    for short_rate in [
        ShortRateModel::Vasicek {
            r0: 0.045,
            kappa: 0.2,
            theta: 0.045,
            sigma: 0.012,
        },
        ShortRateModel::Cir {
            r0: 0.045,
            kappa: 0.25,
            theta: 0.045,
            sigma: 0.05,
        },
        ShortRateModel::HullWhite {
            kappa: 0.15,
            sigma: 0.012,
            initial_curve: curve.clone(),
        },
    ] {
        let mut m1 = StochasticMarketConfig {
            num_paths: 48,
            horizon_months: deal.collateral.total_horizon_months(),
            seed: 98765,
            antithetic: true,
            num_threads: Some(1),
            short_rate,
            corr_rate_credit: -0.25,
            corr_rate_prepay: -0.35,
            corr_credit_prepay: 0.20,
            credit_ar1_phi: 0.85,
            prepay_shock_vol: 0.10,
            mortgage_spread_over_short: 0.0185,
        };
        let r1 = run_monte_carlo_waterfall(&deal, &m1, Some(&target_prices), cfg).unwrap();
        m1.num_threads = Some(4);
        let r4 = run_monte_carlo_waterfall(&deal, &m1, Some(&target_prices), cfg).unwrap();

        assert_eq!(
            r1.trigger_breach_probabilities,
            r4.trigger_breach_probabilities
        );
        for j in 0..deal.tranches.len() {
            assert_eq!(
                r1.tranches[j].present_value.mean.to_bits(),
                r4.tranches[j].present_value.mean.to_bits()
            );
            assert_eq!(
                r1.tranches[j].present_value.var_999.to_bits(),
                r4.tranches[j].present_value.var_999.to_bits()
            );
            assert_eq!(
                r1.tranches[j].present_value.es_999.to_bits(),
                r4.tranches[j].present_value.es_999.to_bits()
            );
            assert_eq!(
                r1.tranches[j].oas.unwrap().oas_bps.to_bits(),
                r4.tranches[j].oas.unwrap().oas_bps.to_bits()
            );
        }
    }
}

#[test]
fn invariance_multithread_vs_singlethread_bit_determinism_raroc_and_analytics() {
    let spec = sample_corporate_loan();
    let cfg = RootSolverConfig::default();
    let mc1 = StochasticRarocConfig {
        num_paths: 400,
        seed: 555,
        antithetic: true,
        num_threads: Some(1),
        short_rate: ShortRateModel::Vasicek {
            r0: 0.045,
            kappa: 0.2,
            theta: 0.045,
            sigma: 0.012,
        },
        corr_rate_credit: -0.20,
        credit_ar1_phi: 0.80,
        use_frye_jacobs_lgd: true,
        ec_method: EconomicCapitalMethod::MonteCarloExpectedShortfall { confidence: 0.99 },
    };
    let mut mc4 = mc1.clone();
    mc4.num_threads = Some(4);

    let e1 = evaluate_raroc_monte_carlo(&spec, &mc1).unwrap();
    let e4 = evaluate_raroc_monte_carlo(&spec, &mc4).unwrap();
    assert_eq!(e1.eva.to_bits(), e4.eva.to_bits());
    assert_eq!(e1.es_loss.unwrap().to_bits(), e4.es_loss.unwrap().to_bits());

    let h1 = solve_raroc_hurdle_coupon_monte_carlo(&spec, &mc1, cfg).unwrap();
    let h4 = solve_raroc_hurdle_coupon_monte_carlo(&spec, &mc4, cfg).unwrap();
    assert_eq!(h1.breakeven_coupon.to_bits(), h4.breakeven_coupon.to_bits());

    // Analytics parallel parity across 1 vs 3 threads
    let deal = canonical_clo_500m_benchmark_deal();
    let rates = vec![0.045; deal.collateral.total_horizon_months() as usize];
    let wf = run_waterfall(&deal, Some(&rates), None).unwrap();
    let curve = ZeroCurve::flat(0.045).unwrap();
    let a1 = analyze_all_tranches_parallel(
        &deal,
        &wf,
        Some(&curve),
        Some(&rates),
        Some(&[24]),
        Some(1),
        cfg,
    )
    .unwrap();
    let a3 = analyze_all_tranches_parallel(
        &deal,
        &wf,
        Some(&curve),
        Some(&rates),
        Some(&[24]),
        Some(3),
        cfg,
    )
    .unwrap();
    for (x, y) in a1.iter().zip(a3.iter()) {
        assert_eq!(x.wal_years.to_bits(), y.wal_years.to_bits());
        assert_eq!(
            x.z_spread_bps.unwrap().to_bits(),
            y.z_spread_bps.unwrap().to_bits()
        );
    }
}

// ============================================================================
// SECTION E: Edge-Case, Robustness & Real Empirical Data Tests (ZERO panics!)
// ============================================================================

#[test]
fn robustness_nan_and_inf_rejection_all_modules() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Matrix::from_row_major(2, 2, vec![1.0, bad, 0.0, 1.0]).is_err());
        assert!(log_sum_exp(&[1.0, bad]).is_err());
        assert!(normal_inv_cdf(bad).is_err());
        assert!(bivariate_normal_cdf(0.0, 0.0, bad).is_err());
        assert!(cpr_to_smm(bad).is_err());
        assert!(psa_cpr(10, bad, 30, 0.06).is_err());
        assert!(sda_cdr(10, bad).is_err());
        assert!(ZeroCurve::flat(bad).is_err());
        assert!(solve_irr(bad, &[100.0], RootSolverConfig::default()).is_err());
        assert!(solve_irr(100.0, &[bad], RootSolverConfig::default()).is_err());
        assert!(compute_wal(&[bad]).is_err());
        assert!(compute_duration_convexity(&[100.0], bad).is_err());
        assert!(JsonValue::Float(bad).to_json_string().is_err());

        let mut bad_loan = sample_corporate_loan();
        bad_loan.pd = bad;
        assert!(bad_loan.validate().is_err());
        assert!(evaluate_raroc_analytic(&bad_loan).is_err());

        let mut bad_deal = canonical_clo_500m_benchmark_deal();
        bad_deal.collateral.initial_balance = bad;
        assert!(run_waterfall(&bad_deal, None, None).is_err());
    }
}

#[test]
fn robustness_singular_collinear_and_non_spd_matrices() {
    // Singular matrix in LU
    let sing = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(matches!(
        lu_solve(&sing, &[3.0, 6.0]),
        Err(LoanpriceError::SingularMatrix { .. })
    ));

    // Collinear / rank-deficient matrix in QR OLS
    let collin =
        Matrix::from_row_major(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0]).unwrap();
    assert!(matches!(
        qr_solve_least_squares(&collin, &[1.0, 2.0, 3.0, 4.0]),
        Err(LoanpriceError::SingularMatrix { .. })
    ));

    // Asymmetric matrix in Cholesky
    let asym = Matrix::from_row_major(2, 2, vec![1.0, 0.5, -0.5, 1.0]).unwrap();
    assert!(cholesky_lower(&asym).is_err());

    // Non-positive-definite symmetric matrix in Cholesky & CorrelatedNormalSampler
    let not_spd = Matrix::from_row_major(2, 2, vec![1.0, 1.2, 1.2, 1.0]).unwrap();
    assert!(matches!(
        cholesky_lower(&not_spd),
        Err(LoanpriceError::NotPositiveDefinite { .. })
    ));
    // Impossible 3-factor correlations: (0.9, 0.9, -0.9) is not PSD
    assert!(CorrelatedNormalSampler::from_three_factor_corr(0.9, 0.9, -0.9).is_err());

    // Dimension mismatches
    let rect = Matrix::from_row_major(2, 3, vec![1.0; 6]).unwrap();
    assert!(matches!(
        lu_solve(&rect, &[1.0, 2.0]),
        Err(LoanpriceError::DimensionMismatch { .. })
    ));
    assert!(dot_product_unrolled4(&[1.0], &[1.0, 2.0]).is_err());
}

#[test]
fn robustness_non_monotonic_curves_and_invalid_specs() {
    assert!(ZeroCurve::from_zero_rates(
        vec![2.0, 1.0],
        vec![0.04, 0.05],
        InterpolationMethod::LogLinearDiscount
    )
    .is_err());
    assert!(ZeroCurve::from_zero_rates(
        vec![1.0, 1.0],
        vec![0.04, 0.05],
        InterpolationMethod::LogLinearDiscount
    )
    .is_err());

    // Empty tranches or ResidualEquity not last
    let mut deal = canonical_clo_500m_benchmark_deal();
    deal.tranches.clear();
    assert!(deal.validate().is_err());

    let mut deal2 = canonical_clo_500m_benchmark_deal();
    deal2.tranches.swap(0, 5); // Equity moved to index 0
    assert!(deal2.validate().is_err());

    // Out-of-bounds coverage test index
    let mut deal3 = canonical_clo_500m_benchmark_deal();
    deal3.coverage_tests[0].tested_tranche_index = 99;
    assert!(deal3.validate().is_err());

    // Invalid loan bounds
    for mut bad in [
        sample_corporate_loan(),
        sample_corporate_loan(),
        sample_corporate_loan(),
    ] {
        bad.pd = 0.0;
        assert!(bad.validate().is_err());
        bad.pd = 0.01;
        bad.lgd = 1.5;
        assert!(bad.validate().is_err());
        bad.lgd = 0.45;
        bad.tax_rate = 1.0;
        assert!(bad.validate().is_err());
    }

    // Invalid StochasticMarketConfig
    let bad_mkt = StochasticMarketConfig {
        num_paths: 0,
        horizon_months: 12,
        seed: 1,
        antithetic: true,
        num_threads: Some(1),
        short_rate: ShortRateModel::Vasicek {
            r0: 0.04,
            kappa: 0.2,
            theta: 0.04,
            sigma: 0.01,
        },
        corr_rate_credit: 0.0,
        corr_rate_prepay: 0.0,
        corr_credit_prepay: 0.0,
        credit_ar1_phi: 0.5,
        prepay_shock_vol: 0.1,
        mortgage_spread_over_short: 0.01,
    };
    assert!(bad_mkt.validate().is_err());
}

#[test]
fn robustness_tiny_n_and_zero_coupon_boundary_cases() {
    // Welford N=0 and N=1
    let mut w0 = WelfordStats::new();
    assert_eq!(w0.count(), 0);
    assert_eq!(w0.mean(), 0.0);
    assert_eq!(w0.sample_variance(), 0.0);
    w0.push(42.0);
    assert_eq!(w0.count(), 1);
    assert_eq!(w0.mean(), 42.0);
    assert_eq!(w0.sample_variance(), 0.0);

    // Quantile N=1 and empty error
    assert_eq!(empirical_quantile(&mut [7.5], 0.99).unwrap(), 7.5);
    assert!(empirical_quantile(&mut [], 0.5).is_err());

    // 1-month collateral + 1-tranche equity-only deal + zero-coupon pool
    let tiny_deal = DealSpec {
        name: "1-Month Equity-Only Deal".to_string(),
        collateral: CollateralPoolSpec {
            initial_balance: 1_000_000.0,
            coupon: PoolCouponSpec::Fixed { annual_wac: 0.0 },
            servicing_fee_rate: 0.0,
            trustee_fee_rate: 0.0,
            original_term_months: 1,
            remaining_term_months: 1,
            seasoning_months: 0,
            amortization: AmortizationType::LevelPay,
            prepayment: PrepaymentModel::ConstantCpr(0.0),
            default_model: DefaultModel::ConstantCdr(0.0),
            recovery: RecoveryModel::FixedLgd {
                lgd: 0.5,
                lag_months: 0,
            },
            terminal_recovery: TerminalRecoveryPolicy::SettleAtMaturity {
                settlement_factor: 0.0,
            },
        },
        tranches: vec![TrancheSpec {
            name: "Equity".to_string(),
            seniority: TrancheSeniority::Equity,
            initial_balance: 1_000_000.0,
            coupon: TrancheCoupon::ResidualEquity,
            deferrable: false,
            issue_price: 1.0,
            turbo_eligible: false,
        }],
        coverage_tests: vec![],
        turbo: TurboAmortizationSpec {
            enabled: false,
            start_month: 1,
            target_tranche_indices: vec![],
            excess_spread_share: 0.0,
            activate_on_oc_breach_only: false,
        },
        reserve: None,
        call_spec: CallSpec {
            cleanup_call_factor: None,
            optional_redemption_month: None,
            call_price_factor: 1.0,
        },
        conservation_tolerance: 1e-8,
    };
    let wf = run_waterfall(&tiny_deal, None, None).expect("tiny deal");
    assert_eq!(wf.collateral.periods.len(), 1);
    assert!(wf.max_period_imbalance < 1e-10);
    assert!((wf.tranche_cash_flows[0][0].regular_principal_paid - 1_000_000.0).abs() < 1e-9);
    let an =
        analyze_tranche(&tiny_deal, &wf, 0, None, RootSolverConfig::default()).expect("analyze");
    assert!((an.wal_years - 1.0 / 12.0).abs() < 1e-14);
}

#[test]
fn robustness_cir_feller_violation_and_impaired_tranche_negative_irr() {
    // CIR with 2*kappa*theta < sigma^2 (0.002 < 0.09) -> feller_satisfied == Some(false), no NaN/Inf
    let deal = canonical_clo_500m_benchmark_deal();
    let mkt = StochasticMarketConfig {
        num_paths: 32,
        horizon_months: deal.collateral.total_horizon_months(),
        seed: 123,
        antithetic: true,
        num_threads: Some(2),
        short_rate: ShortRateModel::Cir {
            r0: 0.02,
            kappa: 0.05,
            theta: 0.02,
            sigma: 0.30,
        },
        corr_rate_credit: -0.2,
        corr_rate_prepay: -0.3,
        corr_credit_prepay: 0.1,
        credit_ar1_phi: 0.7,
        prepay_shock_vol: 0.1,
        mortgage_spread_over_short: 0.015,
    };
    let sampler = CorrelatedNormalSampler::from_three_factor_corr(-0.2, -0.3, 0.1).unwrap();
    let p = generate_scenario_path(&mkt, &sampler, 0, false).unwrap();
    assert!(p.short_rates.iter().all(|&r| r.is_finite() && r >= 0.0));
    assert!(p.discount_factors.iter().all(|&d| d.is_finite() && d > 0.0));

    // Also run stochastic collateral projection under non-Feller CIR
    let sched = project_collateral_pool_stochastic(
        &deal.collateral,
        &p.short_rates,
        &p.refi_rates,
        &p.credit_factors,
        &p.prepay_shocks,
    )
    .unwrap();
    assert!(sched.balance_conservation_error < 1e-6);

    let mc = run_monte_carlo_waterfall(
        &deal,
        &StochasticMarketConfig {
            horizon_months: deal.collateral.total_horizon_months(),
            ..mkt
        },
        None,
        RootSolverConfig::default(),
    )
    .unwrap();
    assert_eq!(mc.feller_satisfied, Some(false));

    // Impaired cash flows -> valid negative IRR, zero cash flows -> BracketFailure
    let cfg = RootSolverConfig::default();
    let neg_irr = solve_irr(100_000.0, &[12_000.0, 12_000.0, 12_000.0, 12_000.0], cfg).unwrap();
    assert!(neg_irr.periodic_rate < 0.0 && neg_irr.periodic_rate > -1.0);
    assert!(neg_irr.npv_residual.abs() < 1e-9);

    assert!(matches!(
        solve_irr(100_000.0, &[0.0, 0.0, 0.0], cfg),
        Err(LoanpriceError::BracketFailure { .. })
    ));
    assert!(matches!(
        brent_root(|x| x * x + 1.0, -2.0, 2.0, cfg),
        Err(LoanpriceError::BracketFailure { .. })
    ));
}

#[test]
fn robustness_csv_json_malformed_inputs_and_edge_cases() {
    assert!(parse_csv("").is_err());
    assert!(parse_csv("a,b\n1,\"unterminated").is_err());
    assert!(parse_csv_reader(Cursor::new(b"a,b\n1,\"unterminated\n")).is_err());

    let table = parse_csv("k,v,opt\n\"x,y\",bad,\n\"z\"\"w\",12.5,3\n").unwrap();
    assert!(table.cell_f64(0, "v").is_err());
    assert!(table.cell(0, "missing_col").is_err());
    assert!(table.cell(99, "v").is_err());
    assert_eq!(table.cell(0, "k").unwrap(), "x,y");
    assert_eq!(table.cell(1, "k").unwrap(), "z\"w");
    assert_eq!(table.cell_opt_f64(0, "opt").unwrap(), None);
    assert_eq!(table.cell_opt_f64(1, "opt").unwrap(), Some(3.0));

    // Round-trip write_csv_file + read_csv_file
    let tmp = temp_file_path("loanprice_csv_rt", "csv");
    write_csv_file(&tmp, &table).expect("write csv");
    let reloaded = read_csv_file(&tmp).expect("read csv");
    let _ = fs::remove_file(&tmp);
    assert_eq!(reloaded.headers, table.headers);
    assert_eq!(reloaded.rows, table.rows);

    // JSON escaping check
    let j = JsonValue::Object(vec![
        (
            "quote".to_string(),
            JsonValue::Str("a\"b\\c\nd".to_string()),
        ),
        ("neg_zero".to_string(), JsonValue::Float(-0.0)),
    ]);
    let s = j.to_json_string().unwrap();
    assert!(s.contains(r#""quote":"a\"b\\c\nd""#));
    assert!(s.contains(r#""neg_zero":0"#));
}

#[test]
fn empirical_real_data_validation_from_real_data_dir() {
    let real_dir = env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/rust-econ-fleet/real_data"));
    if !real_dir.exists() {
        return;
    }

    // 1. Real Federal Reserve Z.1 securitization balances
    let sec_rows = load_securitization_csv(&real_dir.join("securitization_real.csv"))
        .expect("load real securitization csv");
    assert_eq!(sec_rows.len(), 2_898);

    // 2. Real US Treasury CMT curve bootstrapping & par repricing
    let ust_pts = load_ust_yield_curve_csv(&real_dir.join("ust_yield_curve_real.csv"), None)
        .expect("load real ust csv");
    assert_eq!(ust_pts.len(), 14);
    let ust_curve = zero_curve_from_ust_points(&ust_pts, InterpolationMethod::LogLinearDiscount)
        .expect("bootstrap real ust");
    assert!(ust_curve.zero_rate(10.0).unwrap() > 0.0);

    // 3. Real FDIC Call Reports parallel RAROC pricing slice
    let fdic_rows =
        load_fdic_call_reports_csv(&real_dir.join("fdic_call_reports_real.csv"), Some(100))
            .expect("load real fdic csv");
    let specs: Vec<LoanExposureSpec> = fdic_rows
        .iter()
        .filter(|r| {
            r.total_loans_net > 50_000.0 && r.total_deposits > 50_000.0 && r.interest_expense > 0.0
        })
        .map(|r| {
            let pd = ((r.nonaccrual_loans + r.loans_90plus_past_due) / r.total_loans_net)
                .clamp(0.001, 0.20);
            let ftp = (r.interest_expense / r.total_deposits).clamp(0.005, 0.12);
            LoanExposureSpec {
                drawn_principal: r.total_loans_net * 1_000.0,
                undrawn_commitment: 0.0,
                ccf: 0.5,
                coupon_rate: ftp + 0.03,
                maturity_years: 3.0,
                amortization: LoanAmortization::Bullet,
                origination_fee_rate: 0.004,
                commitment_fee_rate: 0.0,
                transaction_cost: 0.0,
                funding_rate: ftp,
                operating_cost_rate: 0.003,
                fixed_operating_cost: 0.0,
                pd,
                lgd: 0.45,
                asset_correlation_override: None,
                exposure_class: ExposureClass::Corporate,
                capital_return_rate: ust_curve.zero_rate(1.0).unwrap(),
                tax_rate: 0.21,
                hurdle_rate: 0.15,
                confidence_level: 0.999,
            }
        })
        .collect();
    assert!(!specs.is_empty());
    let batch = solve_raroc_batch_analytic_parallel(&specs, Some(2)).expect("parallel fdic raroc");
    for h in &batch {
        assert!(h.breakeven_coupon > 0.0);
        assert!(h.eva_residual.abs() < 1e-5 * h.raroc_breakdown.ead);
    }

    // 4. Real-curve Hull-White 1F + $500M CLO/RMBS waterfall + OAS
    let deal = canonical_clo_500m_benchmark_deal();
    let market = StochasticMarketConfig {
        num_paths: 64,
        horizon_months: deal.collateral.total_horizon_months(),
        seed: 42,
        antithetic: true,
        num_threads: Some(2),
        short_rate: ShortRateModel::HullWhite {
            kappa: 0.15,
            sigma: 0.012,
            initial_curve: ust_curve,
        },
        corr_rate_credit: -0.25,
        corr_rate_prepay: -0.35,
        corr_credit_prepay: 0.20,
        credit_ar1_phi: 0.85,
        prepay_shock_vol: 0.10,
        mortgage_spread_over_short: 0.0185,
    };
    let target_prices: Vec<f64> = deal
        .tranches
        .iter()
        .map(|t| t.issue_price * t.initial_balance)
        .collect();
    let mc = run_monte_carlo_waterfall(
        &deal,
        &market,
        Some(&target_prices),
        RootSolverConfig::default(),
    )
    .expect("real curve hw mc");
    assert!(mc.tranches[0].oas.unwrap().price_residual.abs() < 1e-4 * target_prices[0]);
}

// ============================================================================
// SECTION F: Stage 7 Adversarial Numerical, Safety & Edge-Case Regressions
// ============================================================================

#[test]
fn audit_regression_erfc_and_basel_999_normal_inv_cdf_precision() {
    // Basel IRB 99.9% quantile lands at z / sqrt(2) ~= 2.185124; must achieve < 1e-15 accuracy.
    let z999 = normal_inv_cdf(0.999).expect("z999");
    assert!(
        (z999 - 3.090_232_306_167_813).abs() < 1e-14,
        "z999={z999:.17}"
    );
    // Test across the 1.2 crossover boundary
    for &p in &[
        1e-15,
        1e-12,
        1e-8,
        0.001,
        0.05,
        0.15,
        0.85,
        0.95,
        0.999,
        1.0 - 1e-12,
    ] {
        let z = normal_inv_cdf(p).expect("inv");
        let back = loanprice_core::linalg::normal_cdf(z);
        assert!(
            (back - p).abs() <= 5e-15 * p.min(1.0 - p).max(1e-15),
            "p={p}, z={z}, back={back}"
        );
    }
}

#[test]
fn audit_regression_student_t_inv_cdf_deep_tails_and_heavy_df() {
    // Deep tails previously suffered ~1.5e-4 relative error from 1-p cancellation and unscaled tol.
    let cases = [
        (1e-12, 5.0, -393.956_959_577_603_8_f64),
        (1e-8, 2.0, -7_071.067_705_799_458_f64),
        (1.0 - 1e-12, 10.0, 40.532_186_343_811_45_f64),
        (0.975, 10_000.0, 1.960_201_239_890_626_f64),
    ];
    for &(p, df, exact) in &cases {
        let got = student_t_inv_cdf(p, df).expect("t_inv");
        let rel = (got - exact).abs() / exact.abs();
        assert!(
            rel < 1e-11,
            "t_inv({p}, {df}): got={got:.15e}, exact={exact:.15e}, rel={rel:.3e}"
        );
    }
    // Heavy-tailed df = 0.5 at p = 1e-8 previously hit 1e15 bracket cap
    let heavy = student_t_inv_cdf(1e-8, 0.5).expect("heavy df=0.5");
    assert!(heavy.is_finite() && heavy < -1e15);
}

#[test]
fn audit_regression_regularized_gamma_p_large_df() {
    // Large chi2 degrees of freedom (df = 10_000, 20_000) previously hit 500-iter cap
    let p5000 = regularized_gamma_p(5_000.0, 5_000.0).expect("a=5000");
    assert!((p5000 - 0.501_880_634_033_817_3).abs() < 1e-10);
    let p10000 = regularized_gamma_p(10_000.0, 10_000.0).expect("a=10000");
    assert!((p10000 - 0.501_329_808_339_955_2).abs() < 1e-10);
    assert!(chi2_cdf(20_000.0, 20_000.0).expect("chi2 20k") > 0.5);
}

#[test]
fn audit_regression_qr_and_lu_extreme_scaling() {
    // Tiny well-conditioned system (cond = 1) must NOT be rejected by .max(1.0)
    let tiny = Matrix::from_row_major(2, 2, vec![1e-15, 0.0, 0.0, 1e-15]).unwrap();
    let x_tiny = lu_solve(&tiny, &[1e-15, 2e-15]).expect("tiny lu_solve");
    assert!((x_tiny[0] - 1.0).abs() < 1e-14);
    assert!((x_tiny[1] - 2.0).abs() < 1e-14);

    // Cholesky on tiny SPD covariance matrix (1e-10 * I)
    let tiny_cov = Matrix::from_row_major(2, 2, vec![1e-10, 0.0, 0.0, 1e-10]).unwrap();
    let l_cov = cholesky_lower(&tiny_cov).expect("tiny cholesky");
    assert!((l_cov.get(0, 0).unwrap() - 1e-5).abs() < 1e-15);

    // QR at 1e200 must not overflow to NaN; QR at 1e-200 must not underflow and skip reflector
    let big_qr = Matrix::from_row_major(3, 2, vec![1e200, 2e200, 3e200, 4e200, 5e200, 6e200])
        .expect("big qr");
    let (q_big, r_big) = qr_householder(&big_qr).expect("qr big");
    assert!(q_big.as_slice().iter().all(|v| v.is_finite()));
    assert!(r_big.as_slice().iter().all(|v| v.is_finite()));
    assert_eq!(r_big.get(1, 0).unwrap(), 0.0);
    assert_eq!(r_big.get(2, 0).unwrap(), 0.0);
    assert_eq!(r_big.get(2, 1).unwrap(), 0.0);

    let tiny_qr =
        Matrix::from_row_major(3, 2, vec![1e-200, 2e-200, 3e-200, 4e-200, 5e-200, 6e-200])
            .expect("tiny qr");
    let (q_tiny, r_tiny) = qr_householder(&tiny_qr).expect("qr tiny");
    assert_eq!(r_tiny.get(1, 0).unwrap(), 0.0);
    assert_eq!(r_tiny.get(2, 0).unwrap(), 0.0);
    assert_eq!(r_tiny.get(2, 1).unwrap(), 0.0);
    let recon_tiny = q_tiny.matmul(&r_tiny).unwrap();
    for i in 0..3 {
        for j in 0..2 {
            let err = (recon_tiny.get(i, j).unwrap() - tiny_qr.get(i, j).unwrap()).abs();
            assert!(err < 1e-213, "err={err:e}");
        }
    }
}

#[test]
fn audit_regression_rng_small_shape_zero_nan() {
    let mut rng = Xoshiro256PlusPlus::from_seed(42);
    for _ in 0..500 {
        let b = rng.next_beta(0.001, 0.001).expect("tiny beta");
        assert!(b.is_finite() && (0.0..=1.0).contains(&b));
        let d = rng
            .next_dirichlet(&[0.001, 0.001, 0.001])
            .expect("tiny dirichlet");
        assert!(d.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((neumaier_sum(&d) - 1.0).abs() < 1e-12);
    }
    // Student-t with small df = 0.01 must stay finite (previously underflowed chi2 to 0)
    for _ in 0..200 {
        let t = rng.next_student_t(0.01).expect("small df t");
        assert!(t.is_finite());
    }
}

#[test]
fn audit_regression_negative_par_yield_bootstrap_and_reserve_validation() {
    // Negative par yield curve across 1Y -> 30Y must bracket and reprice cleanly
    let neg_quotes = vec![
        ParYieldQuote {
            maturity_years: 1.0,
            par_yield: -0.05,
            frequency: 2,
        },
        ParYieldQuote {
            maturity_years: 30.0,
            par_yield: -0.05,
            frequency: 2,
        },
    ];
    let neg_curve = bootstrap_par_curve(&neg_quotes, InterpolationMethod::LogLinearDiscount)
        .expect("neg curve");
    let mut pv = 0.0;
    for k in 1..=60 {
        let cf = if k == 60 { 1.0 - 0.025 } else { -0.025 };
        pv += cf * neg_curve.discount_factor((k as f64) * 0.5).unwrap();
    }
    assert!((pv - 1.0).abs() < 1e-11, "neg par repricing pv={pv}");

    // ReserveAccountSpec NaN and negative validation must fail
    let mut bad_deal = canonical_clo_500m_benchmark_deal();
    bad_deal.reserve = Some(ReserveAccountSpec {
        initial_balance: f64::NAN,
        target_balance: 0.0,
        target_factor_of_collateral: 0.0,
    });
    assert!(bad_deal.validate().is_err());

    bad_deal.reserve = Some(ReserveAccountSpec {
        initial_balance: 100.0,
        target_balance: -1.0,
        target_factor_of_collateral: 0.0,
    });
    assert!(bad_deal.validate().is_err());

    bad_deal.reserve = Some(ReserveAccountSpec {
        initial_balance: 100.0,
        target_balance: 100.0,
        target_factor_of_collateral: -0.01,
    });
    assert!(bad_deal.validate().is_err());
}

#[test]
fn audit_regression_zero_coupon_senior_ic_sequential_cure() {
    let deal = DealSpec {
        name: "Zero-Coupon Senior IC Edge".to_string(),
        collateral: CollateralPoolSpec {
            initial_balance: 100_000_000.0,
            coupon: PoolCouponSpec::Fixed { annual_wac: 0.04 },
            servicing_fee_rate: 0.0,
            trustee_fee_rate: 0.0,
            original_term_months: 12,
            remaining_term_months: 12,
            seasoning_months: 0,
            amortization: AmortizationType::Bullet,
            prepayment: PrepaymentModel::ConstantCpr(0.0),
            default_model: DefaultModel::ConstantCdr(0.0),
            recovery: RecoveryModel::FixedLgd {
                lgd: 0.5,
                lag_months: 0,
            },
            terminal_recovery: TerminalRecoveryPolicy::CollectPostMaturity,
        },
        tranches: vec![
            TrancheSpec {
                name: "ZeroSenior".to_string(),
                seniority: TrancheSeniority::Aaa,
                initial_balance: 50_000_000.0,
                coupon: TrancheCoupon::Fixed(0.0),
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
            TrancheSpec {
                name: "PayingMezz".to_string(),
                seniority: TrancheSeniority::Bbb,
                initial_balance: 40_000_000.0,
                coupon: TrancheCoupon::Fixed(0.08),
                deferrable: true,
                issue_price: 1.0,
                turbo_eligible: false,
            },
            TrancheSpec {
                name: "Equity".to_string(),
                seniority: TrancheSeniority::Equity,
                initial_balance: 10_000_000.0,
                coupon: TrancheCoupon::ResidualEquity,
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
        ],
        coverage_tests: vec![CoverageTestSpec {
            name: "Mezz IC".to_string(),
            test_type: CoverageTestType::InterestCoverage,
            tested_tranche_index: 1,
            trigger_ratio: 1.50,
            defaulted_collateral_haircut: 1.0,
        }],
        turbo: TurboAmortizationSpec {
            enabled: false,
            start_month: 1,
            target_tranche_indices: vec![],
            excess_spread_share: 0.0,
            activate_on_oc_breach_only: false,
        },
        reserve: None,
        call_spec: CallSpec {
            cleanup_call_factor: None,
            optional_redemption_month: None,
            call_price_factor: 1.0,
        },
        conservation_tolerance: 1e-8,
    };
    let wf = run_waterfall(&deal, None, None).expect("zero-coupon senior ic");
    assert!(wf.max_period_imbalance < 1e-9);
    let ic1 = wf.trigger_history[0];
    assert!(ic1.breached);
    // Sequential IC cure must include $50M zero-coupon senior balance before reaching paying mezz
    let expected_mezz_paydown = 40_000_000.0 / 6.0; // (1.5 - 1.25)/1.5 * 40M = 6.666...M
    let expected_req = 50_000_000.0 + expected_mezz_paydown;
    assert!((ic1.cure_amount_required - expected_req).abs() < 1e-5);
}

#[test]
fn audit_regression_student_t_ultra_deep_tails_and_bvn_high_corr_cancellation() {
    // 1. Ultra-deep Student-t tails where 1.0 - q == 1.0 in f64 (previously crashed with InvalidInput)
    let t_cases = [
        (1e-20, 5.0, -1.568_392_545_436_577_5e4_f64),
        (1e-25, 10.0, -8.109_685_873_404_643e2_f64),
        (1e-15, 3.0, -1.033_110_835_928_498_7e5_f64),
        (0.975, 1_000_000.0, 1.959_966_356_814_107_f64),
    ];
    for &(p, df, exact) in &t_cases {
        let got = student_t_inv_cdf(p, df).expect("ultra-deep t_inv");
        let rel = (got - exact).abs() / exact.abs();
        assert!(
            rel < 1e-11,
            "t_inv({p:e}, {df}): got={got:.15e}, exact={exact:.15e}, rel={rel:.3e}"
        );
    }

    // 2. Bivariate normal CDF across extreme |rho| >= 0.95 including deep negative-rho tails
    // where naive Phi(k) - Phi(h) near 1.0 lost ~9 significant digits.
    let bvn_cases = [
        (0.0, 0.0, 0.95, 4.494_586_879_478_700_3e-1_f64),
        (0.0, 0.0, -0.95, 5.054_131_205_212_995e-2_f64),
        (1.0, -2.0, -0.95, 8.599_035_671_824_629e-6_f64),
        (2.0, -1.0, -0.95, 1.359_137_210_189_497e-1_f64),
        (-1.0, 2.0, -0.95, 1.359_137_210_189_497e-1_f64),
        (-6.0, 7.0, -0.95, 9.853_192_380_858_927e-10_f64),
        (-6.0, 7.0, -0.99, 9.853_078_878_805_97e-10_f64),
        (2.5, 1.5, 0.99, 9.331_927_987_311_411e-1_f64),
        (-2.5, -1.5, 0.99, 6.209_665_325_775_382e-3_f64),
        (3.0, -3.0, -0.99, 2.483_780_330_094_721e-4_f64),
    ];
    for &(x, y, rho, exact) in &bvn_cases {
        let got = bivariate_normal_cdf(x, y, rho).expect("bvn");
        let abs_err = (got - exact).abs();
        let rel = abs_err / exact.abs();
        assert!(
            rel < 1e-11 || abs_err < 1e-15,
            "bvn({x}, {y}, {rho}): got={got:.15e}, exact={exact:.15e}, rel={rel:.3e}, abs={abs_err:.3e}"
        );
    }
}

#[test]
fn audit_regression_basel_ma_singularity_nan_matvec_hw_small_kappa_and_dur_overflow() {
    // 1. Basel IRB maturity adjustment must reject PD <= 2.927e-6 (where 1 - 1.5*b(PD) <= 0)
    assert!(matches!(
        basel_maturity_adjustment(1e-6, 3.0, ExposureClass::Corporate),
        Err(LoanpriceError::NumericalInstability { .. })
    ));
    assert!(matches!(
        basel_maturity_adjustment(2.927e-6, 3.0, ExposureClass::Corporate),
        Err(LoanpriceError::NumericalInstability { .. })
    ));
    let ma_floor = basel_maturity_adjustment(0.0003, 3.0, ExposureClass::Corporate)
        .expect("Basel floor 3 bps must succeed");
    assert!(ma_floor.is_finite() && ma_floor > 1.0);

    // 2. Public Matrix::matvec / dot_product_unrolled4 must reject NaN and Inf
    let id = Matrix::identity(3).expect("id");
    assert!(id.matvec(&[1.0, f64::NAN, 3.0]).is_err());
    assert!(id.matvec(&[1.0, f64::INFINITY, 3.0]).is_err());
    assert!(dot_product_unrolled4(&[1.0, 2.0], &[3.0, f64::NAN]).is_err());
    assert!(dot_product_unrolled4(&[f64::NEG_INFINITY, 2.0], &[3.0, 4.0]).is_err());

    // 3. Hull-White small-kappa drift shift matches Bachelier 0.5*sigma^2*t^2 without cancellation
    let flat = ZeroCurve::flat(0.04).expect("flat");
    let sigma = 0.015;
    let kappa = 1e-7;
    let cfg = StochasticMarketConfig {
        num_paths: 1,
        horizon_months: 120,
        seed: 7,
        antithetic: false,
        num_threads: Some(1),
        short_rate: ShortRateModel::HullWhite {
            kappa,
            sigma,
            initial_curve: flat,
        },
        corr_rate_credit: 0.0,
        corr_rate_prepay: 0.0,
        corr_credit_prepay: 0.0,
        credit_ar1_phi: 0.0,
        prepay_shock_vol: 0.0,
        mortgage_spread_over_short: 0.015,
    };
    let sampler = CorrelatedNormalSampler::from_three_factor_corr(0.0, 0.0, 0.0).unwrap();
    let path = generate_scenario_path(&cfg, &sampler, 0, false).expect("small kappa hw");
    assert!(path.short_rates.iter().all(|r| r.is_finite()));
    assert!(path
        .discount_factors
        .iter()
        .all(|d| d.is_finite() && *d > 0.0));

    // 4. compute_duration_convexity rejects extreme negative yield overflow cleanly
    let long_cfs = vec![100.0; 360];
    assert!(matches!(
        compute_duration_convexity(&long_cfs, -0.99),
        Err(LoanpriceError::NumericalInstability { .. })
    ));
}

#[test]
fn deepening_pass2_tiled_matmul_workspace_and_chebyshev_erfc() {
    use loanprice_core::linalg::{
        lu_solve_with_workspace, qr_householder_with_workspace, DenseWorkspace,
    };

    // 1. Tiled 64x64x64 + 4x4 register-blocked matmul across tile boundaries and tails (70x65 * 65x71)
    let (m, k, n) = (70_usize, 65_usize, 71_usize);
    let a_data: Vec<f64> = (0..(m * k))
        .map(|idx| ((idx * 17 + 3) % 29) as f64 * 0.1 - 1.4)
        .collect();
    let b_data: Vec<f64> = (0..(k * n))
        .map(|idx| ((idx * 13 + 7) % 31) as f64 * 0.1 - 1.5)
        .collect();
    let a = Matrix::from_row_major(m, k, a_data.clone()).expect("a");
    let b = Matrix::from_row_major(k, n, b_data.clone()).expect("b");
    let c = a.matmul(&b).expect("tiled matmul");
    let mut out_buf = vec![0.0_f64; m * n];
    a.matmul_into(&b, &mut out_buf).expect("matmul_into");
    assert_eq!(c.as_slice(), out_buf.as_slice());

    let mut max_err = 0.0_f64;
    for i in 0..m {
        for j in 0..n {
            let mut ref_sum = 0.0_f64;
            for p in 0..k {
                ref_sum += a_data[i * k + p] * b_data[p * n + j];
            }
            max_err = max_err.max((c.get(i, j).unwrap() - ref_sum).abs());
        }
    }
    assert!(max_err < 1e-12, "tiled matmul max_err={max_err}");

    // 2. Reusable DenseWorkspace for LU solve and row-major QR factorization
    let mut ws = DenseWorkspace::with_capacity(35, 20);
    let sys1 = Matrix::from_row_major(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 1.0, 2.0, 1.0, 6.0])
        .expect("sys1");
    let mut x1 = [0.0_f64; 3];
    lu_solve_with_workspace(&sys1, &[1.0, 2.0, 3.0], &mut ws, &mut x1).expect("lu ws 1");
    let x1_ref = lu_solve(&sys1, &[1.0, 2.0, 3.0]).expect("lu ref 1");
    for (g, r) in x1.iter().zip(x1_ref.iter()) {
        assert!((g - r).abs() < 1e-14);
    }

    let rect_data: Vec<f64> = (0..(35 * 20))
        .map(|idx| {
            let r = idx / 20;
            let c = idx % 20;
            if r == c {
                5.0 + c as f64 * 0.25
            } else {
                (((idx * 19 + 5) % 23) as f64 - 11.0) * 0.05
            }
        })
        .collect();
    let rect = Matrix::from_row_major(35, 20, rect_data).expect("rect");
    let (q, r) = qr_householder_with_workspace(&rect, &mut ws).expect("qr ws");
    assert!(max_matrix_diff(&q.matmul(&r).unwrap(), &rect) < 1e-12);
    let qtq = q.transpose().unwrap().matmul(&q).unwrap();
    assert!(max_matrix_diff(&qtq, &Matrix::identity(35).unwrap()) < 1e-12);

    // 3. Odd path count under antithetic pairing matches exact path count & preserves determinism
    let mut deal = canonical_clo_500m_benchmark_deal();
    deal.collateral.remaining_term_months = 24;
    deal.collateral.original_term_months = 24;
    let market = StochasticMarketConfig {
        num_paths: 17,
        horizon_months: 30,
        seed: 99,
        antithetic: true,
        num_threads: Some(4),
        short_rate: ShortRateModel::Vasicek {
            r0: 0.045,
            kappa: 0.15,
            theta: 0.045,
            sigma: 0.01,
        },
        corr_rate_credit: -0.2,
        corr_rate_prepay: -0.3,
        corr_credit_prepay: 0.1,
        credit_ar1_phi: 0.8,
        prepay_shock_vol: 0.10,
        mortgage_spread_over_short: 0.018,
    };
    let mc_4t = run_monte_carlo_waterfall(&deal, &market, None, RootSolverConfig::default())
        .expect("mc odd 4t");
    let mut market_1t = market;
    market_1t.num_threads = Some(1);
    let mc_1t = run_monte_carlo_waterfall(&deal, &market_1t, None, RootSolverConfig::default())
        .expect("mc odd 1t");
    assert_eq!(mc_4t.num_paths, 17);
    for (t4, t1) in mc_4t.tranches.iter().zip(mc_1t.tranches.iter()) {
        assert!((t4.present_value.mean - t1.present_value.mean).abs() < 1e-6);
        assert!((t4.wal_years.mean - t1.wal_years.mean).abs() < 1e-12);
    }
}
