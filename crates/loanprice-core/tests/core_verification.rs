use std::env;
use std::f64::consts::PI;
use std::io::Cursor;
use std::path::PathBuf;

use loanprice_core::analytics::{
    analyze_all_tranches_parallel, analyze_tranche, brent_root, compute_duration_convexity,
    compute_effective_duration_convexity, compute_wal, compute_yield_to_worst, compute_z_spread,
    newton_brent_root, solve_irr, solve_loan_eir, RootSolverConfig, WorstScenario,
};
use loanprice_core::collateral::{
    cdr_to_mdr, cpr_to_smm, frye_jacobs_lgd, mdr_to_cdr, project_collateral_pool, psa_cpr, sda_cdr,
    smm_to_cpr, vasicek_conditional_mdr, AmortizationType, CollateralPoolSpec, DefaultModel,
    PoolCouponSpec, PrepaymentModel, RecoveryModel, TerminalRecoveryPolicy,
};
use loanprice_core::curve::{
    bootstrap_par_curve, zero_curve_from_ust_points, InterpolationMethod, ParYieldQuote, ZeroCurve,
};
use loanprice_core::io::{
    load_fdic_call_reports_csv, load_securitization_csv, load_ust_yield_curve_csv,
    parse_csv_reader, JsonValue,
};
use loanprice_core::linalg::{
    bivariate_normal_cdf, chi2_cdf, cholesky_lower, dot_product_unrolled4, f_dist_cdf,
    jacobi_eigen_symmetric, ln_gamma, log_sum_exp, lu_solve, neumaier_sum, normal_cdf,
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
use loanprice_core::rng::{CorrelatedNormalSampler, Xoshiro256PlusPlus, Xoshiro256StarStar};
use loanprice_core::stochastic::{
    generate_scenario_path, run_monte_carlo_waterfall, solve_oas_from_mean_discounted_cf,
    ShortRateModel, StochasticMarketConfig,
};
use loanprice_core::waterfall::{
    canonical_clo_500m_benchmark_deal, run_waterfall, CallSpec, CoverageTestSpec, CoverageTestType,
    DealSpec, TrancheCoupon, TrancheSeniority, TrancheSpec, TurboAmortizationSpec,
};
use loanprice_core::LoanpriceError;

#[test]
fn test_linalg_cholesky_lu_qr_jacobi() {
    // 1. Cholesky on 3x3 correlation matrix
    let corr = Matrix::from_row_major(
        3,
        3,
        vec![1.0, -0.25, -0.35, -0.25, 1.0, 0.20, -0.35, 0.20, 1.0],
    )
    .expect("valid matrix");
    let l = cholesky_lower(&corr).expect("SPD");
    let lt = l.transpose().expect("transpose");
    let reconstructed = l.matmul(&lt).expect("matmul");
    for i in 0..3 {
        for j in 0..3 {
            assert!((reconstructed.get(i, j).unwrap() - corr.get(i, j).unwrap()).abs() < 1e-14);
        }
    }

    // 2. LU solve with partial pivoting
    let a = Matrix::from_row_major(3, 3, vec![0.0, 2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0])
        .expect("matrix");
    let b = vec![-8.0, 0.0, 3.0];
    let x = lu_solve(&a, &b).expect("lu_solve");
    let ax = a.matvec(&x).expect("matvec");
    for i in 0..3 {
        assert!((ax[i] - b[i]).abs() < 1e-13);
    }

    // 3. Householder QR and least squares
    let design =
        Matrix::from_row_major(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]).expect("design");
    let (q, r) = qr_householder(&design).expect("qr");
    let qr = q.matmul(&r).expect("qr product");
    for i in 0..4 {
        for j in 0..2 {
            assert!((qr.get(i, j).unwrap() - design.get(i, j).unwrap()).abs() < 1e-13);
        }
    }
    let y = vec![2.1, 3.9, 6.2, 7.8];
    let beta = qr_solve_least_squares(&design, &y).expect("ols");
    // Exact OLS for x=[1,2,3,4], y=[2.1,3.9,6.2,7.8]: mean_x=2.5, mean_y=5.0, slope=1.94, intercept=0.15
    assert!((beta[0] - 0.15).abs() < 1e-12);
    assert!((beta[1] - 1.94).abs() < 1e-12);

    // 4. Symmetric Jacobi eigensolver
    let (evals, evecs) = jacobi_eigen_symmetric(&corr, 1e-14, 100).expect("jacobi");
    assert!(evals[0] >= evals[1] && evals[1] >= evals[2]);
    let mut diag = Matrix::zeros(3, 3).expect("diag");
    for (i, &ev) in evals.iter().enumerate().take(3) {
        diag.set(i, i, ev).expect("set");
    }
    let recon = evecs
        .matmul(&diag)
        .expect("vd")
        .matmul(&evecs.transpose().expect("vt"))
        .expect("vdvt");
    for i in 0..3 {
        for j in 0..3 {
            assert!((recon.get(i, j).unwrap() - corr.get(i, j).unwrap()).abs() < 1e-13);
        }
    }
}

#[test]
fn test_linalg_special_functions_and_accumulators() {
    // Compensated summation
    let sum = neumaier_sum(&[1.0, 1e16, 1.0, -1e16]);
    assert!((sum - 2.0).abs() < 1e-12);
    let mut acc = NeumaierAccumulator::new();
    acc.add(1.0);
    acc.add(1e16);
    acc.add(-1e16);
    assert!((acc.sum() - 1.0).abs() < 1e-12);

    // Welford + Chan parallel merge
    let data = [1.2, 3.4, 5.6, 7.8, 2.3, 4.5, 6.7, 8.9];
    let mut all = WelfordStats::new();
    let mut left = WelfordStats::new();
    let mut right = WelfordStats::new();
    for (i, &v) in data.iter().enumerate() {
        all.push(v);
        if i < 4 {
            left.push(v);
        } else {
            right.push(v);
        }
    }
    left.merge(right);
    assert!((left.mean() - all.mean()).abs() < 1e-14);
    assert!((left.sample_variance() - all.sample_variance()).abs() < 1e-14);

    // Log-sum-exp
    let lse = log_sum_exp(&[1000.0, 1000.0]).expect("lse");
    assert!((lse - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);

    // Normal CDF & Inv-CDF across extreme Basel tails
    let z999 = normal_inv_cdf(0.999).expect("z999");
    assert!((z999 - 3.090_232_306_167_813).abs() < 1e-12);
    for &p in &[1e-10, 1e-6, 0.001, 0.25, 0.5, 0.75, 0.999, 1.0 - 1e-10] {
        let z = normal_inv_cdf(p).expect("inv");
        let p_back = normal_cdf(z);
        assert!((p_back - p).abs() < 1e-13, "p={p}, back={p_back}");
    }

    // Gamma, Chi2, Beta, Student-t, F
    assert!((ln_gamma(5.0).unwrap() - 24.0_f64.ln()).abs() < 1e-14);
    assert!((ln_gamma(0.5).unwrap() - 0.5 * PI.ln()).abs() < 1e-14);
    assert!((regularized_gamma_p(1.0, 2.0).unwrap() - (1.0 - (-2.0_f64).exp())).abs() < 1e-14);
    assert!((chi2_cdf(3.5, 2.0).unwrap() - (1.0 - (-1.75_f64).exp())).abs() < 1e-14);
    assert!((regularized_incomplete_beta(0.5, 2.0, 2.0).unwrap() - 0.5).abs() < 1e-14);

    // Student-t df=1 is Cauchy: CDF(t) = 0.5 + atan(t) / pi
    let t_val = 1.7320508075688772; // sqrt(3) -> atan = pi/3 -> CDF = 5/6
    assert!((student_t_cdf(t_val, 1.0).unwrap() - 5.0 / 6.0).abs() < 1e-13);
    let t_inv = student_t_inv_cdf(0.975, 10.0).expect("t_inv");
    assert!((student_t_cdf(t_inv, 10.0).unwrap() - 0.975).abs() < 1e-12);

    // F(1, d) identity: P(F <= t^2) == 2*P(T <= t) - 1 for t > 0
    let f_p = f_dist_cdf(2.25, 1.0, 12.0).unwrap();
    let t_p = 2.0 * student_t_cdf(1.5, 12.0).unwrap() - 1.0;
    assert!((f_p - t_p).abs() < 1e-13);

    // Bivariate normal Sheppard's exact identity: Phi_2(0, 0, rho) = 0.25 + asin(rho)/(2*pi)
    for &rho in &[-0.95, -0.5, 0.0, 0.5, 0.95, 0.99] {
        let bvn = bivariate_normal_cdf(0.0, 0.0, rho).expect("bvn");
        let exact = 0.25 + rho.asin() / (2.0 * PI);
        assert!(
            (bvn - exact).abs() < 1e-12,
            "rho={rho}: got {bvn} vs {exact}"
        );
    }

    // Coherent ES >= VaR
    let losses: Vec<f64> = (1..=1000).map(|i| i as f64).collect();
    let (var99, es99) = var_and_expected_shortfall(&losses, 0.99).expect("var_es");
    assert!(es99 >= var99);
    assert!((es99 - 995.5).abs() < 1e-10);
}

#[test]
fn test_rng_samplers_and_determinism() {
    let mut r1 = Xoshiro256StarStar::for_path(12345, 7);
    let mut r2 = Xoshiro256StarStar::for_path(12345, 7);
    for _ in 0..20 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    // Moments of Gamma(0.5, 2.0), Beta(2, 5), Dirichlet([1, 2, 3])
    let mut rng = Xoshiro256PlusPlus::from_seed(999);
    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    for _ in 0..20_000 {
        g_stats.push(rng.next_gamma(0.5, 2.0).expect("gamma"));
        b_stats.push(rng.next_beta(2.0, 5.0).expect("beta"));
    }
    // Gamma(0.5, 2.0): mean = 1.0, var = 2.0
    assert!((g_stats.mean() - 1.0).abs() < 0.04);
    // Beta(2, 5): mean = 2/7 = 0.285714
    assert!((b_stats.mean() - 2.0 / 7.0).abs() < 0.01);

    let dir = rng.next_dirichlet(&[1.0, 2.0, 3.0]).expect("dirichlet");
    assert!((neumaier_sum(&dir) - 1.0).abs() < 1e-14);
    assert!(rng.next_student_t(5.0).expect("t").is_finite());
    assert!(rng.next_exponential(2.0).expect("exp") > 0.0);

    let sampler = CorrelatedNormalSampler::from_three_factor_corr(-0.3, 0.4, 0.1).expect("corr");
    let (pos, neg) = sampler.sample_antithetic_pair(&mut rng).expect("pair");
    for i in 0..3 {
        assert!((pos[i] + neg[i]).abs() < 1e-15);
    }
}

#[test]
fn test_collateral_psa_sda_vasicek_frye_jacobs_and_conservation() {
    // Rate conversions round-trip
    for &c in &[0.0, 0.001, 0.06, 0.15, 0.50] {
        assert!((smm_to_cpr(cpr_to_smm(c).unwrap()).unwrap() - c).abs() < 1e-14);
        assert!((mdr_to_cdr(cdr_to_mdr(c).unwrap()).unwrap() - c).abs() < 1e-14);
    }

    // PSA curve exact breakpoints
    assert!((psa_cpr(1, 1.0, 30, 0.06).unwrap() - 0.002).abs() < 1e-15);
    assert!((psa_cpr(15, 1.5, 30, 0.06).unwrap() - 0.045).abs() < 1e-15);
    assert!((psa_cpr(30, 1.5, 30, 0.06).unwrap() - 0.090).abs() < 1e-15);
    assert!((psa_cpr(120, 1.5, 30, 0.06).unwrap() - 0.090).abs() < 1e-15);

    // SDA curve exact breakpoints and continuity
    assert!((sda_cdr(1, 1.0).unwrap() - 0.0002).abs() < 1e-15);
    assert!((sda_cdr(30, 1.0).unwrap() - 0.0060).abs() < 1e-15);
    assert!((sda_cdr(31, 1.0).unwrap() - 0.0060).abs() < 1e-15);
    assert!((sda_cdr(60, 1.0).unwrap() - 0.0060).abs() < 1e-15);
    assert!((sda_cdr(120, 1.0).unwrap() - 0.0003).abs() < 1e-15);
    assert!((sda_cdr(180, 2.0).unwrap() - 0.0006).abs() < 1e-15);

    // Vasicek + Frye-Jacobs unconditional expectation identity via trapezoidal quadrature over Y in [-9, 9]
    let p0 = 0.002;
    let lgd0 = 0.45;
    let rho = 0.20;
    let n_grid = 2_000;
    let y_min = -9.0;
    let y_max = 9.0;
    let dy = (y_max - y_min) / (n_grid as f64);
    let mut e_mdr = NeumaierAccumulator::new();
    let mut e_el = NeumaierAccumulator::new();
    for i in 0..=n_grid {
        let y = y_min + (i as f64) * dy;
        let w = if i == 0 || i == n_grid { 0.5 * dy } else { dy } * normal_pdf(y);
        let mdr = vasicek_conditional_mdr(p0, rho, y).unwrap();
        let lgd = frye_jacobs_lgd(p0, lgd0, rho, mdr).unwrap();
        e_mdr.add(w * mdr);
        e_el.add(w * mdr * lgd);
    }
    assert!((e_mdr.sum() - p0).abs() < 1e-12, "e_mdr={}", e_mdr.sum());
    assert!(
        (e_el.sum() - p0 * lgd0).abs() < 1e-12,
        "e_el={}",
        e_el.sum()
    );

    // Collateral balance conservation across CollectPostMaturity and SettleAtMaturity
    let mut deal = canonical_clo_500m_benchmark_deal();
    let rates = vec![0.045; 366];
    let sched_post = project_collateral_pool(&deal.collateral, Some(&rates)).expect("post");
    assert_eq!(sched_post.periods.len(), 366);
    assert!(sched_post.balance_conservation_error < 1e-7);

    deal.collateral.terminal_recovery = TerminalRecoveryPolicy::SettleAtMaturity {
        settlement_factor: 0.90,
    };
    let sched_settle = project_collateral_pool(&deal.collateral, Some(&rates)).expect("settle");
    assert_eq!(sched_settle.periods.len(), 360);
    assert!(sched_settle.balance_conservation_error < 1e-7);

    // Zero-coupon level-pay edge case
    let zero_spec = CollateralPoolSpec {
        initial_balance: 1_000_000.0,
        coupon: PoolCouponSpec::Fixed { annual_wac: 0.0 },
        servicing_fee_rate: 0.0,
        trustee_fee_rate: 0.0,
        original_term_months: 120,
        remaining_term_months: 120,
        seasoning_months: 0,
        amortization: AmortizationType::LevelPay,
        prepayment: PrepaymentModel::ConstantCpr(0.0),
        default_model: DefaultModel::ConstantCdr(0.0),
        recovery: RecoveryModel::FixedLgd {
            lgd: 0.4,
            lag_months: 0,
        },
        terminal_recovery: TerminalRecoveryPolicy::CollectPostMaturity,
    };
    let z_sched = project_collateral_pool(&zero_spec, None).expect("zero coupon");
    assert!((z_sched.periods[0].scheduled_principal - 1_000_000.0 / 120.0).abs() < 1e-10);
    assert!(z_sched.balance_conservation_error < 1e-10);
}

#[test]
fn test_waterfall_500m_conservation_oc_ic_cures_and_analytics() {
    let deal = canonical_clo_500m_benchmark_deal();
    let rates = vec![0.045; 366];
    let wf = run_waterfall(&deal, Some(&rates), None).expect("waterfall");
    assert!(
        wf.max_period_imbalance < 1e-9,
        "max_period_imbalance={}",
        wf.max_period_imbalance
    );
    assert!(wf.total_sources_minus_uses.abs() < 1e-8);

    // Verify exact balance identity on every rated tranche (using compensated summation)
    for j in 0..5 {
        let tr = &deal.tranches[j];
        let cfs = &wf.tranche_cash_flows[j];
        let mut prin_acc = NeumaierAccumulator::new();
        for p in cfs {
            prin_acc.add(
                p.regular_principal_paid + p.diversion_principal_paid + p.turbo_principal_paid,
            );
        }
        let total_prin = prin_acc.sum();
        let end_bal = cfs.last().unwrap().ending_balance;
        assert!(
            ((tr.initial_balance - end_bal) - total_prin).abs() < 1e-8,
            "tranche {} principal mismatch: diff={}",
            tr.name,
            (tr.initial_balance - end_bal) - total_prin
        );
    }

    // Verify analytics across all 6 tranches
    let curve = ZeroCurve::flat(0.045).expect("flat curve");
    let cfg = RootSolverConfig::default();
    for j in 0..6 {
        let a = analyze_tranche(&deal, &wf, j, Some(&curve), cfg).expect("analyze");
        assert!(a.wal_years >= 0.0);
        assert!(a.irr.npv_residual.abs() < 1e-5);
        assert!(a.z_spread_bps.is_some());
    }

    // Explicit OC & IC breach exact algebraic cure test
    let stress_deal = DealSpec {
        name: "OC/IC Cure Verification Deal".to_string(),
        collateral: CollateralPoolSpec {
            initial_balance: 100_000_000.0,
            coupon: PoolCouponSpec::Fixed { annual_wac: 0.12 },
            servicing_fee_rate: 0.0025,
            trustee_fee_rate: 0.0005,
            original_term_months: 60,
            remaining_term_months: 60,
            seasoning_months: 0,
            amortization: AmortizationType::Bullet,
            prepayment: PrepaymentModel::ConstantCpr(0.0),
            default_model: DefaultModel::ConstantCdr(0.05),
            recovery: RecoveryModel::FixedLgd {
                lgd: 0.60,
                lag_months: 0,
            },
            terminal_recovery: TerminalRecoveryPolicy::CollectPostMaturity,
        },
        tranches: vec![
            TrancheSpec {
                name: "Senior".to_string(),
                seniority: TrancheSeniority::Aaa,
                initial_balance: 80_000_000.0,
                coupon: TrancheCoupon::Fixed(0.05),
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
            TrancheSpec {
                name: "Mezz".to_string(),
                seniority: TrancheSeniority::Bbb,
                initial_balance: 15_000_000.0,
                coupon: TrancheCoupon::Fixed(0.08),
                deferrable: true,
                issue_price: 1.0,
                turbo_eligible: true,
            },
            TrancheSpec {
                name: "Equity".to_string(),
                seniority: TrancheSeniority::Equity,
                initial_balance: 5_000_000.0,
                coupon: TrancheCoupon::ResidualEquity,
                deferrable: false,
                issue_price: 1.0,
                turbo_eligible: false,
            },
        ],
        coverage_tests: vec![
            CoverageTestSpec {
                name: "Senior OC".to_string(),
                test_type: CoverageTestType::Overcollateralization,
                tested_tranche_index: 0,
                trigger_ratio: 1.255, // Breaches immediately once defaults begin
                defaulted_collateral_haircut: 1.0,
            },
            CoverageTestSpec {
                name: "Senior IC".to_string(),
                test_type: CoverageTestType::InterestCoverage,
                tested_tranche_index: 0,
                trigger_ratio: 3.00, // Deliberately tight to verify IC cure math
                defaulted_collateral_haircut: 1.0,
            },
        ],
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
            optional_redemption_month: Some(12),
            call_price_factor: 1.0,
        },
        conservation_tolerance: 1e-8,
    };

    let stress_wf = run_waterfall(&stress_deal, None, None).expect("stress waterfall");
    assert!(stress_wf.max_period_imbalance < 1e-9);
    assert_eq!(stress_wf.first_breach_period[0], Some(1));
    assert!(stress_wf.breach_counts[0] > 0);
    assert!(stress_wf.breach_counts[1] > 0);

    // Check period 1 OC exact cure ratio when fully cured
    let oc_p1 = stress_wf
        .trigger_history
        .iter()
        .find(|t| t.period == 1 && t.test_index == 0)
        .expect("oc p1");
    assert!(oc_p1.breached);
    assert!(oc_p1.diverted_interest > 0.0);
    if (oc_p1.diverted_interest - oc_p1.cure_amount_required).abs() < 1e-9 {
        let post_oc = oc_p1.numerator / (oc_p1.denominator - oc_p1.diverted_interest);
        assert!((post_oc - oc_p1.threshold).abs() < 1e-11);
    }

    // Yield-to-Worst on premium callable Senior tranche: earliest optional call (12m) should be worst
    let ytw = compute_yield_to_worst(
        &stress_deal,
        0,
        80_000_000.0 * 1.04, // bought at 104 premium
        None,
        &[12, 24, 36],
        cfg,
    )
    .expect("ytw");
    assert_eq!(ytw.worst_scenario, WorstScenario::OptionalCall(12));
}

#[test]
fn test_root_finding_curve_bootstrap_irr_duration_zspread() {
    let cfg = RootSolverConfig::default();

    // Brent & Newton-Brent on cos(x) - x = 0 (Dottie number ~ 0.7390851332151607)
    let b_sol = brent_root(|x| x.cos() - x, 0.0, 1.0, cfg).expect("brent");
    let n_sol = newton_brent_root(|x| (x.cos() - x, -x.sin() - 1.0), 0.5, 0.0, 1.0, cfg)
        .expect("newton_brent");
    assert!((b_sol.root - 0.739_085_133_215_160_7).abs() < 1e-12);
    assert!((n_sol.root - b_sol.root).abs() < 1e-12);

    // Par-to-zero bootstrapping and exact par bond repricing across all 3 interpolation schemes
    let quotes = vec![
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
    ];
    let curve =
        bootstrap_par_curve(&quotes, InterpolationMethod::LogLinearDiscount).expect("bootstrap");
    for q in &quotes {
        if q.maturity_years > 0.5 {
            let n_coupons = (q.maturity_years * 2.0).round() as usize;
            let c = q.par_yield / 2.0;
            let mut pv = 0.0;
            for k in 1..=n_coupons {
                let t = (k as f64) * 0.5;
                let cf = if k == n_coupons { 1.0 + c } else { c };
                pv += cf * curve.discount_factor(t).unwrap();
            }
            assert!(
                (pv - 1.0).abs() < 1e-12,
                "par repricing failed at {}Y: pv={pv}",
                q.maturity_years
            );
        }
    }

    // Hermite curve smoothness check
    let h_curve =
        bootstrap_par_curve(&quotes, InterpolationMethod::MonotoneCubicHermite).expect("hermite");
    assert!(h_curve.instantaneous_forward_rate(3.5).unwrap() > 0.0);
    assert!(h_curve.forward_rate(2.0, 5.0).unwrap() > 0.0);

    // Exact IRR, IFRS 9 EIR, negative IRR, WAL, Duration/Convexity, Z-spread
    let mut bond_cfs = vec![500.0; 60]; // 6% annual coupon on 100k par
    bond_cfs[59] += 100_000.0;
    let irr = solve_irr(100_000.0, &bond_cfs, cfg).expect("par bond irr");
    assert!((irr.nominal_annual_rate - 0.06).abs() < 1e-12);

    // IFRS 9 EIR with 1% origination fee point -> higher EIR than 6%
    let eir = solve_loan_eir(100_000.0, 0.01, 0.0, &bond_cfs, cfg).expect("eir");
    assert!(eir.nominal_annual_rate > 0.06);

    // Impaired tranche with negative IRR
    let impaired_cfs = vec![10_000.0; 5]; // total 50k on 100k outlay
    let neg_irr = solve_irr(100_000.0, &impaired_cfs, cfg).expect("neg irr");
    assert!(neg_irr.periodic_rate < 0.0 && neg_irr.periodic_rate > -1.0);
    assert!(neg_irr.npv_residual.abs() < 1e-10);

    // Zero cash flows returns BracketFailure
    assert!(matches!(
        solve_irr(100.0, &[0.0, 0.0, 0.0], cfg),
        Err(LoanpriceError::BracketFailure { .. })
    ));

    // WAL check
    let wal = compute_wal(&[0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0]).unwrap();
    assert!((wal - 0.75).abs() < 1e-14);

    // Duration & Convexity vs central finite differences
    let dc = compute_duration_convexity(&bond_cfs, 0.005).expect("dc");
    let dy = 1e-4; // 1 bp nominal annual
    let price_at = |y_ann: f64| -> f64 {
        let rm = y_ann / 12.0;
        bond_cfs
            .iter()
            .enumerate()
            .map(|(i, &cf)| cf * (1.0 + rm).powi(-((i + 1) as i32)))
            .sum()
    };
    let p0 = price_at(0.06);
    let p_dn = price_at(0.06 - dy);
    let p_up = price_at(0.06 + dy);
    let (eff_d, eff_c, _) = compute_effective_duration_convexity(p0, p_dn, p_up, dy).unwrap();
    assert!((dc.modified_duration - eff_d).abs() < 1e-5);
    assert!((dc.analytic_convexity - eff_c).abs() < 1e-4);

    // Z-spread over flat continuous curve z=4%: exact repricing check
    let flat4 = ZeroCurve::flat(0.04).unwrap();
    let zs = compute_z_spread(&bond_cfs, 100_000.0, &flat4, cfg).expect("z_spread");
    let repriced: f64 = bond_cfs
        .iter()
        .enumerate()
        .map(|(i, &cf)| {
            let t = ((i + 1) as f64) / 12.0;
            cf * (-(0.04 + zs) * t).exp()
        })
        .sum();
    assert!((repriced - 100_000.0).abs() < 1e-8);
}

#[test]
fn test_stochastic_parallel_determinism_hw_zero_vol_and_oas() {
    // 1. Hull-White 1F zero-vol parity: D_{p, m} == ZeroCurve::discount_factor(m/12) to 1e-14
    let curve = ZeroCurve::from_zero_rates(
        vec![0.5, 2.0, 5.0, 10.0, 30.0],
        vec![0.042, 0.045, 0.047, 0.049, 0.052],
        InterpolationMethod::LogLinearDiscount,
    )
    .unwrap();
    let hw_zero = StochasticMarketConfig {
        num_paths: 4,
        horizon_months: 60,
        seed: 7,
        antithetic: true,
        num_threads: Some(1),
        short_rate: ShortRateModel::HullWhite {
            kappa: 0.15,
            sigma: 0.0,
            initial_curve: curve.clone(),
        },
        corr_rate_credit: 0.0,
        corr_rate_prepay: 0.0,
        corr_credit_prepay: 0.0,
        credit_ar1_phi: 0.8,
        prepay_shock_vol: 0.0,
        mortgage_spread_over_short: 0.015,
    };
    let sampler = CorrelatedNormalSampler::from_three_factor_corr(0.0, 0.0, 0.0).unwrap();
    let path = generate_scenario_path(&hw_zero, &sampler, 0, false).unwrap();
    for m in 1..=60 {
        let exact_df = curve.discount_factor((m as f64) / 12.0).unwrap();
        assert!((path.discount_factors[m - 1] - exact_df).abs() < 1e-13);
    }

    // 2. Bit-for-bit determinism across 1 thread vs 4 threads on $500M CLO/RMBS waterfall + OAS
    let deal = canonical_clo_500m_benchmark_deal();
    let base_market = StochasticMarketConfig {
        num_paths: 64,
        horizon_months: deal.collateral.total_horizon_months(),
        seed: 20261229,
        antithetic: true,
        num_threads: Some(1),
        short_rate: ShortRateModel::Cir {
            r0: 0.045,
            kappa: 0.25,
            theta: 0.045,
            sigma: 0.06,
        },
        corr_rate_credit: -0.25,
        corr_rate_prepay: -0.30,
        corr_credit_prepay: 0.15,
        credit_ar1_phi: 0.85,
        prepay_shock_vol: 0.10,
        mortgage_spread_over_short: 0.018,
    };
    let target_prices: Vec<f64> = deal
        .tranches
        .iter()
        .map(|t| t.issue_price * t.initial_balance)
        .collect();
    let cfg = RootSolverConfig::default();

    let mc1 = run_monte_carlo_waterfall(&deal, &base_market, Some(&target_prices), cfg).unwrap();
    let mut market4 = base_market.clone();
    market4.num_threads = Some(4);
    let mc4 = run_monte_carlo_waterfall(&deal, &market4, Some(&target_prices), cfg).unwrap();

    assert_eq!(mc1.feller_satisfied, Some(true));
    for j in 0..deal.tranches.len() {
        assert_eq!(
            mc1.tranches[j].present_value.mean.to_bits(),
            mc4.tranches[j].present_value.mean.to_bits(),
            "non-deterministic PV mean on tranche {j}"
        );
        assert_eq!(
            mc1.tranches[j].wal_years.mean.to_bits(),
            mc4.tranches[j].wal_years.mean.to_bits(),
            "non-deterministic WAL mean on tranche {j}"
        );
        let oas = mc1.tranches[j].oas.expect("oas");
        assert!(oas.price_residual.abs() < 1e-6 * target_prices[j]);
        // At PV = mean model PV, OAS must equal 0.0 bps exactly
        let zero_oas = solve_oas_from_mean_discounted_cf(
            &mc1.tranches[j].mean_discounted_cash_flows,
            mc1.tranches[j].present_value.mean,
            cfg,
        )
        .unwrap();
        assert!(zero_oas.oas_bps.abs() < 1e-9);
    }
}

#[test]
fn test_raroc_basel_analytic_and_stochastic_hurdle() {
    // Basel II/III IRB asset correlation bounds
    let rho_corp_low = basel_asset_correlation(0.0003, ExposureClass::Corporate).unwrap();
    let rho_corp_high = basel_asset_correlation(0.20, ExposureClass::Corporate).unwrap();
    assert!(rho_corp_low > 0.23 && rho_corp_low < 0.24);
    assert!(rho_corp_high > 0.12 && rho_corp_high < 0.13);
    assert!(
        (basel_asset_correlation(0.02, ExposureClass::ResidentialMortgage).unwrap() - 0.15).abs()
            < 1e-15
    );
    assert!(
        (basel_asset_correlation(0.02, ExposureClass::QualifyingRevolving).unwrap() - 0.04).abs()
            < 1e-15
    );
    let rho_sme = basel_asset_correlation(
        0.01,
        ExposureClass::SmeCorporate {
            annual_sales_millions: 5.0,
        },
    )
    .unwrap();
    let rho_corp = basel_asset_correlation(0.01, ExposureClass::Corporate).unwrap();
    assert!((rho_corp - rho_sme - 0.04).abs() < 1e-14);
    assert!(
        (basel_maturity_adjustment(0.01, 2.5, ExposureClass::ResidentialMortgage).unwrap() - 1.0)
            .abs()
            < 1e-15
    );

    let spec = LoanExposureSpec {
        drawn_principal: 10_000_000.0,
        undrawn_commitment: 2_000_000.0,
        ccf: 0.50,
        coupon_rate: 0.075,
        maturity_years: 3.0,
        amortization: LoanAmortization::LevelPay,
        origination_fee_rate: 0.005,
        commitment_fee_rate: 0.0025,
        transaction_cost: 10_000.0,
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

    let cap = basel_irb_capital(&spec).unwrap();
    assert!((cap.ead - 11_000_000.0).abs() < 1e-10);
    assert!((cap.risk_weighted_assets - 12.5 * cap.economic_capital).abs() < 1e-10);

    let r0 = evaluate_raroc_analytic(&spec).unwrap();
    assert!(r0.economic_capital > 0.0);

    let hurdle_a = solve_raroc_hurdle_coupon_analytic(&spec).unwrap();
    assert!(hurdle_a.eva_residual.abs() < 1e-8);
    assert!((hurdle_a.achieved_raroc_after_tax - spec.hurdle_rate).abs() < 1e-12);

    // Stochastic Monte Carlo RAROC & Hurdle Solver (VaR + ES + determinism across threads)
    let mc_cfg1 = StochasticRarocConfig {
        num_paths: 500,
        seed: 42,
        antithetic: true,
        num_threads: Some(1),
        short_rate: ShortRateModel::Vasicek {
            r0: 0.045,
            kappa: 0.20,
            theta: 0.045,
            sigma: 0.012,
        },
        corr_rate_credit: -0.20,
        credit_ar1_phi: 0.80,
        use_frye_jacobs_lgd: true,
        ec_method: EconomicCapitalMethod::MonteCarloVar { confidence: 0.99 },
    };
    let mut mc_cfg4 = mc_cfg1.clone();
    mc_cfg4.num_threads = Some(4);

    let mc_r1 = evaluate_raroc_monte_carlo(&spec, &mc_cfg1).unwrap();
    let mc_r4 = evaluate_raroc_monte_carlo(&spec, &mc_cfg4).unwrap();
    assert_eq!(mc_r1.eva.to_bits(), mc_r4.eva.to_bits());
    assert!(mc_r1.es_loss.unwrap() >= mc_r1.var_loss.unwrap());

    let hurdle_mc =
        solve_raroc_hurdle_coupon_monte_carlo(&spec, &mc_cfg4, RootSolverConfig::default())
            .unwrap();
    assert!(hurdle_mc.eva_residual.abs() < 1e-4 * spec.drawn_principal);
    assert!((hurdle_mc.achieved_raroc_after_tax - spec.hurdle_rate).abs() < 1e-9);
}

#[test]
fn test_io_streaming_csv_json_and_real_empirical_datasets() {
    // Streaming CSV reader with i64 / f64 / opt_f64 and JSON serializer
    let csv = "id,name,rate,opt\n1,\"Bank, One\",0.045,\n2,Bank Two,0.052,1.25\n";
    let table = parse_csv_reader(Cursor::new(csv.as_bytes())).expect("stream csv");
    assert_eq!(table.cell_i64(0, "id").unwrap(), 1);
    assert_eq!(table.cell(0, "name").unwrap(), "Bank, One");
    assert_eq!(table.cell_opt_f64(0, "opt").unwrap(), None);
    assert_eq!(table.cell_opt_f64(1, "opt").unwrap(), Some(1.25));

    let j = JsonValue::Object(vec![
        ("zero".to_string(), JsonValue::Float(-0.0)),
        ("small".to_string(), JsonValue::Float(1.25e-11)),
        ("ok".to_string(), JsonValue::Bool(true)),
    ]);
    let s = j.to_json_string().expect("json");
    assert!(s.contains("\"zero\":0") && s.contains("1.25e-11"));

    // Empirical FinObservatory datasets in $REAL_DATA_DIR (if present in environment)
    let real_dir = env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/rust-econ-fleet/real_data"));
    if real_dir.exists() {
        // 1. Real US Treasury CMT curve -> bootstrap all 14 tenors -> reprice all par bonds < 1e-12
        let ust_path = real_dir.join("ust_yield_curve_real.csv");
        let ust_pts = load_ust_yield_curve_csv(&ust_path, None).expect("load ust");
        assert_eq!(ust_pts.len(), 14);
        let ust_curve =
            zero_curve_from_ust_points(&ust_pts, InterpolationMethod::LogLinearDiscount)
                .expect("bootstrap ust");
        for pt in &ust_pts {
            if pt.maturity_years > 0.5 {
                let n_c = (pt.maturity_years * 2.0).round() as usize;
                let c = pt.par_yield / 2.0;
                let mut pv = 0.0;
                for k in 1..=n_c {
                    let t = (k as f64) * 0.5;
                    let cf = if k == n_c { 1.0 + c } else { c };
                    pv += cf * ust_curve.discount_factor(t).unwrap();
                }
                assert!((pv - 1.0).abs() < 1e-12);
            }
        }

        // 2. Real Federal Reserve Z.1 securitization balances
        let sec_path = real_dir.join("securitization_real.csv");
        let sec_rows = load_securitization_csv(&sec_path).expect("load sec");
        assert_eq!(sec_rows.len(), 2_898);

        // 3. Real FDIC Call Reports bank credit/funding calibration -> RAROC hurdle pricing
        let fdic_path = real_dir.join("fdic_call_reports_real.csv");
        let fdic_rows = load_fdic_call_reports_csv(&fdic_path, Some(200)).expect("load fdic");
        assert!(!fdic_rows.is_empty());
        let sample_bank = fdic_rows
            .iter()
            .find(|r| {
                r.total_loans_net > 100_000.0
                    && r.total_deposits > 100_000.0
                    && r.interest_expense > 0.0
            })
            .expect("valid fdic bank");
        let npl_ratio = ((sample_bank.nonaccrual_loans + sample_bank.loans_90plus_past_due)
            / sample_bank.total_loans_net)
            .clamp(0.002, 0.20);
        let funding_rate =
            (sample_bank.interest_expense / sample_bank.total_deposits).clamp(0.005, 0.12);
        let emp_spec = LoanExposureSpec {
            drawn_principal: 25_000_000.0,
            undrawn_commitment: 0.0,
            ccf: 0.5,
            coupon_rate: funding_rate + 0.03,
            maturity_years: 3.0,
            amortization: LoanAmortization::Bullet,
            origination_fee_rate: 0.004,
            commitment_fee_rate: 0.0,
            transaction_cost: 0.0,
            funding_rate,
            operating_cost_rate: 0.003,
            fixed_operating_cost: 0.0,
            pd: npl_ratio,
            lgd: 0.45,
            asset_correlation_override: None,
            exposure_class: ExposureClass::Corporate,
            capital_return_rate: ust_curve.zero_rate(1.0).unwrap(),
            tax_rate: 0.21,
            hurdle_rate: 0.15,
            confidence_level: 0.999,
        };
        let emp_hurdle = solve_raroc_hurdle_coupon_analytic(&emp_spec).expect("emp hurdle");
        assert!(emp_hurdle.breakeven_coupon > funding_rate);
        assert!(emp_hurdle.eva_residual.abs() < 1e-7);
    }
}

#[test]
fn test_perf_unrolled_kernels_and_parallel_parity() {
    // 4x-unrolled dot & sum exact parity vs Neumaier reference across odd/even lengths
    for n in [1_usize, 3, 4, 7, 16, 37, 366] {
        let a: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.137).sin()).collect();
        let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.271).cos()).collect();
        let dot_fast = dot_product_unrolled4(&a, &b).expect("dot");
        let dot_ref = neumaier_sum(
            &a.iter()
                .zip(b.iter())
                .map(|(x, y)| x * y)
                .collect::<Vec<_>>(),
        );
        assert!(
            (dot_fast - dot_ref).abs() < 1e-13,
            "n={n}: {dot_fast} vs {dot_ref}"
        );

        let sum_fast = sum_unrolled4(&a);
        let sum_ref = neumaier_sum(&a);
        assert!(
            (sum_fast - sum_ref).abs() < 1e-13,
            "n={n}: {sum_fast} vs {sum_ref}"
        );
    }

    // Parallel vs single-thread tranche analytics parity
    let deal = canonical_clo_500m_benchmark_deal();
    let rates = vec![0.045; deal.collateral.total_horizon_months() as usize];
    let wf = run_waterfall(&deal, Some(&rates), None).expect("wf");
    let curve = ZeroCurve::flat(0.045).expect("curve");
    let cfg = RootSolverConfig::default();
    let a1 = analyze_all_tranches_parallel(
        &deal,
        &wf,
        Some(&curve),
        Some(&rates),
        Some(&[24, 36]),
        Some(1),
        cfg,
    )
    .expect("a1");
    let a4 = analyze_all_tranches_parallel(
        &deal,
        &wf,
        Some(&curve),
        Some(&rates),
        Some(&[24, 36]),
        Some(4),
        cfg,
    )
    .expect("a4");
    assert_eq!(a1.len(), a4.len());
    for (x, y) in a1.iter().zip(a4.iter()) {
        assert_eq!(x.wal_years.to_bits(), y.wal_years.to_bits());
        assert_eq!(
            x.irr.effective_annual_rate.to_bits(),
            y.irr.effective_annual_rate.to_bits()
        );
    }

    // Parallel vs single-thread batch RAROC parity
    let specs: Vec<LoanExposureSpec> = (1..=32)
        .map(|k| LoanExposureSpec {
            drawn_principal: 5_000_000.0 * (k as f64),
            undrawn_commitment: 1_000_000.0,
            ccf: 0.5,
            coupon_rate: 0.075,
            maturity_years: 3.0,
            amortization: LoanAmortization::LevelPay,
            origination_fee_rate: 0.005,
            commitment_fee_rate: 0.0025,
            transaction_cost: 5_000.0,
            funding_rate: 0.045,
            operating_cost_rate: 0.003,
            fixed_operating_cost: 5_000.0,
            pd: 0.002 * (k as f64),
            lgd: 0.45,
            asset_correlation_override: None,
            exposure_class: ExposureClass::Corporate,
            capital_return_rate: 0.045,
            tax_rate: 0.21,
            hurdle_rate: 0.15,
            confidence_level: 0.999,
        })
        .collect();
    let b1 = solve_raroc_batch_analytic_parallel(&specs, Some(1)).expect("b1");
    let b4 = solve_raroc_batch_analytic_parallel(&specs, Some(4)).expect("b4");
    for (x, y) in b1.iter().zip(b4.iter()) {
        assert_eq!(x.breakeven_coupon.to_bits(), y.breakeven_coupon.to_bits());
    }
}
