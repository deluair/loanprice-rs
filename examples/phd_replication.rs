//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Power Study
//!
//! Pure base Rust (`std` + `loanprice-core`, zero external crates, `#![forbid(unsafe_code)]`).
//!
//! Run from workspace root:
//!     cargo run --release --example phd_replication
//!
//! Optional flag:
//!     cargo run --release --example phd_replication -- --write-tex /tmp/phd_tables.tex
//!
//! Contents:
//! - Study 1A: Finite-sample size, power, bias, RMSE, and 95% CI coverage of
//!   the plug-in Basel II/III IRB RAROC hurdle coupon estimator c*(PD_hat)
//!   under i.i.d. sampling (N = 250..5000, R = 2000 replications) plus a
//!   Vasicek correlated-default pitfall comparing naive i.i.d. vs.
//!   cohort-clustered Delta-method standard errors (G = 10 cohorts, N = 1000).
//! - Study 1B: Monte Carlo path convergence (M = 100..2500, R = 100 replications)
//!   comparing crude vs. antithetic variates for stochastic RAROC Expected
//!   Loss and finite-sample 99.9% Economic Capital quantile bias.
//! - Policy Exercise A: Basel II/III IRB vs. stochastic Hull-White 1F + Frye-Jacobs
//!   VaR(99.9%) / ES(99.0%) vs. macroprudential stress across all 5 Basel
//!   exposure classes anchored to the 2026-12-14 U.S. Treasury CMT curve.
//! - Policy Exercise B: Fed Z.1-calibrated $500M 6-tranche CLO/RMBS waterfall, static
//!   Z-spread, baseline vs. severe-stress 5,000-path MC OAS, and OC/IC
//!   coverage-test breach probabilities.
//! - Publication-ready LaTeX (`booktabs` / `threeparttable`) tables printed to stdout
//!   (and optionally written to disk only when `--write-tex <path>` is supplied).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use loanprice_core::analytics::{analyze_all_tranches_parallel, RootSolverConfig};
use loanprice_core::collateral::{
    vasicek_conditional_mdr, DefaultModel, PrepaymentModel, RecoveryModel,
};
use loanprice_core::curve::{bootstrap_par_curve, InterpolationMethod, ParYieldQuote, ZeroCurve};
use loanprice_core::io::load_securitization_csv;
use loanprice_core::linalg::{normal_inv_cdf, student_t_inv_cdf, WelfordStats};
use loanprice_core::raroc::{
    evaluate_raroc_monte_carlo, solve_raroc_hurdle_coupon_analytic,
    solve_raroc_hurdle_coupon_monte_carlo, EconomicCapitalMethod, ExposureClass, LoanAmortization,
    LoanExposureSpec, StochasticRarocConfig,
};
use loanprice_core::rng::{SplitMix64, Xoshiro256PlusPlus};
use loanprice_core::stochastic::{
    run_monte_carlo_waterfall, ShortRateModel, StochasticMarketConfig,
};
use loanprice_core::waterfall::{canonical_clo_500m_benchmark_deal, run_waterfall, DealSpec};
use loanprice_core::{LoanpriceError, Result};

const MASTER_SEED_1A: u64 = 2_026_122_901;
const MASTER_SEED_1B: u64 = 2_026_122_902;
const MASTER_SEED_POLICY: u64 = 42;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn parse_write_tex_arg() -> Result<Option<PathBuf>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0_usize;
    let mut write_tex: Option<PathBuf> = None;
    while i < args.len() {
        match args[i].as_str() {
            "--write-tex" => {
                let val = args.get(i + 1).ok_or_else(|| {
                    LoanpriceError::invalid_input("cli", "missing path after --write-tex")
                })?;
                write_tex = Some(PathBuf::from(val));
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: cargo run --release --example phd_replication [-- --write-tex <path>]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(LoanpriceError::invalid_input(
                    "cli",
                    format!("unknown flag `{other}` (supported: --write-tex <path>)"),
                ));
            }
        }
    }
    Ok(write_tex)
}

fn available_threads() -> usize {
    thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// 2026-12-14 U.S. Treasury Constant Maturity Treasury (CMT) par yield quotes
/// (source: docs/DATA_PROVENANCE.md & crates/loanprice-cli/src/main.rs).
fn ust_2026_12_14_quotes(parallel_shift: f64) -> Vec<ParYieldQuote> {
    let raw = [
        (1.0 / 12.0, 0.0429),
        (1.5 / 12.0, 0.0432),
        (2.0 / 12.0, 0.0435),
        (0.25, 0.0439),
        (1.0 / 3.0, 0.0446),
        (0.50, 0.0458),
        (1.0, 0.0469),
        (2.0, 0.0472),
        (3.0, 0.0471),
        (5.0, 0.0470),
        (7.0, 0.0477),
        (10.0, 0.0486),
        (20.0, 0.0512),
        (30.0, 0.0524),
    ];
    raw.iter()
        .map(|&(maturity_years, y)| ParYieldQuote {
            maturity_years,
            par_yield: y + parallel_shift,
            frequency: 2,
        })
        .collect()
}

/// Empirically calibrated Fed Z.1 securitization anchor summary.
struct Z1Anchor {
    source_desc: String,
    row_count: usize,
    latest_date: String,
    private_rmbs_millions: f64,
    private_mortgages_millions: f64,
    rmbs_share_pct: f64,
    abs_liabilities_millions: f64,
    annualized_log_growth_vol: f64,
    prepay_shock_vol_clamped: f64,
}

fn load_z1_anchor() -> Result<Z1Anchor> {
    let candidates = [
        PathBuf::from("benchmarks/data/scale.csv"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/data/scale.csv"),
    ];
    for path in &candidates {
        if path.exists() {
            return calibrate_z1_from_csv(path);
        }
    }
    // Documented fallback (docs/DATA_PROVENANCE.md, 2026-07-01 vintage)
    Ok(Z1Anchor {
        source_desc: "docs/DATA_PROVENANCE.md fallback (scale.csv not found)".to_string(),
        row_count: 0,
        latest_date: "2026-07-01".to_string(),
        private_rmbs_millions: 597_125.0,
        private_mortgages_millions: 1_211_183.0,
        rmbs_share_pct: 597_125.0 / 1_211_183.0 * 100.0,
        abs_liabilities_millions: 2_010_595.0,
        annualized_log_growth_vol: 0.1737,
        prepay_shock_vol_clamped: 0.1737,
    })
}

fn calibrate_z1_from_csv(path: &Path) -> Result<Z1Anchor> {
    let rows = load_securitization_csv(path)?;
    if rows.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "scale.csv",
            "securitization CSV contains zero rows",
        ));
    }
    let mut latest_date = String::new();
    let mut latest_by_series: HashMap<String, (String, f64)> = HashMap::new();
    let mut rmbs_series: Vec<(String, f64)> = Vec::new();

    for r in &rows {
        if r.date > latest_date {
            latest_date = r.date.clone();
        }
        let entry = latest_by_series
            .entry(r.series_id.clone())
            .or_insert_with(|| (r.date.clone(), r.value_millions));
        if r.date >= entry.0 {
            *entry = (r.date.clone(), r.value_millions);
        }
        if r.series_id == "BOGZ1FL673065105Q" && r.value_millions > 0.0 {
            rmbs_series.push((r.date.clone(), r.value_millions));
        }
    }
    rmbs_series.sort_by(|a, b| a.0.cmp(&b.0));

    let mut vol_stats = WelfordStats::new();
    for win in rmbs_series.windows(2) {
        if win[0].1 > 0.0 && win[1].1 > 0.0 {
            vol_stats.push((win[1].1 / win[0].1).ln());
        }
    }
    let annualized_vol = if vol_stats.count() >= 2 {
        vol_stats.sample_std_dev() * 2.0 // sqrt(4 quarters/year)
    } else {
        0.10
    };
    let private_rmbs = latest_by_series
        .get("BOGZ1FL673065105Q")
        .map_or(597_125.0, |v| v.1);
    let private_total = latest_by_series
        .get("BOGZ1FL673065005Q")
        .map_or(1_211_183.0, |v| v.1);
    let abs_liab = latest_by_series.get("IABSDSL").map_or(2_010_595.0, |v| v.1);

    Ok(Z1Anchor {
        source_desc: path.display().to_string(),
        row_count: rows.len(),
        latest_date,
        private_rmbs_millions: private_rmbs,
        private_mortgages_millions: private_total,
        rmbs_share_pct: private_rmbs / private_total * 100.0,
        abs_liabilities_millions: abs_liab,
        annualized_log_growth_vol: annualized_vol,
        prepay_shock_vol_clamped: annualized_vol.clamp(0.05, 0.35),
    })
}

fn benchmark_bb_loan(funding_3y: f64, cap_ret_1y: f64, pd: f64) -> LoanExposureSpec {
    LoanExposureSpec {
        drawn_principal: 10_000_000.0,
        undrawn_commitment: 2_000_000.0,
        ccf: 0.50,
        coupon_rate: funding_3y + 0.04,
        maturity_years: 3.0,
        amortization: LoanAmortization::LevelPay,
        origination_fee_rate: 0.0050,
        commitment_fee_rate: 0.0025,
        transaction_cost: 15_000.0,
        funding_rate: funding_3y,
        operating_cost_rate: 0.0035,
        fixed_operating_cost: 12_000.0,
        pd,
        lgd: 0.45,
        asset_correlation_override: None,
        exposure_class: ExposureClass::Corporate,
        capital_return_rate: cap_ret_1y,
        tax_rate: 0.21,
        hurdle_rate: 0.15,
        confidence_level: 0.999,
    }
}

fn hurdle_coupon_at_pd(base: &LoanExposureSpec, pd: f64) -> Result<f64> {
    let mut spec = base.clone();
    spec.pd = pd;
    Ok(solve_raroc_hurdle_coupon_analytic(&spec)?.breakeven_coupon)
}

fn hurdle_derivative_central(base: &LoanExposureSpec, pd: f64) -> Result<f64> {
    let h = 1e-5_f64.min(0.1 * pd);
    let c_plus = hurdle_coupon_at_pd(base, (pd + h).min(1.0 - 1e-6))?;
    let c_minus = hurdle_coupon_at_pd(base, (pd - h).max(1e-5))?;
    Ok((c_plus - c_minus) / (2.0 * h))
}

fn derive_seed(master: u64, a: u64, b: u64, c: u64) -> u64 {
    let mut sm = SplitMix64::new(
        master
            ^ a.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ c.wrapping_mul(0x94D0_49BB_1331_11EB),
    );
    sm.next_u64()
}

// ============================================================================
// Study 1A: Finite-Sample Size, Power, Bias, RMSE & 95% CI Coverage
// ============================================================================

struct Study1ARow {
    n_loans: usize,
    bias_bps: f64,
    rmse_bps: f64,
    sqrt_n_rmse_bps: f64,
    cov_95: f64,
    size_05: f64,
    power_p50: f64,
    power_p100: f64,
    power_p150: f64,
    boundary_hits: usize,
}

struct CohortPitfallRow {
    label: &'static str,
    mean_se_bps: f64,
    emp_sd_bps: f64,
    cov_95: f64,
    size_05: f64,
}

struct Study1AResult {
    pd0: f64,
    c0: f64,
    reps: usize,
    rows: Vec<Study1ARow>,
    cohort_rows: Vec<CohortPitfallRow>,
    cohort_rho: f64,
    cohort_g: usize,
    cohort_n_per_g: usize,
}

struct IidCellConfig<'a> {
    base_spec: &'a LoanExposureSpec,
    c0: f64,
    pd_true: f64,
    n_loans: usize,
    reps: usize,
    z_crit: f64,
    scenario_tag: u64,
    threads: usize,
}

type IidPartial = (WelfordStats, WelfordStats, usize, usize, usize);
type CohortPartial = (WelfordStats, WelfordStats, WelfordStats, usize, usize);

fn simulate_iid_power_cell(cfg: &IidCellConfig<'_>) -> Result<(f64, f64, f64, f64, usize)> {
    let base_chunk = cfg.reps / cfg.threads;
    let rem = cfg.reps % cfg.threads;
    let mut all_partials: Vec<Result<IidPartial>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(cfg.threads);
        let mut start = 0_usize;
        for t in 0..cfg.threads {
            let len = base_chunk + usize::from(t < rem);
            let s = start;
            start += len;
            handles.push(scope.spawn(move || -> Result<IidPartial> {
                let mut err_stats = WelfordStats::new();
                let mut sq_err_stats = WelfordStats::new();
                let mut covered = 0_usize;
                let mut rejected = 0_usize;
                let mut boundary = 0_usize;
                for r in s..s + len {
                    let seed = derive_seed(
                        MASTER_SEED_1A,
                        cfg.scenario_tag,
                        cfg.n_loans as u64,
                        r as u64,
                    );
                    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
                    let mut k = 0_usize;
                    for _ in 0..cfg.n_loans {
                        if rng.next_open01() < cfg.pd_true {
                            k += 1;
                        }
                    }
                    let pd_hat = if k == 0 {
                        boundary += 1;
                        0.5 / cfg.n_loans as f64
                    } else if k == cfg.n_loans {
                        boundary += 1;
                        (cfg.n_loans as f64 - 0.5) / cfg.n_loans as f64
                    } else {
                        k as f64 / cfg.n_loans as f64
                    };
                    let c_hat = hurdle_coupon_at_pd(cfg.base_spec, pd_hat)?;
                    let deriv = hurdle_derivative_central(cfg.base_spec, pd_hat)?;
                    let se = deriv.abs() * (pd_hat * (1.0 - pd_hat) / cfg.n_loans as f64).sqrt();
                    let diff = c_hat - cfg.c0;
                    err_stats.push(diff);
                    sq_err_stats.push(diff * diff);
                    let half = cfg.z_crit * se;
                    if diff.abs() <= half {
                        covered += 1;
                    } else {
                        rejected += 1;
                    }
                }
                Ok((err_stats, sq_err_stats, covered, rejected, boundary))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| LoanpriceError::NumericalInstability {
                    context: "study_1a_worker",
                    message: "worker thread panicked".to_string(),
                })?
            })
            .collect()
    });

    let mut total_err = WelfordStats::new();
    let mut total_sq = WelfordStats::new();
    let mut covered = 0_usize;
    let mut rejected = 0_usize;
    let mut boundary = 0_usize;
    for p in all_partials.drain(..) {
        let (e, sq, cov, rej, bnd) = p?;
        total_err.merge(e);
        total_sq.merge(sq);
        covered += cov;
        rejected += rej;
        boundary += bnd;
    }
    let bias_bps = total_err.mean() * 10_000.0;
    let rmse_bps = total_sq.mean().sqrt() * 10_000.0;
    let cov_rate = covered as f64 / cfg.reps as f64;
    let rej_rate = rejected as f64 / cfg.reps as f64;
    Ok((bias_bps, rmse_bps, cov_rate, rej_rate, boundary))
}

fn run_study_1a(funding_3y: f64, cap_ret_1y: f64, threads: usize) -> Result<Study1AResult> {
    let pd0 = 0.04;
    let base_spec = benchmark_bb_loan(funding_3y, cap_ret_1y, pd0);
    let c0 = hurdle_coupon_at_pd(&base_spec, pd0)?;
    let z_crit = normal_inv_cdf(0.975)?;
    let sample_sizes = [250_usize, 500, 1_000, 2_500, 5_000];
    let reps = 2_000_usize;
    let mut rows = Vec::with_capacity(sample_sizes.len());

    for &n in &sample_sizes {
        let (bias_bps, rmse_bps, cov_95, size_05, bnd0) =
            simulate_iid_power_cell(&IidCellConfig {
                base_spec: &base_spec,
                c0,
                pd_true: pd0,
                n_loans: n,
                reps,
                z_crit,
                scenario_tag: 0,
                threads,
            })?;
        let (_, _, _, power_p50, _) = simulate_iid_power_cell(&IidCellConfig {
            base_spec: &base_spec,
            c0,
            pd_true: pd0 + 0.005,
            n_loans: n,
            reps,
            z_crit,
            scenario_tag: 1,
            threads,
        })?;
        let (_, _, _, power_p100, _) = simulate_iid_power_cell(&IidCellConfig {
            base_spec: &base_spec,
            c0,
            pd_true: pd0 + 0.010,
            n_loans: n,
            reps,
            z_crit,
            scenario_tag: 2,
            threads,
        })?;
        let (_, _, _, power_p150, _) = simulate_iid_power_cell(&IidCellConfig {
            base_spec: &base_spec,
            c0,
            pd_true: pd0 + 0.015,
            n_loans: n,
            reps,
            z_crit,
            scenario_tag: 3,
            threads,
        })?;
        rows.push(Study1ARow {
            n_loans: n,
            bias_bps,
            rmse_bps,
            sqrt_n_rmse_bps: (n as f64).sqrt() * rmse_bps,
            cov_95,
            size_05,
            power_p50,
            power_p100,
            power_p150,
            boundary_hits: bnd0,
        });
    }

    // Correlated-default misspecification pitfall: N = 1,000 pooled over G = 10 annual cohorts
    let g_cohorts = 10_usize;
    let n_per_g = 100_usize;
    let n_total = g_cohorts * n_per_g;
    let rho_sys = 0.15;
    let t_crit_g = student_t_inv_cdf(0.975, (g_cohorts - 1) as f64)?;

    let mut c_hat_stats = WelfordStats::new();
    let mut naive_se_stats = WelfordStats::new();
    let mut clust_se_stats = WelfordStats::new();
    let mut naive_cov = 0_usize;
    let mut clust_cov = 0_usize;

    let base_chunk = reps / threads;
    let rem = reps % threads;
    let base_ref = &base_spec;
    let partials: Vec<Result<CohortPartial>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        let mut start = 0_usize;
        for t in 0..threads {
            let len = base_chunk + usize::from(t < rem);
            let s = start;
            start += len;
            handles.push(scope.spawn(move || -> Result<CohortPartial> {
                let mut ch = WelfordStats::new();
                let mut nse = WelfordStats::new();
                let mut cse = WelfordStats::new();
                let mut ncov = 0_usize;
                let mut ccov = 0_usize;
                for r in s..s + len {
                    let seed = derive_seed(MASTER_SEED_1A, 99, n_total as u64, r as u64);
                    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
                    let mut k_total = 0_usize;
                    let mut cohort_rates = WelfordStats::new();
                    for _ in 0..g_cohorts {
                        let y_g = rng.next_standard_normal();
                        let p_g = vasicek_conditional_mdr(pd0, rho_sys, y_g)?;
                        let mut k_g = 0_usize;
                        for _ in 0..n_per_g {
                            if rng.next_open01() < p_g {
                                k_g += 1;
                            }
                        }
                        k_total += k_g;
                        cohort_rates.push(k_g as f64 / n_per_g as f64);
                    }
                    let pd_hat = if k_total == 0 {
                        0.5 / n_total as f64
                    } else if k_total == n_total {
                        (n_total as f64 - 0.5) / n_total as f64
                    } else {
                        k_total as f64 / n_total as f64
                    };
                    let c_hat = hurdle_coupon_at_pd(base_ref, pd_hat)?;
                    let deriv = hurdle_derivative_central(base_ref, pd_hat)?;
                    let se_naive = deriv.abs() * (pd_hat * (1.0 - pd_hat) / n_total as f64).sqrt();
                    let se_clust = deriv.abs() * cohort_rates.std_error();
                    let diff = c_hat - c0;
                    ch.push(c_hat * 10_000.0);
                    nse.push(se_naive * 10_000.0);
                    cse.push(se_clust * 10_000.0);
                    if diff.abs() <= z_crit * se_naive {
                        ncov += 1;
                    }
                    if diff.abs() <= t_crit_g * se_clust {
                        ccov += 1;
                    }
                }
                Ok((ch, nse, cse, ncov, ccov))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| LoanpriceError::NumericalInstability {
                    context: "study_1a_cohort_worker",
                    message: "worker thread panicked".to_string(),
                })?
            })
            .collect()
    });

    for p in partials {
        let (ch, nse, cse, ncov, ccov) = p?;
        c_hat_stats.merge(ch);
        naive_se_stats.merge(nse);
        clust_se_stats.merge(cse);
        naive_cov += ncov;
        clust_cov += ccov;
    }

    let emp_sd_bps = c_hat_stats.sample_std_dev();
    let naive_cov_r = naive_cov as f64 / reps as f64;
    let clust_cov_r = clust_cov as f64 / reps as f64;

    Ok(Study1AResult {
        pd0,
        c0,
        reps,
        rows,
        cohort_rows: vec![
            CohortPitfallRow {
                label: "Naive i.i.d. SE (z=1.960)",
                mean_se_bps: naive_se_stats.mean(),
                emp_sd_bps,
                cov_95: naive_cov_r,
                size_05: 1.0 - naive_cov_r,
            },
            CohortPitfallRow {
                label: "Cohort-Clustered SE (t_9=2.262)",
                mean_se_bps: clust_se_stats.mean(),
                emp_sd_bps,
                cov_95: clust_cov_r,
                size_05: 1.0 - clust_cov_r,
            },
        ],
        cohort_rho: rho_sys,
        cohort_g: g_cohorts,
        cohort_n_per_g: n_per_g,
    })
}

// ============================================================================
// Study 1B: Monte Carlo Path Convergence & Antithetic Variance Reduction
// ============================================================================

struct Study1BRow {
    m_paths: usize,
    el_bias_crude: f64,
    el_rmse_crude: f64,
    el_cov_crude: f64,
    el_bias_anti: f64,
    el_rmse_anti: f64,
    el_cov_anti: f64,
    vrf_el: f64,
    ec_bias_anti: f64,
    ec_rmse_anti: f64,
}

struct Study1BResult {
    ref_paths: usize,
    ref_el: f64,
    ref_el_se: f64,
    ref_ec_var999: f64,
    reps: usize,
    rows: Vec<Study1BRow>,
}

struct McConvConfig<'a> {
    spec: &'a LoanExposureSpec,
    base_sr: &'a ShortRateModel,
    m_paths: usize,
    antithetic: bool,
    reps: usize,
    ref_el: f64,
    ref_ec: f64,
    threads: usize,
}

type McConvPartial = (
    WelfordStats,
    WelfordStats,
    WelfordStats,
    WelfordStats,
    usize,
);

fn run_mc_convergence_mode(cfg: &McConvConfig<'_>) -> Result<(f64, f64, f64, f64, f64)> {
    let t_crit = student_t_inv_cdf(0.975, (cfg.m_paths - 1) as f64)?;
    let mode_tag = u64::from(cfg.antithetic);
    let base_chunk = cfg.reps / cfg.threads;
    let rem = cfg.reps % cfg.threads;

    let partials: Vec<Result<McConvPartial>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(cfg.threads);
        let mut start = 0_usize;
        for t in 0..cfg.threads {
            let len = base_chunk + usize::from(t < rem);
            let s = start;
            start += len;
            handles.push(scope.spawn(move || -> Result<McConvPartial> {
                let mut el_err = WelfordStats::new();
                let mut el_sq = WelfordStats::new();
                let mut ec_err = WelfordStats::new();
                let mut ec_sq = WelfordStats::new();
                let mut el_cov = 0_usize;
                for r in s..s + len {
                    let seed = derive_seed(MASTER_SEED_1B, mode_tag, cfg.m_paths as u64, r as u64);
                    let sim_cfg = StochasticRarocConfig {
                        num_paths: cfg.m_paths,
                        seed,
                        antithetic: cfg.antithetic,
                        num_threads: Some(1),
                        short_rate: cfg.base_sr.clone(),
                        corr_rate_credit: -0.20,
                        credit_ar1_phi: 0.85,
                        use_frye_jacobs_lgd: true,
                        ec_method: EconomicCapitalMethod::MonteCarloVar { confidence: 0.999 },
                    };
                    let res = evaluate_raroc_monte_carlo(cfg.spec, &sim_cfg)?;
                    let de = res.expected_loss - cfg.ref_el;
                    let dc = res.economic_capital - cfg.ref_ec;
                    el_err.push(de);
                    el_sq.push(de * de);
                    ec_err.push(dc);
                    ec_sq.push(dc * dc);
                    let se = res.mc_std_error.unwrap_or(0.0);
                    if de.abs() <= t_crit * se {
                        el_cov += 1;
                    }
                }
                Ok((el_err, el_sq, ec_err, ec_sq, el_cov))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| LoanpriceError::NumericalInstability {
                    context: "study_1b_worker",
                    message: "worker thread panicked".to_string(),
                })?
            })
            .collect()
    });

    let mut el_err = WelfordStats::new();
    let mut el_sq = WelfordStats::new();
    let mut ec_err = WelfordStats::new();
    let mut ec_sq = WelfordStats::new();
    let mut el_cov = 0_usize;
    for p in partials {
        let (a, b, c, d, cov) = p?;
        el_err.merge(a);
        el_sq.merge(b);
        ec_err.merge(c);
        ec_sq.merge(d);
        el_cov += cov;
    }
    Ok((
        el_err.mean(),
        el_sq.mean().sqrt(),
        el_cov as f64 / cfg.reps as f64,
        ec_err.mean(),
        ec_sq.mean().sqrt(),
    ))
}

fn run_study_1b(threads: usize) -> Result<Study1BResult> {
    let spec = LoanExposureSpec {
        drawn_principal: 10_000_000.0,
        undrawn_commitment: 2_000_000.0,
        ccf: 0.50,
        coupon_rate: 0.075,
        maturity_years: 3.0,
        amortization: LoanAmortization::LevelPay,
        origination_fee_rate: 0.0050,
        commitment_fee_rate: 0.0025,
        transaction_cost: 15_000.0,
        funding_rate: 0.045,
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
    let vasicek = ShortRateModel::Vasicek {
        r0: 0.045,
        kappa: 0.25,
        theta: 0.045,
        sigma: 0.012,
    };
    let ref_paths = 50_000_usize;
    let ref_cfg = StochasticRarocConfig {
        num_paths: ref_paths,
        seed: 20_261_229,
        antithetic: true,
        num_threads: Some(threads),
        short_rate: vasicek.clone(),
        corr_rate_credit: -0.20,
        credit_ar1_phi: 0.85,
        use_frye_jacobs_lgd: true,
        ec_method: EconomicCapitalMethod::MonteCarloVar { confidence: 0.999 },
    };
    let ref_res = evaluate_raroc_monte_carlo(&spec, &ref_cfg)?;
    let ref_el = ref_res.expected_loss;
    let ref_el_se = ref_res.mc_std_error.unwrap_or(0.0);
    let ref_ec = ref_res.economic_capital;

    let budgets = [100_usize, 250, 500, 1_000, 2_500];
    let reps = 100_usize;
    let mut rows = Vec::with_capacity(budgets.len());
    for &m in &budgets {
        let (el_bc, el_rc, el_cc, _, _) = run_mc_convergence_mode(&McConvConfig {
            spec: &spec,
            base_sr: &vasicek,
            m_paths: m,
            antithetic: false,
            reps,
            ref_el,
            ref_ec,
            threads,
        })?;
        let (el_ba, el_ra, el_ca, ec_ba, ec_ra) = run_mc_convergence_mode(&McConvConfig {
            spec: &spec,
            base_sr: &vasicek,
            m_paths: m,
            antithetic: true,
            reps,
            ref_el,
            ref_ec,
            threads,
        })?;
        let vrf_el = (el_rc * el_rc) / (el_ra * el_ra).max(1e-30);
        rows.push(Study1BRow {
            m_paths: m,
            el_bias_crude: el_bc,
            el_rmse_crude: el_rc,
            el_cov_crude: el_cc,
            el_bias_anti: el_ba,
            el_rmse_anti: el_ra,
            el_cov_anti: el_ca,
            vrf_el,
            ec_bias_anti: ec_ba,
            ec_rmse_anti: ec_ra,
        });
    }

    Ok(Study1BResult {
        ref_paths,
        ref_el,
        ref_el_se,
        ref_ec_var999: ref_ec,
        reps,
        rows,
    })
}

// ============================================================================
// Policy Exercise A: Multi-Asset-Class RAROC & Macroprudential Stress
// ============================================================================

struct PolicyARow {
    segment: &'static str,
    ead_m: f64,
    pd_pct: f64,
    lgd_pct: f64,
    rho_irb: f64,
    ftp_pct: f64,
    irb_spread_bps: f64,
    mc_var_bps: f64,
    mc_es99_bps: f64,
    stress_spread_bps: f64,
    delta_stress_bps: f64,
    irb_ec_pct_ead: f64,
    max_eva_rel_err: f64,
}

fn run_policy_a(curve: &ZeroCurve, threads: usize) -> Result<Vec<PolicyARow>> {
    let cap_ret_1y = curve.zero_rate(1.0)?;
    let ftp_2y = curve.zero_rate(2.0)?;
    let ftp_3y = curve.zero_rate(3.0)?;
    let ftp_5y = curve.zero_rate(5.0)?;

    let segments: [(&'static str, LoanExposureSpec); 6] = [
        (
            "Corporate (IG, BBB)",
            LoanExposureSpec {
                drawn_principal: 10_000_000.0,
                undrawn_commitment: 2_000_000.0,
                ccf: 0.50,
                coupon_rate: ftp_3y + 0.02,
                maturity_years: 3.0,
                amortization: LoanAmortization::LevelPay,
                origination_fee_rate: 0.0050,
                commitment_fee_rate: 0.0025,
                transaction_cost: 15_000.0,
                funding_rate: ftp_3y,
                operating_cost_rate: 0.0035,
                fixed_operating_cost: 12_000.0,
                pd: 0.005,
                lgd: 0.45,
                asset_correlation_override: None,
                exposure_class: ExposureClass::Corporate,
                capital_return_rate: cap_ret_1y,
                tax_rate: 0.21,
                hurdle_rate: 0.15,
                confidence_level: 0.999,
            },
        ),
        (
            "Corporate (HY, BB)",
            LoanExposureSpec {
                drawn_principal: 10_000_000.0,
                undrawn_commitment: 2_000_000.0,
                ccf: 0.50,
                coupon_rate: ftp_3y + 0.04,
                maturity_years: 3.0,
                amortization: LoanAmortization::LevelPay,
                origination_fee_rate: 0.0050,
                commitment_fee_rate: 0.0025,
                transaction_cost: 15_000.0,
                funding_rate: ftp_3y,
                operating_cost_rate: 0.0035,
                fixed_operating_cost: 12_000.0,
                pd: 0.025,
                lgd: 0.45,
                asset_correlation_override: None,
                exposure_class: ExposureClass::Corporate,
                capital_return_rate: cap_ret_1y,
                tax_rate: 0.21,
                hurdle_rate: 0.15,
                confidence_level: 0.999,
            },
        ),
        (
            "SME Corporate ($15M)",
            LoanExposureSpec {
                drawn_principal: 5_000_000.0,
                undrawn_commitment: 1_000_000.0,
                ccf: 0.50,
                coupon_rate: ftp_5y + 0.03,
                maturity_years: 5.0,
                amortization: LoanAmortization::LevelPay,
                origination_fee_rate: 0.0060,
                commitment_fee_rate: 0.0030,
                transaction_cost: 10_000.0,
                funding_rate: ftp_5y,
                operating_cost_rate: 0.0045,
                fixed_operating_cost: 8_000.0,
                pd: 0.018,
                lgd: 0.40,
                asset_correlation_override: None,
                exposure_class: ExposureClass::SmeCorporate {
                    annual_sales_millions: 15.0,
                },
                capital_return_rate: cap_ret_1y,
                tax_rate: 0.21,
                hurdle_rate: 0.15,
                confidence_level: 0.999,
            },
        ),
        (
            "Residential Mortgage",
            LoanExposureSpec {
                drawn_principal: 500_000.0,
                undrawn_commitment: 0.0,
                ccf: 0.0,
                coupon_rate: ftp_5y + 0.015,
                maturity_years: 5.0,
                amortization: LoanAmortization::LevelPay,
                origination_fee_rate: 0.0025,
                commitment_fee_rate: 0.0,
                transaction_cost: 2_500.0,
                funding_rate: ftp_5y,
                operating_cost_rate: 0.0025,
                fixed_operating_cost: 600.0,
                pd: 0.010,
                lgd: 0.25,
                asset_correlation_override: None,
                exposure_class: ExposureClass::ResidentialMortgage,
                capital_return_rate: cap_ret_1y,
                tax_rate: 0.21,
                hurdle_rate: 0.15,
                confidence_level: 0.999,
            },
        ),
        (
            "Qualifying Revolving",
            LoanExposureSpec {
                drawn_principal: 100_000.0,
                undrawn_commitment: 300_000.0,
                ccf: 0.50,
                coupon_rate: ftp_2y + 0.08,
                maturity_years: 2.0,
                amortization: LoanAmortization::Bullet,
                origination_fee_rate: 0.0050,
                commitment_fee_rate: 0.0020,
                transaction_cost: 500.0,
                funding_rate: ftp_2y,
                operating_cost_rate: 0.0100,
                fixed_operating_cost: 200.0,
                pd: 0.030,
                lgd: 0.65,
                asset_correlation_override: None,
                exposure_class: ExposureClass::QualifyingRevolving,
                capital_return_rate: cap_ret_1y,
                tax_rate: 0.21,
                hurdle_rate: 0.15,
                confidence_level: 0.999,
            },
        ),
        (
            "Other Retail",
            LoanExposureSpec {
                drawn_principal: 300_000.0,
                undrawn_commitment: 0.0,
                ccf: 0.0,
                coupon_rate: ftp_3y + 0.04,
                maturity_years: 3.0,
                amortization: LoanAmortization::LevelPay,
                origination_fee_rate: 0.0040,
                commitment_fee_rate: 0.0,
                transaction_cost: 1_000.0,
                funding_rate: ftp_3y,
                operating_cost_rate: 0.0060,
                fixed_operating_cost: 400.0,
                pd: 0.022,
                lgd: 0.50,
                asset_correlation_override: None,
                exposure_class: ExposureClass::OtherRetail,
                capital_return_rate: cap_ret_1y,
                tax_rate: 0.21,
                hurdle_rate: 0.15,
                confidence_level: 0.999,
            },
        ),
    ];

    let hw = ShortRateModel::HullWhite {
        kappa: 0.15,
        sigma: 0.010,
        initial_curve: curve.clone(),
    };
    let solver_cfg = RootSolverConfig::default();
    let mc_var_cfg = StochasticRarocConfig {
        num_paths: 5_000,
        seed: MASTER_SEED_POLICY,
        antithetic: true,
        num_threads: Some(threads),
        short_rate: hw.clone(),
        corr_rate_credit: -0.20,
        credit_ar1_phi: 0.85,
        use_frye_jacobs_lgd: true,
        ec_method: EconomicCapitalMethod::MonteCarloVar { confidence: 0.999 },
    };
    let mc_es_cfg = StochasticRarocConfig {
        num_paths: 5_000,
        seed: MASTER_SEED_POLICY,
        antithetic: true,
        num_threads: Some(threads),
        short_rate: hw,
        corr_rate_credit: -0.20,
        credit_ar1_phi: 0.85,
        use_frye_jacobs_lgd: true,
        ec_method: EconomicCapitalMethod::MonteCarloExpectedShortfall { confidence: 0.99 },
    };

    let mut out = Vec::with_capacity(segments.len());
    for (label, spec) in segments {
        let irb = solve_raroc_hurdle_coupon_analytic(&spec)?;
        let mc_var = solve_raroc_hurdle_coupon_monte_carlo(&spec, &mc_var_cfg, solver_cfg)?;
        let mc_es = solve_raroc_hurdle_coupon_monte_carlo(&spec, &mc_es_cfg, solver_cfg)?;

        let mut stress_spec = spec.clone();
        stress_spec.hurdle_rate += 0.025; // +250 bps CCyB-equivalent equity hurdle
        stress_spec.pd = (spec.pd * 1.5).min(0.99); // 1.5x recession PD shock
        stress_spec.funding_rate += 0.010; // +100 bps funding shock
        let stress = solve_raroc_hurdle_coupon_analytic(&stress_spec)?;

        let max_eva_rel_err = [
            irb.eva_residual.abs() / spec.drawn_principal,
            mc_var.eva_residual.abs() / spec.drawn_principal,
            mc_es.eva_residual.abs() / spec.drawn_principal,
            stress.eva_residual.abs() / spec.drawn_principal,
        ]
        .into_iter()
        .fold(0.0_f64, f64::max);

        if max_eva_rel_err >= 1e-6 {
            return Err(LoanpriceError::NumericalInstability {
                context: "policy_exercise_a",
                message: format!(
                    "EVA residual tolerance violated for {label}: {max_eva_rel_err:.3e}"
                ),
            });
        }

        // Express stressed coupon spread relative to baseline FTP to measure total pass-through
        let stress_vs_base_ftp_bps = (stress.breakeven_coupon - spec.funding_rate) * 10_000.0;
        out.push(PolicyARow {
            segment: label,
            ead_m: spec.ead() / 1e6,
            pd_pct: spec.pd * 100.0,
            lgd_pct: spec.lgd * 100.0,
            rho_irb: irb.raroc_breakdown.asset_correlation,
            ftp_pct: spec.funding_rate * 100.0,
            irb_spread_bps: irb.credit_spread_over_ftp_bps,
            mc_var_bps: mc_var.credit_spread_over_ftp_bps,
            mc_es99_bps: mc_es.credit_spread_over_ftp_bps,
            stress_spread_bps: stress_vs_base_ftp_bps,
            delta_stress_bps: stress_vs_base_ftp_bps - irb.credit_spread_over_ftp_bps,
            irb_ec_pct_ead: irb.raroc_breakdown.economic_capital / spec.ead() * 100.0,
            max_eva_rel_err,
        });
    }
    Ok(out)
}

// ============================================================================
// Policy Exercise B: Fed Z.1-Calibrated $500M CLO/RMBS Waterfall & Stress OAS
// ============================================================================

struct PolicyBTrancheRow {
    name: String,
    bal_m: f64,
    wal_yr: f64,
    bey_pct: f64,
    mod_dur: f64,
    z_spread_bps: f64,
    base_oas_bps: f64,
    stress_oas_bps: f64,
    stress_loss_prob_pct: f64,
}

struct PolicyBTriggerRow {
    name: String,
    base_breach_pct: f64,
    stress_breach_pct: f64,
}

struct PolicyBResult {
    det_months: usize,
    det_call_month: Option<u32>,
    max_period_imbalance: f64,
    bal_conservation_err: f64,
    prepay_vol_used: f64,
    tranches: Vec<PolicyBTrancheRow>,
    triggers: Vec<PolicyBTriggerRow>,
}

fn build_clo_market_config(
    deal: &DealSpec,
    curve: ZeroCurve,
    num_paths: usize,
    threads: usize,
    prepay_shock_vol: f64,
) -> StochasticMarketConfig {
    StochasticMarketConfig {
        num_paths,
        horizon_months: deal.collateral.total_horizon_months(),
        seed: MASTER_SEED_POLICY,
        antithetic: true,
        num_threads: Some(threads),
        short_rate: ShortRateModel::HullWhite {
            kappa: 0.15,
            sigma: 0.012,
            initial_curve: curve,
        },
        corr_rate_credit: -0.25,
        corr_rate_prepay: -0.35,
        corr_credit_prepay: 0.20,
        credit_ar1_phi: 0.85,
        prepay_shock_vol,
        mortgage_spread_over_short: 0.0185,
    }
}

fn run_policy_b(
    base_curve: &ZeroCurve,
    stress_curve: &ZeroCurve,
    z1: &Z1Anchor,
    threads: usize,
) -> Result<PolicyBResult> {
    let base_deal = canonical_clo_500m_benchmark_deal();
    let idx_rate = 0.0439; // 2026-12-14 3M UST CMT
    let wf = run_waterfall(&base_deal, Some(&[idx_rate]), None)?;
    if wf.max_period_imbalance >= 1e-8 {
        return Err(LoanpriceError::NumericalInstability {
            context: "policy_exercise_b",
            message: format!(
                "waterfall max_period_imbalance {:.3e} >= 1e-8",
                wf.max_period_imbalance
            ),
        });
    }
    if wf.collateral.balance_conservation_error >= 1e-6 {
        return Err(LoanpriceError::NumericalInstability {
            context: "policy_exercise_b",
            message: format!(
                "collateral balance_conservation_error {:.3e} >= 1e-6",
                wf.collateral.balance_conservation_error
            ),
        });
    }

    let solver_cfg = RootSolverConfig::default();
    let det_analytics = analyze_all_tranches_parallel(
        &base_deal,
        &wf,
        Some(base_curve),
        Some(&[idx_rate]),
        None,
        Some(threads),
        solver_cfg,
    )?;

    let target_prices: Vec<f64> = base_deal
        .tranches
        .iter()
        .map(|t| t.issue_price * t.initial_balance)
        .collect();

    let prepay_vol = z1.prepay_shock_vol_clamped;
    let base_mkt =
        build_clo_market_config(&base_deal, base_curve.clone(), 5_000, threads, prepay_vol);
    let base_mc =
        run_monte_carlo_waterfall(&base_deal, &base_mkt, Some(&target_prices), solver_cfg)?;

    let mut stress_deal = base_deal.clone();
    stress_deal.collateral.prepayment = PrepaymentModel::Psa {
        multiplier: 1.0,
        ramp_months: 30,
        peak_cpr: 0.06,
    };
    stress_deal.collateral.default_model = DefaultModel::Sda { multiplier: 3.5 };
    stress_deal.collateral.recovery = RecoveryModel::FixedLgd {
        lgd: 0.50,
        lag_months: 6,
    };
    let stress_mkt = build_clo_market_config(
        &stress_deal,
        stress_curve.clone(),
        5_000,
        threads,
        prepay_vol,
    );
    let stress_mc =
        run_monte_carlo_waterfall(&stress_deal, &stress_mkt, Some(&target_prices), solver_cfg)?;

    let mut tranches = Vec::with_capacity(base_deal.tranches.len());
    for i in 0..base_deal.tranches.len() {
        let spec = &base_deal.tranches[i];
        let det = &det_analytics[i];
        let bm = &base_mc.tranches[i];
        let sm = &stress_mc.tranches[i];
        tranches.push(PolicyBTrancheRow {
            name: spec.name.clone(),
            bal_m: spec.initial_balance / 1e6,
            wal_yr: det.wal_years,
            bey_pct: det.irr.bond_equivalent_yield * 100.0,
            mod_dur: det.duration_convexity.modified_duration,
            z_spread_bps: det.z_spread_bps.unwrap_or(f64::NAN),
            base_oas_bps: bm.oas.map_or(f64::NAN, |o| o.oas_bps),
            stress_oas_bps: sm.oas.map_or(f64::NAN, |o| o.oas_bps),
            stress_loss_prob_pct: sm.loss_probability * 100.0,
        });
    }

    let mut triggers = Vec::with_capacity(base_deal.coverage_tests.len());
    for (i, test) in base_deal.coverage_tests.iter().enumerate() {
        triggers.push(PolicyBTriggerRow {
            name: test.name.clone(),
            base_breach_pct: base_mc.trigger_breach_probabilities[i] * 100.0,
            stress_breach_pct: stress_mc.trigger_breach_probabilities[i] * 100.0,
        });
    }

    Ok(PolicyBResult {
        det_months: wf.collateral.periods.len(),
        det_call_month: wf.call_executed_month,
        max_period_imbalance: wf.max_period_imbalance,
        bal_conservation_err: wf.collateral.balance_conservation_error,
        prepay_vol_used: prepay_vol,
        tranches,
        triggers,
    })
}

// ============================================================================
// LaTeX Formatting Helpers
// ============================================================================

fn latex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '%' => out.push_str("\\%"),
            '$' => out.push_str("\\$"),
            '_' => out.push_str("\\_"),
            '&' => out.push_str("\\&"),
            '#' => out.push_str("\\#"),
            _ => out.push(ch),
        }
    }
    out
}

fn render_latex_tables(
    s1a: &Study1AResult,
    s1b: &Study1BResult,
    pol_a: &[PolicyARow],
    pol_b: &PolicyBResult,
    z1: &Z1Anchor,
) -> Result<String> {
    let mut tex = String::with_capacity(8192);

    // Table 1: Study 1A
    writeln!(tex, "% Requires \\usepackage{{booktabs,threeparttable}}")
        .map_err(|e| LoanpriceError::invalid_input("fmt", e.to_string()))?;
    writeln!(
        tex,
        "\\begin{{table}}[htbp]\n\\centering\n\\begin{{threeparttable}}"
    )
    .ok();
    writeln!(
        tex,
        "\\caption{{Monte Carlo Finite-Sample Size, Power, Bias, RMSE, and 95\\% CI Coverage of Plug-In Basel II/III IRB RAROC Hurdle Coupon}}"
    )
    .ok();
    writeln!(tex, "\\label{{tab:mc_size_power}}").ok();
    writeln!(tex, "\\small\n\\begin{{tabular}}{{rrrrrrrr}}").ok();
    writeln!(tex, "\\toprule").ok();
    writeln!(
        tex,
        "$N$ & Bias (bps) & RMSE (bps) & $\\sqrt{{N}}\\cdot$RMSE & 95\\% Cov. & Size ($\\alpha=0.05$) & Power (+100 bps) & Power (+150 bps) \\\\"
    )
    .ok();
    writeln!(tex, "\\midrule").ok();
    for r in &s1a.rows {
        writeln!(
            tex,
            "{} & {:+.2} & {:.2} & {:.1} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            r.n_loans,
            r.bias_bps,
            r.rmse_bps,
            r.sqrt_n_rmse_bps,
            r.cov_95,
            r.size_05,
            r.power_p100,
            r.power_p150
        )
        .ok();
    }
    writeln!(tex, "\\midrule").ok();
    writeln!(
        tex,
        "\\multicolumn{{8}}{{l}}{{\\textit{{Correlated-default pitfall: $N={}$ pooled across $G={}$ Vasicek cohorts ($\\rho={:.2}$, $n_g={}$) under $H_0$}}}} \\\\",
        s1a.cohort_g * s1a.cohort_n_per_g,
        s1a.cohort_g,
        s1a.cohort_rho,
        s1a.cohort_n_per_g
    )
    .ok();
    writeln!(
        tex,
        "\\multicolumn{{3}}{{l}}{{Inference Rule}} & Mean SE & Emp. SD & 95\\% Cov. & Size & \\\\"
    )
    .ok();
    for cr in &s1a.cohort_rows {
        writeln!(
            tex,
            "\\multicolumn{{3}}{{l}}{{{}}} & {:.2} & {:.2} & {:.3} & {:.3} & \\\\",
            latex_escape(cr.label),
            cr.mean_se_bps,
            cr.emp_sd_bps,
            cr.cov_95,
            cr.size_05
        )
        .ok();
    }
    writeln!(tex, "\\bottomrule\n\\end{{tabular}}").ok();
    writeln!(
        tex,
        "\\begin{{tablenotes}}[flushleft]\\footnotesize\n\\item \\textit{{Notes:}} $R={}$ replications per cell (\\texttt{{Xoshiro256++}}, seed \\texttt{{{MASTER_SEED_1A}}}). Null DGP: $\\text{{PD}}_0={:.2}\\%$, LGD $=45\\%$, corporate $M=3$ yr, EAD $=\\$11$M, $r_h=15\\%$, $\\tau=21\\%$, population hurdle coupon $c^*_0={:.4}\\%$. Power reported for two-sided Wald test at nominal $\\alpha=0.05$ against $\\Delta\\text{{PD}}=+100$ and $+150$ bps (+50 bps omitted for width; shown in console output).\n\\end{{tablenotes}}\n\\end{{threeparttable}}\n\\end{{table}}\n",
        s1a.reps,
        s1a.pd0 * 100.0,
        s1a.c0 * 100.0
    )
    .ok();

    // Table 2: Study 1B
    writeln!(
        tex,
        "\\begin{{table}}[htbp]\n\\centering\n\\begin{{threeparttable}}"
    )
    .ok();
    writeln!(
        tex,
        "\\caption{{Monte Carlo Path Convergence and Antithetic Variance Reduction for Stochastic RAROC}}"
    )
    .ok();
    writeln!(tex, "\\label{{tab:mc_convergence}}").ok();
    writeln!(tex, "\\small\n\\begin{{tabular}}{{rrrrrrrr}}").ok();
    writeln!(tex, "\\toprule").ok();
    writeln!(
        tex,
        "& \\multicolumn{{3}}{{c}}{{Crude MC EL (USD)}} & \\multicolumn{{3}}{{c}}{{Antithetic MC EL (USD)}} & \\\\"
    )
    .ok();
    writeln!(tex, "\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}").ok();
    writeln!(
        tex,
        "Paths $M$ & Bias & RMSE & 95\\% Cov. & Bias & RMSE & 95\\% Cov. & VRF / EC Bias \\\\"
    )
    .ok();
    writeln!(tex, "\\midrule").ok();
    for r in &s1b.rows {
        writeln!(
            tex,
            "{} & {:+.0} & {:.0} & {:.3} & {:+.0} & {:.0} & {:.3} & {:.2}$\\times$ / {:+.0} \\\\",
            r.m_paths,
            r.el_bias_crude,
            r.el_rmse_crude,
            r.el_cov_crude,
            r.el_bias_anti,
            r.el_rmse_anti,
            r.el_cov_anti,
            r.vrf_el,
            r.ec_bias_anti
        )
        .ok();
    }
    writeln!(tex, "\\bottomrule\n\\end{{tabular}}").ok();
    writeln!(
        tex,
        "\\begin{{tablenotes}}[flushleft]\\footnotesize\n\\item \\textit{{Notes:}} $R={}$ replications per path budget (seed \\texttt{{{MASTER_SEED_1B}}}). Reference oracle ({} antithetic paths): $\\text{{EL}}_{{\\text{{ref}}}}=\\${:.2}$ (MC SE $=\\${:.2}$), $\\text{{EC}}_{{99.9\\%}}=\\${:.2}$. Vasicek short rate ($r_0=\\theta=4.5\\%$, $\\kappa=0.25$, $\\sigma=1.2\\%$), $\\rho_{{rc}}=-0.20$, AR(1) $\\phi_c=0.85$, Frye--Jacobs LGD. VRF $=\\text{{RMSE}}_{{\\text{{crude}}}}^2/\\text{{RMSE}}_{{\\text{{anti}}}}^2$. EC Bias is the finite-sample 99.9\\% VaR economic capital bias (USD, antithetic).\n\\end{{tablenotes}}\n\\end{{threeparttable}}\n\\end{{table}}\n",
        s1b.reps,
        s1b.ref_paths,
        s1b.ref_el,
        s1b.ref_el_se,
        s1b.ref_ec_var999
    )
    .ok();

    // Table 3: Policy Exercise A
    writeln!(
        tex,
        "\\begin{{table}}[htbp]\n\\centering\n\\begin{{threeparttable}}"
    )
    .ok();
    writeln!(
        tex,
        "\\caption{{Break-Even RAROC Hurdle Spreads Over UST FTP Across Basel II/III Asset Classes (2026-12-14 Curve)}}"
    )
    .ok();
    writeln!(tex, "\\label{{tab:policy_raroc}}").ok();
    writeln!(tex, "\\small\n\\begin{{tabular}}{{lrrrrrrrr}}").ok();
    writeln!(tex, "\\toprule").ok();
    writeln!(
        tex,
        "Segment & EAD (\\$M) & PD (\\%) & $\\rho$ & FTP (\\%) & IRB (bps) & MC VaR & MC ES$_{{99}}$ & Stress (bps) \\\\"
    )
    .ok();
    writeln!(tex, "\\midrule").ok();
    for r in pol_a {
        writeln!(
            tex,
            "{} & {:.2} & {:.2} & {:.4} & {:.2} & {:+.1} & {:+.1} & {:+.1} & {:+.1} \\\\",
            latex_escape(r.segment),
            r.ead_m,
            r.pd_pct,
            r.rho_irb,
            r.ftp_pct,
            r.irb_spread_bps,
            r.mc_var_bps,
            r.mc_es99_bps,
            r.stress_spread_bps
        )
        .ok();
    }
    writeln!(tex, "\\bottomrule\n\\end{{tabular}}").ok();
    writeln!(
        tex,
        "\\begin{{tablenotes}}[flushleft]\\footnotesize\n\\item \\textit{{Notes:}} All spreads reported in bps over baseline matched-maturity U.S. Treasury CMT zero rate (2026-12-14 curve, log-linear discount bootstrap). MC VaR (99.9\\%) and MC ES (99.0\\%) use 5,000 antithetic Hull--White 1F + Frye--Jacobs paths ($\\kappa=0.15$, $\\sigma=1.0\\%$, $\\rho_{{rc}}=-0.20$, $\\phi_c=0.85$, seed \\texttt{{{MASTER_SEED_POLICY}}}). Stress scenario applies $1.5\\times$ PD, $+250$ bps ROE hurdle ($17.5\\%$), and $+100$ bps funding shift. All EVA residuals $<10^{{-6}}\\times A_{{\\text{{drawn}}}}$.\n\\end{{tablenotes}}\n\\end{{threeparttable}}\n\\end{{table}}\n"
    )
    .ok();

    // Table 4: Policy Exercise B
    writeln!(
        tex,
        "\\begin{{table}}[htbp]\n\\centering\n\\begin{{threeparttable}}"
    )
    .ok();
    writeln!(
        tex,
        "\\caption{{Fed Z.1--Calibrated \\$500M CLO/RMBS Waterfall, Static Z-Spread, and Stress OAS (5,000 Paths)}}").ok();
    writeln!(tex, "\\label{{tab:policy_clo_oas}}").ok();
    writeln!(tex, "\\small\n\\begin{{tabular}}{{lrrrrrrrr}}").ok();
    writeln!(tex, "\\toprule").ok();
    writeln!(
        tex,
        "Tranche & Bal (\\$M) & WAL (yr) & BEY (\\%) & ModDur & Z-Sprd & Base OAS & Stress OAS & Loss Prob (\\%) \\\\"
    )
    .ok();
    writeln!(tex, "\\midrule").ok();
    for r in &pol_b.tranches {
        writeln!(
            tex,
            "{} & {:.1} & {:.2} & {:.2} & {:.2} & {:.1} & {:.1} & {:.1} & {:.2} \\\\",
            latex_escape(&r.name),
            r.bal_m,
            r.wal_yr,
            r.bey_pct,
            r.mod_dur,
            r.z_spread_bps,
            r.base_oas_bps,
            r.stress_oas_bps,
            r.stress_loss_prob_pct
        )
        .ok();
    }
    writeln!(tex, "\\midrule").ok();
    writeln!(
        tex,
        "\\multicolumn{{5}}{{l}}{{Coverage Test Breach Probabilities (5,000 paths)}} & \\multicolumn{{2}}{{r}}{{Baseline (\\%)}} & \\multicolumn{{2}}{{r}}{{Stress (\\%)}} \\\\"
    )
    .ok();
    for tr in &pol_b.triggers {
        writeln!(
            tex,
            "\\multicolumn{{5}}{{l}}{{{}}} & \\multicolumn{{2}}{{r}}{{{:.2}}} & \\multicolumn{{2}}{{r}}{{{:.2}}} \\\\",
            latex_escape(&tr.name),
            tr.base_breach_pct,
            tr.stress_breach_pct
        )
        .ok();
    }
    writeln!(tex, "\\bottomrule\n\\end{{tabular}}").ok();
    writeln!(
        tex,
        "\\begin{{tablenotes}}[flushleft]\\footnotesize\n\\item \\textit{{Notes:}} Anchored to Fed Z.1 private-label RMBS ({}, latest {}, prepay-shock vol $= {:.2}\\%$) and 2026-12-14 U.S. Treasury CMT curve. Deterministic waterfall terminated at month {} (max imbalance $= {:.2e}$, collateral conservation error $= {:.2e}$). Baseline: 150\\% PSA / 150\\% SDA / 40\\% LGD; Stress: 100\\% PSA / 350\\% SDA / 50\\% LGD / $+150$ bps parallel UST shift (seed \\texttt{{{MASTER_SEED_POLICY}}}). Spreads in bps.\n\\end{{tablenotes}}\n\\end{{threeparttable}}\n\\end{{table}}",
        latex_escape(&z1.source_desc),
        latex_escape(&z1.latest_date),
        pol_b.prepay_vol_used * 100.0,
        pol_b.det_call_month.unwrap_or(pol_b.det_months as u32),
        pol_b.max_period_imbalance,
        pol_b.bal_conservation_err
    )
    .ok();

    Ok(tex)
}

// ============================================================================
// Orchestrator
// ============================================================================

fn run() -> Result<()> {
    let write_tex = parse_write_tex_arg()?;
    let t0 = Instant::now();
    let threads = available_threads();

    let base_curve = bootstrap_par_curve(
        &ust_2026_12_14_quotes(0.0),
        InterpolationMethod::LogLinearDiscount,
    )?;
    let stress_curve = bootstrap_par_curve(
        &ust_2026_12_14_quotes(0.015),
        InterpolationMethod::LogLinearDiscount,
    )?;
    let z1 = load_z1_anchor()?;

    println!("==========================================================================================");
    println!(
        " loanprice-rs — Deepening Pass 3: PhD Empirical Replication & Monte Carlo Power Study"
    );
    println!(" Threads: {threads} | Pure base Rust (std only, zero external crates, #![forbid(unsafe_code)])");
    println!("==========================================================================================");
    println!(
        " Empirical UST CMT Anchor (2026-12-14): 1Y={:.4}% | 2Y={:.4}% | 3Y={:.4}% | 5Y={:.4}% | 10Y={:.4}%",
        base_curve.zero_rate(1.0)? * 100.0,
        base_curve.zero_rate(2.0)? * 100.0,
        base_curve.zero_rate(3.0)? * 100.0,
        base_curve.zero_rate(5.0)? * 100.0,
        base_curve.zero_rate(10.0)? * 100.0
    );
    println!(
        " Empirical Fed Z.1 Anchor ({}, {} rows, latest {}): RMBS=${:.0}M / Mortgages=${:.0}M ({:.2}%), ABS=${:.0}M, Ann.Vol={:.2}%",
        z1.source_desc,
        z1.row_count,
        z1.latest_date,
        z1.private_rmbs_millions,
        z1.private_mortgages_millions,
        z1.rmbs_share_pct,
        z1.abs_liabilities_millions,
        z1.annualized_log_growth_vol * 100.0
    );

    // Study 1A
    let t1a = Instant::now();
    let s1a = run_study_1a(
        base_curve.zero_rate(3.0)?,
        base_curve.zero_rate(1.0)?,
        threads,
    )?;
    let d1a = t1a.elapsed().as_secs_f64();

    println!("\n[TABLE 1] Study 1A — Plug-In Basel II/III IRB RAROC Hurdle Coupon (R={} reps/cell, {:.2}s)", s1a.reps, d1a);
    println!(
        "  Null: PD_0={:.2}%, LGD=45%, Corporate M=3y, c*_0={:.4}% | seed={}",
        s1a.pd0 * 100.0,
        s1a.c0 * 100.0,
        MASTER_SEED_1A
    );
    println!(
        "  {:>6} | {:>10} | {:>10} | {:>11} | {:>8} | {:>7} | {:>8} | {:>9} | {:>9} | {:>4}",
        "N",
        "Bias(bps)",
        "RMSE(bps)",
        "sqrtN*RMSE",
        "95% Cov",
        "Size",
        "Pwr+50",
        "Pwr+100",
        "Pwr+150",
        "Bnd"
    );
    println!("  {}", "-".repeat(104));
    for r in &s1a.rows {
        println!(
            "  {:>6} | {:>+10.3} | {:>10.3} | {:>11.2} | {:>8.3} | {:>7.3} | {:>8.3} | {:>9.3} | {:>9.3} | {:>4}",
            r.n_loans, r.bias_bps, r.rmse_bps, r.sqrt_n_rmse_bps, r.cov_95, r.size_05,
            r.power_p50, r.power_p100, r.power_p150, r.boundary_hits
        );
    }
    println!(
        "\n  Correlated-Default Pitfall (N={} pooled, G={} Vasicek cohorts, rho={:.2}, n_g={}):",
        s1a.cohort_g * s1a.cohort_n_per_g,
        s1a.cohort_g,
        s1a.cohort_rho,
        s1a.cohort_n_per_g
    );
    for cr in &s1a.cohort_rows {
        println!(
            "    {:<34} | Mean SE={:6.2} bps | Emp SD={:6.2} bps | 95% Cov={:.3} | Size={:.3}",
            cr.label, cr.mean_se_bps, cr.emp_sd_bps, cr.cov_95, cr.size_05
        );
    }

    // Study 1B
    let t1b = Instant::now();
    let s1b = run_study_1b(threads)?;
    let d1b = t1b.elapsed().as_secs_f64();

    println!("\n[TABLE 2] Study 1B — MC Path Convergence & Antithetic Variance Reduction (R={} reps/M, {:.2}s)", s1b.reps, d1b);
    println!(
        "  Reference ({} antithetic paths): EL=${:.2} (SE=${:.2}), EC_99.9%=${:.2}",
        s1b.ref_paths, s1b.ref_el, s1b.ref_el_se, s1b.ref_ec_var999
    );
    println!(
        "  {:>6} | {:>10} | {:>10} | {:>7} | {:>10} | {:>10} | {:>7} | {:>7} | {:>11} | {:>11}",
        "M",
        "ELBiasCr",
        "ELRmseCr",
        "CovCr",
        "ELBiasAn",
        "ELRmseAn",
        "CovAn",
        "VRF_EL",
        "ECBiasAn",
        "ECRmseAn"
    );
    println!("  {}", "-".repeat(114));
    for r in &s1b.rows {
        println!(
            "  {:>6} | {:>+10.1} | {:>10.1} | {:>7.3} | {:>+10.1} | {:>10.1} | {:>7.3} | {:>6.2}x | {:>+11.0} | {:>11.0}",
            r.m_paths, r.el_bias_crude, r.el_rmse_crude, r.el_cov_crude,
            r.el_bias_anti, r.el_rmse_anti, r.el_cov_anti, r.vrf_el,
            r.ec_bias_anti, r.ec_rmse_anti
        );
    }

    // Policy Exercise A
    let tpa = Instant::now();
    let pol_a = run_policy_a(&base_curve, threads)?;
    let dpa = tpa.elapsed().as_secs_f64();

    println!("\n[TABLE 3] Policy Exercise A — Basel IRB vs. Hull-White MC vs. Macroprudential Stress ({:.2}s)", dpa);
    println!("  {:22} | {:>6} | {:>5} | {:>4} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>9} | {:>7} | {:>8} | {:>8}",
        "Segment", "EAD$M", "PD%", "LGD%", "rho", "FTP%", "IRB(bps)", "MC VaR", "MC ES99", "Stress", "dStr", "EC/EAD%", "MaxEVA");
    println!("  {}", "-".repeat(133));
    for r in &pol_a {
        println!(
            "  {:22} | {:>6.2} | {:>5.2} | {:>4.0} | {:>6.4} | {:>6.2} | {:>+8.2} | {:>+8.2} | {:>+8.2} | {:>+9.2} | {:>+7.1} | {:>7.2}% | {:>8.1e}",
            r.segment, r.ead_m, r.pd_pct, r.lgd_pct, r.rho_irb, r.ftp_pct,
            r.irb_spread_bps, r.mc_var_bps, r.mc_es99_bps, r.stress_spread_bps,
            r.delta_stress_bps, r.irb_ec_pct_ead, r.max_eva_rel_err
        );
    }

    // Policy Exercise B
    let tpb = Instant::now();
    let pol_b = run_policy_b(&base_curve, &stress_curve, &z1, threads)?;
    let dpb = tpb.elapsed().as_secs_f64();

    println!("\n[TABLE 4] Policy Exercise B — Fed Z.1 $500M CLO/RMBS Waterfall & Stress OAS (5,000 paths, {:.2}s)", dpb);
    println!(
        "  Det. periods={} (call={:?}) | max_period_imbalance={:.2e} | bal_conservation_err={:.2e} | prepay_vol={:.2}%",
        pol_b.det_months, pol_b.det_call_month, pol_b.max_period_imbalance, pol_b.bal_conservation_err, pol_b.prepay_vol_used * 100.0
    );
    println!(
        "  {:8} | {:>6} | {:>7} | {:>7} | {:>7} | {:>8} | {:>9} | {:>10} | {:>11}",
        "Tranche",
        "Bal$M",
        "WAL(y)",
        "BEY(%)",
        "ModDur",
        "Z-Sprd",
        "BaseOAS",
        "StressOAS",
        "StressLoss%"
    );
    println!("  {}", "-".repeat(94));
    for r in &pol_b.tranches {
        println!(
            "  {:8} | {:>6.1} | {:>7.3} | {:>7.3} | {:>7.3} | {:>8.2} | {:>9.2} | {:>10.2} | {:>11.2}",
            r.name, r.bal_m, r.wal_yr, r.bey_pct, r.mod_dur,
            r.z_spread_bps, r.base_oas_bps, r.stress_oas_bps, r.stress_loss_prob_pct
        );
    }
    println!("  Coverage Test Breach Probabilities (Baseline vs. Stress):");
    for tr in &pol_b.triggers {
        println!(
            "    {:<20} | Baseline={:>6.2}% | Stress={:>6.2}%",
            tr.name, tr.base_breach_pct, tr.stress_breach_pct
        );
    }

    let tex = render_latex_tables(&s1a, &s1b, &pol_a, &pol_b, &z1)?;
    if let Some(ref path) = write_tex {
        fs::write(path, &tex).map_err(|e| LoanpriceError::IoError {
            context: path.display().to_string(),
            message: e.to_string(),
        })?;
        println!("\nWrote LaTeX tables to {}", path.display());
    }

    println!("\n================================= LATEX TABLES (STDOUT) =================================");
    print!("{tex}");
    println!("==========================================================================================");
    println!("Total elapsed: {:.2}s", t0.elapsed().as_secs_f64());

    Ok(())
}
