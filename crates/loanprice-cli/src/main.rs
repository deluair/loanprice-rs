//! Zero-dependency production CLI for `loanprice-rs`.
//!
//! Uses only `std` and `loanprice-core` (zero external crates).
//! Supports `estimate`, `parity`, `bench`, `demo`, plus direct `waterfall`,
//! `monte-carlo`, `raroc`, and `spec-summary` commands.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use loanprice_core::analytics::{
    analyze_all_tranches_parallel, analyze_tranche, compute_yield_to_worst, RootSolverConfig,
};
use loanprice_core::collateral::{
    AmortizationType, CollateralPoolSpec, DefaultModel, PoolCouponSpec, PrepaymentModel,
    RecoveryModel, TerminalRecoveryPolicy,
};
use loanprice_core::curve::{
    bootstrap_par_curve, zero_curve_from_ust_points, InterpolationMethod, ParYieldQuote, ZeroCurve,
};
use loanprice_core::io::{
    load_fdic_call_reports_csv, load_ust_yield_curve_csv, read_csv_file, CsvTable, JsonValue,
};
use loanprice_core::linalg::{empirical_quantile, WelfordStats};
use loanprice_core::raroc::{
    basel_irb_capital, evaluate_raroc_analytic, solve_raroc_batch_analytic_parallel,
    solve_raroc_hurdle_coupon_analytic, solve_raroc_hurdle_coupon_monte_carlo,
    EconomicCapitalMethod, ExposureClass, HurdlePricingResult, LoanAmortization, LoanExposureSpec,
    StochasticRarocConfig,
};
use loanprice_core::stochastic::{
    run_monte_carlo_waterfall, MonteCarloWaterfallResult, ShortRateModel, StochasticMarketConfig,
};
use loanprice_core::waterfall::{
    canonical_clo_500m_benchmark_deal, run_waterfall, CallSpec, CoverageTestSpec, CoverageTestType,
    DealSpec, TrancheCoupon, TrancheSeniority, TrancheSpec, TurboAmortizationSpec, WaterfallResult,
};
use loanprice_core::{LoanpriceError, Result};

const USAGE: &str = "\
loanprice-cli — Pure Base Rust RAROC, EIR/OAS & Multi-Tranche CLO/RMBS Waterfall Engine

USAGE:
    loanprice-cli <COMMAND> [OPTIONS]

PRODUCTION COMMANDS:
    estimate --input <csv> [--output <json>] [--threads <N>] [--paths <P>] [--seed <S>] [--ust-csv <path>]
                                        Run main estimator on empirical or structured CSV; print & write JSON + elapsed_ms
    parity --input <csv> [--output <json>] [--threads <N>] [--paths <P>] [--seed <S>]
                                        Run exact deterministic & seeded parity suite; write machine-readable JSON
    bench --input <csv> [--runs <R>] [--threads <N>] [--paths <P>] [--seed <S>] [--output <json>]
                                        Run cold + warm end-to-end benchmark timing; report median_ms + estimates
    demo [--threads <N>] [--paths <P>]  Run self-contained synthetic CLO/RMBS + RAROC demonstration

DIRECT MODULE COMMANDS:
    spec-summary                        Validate canonical $500M 5-tranche CLO/RMBS deal spec (JSON)
    waterfall [--index-rate <r>] [--ust-csv <path>]
                                        Run deterministic $500M CLO/RMBS waterfall & tranche analytics
    monte-carlo [--paths <P>] [--seed <S>] [--threads <N>] [--ust-csv <path>]
                                        Run parallel stochastic CLO/RMBS waterfall & OAS simulation
    raroc [--paths <P>] [--seed <S>] [--threads <N>] [--pd <p>] [--lgd <l>] [--hurdle <h>]
                                        Solve analytic & stochastic RAROC/EVA hurdle loan coupon
    help | version                      Print usage or version information
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputSchema {
    UstYieldCurve,
    SecuritizationZ1,
    FdicCallReports,
    LoanPortfolio,
    KeyValueParams,
}

impl InputSchema {
    const fn as_str(self) -> &'static str {
        match self {
            Self::UstYieldCurve => "ust_yield_curve",
            Self::SecuritizationZ1 => "securitization_z1",
            Self::FdicCallReports => "fdic_call_reports",
            Self::LoanPortfolio => "loan_portfolio",
            Self::KeyValueParams => "key_value_params",
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };

    let outcome = match cmd {
        "help" | "-h" | "--help" => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        "version" | "-V" | "--version" => {
            println!(
                "loanprice-cli {} (pure std, zero external crates)",
                env!("CARGO_PKG_VERSION")
            );
            return ExitCode::SUCCESS;
        }
        "estimate" => run_estimate_cmd(rest),
        "parity" => run_parity_cmd(rest),
        "bench" => run_bench_cmd(rest),
        "demo" => run_demo_cmd(rest),
        "spec-summary" => run_spec_summary(),
        "waterfall" => run_waterfall_cmd(rest),
        "monte-carlo" => run_monte_carlo_cmd(rest),
        "raroc" => run_raroc_cmd(rest),
        other => {
            eprintln!("error: unknown command `{other}`\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    match outcome {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn find_flag<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>> {
    for i in 0..args.len() {
        if args[i] == name {
            let val = args.get(i + 1).ok_or_else(|| {
                LoanpriceError::invalid_input("cli", format!("missing value for flag `{name}`"))
            })?;
            return Ok(Some(val.as_str()));
        }
    }
    Ok(None)
}

fn require_flag<'a>(args: &'a [String], name: &str) -> Result<&'a str> {
    find_flag(args, name)?.ok_or_else(|| {
        LoanpriceError::invalid_input("cli", format!("required flag `{name}` missing"))
    })
}

fn parse_flag_f64(args: &[String], name: &str, default: f64) -> Result<f64> {
    match find_flag(args, name)? {
        Some(raw) => raw.parse::<f64>().map_err(|e| LoanpriceError::ParseError {
            location: name.to_string(),
            message: format!("invalid f64 `{raw}`: {e}"),
        }),
        None => Ok(default),
    }
}

fn parse_flag_usize(args: &[String], name: &str, default: usize) -> Result<usize> {
    match find_flag(args, name)? {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|e| LoanpriceError::ParseError {
                location: name.to_string(),
                message: format!("invalid usize `{raw}`: {e}"),
            }),
        None => Ok(default),
    }
}

fn parse_opt_usize(args: &[String], name: &str) -> Result<Option<usize>> {
    match find_flag(args, name)? {
        Some(raw) => Ok(Some(raw.parse::<usize>().map_err(|e| {
            LoanpriceError::ParseError {
                location: name.to_string(),
                message: format!("invalid usize `{raw}`: {e}"),
            }
        })?)),
        None => Ok(None),
    }
}

fn parse_flag_u64(args: &[String], name: &str, default: u64) -> Result<u64> {
    match find_flag(args, name)? {
        Some(raw) => raw.parse::<u64>().map_err(|e| LoanpriceError::ParseError {
            location: name.to_string(),
            message: format!("invalid u64 `{raw}`: {e}"),
        }),
        None => Ok(default),
    }
}

fn effective_threads(requested: Option<usize>) -> Result<usize> {
    if requested == Some(0) {
        return Err(LoanpriceError::invalid_input(
            "threads",
            "--threads must be >= 1",
        ));
    }
    let avail = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    Ok(requested.unwrap_or(avail))
}

fn write_optional_output(args: &[String], content: &str) -> Result<()> {
    if let Some(out_path) = find_flag(args, "--output")? {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| LoanpriceError::IoError {
                    context: parent.display().to_string(),
                    message: e.to_string(),
                })?;
            }
        }
        fs::write(p, content).map_err(|e| LoanpriceError::IoError {
            context: p.display().to_string(),
            message: e.to_string(),
        })?;
    }
    Ok(())
}

fn load_optional_curve(args: &[String]) -> Result<ZeroCurve> {
    if let Some(csv_path) = find_flag(args, "--ust-csv")? {
        let pts = load_ust_yield_curve_csv(Path::new(csv_path), None)?;
        return zero_curve_from_ust_points(&pts, InterpolationMethod::LogLinearDiscount);
    }
    canonical_ust_zero_curve()
}

fn canonical_ust_quotes() -> Vec<ParYieldQuote> {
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

fn canonical_ust_zero_curve() -> Result<ZeroCurve> {
    bootstrap_par_curve(
        &canonical_ust_quotes(),
        InterpolationMethod::LogLinearDiscount,
    )
}

fn canonical_corporate_loan_spec(funding_rate: f64, capital_return_rate: f64) -> LoanExposureSpec {
    LoanExposureSpec {
        drawn_principal: 10_000_000.0,
        undrawn_commitment: 2_000_000.0,
        ccf: 0.50,
        coupon_rate: funding_rate + 0.028,
        maturity_years: 3.0,
        amortization: LoanAmortization::LevelPay,
        origination_fee_rate: 0.0050,
        commitment_fee_rate: 0.0025,
        transaction_cost: 15_000.0,
        funding_rate,
        operating_cost_rate: 0.0035,
        fixed_operating_cost: 12_000.0,
        pd: 0.015,
        lgd: 0.45,
        asset_correlation_override: None,
        exposure_class: ExposureClass::Corporate,
        capital_return_rate,
        tax_rate: 0.21,
        hurdle_rate: 0.15,
        confidence_level: 0.999,
    }
}

fn detect_input_schema(table: &CsvTable) -> Result<InputSchema> {
    let has = |name: &str| table.column_index(name).is_some();
    if has("tenor") && has("yield_pct") && has("date") {
        Ok(InputSchema::UstYieldCurve)
    } else if has("series_id") && has("date") && has("value") {
        Ok(InputSchema::SecuritizationZ1)
    } else if has("total_loans_net") && has("nonaccrual_loans") && has("total_deposits") {
        Ok(InputSchema::FdicCallReports)
    } else if has("drawn_principal") && has("pd") && has("lgd") {
        Ok(InputSchema::LoanPortfolio)
    } else if (has("param") && has("value")) || (has("key") && has("value")) {
        Ok(InputSchema::KeyValueParams)
    } else {
        Err(LoanpriceError::ParseError {
            location: "csv_headers".to_string(),
            message: format!(
                "unrecognized CSV schema with headers {:?}; expected UST CMT, Z.1 securitization, FDIC call reports, loan portfolio, or param/value table",
                table.headers
            ),
        })
    }
}

fn parse_key_value_map(table: &CsvTable) -> Result<HashMap<String, String>> {
    let key_col = if table.column_index("param").is_some() {
        "param"
    } else {
        "key"
    };
    let mut map = HashMap::with_capacity(table.rows.len());
    for i in 0..table.rows.len() {
        let k = table.cell(i, key_col)?.trim().to_string();
        let v = table.cell(i, "value")?.trim().to_string();
        if !k.is_empty() {
            map.insert(k, v);
        }
    }
    Ok(map)
}

fn map_f64(map: &HashMap<String, String>, key: &str, default: f64) -> Result<f64> {
    match map.get(key) {
        Some(raw) => raw.parse::<f64>().map_err(|e| LoanpriceError::ParseError {
            location: format!("param `{key}`"),
            message: format!("invalid f64 `{raw}`: {e}"),
        }),
        None => Ok(default),
    }
}

fn map_u32(map: &HashMap<String, String>, key: &str, default: u32) -> Result<u32> {
    match map.get(key) {
        Some(raw) => raw.parse::<u32>().map_err(|e| LoanpriceError::ParseError {
            location: format!("param `{key}`"),
            message: format!("invalid u32 `{raw}`: {e}"),
        }),
        None => Ok(default),
    }
}

fn build_deal_and_loan_from_kv(
    map: &HashMap<String, String>,
) -> Result<(DealSpec, LoanExposureSpec, f64)> {
    let mut deal = canonical_clo_500m_benchmark_deal();
    let initial_balance = map_f64(map, "initial_balance", deal.collateral.initial_balance)?;
    let scale = initial_balance / deal.collateral.initial_balance;
    deal.collateral.initial_balance = initial_balance;
    for tr in &mut deal.tranches {
        tr.initial_balance *= scale;
    }
    if let Some(ref mut res) = deal.reserve {
        res.initial_balance *= scale;
        res.target_balance *= scale;
    }

    let term = map_u32(
        map,
        "remaining_term_months",
        deal.collateral.remaining_term_months,
    )?;
    deal.collateral.original_term_months = term.max(deal.collateral.original_term_months);
    deal.collateral.remaining_term_months = term;

    let psa_mult = map_f64(map, "psa_multiplier", 1.5)?;
    deal.collateral.prepayment = PrepaymentModel::Psa {
        multiplier: psa_mult,
        ramp_months: 30,
        peak_cpr: 0.06,
    };
    let sda_mult = map_f64(map, "sda_multiplier", 1.5)?;
    deal.collateral.default_model = DefaultModel::Sda {
        multiplier: sda_mult,
    };
    let lgd = map_f64(map, "collateral_lgd", 0.40)?;
    let lag = map_u32(map, "recovery_lag_months", 6)?;
    deal.collateral.recovery = RecoveryModel::FixedLgd {
        lgd,
        lag_months: lag,
    };
    let wac_spread = map_f64(map, "collateral_spread", 0.0375)?;
    deal.collateral.coupon = PoolCouponSpec::Floating {
        spread: wac_spread,
        floor: 0.05,
        cap: Some(0.14),
    };
    let index_rate = map_f64(map, "index_rate", 0.045)?;
    deal.validate()?;

    let funding_rate = map_f64(map, "funding_rate", 0.047)?;
    let capital_return = map_f64(map, "capital_return_rate", index_rate)?;
    let mut loan = canonical_corporate_loan_spec(funding_rate, capital_return);
    loan.drawn_principal = map_f64(map, "drawn_principal", loan.drawn_principal)?;
    loan.undrawn_commitment = map_f64(map, "undrawn_commitment", loan.undrawn_commitment)?;
    loan.ccf = map_f64(map, "ccf", loan.ccf)?;
    loan.maturity_years = map_f64(map, "maturity_years", loan.maturity_years)?;
    loan.pd = map_f64(map, "pd", loan.pd)?;
    loan.lgd = map_f64(map, "lgd", loan.lgd)?;
    loan.hurdle_rate = map_f64(map, "hurdle_rate", loan.hurdle_rate)?;
    loan.tax_rate = map_f64(map, "tax_rate", loan.tax_rate)?;
    loan.validate()?;

    Ok((deal, loan, index_rate))
}

fn parse_loan_portfolio_csv(table: &CsvTable) -> Result<Vec<(String, LoanExposureSpec)>> {
    let mut out = Vec::with_capacity(table.rows.len());
    for i in 0..table.rows.len() {
        let id = if table.column_index("loan_id").is_some() {
            table.cell(i, "loan_id")?.trim().to_string()
        } else {
            format!("loan_{}", i + 1)
        };
        let drawn_principal = table.cell_f64(i, "drawn_principal")?;
        let undrawn_commitment = if table.column_index("undrawn_commitment").is_some() {
            table.cell_f64(i, "undrawn_commitment")?
        } else {
            0.0
        };
        let ccf = if table.column_index("ccf").is_some() {
            table.cell_f64(i, "ccf")?
        } else {
            0.50
        };
        let funding_rate = if table.column_index("funding_rate").is_some() {
            table.cell_f64(i, "funding_rate")?
        } else {
            0.047
        };
        let coupon_rate = if table.column_index("coupon_rate").is_some() {
            table.cell_f64(i, "coupon_rate")?
        } else {
            funding_rate + 0.025
        };
        let maturity_years = if table.column_index("maturity_years").is_some() {
            table.cell_f64(i, "maturity_years")?
        } else {
            3.0
        };
        let amortization = if table.column_index("amortization").is_some() {
            match table
                .cell(i, "amortization")?
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "bullet" => LoanAmortization::Bullet,
                "linear" | "linear_principal" => LoanAmortization::LinearPrincipal,
                _ => LoanAmortization::LevelPay,
            }
        } else {
            LoanAmortization::LevelPay
        };
        let origination_fee_rate = if table.column_index("origination_fee_rate").is_some() {
            table.cell_f64(i, "origination_fee_rate")?
        } else {
            0.005
        };
        let commitment_fee_rate = if table.column_index("commitment_fee_rate").is_some() {
            table.cell_f64(i, "commitment_fee_rate")?
        } else {
            0.0025
        };
        let transaction_cost = if table.column_index("transaction_cost").is_some() {
            table.cell_f64(i, "transaction_cost")?
        } else {
            0.0
        };
        let operating_cost_rate = if table.column_index("operating_cost_rate").is_some() {
            table.cell_f64(i, "operating_cost_rate")?
        } else {
            0.0035
        };
        let fixed_operating_cost = if table.column_index("fixed_operating_cost").is_some() {
            table.cell_f64(i, "fixed_operating_cost")?
        } else {
            0.0
        };
        let pd = table.cell_f64(i, "pd")?;
        let lgd = table.cell_f64(i, "lgd")?;
        let exposure_class = if table.column_index("exposure_class").is_some() {
            match table
                .cell(i, "exposure_class")?
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "residential_mortgage" | "mortgage" => ExposureClass::ResidentialMortgage,
                "qualifying_revolving" | "revolving" => ExposureClass::QualifyingRevolving,
                "other_retail" | "retail" => ExposureClass::OtherRetail,
                "sme" | "sme_corporate" => ExposureClass::SmeCorporate {
                    annual_sales_millions: 25.0,
                },
                _ => ExposureClass::Corporate,
            }
        } else {
            ExposureClass::Corporate
        };
        let capital_return_rate = if table.column_index("capital_return_rate").is_some() {
            table.cell_f64(i, "capital_return_rate")?
        } else {
            0.045
        };
        let tax_rate = if table.column_index("tax_rate").is_some() {
            table.cell_f64(i, "tax_rate")?
        } else {
            0.21
        };
        let hurdle_rate = if table.column_index("hurdle_rate").is_some() {
            table.cell_f64(i, "hurdle_rate")?
        } else {
            0.15
        };
        let confidence_level = if table.column_index("confidence_level").is_some() {
            table.cell_f64(i, "confidence_level")?
        } else {
            0.999
        };

        let spec = LoanExposureSpec {
            drawn_principal,
            undrawn_commitment,
            ccf,
            coupon_rate,
            maturity_years,
            amortization,
            origination_fee_rate,
            commitment_fee_rate,
            transaction_cost,
            funding_rate,
            operating_cost_rate,
            fixed_operating_cost,
            pd,
            lgd,
            asset_correlation_override: None,
            exposure_class,
            capital_return_rate,
            tax_rate,
            hurdle_rate,
            confidence_level,
        };
        spec.validate()?;
        out.push((id, spec));
    }
    if out.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "input",
            "loan portfolio CSV contains zero rows",
        ));
    }
    Ok(out)
}

struct SecuritizationCalibration {
    row_count: usize,
    latest_date: String,
    private_rmbs_millions: f64,
    private_total_mortgages_millions: f64,
    abs_liabilities_millions: f64,
    private_rmbs_share: f64,
    quarterly_vol_annualized: f64,
}

fn calibrate_from_securitization_table(table: &CsvTable) -> Result<SecuritizationCalibration> {
    if table.rows.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "input",
            "securitization CSV is empty",
        ));
    }
    let mut latest_date = String::new();
    let mut rmbs_series: Vec<(&str, f64)> = Vec::new();
    let mut latest_by_series: HashMap<&str, (&str, f64)> = HashMap::new();

    for i in 0..table.rows.len() {
        let sid = table.cell(i, "series_id")?.trim();
        let dt = table.cell(i, "date")?.trim();
        let val = table.cell_f64(i, "value")?;
        if dt > latest_date.as_str() {
            latest_date = dt.to_string();
        }
        let entry = latest_by_series.entry(sid).or_insert((dt, val));
        if dt >= entry.0 {
            *entry = (dt, val);
        }
        if sid == "BOGZ1FL673065105Q" && val > 0.0 {
            rmbs_series.push((dt, val));
        }
    }
    rmbs_series.sort_by_key(|&(d, _)| d);
    let mut vol_stats = WelfordStats::new();
    for win in rmbs_series.windows(2) {
        if win[0].1 > 0.0 && win[1].1 > 0.0 {
            vol_stats.push((win[1].1 / win[0].1).ln());
        }
    }
    let quarterly_vol_annualized = if vol_stats.count() >= 2 {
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
    let share = if private_total > 0.0 {
        (private_rmbs / private_total).clamp(0.0, 1.0)
    } else {
        0.50
    };

    Ok(SecuritizationCalibration {
        row_count: table.rows.len(),
        latest_date,
        private_rmbs_millions: private_rmbs,
        private_total_mortgages_millions: private_total,
        abs_liabilities_millions: abs_liab,
        private_rmbs_share: share,
        quarterly_vol_annualized,
    })
}

fn default_market_config(
    deal: &DealSpec,
    curve: ZeroCurve,
    num_paths: usize,
    seed: u64,
    num_threads: Option<usize>,
    prepay_shock_vol: f64,
) -> StochasticMarketConfig {
    StochasticMarketConfig {
        num_paths,
        horizon_months: deal.collateral.total_horizon_months(),
        seed,
        antithetic: true,
        num_threads,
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

fn default_raroc_mc_config(
    r0: f64,
    num_paths: usize,
    seed: u64,
    num_threads: Option<usize>,
) -> StochasticRarocConfig {
    StochasticRarocConfig {
        num_paths,
        seed,
        antithetic: true,
        num_threads,
        short_rate: ShortRateModel::Vasicek {
            r0,
            kappa: 0.20,
            theta: r0,
            sigma: 0.012,
        },
        corr_rate_credit: -0.20,
        credit_ar1_phi: 0.80,
        use_frye_jacobs_lgd: true,
        ec_method: EconomicCapitalMethod::MonteCarloVar { confidence: 0.999 },
    }
}

fn build_oc_ic_stress_deal() -> DealSpec {
    DealSpec {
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
                trigger_ratio: 1.255,
                defaulted_collateral_haircut: 1.0,
            },
            CoverageTestSpec {
                name: "Senior IC".to_string(),
                test_type: CoverageTestType::InterestCoverage,
                tested_tranche_index: 0,
                trigger_ratio: 3.00,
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
    }
}

fn serialize_tranche_analytics(
    deal: &DealSpec,
    wf: &WaterfallResult,
    curve: &ZeroCurve,
    index_rates: &[f64],
    candidate_calls: Option<&[u32]>,
    threads: usize,
) -> Result<Vec<JsonValue>> {
    let analytics = analyze_all_tranches_parallel(
        deal,
        wf,
        Some(curve),
        Some(index_rates),
        candidate_calls,
        Some(threads),
        RootSolverConfig::default(),
    )?;
    let mut arr = Vec::with_capacity(analytics.len());
    for (j, a) in analytics.into_iter().enumerate() {
        arr.push(JsonValue::Object(vec![
            ("name".to_string(), JsonValue::Str(a.tranche_name)),
            (
                "initial_balance".to_string(),
                JsonValue::Float(deal.tranches[j].initial_balance),
            ),
            ("wal_years".to_string(), JsonValue::Float(a.wal_years)),
            (
                "irr_periodic".to_string(),
                JsonValue::Float(a.irr.periodic_rate),
            ),
            (
                "irr_nominal_annual".to_string(),
                JsonValue::Float(a.irr.nominal_annual_rate),
            ),
            (
                "irr_bey".to_string(),
                JsonValue::Float(a.irr.bond_equivalent_yield),
            ),
            (
                "irr_ear".to_string(),
                JsonValue::Float(a.irr.effective_annual_rate),
            ),
            (
                "irr_npv_residual".to_string(),
                JsonValue::Float(a.irr.npv_residual),
            ),
            (
                "macaulay_duration".to_string(),
                JsonValue::Float(a.duration_convexity.macaulay_duration),
            ),
            (
                "modified_duration".to_string(),
                JsonValue::Float(a.duration_convexity.modified_duration),
            ),
            (
                "analytic_convexity".to_string(),
                JsonValue::Float(a.duration_convexity.analytic_convexity),
            ),
            (
                "dv01".to_string(),
                JsonValue::Float(a.duration_convexity.dv01),
            ),
            (
                "z_spread_bps".to_string(),
                a.z_spread_bps.map_or(JsonValue::Null, JsonValue::Float),
            ),
            (
                "ytw_bey".to_string(),
                a.ytw
                    .as_ref()
                    .map_or(JsonValue::Null, |y| JsonValue::Float(y.ytw_bey)),
            ),
            (
                "ytw_ear".to_string(),
                a.ytw
                    .as_ref()
                    .map_or(JsonValue::Null, |y| JsonValue::Float(y.ytw_ear)),
            ),
            (
                "ytw_worst_month".to_string(),
                a.ytw.as_ref().map_or(JsonValue::Null, |y| {
                    JsonValue::Int(i64::from(y.worst_month))
                }),
            ),
            (
                "total_interest".to_string(),
                JsonValue::Float(a.total_interest),
            ),
            (
                "total_principal".to_string(),
                JsonValue::Float(a.total_principal),
            ),
            (
                "principal_loss".to_string(),
                JsonValue::Float(a.principal_loss),
            ),
            (
                "loss_severity".to_string(),
                JsonValue::Float(a.loss_severity),
            ),
        ]));
    }
    Ok(arr)
}

fn serialize_mc_result(mc: &MonteCarloWaterfallResult) -> JsonValue {
    let tranches_json: Vec<JsonValue> = mc
        .tranches
        .iter()
        .map(|t| {
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::Str(t.tranche_name.clone())),
                (
                    "pv_mean".to_string(),
                    JsonValue::Float(t.present_value.mean),
                ),
                (
                    "pv_std_dev".to_string(),
                    JsonValue::Float(t.present_value.std_dev),
                ),
                (
                    "pv_std_error".to_string(),
                    JsonValue::Float(t.present_value.std_error),
                ),
                ("pv_p05".to_string(), JsonValue::Float(t.present_value.p05)),
                ("pv_p50".to_string(), JsonValue::Float(t.present_value.p50)),
                ("pv_p95".to_string(), JsonValue::Float(t.present_value.p95)),
                (
                    "wal_mean_years".to_string(),
                    JsonValue::Float(t.wal_years.mean),
                ),
                (
                    "wal_std_error".to_string(),
                    JsonValue::Float(t.wal_years.std_error),
                ),
                (
                    "loss_mean".to_string(),
                    JsonValue::Float(t.principal_loss.mean),
                ),
                (
                    "loss_var_999".to_string(),
                    JsonValue::Float(t.principal_loss.var_999),
                ),
                (
                    "loss_es_999".to_string(),
                    JsonValue::Float(t.principal_loss.es_999),
                ),
                (
                    "loss_probability".to_string(),
                    JsonValue::Float(t.loss_probability),
                ),
                (
                    "oas_bps".to_string(),
                    t.oas
                        .map_or(JsonValue::Null, |o| JsonValue::Float(o.oas_bps)),
                ),
                (
                    "oas_price_residual".to_string(),
                    t.oas
                        .map_or(JsonValue::Null, |o| JsonValue::Float(o.price_residual)),
                ),
            ])
        })
        .collect();

    let breach_probs: Vec<JsonValue> = mc
        .trigger_breach_probabilities
        .iter()
        .map(|&p| JsonValue::Float(p))
        .collect();

    JsonValue::Object(vec![
        ("num_paths".to_string(), JsonValue::Int(mc.num_paths as i64)),
        ("seed".to_string(), JsonValue::Int(mc.seed as i64)),
        (
            "trigger_breach_probabilities".to_string(),
            JsonValue::Array(breach_probs),
        ),
        ("tranches".to_string(), JsonValue::Array(tranches_json)),
    ])
}

fn serialize_hurdle_result(h: &HurdlePricingResult) -> JsonValue {
    let b = h.raroc_breakdown;
    JsonValue::Object(vec![
        (
            "breakeven_coupon".to_string(),
            JsonValue::Float(h.breakeven_coupon),
        ),
        (
            "credit_spread_over_ftp_bps".to_string(),
            JsonValue::Float(h.credit_spread_over_ftp_bps),
        ),
        (
            "achieved_raroc_after_tax".to_string(),
            JsonValue::Float(h.achieved_raroc_after_tax),
        ),
        ("eva_residual".to_string(), JsonValue::Float(h.eva_residual)),
        (
            "eir_at_hurdle".to_string(),
            h.eir_at_hurdle.map_or(JsonValue::Null, JsonValue::Float),
        ),
        (
            "iterations".to_string(),
            JsonValue::Int(h.iterations as i64),
        ),
        ("ead".to_string(), JsonValue::Float(b.ead)),
        (
            "asset_correlation".to_string(),
            JsonValue::Float(b.asset_correlation),
        ),
        (
            "maturity_adjustment".to_string(),
            JsonValue::Float(b.maturity_adjustment),
        ),
        (
            "expected_loss".to_string(),
            JsonValue::Float(b.expected_loss),
        ),
        (
            "economic_capital".to_string(),
            JsonValue::Float(b.economic_capital),
        ),
        (
            "raroc_pre_tax".to_string(),
            JsonValue::Float(b.raroc_pre_tax),
        ),
        (
            "raroc_after_tax".to_string(),
            JsonValue::Float(b.raroc_after_tax),
        ),
        (
            "var_loss".to_string(),
            b.var_loss.map_or(JsonValue::Null, JsonValue::Float),
        ),
        (
            "es_loss".to_string(),
            b.es_loss.map_or(JsonValue::Null, JsonValue::Float),
        ),
        (
            "mc_std_error".to_string(),
            b.mc_std_error.map_or(JsonValue::Null, JsonValue::Float),
        ),
    ])
}

struct FullEstimationOutput {
    schema: InputSchema,
    estimates: JsonValue,
}

fn execute_estimation_pipeline(
    input_path: &Path,
    ust_override: Option<&Path>,
    threads: usize,
    num_paths: usize,
    seed: u64,
) -> Result<FullEstimationOutput> {
    let table = read_csv_file(input_path)?;
    let schema = detect_input_schema(&table)?;
    let solver_cfg = RootSolverConfig::default();

    match schema {
        InputSchema::UstYieldCurve => {
            let pts = load_ust_yield_curve_csv(input_path, None)?;
            let curve = zero_curve_from_ust_points(&pts, InterpolationMethod::LogLinearDiscount)?;
            let short_rate = curve.zero_rate(0.25)?;
            let funding_3y = curve.zero_rate(3.0)?;
            let cap_ret_1y = curve.zero_rate(1.0)?;

            let deal = canonical_clo_500m_benchmark_deal();
            let rates = vec![short_rate; deal.collateral.total_horizon_months() as usize];
            let wf = run_waterfall(&deal, Some(&rates), None)?;
            let det_tranches =
                serialize_tranche_analytics(&deal, &wf, &curve, &rates, None, threads)?;

            let target_prices: Vec<f64> = deal
                .tranches
                .iter()
                .map(|t| t.issue_price * t.initial_balance)
                .collect();
            let market =
                default_market_config(&deal, curve.clone(), num_paths, seed, Some(threads), 0.10);
            let mc = run_monte_carlo_waterfall(&deal, &market, Some(&target_prices), solver_cfg)?;

            let loan_spec = canonical_corporate_loan_spec(funding_3y, cap_ret_1y);
            let raroc_analytic = solve_raroc_hurdle_coupon_analytic(&loan_spec)?;
            let raroc_mc_cfg = default_raroc_mc_config(short_rate, num_paths, seed, Some(threads));
            let raroc_mc =
                solve_raroc_hurdle_coupon_monte_carlo(&loan_spec, &raroc_mc_cfg, solver_cfg)?;

            let curve_date = pts.first().map_or("", |p| p.date.as_str()).to_string();
            let estimates = JsonValue::Object(vec![
                ("anchor_date".to_string(), JsonValue::Str(curve_date)),
                (
                    "ust_tenor_count".to_string(),
                    JsonValue::Int(pts.len() as i64),
                ),
                ("zero_rate_3m".to_string(), JsonValue::Float(short_rate)),
                ("zero_rate_3y".to_string(), JsonValue::Float(funding_3y)),
                (
                    "zero_rate_10y".to_string(),
                    JsonValue::Float(curve.zero_rate(10.0)?),
                ),
                (
                    "deterministic_waterfall".to_string(),
                    JsonValue::Object(vec![
                        (
                            "periods_executed".to_string(),
                            JsonValue::Int(wf.collateral.periods.len() as i64),
                        ),
                        (
                            "call_executed_month".to_string(),
                            wf.call_executed_month
                                .map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))),
                        ),
                        (
                            "max_period_imbalance".to_string(),
                            JsonValue::Float(wf.max_period_imbalance),
                        ),
                        (
                            "collateral_balance_conservation_error".to_string(),
                            JsonValue::Float(wf.collateral.balance_conservation_error),
                        ),
                        ("tranches".to_string(), JsonValue::Array(det_tranches)),
                    ]),
                ),
                (
                    "monte_carlo_waterfall".to_string(),
                    serialize_mc_result(&mc),
                ),
                (
                    "raroc_analytic".to_string(),
                    serialize_hurdle_result(&raroc_analytic),
                ),
                (
                    "raroc_monte_carlo".to_string(),
                    serialize_hurdle_result(&raroc_mc),
                ),
            ]);
            Ok(FullEstimationOutput { schema, estimates })
        }

        InputSchema::SecuritizationZ1 => {
            let cal = calibrate_from_securitization_table(&table)?;
            let curve = match ust_override {
                Some(p) => {
                    let pts = load_ust_yield_curve_csv(p, None)?;
                    zero_curve_from_ust_points(&pts, InterpolationMethod::LogLinearDiscount)?
                }
                None => canonical_ust_zero_curve()?,
            };
            let short_rate = curve.zero_rate(0.25)?;
            let funding_3y = curve.zero_rate(3.0)?;
            let cap_ret_1y = curve.zero_rate(1.0)?;

            let deal = canonical_clo_500m_benchmark_deal();
            let rates = vec![short_rate; deal.collateral.total_horizon_months() as usize];
            let wf = run_waterfall(&deal, Some(&rates), None)?;
            let det_tranches =
                serialize_tranche_analytics(&deal, &wf, &curve, &rates, None, threads)?;

            let target_prices: Vec<f64> = deal
                .tranches
                .iter()
                .map(|t| t.issue_price * t.initial_balance)
                .collect();
            let prepay_vol = cal.quarterly_vol_annualized.clamp(0.05, 0.25);
            let market = default_market_config(
                &deal,
                curve.clone(),
                num_paths,
                seed,
                Some(threads),
                prepay_vol,
            );
            let mc = run_monte_carlo_waterfall(&deal, &market, Some(&target_prices), solver_cfg)?;

            let loan_spec = canonical_corporate_loan_spec(funding_3y, cap_ret_1y);
            let raroc_analytic = solve_raroc_hurdle_coupon_analytic(&loan_spec)?;
            let raroc_mc_cfg = default_raroc_mc_config(short_rate, num_paths, seed, Some(threads));
            let raroc_mc =
                solve_raroc_hurdle_coupon_monte_carlo(&loan_spec, &raroc_mc_cfg, solver_cfg)?;

            let estimates = JsonValue::Object(vec![
                (
                    "empirical_securitization".to_string(),
                    JsonValue::Object(vec![
                        (
                            "row_count".to_string(),
                            JsonValue::Int(cal.row_count as i64),
                        ),
                        ("latest_date".to_string(), JsonValue::Str(cal.latest_date)),
                        (
                            "private_rmbs_millions".to_string(),
                            JsonValue::Float(cal.private_rmbs_millions),
                        ),
                        (
                            "private_total_mortgages_millions".to_string(),
                            JsonValue::Float(cal.private_total_mortgages_millions),
                        ),
                        (
                            "abs_liabilities_millions".to_string(),
                            JsonValue::Float(cal.abs_liabilities_millions),
                        ),
                        (
                            "private_rmbs_share".to_string(),
                            JsonValue::Float(cal.private_rmbs_share),
                        ),
                        (
                            "calibrated_prepay_shock_vol".to_string(),
                            JsonValue::Float(prepay_vol),
                        ),
                    ]),
                ),
                (
                    "deterministic_waterfall".to_string(),
                    JsonValue::Object(vec![
                        (
                            "periods_executed".to_string(),
                            JsonValue::Int(wf.collateral.periods.len() as i64),
                        ),
                        (
                            "call_executed_month".to_string(),
                            wf.call_executed_month
                                .map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))),
                        ),
                        (
                            "max_period_imbalance".to_string(),
                            JsonValue::Float(wf.max_period_imbalance),
                        ),
                        (
                            "collateral_balance_conservation_error".to_string(),
                            JsonValue::Float(wf.collateral.balance_conservation_error),
                        ),
                        ("tranches".to_string(), JsonValue::Array(det_tranches)),
                    ]),
                ),
                (
                    "monte_carlo_waterfall".to_string(),
                    serialize_mc_result(&mc),
                ),
                (
                    "raroc_analytic".to_string(),
                    serialize_hurdle_result(&raroc_analytic),
                ),
                (
                    "raroc_monte_carlo".to_string(),
                    serialize_hurdle_result(&raroc_mc),
                ),
            ]);
            Ok(FullEstimationOutput { schema, estimates })
        }

        InputSchema::FdicCallReports => {
            let bank_rows = load_fdic_call_reports_csv(input_path, None)?;
            let mut specs = Vec::with_capacity(bank_rows.len());
            for r in &bank_rows {
                if r.total_loans_net <= 1_000.0 || r.total_deposits <= 1_000.0 {
                    continue;
                }
                let pd = ((r.nonaccrual_loans + r.loans_90plus_past_due) / r.total_loans_net)
                    .clamp(0.0005, 0.25);
                let funding = (r.interest_expense / r.total_deposits).clamp(0.0025, 0.12);
                specs.push(LoanExposureSpec {
                    drawn_principal: r.total_loans_net * 1_000.0,
                    undrawn_commitment: 0.0,
                    ccf: 0.50,
                    coupon_rate: funding + 0.03,
                    maturity_years: 3.0,
                    amortization: LoanAmortization::Bullet,
                    origination_fee_rate: 0.004,
                    commitment_fee_rate: 0.0,
                    transaction_cost: 0.0,
                    funding_rate: funding,
                    operating_cost_rate: 0.0035,
                    fixed_operating_cost: 0.0,
                    pd,
                    lgd: 0.45,
                    asset_correlation_override: None,
                    exposure_class: ExposureClass::Corporate,
                    capital_return_rate: 0.045,
                    tax_rate: 0.21,
                    hurdle_rate: 0.15,
                    confidence_level: 0.999,
                });
            }
            if specs.is_empty() {
                return Err(LoanpriceError::invalid_input(
                    "input",
                    "no valid bank rows found in FDIC Call Reports CSV",
                ));
            }
            let batch = solve_raroc_batch_analytic_parallel(&specs, Some(threads))?;
            let mut coupons: Vec<f64> = Vec::with_capacity(batch.len());
            let mut spreads: Vec<f64> = Vec::with_capacity(batch.len());
            let mut coupon_stats = WelfordStats::new();
            let mut spread_stats = WelfordStats::new();
            let mut total_ec = 0.0_f64;
            let mut max_eva_res = 0.0_f64;
            for h in &batch {
                coupons.push(h.breakeven_coupon);
                spreads.push(h.credit_spread_over_ftp_bps);
                coupon_stats.push(h.breakeven_coupon);
                spread_stats.push(h.credit_spread_over_ftp_bps);
                total_ec += h.raroc_breakdown.economic_capital;
                max_eva_res = max_eva_res.max(h.eva_residual.abs());
            }
            let median_coupon = empirical_quantile(&mut coupons, 0.50)?;
            let median_spread_bps = empirical_quantile(&mut spreads, 0.50)?;
            let p95_spread_bps = empirical_quantile(&mut spreads, 0.95)?;

            // Representative median-PD bank stochastic RAROC
            let mut pd_order: Vec<usize> = (0..specs.len()).collect();
            pd_order.sort_by(|&a, &b| specs[a].pd.total_cmp(&specs[b].pd));
            let rep_spec = &specs[pd_order[pd_order.len() / 2]];
            let mc_cfg =
                default_raroc_mc_config(rep_spec.funding_rate, num_paths, seed, Some(threads));
            let rep_mc = solve_raroc_hurdle_coupon_monte_carlo(rep_spec, &mc_cfg, solver_cfg)?;

            let estimates = JsonValue::Object(vec![
                (
                    "banks_priced".to_string(),
                    JsonValue::Int(batch.len() as i64),
                ),
                (
                    "mean_breakeven_coupon".to_string(),
                    JsonValue::Float(coupon_stats.mean()),
                ),
                (
                    "median_breakeven_coupon".to_string(),
                    JsonValue::Float(median_coupon),
                ),
                (
                    "mean_credit_spread_bps".to_string(),
                    JsonValue::Float(spread_stats.mean()),
                ),
                (
                    "median_credit_spread_bps".to_string(),
                    JsonValue::Float(median_spread_bps),
                ),
                (
                    "p95_credit_spread_bps".to_string(),
                    JsonValue::Float(p95_spread_bps),
                ),
                (
                    "aggregate_economic_capital".to_string(),
                    JsonValue::Float(total_ec),
                ),
                (
                    "max_eva_residual".to_string(),
                    JsonValue::Float(max_eva_res),
                ),
                (
                    "representative_bank_mc_raroc".to_string(),
                    serialize_hurdle_result(&rep_mc),
                ),
            ]);
            Ok(FullEstimationOutput { schema, estimates })
        }

        InputSchema::LoanPortfolio => {
            let loans = parse_loan_portfolio_csv(&table)?;
            let specs: Vec<LoanExposureSpec> = loans.iter().map(|(_, s)| s.clone()).collect();
            let batch = solve_raroc_batch_analytic_parallel(&specs, Some(threads))?;

            let mut loan_entries = Vec::with_capacity(batch.len());
            let mut spread_stats = WelfordStats::new();
            let mut total_ec = 0.0_f64;
            for ((id, _), h) in loans.iter().zip(batch.iter()) {
                spread_stats.push(h.credit_spread_over_ftp_bps);
                total_ec += h.raroc_breakdown.economic_capital;
                loan_entries.push(JsonValue::Object(vec![
                    ("loan_id".to_string(), JsonValue::Str(id.clone())),
                    (
                        "breakeven_coupon".to_string(),
                        JsonValue::Float(h.breakeven_coupon),
                    ),
                    (
                        "credit_spread_over_ftp_bps".to_string(),
                        JsonValue::Float(h.credit_spread_over_ftp_bps),
                    ),
                    (
                        "economic_capital".to_string(),
                        JsonValue::Float(h.raroc_breakdown.economic_capital),
                    ),
                    (
                        "expected_loss".to_string(),
                        JsonValue::Float(h.raroc_breakdown.expected_loss),
                    ),
                    ("eva_residual".to_string(), JsonValue::Float(h.eva_residual)),
                ]));
            }

            let rep_mc = if num_paths > 0 {
                let first = &specs[0];
                let mc_cfg =
                    default_raroc_mc_config(first.funding_rate, num_paths, seed, Some(threads));
                Some(solve_raroc_hurdle_coupon_monte_carlo(
                    first, &mc_cfg, solver_cfg,
                )?)
            } else {
                None
            };

            let estimates = JsonValue::Object(vec![
                (
                    "loans_priced".to_string(),
                    JsonValue::Int(batch.len() as i64),
                ),
                (
                    "mean_credit_spread_bps".to_string(),
                    JsonValue::Float(spread_stats.mean()),
                ),
                (
                    "aggregate_economic_capital".to_string(),
                    JsonValue::Float(total_ec),
                ),
                (
                    "first_loan_mc_raroc".to_string(),
                    rep_mc
                        .as_ref()
                        .map_or(JsonValue::Null, serialize_hurdle_result),
                ),
                ("loans".to_string(), JsonValue::Array(loan_entries)),
            ]);
            Ok(FullEstimationOutput { schema, estimates })
        }

        InputSchema::KeyValueParams => {
            let map = parse_key_value_map(&table)?;
            let (deal, loan_spec, index_rate) = build_deal_and_loan_from_kv(&map)?;
            let curve = match ust_override {
                Some(p) => {
                    let pts = load_ust_yield_curve_csv(p, None)?;
                    zero_curve_from_ust_points(&pts, InterpolationMethod::LogLinearDiscount)?
                }
                None => ZeroCurve::flat(index_rate)?,
            };
            let rates = vec![index_rate; deal.collateral.total_horizon_months() as usize];
            let wf = run_waterfall(&deal, Some(&rates), None)?;
            let det_tranches =
                serialize_tranche_analytics(&deal, &wf, &curve, &rates, None, threads)?;
            let target_prices: Vec<f64> = deal
                .tranches
                .iter()
                .map(|t| t.issue_price * t.initial_balance)
                .collect();
            let market =
                default_market_config(&deal, curve.clone(), num_paths, seed, Some(threads), 0.10);
            let mc = run_monte_carlo_waterfall(&deal, &market, Some(&target_prices), solver_cfg)?;
            let raroc_analytic = solve_raroc_hurdle_coupon_analytic(&loan_spec)?;
            let raroc_mc_cfg = default_raroc_mc_config(index_rate, num_paths, seed, Some(threads));
            let raroc_mc =
                solve_raroc_hurdle_coupon_monte_carlo(&loan_spec, &raroc_mc_cfg, solver_cfg)?;

            let estimates = JsonValue::Object(vec![
                (
                    "deterministic_waterfall".to_string(),
                    JsonValue::Object(vec![
                        (
                            "periods_executed".to_string(),
                            JsonValue::Int(wf.collateral.periods.len() as i64),
                        ),
                        (
                            "call_executed_month".to_string(),
                            wf.call_executed_month
                                .map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))),
                        ),
                        (
                            "max_period_imbalance".to_string(),
                            JsonValue::Float(wf.max_period_imbalance),
                        ),
                        ("tranches".to_string(), JsonValue::Array(det_tranches)),
                    ]),
                ),
                (
                    "monte_carlo_waterfall".to_string(),
                    serialize_mc_result(&mc),
                ),
                (
                    "raroc_analytic".to_string(),
                    serialize_hurdle_result(&raroc_analytic),
                ),
                (
                    "raroc_monte_carlo".to_string(),
                    serialize_hurdle_result(&raroc_mc),
                ),
            ]);
            Ok(FullEstimationOutput { schema, estimates })
        }
    }
}

fn run_estimate_cmd(args: &[String]) -> Result<String> {
    let input_str = require_flag(args, "--input")?;
    let threads = effective_threads(parse_opt_usize(args, "--threads")?)?;
    let num_paths = parse_flag_usize(args, "--paths", 10_000)?;
    let seed = parse_flag_u64(args, "--seed", 42)?;
    let ust_override = find_flag(args, "--ust-csv")?.map(Path::new);

    let t0 = Instant::now();
    let out =
        execute_estimation_pipeline(Path::new(input_str), ust_override, threads, num_paths, seed)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::Str("estimate".to_string()),
        ),
        (
            "input_path".to_string(),
            JsonValue::Str(input_str.to_string()),
        ),
        (
            "input_schema".to_string(),
            JsonValue::Str(out.schema.as_str().to_string()),
        ),
        ("threads".to_string(), JsonValue::Int(threads as i64)),
        ("num_paths".to_string(), JsonValue::Int(num_paths as i64)),
        ("seed".to_string(), JsonValue::Int(seed as i64)),
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("estimates".to_string(), out.estimates),
    ]);
    let json = payload.to_json_pretty()?;
    write_optional_output(args, &json)?;
    Ok(json)
}

fn run_parity_cmd(args: &[String]) -> Result<String> {
    let input_str = require_flag(args, "--input")?;
    let threads = effective_threads(parse_opt_usize(args, "--threads")?)?;
    let mc_paths = parse_flag_usize(args, "--paths", 1_000)?;
    let seed = parse_flag_u64(args, "--seed", 42)?;
    let solver_cfg = RootSolverConfig::default();

    let t0 = Instant::now();
    let input_path = Path::new(input_str);
    let table = read_csv_file(input_path)?;
    let schema = detect_input_schema(&table)?;

    // Resolve deal, loan spec, curve, and index rate cleanly from input schema.
    let (deal, loan_spec, curve, index_rate, quotes_used) = match schema {
        InputSchema::KeyValueParams => {
            let map = parse_key_value_map(&table)?;
            let (d, l, r) = build_deal_and_loan_from_kv(&map)?;
            let c = ZeroCurve::flat(r)?;
            (d, l, c, r, canonical_ust_quotes())
        }
        InputSchema::UstYieldCurve => {
            let pts = load_ust_yield_curve_csv(input_path, None)?;
            let c = zero_curve_from_ust_points(&pts, InterpolationMethod::LogLinearDiscount)?;
            let quotes: Vec<ParYieldQuote> = pts
                .iter()
                .map(|p| ParYieldQuote {
                    maturity_years: p.maturity_years,
                    par_yield: p.par_yield,
                    frequency: 2,
                })
                .collect();
            let r = c.zero_rate(0.25)?;
            let l = canonical_corporate_loan_spec(c.zero_rate(3.0)?, c.zero_rate(1.0)?);
            (canonical_clo_500m_benchmark_deal(), l, c, r, quotes)
        }
        InputSchema::SecuritizationZ1
        | InputSchema::FdicCallReports
        | InputSchema::LoanPortfolio => {
            let quotes = canonical_ust_quotes();
            let c = bootstrap_par_curve(&quotes, InterpolationMethod::LogLinearDiscount)?;
            let r = 0.045;
            let l = canonical_corporate_loan_spec(0.047, 0.045);
            (canonical_clo_500m_benchmark_deal(), l, c, r, quotes)
        }
    };

    // 1. Curve bootstrap par-repricing parity
    let mut max_par_err = 0.0_f64;
    let mut curve_points_json = Vec::with_capacity(curve.times.len());
    for i in 0..curve.times.len() {
        curve_points_json.push(JsonValue::Object(vec![
            (
                "maturity_years".to_string(),
                JsonValue::Float(curve.times[i]),
            ),
            (
                "zero_rate".to_string(),
                JsonValue::Float(curve.zero_rates[i]),
            ),
            (
                "discount_factor".to_string(),
                JsonValue::Float(curve.discount_factors[i]),
            ),
        ]));
    }
    if schema != InputSchema::KeyValueParams {
        for q in &quotes_used {
            if q.maturity_years > 0.5 {
                let n_c = (q.maturity_years * 2.0).round() as usize;
                let c_half = q.par_yield / 2.0;
                let mut pv = 0.0;
                for k in 1..=n_c {
                    let t = (k as f64) * 0.5;
                    let cf = if k == n_c { 1.0 + c_half } else { c_half };
                    pv += cf * curve.discount_factor(t)?;
                }
                max_par_err = max_par_err.max((pv - 1.0).abs());
            }
        }
    }

    // 2. Deterministic $500M 5-tranche CLO/RMBS waterfall + all tranche analytics (incl. YTW)
    let rates = vec![index_rate; deal.collateral.total_horizon_months() as usize];
    let wf = run_waterfall(&deal, Some(&rates), None)?;
    let call_candidates = [24_u32, 36, 48, 60];
    let det_tranches =
        serialize_tranche_analytics(&deal, &wf, &curve, &rates, Some(&call_candidates), threads)?;

    let snapshot_periods = [1_u32, 12, 30, 60, 120, wf.collateral.periods.len() as u32];
    let mut coll_snapshots = Vec::new();
    let mut seen_p = Vec::new();
    for &sp in &snapshot_periods {
        if sp >= 1 && (sp as usize) <= wf.collateral.periods.len() && !seen_p.contains(&sp) {
            seen_p.push(sp);
            let cp = &wf.collateral.periods[(sp - 1) as usize];
            coll_snapshots.push(JsonValue::Object(vec![
                ("period".to_string(), JsonValue::Int(i64::from(cp.period))),
                (
                    "beginning_balance".to_string(),
                    JsonValue::Float(cp.beginning_balance),
                ),
                ("smm".to_string(), JsonValue::Float(cp.smm)),
                ("mdr".to_string(), JsonValue::Float(cp.mdr)),
                (
                    "default_amount".to_string(),
                    JsonValue::Float(cp.default_amount),
                ),
                (
                    "gross_interest".to_string(),
                    JsonValue::Float(cp.gross_interest),
                ),
                (
                    "scheduled_principal".to_string(),
                    JsonValue::Float(cp.scheduled_principal),
                ),
                (
                    "prepayment_principal".to_string(),
                    JsonValue::Float(cp.prepayment_principal),
                ),
                (
                    "recovery_inflow".to_string(),
                    JsonValue::Float(cp.recovery_inflow),
                ),
                (
                    "realized_loss".to_string(),
                    JsonValue::Float(cp.realized_loss),
                ),
                (
                    "ending_balance".to_string(),
                    JsonValue::Float(cp.ending_balance),
                ),
            ]));
        }
    }

    let first_breaches: Vec<JsonValue> = wf
        .first_breach_period
        .iter()
        .map(|opt| opt.map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))))
        .collect();
    let breach_counts: Vec<JsonValue> = wf
        .breach_counts
        .iter()
        .map(|&c| JsonValue::Int(i64::from(c)))
        .collect();

    // 3. Exact OC/IC diversion trigger & YTW stress parity
    let stress_deal = build_oc_ic_stress_deal();
    let stress_wf = run_waterfall(&stress_deal, None, None)?;
    let oc_p1 = stress_wf
        .trigger_history
        .iter()
        .find(|t| t.period == 1 && t.test_index == 0)
        .ok_or_else(|| LoanpriceError::NumericalInstability {
            context: "parity_oc_ic",
            message: "expected period 1 OC test state missing".to_string(),
        })?;
    let post_cure_oc = oc_p1.numerator / (oc_p1.denominator - oc_p1.diverted_interest);
    let stress_ytw = compute_yield_to_worst(
        &stress_deal,
        0,
        80_000_000.0 * 1.04,
        None,
        &[12, 24, 36],
        solver_cfg,
    )?;

    // 4. Basel II/III IRB ASRF & RAROC analytic parity
    let cap = basel_irb_capital(&loan_spec)?;
    let raroc_eval = evaluate_raroc_analytic(&loan_spec)?;
    let raroc_hurdle = solve_raroc_hurdle_coupon_analytic(&loan_spec)?;

    // 5. Seeded deterministic Monte Carlo parity (CLO/RMBS + OAS and RAROC)
    let target_prices: Vec<f64> = deal
        .tranches
        .iter()
        .map(|t| t.issue_price * t.initial_balance)
        .collect();
    let market = default_market_config(&deal, curve.clone(), mc_paths, seed, Some(threads), 0.10);
    let mc_wf = run_monte_carlo_waterfall(&deal, &market, Some(&target_prices), solver_cfg)?;
    let raroc_mc_cfg = default_raroc_mc_config(index_rate, mc_paths, seed, Some(threads));
    let raroc_mc = solve_raroc_hurdle_coupon_monte_carlo(&loan_spec, &raroc_mc_cfg, solver_cfg)?;

    // Optional portfolio parity slice when input is a LoanPortfolio CSV
    let portfolio_parity = if schema == InputSchema::LoanPortfolio {
        let loans = parse_loan_portfolio_csv(&table)?;
        let specs: Vec<LoanExposureSpec> = loans.iter().map(|(_, s)| s.clone()).collect();
        let solved = solve_raroc_batch_analytic_parallel(&specs, Some(threads))?;
        let arr: Vec<JsonValue> = loans
            .iter()
            .zip(solved.iter())
            .map(|((id, _), h)| {
                JsonValue::Object(vec![
                    ("loan_id".to_string(), JsonValue::Str(id.clone())),
                    ("result".to_string(), serialize_hurdle_result(h)),
                ])
            })
            .collect();
        JsonValue::Array(arr)
    } else {
        JsonValue::Null
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let payload = JsonValue::Object(vec![
        ("command".to_string(), JsonValue::Str("parity".to_string())),
        (
            "input_path".to_string(),
            JsonValue::Str(input_str.to_string()),
        ),
        (
            "input_schema".to_string(),
            JsonValue::Str(schema.as_str().to_string()),
        ),
        ("threads".to_string(), JsonValue::Int(threads as i64)),
        ("mc_paths".to_string(), JsonValue::Int(mc_paths as i64)),
        ("seed".to_string(), JsonValue::Int(seed as i64)),
        ("index_rate".to_string(), JsonValue::Float(index_rate)),
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        (
            "curve_bootstrap_parity".to_string(),
            JsonValue::Object(vec![
                (
                    "max_par_repricing_error".to_string(),
                    JsonValue::Float(max_par_err),
                ),
                ("points".to_string(), JsonValue::Array(curve_points_json)),
            ]),
        ),
        (
            "collateral_summary".to_string(),
            JsonValue::Object(vec![
                (
                    "initial_balance".to_string(),
                    JsonValue::Float(deal.collateral.initial_balance),
                ),
                (
                    "total_interest".to_string(),
                    JsonValue::Float(wf.collateral.total_interest),
                ),
                (
                    "total_scheduled_principal".to_string(),
                    JsonValue::Float(wf.collateral.total_scheduled_principal),
                ),
                (
                    "total_prepayments".to_string(),
                    JsonValue::Float(wf.collateral.total_prepayments),
                ),
                (
                    "total_defaults".to_string(),
                    JsonValue::Float(wf.collateral.total_defaults),
                ),
                (
                    "total_recoveries".to_string(),
                    JsonValue::Float(wf.collateral.total_recoveries),
                ),
                (
                    "total_realized_losses".to_string(),
                    JsonValue::Float(wf.collateral.total_realized_losses),
                ),
                (
                    "balance_conservation_error".to_string(),
                    JsonValue::Float(wf.collateral.balance_conservation_error),
                ),
                (
                    "period_snapshots".to_string(),
                    JsonValue::Array(coll_snapshots),
                ),
            ]),
        ),
        (
            "waterfall_summary".to_string(),
            JsonValue::Object(vec![
                (
                    "periods_executed".to_string(),
                    JsonValue::Int(wf.collateral.periods.len() as i64),
                ),
                (
                    "call_executed_month".to_string(),
                    wf.call_executed_month
                        .map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))),
                ),
                (
                    "max_period_imbalance".to_string(),
                    JsonValue::Float(wf.max_period_imbalance),
                ),
                (
                    "total_sources_minus_uses".to_string(),
                    JsonValue::Float(wf.total_sources_minus_uses),
                ),
                (
                    "first_breach_period".to_string(),
                    JsonValue::Array(first_breaches),
                ),
                ("breach_counts".to_string(), JsonValue::Array(breach_counts)),
            ]),
        ),
        ("tranches".to_string(), JsonValue::Array(det_tranches)),
        (
            "oc_ic_stress_parity".to_string(),
            JsonValue::Object(vec![
                (
                    "oc_first_breach_period".to_string(),
                    stress_wf.first_breach_period[0]
                        .map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))),
                ),
                (
                    "ic_first_breach_period".to_string(),
                    stress_wf.first_breach_period[1]
                        .map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))),
                ),
                (
                    "oc_breach_count".to_string(),
                    JsonValue::Int(i64::from(stress_wf.breach_counts[0])),
                ),
                (
                    "ic_breach_count".to_string(),
                    JsonValue::Int(i64::from(stress_wf.breach_counts[1])),
                ),
                (
                    "oc_p1_numerator".to_string(),
                    JsonValue::Float(oc_p1.numerator),
                ),
                (
                    "oc_p1_denominator".to_string(),
                    JsonValue::Float(oc_p1.denominator),
                ),
                ("oc_p1_ratio".to_string(), JsonValue::Float(oc_p1.ratio)),
                (
                    "oc_p1_cure_required".to_string(),
                    JsonValue::Float(oc_p1.cure_amount_required),
                ),
                (
                    "oc_p1_diverted_interest".to_string(),
                    JsonValue::Float(oc_p1.diverted_interest),
                ),
                (
                    "oc_p1_post_cure_ratio".to_string(),
                    JsonValue::Float(post_cure_oc),
                ),
                (
                    "stress_max_period_imbalance".to_string(),
                    JsonValue::Float(stress_wf.max_period_imbalance),
                ),
                (
                    "premium_senior_ytw_bey".to_string(),
                    JsonValue::Float(stress_ytw.ytw_bey),
                ),
                (
                    "premium_senior_ytw_worst_month".to_string(),
                    JsonValue::Int(i64::from(stress_ytw.worst_month)),
                ),
            ]),
        ),
        (
            "raroc_analytic_parity".to_string(),
            JsonValue::Object(vec![
                ("ead".to_string(), JsonValue::Float(cap.ead)),
                (
                    "asset_correlation".to_string(),
                    JsonValue::Float(cap.asset_correlation),
                ),
                (
                    "maturity_adjustment".to_string(),
                    JsonValue::Float(cap.maturity_adjustment),
                ),
                (
                    "capital_ratio_k".to_string(),
                    JsonValue::Float(cap.capital_ratio_k),
                ),
                (
                    "expected_loss".to_string(),
                    JsonValue::Float(cap.expected_loss),
                ),
                (
                    "economic_capital".to_string(),
                    JsonValue::Float(cap.economic_capital),
                ),
                (
                    "risk_weighted_assets".to_string(),
                    JsonValue::Float(cap.risk_weighted_assets),
                ),
                (
                    "initial_coupon_raroc_pre_tax".to_string(),
                    JsonValue::Float(raroc_eval.raroc_pre_tax),
                ),
                (
                    "initial_coupon_raroc_after_tax".to_string(),
                    JsonValue::Float(raroc_eval.raroc_after_tax),
                ),
                (
                    "initial_coupon_eva".to_string(),
                    JsonValue::Float(raroc_eval.eva),
                ),
                ("hurdle".to_string(), serialize_hurdle_result(&raroc_hurdle)),
            ]),
        ),
        (
            "raroc_mc_parity".to_string(),
            serialize_hurdle_result(&raroc_mc),
        ),
        (
            "monte_carlo_waterfall_parity".to_string(),
            serialize_mc_result(&mc_wf),
        ),
        ("portfolio_parity".to_string(), portfolio_parity),
    ]);
    let json = payload.to_json_pretty()?;
    write_optional_output(args, &json)?;
    Ok(json)
}

fn run_bench_cmd(args: &[String]) -> Result<String> {
    let input_str = require_flag(args, "--input")?;
    let runs = parse_flag_usize(args, "--runs", 3)?;
    if runs == 0 {
        return Err(LoanpriceError::invalid_input("runs", "--runs must be >= 1"));
    }
    let threads = effective_threads(parse_opt_usize(args, "--threads")?)?;
    let num_paths = parse_flag_usize(args, "--paths", 10_000)?;
    let seed = parse_flag_u64(args, "--seed", 42)?;
    let ust_override = find_flag(args, "--ust-csv")?.map(Path::new);
    let input_path = Path::new(input_str);

    // Cold end-to-end run
    let t_cold = Instant::now();
    let cold_out = execute_estimation_pipeline(input_path, ust_override, threads, num_paths, seed)?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1_000.0;

    // Warm end-to-end runs
    let mut warm_ms = Vec::with_capacity(runs);
    let mut last_out = cold_out;
    for _ in 0..runs {
        let t_run = Instant::now();
        last_out = execute_estimation_pipeline(input_path, ust_override, threads, num_paths, seed)?;
        warm_ms.push(t_run.elapsed().as_secs_f64() * 1_000.0);
    }

    let mut sorted_warm = warm_ms.clone();
    let median_ms = empirical_quantile(&mut sorted_warm, 0.50)?;
    let min_ms = sorted_warm[0];
    let max_ms = sorted_warm[sorted_warm.len() - 1];
    let mut w_stats = WelfordStats::new();
    for &t in &warm_ms {
        w_stats.push(t);
    }
    let mean_ms = w_stats.mean();
    let paths_per_sec = if median_ms > 0.0 {
        (num_paths as f64) / (median_ms / 1_000.0)
    } else {
        0.0
    };

    let (single_thread_ms, single_thread_cold_ms) = if threads == 1 {
        (median_ms, cold_ms)
    } else {
        let t1_cold = Instant::now();
        let _ = execute_estimation_pipeline(input_path, ust_override, 1, num_paths, seed)?;
        let c1_ms = t1_cold.elapsed().as_secs_f64() * 1_000.0;
        let mut warm_1t = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t1_run = Instant::now();
            let _ = execute_estimation_pipeline(input_path, ust_override, 1, num_paths, seed)?;
            warm_1t.push(t1_run.elapsed().as_secs_f64() * 1_000.0);
        }
        (empirical_quantile(&mut warm_1t, 0.50)?, c1_ms)
    };
    let scaling_speedup = if median_ms > 0.0 {
        single_thread_ms / median_ms
    } else {
        1.0
    };

    let warm_json: Vec<JsonValue> = warm_ms.iter().map(|&v| JsonValue::Float(v)).collect();

    let payload = JsonValue::Object(vec![
        ("command".to_string(), JsonValue::Str("bench".to_string())),
        (
            "input_path".to_string(),
            JsonValue::Str(input_str.to_string()),
        ),
        (
            "input_schema".to_string(),
            JsonValue::Str(last_out.schema.as_str().to_string()),
        ),
        ("runs".to_string(), JsonValue::Int(runs as i64)),
        ("threads".to_string(), JsonValue::Int(threads as i64)),
        ("num_paths".to_string(), JsonValue::Int(num_paths as i64)),
        ("seed".to_string(), JsonValue::Int(seed as i64)),
        ("cold_ms".to_string(), JsonValue::Float(cold_ms)),
        ("warm_runs_ms".to_string(), JsonValue::Array(warm_json)),
        ("median_ms".to_string(), JsonValue::Float(median_ms)),
        ("scale_ms_median".to_string(), JsonValue::Float(median_ms)),
        ("min_ms".to_string(), JsonValue::Float(min_ms)),
        ("max_ms".to_string(), JsonValue::Float(max_ms)),
        ("mean_ms".to_string(), JsonValue::Float(mean_ms)),
        ("paths_per_sec".to_string(), JsonValue::Float(paths_per_sec)),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                ("single_thread_count".to_string(), JsonValue::Int(1)),
                (
                    "multi_thread_count".to_string(),
                    JsonValue::Int(threads as i64),
                ),
                (
                    "single_thread_cold_ms".to_string(),
                    JsonValue::Float(single_thread_cold_ms),
                ),
                (
                    "single_thread_ms".to_string(),
                    JsonValue::Float(single_thread_ms),
                ),
                ("multi_thread_ms".to_string(), JsonValue::Float(median_ms)),
                ("speedup".to_string(), JsonValue::Float(scaling_speedup)),
            ]),
        ),
        ("estimates".to_string(), last_out.estimates),
    ]);
    let json = payload.to_json_pretty()?;
    write_optional_output(args, &json)?;
    Ok(json)
}

fn run_demo_cmd(args: &[String]) -> Result<String> {
    use std::fmt::Write as _;

    let threads = effective_threads(parse_opt_usize(args, "--threads")?)?;
    let num_paths = parse_flag_usize(args, "--paths", 2_000)?;
    let seed = parse_flag_u64(args, "--seed", 42)?;
    let solver_cfg = RootSolverConfig::default();

    let t0 = Instant::now();
    let curve = canonical_ust_zero_curve()?;
    let short_rate = curve.zero_rate(0.25)?;
    let deal = canonical_clo_500m_benchmark_deal();
    let rates = vec![short_rate; deal.collateral.total_horizon_months() as usize];

    let wf = run_waterfall(&deal, Some(&rates), None)?;
    let det = analyze_all_tranches_parallel(
        &deal,
        &wf,
        Some(&curve),
        Some(&rates),
        None,
        Some(threads),
        solver_cfg,
    )?;

    let target_prices: Vec<f64> = deal
        .tranches
        .iter()
        .map(|t| t.issue_price * t.initial_balance)
        .collect();
    let market = default_market_config(&deal, curve.clone(), num_paths, seed, Some(threads), 0.10);
    let mc = run_monte_carlo_waterfall(&deal, &market, Some(&target_prices), solver_cfg)?;

    let loan = canonical_corporate_loan_spec(curve.zero_rate(3.0)?, curve.zero_rate(1.0)?);
    let raroc_a = solve_raroc_hurdle_coupon_analytic(&loan)?;
    let raroc_mc_cfg = default_raroc_mc_config(short_rate, num_paths, seed, Some(threads));
    let raroc_mc = solve_raroc_hurdle_coupon_monte_carlo(&loan, &raroc_mc_cfg, solver_cfg)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "loanprice-rs v{} — Pure Base Rust CLO/RMBS Waterfall, OAS & RAROC Demo",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(
        out,
        "Threads: {threads} | Monte Carlo Paths: {num_paths} | Seed: {seed} | Elapsed: {elapsed_ms:.2} ms"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "1. Canonical $500M 5-Tranche CLO/RMBS Waterfall (Call Month: {:?}, Max Imbalance: {:.3e})",
        wf.call_executed_month, wf.max_period_imbalance
    );
    let _ = writeln!(
        out,
        "   {:<7} {:>10} {:>7} {:>8} {:>8} {:>9} {:>10} {:>9}",
        "Tranche", "Bal ($M)", "WAL(y)", "IRR BEY", "ModDur", "Z-Spd bp", "MC PV($M)", "OAS bp"
    );
    for (j, a) in det.iter().enumerate() {
        let mc_t = &mc.tranches[j];
        let z_bp = a.z_spread_bps.unwrap_or(0.0);
        let oas_bp = mc_t.oas.map_or(0.0, |o| o.oas_bps);
        let _ = writeln!(
            out,
            "   {:<7} {:>10.2} {:>7.3} {:>7.2}% {:>8.3} {:>9.1} {:>10.2} {:>9.1}",
            a.tranche_name,
            deal.tranches[j].initial_balance / 1e6,
            a.wal_years,
            a.irr.bond_equivalent_yield * 100.0,
            a.duration_convexity.modified_duration,
            z_bp,
            mc_t.present_value.mean / 1e6,
            oas_bp,
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "2. Corporate Facility RAROC & EVA Hurdle Pricing ($10M Drawn + $2M Undrawn, PD=1.50%, LGD=45%, Hurdle=15%)"
    );
    let _ = writeln!(
        out,
        "   Basel IRB Analytic : Coupon = {:.4}% | Spread over FTP = {:.1} bps | EC = ${:.2}M | EVA Residual = {:.2e}",
        raroc_a.breakeven_coupon * 100.0,
        raroc_a.credit_spread_over_ftp_bps,
        raroc_a.raroc_breakdown.economic_capital / 1e6,
        raroc_a.eva_residual
    );
    let _ = writeln!(
        out,
        "   Monte Carlo ({num_paths}p): Coupon = {:.4}% | Spread over FTP = {:.1} bps | EC = ${:.2}M | EVA Residual = {:.2e}",
        raroc_mc.breakeven_coupon * 100.0,
        raroc_mc.credit_spread_over_ftp_bps,
        raroc_mc.raroc_breakdown.economic_capital / 1e6,
        raroc_mc.eva_residual
    );
    Ok(out)
}

fn run_spec_summary() -> Result<String> {
    let deal = canonical_clo_500m_benchmark_deal();
    deal.validate()?;
    let tranche_names: Vec<JsonValue> = deal
        .tranches
        .iter()
        .map(|t| {
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::Str(t.name.clone())),
                (
                    "initial_balance".to_string(),
                    JsonValue::Float(t.initial_balance),
                ),
                ("deferrable".to_string(), JsonValue::Bool(t.deferrable)),
            ])
        })
        .collect();
    let payload = JsonValue::Object(vec![
        ("deal_name".to_string(), JsonValue::Str(deal.name)),
        (
            "initial_collateral_balance".to_string(),
            JsonValue::Float(deal.collateral.initial_balance),
        ),
        (
            "remaining_term_months".to_string(),
            JsonValue::Int(i64::from(deal.collateral.remaining_term_months)),
        ),
        (
            "total_horizon_months".to_string(),
            JsonValue::Int(i64::from(deal.collateral.total_horizon_months())),
        ),
        (
            "coverage_test_count".to_string(),
            JsonValue::Int(deal.coverage_tests.len() as i64),
        ),
        ("tranches".to_string(), JsonValue::Array(tranche_names)),
    ]);
    payload.to_json_pretty()
}

fn run_waterfall_cmd(args: &[String]) -> Result<String> {
    let deal = canonical_clo_500m_benchmark_deal();
    let index_rate = parse_flag_f64(args, "--index-rate", 0.045)?;
    let curve = load_optional_curve(args)?;
    let rates = vec![index_rate; deal.collateral.total_horizon_months() as usize];
    let wf = run_waterfall(&deal, Some(&rates), None)?;
    let cfg = RootSolverConfig::default();

    let mut tranche_json = Vec::with_capacity(deal.tranches.len());
    for j in 0..deal.tranches.len() {
        let a = analyze_tranche(&deal, &wf, j, Some(&curve), cfg)?;
        tranche_json.push(JsonValue::Object(vec![
            ("name".to_string(), JsonValue::Str(a.tranche_name)),
            ("wal_years".to_string(), JsonValue::Float(a.wal_years)),
            (
                "irr_bey".to_string(),
                JsonValue::Float(a.irr.bond_equivalent_yield),
            ),
            (
                "irr_ear".to_string(),
                JsonValue::Float(a.irr.effective_annual_rate),
            ),
            (
                "modified_duration".to_string(),
                JsonValue::Float(a.duration_convexity.modified_duration),
            ),
            (
                "z_spread_bps".to_string(),
                a.z_spread_bps.map_or(JsonValue::Null, JsonValue::Float),
            ),
            (
                "total_interest".to_string(),
                JsonValue::Float(a.total_interest),
            ),
            (
                "total_principal".to_string(),
                JsonValue::Float(a.total_principal),
            ),
            (
                "principal_loss".to_string(),
                JsonValue::Float(a.principal_loss),
            ),
        ]));
    }

    let payload = JsonValue::Object(vec![
        ("deal_name".to_string(), JsonValue::Str(deal.name)),
        ("index_rate".to_string(), JsonValue::Float(index_rate)),
        (
            "periods_executed".to_string(),
            JsonValue::Int(wf.collateral.periods.len() as i64),
        ),
        (
            "call_executed_month".to_string(),
            wf.call_executed_month
                .map_or(JsonValue::Null, |m| JsonValue::Int(i64::from(m))),
        ),
        (
            "max_period_imbalance".to_string(),
            JsonValue::Float(wf.max_period_imbalance),
        ),
        (
            "collateral_balance_conservation_error".to_string(),
            JsonValue::Float(wf.collateral.balance_conservation_error),
        ),
        ("tranches".to_string(), JsonValue::Array(tranche_json)),
    ]);
    let json = payload.to_json_pretty()?;
    write_optional_output(args, &json)?;
    Ok(json)
}

fn run_monte_carlo_cmd(args: &[String]) -> Result<String> {
    let deal = canonical_clo_500m_benchmark_deal();
    let num_paths = parse_flag_usize(args, "--paths", 1_000)?;
    let seed = parse_flag_u64(args, "--seed", 42)?;
    let num_threads = parse_opt_usize(args, "--threads")?;
    let curve = load_optional_curve(args)?;
    let market = default_market_config(&deal, curve, num_paths, seed, num_threads, 0.10);
    let target_prices: Vec<f64> = deal
        .tranches
        .iter()
        .map(|t| t.issue_price * t.initial_balance)
        .collect();
    let t0 = Instant::now();
    let mc = run_monte_carlo_waterfall(
        &deal,
        &market,
        Some(&target_prices),
        RootSolverConfig::default(),
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let payload = JsonValue::Object(vec![
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("result".to_string(), serialize_mc_result(&mc)),
    ]);
    let json = payload.to_json_pretty()?;
    write_optional_output(args, &json)?;
    Ok(json)
}

fn run_raroc_cmd(args: &[String]) -> Result<String> {
    let num_paths = parse_flag_usize(args, "--paths", 2_000)?;
    let seed = parse_flag_u64(args, "--seed", 42)?;
    let num_threads = parse_opt_usize(args, "--threads")?;
    let pd = parse_flag_f64(args, "--pd", 0.015)?;
    let lgd = parse_flag_f64(args, "--lgd", 0.45)?;
    let hurdle_rate = parse_flag_f64(args, "--hurdle", 0.15)?;

    let mut spec = canonical_corporate_loan_spec(0.047, 0.045);
    spec.pd = pd;
    spec.lgd = lgd;
    spec.hurdle_rate = hurdle_rate;

    let t0 = Instant::now();
    let analytic = solve_raroc_hurdle_coupon_analytic(&spec)?;
    let mc_cfg = default_raroc_mc_config(0.045, num_paths, seed, num_threads);
    let mc = solve_raroc_hurdle_coupon_monte_carlo(&spec, &mc_cfg, RootSolverConfig::default())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let payload = JsonValue::Object(vec![
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("analytic".to_string(), serialize_hurdle_result(&analytic)),
        ("monte_carlo".to_string(), serialize_hurdle_result(&mc)),
    ]);
    let json = payload.to_json_pretty()?;
    write_optional_output(args, &json)?;
    Ok(json)
}
