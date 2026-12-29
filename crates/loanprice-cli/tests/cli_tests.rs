//! Zero-dependency CLI integration tests for `loanprice-cli`.
//!
//! Tests `demo`, `estimate`, `parity`, `bench`, direct module commands,
//! and invalid-argument error exit codes.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_loanprice-cli")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn temp_path(name: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    env::temp_dir().join(format!(
        "loanprice_cli_test_{name}_{}_{nanos}.{ext}",
        std::process::id()
    ))
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("failed to execute loanprice-cli")
}

fn assert_ok(args: &[&str]) -> String {
    let out = run_cli(args);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "expected success for {:?}, got {:?}\nSTDOUT:\n{}\nSTDERR:\n{}",
        args,
        out.status.code(),
        stdout,
        stderr
    );
    stdout
}

fn assert_err(args: &[&str]) {
    let out = run_cli(args);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "expected non-zero exit for {:?}, got success\nSTDOUT:\n{}\nSTDERR:\n{}",
        args,
        stdout,
        stderr
    );
    assert!(
        !stderr.trim().is_empty(),
        "expected diagnostic error message on stderr for {:?}",
        args
    );
}

#[test]
fn cli_help_and_version_exit_zero() {
    for flag in ["help", "--help", "-h"] {
        let out = assert_ok(&[flag]);
        assert!(out.contains("USAGE:"));
        assert!(out.contains("estimate"));
        assert!(out.contains("parity"));
        assert!(out.contains("bench"));
        assert!(out.contains("demo"));
    }
    let no_args = assert_ok(&[]);
    assert!(no_args.contains("USAGE:"));

    for flag in ["version", "--version", "-V"] {
        let out = assert_ok(&[flag]);
        assert!(out.contains("loanprice-cli"));
        assert!(out.contains("pure std"));
    }
}

#[test]
fn cli_demo_command_succeeds() {
    let out = assert_ok(&["demo", "--threads", "2", "--paths", "100", "--seed", "42"]);
    assert!(out.contains("loanprice-rs"));
    assert!(out.contains("Canonical $500M 5-Tranche CLO/RMBS Waterfall"));
    assert!(out.contains("Corporate Facility RAROC & EVA Hurdle Pricing"));
    assert!(out.contains("Basel IRB Analytic"));
    assert!(out.contains("Monte Carlo (100p)"));
}

#[test]
fn cli_direct_module_commands_succeed() {
    let spec_out = assert_ok(&["spec-summary"]);
    assert!(spec_out.contains("\"deal_name\""));
    assert!(spec_out.contains("\"initial_collateral_balance\": 500000000"));
    assert!(spec_out.contains("\"AAA\""));

    let wf_out = assert_ok(&["waterfall", "--index-rate", "0.045"]);
    assert!(wf_out.contains("\"periods_executed\""));
    assert!(wf_out.contains("\"max_period_imbalance\""));
    assert!(wf_out.contains("\"tranches\""));

    let mc_out = assert_ok(&[
        "monte-carlo",
        "--paths",
        "100",
        "--threads",
        "2",
        "--seed",
        "42",
    ]);
    assert!(mc_out.contains("\"num_paths\": 100"));
    assert!(mc_out.contains("\"oas_bps\""));

    let raroc_out = assert_ok(&[
        "raroc",
        "--paths",
        "200",
        "--threads",
        "2",
        "--pd",
        "0.015",
        "--lgd",
        "0.45",
        "--hurdle",
        "0.15",
    ]);
    assert!(raroc_out.contains("\"analytic\""));
    assert!(raroc_out.contains("\"monte_carlo\""));
    assert!(raroc_out.contains("\"breakeven_coupon\""));
}

#[test]
fn cli_estimate_parity_and_bench_on_benchmark_fixtures() {
    let root = repo_root();
    let parity_csv = root.join("benchmarks").join("data").join("parity.csv");
    let scale_csv = root.join("benchmarks").join("data").join("scale.csv");

    if parity_csv.is_file() {
        let p_str = parity_csv.to_str().expect("utf8 path");
        let est_file = temp_path("est_parity", "json");
        let par_file = temp_path("par_parity", "json");
        let bench_file = temp_path("bench_parity", "json");

        let est_out = assert_ok(&[
            "estimate",
            "--input",
            p_str,
            "--paths",
            "100",
            "--threads",
            "2",
            "--seed",
            "42",
            "--output",
            est_file.to_str().expect("utf8"),
        ]);
        assert!(est_out.contains("\"command\": \"estimate\""));
        assert!(est_out.contains("\"elapsed_ms\""));
        assert!(est_out.contains("\"estimates\""));
        assert!(est_file.is_file());

        let par_out = assert_ok(&[
            "parity",
            "--input",
            p_str,
            "--paths",
            "100",
            "--threads",
            "2",
            "--seed",
            "42",
            "--output",
            par_file.to_str().expect("utf8"),
        ]);
        assert!(par_out.contains("\"command\": \"parity\""));
        assert!(par_out.contains("\"curve_bootstrap_parity\""));
        assert!(par_out.contains("\"oc_ic_stress_parity\""));
        assert!(par_out.contains("\"raroc_analytic_parity\""));
        assert!(par_out.contains("\"monte_carlo_waterfall_parity\""));
        assert!(par_file.is_file());

        let bench_out = assert_ok(&[
            "bench",
            "--input",
            p_str,
            "--runs",
            "2",
            "--paths",
            "50",
            "--threads",
            "2",
            "--seed",
            "42",
            "--output",
            bench_file.to_str().expect("utf8"),
        ]);
        assert!(bench_out.contains("\"command\": \"bench\""));
        assert!(bench_out.contains("\"cold_ms\""));
        assert!(bench_out.contains("\"warm_runs_ms\""));
        assert!(bench_out.contains("\"median_ms\""));
        assert!(bench_out.contains("\"scale_ms_median\""));
        assert!(bench_out.contains("\"threads_scaling\""));
        assert!(bench_out.contains("\"paths_per_sec\""));
        assert!(bench_file.is_file());

        let _ = fs::remove_file(est_file);
        let _ = fs::remove_file(par_file);
        let _ = fs::remove_file(bench_file);
    }

    if scale_csv.is_file() {
        let s_str = scale_csv.to_str().expect("utf8 path");
        let est_scale = assert_ok(&[
            "estimate",
            "--input",
            s_str,
            "--paths",
            "100",
            "--threads",
            "2",
            "--seed",
            "42",
        ]);
        assert!(est_scale.contains("\"input_schema\": \"securitization_z1\""));
        assert!(est_scale.contains("\"empirical_securitization\""));
    }
}

#[test]
fn cli_estimate_loan_portfolio_kv_and_ust_schemas() {
    let portfolio_csv = temp_path("portfolio", "csv");
    fs::write(
        &portfolio_csv,
        "loan_id,drawn_principal,undrawn_commitment,ccf,coupon_rate,maturity_years,amortization,funding_rate,pd,lgd,exposure_class\n\
         L1,10000000,2000000,0.5,0.075,3.0,level_pay,0.047,0.015,0.45,corporate\n\
         L2,5000000,0,0.5,0.065,5.0,bullet,0.045,0.008,0.35,sme\n",
    )
    .expect("write portfolio csv");

    let kv_csv = temp_path("kv", "csv");
    fs::write(
        &kv_csv,
        "param,value\n\
         initial_balance,100000000\n\
         remaining_term_months,120\n\
         psa_multiplier,1.5\n\
         sda_multiplier,1.2\n\
         index_rate,0.045\n\
         pd,0.012\n\
         lgd,0.40\n",
    )
    .expect("write kv csv");

    let ust_csv = temp_path("ust", "csv");
    fs::write(
        &ust_csv,
        "date,tenor,yield_pct\n\
         2026-12-14,3M,4.39\n\
         2026-12-14,6M,4.58\n\
         2026-12-14,1Y,4.69\n\
         2026-12-14,2Y,4.72\n\
         2026-12-14,5Y,4.70\n\
         2026-12-14,10Y,4.86\n",
    )
    .expect("write ust csv");

    let out_p = assert_ok(&[
        "estimate",
        "--input",
        portfolio_csv.to_str().expect("utf8"),
        "--paths",
        "100",
        "--threads",
        "2",
    ]);
    assert!(out_p.contains("\"input_schema\": \"loan_portfolio\""));
    assert!(out_p.contains("\"loans_priced\": 2"));

    let out_kv = assert_ok(&[
        "estimate",
        "--input",
        kv_csv.to_str().expect("utf8"),
        "--paths",
        "60",
        "--threads",
        "2",
    ]);
    assert!(out_kv.contains("\"input_schema\": \"key_value_params\""));
    assert!(out_kv.contains("\"deterministic_waterfall\""));

    let out_ust = assert_ok(&[
        "estimate",
        "--input",
        ust_csv.to_str().expect("utf8"),
        "--paths",
        "60",
        "--threads",
        "2",
    ]);
    assert!(out_ust.contains("\"input_schema\": \"ust_yield_curve\""));
    assert!(out_ust.contains("\"ust_tenor_count\": 6"));

    let _ = fs::remove_file(portfolio_csv);
    let _ = fs::remove_file(kv_csv);
    let _ = fs::remove_file(ust_csv);
}

#[test]
fn cli_invalid_arguments_and_errors_return_nonzero() {
    let bad_csv = temp_path("bad_schema", "csv");
    fs::write(&bad_csv, "col_a,col_b\n1,2\n").expect("write bad csv");
    let bad_csv_str = bad_csv.to_str().expect("utf8");

    let valid_kv = temp_path("valid_kv", "csv");
    fs::write(&valid_kv, "param,value\nindex_rate,0.045\n").expect("write valid kv");
    let valid_kv_str = valid_kv.to_str().expect("utf8");

    assert_err(&["unknown-command"]);
    assert_err(&["estimate"]);
    assert_err(&["parity"]);
    assert_err(&["bench"]);
    assert_err(&["estimate", "--input"]);
    assert_err(&[
        "estimate",
        "--input",
        "/tmp/does_not_exist_loanprice_xyz.csv",
    ]);
    assert_err(&["estimate", "--input", bad_csv_str]);
    assert_err(&["estimate", "--input", valid_kv_str, "--threads", "0"]);
    assert_err(&[
        "estimate",
        "--input",
        valid_kv_str,
        "--paths",
        "not_a_number",
    ]);
    assert_err(&["bench", "--input", valid_kv_str, "--runs", "0"]);
    assert_err(&["demo", "--threads", "0"]);
    assert_err(&["raroc", "--pd", "1.5"]);
    assert_err(&["raroc", "--lgd", "0.0"]);

    let _ = fs::remove_file(bad_csv);
    let _ = fs::remove_file(valid_kv);
}
