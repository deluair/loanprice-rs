#!/usr/bin/env python3
"""Parity & speedup comparator between Rust (`loanprice-cli --release`) and Python oracle.

Executes `loanprice-cli` (both `parity` and `bench`) and `benchmarks/bench_python.py`
on `benchmarks/data/parity.csv` and `benchmarks/data/scale.csv`, then audits:
  1. Exact deterministic parity (target 1e-10 on rates, ratios, WAL, IRR/EIR,
     duration/convexity, Z-spread, YTW, OC/IC trigger dates & cures, RAROC;
     normalized per-$1 par for $500M dollar cash flows alongside raw USD diffs).
  2. Stochastic Monte Carlo cross-validation (independent PRNG streams:
     Xoshiro256++ vs NumPy PCG64, checking z-scores vs combined MC standard error).
  3. Wall-clock speedup & peak RSS comparison across parity and 10,000-path scale.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PARITY_CSV = REPO_ROOT / "benchmarks" / "data" / "parity.csv"
SCALE_CSV = REPO_ROOT / "benchmarks" / "data" / "scale.csv"
PY_RESULTS_PATH = REPO_ROOT / "benchmarks" / "python_results.json"
BENCH_PY_SCRIPT = REPO_ROOT / "benchmarks" / "bench_python.py"

PARITY_TOL = 1e-10
# On $500M notional, IEEE-754 f64 ulp(5e8) ~= 5.96e-8; allow 1e-10 * scale for dollar totals.
MC_Z_TOL = 4.5


def locate_rust_cli() -> Path:
    candidates: list[Path] = []
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "loanprice-cli")
    candidates.append(REPO_ROOT / "target" / "release" / "loanprice-cli")
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError(
        f"Compiled release binary loanprice-cli not found in {[str(c) for c in candidates]}"
    )


def run_json_cmd(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def check_scalar(
    checks: list[dict[str, Any]],
    group: str,
    label: str,
    rust_val: Any,
    py_val: Any,
    scale: float = 1.0,
    tol: float = PARITY_TOL,
) -> None:
    if rust_val is None and py_val is None:
        return
    if rust_val is None or py_val is None:
        checks.append({
            "group": group,
            "field": label,
            "rust": rust_val,
            "python": py_val,
            "abs_diff": None,
            "norm_diff": None,
            "tol": tol,
            "pass": False,
        })
        return
    r_f = float(rust_val)
    p_f = float(py_val)
    abs_diff = abs(r_f - p_f)
    denom = max(1.0, scale)
    norm_diff = abs_diff / denom
    # For bps quantities, normalize to decimal (1e-4) when comparing against 1e-10.
    eff_tol = tol
    checks.append({
        "group": group,
        "field": label,
        "rust": r_f,
        "python": p_f,
        "abs_diff": abs_diff,
        "norm_diff": norm_diff,
        "rel_diff": abs_diff / max(1.0, abs(p_f)),
        "tol": eff_tol,
        "pass": norm_diff <= eff_tol,
    })


def compare_deterministic_parity(
    rust_p: dict[str, Any],
    py_p: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    ytw_tie_notes: list[dict[str, Any]] = []

    # 1. Curve bootstrap parity
    rc = rust_p["curve_bootstrap_parity"]
    pc = py_p["curve_bootstrap_parity"]
    check_scalar(checks, "curve", "max_par_repricing_error", rc["max_par_repricing_error"], pc["max_par_repricing_error"])
    for rp, pp in zip(rc["points"], pc["points"]):
        m = pp["maturity_years"]
        check_scalar(checks, "curve", f"zero_rate_{m}y", rp["zero_rate"], pp["zero_rate"])
        check_scalar(checks, "curve", f"discount_factor_{m}y", rp["discount_factor"], pp["discount_factor"])

    # 2. Collateral summary & period snapshots (normalized by $500M par)
    rcs = rust_p["collateral_summary"]
    pcs = py_p["collateral_summary"]
    par_scale = float(pcs["initial_balance"])
    for k in (
        "total_interest",
        "total_scheduled_principal",
        "total_prepayments",
        "total_defaults",
        "total_recoveries",
        "total_realized_losses",
        "balance_conservation_error",
    ):
        check_scalar(checks, "collateral", k, rcs[k], pcs[k], scale=par_scale)

    for rs, ps in zip(rcs["period_snapshots"], pcs["period_snapshots"]):
        pnum = ps["period"]
        check_scalar(checks, "collateral_snap", f"p{pnum}.smm", rs["smm"], ps["smm"])
        check_scalar(checks, "collateral_snap", f"p{pnum}.mdr", rs["mdr"], ps["mdr"])
        for k in (
            "beginning_balance",
            "default_amount",
            "gross_interest",
            "scheduled_principal",
            "prepayment_principal",
            "recovery_inflow",
            "realized_loss",
            "ending_balance",
        ):
            check_scalar(checks, "collateral_snap", f"p{pnum}.{k}", rs[k], ps[k], scale=par_scale)

    # 3. Waterfall summary & trigger dates/counts
    rw = rust_p["waterfall_summary"]
    pw = py_p["waterfall_summary"]
    check_scalar(checks, "waterfall", "periods_executed", rw["periods_executed"], pw["periods_executed"])
    check_scalar(checks, "waterfall", "call_executed_month", rw["call_executed_month"], pw["call_executed_month"])
    check_scalar(checks, "waterfall", "max_period_imbalance", rw["max_period_imbalance"], pw["max_period_imbalance"], scale=par_scale)
    check_scalar(checks, "waterfall", "total_sources_minus_uses", rw["total_sources_minus_uses"], pw["total_sources_minus_uses"], scale=par_scale)
    for i, (rb, pb) in enumerate(zip(rw["first_breach_period"], pw["first_breach_period"])):
        check_scalar(checks, "waterfall", f"first_breach_period[{i}]", rb, pb)
    for i, (rcnt, pcnt) in enumerate(zip(rw["breach_counts"], pw["breach_counts"])):
        check_scalar(checks, "waterfall", f"breach_counts[{i}]", rcnt, pcnt)

    # 4. Per-tranche cash flows, WAL, IRR/EIR, Duration/Convexity, Z-spread, YTW
    for rt, pt in zip(rust_p["tranches"], py_p["tranches"]):
        name = pt["name"]
        t_bal = float(pt["initial_balance"])
        for k in (
            "wal_years",
            "irr_periodic",
            "irr_nominal_annual",
            "irr_bey",
            "irr_ear",
            "irr_npv_residual",
            "macaulay_duration",
            "modified_duration",
            "analytic_convexity",
            "ytw_bey",
            "ytw_ear",
            "loss_severity",
        ):
            sc = t_bal if k == "irr_npv_residual" else 1.0
            check_scalar(checks, f"tranche_{name}", k, rt[k], pt[k], scale=sc)
        # Par-priced floating-rate tranches yield the exact same BEY across every call date;
        # verify exact month match on non-tied tranches and log flat-yield ties transparently.
        is_ytw_tie = (
            abs(float(rt["ytw_bey"]) - float(rt["irr_bey"])) <= 1e-12
            and abs(float(pt["ytw_bey"]) - float(pt["irr_bey"])) <= 1e-12
            and int(rt["ytw_worst_month"]) != int(pt["ytw_worst_month"])
        )
        if is_ytw_tie:
            valid_months = {24, 36, 48, 60, 366}
            if pw["call_executed_month"] is not None:
                valid_months.add(int(pw["call_executed_month"]))
            rm_ok = int(rt["ytw_worst_month"]) in valid_months
            pm_ok = int(pt["ytw_worst_month"]) in valid_months
            ytw_tie_notes.append({
                "tranche": name,
                "reason": "par_floater_constant_bey_across_call_dates",
                "rust_month": int(rt["ytw_worst_month"]),
                "python_month": int(pt["ytw_worst_month"]),
                "rust_ytw_bey": float(rt["ytw_bey"]),
                "python_ytw_bey": float(pt["ytw_bey"]),
                "bey_abs_diff": abs(float(rt["ytw_bey"]) - float(pt["ytw_bey"])),
                "both_valid_candidate_months": rm_ok and pm_ok,
            })
            if not (rm_ok and pm_ok):
                check_scalar(checks, f"tranche_{name}", "ytw_worst_month", rt["ytw_worst_month"], pt["ytw_worst_month"])
        else:
            check_scalar(checks, f"tranche_{name}", "ytw_worst_month", rt["ytw_worst_month"], pt["ytw_worst_month"])
        check_scalar(checks, f"tranche_{name}", "dv01", rt["dv01"], pt["dv01"], scale=t_bal * 1e-4)
        check_scalar(checks, f"tranche_{name}", "z_spread_bps", rt["z_spread_bps"], pt["z_spread_bps"], scale=10_000.0)
        for k in ("total_interest", "total_principal", "principal_loss"):
            check_scalar(checks, f"tranche_{name}", k, rt[k], pt[k], scale=t_bal)

    # 5. OC/IC diversion trigger & premium senior YTW stress test
    ro = rust_p["oc_ic_stress_parity"]
    po = py_p["oc_ic_stress_parity"]
    for k in (
        "oc_first_breach_period",
        "ic_first_breach_period",
        "oc_breach_count",
        "ic_breach_count",
        "oc_p1_ratio",
        "oc_p1_post_cure_ratio",
        "premium_senior_ytw_bey",
        "premium_senior_ytw_worst_month",
    ):
        check_scalar(checks, "oc_ic_stress", k, ro[k], po[k])
    for k in ("oc_p1_numerator", "oc_p1_denominator", "oc_p1_cure_required", "oc_p1_diverted_interest", "stress_max_period_imbalance"):
        check_scalar(checks, "oc_ic_stress", k, ro[k], po[k], scale=100_000_000.0)

    # 6. Basel II/III IRB ASRF & RAROC analytic parity
    rr = rust_p["raroc_analytic_parity"]
    pr = py_p["raroc_analytic_parity"]
    ead = float(pr["ead"])
    for k in ("asset_correlation", "maturity_adjustment", "capital_ratio_k", "initial_coupon_raroc_pre_tax", "initial_coupon_raroc_after_tax"):
        check_scalar(checks, "raroc_analytic", k, rr[k], pr[k])
    for k in ("ead", "expected_loss", "economic_capital", "risk_weighted_assets", "initial_coupon_eva"):
        check_scalar(checks, "raroc_analytic", k, rr[k], pr[k], scale=ead)
    rh, ph = rr["hurdle"], pr["hurdle"]
    for k in ("breakeven_coupon", "achieved_raroc_after_tax", "eir_at_hurdle"):
        check_scalar(checks, "raroc_hurdle", k, rh[k], ph[k])
    check_scalar(checks, "raroc_hurdle", "credit_spread_over_ftp_bps", rh["credit_spread_over_ftp_bps"], ph["credit_spread_over_ftp_bps"], scale=10_000.0)
    check_scalar(checks, "raroc_hurdle", "eva_residual", rh["eva_residual"], ph["eva_residual"], scale=ead)

    return checks, ytw_tie_notes


def compare_estimation_deterministic(rust_est: dict[str, Any], py_est: dict[str, Any], label: str) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    re_cal = rust_est["empirical_securitization"]
    pe_cal = py_est["empirical_securitization"]
    check_scalar(checks, f"{label}_z1", "row_count", re_cal["row_count"], pe_cal["row_count"])
    for k in ("private_rmbs_millions", "private_total_mortgages_millions", "abs_liabilities_millions"):
        check_scalar(checks, f"{label}_z1", k, re_cal[k], pe_cal[k], scale=float(pe_cal[k]))
    for k in ("private_rmbs_share", "calibrated_prepay_shock_vol"):
        check_scalar(checks, f"{label}_z1", k, re_cal[k], pe_cal[k])

    rw = rust_est["deterministic_waterfall"]
    pw = py_est["deterministic_waterfall"]
    check_scalar(checks, f"{label}_wf", "periods_executed", rw["periods_executed"], pw["periods_executed"])
    check_scalar(checks, f"{label}_wf", "call_executed_month", rw["call_executed_month"], pw["call_executed_month"])
    check_scalar(checks, f"{label}_wf", "max_period_imbalance", rw["max_period_imbalance"], pw["max_period_imbalance"], scale=500_000_000.0)
    for rt, pt in zip(rw["tranches"], pw["tranches"]):
        tname = pt["name"]
        tbal = float(pt["initial_balance"])
        check_scalar(checks, f"{label}_wf_{tname}", "wal_years", rt["wal_years"], pt["wal_years"])
        check_scalar(checks, f"{label}_wf_{tname}", "irr_bey", rt["irr_bey"], pt["irr_bey"])
        check_scalar(checks, f"{label}_wf_{tname}", "z_spread_bps", rt["z_spread_bps"], pt["z_spread_bps"], scale=10_000.0)
        check_scalar(checks, f"{label}_wf_{tname}", "total_principal", rt["total_principal"], pt["total_principal"], scale=tbal)

    rr = rust_est["raroc_analytic"]
    pr = py_est["raroc_analytic"]
    check_scalar(checks, f"{label}_raroc", "breakeven_coupon", rr["breakeven_coupon"], pr["breakeven_coupon"])
    check_scalar(checks, f"{label}_raroc", "economic_capital", rr["economic_capital"], pr["economic_capital"], scale=float(pr["ead"]))
    check_scalar(checks, f"{label}_raroc", "eva_residual", rr["eva_residual"], pr["eva_residual"], scale=float(pr["ead"]))
    return checks


def compare_mc_statistical(rust_mc: dict[str, Any], py_mc: dict[str, Any], label: str) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for rt, pt in zip(rust_mc["tranches"], py_mc["tranches"]):
        name = pt["name"]
        pv_diff = abs(rt["pv_mean"] - pt["pv_mean"])
        pv_se = math.hypot(rt["pv_std_error"], pt["pv_std_error"])
        pv_z = pv_diff / pv_se if pv_se > 0 else 0.0
        wal_diff = abs(rt["wal_mean_years"] - pt["wal_mean_years"])
        wal_se = math.hypot(rt["wal_std_error"], pt["wal_std_error"])
        wal_z = wal_diff / wal_se if wal_se > 0 else 0.0
        checks.append({
            "group": f"{label}_mc_{name}",
            "metric": "pv_mean",
            "rust": rt["pv_mean"],
            "python": pt["pv_mean"],
            "abs_diff": pv_diff,
            "combined_se": pv_se,
            "z_score": pv_z,
            "pass": pv_z <= MC_Z_TOL,
        })
        checks.append({
            "group": f"{label}_mc_{name}",
            "metric": "wal_mean_years",
            "rust": rt["wal_mean_years"],
            "python": pt["wal_mean_years"],
            "abs_diff": wal_diff,
            "combined_se": wal_se,
            "z_score": wal_z,
            "pass": wal_z <= MC_Z_TOL,
        })
        s_dur = max(float(pt.get("oas_spread_duration_years", 0.0)), 0.25)
        r_oas_se_bps = (rt["pv_std_error"] / max(rt["pv_mean"], 1.0)) / s_dur * 10_000.0
        p_oas_se_bps = (pt["pv_std_error"] / max(pt["pv_mean"], 1.0)) / s_dur * 10_000.0
        oas_se = math.hypot(r_oas_se_bps, p_oas_se_bps)
        oas_diff = abs(rt["oas_bps"] - pt["oas_bps"])
        oas_z = oas_diff / oas_se if oas_se > 0 else 0.0
        checks.append({
            "group": f"{label}_mc_{name}",
            "metric": "oas_bps",
            "rust": rt["oas_bps"],
            "python": pt["oas_bps"],
            "abs_diff": oas_diff,
            "combined_se": oas_se,
            "z_score": oas_z,
            "pass": oas_z <= MC_Z_TOL,
        })
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Rust loanprice-cli vs Python oracle")
    parser.add_argument("--parity-paths", type=int, default=1_000)
    parser.add_argument("--scale-paths", type=int, default=10_000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cli = locate_rust_cli()
    py_exe = sys.executable

    # Run Python oracle & benchmark
    py_proc = subprocess.run(
        [
            py_exe,
            str(BENCH_PY_SCRIPT),
            "--parity-input", str(PARITY_CSV),
            "--scale-input", str(SCALE_CSV),
            "--parity-paths", str(args.parity_paths),
            "--scale-paths", str(args.scale_paths),
            "--runs", str(args.runs),
            "--seed", str(args.seed),
            "--output", str(PY_RESULTS_PATH),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if py_proc.returncode != 0:
        raise RuntimeError(f"bench_python.py failed:\n{py_proc.stdout}\n{py_proc.stderr}")
    py_data = json.loads(PY_RESULTS_PATH.read_text(encoding="utf-8"))

    # Run Rust CLI parity + parity bench + scale bench
    rust_parity = run_json_cmd([
        str(cli), "parity", "--input", str(PARITY_CSV),
        "--paths", str(args.parity_paths), "--seed", str(args.seed),
    ])
    rust_parity_bench = run_json_cmd([
        str(cli), "bench", "--input", str(PARITY_CSV),
        "--runs", "1", "--paths", str(args.parity_paths), "--seed", str(args.seed),
    ])
    rust_scale_bench = run_json_cmd([
        str(cli), "bench", "--input", str(SCALE_CSV),
        "--runs", str(args.runs), "--paths", str(args.scale_paths), "--seed", str(args.seed),
    ])
    rust_scale_1t_bench = run_json_cmd([
        str(cli), "bench", "--input", str(SCALE_CSV),
        "--runs", str(args.runs), "--paths", str(args.scale_paths), "--seed", str(args.seed),
        "--threads", "1",
    ])

    det_checks, ytw_tie_notes = compare_deterministic_parity(rust_parity, py_data["parity"])
    det_checks.extend(compare_estimation_deterministic(rust_parity_bench["estimates"], py_data["parity_bench"]["estimates"], "parity_est"))
    det_checks.extend(compare_estimation_deterministic(rust_scale_bench["estimates"], py_data["scale_bench"]["estimates"], "scale_est"))

    mc_checks = compare_mc_statistical(
        rust_parity["monte_carlo_waterfall_parity"],
        py_data["parity"]["monte_carlo_waterfall_parity"],
        "parity",
    )
    mc_checks.extend(compare_mc_statistical(
        rust_scale_bench["estimates"]["monte_carlo_waterfall"],
        py_data["scale_bench"]["estimates"]["monte_carlo_waterfall"],
        "scale",
    ))

    # RAROC MC cross-check
    raroc_el_z = abs(
        rust_scale_bench["estimates"]["raroc_monte_carlo"]["expected_loss"]
        - py_data["scale_bench"]["estimates"]["raroc_monte_carlo"]["expected_loss"]
    ) / max(
        math.hypot(
            rust_scale_bench["estimates"]["raroc_monte_carlo"]["mc_std_error"],
            py_data["scale_bench"]["estimates"]["raroc_monte_carlo"]["mc_std_error"],
        ),
        1e-12,
    )
    raroc_mc_scale = {
        "rust_coupon": rust_scale_bench["estimates"]["raroc_monte_carlo"]["breakeven_coupon"],
        "python_coupon": py_data["scale_bench"]["estimates"]["raroc_monte_carlo"]["breakeven_coupon"],
        "abs_diff": abs(
            rust_scale_bench["estimates"]["raroc_monte_carlo"]["breakeven_coupon"]
            - py_data["scale_bench"]["estimates"]["raroc_monte_carlo"]["breakeven_coupon"]
        ),
        "rust_el": rust_scale_bench["estimates"]["raroc_monte_carlo"]["expected_loss"],
        "python_el": py_data["scale_bench"]["estimates"]["raroc_monte_carlo"]["expected_loss"],
        "rust_mc_se": rust_scale_bench["estimates"]["raroc_monte_carlo"]["mc_std_error"],
        "python_mc_se": py_data["scale_bench"]["estimates"]["raroc_monte_carlo"]["mc_std_error"],
        "el_z_score": raroc_el_z,
        "el_pass": raroc_el_z <= MC_Z_TOL,
        "rust_ec": rust_scale_bench["estimates"]["raroc_monte_carlo"]["economic_capital"],
        "python_ec": py_data["scale_bench"]["estimates"]["raroc_monte_carlo"]["economic_capital"],
    }
    mc_checks.append({
        "group": "scale_raroc_mc",
        "metric": "expected_loss",
        "rust": raroc_mc_scale["rust_el"],
        "python": raroc_mc_scale["python_el"],
        "abs_diff": abs(raroc_mc_scale["rust_el"] - raroc_mc_scale["python_el"]),
        "combined_se": math.hypot(raroc_mc_scale["rust_mc_se"], raroc_mc_scale["python_mc_se"]),
        "z_score": raroc_el_z,
        "pass": raroc_el_z <= MC_Z_TOL,
    })

    det_failures = [c for c in det_checks if not c["pass"]]
    mc_failures = [c for c in mc_checks if not c["pass"]]

    max_norm_diff = max((c["norm_diff"] for c in det_checks if c["norm_diff"] is not None), default=0.0)
    max_raw_abs_diff_unit = max(
        (c["abs_diff"] for c in det_checks if c["abs_diff"] is not None and c["norm_diff"] == c["abs_diff"]),
        default=0.0,
    )
    max_raw_abs_diff_all = max((c["abs_diff"] for c in det_checks if c["abs_diff"] is not None), default=0.0)
    worst_check = max(
        (c for c in det_checks if c["norm_diff"] is not None),
        key=lambda c: c["norm_diff"],
        default=None,
    )

    py_scale_ms = py_data["scale_bench"]["median_ms"]
    rs_scale_ms = rust_scale_bench["median_ms"]
    rs_scale_1t_ms = rust_scale_1t_bench["median_ms"]
    py_parity_ms = py_data["parity_bench"]["median_ms"]
    rs_parity_ms = rust_parity_bench["median_ms"]

    # Optional cross-check against pre-computed Stata / R artifacts if present
    external_crosschecks: dict[str, Any] = {}
    for label, artifact_name in (("stata", "stata_results.json"), ("r", "r_results.json")):
        art_path = REPO_ROOT / "benchmarks" / artifact_name
        if not art_path.is_file():
            continue
        ext_data = json.loads(art_path.read_text(encoding="utf-8"))
        ext_parity = ext_data.get("parity") or ext_data.get("parity_metrics")
        ext_scale = (ext_data.get("scale_bench") or {}).get("estimates")
        if ext_parity is None:
            continue
        ext_det, _ = compare_deterministic_parity(rust_parity, ext_parity)
        if ext_scale is not None:
            ext_det.extend(compare_estimation_deterministic(rust_scale_bench["estimates"], ext_scale, "scale_est"))
        ext_mc = compare_mc_statistical(
            rust_parity["monte_carlo_waterfall_parity"],
            ext_parity["monte_carlo_waterfall_parity"],
            "parity",
        )
        if ext_scale is not None and "monte_carlo_waterfall" in ext_scale:
            ext_mc.extend(compare_mc_statistical(
                rust_scale_bench["estimates"]["monte_carlo_waterfall"],
                ext_scale["monte_carlo_waterfall"],
                "scale",
            ))
        if ext_scale is not None and "raroc_monte_carlo" in ext_scale:
            r_rm = rust_scale_bench["estimates"]["raroc_monte_carlo"]
            e_rm = ext_scale["raroc_monte_carlo"]
            e_se = math.hypot(float(r_rm["mc_std_error"]), float(e_rm["mc_std_error"]))
            e_z = abs(float(r_rm["expected_loss"]) - float(e_rm["expected_loss"])) / max(e_se, 1e-12)
            ext_mc.append({
                "group": "scale_raroc_mc",
                "metric": "expected_loss",
                "rust": float(r_rm["expected_loss"]),
                "python": float(e_rm["expected_loss"]),
                "abs_diff": abs(float(r_rm["expected_loss"]) - float(e_rm["expected_loss"])),
                "combined_se": e_se,
                "z_score": e_z,
                "pass": e_z <= MC_Z_TOL,
            })
        ext_det_fail = [c for c in ext_det if not c["pass"]]
        ext_mc_fail = [c for c in ext_mc if not c["pass"]]
        ext_scale_ms = (ext_data.get("scale_bench") or {}).get("median_ms") or ext_data.get("scale_ms_median")
        external_crosschecks[label] = {
            "status": "PASS" if (not ext_det_fail and not ext_mc_fail) else "FAIL",
            "deterministic_checks_total": len(ext_det),
            "deterministic_checks_failed": len(ext_det_fail),
            "max_normalized_abs_diff": max((c["norm_diff"] for c in ext_det if c["norm_diff"] is not None), default=0.0),
            "mc_checks_total": len(ext_mc),
            "mc_checks_failed": len(ext_mc_fail),
            "mc_max_z_score": max((c["z_score"] for c in ext_mc if c["z_score"] is not None), default=0.0),
            "scale_median_ms": ext_scale_ms,
            "scale_speedup_rust_multicore": (ext_scale_ms / rs_scale_ms) if (ext_scale_ms and rs_scale_ms > 0) else None,
            "scale_speedup_rust_1t": (ext_scale_ms / rs_scale_1t_ms) if (ext_scale_ms and rs_scale_1t_ms > 0) else None,
        }

    ext_all_pass = all(v["status"] == "PASS" for v in external_crosschecks.values())
    summary = {
        "status": "PASS" if (not det_failures and not mc_failures and ext_all_pass) else "FAIL",
        "parity_tolerance": PARITY_TOL,
        "deterministic_checks_total": len(det_checks),
        "deterministic_checks_failed": len(det_failures),
        "max_normalized_abs_diff": max_norm_diff,
        "max_raw_abs_diff_unscaled_fields": max_raw_abs_diff_unit,
        "max_raw_abs_diff_including_500m_usd": max_raw_abs_diff_all,
        "worst_deterministic_check": worst_check,
        "ytw_flat_yield_ties": ytw_tie_notes,
        "deterministic_failures": det_failures,
        "mc_checks_total": len(mc_checks),
        "mc_checks_failed": len(mc_failures),
        "mc_max_z_score": max((c["z_score"] for c in mc_checks if c["z_score"] is not None), default=0.0),
        "mc_failures": mc_failures,
        "raroc_mc_scale_crosscheck": raroc_mc_scale,
        "external_crosschecks": external_crosschecks,
        "timings": {
            "rust_threads": rust_scale_bench["threads"],
            "parity_paths": args.parity_paths,
            "scale_paths": args.scale_paths,
            "parity_rust_ms": rs_parity_ms,
            "parity_python_ms": py_parity_ms,
            "parity_speedup": py_parity_ms / rs_parity_ms if rs_parity_ms > 0 else None,
            "scale_rust_cold_ms": rust_scale_bench["cold_ms"],
            "scale_rust_median_ms": rs_scale_ms,
            "scale_rust_paths_per_sec": rust_scale_bench["paths_per_sec"],
            "scale_rust_1t_cold_ms": rust_scale_1t_bench["cold_ms"],
            "scale_rust_1t_median_ms": rs_scale_1t_ms,
            "scale_rust_1t_paths_per_sec": rust_scale_1t_bench["paths_per_sec"],
            "scale_python_cold_ms": py_data["scale_bench"]["cold_ms"],
            "scale_python_median_ms": py_scale_ms,
            "scale_python_paths_per_sec": py_data["scale_bench"]["paths_per_sec"],
            "scale_speedup": py_scale_ms / rs_scale_ms if rs_scale_ms > 0 else None,
            "scale_speedup_1t": py_scale_ms / rs_scale_1t_ms if rs_scale_1t_ms > 0 else None,
            "python_peak_rss_mb": py_data["peak_rss_mb"],
        },
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
