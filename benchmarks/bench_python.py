#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy benchmark & parity oracle for loanprice-rs.

Implements the mathematical specification in `docs/MATH_SPEC.md` independently
using NumPy, SciPy (`brentq`, `ndtr`, `ndtri`), and Python stdlib:
  - Par-to-zero curve bootstrapping (log-linear discount interpolation)
  - Federal Reserve Z.1 securitization empirical calibration
  - Canonical $500M 5-debt + equity (AAA/AA/A/BBB/BB/Equity) 360-month CLO/RMBS
    collateral pool & waterfall (PSA/SMM, SDA/MDR, 6-month LGD recovery lag,
    reserve account, OC/IC exact algebraic diversion cures, turbo amortization,
    10% clean-up call)
  - WAL, IRR/EIR (periodic, nominal, BEY, EAR), Macaulay/Modified Duration,
    Analytic Convexity, DV01, Z-spread, and Yield-to-Worst (YTW)
  - OC/IC diversion trigger & premium senior YTW stress test
  - Basel II/III IRB ASRF & RAROC/EVA analytic hurdle pricing
  - Vectorized multi-path Hull-White 1F Monte Carlo CLO/RMBS waterfall + OAS
  - Vectorized multi-path Vasicek + Frye-Jacobs LGD stochastic RAROC hurdle solver

Usage:
    python benchmarks/bench_python.py [--parity-input ...] [--scale-input ...]
        [--parity-paths 1000] [--scale-paths 10000] [--runs 3] [--seed 42]
        [--output benchmarks/python_results.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARITY_CSV = REPO_ROOT / "benchmarks" / "data" / "parity.csv"
DEFAULT_SCALE_CSV = REPO_ROOT / "benchmarks" / "data" / "scale.csv"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "python_results.json"

# Canonical UST par quotes matching loanprice-cli canonical_ust_quotes()
CANONICAL_UST_QUOTES: list[tuple[float, float, int]] = [
    (0.25, 0.0439, 2),
    (0.50, 0.0458, 2),
    (1.00, 0.0469, 2),
    (2.00, 0.0472, 2),
    (5.00, 0.0470, 2),
    (10.00, 0.0486, 2),
    (30.00, 0.0524, 2),
]


@dataclass(frozen=True)
class TrancheDef:
    name: str
    initial_balance: float
    coupon_type: str  # "fixed", "floating", "equity"
    rate_or_spread: float
    floor: float
    cap: float | None
    deferrable: bool
    issue_price: float


@dataclass(frozen=True)
class CoverageTestDef:
    name: str
    test_type: str  # "oc" or "ic"
    tested_tranche_index: int
    trigger_ratio: float
    haircut: float


@dataclass(frozen=True)
class DealDef:
    name: str
    initial_balance: float
    pool_coupon_type: str  # "fixed" or "floating"
    pool_rate_or_spread: float
    pool_floor: float
    pool_cap: float | None
    servicing_fee_rate: float
    trustee_fee_rate: float
    term_months: int
    seasoning_months: int
    amortization: str  # "level_pay" or "bullet"
    prepay_type: str  # "psa" or "constant"
    psa_mult: float
    psa_ramp: int
    psa_peak: float
    default_type: str  # "sda" or "constant"
    default_param: float
    lgd: float
    lag_months: int
    tranches: tuple[TrancheDef, ...]
    coverage_tests: tuple[CoverageTestDef, ...]
    turbo_enabled: bool
    turbo_start_month: int
    turbo_targets: tuple[int, ...]
    turbo_share: float
    turbo_on_breach_only: bool
    reserve_initial: float | None
    reserve_target: float
    reserve_factor: float
    cleanup_call_factor: float | None
    optional_redemption_month: int | None
    call_price_factor: float = 1.0


def canonical_clo_500m_deal() -> DealDef:
    return DealDef(
        name="Canonical $500M 5-Tranche CLO/RMBS Benchmark",
        initial_balance=500_000_000.0,
        pool_coupon_type="floating",
        pool_rate_or_spread=0.0375,
        pool_floor=0.0500,
        pool_cap=0.1400,
        servicing_fee_rate=0.0025,
        trustee_fee_rate=0.0005,
        term_months=360,
        seasoning_months=0,
        amortization="level_pay",
        prepay_type="psa",
        psa_mult=1.5,
        psa_ramp=30,
        psa_peak=0.06,
        default_type="sda",
        default_param=1.5,
        lgd=0.40,
        lag_months=6,
        tranches=(
            TrancheDef("AAA", 315_000_000.0, "floating", 0.0135, 0.0135, None, False, 1.0),
            TrancheDef("AA", 60_000_000.0, "floating", 0.0185, 0.0185, None, False, 1.0),
            TrancheDef("A", 35_000_000.0, "floating", 0.0250, 0.0250, None, True, 1.0),
            TrancheDef("BBB", 30_000_000.0, "floating", 0.0365, 0.0365, None, True, 1.0),
            TrancheDef("BB", 20_000_000.0, "floating", 0.0650, 0.0650, None, True, 0.98),
            TrancheDef("Equity", 40_000_000.0, "equity", 0.0, 0.0, None, False, 0.95),
        ),
        coverage_tests=(
            CoverageTestDef("Class AA OC Test", "oc", 1, 1.22, 1.0),
            CoverageTestDef("Class AA IC Test", "ic", 1, 1.20, 1.0),
            CoverageTestDef("Class BBB OC Test", "oc", 3, 1.08, 1.0),
            CoverageTestDef("Class BB OC Test", "oc", 4, 1.04, 1.0),
        ),
        turbo_enabled=True,
        turbo_start_month=61,
        turbo_targets=(4, 3),
        turbo_share=0.50,
        turbo_on_breach_only=False,
        reserve_initial=2_500_000.0,
        reserve_target=1_000_000.0,
        reserve_factor=0.005,
        cleanup_call_factor=0.10,
        optional_redemption_month=24,
        call_price_factor=1.0,
    )


def oc_ic_stress_deal() -> DealDef:
    return DealDef(
        name="OC/IC Cure Verification Deal",
        initial_balance=100_000_000.0,
        pool_coupon_type="fixed",
        pool_rate_or_spread=0.12,
        pool_floor=0.0,
        pool_cap=None,
        servicing_fee_rate=0.0025,
        trustee_fee_rate=0.0005,
        term_months=60,
        seasoning_months=0,
        amortization="bullet",
        prepay_type="constant",
        psa_mult=0.0,
        psa_ramp=30,
        psa_peak=0.06,
        default_type="constant",
        default_param=0.05,
        lgd=0.60,
        lag_months=0,
        tranches=(
            TrancheDef("Senior", 80_000_000.0, "fixed", 0.05, 0.0, None, False, 1.0),
            TrancheDef("Mezz", 15_000_000.0, "fixed", 0.08, 0.0, None, True, 1.0),
            TrancheDef("Equity", 5_000_000.0, "equity", 0.0, 0.0, None, False, 1.0),
        ),
        coverage_tests=(
            CoverageTestDef("Senior OC", "oc", 0, 1.255, 1.0),
            CoverageTestDef("Senior IC", "ic", 0, 3.00, 1.0),
        ),
        turbo_enabled=False,
        turbo_start_month=1,
        turbo_targets=(),
        turbo_share=0.0,
        turbo_on_breach_only=False,
        reserve_initial=None,
        reserve_target=0.0,
        reserve_factor=0.0,
        cleanup_call_factor=None,
        optional_redemption_month=12,
        call_price_factor=1.0,
    )


@dataclass(frozen=True)
class LoanSpec:
    drawn_principal: float
    undrawn_commitment: float
    ccf: float
    coupon_rate: float
    maturity_years: float
    origination_fee_rate: float
    commitment_fee_rate: float
    transaction_cost: float
    funding_rate: float
    operating_cost_rate: float
    fixed_operating_cost: float
    pd: float
    lgd: float
    capital_return_rate: float
    tax_rate: float
    hurdle_rate: float
    confidence_level: float

    @property
    def ead(self) -> float:
        return self.drawn_principal + self.ccf * self.undrawn_commitment


def canonical_loan_spec(funding_rate: float, capital_return_rate: float) -> LoanSpec:
    return LoanSpec(
        drawn_principal=10_000_000.0,
        undrawn_commitment=2_000_000.0,
        ccf=0.50,
        coupon_rate=funding_rate + 0.028,
        maturity_years=3.0,
        origination_fee_rate=0.0050,
        commitment_fee_rate=0.0025,
        transaction_cost=15_000.0,
        funding_rate=funding_rate,
        operating_cost_rate=0.0035,
        fixed_operating_cost=12_000.0,
        pd=0.015,
        lgd=0.45,
        capital_return_rate=capital_return_rate,
        tax_rate=0.21,
        hurdle_rate=0.15,
        confidence_level=0.999,
    )


# ---------------------------------------------------------------------------
# Zero-Curve Bootstrapping (Log-Linear Discount Interpolation)
# ---------------------------------------------------------------------------

class LogLinearZeroCurve:
    def __init__(self, times: np.ndarray, zero_rates: np.ndarray, dfs: np.ndarray) -> None:
        self.times = times
        self.zero_rates = zero_rates
        self.discount_factors = dfs
        self.ln_dfs = np.log(dfs)

    def log_discount(self, t: float) -> float:
        if t <= self.times[0]:
            return -float(self.zero_rates[0]) * t
        if t >= self.times[-1]:
            return -float(self.zero_rates[-1]) * t
        seg = int(np.searchsorted(self.times, t, side="right")) - 1
        seg = max(0, min(seg, len(self.times) - 2))
        w = (t - float(self.times[seg])) / (float(self.times[seg + 1]) - float(self.times[seg]))
        return (1.0 - w) * float(self.ln_dfs[seg]) + w * float(self.ln_dfs[seg + 1])

    def discount_factor(self, t: float) -> float:
        return 1.0 if t == 0.0 else math.exp(self.log_discount(t))

    def zero_rate(self, t: float) -> float:
        return -self.log_discount(t) / t

    def monthly_discount_factors(self, n_months: int) -> np.ndarray:
        ts = np.arange(1, n_months + 1, dtype=np.float64) / 12.0
        ln_d = np.interp(ts, self.times, self.ln_dfs)
        low = ts <= self.times[0]
        high = ts >= self.times[-1]
        ln_d[low] = -self.zero_rates[0] * ts[low]
        ln_d[high] = -self.zero_rates[-1] * ts[high]
        return np.exp(ln_d)

    def forward_grid(self, dt: float, horizon: int) -> np.ndarray:
        ts = np.arange(1, horizon + 1, dtype=np.float64) * dt
        ln_d = np.interp(ts, self.times, self.ln_dfs)
        low = ts <= self.times[0]
        high = ts >= self.times[-1]
        ln_d[low] = -self.zero_rates[0] * ts[low]
        ln_d[high] = -self.zero_rates[-1] * ts[high]
        prev = np.empty_like(ln_d)
        prev[0] = 0.0
        prev[1:] = ln_d[:-1]
        return -(ln_d - prev) / dt


def _eval_log_linear_df(times: list[float], dfs: list[float], t: float) -> float:
    if t <= 0.0:
        return 1.0
    if t <= times[0]:
        z0 = -math.log(dfs[0]) / times[0]
        return math.exp(-z0 * t)
    if t >= times[-1]:
        zl = -math.log(dfs[-1]) / times[-1]
        return math.exp(-zl * t)
    # Locate segment
    seg = 0
    for i in range(len(times) - 1):
        if times[i] <= t <= times[i + 1]:
            seg = i
            break
    w = (t - times[seg]) / (times[seg + 1] - times[seg])
    return math.exp((1.0 - w) * math.log(dfs[seg]) + w * math.log(dfs[seg + 1]))


def bootstrap_par_curve(quotes: list[tuple[float, float, int]]) -> LogLinearZeroCurve:
    times: list[float] = []
    zeros: list[float] = []
    dfs: list[float] = []
    for t_i, y_i, freq in quotes:
        step = 1.0 / freq
        if t_i <= step + 1e-12:
            d_i = math.exp(-freq * t_i * math.log1p(y_i / freq))
        else:
            pay_dates: list[float] = []
            u = t_i
            while u > 1e-9:
                pay_dates.append(u)
                u -= step
            pay_dates.reverse()
            coupons: list[float] = []
            prev_u = 0.0
            for du in pay_dates:
                coupons.append(y_i * (du - prev_u))
                prev_u = du
            c_final = coupons[-1]
            t_prev = times[-1] if times else 0.0
            d_prev = dfs[-1] if dfs else 1.0
            known_sum = 0.0
            unknown: list[tuple[float, float]] = []
            for du, cu in zip(pay_dates[:-1], coupons[:-1]):
                if du <= t_prev + 1e-12 and times:
                    known_sum += cu * _eval_log_linear_df(times, dfs, du)
                else:
                    unknown.append(((du - t_prev) / (t_i - t_prev), cu))
            if not unknown:
                d_i = (1.0 - known_sum) / (1.0 + c_final)
            else:
                def obj(
                    d: float,
                    _known: float = known_sum,
                    _cf: float = c_final,
                    _unk: tuple[tuple[float, float], ...] = tuple(unknown),
                    _dp: float = d_prev,
                ) -> float:
                    val = _known - 1.0 + (1.0 + _cf) * d
                    for w, cu in _unk:
                        val += cu * (_dp ** (1.0 - w)) * (d ** w)
                    return val

                d_i = float(
                    brentq(
                        obj,
                        1e-15,
                        max(d_prev * 2.5, 2.0),
                        xtol=1e-15,
                        rtol=4.0 * float(np.finfo(float).eps),
                    )
                )
        times.append(t_i)
        dfs.append(d_i)
        zeros.append(-math.log(d_i) / t_i)
    return LogLinearZeroCurve(
        np.asarray(times, dtype=np.float64),
        np.asarray(zeros, dtype=np.float64),
        np.asarray(dfs, dtype=np.float64),
    )


def max_par_repricing_error(curve: LogLinearZeroCurve, quotes: list[tuple[float, float, int]]) -> float:
    err = 0.0
    for t_i, y_i, freq in quotes:
        if t_i > 0.5:
            n_c = round(t_i * freq)
            c_half = y_i / freq
            pv = 0.0
            for k in range(1, n_c + 1):
                cf = (1.0 + c_half) if k == n_c else c_half
                pv += cf * curve.discount_factor(k / freq)
            err = max(err, abs(pv - 1.0))
    return err


# ---------------------------------------------------------------------------
# Securitization Z.1 Empirical Calibration
# ---------------------------------------------------------------------------

def calibrate_securitization_csv(path: Path) -> dict[str, Any]:
    latest_date = ""
    latest_by_series: dict[str, tuple[str, float]] = {}
    rmbs_rows: list[tuple[str, float]] = []
    row_count = 0
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            row_count += 1
            sid = row["series_id"].strip()
            dt = row["date"].strip()
            val = float(row["value"].strip())
            latest_date = max(latest_date, dt)
            prev = latest_by_series.get(sid)
            if prev is None or dt >= prev[0]:
                latest_by_series[sid] = (dt, val)
            if sid == "BOGZ1FL673065105Q" and val > 0.0:
                rmbs_rows.append((dt, val))

    rmbs_rows.sort(key=lambda x: x[0])
    vals = np.array([v for _, v in rmbs_rows], dtype=np.float64)
    if len(vals) >= 3:
        log_rets = np.log(vals[1:] / vals[:-1])
        q_vol_ann = float(np.std(log_rets, ddof=1) * 2.0)
    else:
        q_vol_ann = 0.10

    private_rmbs = latest_by_series.get("BOGZ1FL673065105Q", ("", 597_125.0))[1]
    private_total = latest_by_series.get("BOGZ1FL673065005Q", ("", 1_211_183.0))[1]
    abs_liab = latest_by_series.get("IABSDSL", ("", 2_010_595.0))[1]
    share = max(0.0, min(1.0, private_rmbs / private_total)) if private_total > 0.0 else 0.50
    prepay_vol = max(0.05, min(0.25, q_vol_ann))
    return {
        "row_count": row_count,
        "latest_date": latest_date,
        "private_rmbs_millions": private_rmbs,
        "private_total_mortgages_millions": private_total,
        "abs_liabilities_millions": abs_liab,
        "private_rmbs_share": share,
        "calibrated_prepay_shock_vol": prepay_vol,
    }


# ---------------------------------------------------------------------------
# Prepayment / Default / Coupon Helpers
# ---------------------------------------------------------------------------

def cpr_to_smm(cpr: float) -> float:
    return -math.expm1(math.log1p(-cpr) / 12.0)


def cpr_to_smm_arr(cpr: np.ndarray) -> np.ndarray:
    return -np.expm1(np.log1p(-cpr) / 12.0)


def psa_cpr(seasoning_month: int, mult: float, ramp: int, peak: float) -> float:
    return min(mult * peak * min(seasoning_month / ramp, 1.0), 1.0 - 1e-12)


def sda_cdr(seasoning_month: int, mult: float) -> float:
    if seasoning_month <= 30:
        base = 0.0002 * seasoning_month
    elif seasoning_month <= 60:
        base = 0.0060
    elif seasoning_month <= 120:
        base = 0.0060 - 0.000095 * (seasoning_month - 60)
    else:
        base = 0.0003
    return min(mult * base, 1.0 - 1e-12)


def pool_wac(deal: DealDef, idx_rate: float) -> float:
    if deal.pool_coupon_type == "fixed":
        return deal.pool_rate_or_spread
    rate = max(idx_rate + deal.pool_rate_or_spread, deal.pool_floor)
    if deal.pool_cap is not None:
        rate = min(rate, deal.pool_cap)
    return max(rate, 0.0)


def tranche_coupon(tr: TrancheDef, idx_rate: float) -> float:
    if tr.coupon_type == "equity":
        return 0.0
    if tr.coupon_type == "fixed":
        return tr.rate_or_spread
    rate = max(idx_rate + tr.rate_or_spread, tr.floor)
    if tr.cap is not None:
        rate = min(rate, tr.cap)
    return max(rate, 0.0)


def _tests_by_tranche(deal: DealDef) -> list[list[tuple[int, CoverageTestDef]]]:
    m = len(deal.tranches)
    grouped: list[list[tuple[int, CoverageTestDef]]] = [[] for _ in range(m)]
    for j in range(m):
        for idx, t in enumerate(deal.coverage_tests):
            if t.tested_tranche_index == j and t.test_type == "oc":
                grouped[j].append((idx, t))
        for idx, t in enumerate(deal.coverage_tests):
            if t.tested_tranche_index == j and t.test_type == "ic":
                grouped[j].append((idx, t))
    return grouped


# ---------------------------------------------------------------------------
# Deterministic Collateral + Waterfall Engine
# ---------------------------------------------------------------------------

def run_deterministic_waterfall(
    deal: DealDef,
    index_rate: float,
    forced_call_month: int | None = None,
) -> dict[str, Any]:
    term = deal.term_months
    lag = deal.lag_months
    t_end = term + lag
    m = len(deal.tranches)
    equity_idx = next((i for i, t in enumerate(deal.tranches) if t.coupon_type == "equity"), None)
    num_rated = equity_idx if equity_idx is not None else m
    grouped_tests = _tests_by_tranche(deal)

    sched_par = [0.0] * (term + lag + 2)
    sched_rec = [0.0] * (term + lag + 2)
    sched_loss = [0.0] * (term + lag + 2)

    raw_periods: list[dict[str, float]] = []
    bal = deal.initial_balance
    cum_dep = 0.0
    for period in range(1, t_end + 1):
        age = deal.seasoning_months + period
        beg = bal
        if period <= term and beg > 0.0:
            wac = pool_wac(deal, index_rate)
            wac_m = wac / 12.0
            if deal.default_type == "sda":
                mdr = cpr_to_smm(sda_cdr(age, deal.default_param))
            else:
                mdr = cpr_to_smm(deal.default_param)
            if deal.prepay_type == "psa":
                smm = cpr_to_smm(psa_cpr(age, deal.psa_mult, deal.psa_ramp, deal.psa_peak))
            else:
                smm = cpr_to_smm(deal.psa_mult)
            d_amt = beg * mdr
            surv = max(beg - d_amt, 0.0)
            settle = period + lag
            sched_par[settle] += d_amt
            sched_rec[settle] += d_amt * (1.0 - deal.lgd)
            sched_loss[settle] += d_amt * deal.lgd
            gross_int = surv * wac_m
            serv_fee = beg * (deal.servicing_fee_rate / 12.0)
            trust_fee = beg * (deal.trustee_fee_rate / 12.0)
            rem_n = term - period + 1
            if period == term:
                sched_p = surv
            elif deal.amortization == "bullet":
                sched_p = 0.0
            elif wac_m > 0.0:
                sched_p = min(surv * (wac_m / math.expm1(rem_n * math.log1p(wac_m))), surv)
            else:
                sched_p = surv / rem_n
            prep_p = max(surv - sched_p, 0.0) * smm if period < term else 0.0
            cum_dep += d_amt + sched_p + prep_p
            end_b = 0.0 if period == term else max(deal.initial_balance - cum_dep, 0.0)
        else:
            smm = mdr = d_amt = surv = gross_int = serv_fee = trust_fee = sched_p = prep_p = end_b = 0.0

        rec_in = sched_rec[period]
        loss_in = sched_loss[period]
        pipe_par = math.fsum(sched_par[period + 1 : min(period + lag, len(sched_par) - 1) + 1])
        pipe_rec = math.fsum(sched_rec[period + 1 : min(period + lag, len(sched_rec) - 1) + 1])
        raw_periods.append({
            "period": period,
            "beginning_balance": beg,
            "smm": smm,
            "mdr": mdr,
            "default_amount": d_amt,
            "gross_interest": gross_int,
            "servicing_fee": serv_fee,
            "trustee_fee": trust_fee,
            "scheduled_principal": sched_p,
            "prepayment_principal": prep_p,
            "recovery_inflow": rec_in,
            "realized_loss": loss_in,
            "total_principal_proceeds": sched_p + prep_p + rec_in,
            "ending_balance": end_b,
            "pipeline_default_par": pipe_par,
            "pipeline_expected_recovery": pipe_rec,
        })
        bal = end_b

    init_bal = [t.initial_balance for t in deal.tranches]
    cur_bal = init_bal.copy()
    cum_prin = [0.0] * m
    cur_pik = [0.0] * m
    reserve_bal = deal.reserve_initial if deal.reserve_initial is not None else 0.0

    tranche_cf = [[] for _ in range(m)]
    tranche_prin = [[] for _ in range(m)]
    tranche_int = [[] for _ in range(m)]
    realized_periods: list[dict[str, float]] = []

    num_tests = len(deal.coverage_tests)
    first_breach: list[int | None] = [None] * num_tests
    breach_counts = [0] * num_tests
    oc_p1: dict[str, float] | None = None
    call_month: int | None = None
    max_imb = 0.0
    total_sources_all = 0.0
    total_uses_all = 0.0
    prev_pipe_par = 0.0
    prev_pipe_rec = 0.0

    for p_idx, raw_p in enumerate(raw_periods):
        period = int(raw_p["period"])
        if forced_call_month is not None:
            triggered = period == forced_call_month
        elif deal.cleanup_call_factor is not None:
            triggered = (
                period > 1
                and raw_p["beginning_balance"] > 0.0
                and (raw_p["beginning_balance"] / deal.initial_balance) <= deal.cleanup_call_factor
            )
        else:
            triggered = False

        if triggered:
            call_month = period
            beg = raw_p["beginning_balance"]
            wac = pool_wac(deal, index_rate)
            sched_p = beg * deal.call_price_factor
            rec_in = prev_pipe_rec
            p = {
                "period": period,
                "beginning_balance": beg,
                "smm": 0.0,
                "mdr": 0.0,
                "default_amount": 0.0,
                "gross_interest": beg * (wac / 12.0),
                "servicing_fee": beg * (deal.servicing_fee_rate / 12.0),
                "trustee_fee": beg * (deal.trustee_fee_rate / 12.0),
                "scheduled_principal": sched_p,
                "prepayment_principal": 0.0,
                "recovery_inflow": rec_in,
                "realized_loss": max(prev_pipe_par - rec_in, 0.0),
                "total_principal_proceeds": sched_p + rec_in,
                "ending_balance": 0.0,
                "pipeline_default_par": 0.0,
                "pipeline_expected_recovery": 0.0,
            }
        else:
            p = raw_p
        realized_periods.append(p)

        beg_bal = cur_bal.copy()
        beg_pik = cur_pik.copy()
        m_coupons = [tranche_coupon(t, index_rate) / 12.0 for t in deal.tranches]
        int_paid = [0.0] * m
        pik_paid = [0.0] * m
        unpaid_sen = [0.0] * m
        reg_prin = [0.0] * m
        div_prin = [0.0] * m
        turbo_prin = [0.0] * m

        i_rem = p["gross_interest"]
        res_draw = 0.0
        res_dep = 0.0
        is_last = triggered or (p_idx + 1 == len(raw_periods))
        if deal.reserve_initial is not None:
            res_target = 0.0 if (is_last or p["ending_balance"] <= 1e-12) else max(
                deal.reserve_target, deal.reserve_factor * p["ending_balance"]
            )
            if reserve_bal > res_target:
                rel = reserve_bal - res_target
                reserve_bal -= rel
                res_draw += rel
                i_rem += rel
        else:
            res_target = 0.0

        total_fees = p["trustee_fee"] + p["servicing_fee"]
        if i_rem < total_fees and reserve_bal > 0.0:
            draw = min(total_fees - i_rem, reserve_bal)
            reserve_bal -= draw
            res_draw += draw
            i_rem += draw
        admin_paid = min(max(i_rem, 0.0), p["trustee_fee"])
        i_rem -= admin_paid
        serv_paid = min(max(i_rem, 0.0), p["servicing_fee"])
        i_rem -= serv_paid
        fees_paid = admin_paid + serv_paid
        unpaid_fee = max(total_fees - fees_paid, 0.0)

        any_breached = False
        for j in range(num_rated):
            tr = deal.tranches[j]
            due = (beg_bal[j] + beg_pik[j]) * m_coupons[j]
            if not tr.deferrable and i_rem < due and reserve_bal > 0.0:
                draw = min(due - i_rem, reserve_bal)
                reserve_bal -= draw
                res_draw += draw
                i_rem += draw
            paid = min(max(i_rem, 0.0), due)
            i_rem -= paid
            int_paid[j] += paid
            shortfall = max(due - paid, 0.0)
            if shortfall > 0.0:
                if tr.deferrable:
                    cur_pik[j] += shortfall
                else:
                    unpaid_sen[j] += shortfall

            if tr.deferrable and beg_pik[j] > 0.0 and i_rem > 0.0:
                cure_pik = min(i_rem, beg_pik[j], cur_pik[j])
                i_rem -= cure_pik
                cur_pik[j] -= cure_pik
                pik_paid[j] += cure_pik

            for test_idx, test in grouped_tests[j]:
                if test.test_type == "oc":
                    num = p["ending_balance"] + p["total_principal_proceeds"] + test.haircut * p["pipeline_expected_recovery"]
                    den = math.fsum(cur_bal[u] + cur_pik[u] for u in range(j + 1))
                    if den <= 1e-15:
                        ratio, breached, req, applied = math.inf, False, 0.0, 0.0
                    else:
                        ratio = num / den
                        if ratio < test.trigger_ratio:
                            req = max(0.0, den - num / test.trigger_ratio)
                            budget = min(max(i_rem, 0.0), req, den)
                            rem = budget
                            for u in range(j + 1):
                                if rem <= 0.0:
                                    break
                                if cur_pik[u] > 0.0:
                                    dp = min(rem, cur_pik[u])
                                    cur_pik[u] -= dp
                                    pik_paid[u] += dp
                                    rem -= dp
                                if rem > 0.0 and cur_bal[u] > 0.0:
                                    dn = min(rem, cur_bal[u])
                                    cum_prin[u] += dn
                                    cur_bal[u] = max(init_bal[u] - cum_prin[u], 0.0)
                                    div_prin[u] += dn
                                    rem -= dn
                            applied = budget - rem
                            i_rem -= applied
                            breached = True
                        else:
                            breached, req, applied = False, 0.0, 0.0
                    if period == 1 and test_idx == 0 and oc_p1 is None:
                        oc_p1 = {
                            "numerator": num,
                            "denominator": den,
                            "ratio": ratio,
                            "cure_required": req,
                            "diverted_interest": applied,
                            "post_cure_ratio": num / (den - applied) if den > applied else math.inf,
                        }
                else:
                    num = max(p["gross_interest"] - p["servicing_fee"] - p["trustee_fee"], 0.0)
                    den = math.fsum((cur_bal[u] + cur_pik[u]) * m_coupons[u] for u in range(j + 1))
                    if den <= 1e-15:
                        ratio, breached, req, applied = math.inf, False, 0.0, 0.0
                    else:
                        ratio = num / den
                        if ratio < test.trigger_ratio:
                            delta_i = max(0.0, den - num / test.trigger_ratio)
                            req = 0.0
                            for u in range(j + 1):
                                cu = m_coupons[u]
                                carry = cur_bal[u] + cur_pik[u]
                                if cu > 0.0 and carry > 0.0 and delta_i > 0.0:
                                    xu = min(carry, delta_i / cu)
                                    req += xu
                                    delta_i = max(0.0, delta_i - cu * xu)
                            budget = min(max(i_rem, 0.0), req)
                            rem = budget
                            for u in range(j + 1):
                                if rem <= 0.0:
                                    break
                                if cur_pik[u] > 0.0:
                                    dp = min(rem, cur_pik[u])
                                    cur_pik[u] -= dp
                                    pik_paid[u] += dp
                                    rem -= dp
                                if rem > 0.0 and cur_bal[u] > 0.0:
                                    dn = min(rem, cur_bal[u])
                                    cum_prin[u] += dn
                                    cur_bal[u] = max(init_bal[u] - cum_prin[u], 0.0)
                                    div_prin[u] += dn
                                    rem -= dn
                            applied = budget - rem
                            i_rem -= applied
                            breached = True
                        else:
                            breached, req, applied = False, 0.0, 0.0

                if breached:
                    any_breached = True
                    breach_counts[test_idx] += 1
                    if first_breach[test_idx] is None:
                        first_breach[test_idx] = period

        if deal.reserve_initial is not None and reserve_bal < res_target and i_rem > 0.0:
            dep = min(i_rem, res_target - reserve_bal)
            reserve_bal += dep
            res_dep += dep
            i_rem -= dep

        if (
            deal.turbo_enabled
            and period >= deal.turbo_start_month
            and i_rem > 0.0
            and (not deal.turbo_on_breach_only or any_breached)
        ):
            t_budget = deal.turbo_share * i_rem
            t_rem = t_budget
            for tidx in deal.turbo_targets:
                if t_rem <= 0.0:
                    break
                if tidx >= num_rated:
                    continue
                if cur_pik[tidx] > 0.0:
                    dp = min(t_rem, cur_pik[tidx])
                    cur_pik[tidx] -= dp
                    pik_paid[tidx] += dp
                    t_rem -= dp
                if t_rem > 0.0 and cur_bal[tidx] > 0.0:
                    dn = min(t_rem, cur_bal[tidx])
                    cum_prin[tidx] += dn
                    cur_bal[tidx] = max(init_bal[tidx] - cum_prin[tidx], 0.0)
                    turbo_prin[tidx] += dn
                    t_rem -= dn
            i_rem -= (t_budget - t_rem)

        unalloc = 0.0
        if equity_idx is not None:
            int_paid[equity_idx] += max(i_rem, 0.0)
        else:
            unalloc += max(i_rem, 0.0)

        p_rem = p["total_principal_proceeds"]
        if unpaid_fee > 0.0 and p_rem > 0.0:
            cure = min(p_rem, unpaid_fee)
            p_rem -= cure
            fees_paid += cure
        for j in range(num_rated):
            if unpaid_sen[j] > 0.0 and p_rem > 0.0:
                cure = min(p_rem, unpaid_sen[j])
                p_rem -= cure
                int_paid[j] += cure
                unpaid_sen[j] -= cure
        for j in range(num_rated):
            if p_rem <= 0.0:
                break
            if cur_pik[j] > 0.0:
                dp = min(p_rem, cur_pik[j])
                cur_pik[j] -= dp
                pik_paid[j] += dp
                p_rem -= dp
            if p_rem > 0.0 and cur_bal[j] > 0.0:
                dn = min(p_rem, cur_bal[j])
                cum_prin[j] += dn
                cur_bal[j] = max(init_bal[j] - cum_prin[j], 0.0)
                reg_prin[j] += dn
                p_rem -= dn
        if equity_idx is not None:
            ptail = max(p_rem, 0.0)
            reg_prin[equity_idx] += ptail
            cum_prin[equity_idx] += ptail
            cur_bal[equity_idx] = max(init_bal[equity_idx] - cum_prin[equity_idx], 0.0)
        else:
            unalloc += max(p_rem, 0.0)

        sources = p["gross_interest"] + p["total_principal_proceeds"] + res_draw
        uses = fees_paid + res_dep + unalloc
        for j in range(m):
            cf = int_paid[j] + pik_paid[j] + reg_prin[j] + div_prin[j] + turbo_prin[j]
            prin = reg_prin[j] + div_prin[j] + turbo_prin[j]
            uses += cf
            tranche_cf[j].append(cf)
            tranche_prin[j].append(prin)
            tranche_int[j].append(int_paid[j] + pik_paid[j])
        max_imb = max(max_imb, abs(sources - uses))
        total_sources_all += sources
        total_uses_all += uses

        prev_pipe_par = p["pipeline_default_par"]
        prev_pipe_rec = p["pipeline_expected_recovery"]
        if triggered:
            break

    total_int = math.fsum(p["gross_interest"] for p in realized_periods)
    total_sched = math.fsum(p["scheduled_principal"] for p in realized_periods)
    total_prep = math.fsum(p["prepayment_principal"] for p in realized_periods)
    total_def = math.fsum(p["default_amount"] for p in realized_periods)
    total_rec = math.fsum(p["recovery_inflow"] for p in realized_periods)
    total_loss = math.fsum(p["realized_loss"] for p in realized_periods)
    end_b = realized_periods[-1]["ending_balance"]
    end_q = realized_periods[-1]["pipeline_default_par"]
    cons_err = abs(deal.initial_balance - (end_b + end_q + total_sched + total_prep + total_rec + total_loss))

    return {
        "periods": realized_periods,
        "tranche_cf": [np.asarray(x, dtype=np.float64) for x in tranche_cf],
        "tranche_prin": [np.asarray(x, dtype=np.float64) for x in tranche_prin],
        "tranche_int": [np.asarray(x, dtype=np.float64) for x in tranche_int],
        "ending_balances": cur_bal,
        "first_breach_period": first_breach,
        "breach_counts": breach_counts,
        "call_executed_month": call_month,
        "max_period_imbalance": max_imb,
        "total_sources_minus_uses": total_sources_all - total_uses_all,
        "total_interest": total_int,
        "total_scheduled_principal": total_sched,
        "total_prepayments": total_prep,
        "total_defaults": total_def,
        "total_recoveries": total_rec,
        "total_realized_losses": total_loss,
        "balance_conservation_error": cons_err,
        "oc_p1": oc_p1,
    }


# ---------------------------------------------------------------------------
# Fixed-Income Analytics: IRR, WAL, Duration/Convexity, Z-Spread, YTW
# ---------------------------------------------------------------------------

def solve_irr(initial_outflow: float, cfs: np.ndarray) -> dict[str, float]:
    t = np.arange(1, len(cfs) + 1, dtype=np.float64)

    def npv_u(u: float) -> float:
        return float(np.sum(cfs * np.exp(-t * u)) - initial_outflow)

    brent_rtol = 4.0 * float(np.finfo(float).eps)
    f0 = npv_u(0.0)
    if abs(f0) <= 1e-14:
        u = 0.0
    elif f0 > 0.0:
        lo, hi = 0.0, 0.01
        while npv_u(hi) > 0.0 and hi < 50.0:
            lo, hi = hi, hi * 2.0
        u = float(brentq(npv_u, lo, hi, xtol=1e-15, rtol=brent_rtol))
    else:
        u_min = -min(650.0 / len(cfs), 20.0)
        hi, lo = 0.0, max(-0.005, u_min)
        while npv_u(lo) < 0.0 and lo > u_min:
            hi, lo = lo, max(lo * 2.0, u_min)
        u = float(brentq(npv_u, lo, hi, xtol=1e-15, rtol=brent_rtol))

    r_m = math.expm1(u)
    return {
        "periodic_rate": r_m,
        "nominal_annual_rate": 12.0 * r_m,
        "bond_equivalent_yield": 2.0 * math.expm1(6.0 * u),
        "effective_annual_rate": math.expm1(12.0 * u),
        "npv_residual": npv_u(u),
    }


def solve_spread_over_dcf(dcf: np.ndarray, target_price: float) -> tuple[float, float]:
    t_yr = np.arange(1, len(dcf) + 1, dtype=np.float64) / 12.0

    def obj(s: float) -> float:
        return float(np.sum(dcf * np.exp(-s * t_yr)) - target_price)

    f0 = obj(0.0)
    if abs(f0) <= 1e-14:
        return 0.0, f0
    if f0 > 0.0:
        lo, hi = 0.0, 0.02
        while obj(hi) > 0.0 and hi < 50.0:
            lo, hi = hi, hi * 2.0
    else:
        s_min = -min(600.0 / max(len(dcf) / 12.0, 1.0), 20.0)
        hi, lo = 0.0, max(-0.02, s_min)
        while obj(lo) < 0.0 and lo > s_min:
            hi, lo = lo, max(lo * 2.0, s_min)
    s_star = float(brentq(obj, lo, hi, xtol=1e-15, rtol=4.0 * float(np.finfo(float).eps)))
    return s_star, obj(s_star)


def analyze_all_tranches(
    deal: DealDef,
    wf: dict[str, Any],
    curve: LogLinearZeroCurve,
    index_rate: float,
    candidate_calls: list[int] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # Precompute YTW waterfalls once if requested
    ytw_wfs: dict[int, dict[str, Any]] = {}
    if candidate_calls is not None:
        if wf["call_executed_month"] is not None:
            no_cleanup = DealDef(**{**deal.__dict__, "cleanup_call_factor": None})
            ytw_wfs[-1] = run_deterministic_waterfall(no_cleanup, index_rate, None)
        for cm in sorted(set(candidate_calls)):
            if 1 <= cm <= deal.term_months + deal.lag_months:
                ytw_wfs[cm] = run_deterministic_waterfall(deal, index_rate, cm)

    for j, tr in enumerate(deal.tranches):
        cfs = wf["tranche_cf"][j]
        prin = wf["tranche_prin"][j]
        t = np.arange(1, len(cfs) + 1, dtype=np.float64)
        total_prin = float(np.sum(prin))
        wal = float(np.sum((t / 12.0) * prin) / total_prin) if total_prin > 0.0 else 0.0
        price = tr.issue_price * tr.initial_balance
        irr = solve_irr(price, cfs)
        r_m = irr["periodic_rate"]
        u = math.log1p(r_m)
        pv_vec = cfs * np.exp(-t * u)
        pv_sum = float(np.sum(pv_vec))
        mac_dur = float(np.sum((t / 12.0) * pv_vec) / pv_sum)
        mod_dur = mac_dur / (1.0 + r_m)
        conv = float(np.sum((t * (t + 1.0) / 144.0) * pv_vec) / (pv_sum * (1.0 + r_m) ** 2))
        dv01 = pv_sum * mod_dur * 1e-4

        dfs = curve.monthly_discount_factors(len(cfs))
        z_s, _ = solve_spread_over_dcf(cfs * dfs, price)

        ytw_bey = ytw_ear = ytw_month = None
        if candidate_calls is not None:
            scenarios: list[tuple[int, float, float]] = []
            nat_m = wf["call_executed_month"] or len(wf["periods"])
            scenarios.append((nat_m, irr["bond_equivalent_yield"], irr["effective_annual_rate"]))
            if -1 in ytw_wfs:
                mwf = ytw_wfs[-1]
                mirr = solve_irr(price, mwf["tranche_cf"][j])
                scenarios.append((len(mwf["periods"]), mirr["bond_equivalent_yield"], mirr["effective_annual_rate"]))
            for cm, cwf in ytw_wfs.items():
                if cm < 0:
                    continue
                cirr = solve_irr(price, cwf["tranche_cf"][j])
                scenarios.append((cm, cirr["bond_equivalent_yield"], cirr["effective_annual_rate"]))
            worst = min(scenarios, key=lambda x: x[1])
            ytw_month, ytw_bey, ytw_ear = worst[0], worst[1], worst[2]

        loss = float(wf["ending_balances"][j])
        out.append({
            "name": tr.name,
            "initial_balance": tr.initial_balance,
            "wal_years": wal,
            "irr_periodic": irr["periodic_rate"],
            "irr_nominal_annual": irr["nominal_annual_rate"],
            "irr_bey": irr["bond_equivalent_yield"],
            "irr_ear": irr["effective_annual_rate"],
            "irr_npv_residual": irr["npv_residual"],
            "macaulay_duration": mac_dur,
            "modified_duration": mod_dur,
            "analytic_convexity": conv,
            "dv01": dv01,
            "z_spread_bps": z_s * 10_000.0,
            "ytw_bey": ytw_bey,
            "ytw_ear": ytw_ear,
            "ytw_worst_month": ytw_month,
            "total_interest": float(np.sum(wf["tranche_int"][j])),
            "total_principal": total_prin,
            "principal_loss": loss,
            "loss_severity": loss / tr.initial_balance,
        })
    return out


# ---------------------------------------------------------------------------
# Basel II/III IRB ASRF & RAROC Analytic Engine
# ---------------------------------------------------------------------------

def basel_asset_correlation_corp(pd_val: float) -> float:
    psi = -math.expm1(-50.0 * pd_val) / (-math.expm1(-50.0))
    return 0.12 * psi + 0.24 * (1.0 - psi)


def basel_maturity_adjustment_corp(pd_val: float, maturity_years: float) -> float:
    m = max(1.0, min(5.0, maturity_years))
    b = (0.11852 - 0.05478 * math.log(pd_val)) ** 2
    return (1.0 + (m - 2.5) * b) / (1.0 - 1.5 * b)


def basel_irb_capital(spec: LoanSpec) -> dict[str, float]:
    rho = basel_asset_correlation_corp(spec.pd)
    ma = basel_maturity_adjustment_corp(spec.pd, spec.maturity_years)
    cond_pd = float(ndtr((ndtri(spec.pd) + math.sqrt(rho) * ndtri(spec.confidence_level)) / math.sqrt(1.0 - rho)))
    k = max((spec.lgd * cond_pd - spec.pd * spec.lgd) * ma, 0.0)
    ead = spec.ead
    el = ead * spec.pd * spec.lgd
    ec = ead * k
    return {
        "ead": ead,
        "asset_correlation": rho,
        "maturity_adjustment": ma,
        "capital_ratio_k": k,
        "expected_loss": el,
        "economic_capital": ec,
        "risk_weighted_assets": 12.5 * ec,
    }


def _level_pay_beg_balances(principal: float, coupon_rate: float, horizon: int) -> np.ndarray:
    bals = np.empty(horizon, dtype=np.float64)
    bal = principal
    r_m = coupon_rate / 12.0
    for m in range(horizon):
        bals[m] = bal
        rem = horizon - m
        if m + 1 == horizon:
            prin = bal
        elif r_m > 0.0:
            prin = min(bal * (r_m / math.expm1(rem * math.log1p(r_m))), bal)
        else:
            prin = bal / rem
        bal = max(bal - prin, 0.0)
    return bals


def _loan_eir_from_bals(spec: LoanSpec, coupon_rate: float, bals: np.ndarray) -> float:
    r_m = coupon_rate / 12.0
    nxt = np.empty_like(bals)
    nxt[:-1] = bals[1:]
    nxt[-1] = 0.0
    cfs = np.maximum(bals - nxt, 0.0) + bals * r_m
    net_outflow = spec.drawn_principal * (1.0 - spec.origination_fee_rate) + spec.transaction_cost
    return solve_irr(net_outflow, cfs)["effective_annual_rate"]


def evaluate_raroc_analytic(spec: LoanSpec, coupon_override: float | None = None) -> dict[str, float]:
    c = spec.coupon_rate if coupon_override is None else coupon_override
    cap = basel_irb_capital(spec)
    int_inc = c * spec.drawn_principal
    fee_inc = spec.origination_fee_rate * spec.drawn_principal + spec.commitment_fee_rate * spec.undrawn_commitment
    cap_ret = spec.capital_return_rate * cap["economic_capital"]
    fund_cost = spec.funding_rate * spec.drawn_principal
    op_cost = spec.operating_cost_rate * cap["ead"] + spec.fixed_operating_cost
    pre_tax = int_inc + fee_inc + cap_ret - fund_cost - op_cost - cap["expected_loss"]
    post_tax = (1.0 - spec.tax_rate) * pre_tax
    ec = cap["economic_capital"]
    return {
        **cap,
        "raroc_pre_tax": pre_tax / ec,
        "raroc_after_tax": post_tax / ec,
        "eva": post_tax - spec.hurdle_rate * ec,
    }


def solve_raroc_hurdle_analytic(spec: LoanSpec) -> dict[str, Any]:
    cap = basel_irb_capital(spec)
    op_cost = spec.operating_cost_rate * cap["ead"] + spec.fixed_operating_cost
    fee_inc = spec.origination_fee_rate * spec.drawn_principal + spec.commitment_fee_rate * spec.undrawn_commitment
    req_spread = spec.hurdle_rate / (1.0 - spec.tax_rate) - spec.capital_return_rate
    c_star = spec.funding_rate + (
        op_cost + cap["expected_loss"] - fee_inc + req_spread * cap["economic_capital"]
    ) / spec.drawn_principal
    ev = evaluate_raroc_analytic(spec, c_star)
    horizon = max(1, round(spec.maturity_years * 12.0))
    bals = _level_pay_beg_balances(spec.drawn_principal, c_star, horizon)
    eir = _loan_eir_from_bals(spec, c_star, bals)
    return {
        "breakeven_coupon": c_star,
        "credit_spread_over_ftp_bps": (c_star - spec.funding_rate) * 10_000.0,
        "achieved_raroc_after_tax": ev["raroc_after_tax"],
        "eva_residual": ev["eva"],
        "eir_at_hurdle": eir,
        "iterations": 1,
        "ead": cap["ead"],
        "asset_correlation": cap["asset_correlation"],
        "maturity_adjustment": cap["maturity_adjustment"],
        "expected_loss": cap["expected_loss"],
        "economic_capital": cap["economic_capital"],
        "raroc_pre_tax": ev["raroc_pre_tax"],
        "raroc_after_tax": ev["raroc_after_tax"],
        "var_loss": None,
        "es_loss": None,
        "mc_std_error": None,
    }


# ---------------------------------------------------------------------------
# Vectorized NumPy/SciPy Monte Carlo Engines (Fair Baseline)
# ---------------------------------------------------------------------------

def _var_and_es_acerbi_tasche(losses: np.ndarray, alpha: float) -> tuple[float, float]:
    s = np.sort(losses)
    n = len(s)
    if n == 1:
        return float(s[0]), float(s[0])
    h = alpha * (n - 1)
    lo = min(math.floor(h), n - 1)
    hi = min(lo + 1, n - 1)
    g = h - lo
    var_val = (1.0 - g) * float(s[lo]) + g * float(s[hi])
    alpha_n = alpha * n
    m = min(math.floor(alpha_n), n - 1)
    bw = (m + 1) - alpha_n
    es_val = (bw * float(s[m]) + float(np.sum(s[m + 1 :]))) / (n * (1.0 - alpha))
    return var_val, es_val


def run_mc_waterfall_vectorized(
    deal: DealDef,
    curve: LogLinearZeroCurve,
    num_paths: int,
    seed: int,
    prepay_shock_vol: float,
    kappa: float = 0.15,
    sigma: float = 0.012,
    corr_rc: float = -0.25,
    corr_rp: float = -0.35,
    corr_cp: float = 0.20,
) -> dict[str, Any]:
    term = deal.term_months
    lag = deal.lag_months
    horizon = term + lag
    dt = 1.0 / 12.0
    m = len(deal.tranches)
    equity_idx = next((i for i, t in enumerate(deal.tranches) if t.coupon_type == "equity"), None)
    num_rated = equity_idx if equity_idx is not None else m
    grouped_tests = _tests_by_tranche(deal)
    num_tests = len(deal.coverage_tests)

    corr_mat = np.array(
        [
            [1.0, corr_rc, corr_rp],
            [corr_rc, 1.0, corr_cp],
            [corr_rp, corr_cp, 1.0],
        ],
        dtype=np.float64,
    )
    chol = np.linalg.cholesky(corr_mat)

    rng = np.random.default_rng(seed)
    half = (num_paths + 1) // 2
    z_half = rng.standard_normal((half, horizon, 3))
    z_all = np.empty((2 * half, horizon, 3), dtype=np.float64)
    z_all[0::2] = z_half
    z_all[1::2] = -z_half
    z_all = z_all[:num_paths]

    eps_r = chol[0, 0] * z_all[:, :, 0]
    eps_p = chol[2, 0] * z_all[:, :, 0] + chol[2, 1] * z_all[:, :, 1] + chol[2, 2] * z_all[:, :, 2]

    # Exact Hull-White 1F G1++ simulation
    fwds = curve.forward_grid(dt, horizon)
    t_grid = np.arange(1, horizon + 1, dtype=np.float64) * dt
    hw_shifts = fwds + (sigma * sigma / (2.0 * kappa * kappa)) * (1.0 - np.exp(-kappa * t_grid)) ** 2
    exp_k = math.exp(-kappa * dt)
    vol_step = sigma * math.sqrt(abs(math.expm1(-2.0 * kappa * dt)) / (2.0 * kappa))

    short_rates = np.empty((num_paths, horizon), dtype=np.float64)
    x_state = np.zeros(num_paths, dtype=np.float64)
    for t_idx in range(horizon):
        x_state = x_state * exp_k + vol_step * eps_r[:, t_idx]
        short_rates[:, t_idx] = x_state + hw_shifts[t_idx]
    discount_factors = np.exp(-np.cumsum(short_rates, axis=1) * dt)

    prepay_drift = -0.5 * prepay_shock_vol * prepay_shock_vol
    prepay_shocks = prepay_shock_vol * eps_p + prepay_drift if prepay_shock_vol > 0.0 else np.zeros((num_paths, horizon))

    # Precompute deterministic SDA MDR and base PSA CPR schedules
    mdr_sched = np.array([cpr_to_smm(sda_cdr(deal.seasoning_months + p, deal.default_param)) for p in range(1, term + 1)])
    base_cpr_sched = np.array([psa_cpr(deal.seasoning_months + p, deal.psa_mult, deal.psa_ramp, deal.psa_peak) for p in range(1, term + 1)])

    # State arrays vectorized across all N paths
    bal = np.full(num_paths, deal.initial_balance, dtype=np.float64)
    cum_dep = np.zeros(num_paths, dtype=np.float64)
    active = np.ones(num_paths, dtype=bool)
    sched_rec = np.zeros((num_paths, horizon + lag + 2), dtype=np.float64)
    prev_pipe_rec = np.zeros(num_paths, dtype=np.float64)

    init_bal = np.array([tr.initial_balance for tr in deal.tranches], dtype=np.float64)
    cur_bal = np.broadcast_to(init_bal[:, None], (m, num_paths)).copy()
    cum_prin = np.zeros((m, num_paths), dtype=np.float64)
    cur_pik = np.zeros((m, num_paths), dtype=np.float64)
    reserve_bal = np.full(num_paths, deal.reserve_initial or 0.0, dtype=np.float64)

    pv_acc = np.zeros((m, num_paths), dtype=np.float64)
    wal_num = np.zeros((m, num_paths), dtype=np.float64)
    wal_den = np.zeros((m, num_paths), dtype=np.float64)
    mean_disc_cf = np.zeros((m, horizon), dtype=np.float64)
    breach_ever = np.zeros((num_tests, num_paths), dtype=bool)

    inv_init = 1.0 / deal.initial_balance
    serv_m = deal.servicing_fee_rate / 12.0
    trust_m = deal.trustee_fee_rate / 12.0
    cleanup = deal.cleanup_call_factor
    has_res = deal.reserve_initial is not None

    for p_idx in range(horizon):
        if not np.any(active):
            break
        period = p_idx + 1
        idx_r = short_rates[:, p_idx]
        df_t = discount_factors[:, p_idx]
        beg = bal

        if cleanup is not None and period > 1:
            triggered = active & (beg > 0.0) & (beg * inv_init <= cleanup)
        else:
            triggered = np.zeros(num_paths, dtype=bool)
        normal = active & (~triggered)

        wac = np.maximum(idx_r + deal.pool_rate_or_spread, deal.pool_floor)
        if deal.pool_cap is not None:
            wac = np.minimum(wac, deal.pool_cap)
        wac_m = np.maximum(wac, 0.0) / 12.0

        gross_int = np.zeros(num_paths, dtype=np.float64)
        serv_fee = np.zeros(num_paths, dtype=np.float64)
        trust_fee = np.zeros(num_paths, dtype=np.float64)
        sched_p = np.zeros(num_paths, dtype=np.float64)
        prep_p = np.zeros(num_paths, dtype=np.float64)
        rec_in = np.zeros(num_paths, dtype=np.float64)
        end_b = np.zeros(num_paths, dtype=np.float64)
        pipe_rec = np.zeros(num_paths, dtype=np.float64)

        if period <= term:
            mask_n = normal & (beg > 0.0)
            if np.any(mask_n):
                bn = beg[mask_n]
                mdr = mdr_sched[p_idx]
                cpr = np.clip(base_cpr_sched[p_idx] * np.exp(prepay_shocks[mask_n, p_idx]), 0.0, 1.0 - 1e-12)
                smm = cpr_to_smm_arr(cpr)
                d_amt = bn * mdr
                surv = np.maximum(bn - d_amt, 0.0)
                sched_rec[mask_n, period + lag] += d_amt * (1.0 - deal.lgd)
                wm = wac_m[mask_n]
                gross_int[mask_n] = surv * wm
                serv_fee[mask_n] = bn * serv_m
                trust_fee[mask_n] = bn * trust_m
                rem_n = term - period + 1
                if period == term:
                    sp = surv
                    pp = 0.0
                    eb = 0.0
                else:
                    sp = np.where(wm > 0.0, np.minimum(surv * (wm / np.expm1(rem_n * np.log1p(wm))), surv), surv / rem_n)
                    pp = np.maximum(surv - sp, 0.0) * smm
                    cum_dep[mask_n] += d_amt + sp + pp
                    eb = np.maximum(deal.initial_balance - cum_dep[mask_n], 0.0)
                sched_p[mask_n] = sp
                prep_p[mask_n] = pp
                end_b[mask_n] = eb

        rec_in[normal] = sched_rec[normal, period]
        if lag > 0:
            end_q = min(period + lag, sched_rec.shape[1] - 1)
            pipe_rec[normal] = np.sum(sched_rec[normal, period + 1 : end_q + 1], axis=1)

        if np.any(triggered):
            bt = beg[triggered]
            gross_int[triggered] = bt * wac_m[triggered]
            serv_fee[triggered] = bt * serv_m
            trust_fee[triggered] = bt * trust_m
            sched_p[triggered] = bt * deal.call_price_factor
            rec_in[triggered] = prev_pipe_rec[triggered]
            end_b[triggered] = 0.0
            pipe_rec[triggered] = 0.0

        tot_prin = sched_p + prep_p + rec_in
        act_f = active.astype(np.float64)

        m_coupons = np.empty((m, num_paths), dtype=np.float64)
        for j, tr in enumerate(deal.tranches):
            if tr.coupon_type == "equity":
                m_coupons[j] = 0.0
            else:
                cr = np.maximum(idx_r + tr.rate_or_spread, tr.floor)
                if tr.cap is not None:
                    cr = np.minimum(cr, tr.cap)
                m_coupons[j] = np.maximum(cr, 0.0) / 12.0

        beg_bal_t = cur_bal.copy()
        beg_pik_t = cur_pik.copy()
        int_paid = np.zeros((m, num_paths), dtype=np.float64)
        pik_paid = np.zeros((m, num_paths), dtype=np.float64)
        unpaid_sen = np.zeros((m, num_paths), dtype=np.float64)
        reg_prin = np.zeros((m, num_paths), dtype=np.float64)
        div_prin = np.zeros((m, num_paths), dtype=np.float64)
        turbo_prin = np.zeros((m, num_paths), dtype=np.float64)

        i_rem = gross_int * act_f
        is_last = triggered | (p_idx + 1 == horizon)
        if has_res:
            res_target = np.where(is_last | (end_b <= 1e-12), 0.0, np.maximum(deal.reserve_target, deal.reserve_factor * end_b))
            rel = np.where(active & (reserve_bal > res_target), reserve_bal - res_target, 0.0)
            reserve_bal -= rel
            i_rem += rel
        else:
            res_target = np.zeros(num_paths, dtype=np.float64)

        tot_fees = trust_fee + serv_fee
        if has_res:
            f_draw = np.where(active & (i_rem < tot_fees) & (reserve_bal > 0.0), np.minimum(tot_fees - i_rem, reserve_bal), 0.0)
            reserve_bal -= f_draw
            i_rem += f_draw
        admin_p = np.minimum(np.maximum(i_rem, 0.0), trust_fee)
        i_rem -= admin_p
        serv_p = np.minimum(np.maximum(i_rem, 0.0), serv_fee)
        i_rem -= serv_p
        unpaid_fee = np.maximum(tot_fees - (admin_p + serv_p), 0.0) * act_f

        any_breached = np.zeros(num_paths, dtype=bool)
        for j in range(num_rated):
            tr = deal.tranches[j]
            due = (beg_bal_t[j] + beg_pik_t[j]) * m_coupons[j]
            if not tr.deferrable and has_res:
                d_r = np.where(active & (i_rem < due) & (reserve_bal > 0.0), np.minimum(due - i_rem, reserve_bal), 0.0)
                reserve_bal -= d_r
                i_rem += d_r
            paid = np.minimum(np.maximum(i_rem, 0.0), due) * act_f
            i_rem -= paid
            int_paid[j] += paid
            shortfall = np.maximum(due - paid, 0.0) * act_f
            if tr.deferrable:
                cur_pik[j] += shortfall
                cure_pik = np.where(active & (beg_pik_t[j] > 0.0) & (i_rem > 0.0), np.minimum(np.minimum(i_rem, beg_pik_t[j]), cur_pik[j]), 0.0)
                i_rem -= cure_pik
                cur_pik[j] -= cure_pik
                pik_paid[j] += cure_pik
            else:
                unpaid_sen[j] += shortfall

            for test_idx, test in grouped_tests[j]:
                if test.test_type == "oc":
                    num = end_b + tot_prin + test.haircut * pipe_rec
                    den = np.sum(cur_bal[: j + 1] + cur_pik[: j + 1], axis=0)
                    br = active & (den > 1e-15) & (num < test.trigger_ratio * den)
                    if np.any(br):
                        breach_ever[test_idx] |= br
                        any_breached |= br
                        req = np.where(br, np.maximum(0.0, den - num / test.trigger_ratio), 0.0)
                        rem = np.minimum(np.minimum(np.maximum(i_rem, 0.0), req), den)
                        budget = rem.copy()
                        for u in range(j + 1):
                            dp = np.minimum(rem, cur_pik[u])
                            cur_pik[u] -= dp
                            pik_paid[u] += dp
                            rem -= dp
                            dn = np.minimum(rem, cur_bal[u])
                            cum_prin[u] += dn
                            cur_bal[u] = np.maximum(init_bal[u] - cum_prin[u], 0.0)
                            div_prin[u] += dn
                            rem -= dn
                        i_rem -= (budget - rem)
                else:
                    num = np.maximum(gross_int - serv_fee - trust_fee, 0.0)
                    den = np.sum((cur_bal[: j + 1] + cur_pik[: j + 1]) * m_coupons[: j + 1], axis=0)
                    br = active & (den > 1e-15) & (num < test.trigger_ratio * den)
                    if np.any(br):
                        breach_ever[test_idx] |= br
                        any_breached |= br
                        delta_i = np.where(br, np.maximum(0.0, den - num / test.trigger_ratio), 0.0)
                        req = np.zeros(num_paths, dtype=np.float64)
                        for u in range(j + 1):
                            cu = m_coupons[u]
                            carry = cur_bal[u] + cur_pik[u]
                            ok = (cu > 0.0) & (carry > 0.0) & (delta_i > 0.0)
                            xu = np.where(ok, np.minimum(carry, np.where(cu > 0.0, delta_i / np.where(cu > 0.0, cu, 1.0), 0.0)), 0.0)
                            req += xu
                            delta_i = np.maximum(0.0, delta_i - cu * xu)
                        rem = np.minimum(np.maximum(i_rem, 0.0), req)
                        budget = rem.copy()
                        for u in range(j + 1):
                            dp = np.minimum(rem, cur_pik[u])
                            cur_pik[u] -= dp
                            pik_paid[u] += dp
                            rem -= dp
                            dn = np.minimum(rem, cur_bal[u])
                            cum_prin[u] += dn
                            cur_bal[u] = np.maximum(init_bal[u] - cum_prin[u], 0.0)
                            div_prin[u] += dn
                            rem -= dn
                        i_rem -= (budget - rem)

        if has_res:
            dep = np.where(active & (reserve_bal < res_target) & (i_rem > 0.0), np.minimum(i_rem, res_target - reserve_bal), 0.0)
            reserve_bal += dep
            i_rem -= dep

        if deal.turbo_enabled and period >= deal.turbo_start_month:
            t_on = active & (i_rem > 0.0) & (any_breached if deal.turbo_on_breach_only else True)
            t_budget = np.where(t_on, deal.turbo_share * i_rem, 0.0)
            t_rem = t_budget.copy()
            for tidx in deal.turbo_targets:
                if tidx >= num_rated:
                    continue
                dp = np.minimum(t_rem, cur_pik[tidx])
                cur_pik[tidx] -= dp
                pik_paid[tidx] += dp
                t_rem -= dp
                dn = np.minimum(t_rem, cur_bal[tidx])
                cum_prin[tidx] += dn
                cur_bal[tidx] = np.maximum(init_bal[tidx] - cum_prin[tidx], 0.0)
                turbo_prin[tidx] += dn
                t_rem -= dn
            i_rem -= (t_budget - t_rem)

        if equity_idx is not None:
            int_paid[equity_idx] += np.maximum(i_rem, 0.0) * act_f

        p_rem = tot_prin * act_f
        c_fee = np.minimum(np.maximum(p_rem, 0.0), unpaid_fee)
        p_rem -= c_fee
        for j in range(num_rated):
            c_int = np.minimum(np.maximum(p_rem, 0.0), unpaid_sen[j])
            p_rem -= c_int
            int_paid[j] += c_int
        for j in range(num_rated):
            dp = np.minimum(np.maximum(p_rem, 0.0), cur_pik[j])
            cur_pik[j] -= dp
            pik_paid[j] += dp
            p_rem -= dp
            dn = np.minimum(np.maximum(p_rem, 0.0), cur_bal[j])
            cum_prin[j] += dn
            cur_bal[j] = np.maximum(init_bal[j] - cum_prin[j], 0.0)
            reg_prin[j] += dn
            p_rem -= dn
        if equity_idx is not None:
            pt = np.maximum(p_rem, 0.0)
            reg_prin[equity_idx] += pt
            cum_prin[equity_idx] += pt
            cur_bal[equity_idx] = np.maximum(init_bal[equity_idx] - cum_prin[equity_idx], 0.0)

        t_yr = period / 12.0
        for j in range(m):
            cf = int_paid[j] + pik_paid[j] + reg_prin[j] + div_prin[j] + turbo_prin[j]
            prin = reg_prin[j] + div_prin[j] + turbo_prin[j]
            dcf = cf * df_t
            pv_acc[j] += dcf
            mean_disc_cf[j, p_idx] = float(np.mean(dcf))
            wal_num[j] += t_yr * prin
            wal_den[j] += prin

        bal = np.where(active, end_b, 0.0)
        prev_pipe_rec = np.where(active, pipe_rec, 0.0)
        active = active & (~triggered)

    tranches_out: list[dict[str, Any]] = []
    for j, tr in enumerate(deal.tranches):
        pvs = pv_acc[j]
        wals = np.where(wal_den[j] > 0.0, wal_num[j] / np.where(wal_den[j] > 0.0, wal_den[j], 1.0), 0.0)
        losses = cur_bal[j]
        v999, es999 = _var_and_es_acerbi_tasche(losses, 0.999)
        target_price = tr.issue_price * tr.initial_balance
        oas_dec, oas_res = solve_spread_over_dcf(mean_disc_cf[j], target_price)
        t_yr_vec = np.arange(1, len(mean_disc_cf[j]) + 1, dtype=np.float64) / 12.0
        oas_disc = mean_disc_cf[j] * np.exp(-oas_dec * t_yr_vec)
        oas_disc_sum = float(np.sum(oas_disc))
        oas_spread_dur = (
            float(np.sum(t_yr_vec * oas_disc) / oas_disc_sum) if oas_disc_sum > 0.0 else 0.0
        )
        pv_std = float(np.std(pvs, ddof=1)) if num_paths > 1 else 0.0
        wal_std = float(np.std(wals, ddof=1)) if num_paths > 1 else 0.0
        tranches_out.append({
            "name": tr.name,
            "pv_mean": float(np.mean(pvs)),
            "pv_std_dev": pv_std,
            "pv_std_error": pv_std / math.sqrt(num_paths),
            "pv_p05": float(np.percentile(pvs, 5)),
            "pv_p50": float(np.percentile(pvs, 50)),
            "pv_p95": float(np.percentile(pvs, 95)),
            "wal_mean_years": float(np.mean(wals)),
            "wal_std_error": wal_std / math.sqrt(num_paths),
            "loss_mean": float(np.mean(losses)),
            "loss_var_999": v999,
            "loss_es_999": es999,
            "loss_probability": float(np.mean(losses > 1e-8)),
            "oas_bps": oas_dec * 10_000.0,
            "oas_price_residual": oas_res,
            "oas_spread_duration_years": oas_spread_dur,
        })

    return {
        "num_paths": num_paths,
        "seed": seed,
        "trigger_breach_probabilities": [float(np.mean(breach_ever[k])) for k in range(num_tests)],
        "tranches": tranches_out,
    }


def solve_raroc_hurdle_mc_vectorized(
    spec: LoanSpec,
    r0: float,
    num_paths: int,
    seed: int,
    kappa: float = 0.20,
    sigma: float = 0.012,
    corr_rc: float = -0.20,
    phi_c: float = 0.80,
) -> dict[str, Any]:
    horizon = max(1, round(spec.maturity_years * 12.0))
    dt = 1.0 / 12.0
    rho = basel_asset_correlation_corp(spec.pd)
    ma = basel_maturity_adjustment_corp(spec.pd, spec.maturity_years)
    p0_m = cpr_to_smm(spec.pd)
    z0 = float(ndtri(p0_m))
    inv_s1mr = 1.0 / math.sqrt(1.0 - rho)
    a_vas = z0 * inv_s1mr
    b_vas = math.sqrt(rho) * inv_s1mr
    fj_k = (z0 - float(ndtri(p0_m * spec.lgd))) * inv_s1mr
    ftp_spread = spec.funding_rate - r0

    exp_k = math.exp(-kappa * dt)
    vol_step = sigma * math.sqrt(abs(math.expm1(-2.0 * kappa * dt)) / (2.0 * kappa))
    sqrt_1m_c2 = math.sqrt(max(0.0, 1.0 - corr_rc * corr_rc))
    sqrt_1m_p2 = math.sqrt(1.0 - phi_c * phi_c)

    rng = np.random.default_rng(seed)
    half = (num_paths + 1) // 2
    y0_h = rng.standard_normal(half)
    z0_h = rng.standard_normal((half, horizon))
    z1_h = rng.standard_normal((half, horizon))

    y = np.empty(2 * half, dtype=np.float64)
    y[0::2], y[1::2] = y0_h, -y0_h
    y = y[:num_paths]

    z0_all = np.empty((2 * half, horizon), dtype=np.float64)
    z0_all[0::2], z0_all[1::2] = z0_h, -z0_h
    z0_all = z0_all[:num_paths]

    z1_all = np.empty((2 * half, horizon), dtype=np.float64)
    z1_all[0::2], z1_all[1::2] = z1_h, -z1_h
    z1_all = z1_all[:num_paths]

    eps_c = corr_rc * z0_all + sqrt_1m_c2 * z1_all

    r_state = np.full(num_paths, r0, dtype=np.float64)
    cum_r = np.zeros(num_paths, dtype=np.float64)
    surv = np.ones(num_paths, dtype=np.float64)
    path_af = np.zeros(num_paths, dtype=np.float64)

    disc_loss_weights = np.empty((num_paths, horizon), dtype=np.float64)
    mean_w_cf = np.empty(horizon, dtype=np.float64)
    mean_w_rf = np.empty(horizon, dtype=np.float64)

    for m_idx in range(horizon):
        r_state = r_state * exp_k + r0 * (1.0 - exp_k) + vol_step * z0_all[:, m_idx]
        cum_r += r_state * dt
        df_t = np.exp(-cum_r)
        path_af += df_t * dt

        y = phi_c * y + sqrt_1m_p2 * eps_c[:, m_idx]
        arg = a_vas - b_vas * y
        mdr = np.clip(ndtr(arg), 0.0, 1.0 - 1e-12)
        safe_mdr = np.where(mdr > 1e-15, mdr, 1.0)
        lgd_t = np.where(
            mdr <= 1e-15,
            0.0,
            np.where(mdr >= 1.0 - 1e-15, 1.0, np.clip(ndtr(arg - fj_k) / safe_mdr, 0.0, 1.0)),
        )
        dq = surv * mdr
        surv *= (1.0 - mdr)
        w_cf = df_t * surv * dt
        disc_loss_weights[:, m_idx] = df_t * dq * lgd_t
        mean_w_cf[m_idx] = float(np.mean(w_cf))
        mean_w_rf[m_idx] = float(np.mean(w_cf * (r_state + ftp_spread)))

    af = float(np.mean(path_af))
    undrawn_ead = spec.ccf * spec.undrawn_commitment
    sum_wcf = float(np.sum(mean_w_cf))

    def eval_coupon(c: float) -> dict[str, Any]:
        bals = _level_pay_beg_balances(spec.drawn_principal, c, horizon)
        eads = bals + undrawn_ead
        pv_losses = disc_loss_weights @ eads
        mean_loss = float(np.mean(pv_losses))
        se_ann = (float(np.std(pv_losses, ddof=1)) / math.sqrt(num_paths) / af) if num_paths > 1 else 0.0
        var_loss, es_loss = _var_and_es_acerbi_tasche(pv_losses, 0.999)
        ec = max(var_loss - mean_loss, 0.0)
        pv_bal = float(mean_w_cf @ bals)
        pv_ead = float(mean_w_cf @ eads)
        pv_rf = float(mean_w_rf @ bals)
        int_inc = c * pv_bal / af
        fee_inc = (spec.origination_fee_rate * pv_bal + spec.commitment_fee_rate * spec.undrawn_commitment * sum_wcf) / af
        fund_cost = pv_rf / af
        op_cost = (spec.operating_cost_rate * pv_ead + spec.fixed_operating_cost * sum_wcf) / af
        el = mean_loss / af
        cap_ret = spec.capital_return_rate * ec
        pre_tax = int_inc + fee_inc + cap_ret - fund_cost - op_cost - el
        post_tax = (1.0 - spec.tax_rate) * pre_tax
        return {
            "eva": post_tax - spec.hurdle_rate * ec,
            "raroc_pre_tax": pre_tax / ec,
            "raroc_after_tax": post_tax / ec,
            "expected_loss": el,
            "economic_capital": ec,
            "var_loss": var_loss,
            "es_loss": es_loss,
            "mc_std_error": se_ann,
            "bals": bals,
        }

    lo, hi = 0.0, max(spec.funding_rate, 0.02) + 0.15
    hi = max(hi, 0.20)
    while eval_coupon(hi)["eva"] < 0.0 and hi < 5.0:
        hi *= 2.0
    c_star, info = brentq(lambda c: eval_coupon(c)["eva"], lo, hi, xtol=1e-12, full_output=True)
    res = eval_coupon(float(c_star))
    eir = _loan_eir_from_bals(spec, float(c_star), res["bals"])
    return {
        "breakeven_coupon": float(c_star),
        "credit_spread_over_ftp_bps": (float(c_star) - spec.funding_rate) * 10_000.0,
        "achieved_raroc_after_tax": res["raroc_after_tax"],
        "eva_residual": res["eva"],
        "eir_at_hurdle": eir,
        "iterations": int(info.iterations),
        "ead": spec.ead,
        "asset_correlation": rho,
        "maturity_adjustment": ma,
        "expected_loss": res["expected_loss"],
        "economic_capital": res["economic_capital"],
        "raroc_pre_tax": res["raroc_pre_tax"],
        "raroc_after_tax": res["raroc_after_tax"],
        "var_loss": res["var_loss"],
        "es_loss": res["es_loss"],
        "mc_std_error": res["mc_std_error"],
    }


# ---------------------------------------------------------------------------
# Entrypoints Matching loanprice-cli `parity` and `bench`
# ---------------------------------------------------------------------------

def run_parity_suite(csv_path: Path, mc_paths: int, seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    _ = calibrate_securitization_csv(csv_path)
    curve = bootstrap_par_curve(CANONICAL_UST_QUOTES)
    max_par_err = max_par_repricing_error(curve, CANONICAL_UST_QUOTES)
    index_rate = 0.045
    deal = canonical_clo_500m_deal()
    wf = run_deterministic_waterfall(deal, index_rate, None)
    tranches = analyze_all_tranches(deal, wf, curve, index_rate, [24, 36, 48, 60])

    snap_targets = [1, 12, 30, 60, 120, len(wf["periods"])]
    seen: set[int] = set()
    snapshots: list[dict[str, Any]] = []
    for sp in snap_targets:
        if 1 <= sp <= len(wf["periods"]) and sp not in seen:
            seen.add(sp)
            cp = wf["periods"][sp - 1]
            snapshots.append({
                "period": cp["period"],
                "beginning_balance": cp["beginning_balance"],
                "smm": cp["smm"],
                "mdr": cp["mdr"],
                "default_amount": cp["default_amount"],
                "gross_interest": cp["gross_interest"],
                "scheduled_principal": cp["scheduled_principal"],
                "prepayment_principal": cp["prepayment_principal"],
                "recovery_inflow": cp["recovery_inflow"],
                "realized_loss": cp["realized_loss"],
                "ending_balance": cp["ending_balance"],
            })

    stress = oc_ic_stress_deal()
    stress_wf = run_deterministic_waterfall(stress, 0.0, None)
    oc_p1 = stress_wf["oc_p1"]
    assert oc_p1 is not None
    # Premium senior YTW at 104% of par across call months [12, 24, 36] + maturity
    prem_price = 80_000_000.0 * 1.04
    nat_s_irr = solve_irr(prem_price, stress_wf["tranche_cf"][0])
    ytw_candidates = [(len(stress_wf["periods"]), nat_s_irr["bond_equivalent_yield"])]
    for cm in (12, 24, 36):
        cwf = run_deterministic_waterfall(stress, 0.0, cm)
        ytw_candidates.append((cm, solve_irr(prem_price, cwf["tranche_cf"][0])["bond_equivalent_yield"]))
    worst_m, worst_bey = min(ytw_candidates, key=lambda x: x[1])

    loan = canonical_loan_spec(0.047, 0.045)
    cap = basel_irb_capital(loan)
    raroc_init = evaluate_raroc_analytic(loan)
    raroc_hurdle = solve_raroc_hurdle_analytic(loan)

    mc_wf = run_mc_waterfall_vectorized(deal, curve, mc_paths, seed, prepay_shock_vol=0.10)
    raroc_mc = solve_raroc_hurdle_mc_vectorized(loan, 0.045, mc_paths, seed)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "command": "parity",
        "input_path": str(csv_path),
        "input_schema": "securitization_z1",
        "mc_paths": mc_paths,
        "seed": seed,
        "index_rate": index_rate,
        "elapsed_ms": elapsed_ms,
        "curve_bootstrap_parity": {
            "max_par_repricing_error": max_par_err,
            "points": [
                {
                    "maturity_years": float(curve.times[i]),
                    "zero_rate": float(curve.zero_rates[i]),
                    "discount_factor": float(curve.discount_factors[i]),
                }
                for i in range(len(curve.times))
            ],
        },
        "collateral_summary": {
            "initial_balance": deal.initial_balance,
            "total_interest": wf["total_interest"],
            "total_scheduled_principal": wf["total_scheduled_principal"],
            "total_prepayments": wf["total_prepayments"],
            "total_defaults": wf["total_defaults"],
            "total_recoveries": wf["total_recoveries"],
            "total_realized_losses": wf["total_realized_losses"],
            "balance_conservation_error": wf["balance_conservation_error"],
            "period_snapshots": snapshots,
        },
        "waterfall_summary": {
            "periods_executed": len(wf["periods"]),
            "call_executed_month": wf["call_executed_month"],
            "max_period_imbalance": wf["max_period_imbalance"],
            "total_sources_minus_uses": wf["total_sources_minus_uses"],
            "first_breach_period": wf["first_breach_period"],
            "breach_counts": wf["breach_counts"],
        },
        "tranches": tranches,
        "oc_ic_stress_parity": {
            "oc_first_breach_period": stress_wf["first_breach_period"][0],
            "ic_first_breach_period": stress_wf["first_breach_period"][1],
            "oc_breach_count": stress_wf["breach_counts"][0],
            "ic_breach_count": stress_wf["breach_counts"][1],
            "oc_p1_numerator": oc_p1["numerator"],
            "oc_p1_denominator": oc_p1["denominator"],
            "oc_p1_ratio": oc_p1["ratio"],
            "oc_p1_cure_required": oc_p1["cure_required"],
            "oc_p1_diverted_interest": oc_p1["diverted_interest"],
            "oc_p1_post_cure_ratio": oc_p1["post_cure_ratio"],
            "stress_max_period_imbalance": stress_wf["max_period_imbalance"],
            "premium_senior_ytw_bey": worst_bey,
            "premium_senior_ytw_worst_month": worst_m,
        },
        "raroc_analytic_parity": {
            **cap,
            "initial_coupon_raroc_pre_tax": raroc_init["raroc_pre_tax"],
            "initial_coupon_raroc_after_tax": raroc_init["raroc_after_tax"],
            "initial_coupon_eva": raroc_init["eva"],
            "hurdle": raroc_hurdle,
        },
        "raroc_mc_parity": raroc_mc,
        "monte_carlo_waterfall_parity": mc_wf,
    }


def run_estimation_pipeline(csv_path: Path, num_paths: int, seed: int) -> dict[str, Any]:
    cal = calibrate_securitization_csv(csv_path)
    curve = bootstrap_par_curve(CANONICAL_UST_QUOTES)
    short_rate = curve.zero_rate(0.25)
    funding_3y = curve.zero_rate(3.0)
    cap_ret_1y = curve.zero_rate(1.0)

    deal = canonical_clo_500m_deal()
    wf = run_deterministic_waterfall(deal, short_rate, None)
    det_tranches = analyze_all_tranches(deal, wf, curve, short_rate, None)
    mc_wf = run_mc_waterfall_vectorized(deal, curve, num_paths, seed, cal["calibrated_prepay_shock_vol"])

    loan = canonical_loan_spec(funding_3y, cap_ret_1y)
    raroc_a = solve_raroc_hurdle_analytic(loan)
    raroc_mc = solve_raroc_hurdle_mc_vectorized(loan, short_rate, num_paths, seed)

    return {
        "empirical_securitization": cal,
        "deterministic_waterfall": {
            "periods_executed": len(wf["periods"]),
            "call_executed_month": wf["call_executed_month"],
            "max_period_imbalance": wf["max_period_imbalance"],
            "collateral_balance_conservation_error": wf["balance_conservation_error"],
            "tranches": det_tranches,
        },
        "monte_carlo_waterfall": mc_wf,
        "raroc_analytic": raroc_a,
        "raroc_monte_carlo": raroc_mc,
    }


def run_bench_suite(csv_path: Path, num_paths: int, runs: int, seed: int) -> dict[str, Any]:
    t_cold = time.perf_counter()
    _ = run_estimation_pipeline(csv_path, num_paths, seed)
    cold_ms = (time.perf_counter() - t_cold) * 1000.0

    warm_ms: list[float] = []
    last_est: dict[str, Any] = {}
    for _ in range(runs):
        t_r = time.perf_counter()
        last_est = run_estimation_pipeline(csv_path, num_paths, seed)
        warm_ms.append((time.perf_counter() - t_r) * 1000.0)

    median_ms = float(np.median(warm_ms))
    return {
        "command": "bench",
        "input_path": str(csv_path),
        "input_schema": "securitization_z1",
        "runs": runs,
        "num_paths": num_paths,
        "seed": seed,
        "cold_ms": cold_ms,
        "warm_runs_ms": warm_ms,
        "median_ms": median_ms,
        "min_ms": float(min(warm_ms)),
        "max_ms": float(max(warm_ms)),
        "mean_ms": float(np.mean(warm_ms)),
        "paths_per_sec": (num_paths / (median_ms / 1000.0)) if median_ms > 0 else 0.0,
        "estimates": last_est,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Python/NumPy/SciPy oracle & benchmark for loanprice-rs")
    parser.add_argument("--parity-input", type=Path, default=DEFAULT_PARITY_CSV)
    parser.add_argument("--scale-input", type=Path, default=DEFAULT_SCALE_CSV)
    parser.add_argument("--parity-paths", type=int, default=1_000)
    parser.add_argument("--scale-paths", type=int, default=10_000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    parity_result = run_parity_suite(args.parity_input, args.parity_paths, args.seed)
    parity_bench = run_bench_suite(args.parity_input, args.parity_paths, 1, args.seed)
    scale_bench = run_bench_suite(args.scale_input, args.scale_paths, args.runs, args.seed)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    payload = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "peak_rss_mb": peak_rss_mb,
        "scale_ms_median": float(scale_bench["median_ms"]),
        "parity": parity_result,
        "parity_bench": parity_bench,
        "scale_bench": scale_bench,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {
        "output": str(args.output),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "parity_elapsed_ms": round(parity_result["elapsed_ms"], 2),
        "parity_bench_median_ms": round(parity_bench["median_ms"], 2),
        "scale_bench_cold_ms": round(scale_bench["cold_ms"], 2),
        "scale_bench_median_ms": round(scale_bench["median_ms"], 2),
        "scale_ms_median": round(float(scale_bench["median_ms"]), 2),
        "scale_paths_per_sec": round(scale_bench["paths_per_sec"], 1),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
