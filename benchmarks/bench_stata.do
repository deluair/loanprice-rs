*! Independent StataNow 19.5 SE Reference Oracle & Benchmark for loanprice-rs
* Implements the mathematical specification in docs/MATH_SPEC.md using standard
* built-in Stata commands and Mata (zero external SSC packages):
*   - Federal Reserve Z.1 securitization CSV calibration (Stata summarize + log-returns)
*   - US Treasury CMT par-to-zero bootstrapping (log-linear discount interpolation)
*   - Canonical $500M 5-debt + equity CLO/RMBS 360-month waterfall (PSA/SMM, SDA/MDR,
*     6-month LGD recovery lag, reserve account, OC/IC exact cures, turbo, 10% call)
*   - WAL, Brent-Dekker IRR/EIR, Macaulay/Modified duration, convexity, DV01, Z-spread, YTW
*   - OC/IC diversion stress test & premium Senior YTW
*   - Basel II/III IRB ASRF & analytic RAROC/EVA hurdle solver
*   - Vectorized Hull-White 1F Monte Carlo CLO/RMBS waterfall + OAS
*   - Vectorized Vasicek + Frye-Jacobs LGD stochastic RAROC hurdle solver

clear all
set more off
set seed 42
timer clear

* Load parity.csv up front per benchmark specification
import delimited using "benchmarks/data/parity.csv", clear

* ---------------------------------------------------------------------------
* Mata Numerical & Financial Engine
* ---------------------------------------------------------------------------
mata:

string scalar jquote(string scalar s)
{
    return(char(34) + s + char(34))
}

string scalar jnum(real scalar x)
{
    string scalar s
    if (missing(x)) return("null")
    if (x == 0) return("0.0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") s = "0" + s
    else if (substr(s, 1, 2) == "-.") s = "-0." + substr(s, 3, .)
    if (substr(s, strlen(s), 1) == ".") s = s + "0"
    return(s)
}

string scalar jint(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%20.0f")))
}

struct ZeroCurve {
    real colvector times
    real colvector zero_rates
    real colvector discount_factors
    real colvector ln_dfs
}

struct TrancheDef {
    string scalar name
    real scalar initial_balance
    string scalar coupon_type
    real scalar rate_or_spread
    real scalar floor
    real scalar has_cap
    real scalar cap
    real scalar deferrable
    real scalar issue_price
}

struct DealDef {
    string scalar name
    real scalar initial_balance
    string scalar pool_coupon_type
    real scalar pool_rate_or_spread
    real scalar pool_floor
    real scalar pool_has_cap
    real scalar pool_cap
    real scalar servicing_fee_rate
    real scalar trustee_fee_rate
    real scalar term_months
    real scalar seasoning_months
    string scalar amortization
    string scalar prepay_type
    real scalar psa_mult
    real scalar psa_ramp
    real scalar psa_peak
    string scalar default_type
    real scalar default_param
    real scalar lgd
    real scalar lag_months
    real scalar num_tranches
    string colvector tr_name
    real colvector tr_init_bal
    string colvector tr_type
    real colvector tr_rate
    real colvector tr_floor
    real colvector tr_has_cap
    real colvector tr_cap
    real colvector tr_defer
    real colvector tr_price
    real scalar num_tests
    string colvector ct_name
    string colvector ct_type
    real colvector ct_tranche_idx
    real colvector ct_trigger
    real colvector ct_haircut
    real scalar turbo_enabled
    real scalar turbo_start_month
    real colvector turbo_targets
    real scalar turbo_share
    real scalar turbo_on_breach_only
    real scalar has_reserve
    real scalar reserve_initial
    real scalar reserve_target
    real scalar reserve_factor
    real scalar has_cleanup
    real scalar cleanup_call_factor
    real scalar has_opt_call
    real scalar optional_redemption_month
    real scalar call_price_factor
}

struct LoanSpec {
    real scalar drawn_principal
    real scalar undrawn_commitment
    real scalar ccf
    real scalar coupon_rate
    real scalar maturity_years
    real scalar origination_fee_rate
    real scalar commitment_fee_rate
    real scalar transaction_cost
    real scalar funding_rate
    real scalar operating_cost_rate
    real scalar fixed_operating_cost
    real scalar pd
    real scalar lgd
    real scalar capital_return_rate
    real scalar tax_rate
    real scalar hurdle_rate
    real scalar confidence_level
}

struct BrentCtx {
    real scalar mode
    real scalar known_sum
    real scalar c_final
    real scalar d_prev
    real colvector unk_w
    real colvector unk_c
    real colvector vec_a
    real colvector vec_b
    real scalar target
    real matrix disc_loss_w
    real colvector mean_w_cf
    real colvector mean_w_rf
    real scalar af
    real scalar sum_wcf
    struct LoanSpec scalar loan
}

struct DetWfResult {
    real scalar periods_executed
    real scalar call_executed_month
    real scalar max_period_imbalance
    real scalar total_sources_minus_uses
    real scalar total_interest
    real scalar total_scheduled_principal
    real scalar total_prepayments
    real scalar total_defaults
    real scalar total_recoveries
    real scalar total_realized_losses
    real scalar balance_conservation_error
    real colvector ending_balances
    real colvector first_breach_period
    real colvector breach_counts
    real matrix tranche_cf
    real matrix tranche_prin
    real matrix tranche_int
    real matrix snapshots
    real scalar has_oc_p1
    real scalar oc_p1_num
    real scalar oc_p1_den
    real scalar oc_p1_ratio
    real scalar oc_p1_req
    real scalar oc_p1_div
    real scalar oc_p1_post
}

struct TrancheMetric {
    string scalar name
    real scalar initial_balance
    real scalar wal_years
    real scalar irr_periodic
    real scalar irr_nominal_annual
    real scalar irr_bey
    real scalar irr_ear
    real scalar irr_npv_residual
    real scalar macaulay_duration
    real scalar modified_duration
    real scalar analytic_convexity
    real scalar dv01
    real scalar z_spread_bps
    real scalar ytw_bey
    real scalar ytw_ear
    real scalar ytw_worst_month
    real scalar total_interest
    real scalar total_principal
    real scalar principal_loss
    real scalar loss_severity
}

struct McTrancheOut {
    string scalar name
    real scalar pv_mean
    real scalar pv_std_dev
    real scalar pv_std_error
    real scalar pv_p05
    real scalar pv_p50
    real scalar pv_p95
    real scalar wal_mean_years
    real scalar wal_std_error
    real scalar loss_mean
    real scalar loss_var_999
    real scalar loss_es_999
    real scalar loss_probability
    real scalar oas_bps
    real scalar oas_price_residual
    real scalar oas_spread_duration_years
}

struct McWfOut {
    real scalar num_paths
    real scalar seed
    real colvector trigger_breach_probabilities
    struct McTrancheOut colvector tranches
}

struct RarocMcOut {
    real scalar breakeven_coupon
    real scalar credit_spread_over_ftp_bps
    real scalar achieved_raroc_after_tax
    real scalar eva_residual
    real scalar eir_at_hurdle
    real scalar iterations
    real scalar ead
    real scalar asset_correlation
    real scalar maturity_adjustment
    real scalar expected_loss
    real scalar economic_capital
    real scalar raroc_pre_tax
    real scalar raroc_after_tax
    real scalar var_loss
    real scalar es_loss
    real scalar mc_std_error
}

struct RarocEval {
    real scalar ead
    real scalar asset_correlation
    real scalar maturity_adjustment
    real scalar capital_ratio_k
    real scalar expected_loss
    real scalar economic_capital
    real scalar risk_weighted_assets
    real scalar raroc_pre_tax
    real scalar raroc_after_tax
    real scalar eva
}

struct RarocAnalyticFull {
    real scalar ead
    real scalar asset_correlation
    real scalar maturity_adjustment
    real scalar capital_ratio_k
    real scalar expected_loss
    real scalar economic_capital
    real scalar risk_weighted_assets
    real scalar initial_coupon_raroc_pre_tax
    real scalar initial_coupon_raroc_after_tax
    real scalar initial_coupon_eva
    real scalar breakeven_coupon
    real scalar credit_spread_over_ftp_bps
    real scalar achieved_raroc_after_tax
    real scalar eva_residual
    real scalar eir_at_hurdle
    real scalar raroc_pre_tax
    real scalar raroc_after_tax
}

struct CalibOut {
    real scalar row_count
    string scalar latest_date
    real scalar private_rmbs_millions
    real scalar private_total_mortgages_millions
    real scalar abs_liabilities_millions
    real scalar private_rmbs_share
    real scalar calibrated_prepay_shock_vol
}

real matrix canonical_ust_quotes()
{
    return((
        0.25, 0.0439, 2 \
        0.50, 0.0458, 2 \
        1.00, 0.0469, 2 \
        2.00, 0.0472, 2 \
        5.00, 0.0470, 2 \
        10.00, 0.0486, 2 \
        30.00, 0.0524, 2
    ))
}

struct DealDef scalar canonical_clo_500m_deal()
{
    struct DealDef scalar d
    d.name = "Canonical $500M 5-Tranche CLO/RMBS Benchmark"
    d.initial_balance = 500000000.0
    d.pool_coupon_type = "floating"
    d.pool_rate_or_spread = 0.0375
    d.pool_floor = 0.0500
    d.pool_has_cap = 1
    d.pool_cap = 0.1400
    d.servicing_fee_rate = 0.0025
    d.trustee_fee_rate = 0.0005
    d.term_months = 360
    d.seasoning_months = 0
    d.amortization = "level_pay"
    d.prepay_type = "psa"
    d.psa_mult = 1.5
    d.psa_ramp = 30
    d.psa_peak = 0.06
    d.default_type = "sda"
    d.default_param = 1.5
    d.lgd = 0.40
    d.lag_months = 6

    d.num_tranches = 6
    d.tr_name = ("AAA" \ "AA" \ "A" \ "BBB" \ "BB" \ "Equity")
    d.tr_init_bal = (315000000.0 \ 60000000.0 \ 35000000.0 \ 30000000.0 \ 20000000.0 \ 40000000.0)
    d.tr_type = ("floating" \ "floating" \ "floating" \ "floating" \ "floating" \ "equity")
    d.tr_rate = (0.0135 \ 0.0185 \ 0.0250 \ 0.0365 \ 0.0650 \ 0.0)
    d.tr_floor = (0.0135 \ 0.0185 \ 0.0250 \ 0.0365 \ 0.0650 \ 0.0)
    d.tr_has_cap = (0 \ 0 \ 0 \ 0 \ 0 \ 0)
    d.tr_cap = (0 \ 0 \ 0 \ 0 \ 0 \ 0)
    d.tr_defer = (0 \ 0 \ 1 \ 1 \ 1 \ 0)
    d.tr_price = (1.0 \ 1.0 \ 1.0 \ 1.0 \ 0.98 \ 0.95)

    d.num_tests = 4
    d.ct_name = ("Class AA OC Test" \ "Class AA IC Test" \ "Class BBB OC Test" \ "Class BB OC Test")
    d.ct_type = ("oc" \ "ic" \ "oc" \ "oc")
    d.ct_tranche_idx = (2 \ 2 \ 4 \ 5)
    d.ct_trigger = (1.22 \ 1.20 \ 1.08 \ 1.04)
    d.ct_haircut = (1.0 \ 1.0 \ 1.0 \ 1.0)

    d.turbo_enabled = 1
    d.turbo_start_month = 61
    d.turbo_targets = (5 \ 4)
    d.turbo_share = 0.50
    d.turbo_on_breach_only = 0

    d.has_reserve = 1
    d.reserve_initial = 2500000.0
    d.reserve_target = 1000000.0
    d.reserve_factor = 0.005

    d.has_cleanup = 1
    d.cleanup_call_factor = 0.10
    d.has_opt_call = 1
    d.optional_redemption_month = 24
    d.call_price_factor = 1.0
    return(d)
}

struct DealDef scalar oc_ic_stress_deal()
{
    struct DealDef scalar d
    d.name = "OC/IC Cure Verification Deal"
    d.initial_balance = 100000000.0
    d.pool_coupon_type = "fixed"
    d.pool_rate_or_spread = 0.12
    d.pool_floor = 0.0
    d.pool_has_cap = 0
    d.pool_cap = 0.0
    d.servicing_fee_rate = 0.0025
    d.trustee_fee_rate = 0.0005
    d.term_months = 60
    d.seasoning_months = 0
    d.amortization = "bullet"
    d.prepay_type = "constant"
    d.psa_mult = 0.0
    d.psa_ramp = 30
    d.psa_peak = 0.06
    d.default_type = "constant"
    d.default_param = 0.05
    d.lgd = 0.60
    d.lag_months = 0

    d.num_tranches = 3
    d.tr_name = ("Senior" \ "Mezz" \ "Equity")
    d.tr_init_bal = (80000000.0 \ 15000000.0 \ 5000000.0)
    d.tr_type = ("fixed" \ "fixed" \ "equity")
    d.tr_rate = (0.05 \ 0.08 \ 0.0)
    d.tr_floor = (0.0 \ 0.0 \ 0.0)
    d.tr_has_cap = (0 \ 0 \ 0)
    d.tr_cap = (0 \ 0 \ 0)
    d.tr_defer = (0 \ 1 \ 0)
    d.tr_price = (1.0 \ 1.0 \ 1.0)

    d.num_tests = 2
    d.ct_name = ("Senior OC" \ "Senior IC")
    d.ct_type = ("oc" \ "ic")
    d.ct_tranche_idx = (1 \ 1)
    d.ct_trigger = (1.255 \ 3.00)
    d.ct_haircut = (1.0 \ 1.0)

    d.turbo_enabled = 0
    d.turbo_start_month = 1
    d.turbo_targets = J(0, 1, 0)
    d.turbo_share = 0.0
    d.turbo_on_breach_only = 0

    d.has_reserve = 0
    d.reserve_initial = 0.0
    d.reserve_target = 0.0
    d.reserve_factor = 0.0

    d.has_cleanup = 0
    d.cleanup_call_factor = 0.0
    d.has_opt_call = 1
    d.optional_redemption_month = 12
    d.call_price_factor = 1.0
    return(d)
}

struct LoanSpec scalar canonical_loan_spec(real scalar funding_rate, real scalar capital_return_rate)
{
    struct LoanSpec scalar s
    s.drawn_principal = 10000000.0
    s.undrawn_commitment = 2000000.0
    s.ccf = 0.50
    s.coupon_rate = funding_rate + 0.028
    s.maturity_years = 3.0
    s.origination_fee_rate = 0.0050
    s.commitment_fee_rate = 0.0025
    s.transaction_cost = 15000.0
    s.funding_rate = funding_rate
    s.operating_cost_rate = 0.0035
    s.fixed_operating_cost = 12000.0
    s.pd = 0.015
    s.lgd = 0.45
    s.capital_return_rate = capital_return_rate
    s.tax_rate = 0.21
    s.hurdle_rate = 0.15
    s.confidence_level = 0.999
    return(s)
}

real colvector level_pay_beg_balances(real scalar principal, real scalar coupon_rate, real scalar horizon)
{
    real colvector bals
    real scalar bal, r_m, m, rem, prin
    bals = J(horizon, 1, 0)
    bal = principal
    r_m = coupon_rate / 12.0
    for (m = 1; m <= horizon; m++) {
        bals[m] = bal
        rem = horizon - m + 1
        if (m == horizon) {
            prin = bal
        }
        else if (r_m > 0.0) {
            prin = min((bal * (r_m / expm1(rem * ln1p(r_m))), bal))
        }
        else {
            prin = bal / rem
        }
        bal = max((bal - prin, 0.0))
    }
    return(bals)
}

real scalar brent_obj_eval(real scalar x, struct BrentCtx scalar ctx)
{
    real scalar val, k, c, horizon, undrawn_ead, mean_loss, var_loss, es_loss
    real scalar ec, pv_bal, pv_ead, pv_rf, int_inc, fee_inc, fund_cost, op_cost, el, cap_ret, pre_tax, post_tax
    real colvector bals, eads, pv_losses, s_sort, lo_idx, hi_idx, g_vec
    real scalar n, h, lo, hi, g

    if (ctx.mode == 1) {
        val = ctx.known_sum - 1.0 + (1.0 + ctx.c_final) * x
        for (k = 1; k <= rows(ctx.unk_w); k++) {
            val = val + ctx.unk_c[k] * (ctx.d_prev ^ (1.0 - ctx.unk_w[k])) * (x ^ ctx.unk_w[k])
        }
        return(val)
    }
    if (ctx.mode == 2) {
        return(quadsum(ctx.vec_a :* exp(-ctx.vec_b * x)) - ctx.target)
    }
    if (ctx.mode == 3) {
        c = x
        horizon = rows(ctx.mean_w_cf)
        bals = level_pay_beg_balances(ctx.loan.drawn_principal, c, horizon)
        undrawn_ead = ctx.loan.ccf * ctx.loan.undrawn_commitment
        eads = bals :+ undrawn_ead
        pv_losses = ctx.disc_loss_w * eads
        mean_loss = mean(pv_losses)
        s_sort = sort(pv_losses, 1)
        n = rows(s_sort)
        if (n == 1) {
            var_loss = s_sort[1]
        }
        else {
            h = 0.999 * (n - 1)
            lo = min((floor(h), n - 1)) + 1
            hi = min((lo + 1, n))
            g = h - floor(h)
            var_loss = (1.0 - g) * s_sort[lo] + g * s_sort[hi]
        }
        ec = max((var_loss - mean_loss, 0.0))
        pv_bal = quadsum(ctx.mean_w_cf :* bals)
        pv_ead = quadsum(ctx.mean_w_cf :* eads)
        pv_rf = quadsum(ctx.mean_w_rf :* bals)
        int_inc = c * pv_bal / ctx.af
        fee_inc = (ctx.loan.origination_fee_rate * pv_bal + ctx.loan.commitment_fee_rate * ctx.loan.undrawn_commitment * ctx.sum_wcf) / ctx.af
        fund_cost = pv_rf / ctx.af
        op_cost = (ctx.loan.operating_cost_rate * pv_ead + ctx.loan.fixed_operating_cost * ctx.sum_wcf) / ctx.af
        el = mean_loss / ctx.af
        cap_ret = ctx.loan.capital_return_rate * ec
        pre_tax = int_inc + fee_inc + cap_ret - fund_cost - op_cost - el
        post_tax = (1.0 - ctx.loan.tax_rate) * pre_tax
        return(post_tax - ctx.loan.hurdle_rate * ec)
    }
    _error(3498, "unknown brent mode")
    return(.)
}

real scalar brent_solve(
    real scalar a_in,
    real scalar b_in,
    struct BrentCtx scalar ctx,
    real scalar xtol,
    real scalar rtol,
    real scalar maxiter,
    real scalar iters_out
)
{
    real scalar a, b, c, d, e, fa, fb, fc, tol1, xm, s, p, q, r, min1, min2, iter
    real scalar mflag

    a = a_in
    b = b_in
    fa = brent_obj_eval(a, ctx)
    fb = brent_obj_eval(b, ctx)
    iters_out = 0
    if (abs(fa) <= 1e-15) return(a)
    if (abs(fb) <= 1e-15) return(b)
    if (fa * fb > 0) _error(3498, "brent_solve: root not bracketed")

    c = a
    fc = fa
    d = b - a
    e = d
    for (iter = 1; iter <= maxiter; iter++) {
        iters_out = iter
        if ((fb > 0 & fc > 0) | (fb < 0 & fc < 0)) {
            c = a
            fc = fa
            d = b - a
            e = d
        }
        if (abs(fc) < abs(fb)) {
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        }
        tol1 = 0.5 * (rtol * abs(b) + xtol)
        xm = 0.5 * (c - b)
        if (abs(xm) <= tol1 | fb == 0.0) {
            return(b)
        }
        if (abs(e) >= tol1 & abs(fa) > abs(fb)) {
            s = fb / fa
            if (a == c) {
                p = 2.0 * xm * s
                q = 1.0 - s
            }
            else {
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            }
            if (p > 0.0) q = -q
            p = abs(p)
            min1 = 3.0 * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if (2.0 * p < (min1 < min2 ? min1 : min2)) {
                e = d
                d = p / q
            }
            else {
                d = xm
                e = d
            }
        }
        else {
            d = xm
            e = d
        }
        a = b
        fa = fb
        if (abs(d) > tol1) {
            b = b + d
        }
        else {
            b = b + (xm >= 0 ? tol1 : -tol1)
        }
        fb = brent_obj_eval(b, ctx)
    }
    return(b)
}

real scalar eval_log_linear_df(real colvector times, real colvector dfs, real scalar t)
{
    real scalar k, i, seg, w, z0, zl
    k = rows(times)
    if (t <= 0.0) return(1.0)
    if (t <= times[1]) {
        z0 = -ln(dfs[1]) / times[1]
        return(exp(-z0 * t))
    }
    if (t >= times[k]) {
        zl = -ln(dfs[k]) / times[k]
        return(exp(-zl * t))
    }
    seg = 1
    for (i = 1; i <= k - 1; i++) {
        if (times[i] <= t & t <= times[i + 1]) {
            seg = i
            break
        }
    }
    w = (t - times[seg]) / (times[seg + 1] - times[seg])
    return(exp((1.0 - w) * ln(dfs[seg]) + w * ln(dfs[seg + 1])))
}

struct ZeroCurve scalar bootstrap_par_curve(real matrix quotes)
{
    real scalar n, i, t_i, y_i, freq, step, u, prev_u, c_final, t_prev, d_prev, known_sum, d_i, du, cu, iters
    real colvector times, zeros, dfs, pay_dates, coupons, unk_w, unk_c
    struct BrentCtx scalar ctx
    struct ZeroCurve scalar curve

    n = rows(quotes)
    times = J(0, 1, 0)
    zeros = J(0, 1, 0)
    dfs = J(0, 1, 0)

    for (i = 1; i <= n; i++) {
        t_i = quotes[i, 1]
        y_i = quotes[i, 2]
        freq = quotes[i, 3]
        step = 1.0 / freq
        if (t_i <= step + 1e-12) {
            d_i = exp(-freq * t_i * ln1p(y_i / freq))
        }
        else {
            pay_dates = J(0, 1, 0)
            u = t_i
            while (u > 1e-9) {
                pay_dates = pay_dates \ u
                u = u - step
            }
            pay_dates = pay_dates[rows(pay_dates)::1]
            coupons = J(rows(pay_dates), 1, 0)
            prev_u = 0.0
            for (u = 1; u <= rows(pay_dates); u++) {
                coupons[u] = y_i * (pay_dates[u] - prev_u)
                prev_u = pay_dates[u]
            }
            c_final = coupons[rows(coupons)]
            t_prev = (rows(times) > 0 ? times[rows(times)] : 0.0)
            d_prev = (rows(dfs) > 0 ? dfs[rows(dfs)] : 1.0)
            known_sum = 0.0
            unk_w = J(0, 1, 0)
            unk_c = J(0, 1, 0)
            for (u = 1; u <= rows(pay_dates) - 1; u++) {
                du = pay_dates[u]
                cu = coupons[u]
                if (du <= t_prev + 1e-12 & rows(times) > 0) {
                    known_sum = known_sum + cu * eval_log_linear_df(times, dfs, du)
                }
                else {
                    unk_w = unk_w \ ((du - t_prev) / (t_i - t_prev))
                    unk_c = unk_c \ cu
                }
            }
            if (rows(unk_w) == 0) {
                d_i = (1.0 - known_sum) / (1.0 + c_final)
            }
            else {
                ctx.mode = 1
                ctx.known_sum = known_sum
                ctx.c_final = c_final
                ctx.d_prev = d_prev
                ctx.unk_w = unk_w
                ctx.unk_c = unk_c
                iters = 0
                d_i = brent_solve(1e-15, max((d_prev * 2.5, 2.0)), ctx, 1e-15, 4.0 * epsilon(1.0), 200, iters)
            }
        }
        times = times \ t_i
        dfs = dfs \ d_i
        zeros = zeros \ (-ln(d_i) / t_i)
    }
    curve.times = times
    curve.zero_rates = zeros
    curve.discount_factors = dfs
    curve.ln_dfs = ln(dfs)
    return(curve)
}

real scalar curve_log_discount(struct ZeroCurve scalar curve, real scalar t)
{
    real scalar k, seg, w, i
    k = rows(curve.times)
    if (t <= curve.times[1]) return(-curve.zero_rates[1] * t)
    if (t >= curve.times[k]) return(-curve.zero_rates[k] * t)
    seg = 1
    for (i = 1; i <= k - 1; i++) {
        if (curve.times[i] <= t & t <= curve.times[i + 1]) {
            seg = i
            break
        }
    }
    w = (t - curve.times[seg]) / (curve.times[seg + 1] - curve.times[seg])
    return((1.0 - w) * curve.ln_dfs[seg] + w * curve.ln_dfs[seg + 1])
}

real scalar curve_discount_factor(struct ZeroCurve scalar curve, real scalar t)
{
    if (t == 0.0) return(1.0)
    return(exp(curve_log_discount(curve, t)))
}

real scalar curve_zero_rate(struct ZeroCurve scalar curve, real scalar t)
{
    return(-curve_log_discount(curve, t) / t)
}

real colvector curve_monthly_dfs(struct ZeroCurve scalar curve, real scalar n_months)
{
    real colvector dfs
    real scalar i
    dfs = J(n_months, 1, 0)
    for (i = 1; i <= n_months; i++) {
        dfs[i] = curve_discount_factor(curve, i / 12.0)
    }
    return(dfs)
}

real colvector curve_forward_grid(struct ZeroCurve scalar curve, real scalar dt, real scalar horizon)
{
    real colvector ln_d, prev, fwds
    real scalar i
    ln_d = J(horizon, 1, 0)
    for (i = 1; i <= horizon; i++) {
        ln_d[i] = curve_log_discount(curve, i * dt)
    }
    prev = J(horizon, 1, 0)
    if (horizon > 1) prev[2..horizon] = ln_d[1..(horizon - 1)]
    fwds = -(ln_d :- prev) :/ dt
    return(fwds)
}

real scalar max_par_repricing_error(struct ZeroCurve scalar curve, real matrix quotes)
{
    real scalar err, i, t_i, y_i, freq, n_c, c_half, pv, k, cf
    err = 0.0
    for (i = 1; i <= rows(quotes); i++) {
        t_i = quotes[i, 1]
        y_i = quotes[i, 2]
        freq = quotes[i, 3]
        if (t_i > 0.5) {
            n_c = round(t_i * freq)
            c_half = y_i / freq
            pv = 0.0
            for (k = 1; k <= n_c; k++) {
                cf = (k == n_c ? 1.0 + c_half : c_half)
                pv = pv + cf * curve_discount_factor(curve, k / freq)
            }
            err = max((err, abs(pv - 1.0)))
        }
    }
    return(err)
}

real scalar cpr_to_smm(real scalar cpr)
{
    return(-expm1(ln1p(-cpr) / 12.0))
}

real colvector cpr_to_smm_vec(real colvector cpr)
{
    return(-expm1(ln1p(-cpr) :/ 12.0))
}

real scalar psa_cpr(real scalar seasoning_month, real scalar mult, real scalar ramp, real scalar peak)
{
    return(min((mult * peak * min((seasoning_month / ramp, 1.0)), 1.0 - 1e-12)))
}

real scalar sda_cdr(real scalar seasoning_month, real scalar mult)
{
    real scalar base
    if (seasoning_month <= 30) base = 0.0002 * seasoning_month
    else if (seasoning_month <= 60) base = 0.0060
    else if (seasoning_month <= 120) base = 0.0060 - 0.000095 * (seasoning_month - 60)
    else base = 0.0003
    return(min((mult * base, 1.0 - 1e-12)))
}

real scalar pool_wac(struct DealDef scalar deal, real scalar idx_rate)
{
    real scalar rate
    if (deal.pool_coupon_type == "fixed") return(deal.pool_rate_or_spread)
    rate = max((idx_rate + deal.pool_rate_or_spread, deal.pool_floor))
    if (deal.pool_has_cap) rate = min((rate, deal.pool_cap))
    return(max((rate, 0.0)))
}

real scalar tranche_coupon(struct DealDef scalar deal, real scalar j, real scalar idx_rate)
{
    real scalar rate
    if (deal.tr_type[j] == "equity") return(0.0)
    if (deal.tr_type[j] == "fixed") return(deal.tr_rate[j])
    rate = max((idx_rate + deal.tr_rate[j], deal.tr_floor[j]))
    if (deal.tr_has_cap[j]) rate = min((rate, deal.tr_cap[j]))
    return(max((rate, 0.0)))
}

struct DetWfResult scalar run_det_waterfall(
    struct DealDef scalar deal,
    real scalar index_rate,
    real scalar forced_call_month
)
{
    real scalar term, lag, t_end, m, num_rated, equity_idx, i, j, k, u, period, age, beg
    real scalar wac, wac_m, mdr, smm, d_amt, surv, settle, gross_int, serv_fee, trust_fee, rem_n, sched_p, prep_p, end_b
    real scalar rec_in, loss_in, pipe_par, pipe_rec, bal, cum_dep, hi_q
    real colvector sched_par, sched_rec, sched_loss
    real matrix raw_p, real_p
    real colvector cur_bal, cum_prin, cur_pik, beg_bal, beg_pik, m_coupons, int_paid, pik_paid, unpaid_sen, reg_prin, div_prin, turbo_prin
    real colvector first_breach, breach_counts
    real scalar reserve_bal, call_month, max_imb, total_sources_all, total_uses_all, prev_pipe_par, prev_pipe_rec
    real scalar triggered, i_rem, res_draw, res_dep, is_last, res_target, rel, total_fees, draw, admin_paid, serv_paid, fees_paid, unpaid_fee
    real scalar any_breached, due, paid, shortfall, cure_pik, num, den, ratio, breached, req, applied, budget, rem, dp, dn, delta_i, cu, carry, xu
    real scalar dep, t_budget, t_rem, tidx, unalloc, p_rem, cure, ptail, sources, uses, cf, prin
    real matrix tranche_cf, tranche_prin, tranche_int
    real scalar oc_p1_num, oc_p1_den, oc_p1_ratio, oc_p1_req, oc_p1_div, oc_p1_post, has_oc_p1
    real matrix grp_tests
    real scalar n_gt, p_idx
    struct DetWfResult scalar res

    term = deal.term_months
    lag = deal.lag_months
    t_end = term + lag
    m = deal.num_tranches
    equity_idx = .
    for (j = 1; j <= m; j++) {
        if (deal.tr_type[j] == "equity") {
            equity_idx = j
            break
        }
    }
    num_rated = (missing(equity_idx) ? m : equity_idx - 1)

    /* Group coverage tests by tranche index, OC before IC */
    grp_tests = J(0, 2, 0)
    for (j = 1; j <= num_rated; j++) {
        for (k = 1; k <= deal.num_tests; k++) {
            if (deal.ct_tranche_idx[k] == j & deal.ct_type[k] == "oc") {
                grp_tests = grp_tests \ (j, k)
            }
        }
        for (k = 1; k <= deal.num_tests; k++) {
            if (deal.ct_tranche_idx[k] == j & deal.ct_type[k] == "ic") {
                grp_tests = grp_tests \ (j, k)
            }
        }
    }
    n_gt = rows(grp_tests)

    sched_par = J(term + lag + 2, 1, 0)
    sched_rec = J(term + lag + 2, 1, 0)
    sched_loss = J(term + lag + 2, 1, 0)
    raw_p = J(t_end, 16, 0)

    bal = deal.initial_balance
    cum_dep = 0.0
    for (period = 1; period <= t_end; period++) {
        age = deal.seasoning_months + period
        beg = bal
        if (period <= term & beg > 0.0) {
            wac = pool_wac(deal, index_rate)
            wac_m = wac / 12.0
            if (deal.default_type == "sda") mdr = cpr_to_smm(sda_cdr(age, deal.default_param))
            else mdr = cpr_to_smm(deal.default_param)
            if (deal.prepay_type == "psa") smm = cpr_to_smm(psa_cpr(age, deal.psa_mult, deal.psa_ramp, deal.psa_peak))
            else smm = cpr_to_smm(deal.psa_mult)
            d_amt = beg * mdr
            surv = max((beg - d_amt, 0.0))
            settle = period + lag
            sched_par[settle] = sched_par[settle] + d_amt
            sched_rec[settle] = sched_rec[settle] + d_amt * (1.0 - deal.lgd)
            sched_loss[settle] = sched_loss[settle] + d_amt * deal.lgd
            gross_int = surv * wac_m
            serv_fee = beg * (deal.servicing_fee_rate / 12.0)
            trust_fee = beg * (deal.trustee_fee_rate / 12.0)
            rem_n = term - period + 1
            if (period == term) sched_p = surv
            else if (deal.amortization == "bullet") sched_p = 0.0
            else if (wac_m > 0.0) sched_p = min((surv * (wac_m / expm1(rem_n * ln1p(wac_m))), surv))
            else sched_p = surv / rem_n
            prep_p = (period < term ? max((surv - sched_p, 0.0)) * smm : 0.0)
            cum_dep = cum_dep + d_amt + sched_p + prep_p
            end_b = (period == term ? 0.0 : max((deal.initial_balance - cum_dep, 0.0)))
        }
        else {
            smm = 0; mdr = 0; d_amt = 0; gross_int = 0; serv_fee = 0; trust_fee = 0; sched_p = 0; prep_p = 0; end_b = 0
        }
        rec_in = sched_rec[period]
        loss_in = sched_loss[period]
        hi_q = min((period + lag, rows(sched_par)))
        if (lag > 0 & period + 1 <= hi_q) {
            pipe_par = quadsum(sched_par[(period + 1)..hi_q])
            pipe_rec = quadsum(sched_rec[(period + 1)..hi_q])
        }
        else {
            pipe_par = 0.0
            pipe_rec = 0.0
        }
        raw_p[period, .] = (period, beg, smm, mdr, d_amt, gross_int, serv_fee, trust_fee, sched_p, prep_p, rec_in, loss_in, sched_p + prep_p + rec_in, end_b, pipe_par, pipe_rec)
        bal = end_b
    }

    cur_bal = deal.tr_init_bal
    cum_prin = J(m, 1, 0)
    cur_pik = J(m, 1, 0)
    reserve_bal = (deal.has_reserve ? deal.reserve_initial : 0.0)

    tranche_cf = J(t_end, m, 0)
    tranche_prin = J(t_end, m, 0)
    tranche_int = J(t_end, m, 0)
    real_p = J(t_end, 16, 0)

    first_breach = J(deal.num_tests, 1, .)
    breach_counts = J(deal.num_tests, 1, 0)
    has_oc_p1 = 0
    oc_p1_num = 0; oc_p1_den = 0; oc_p1_ratio = 0; oc_p1_req = 0; oc_p1_div = 0; oc_p1_post = 0
    call_month = .
    max_imb = 0.0
    total_sources_all = 0.0
    total_uses_all = 0.0
    prev_pipe_par = 0.0
    prev_pipe_rec = 0.0

    p_idx = 0
    for (period = 1; period <= t_end; period++) {
        p_idx = period
        beg = raw_p[period, 2]
        if (!missing(forced_call_month)) {
            triggered = (period == forced_call_month)
        }
        else if (deal.has_cleanup) {
            triggered = (period > 1 & beg > 0.0 & (beg / deal.initial_balance) <= deal.cleanup_call_factor)
        }
        else {
            triggered = 0
        }

        if (triggered) {
            call_month = period
            wac = pool_wac(deal, index_rate)
            sched_p = beg * deal.call_price_factor
            rec_in = prev_pipe_rec
            real_p[period, .] = (period, beg, 0, 0, 0, beg * (wac / 12.0), beg * (deal.servicing_fee_rate / 12.0), beg * (deal.trustee_fee_rate / 12.0), sched_p, 0, rec_in, max((prev_pipe_par - rec_in, 0.0)), sched_p + rec_in, 0, 0, 0)
        }
        else {
            real_p[period, .] = raw_p[period, .]
        }

        beg_bal = cur_bal
        beg_pik = cur_pik
        m_coupons = J(m, 1, 0)
        for (j = 1; j <= m; j++) m_coupons[j] = tranche_coupon(deal, j, index_rate) / 12.0
        int_paid = J(m, 1, 0)
        pik_paid = J(m, 1, 0)
        unpaid_sen = J(m, 1, 0)
        reg_prin = J(m, 1, 0)
        div_prin = J(m, 1, 0)
        turbo_prin = J(m, 1, 0)

        i_rem = real_p[period, 6]
        res_draw = 0.0
        res_dep = 0.0
        is_last = (triggered | period == t_end)
        end_b = real_p[period, 14]
        if (deal.has_reserve) {
            res_target = (is_last | end_b <= 1e-12 ? 0.0 : max((deal.reserve_target, deal.reserve_factor * end_b)))
            if (reserve_bal > res_target) {
                rel = reserve_bal - res_target
                reserve_bal = reserve_bal - rel
                res_draw = res_draw + rel
                i_rem = i_rem + rel
            }
        }
        else {
            res_target = 0.0
        }

        trust_fee = real_p[period, 8]
        serv_fee = real_p[period, 7]
        total_fees = trust_fee + serv_fee
        if (i_rem < total_fees & reserve_bal > 0.0) {
            draw = min((total_fees - i_rem, reserve_bal))
            reserve_bal = reserve_bal - draw
            res_draw = res_draw + draw
            i_rem = i_rem + draw
        }
        admin_paid = min((max((i_rem, 0.0)), trust_fee))
        i_rem = i_rem - admin_paid
        serv_paid = min((max((i_rem, 0.0)), serv_fee))
        i_rem = i_rem - serv_paid
        fees_paid = admin_paid + serv_paid
        unpaid_fee = max((total_fees - fees_paid, 0.0))

        any_breached = 0
        for (j = 1; j <= num_rated; j++) {
            due = (beg_bal[j] + beg_pik[j]) * m_coupons[j]
            if (!deal.tr_defer[j] & i_rem < due & reserve_bal > 0.0) {
                draw = min((due - i_rem, reserve_bal))
                reserve_bal = reserve_bal - draw
                res_draw = res_draw + draw
                i_rem = i_rem + draw
            }
            paid = min((max((i_rem, 0.0)), due))
            i_rem = i_rem - paid
            int_paid[j] = int_paid[j] + paid
            shortfall = max((due - paid, 0.0))
            if (shortfall > 0.0) {
                if (deal.tr_defer[j]) cur_pik[j] = cur_pik[j] + shortfall
                else unpaid_sen[j] = unpaid_sen[j] + shortfall
            }
            if (deal.tr_defer[j] & beg_pik[j] > 0.0 & i_rem > 0.0) {
                cure_pik = min((i_rem, beg_pik[j], cur_pik[j]))
                i_rem = i_rem - cure_pik
                cur_pik[j] = cur_pik[j] - cure_pik
                pik_paid[j] = pik_paid[j] + cure_pik
            }

            for (i = 1; i <= n_gt; i++) {
                if (grp_tests[i, 1] != j) continue
                k = grp_tests[i, 2]
                if (deal.ct_type[k] == "oc") {
                    num = end_b + real_p[period, 13] + deal.ct_haircut[k] * real_p[period, 16]
                    den = quadsum(cur_bal[1..j] + cur_pik[1..j])
                    if (den <= 1e-15) {
                        ratio = .; breached = 0; req = 0.0; applied = 0.0
                    }
                    else {
                        ratio = num / den
                        if (ratio < deal.ct_trigger[k]) {
                            req = max((0.0, den - num / deal.ct_trigger[k]))
                            budget = min((max((i_rem, 0.0)), req, den))
                            rem = budget
                            for (u = 1; u <= j; u++) {
                                if (rem <= 0.0) break
                                if (cur_pik[u] > 0.0) {
                                    dp = min((rem, cur_pik[u]))
                                    cur_pik[u] = cur_pik[u] - dp
                                    pik_paid[u] = pik_paid[u] + dp
                                    rem = rem - dp
                                }
                                if (rem > 0.0 & cur_bal[u] > 0.0) {
                                    dn = min((rem, cur_bal[u]))
                                    cum_prin[u] = cum_prin[u] + dn
                                    cur_bal[u] = max((deal.tr_init_bal[u] - cum_prin[u], 0.0))
                                    div_prin[u] = div_prin[u] + dn
                                    rem = rem - dn
                                }
                            }
                            applied = budget - rem
                            i_rem = i_rem - applied
                            breached = 1
                        }
                        else {
                            breached = 0; req = 0.0; applied = 0.0
                        }
                    }
                    if (period == 1 & k == 1 & !has_oc_p1) {
                        has_oc_p1 = 1
                        oc_p1_num = num
                        oc_p1_den = den
                        oc_p1_ratio = ratio
                        oc_p1_req = req
                        oc_p1_div = applied
                        oc_p1_post = (den > applied ? num / (den - applied) : .)
                    }
                }
                else {
                    num = max((real_p[period, 6] - serv_fee - trust_fee, 0.0))
                    den = quadsum((cur_bal[1..j] + cur_pik[1..j]) :* m_coupons[1..j])
                    if (den <= 1e-15) {
                        ratio = .; breached = 0; req = 0.0; applied = 0.0
                    }
                    else {
                        ratio = num / den
                        if (ratio < deal.ct_trigger[k]) {
                            delta_i = max((0.0, den - num / deal.ct_trigger[k]))
                            req = 0.0
                            for (u = 1; u <= j; u++) {
                                cu = m_coupons[u]
                                carry = cur_bal[u] + cur_pik[u]
                                if (cu > 0.0 & carry > 0.0 & delta_i > 0.0) {
                                    xu = min((carry, delta_i / cu))
                                    req = req + xu
                                    delta_i = max((0.0, delta_i - cu * xu))
                                }
                            }
                            budget = min((max((i_rem, 0.0)), req))
                            rem = budget
                            for (u = 1; u <= j; u++) {
                                if (rem <= 0.0) break
                                if (cur_pik[u] > 0.0) {
                                    dp = min((rem, cur_pik[u]))
                                    cur_pik[u] = cur_pik[u] - dp
                                    pik_paid[u] = pik_paid[u] + dp
                                    rem = rem - dp
                                }
                                if (rem > 0.0 & cur_bal[u] > 0.0) {
                                    dn = min((rem, cur_bal[u]))
                                    cum_prin[u] = cum_prin[u] + dn
                                    cur_bal[u] = max((deal.tr_init_bal[u] - cum_prin[u], 0.0))
                                    div_prin[u] = div_prin[u] + dn
                                    rem = rem - dn
                                }
                            }
                            applied = budget - rem
                            i_rem = i_rem - applied
                            breached = 1
                        }
                        else {
                            breached = 0; req = 0.0; applied = 0.0
                        }
                    }
                }
                if (breached) {
                    any_breached = 1
                    breach_counts[k] = breach_counts[k] + 1
                    if (missing(first_breach[k])) first_breach[k] = period
                }
            }
        }

        if (deal.has_reserve & reserve_bal < res_target & i_rem > 0.0) {
            dep = min((i_rem, res_target - reserve_bal))
            reserve_bal = reserve_bal + dep
            res_dep = res_dep + dep
            i_rem = i_rem - dep
        }

        if (deal.turbo_enabled & period >= deal.turbo_start_month & i_rem > 0.0 & (!deal.turbo_on_breach_only | any_breached)) {
            t_budget = deal.turbo_share * i_rem
            t_rem = t_budget
            for (i = 1; i <= rows(deal.turbo_targets); i++) {
                if (t_rem <= 0.0) break
                tidx = deal.turbo_targets[i]
                if (tidx > num_rated) continue
                if (cur_pik[tidx] > 0.0) {
                    dp = min((t_rem, cur_pik[tidx]))
                    cur_pik[tidx] = cur_pik[tidx] - dp
                    pik_paid[tidx] = pik_paid[tidx] + dp
                    t_rem = t_rem - dp
                }
                if (t_rem > 0.0 & cur_bal[tidx] > 0.0) {
                    dn = min((t_rem, cur_bal[tidx]))
                    cum_prin[tidx] = cum_prin[tidx] + dn
                    cur_bal[tidx] = max((deal.tr_init_bal[tidx] - cum_prin[tidx], 0.0))
                    turbo_prin[tidx] = turbo_prin[tidx] + dn
                    t_rem = t_rem - dn
                }
            }
            i_rem = i_rem - (t_budget - t_rem)
        }

        unalloc = 0.0
        if (!missing(equity_idx)) int_paid[equity_idx] = int_paid[equity_idx] + max((i_rem, 0.0))
        else unalloc = unalloc + max((i_rem, 0.0))

        p_rem = real_p[period, 13]
        if (unpaid_fee > 0.0 & p_rem > 0.0) {
            cure = min((p_rem, unpaid_fee))
            p_rem = p_rem - cure
            fees_paid = fees_paid + cure
        }
        for (j = 1; j <= num_rated; j++) {
            if (unpaid_sen[j] > 0.0 & p_rem > 0.0) {
                cure = min((p_rem, unpaid_sen[j]))
                p_rem = p_rem - cure
                int_paid[j] = int_paid[j] + cure
                unpaid_sen[j] = unpaid_sen[j] - cure
            }
        }
        for (j = 1; j <= num_rated; j++) {
            if (p_rem <= 0.0) break
            if (cur_pik[j] > 0.0) {
                dp = min((p_rem, cur_pik[j]))
                cur_pik[j] = cur_pik[j] - dp
                pik_paid[j] = pik_paid[j] + dp
                p_rem = p_rem - dp
            }
            if (p_rem > 0.0 & cur_bal[j] > 0.0) {
                dn = min((p_rem, cur_bal[j]))
                cum_prin[j] = cum_prin[j] + dn
                cur_bal[j] = max((deal.tr_init_bal[j] - cum_prin[j], 0.0))
                reg_prin[j] = reg_prin[j] + dn
                p_rem = p_rem - dn
            }
        }
        if (!missing(equity_idx)) {
            ptail = max((p_rem, 0.0))
            reg_prin[equity_idx] = reg_prin[equity_idx] + ptail
            cum_prin[equity_idx] = cum_prin[equity_idx] + ptail
            cur_bal[equity_idx] = max((deal.tr_init_bal[equity_idx] - cum_prin[equity_idx], 0.0))
        }
        else {
            unalloc = unalloc + max((p_rem, 0.0))
        }

        sources = real_p[period, 6] + real_p[period, 13] + res_draw
        uses = fees_paid + res_dep + unalloc
        for (j = 1; j <= m; j++) {
            cf = int_paid[j] + pik_paid[j] + reg_prin[j] + div_prin[j] + turbo_prin[j]
            prin = reg_prin[j] + div_prin[j] + turbo_prin[j]
            uses = uses + cf
            tranche_cf[period, j] = cf
            tranche_prin[period, j] = prin
            tranche_int[period, j] = int_paid[j] + pik_paid[j]
        }
        max_imb = max((max_imb, abs(sources - uses)))
        total_sources_all = total_sources_all + sources
        total_uses_all = total_uses_all + uses

        prev_pipe_par = real_p[period, 15]
        prev_pipe_rec = real_p[period, 16]
        if (triggered) break
    }

    real_p = real_p[1..p_idx, .]
    res.periods_executed = p_idx
    res.call_executed_month = call_month
    res.max_period_imbalance = max_imb
    res.total_sources_minus_uses = total_sources_all - total_uses_all
    res.total_interest = quadsum(real_p[., 6])
    res.total_scheduled_principal = quadsum(real_p[., 9])
    res.total_prepayments = quadsum(real_p[., 10])
    res.total_defaults = quadsum(real_p[., 5])
    res.total_recoveries = quadsum(real_p[., 11])
    res.total_realized_losses = quadsum(real_p[., 12])
    res.balance_conservation_error = abs(deal.initial_balance - (real_p[p_idx, 14] + real_p[p_idx, 15] + res.total_scheduled_principal + res.total_prepayments + res.total_recoveries + res.total_realized_losses))
    res.ending_balances = cur_bal
    res.first_breach_period = first_breach
    res.breach_counts = breach_counts
    res.tranche_cf = tranche_cf[1..p_idx, .]
    res.tranche_prin = tranche_prin[1..p_idx, .]
    res.tranche_int = tranche_int[1..p_idx, .]
    res.snapshots = real_p
    res.has_oc_p1 = has_oc_p1
    res.oc_p1_num = oc_p1_num
    res.oc_p1_den = oc_p1_den
    res.oc_p1_ratio = oc_p1_ratio
    res.oc_p1_req = oc_p1_req
    res.oc_p1_div = oc_p1_div
    res.oc_p1_post = oc_p1_post
    return(res)
}

real rowvector solve_irr(real scalar initial_outflow, real colvector cfs)
{
    real scalar n, f0, lo, hi, u, u_min, iters, r_m, res_npv
    real colvector t
    struct BrentCtx scalar ctx

    n = rows(cfs)
    t = (1::n)
    ctx.mode = 2
    ctx.vec_a = cfs
    ctx.vec_b = t
    ctx.target = initial_outflow

    f0 = brent_obj_eval(0.0, ctx)
    if (abs(f0) <= 1e-14) {
        u = 0.0
    }
    else if (f0 > 0.0) {
        lo = 0.0
        hi = 0.01
        while (brent_obj_eval(hi, ctx) > 0.0 & hi < 50.0) {
            lo = hi
            hi = hi * 2.0
        }
        iters = 0
        u = brent_solve(lo, hi, ctx, 1e-15, 4.0 * epsilon(1.0), 200, iters)
    }
    else {
        u_min = -min((650.0 / n, 20.0))
        hi = 0.0
        lo = max((-0.005, u_min))
        while (brent_obj_eval(lo, ctx) < 0.0 & lo > u_min) {
            hi = lo
            lo = max((lo * 2.0, u_min))
        }
        iters = 0
        u = brent_solve(lo, hi, ctx, 1e-15, 4.0 * epsilon(1.0), 200, iters)
    }
    r_m = expm1(u)
    res_npv = brent_obj_eval(u, ctx)
    return((r_m, 12.0 * r_m, 2.0 * expm1(6.0 * u), expm1(12.0 * u), res_npv))
}

real rowvector solve_spread_over_dcf(real colvector dcf, real scalar target_price)
{
    real scalar n, f0, lo, hi, s_min, s_star, iters
    real colvector t_yr
    struct BrentCtx scalar ctx

    n = rows(dcf)
    t_yr = (1::n) :/ 12.0
    ctx.mode = 2
    ctx.vec_a = dcf
    ctx.vec_b = t_yr
    ctx.target = target_price

    f0 = brent_obj_eval(0.0, ctx)
    if (abs(f0) <= 1e-14) return((0.0, f0))
    if (f0 > 0.0) {
        lo = 0.0
        hi = 0.02
        while (brent_obj_eval(hi, ctx) > 0.0 & hi < 50.0) {
            lo = hi
            hi = hi * 2.0
        }
    }
    else {
        s_min = -min((600.0 / max((n / 12.0, 1.0)), 20.0))
        hi = 0.0
        lo = max((-0.02, s_min))
        while (brent_obj_eval(lo, ctx) < 0.0 & lo > s_min) {
            hi = lo
            lo = max((lo * 2.0, s_min))
        }
    }
    iters = 0
    s_star = brent_solve(lo, hi, ctx, 1e-15, 4.0 * epsilon(1.0), 200, iters)
    return((s_star, brent_obj_eval(s_star, ctx)))
}

struct TrancheMetric colvector analyze_all_tranches(
    struct DealDef scalar deal,
    struct DetWfResult scalar wf,
    struct ZeroCurve scalar curve,
    real scalar index_rate,
    real colvector candidate_calls
)
{
    real scalar m, j, k, has_calls, n_calls, cm, nat_m, total_prin, wal, price, r_m, u, pv_sum, mac_dur, mod_dur, conv, dv01, loss
    real scalar best_m, best_bey, best_ear, scen_m, scen_bey, scen_ear
    real colvector cfs, prin, t, pv_vec, dfs
    real rowvector irr, zs, mirr, cirr
    struct DealDef scalar no_cleanup
    struct DetWfResult scalar wf_no_cleanup
    struct DetWfResult vector ytw_wfs
    struct TrancheMetric colvector out

    m = deal.num_tranches
    out = TrancheMetric(m, 1)
    has_calls = (rows(candidate_calls) > 0)
    n_calls = rows(candidate_calls)

    if (has_calls) {
        if (!missing(wf.call_executed_month)) {
            no_cleanup = deal
            no_cleanup.has_cleanup = 0
            wf_no_cleanup = run_det_waterfall(no_cleanup, index_rate, .)
        }
        ytw_wfs = DetWfResult(n_calls, 1)
        for (k = 1; k <= n_calls; k++) {
            ytw_wfs[k] = run_det_waterfall(deal, index_rate, candidate_calls[k])
        }
    }

    for (j = 1; j <= m; j++) {
        cfs = wf.tranche_cf[., j]
        prin = wf.tranche_prin[., j]
        t = (1::rows(cfs))
        total_prin = quadsum(prin)
        wal = (total_prin > 0.0 ? quadsum((t :/ 12.0) :* prin) / total_prin : 0.0)
        price = deal.tr_price[j] * deal.tr_init_bal[j]
        irr = solve_irr(price, cfs)
        r_m = irr[1]
        u = ln1p(r_m)
        pv_vec = cfs :* exp(-t * u)
        pv_sum = quadsum(pv_vec)
        mac_dur = quadsum((t :/ 12.0) :* pv_vec) / pv_sum
        mod_dur = mac_dur / (1.0 + r_m)
        conv = quadsum((t :* (t :+ 1.0) :/ 144.0) :* pv_vec) / (pv_sum * (1.0 + r_m)^2)
        dv01 = pv_sum * mod_dur * 1e-4

        dfs = curve_monthly_dfs(curve, rows(cfs))
        zs = solve_spread_over_dcf(cfs :* dfs, price)

        if (has_calls) {
            nat_m = (!missing(wf.call_executed_month) ? wf.call_executed_month : wf.periods_executed)
            best_m = nat_m
            best_bey = irr[3]
            best_ear = irr[4]
            if (!missing(wf.call_executed_month)) {
                mirr = solve_irr(price, wf_no_cleanup.tranche_cf[., j])
                scen_m = wf_no_cleanup.periods_executed
                scen_bey = mirr[3]
                scen_ear = mirr[4]
                if (scen_bey < best_bey) {
                    best_m = scen_m; best_bey = scen_bey; best_ear = scen_ear
                }
            }
            for (k = 1; k <= n_calls; k++) {
                cirr = solve_irr(price, ytw_wfs[k].tranche_cf[., j])
                scen_m = candidate_calls[k]
                scen_bey = cirr[3]
                scen_ear = cirr[4]
                if (scen_bey < best_bey) {
                    best_m = scen_m; best_bey = scen_bey; best_ear = scen_ear
                }
            }
        }
        else {
            best_m = .; best_bey = .; best_ear = .
        }

        loss = wf.ending_balances[j]
        out[j].name = deal.tr_name[j]
        out[j].initial_balance = deal.tr_init_bal[j]
        out[j].wal_years = wal
        out[j].irr_periodic = irr[1]
        out[j].irr_nominal_annual = irr[2]
        out[j].irr_bey = irr[3]
        out[j].irr_ear = irr[4]
        out[j].irr_npv_residual = irr[5]
        out[j].macaulay_duration = mac_dur
        out[j].modified_duration = mod_dur
        out[j].analytic_convexity = conv
        out[j].dv01 = dv01
        out[j].z_spread_bps = zs[1] * 10000.0
        out[j].ytw_bey = best_bey
        out[j].ytw_ear = best_ear
        out[j].ytw_worst_month = best_m
        out[j].total_interest = quadsum(wf.tranche_int[., j])
        out[j].total_principal = total_prin
        out[j].principal_loss = loss
        out[j].loss_severity = loss / deal.tr_init_bal[j]
    }
    return(out)
}

real scalar basel_asset_correlation_corp(real scalar pd_val)
{
    real scalar psi
    psi = -expm1(-50.0 * pd_val) / (-expm1(-50.0))
    return(0.12 * psi + 0.24 * (1.0 - psi))
}

real scalar basel_maturity_adjustment_corp(real scalar pd_val, real scalar maturity_years)
{
    real scalar m, b
    m = max((1.0, min((5.0, maturity_years))))
    b = (0.11852 - 0.05478 * ln(pd_val))^2
    return((1.0 + (m - 2.5) * b) / (1.0 - 1.5 * b))
}

real scalar loan_eir_from_bals(struct LoanSpec scalar spec, real scalar coupon_rate, real colvector bals)
{
    real scalar r_m, n, net_outflow
    real colvector nxt, cfs
    real rowvector irr
    r_m = coupon_rate / 12.0
    n = rows(bals)
    nxt = J(n, 1, 0)
    if (n > 1) nxt[1..(n - 1)] = bals[2..n]
    cfs = rowmax((bals :- nxt, J(n, 1, 0))) :+ bals * r_m
    net_outflow = spec.drawn_principal * (1.0 - spec.origination_fee_rate) + spec.transaction_cost
    irr = solve_irr(net_outflow, cfs)
    return(irr[4])
}

struct RarocAnalyticFull scalar solve_raroc_analytic_full(struct LoanSpec scalar spec)
{
    real scalar rho, ma, cond_pd, k, ead, el, ec, rwa
    real scalar int_inc, fee_inc, cap_ret, fund_cost, op_cost, pre_tax, post_tax
    real scalar req_spread, c_star, horizon, eir
    real colvector bals
    struct RarocAnalyticFull scalar res

    rho = basel_asset_correlation_corp(spec.pd)
    ma = basel_maturity_adjustment_corp(spec.pd, spec.maturity_years)
    cond_pd = normal((invnormal(spec.pd) + sqrt(rho) * invnormal(spec.confidence_level)) / sqrt(1.0 - rho))
    k = max(((spec.lgd * cond_pd - spec.pd * spec.lgd) * ma, 0.0))
    ead = spec.drawn_principal + spec.ccf * spec.undrawn_commitment
    el = ead * spec.pd * spec.lgd
    ec = ead * k
    rwa = 12.5 * ec

    int_inc = spec.coupon_rate * spec.drawn_principal
    fee_inc = spec.origination_fee_rate * spec.drawn_principal + spec.commitment_fee_rate * spec.undrawn_commitment
    cap_ret = spec.capital_return_rate * ec
    fund_cost = spec.funding_rate * spec.drawn_principal
    op_cost = spec.operating_cost_rate * ead + spec.fixed_operating_cost
    pre_tax = int_inc + fee_inc + cap_ret - fund_cost - op_cost - el
    post_tax = (1.0 - spec.tax_rate) * pre_tax

    res.ead = ead
    res.asset_correlation = rho
    res.maturity_adjustment = ma
    res.capital_ratio_k = k
    res.expected_loss = el
    res.economic_capital = ec
    res.risk_weighted_assets = rwa
    res.initial_coupon_raroc_pre_tax = pre_tax / ec
    res.initial_coupon_raroc_after_tax = post_tax / ec
    res.initial_coupon_eva = post_tax - spec.hurdle_rate * ec

    req_spread = spec.hurdle_rate / (1.0 - spec.tax_rate) - spec.capital_return_rate
    c_star = spec.funding_rate + (op_cost + el - fee_inc + req_spread * ec) / spec.drawn_principal

    pre_tax = c_star * spec.drawn_principal + fee_inc + cap_ret - fund_cost - op_cost - el
    post_tax = (1.0 - spec.tax_rate) * pre_tax
    horizon = max((1, round(spec.maturity_years * 12.0)))
    bals = level_pay_beg_balances(spec.drawn_principal, c_star, horizon)
    eir = loan_eir_from_bals(spec, c_star, bals)

    res.breakeven_coupon = c_star
    res.credit_spread_over_ftp_bps = (c_star - spec.funding_rate) * 10000.0
    res.achieved_raroc_after_tax = post_tax / ec
    res.eva_residual = post_tax - spec.hurdle_rate * ec
    res.eir_at_hurdle = eir
    res.raroc_pre_tax = pre_tax / ec
    res.raroc_after_tax = post_tax / ec
    return(res)
}

real rowvector var_and_es_acerbi_tasche(real colvector losses, real scalar alpha)
{
    real colvector s
    real scalar n, h, lo, hi, g, var_val, alpha_n, m0, bw, tail_sum, es_val
    s = sort(losses, 1)
    n = rows(s)
    if (n == 1) return((s[1], s[1]))
    h = alpha * (n - 1)
    lo = min((floor(h), n - 1)) + 1
    hi = min((lo + 1, n))
    g = h - floor(h)
    var_val = (1.0 - g) * s[lo] + g * s[hi]
    alpha_n = alpha * n
    m0 = min((floor(alpha_n), n - 1))
    bw = (m0 + 1) - alpha_n
    tail_sum = (m0 + 2 <= n ? quadsum(s[(m0 + 2)..n]) : 0.0)
    es_val = (bw * s[m0 + 1] + tail_sum) / (n * (1.0 - alpha))
    return((var_val, es_val))
}

real scalar type7_quantile(real colvector sorted_x, real scalar p)
{
    real scalar n, h, lo, hi, g
    n = rows(sorted_x)
    if (n == 1) return(sorted_x[1])
    h = p * (n - 1)
    lo = min((floor(h), n - 1)) + 1
    hi = min((lo + 1, n))
    g = h - floor(h)
    return((1.0 - g) * sorted_x[lo] + g * sorted_x[hi])
}

struct McWfOut scalar run_mc_waterfall_vec(
    struct DealDef scalar deal,
    struct ZeroCurve scalar curve,
    real scalar num_paths,
    real scalar seed,
    real scalar prepay_shock_vol
)
{
    real scalar term, lag, horizon, dt, m, num_rated, equity_idx, num_tests, j, k, i, u, p_idx, period, age
    real scalar kappa, sigma, corr_rc, corr_rp, corr_cp, exp_k, vol_step, prepay_drift
    real scalar inv_init, serv_m, trust_m, has_res, rem_n, hi_q, cr_cap, t_yr, oas_dec, oas_res, oas_disc_sum, oas_sdur, target_price
    real scalar half, pv_mean, pv_std, wal_std
    real matrix corr_mat, chol, Z0_h, Z1_h, Z2_h, Z0, Z1, Z2, eps_r, eps_p, short_rates, discount_factors, prepay_shocks
    real matrix sched_rec, cur_bal, cum_prin, cur_pik, pv_acc, wal_num, wal_den, mean_disc_cf, breach_ever
    real matrix m_coupons, beg_bal_t, beg_pik_t, int_paid, pik_paid, unpaid_sen, reg_prin, div_prin, turbo_prin
    real matrix grp_tests
    real colvector idx_odd, idx_even, fwds, t_grid, hw_shifts, x_state, cum_r, mdr_sched, base_cpr_sched
    real colvector bal, cum_dep, active, prev_pipe_rec, reserve_bal, beg, triggered, normal, act_f
    real colvector wac, wac_m, gross_int, serv_fee, trust_fee, sched_p, prep_p, rec_in, end_b, pipe_rec, tot_prin
    real colvector cpr, smm, d_amt, surv, sp, pp, eb, idx_n, idx_t, is_last, res_target, rel, tot_fees, f_draw, admin_p, serv_p, unpaid_fee
    real colvector any_breached, due, d_r, paid, shortfall, cure_pik, num_v, den_v, br, req, rem, budget, dp, dn, delta_i, cu, carry, ok, xu
    real colvector dep, t_on, t_budget, t_rem, pt, cf, prin, dcf, pvs, wals, losses, s_pvs, t_yr_vec, oas_disc
    real colvector zeros_n, ones_n, i_rem, p_rem, c_fee, c_int, cr
    real rowvector ves, oas_sol
    struct McWfOut scalar res
    struct McTrancheOut colvector t_out

    term = deal.term_months
    lag = deal.lag_months
    horizon = term + lag
    dt = 1.0 / 12.0
    m = deal.num_tranches
    equity_idx = .
    for (j = 1; j <= m; j++) {
        if (deal.tr_type[j] == "equity") {
            equity_idx = j
            break
        }
    }
    num_rated = (missing(equity_idx) ? m : equity_idx - 1)
    num_tests = deal.num_tests

    grp_tests = J(0, 2, 0)
    for (j = 1; j <= num_rated; j++) {
        for (k = 1; k <= num_tests; k++) {
            if (deal.ct_tranche_idx[k] == j & deal.ct_type[k] == "oc") grp_tests = grp_tests \ (j, k)
        }
        for (k = 1; k <= num_tests; k++) {
            if (deal.ct_tranche_idx[k] == j & deal.ct_type[k] == "ic") grp_tests = grp_tests \ (j, k)
        }
    }

    kappa = 0.15; sigma = 0.012; corr_rc = -0.25; corr_rp = -0.35; corr_cp = 0.20
    corr_mat = (1.0, corr_rc, corr_rp \ corr_rc, 1.0, corr_cp \ corr_rp, corr_cp, 1.0)
    chol = cholesky(corr_mat)

    rseed(seed)
    half = floor((num_paths + 1) / 2)
    Z0_h = rnormal(half, horizon, 0, 1)
    Z1_h = rnormal(half, horizon, 0, 1)
    Z2_h = rnormal(half, horizon, 0, 1)

    idx_odd = (1::half) :* 2 :- 1
    idx_even = (1::half) :* 2
    Z0 = J(2 * half, horizon, 0); Z0[idx_odd, .] = Z0_h; Z0[idx_even, .] = -Z0_h
    Z1 = J(2 * half, horizon, 0); Z1[idx_odd, .] = Z1_h; Z1[idx_even, .] = -Z1_h
    Z2 = J(2 * half, horizon, 0); Z2[idx_odd, .] = Z2_h; Z2[idx_even, .] = -Z2_h
    if (2 * half > num_paths) {
        Z0 = Z0[1..num_paths, .]
        Z1 = Z1[1..num_paths, .]
        Z2 = Z2[1..num_paths, .]
    }

    eps_r = chol[1, 1] * Z0
    eps_p = chol[3, 1] * Z0 + chol[3, 2] * Z1 + chol[3, 3] * Z2

    fwds = curve_forward_grid(curve, dt, horizon)
    t_grid = (1::horizon) * dt
    hw_shifts = fwds :+ (sigma * sigma / (2.0 * kappa * kappa)) * (1.0 :- exp(-kappa * t_grid)):^2
    exp_k = exp(-kappa * dt)
    vol_step = sigma * sqrt(abs(expm1(-2.0 * kappa * dt)) / (2.0 * kappa))

    short_rates = J(num_paths, horizon, 0)
    discount_factors = J(num_paths, horizon, 0)
    x_state = J(num_paths, 1, 0)
    cum_r = J(num_paths, 1, 0)
    for (i = 1; i <= horizon; i++) {
        x_state = x_state * exp_k :+ vol_step * eps_r[., i]
        short_rates[., i] = x_state :+ hw_shifts[i]
        cum_r = cum_r :+ short_rates[., i] * dt
        discount_factors[., i] = exp(-cum_r)
    }

    prepay_drift = -0.5 * prepay_shock_vol * prepay_shock_vol
    prepay_shocks = (prepay_shock_vol > 0.0 ? prepay_shock_vol * eps_p :+ prepay_drift : J(num_paths, horizon, 0))

    mdr_sched = J(term, 1, 0)
    base_cpr_sched = J(term, 1, 0)
    for (i = 1; i <= term; i++) {
        mdr_sched[i] = cpr_to_smm(sda_cdr(deal.seasoning_months + i, deal.default_param))
        base_cpr_sched[i] = psa_cpr(deal.seasoning_months + i, deal.psa_mult, deal.psa_ramp, deal.psa_peak)
    }

    zeros_n = J(num_paths, 1, 0)
    ones_n = J(num_paths, 1, 1)
    bal = J(num_paths, 1, deal.initial_balance)
    cum_dep = zeros_n
    active = ones_n
    sched_rec = J(num_paths, horizon + lag + 2, 0)
    prev_pipe_rec = zeros_n

    cur_bal = J(num_paths, m, 1) * diag(deal.tr_init_bal)
    cum_prin = J(num_paths, m, 0)
    cur_pik = J(num_paths, m, 0)
    reserve_bal = J(num_paths, 1, (deal.has_reserve ? deal.reserve_initial : 0.0))

    pv_acc = J(num_paths, m, 0)
    wal_num = J(num_paths, m, 0)
    wal_den = J(num_paths, m, 0)
    mean_disc_cf = J(horizon, m, 0)
    breach_ever = J(num_paths, num_tests, 0)

    inv_init = 1.0 / deal.initial_balance
    serv_m = deal.servicing_fee_rate / 12.0
    trust_m = deal.trustee_fee_rate / 12.0
    has_res = deal.has_reserve

    for (p_idx = 1; p_idx <= horizon; p_idx++) {
        if (sum(active) == 0) break
        period = p_idx
        beg = bal

        if (deal.has_cleanup & period > 1) {
            triggered = active :& (beg :> 0.0) :& ((beg * inv_init) :<= deal.cleanup_call_factor)
        }
        else {
            triggered = zeros_n
        }
        normal = active :& (1 :- triggered)

        wac = rowmax((short_rates[., p_idx] :+ deal.pool_rate_or_spread, J(num_paths, 1, deal.pool_floor)))
        if (deal.pool_has_cap) wac = rowmin((wac, J(num_paths, 1, deal.pool_cap)))
        wac_m = rowmax((wac, zeros_n)) :/ 12.0

        gross_int = zeros_n
        serv_fee = zeros_n
        trust_fee = zeros_n
        sched_p = zeros_n
        prep_p = zeros_n
        rec_in = zeros_n
        end_b = zeros_n
        pipe_rec = zeros_n

        if (period <= term) {
            idx_n = selectindex(normal :& (beg :> 0.0))
            if (rows(idx_n) > 0) {
                bn = beg[idx_n]
                mdr = mdr_sched[p_idx]
                cpr = rowmin((rowmax((base_cpr_sched[p_idx] * exp(prepay_shocks[idx_n, p_idx]), J(rows(idx_n), 1, 0))), J(rows(idx_n), 1, 1.0 - 1e-12)))
                smm = cpr_to_smm_vec(cpr)
                d_amt = bn * mdr
                surv = rowmax((bn :- d_amt, J(rows(idx_n), 1, 0)))
                sched_rec[idx_n, period + lag] = sched_rec[idx_n, period + lag] + d_amt * (1.0 - deal.lgd)
                sp = wac_m[idx_n]
                gross_int[idx_n] = surv :* sp
                serv_fee[idx_n] = bn * serv_m
                trust_fee[idx_n] = bn * trust_m
                rem_n = term - period + 1
                if (period == term) {
                    sched_p[idx_n] = surv
                    prep_p[idx_n] = J(rows(idx_n), 1, 0)
                    end_b[idx_n] = J(rows(idx_n), 1, 0)
                }
                else {
                    eb = (sp :> 0.0)
                    pp = eb :* rowmin((surv :* (sp :/ rowmax((expm1(rem_n * ln1p(sp)), J(rows(idx_n), 1, 1e-300)))), surv)) :+ (1 :- eb) :* (surv :/ rem_n)
                    eb = rowmax((surv :- pp, J(rows(idx_n), 1, 0))) :* smm
                    cum_dep[idx_n] = cum_dep[idx_n] + d_amt + pp + eb
                    sched_p[idx_n] = pp
                    prep_p[idx_n] = eb
                    end_b[idx_n] = rowmax((deal.initial_balance :- cum_dep[idx_n], J(rows(idx_n), 1, 0)))
                }
            }
        }

        rec_in = normal :* sched_rec[., period]
        if (lag > 0) {
            hi_q = min((period + lag, cols(sched_rec)))
            if (period + 1 <= hi_q) pipe_rec = normal :* rowsum(sched_rec[., (period + 1)..hi_q])
        }

        idx_t = selectindex(triggered)
        if (rows(idx_t) > 0) {
            gross_int[idx_t] = beg[idx_t] :* wac_m[idx_t]
            serv_fee[idx_t] = beg[idx_t] * serv_m
            trust_fee[idx_t] = beg[idx_t] * trust_m
            sched_p[idx_t] = beg[idx_t] * deal.call_price_factor
            rec_in[idx_t] = prev_pipe_rec[idx_t]
            end_b[idx_t] = J(rows(idx_t), 1, 0)
            pipe_rec[idx_t] = J(rows(idx_t), 1, 0)
        }

        tot_prin = sched_p + prep_p + rec_in
        m_coupons = J(num_paths, m, 0)
        for (j = 1; j <= m; j++) {
            if (deal.tr_type[j] != "equity") {
                cr = rowmax((short_rates[., p_idx] :+ deal.tr_rate[j], J(num_paths, 1, deal.tr_floor[j])))
                if (deal.tr_has_cap[j]) cr = rowmin((cr, J(num_paths, 1, deal.tr_cap[j])))
                m_coupons[., j] = rowmax((cr, zeros_n)) :/ 12.0
            }
        }

        beg_bal_t = cur_bal
        beg_pik_t = cur_pik
        int_paid = J(num_paths, m, 0)
        pik_paid = J(num_paths, m, 0)
        unpaid_sen = J(num_paths, m, 0)
        reg_prin = J(num_paths, m, 0)
        div_prin = J(num_paths, m, 0)
        turbo_prin = J(num_paths, m, 0)

        i_rem = gross_int :* active
        is_last = triggered :| (period == horizon)
        if (has_res) {
            res_target = (1 :- (is_last :| (end_b :<= 1e-12))) :* rowmax((J(num_paths, 1, deal.reserve_target), deal.reserve_factor * end_b))
            rel = active :& (reserve_bal :> res_target)
            f_draw = rel :* (reserve_bal :- res_target)
            reserve_bal = reserve_bal :- f_draw
            i_rem = i_rem :+ f_draw
        }
        else {
            res_target = zeros_n
        }

        tot_fees = trust_fee + serv_fee
        if (has_res) {
            f_draw = (active :& (i_rem :< tot_fees) :& (reserve_bal :> 0.0)) :* rowmin((rowmax((tot_fees :- i_rem, zeros_n)), reserve_bal))
            reserve_bal = reserve_bal :- f_draw
            i_rem = i_rem :+ f_draw
        }
        admin_p = rowmin((rowmax((i_rem, zeros_n)), trust_fee))
        i_rem = i_rem :- admin_p
        serv_p = rowmin((rowmax((i_rem, zeros_n)), serv_fee))
        i_rem = i_rem :- serv_p
        unpaid_fee = rowmax((tot_fees :- (admin_p :+ serv_p), zeros_n)) :* active

        any_breached = zeros_n
        for (j = 1; j <= num_rated; j++) {
            due = (beg_bal_t[., j] :+ beg_pik_t[., j]) :* m_coupons[., j]
            if (!deal.tr_defer[j] & has_res) {
                d_r = (active :& (i_rem :< due) :& (reserve_bal :> 0.0)) :* rowmin((rowmax((due :- i_rem, zeros_n)), reserve_bal))
                reserve_bal = reserve_bal :- d_r
                i_rem = i_rem :+ d_r
            }
            paid = rowmin((rowmax((i_rem, zeros_n)), due)) :* active
            i_rem = i_rem :- paid
            int_paid[., j] = int_paid[., j] :+ paid
            shortfall = rowmax((due :- paid, zeros_n)) :* active
            if (deal.tr_defer[j]) {
                cur_pik[., j] = cur_pik[., j] :+ shortfall
                cure_pik = (active :& (beg_pik_t[., j] :> 0.0) :& (i_rem :> 0.0)) :* rowmin((rowmax((i_rem, zeros_n)), beg_pik_t[., j], cur_pik[., j]))
                i_rem = i_rem :- cure_pik
                cur_pik[., j] = cur_pik[., j] :- cure_pik
                pik_paid[., j] = pik_paid[., j] :+ cure_pik
            }
            else {
                unpaid_sen[., j] = unpaid_sen[., j] :+ shortfall
            }

            for (i = 1; i <= rows(grp_tests); i++) {
                if (grp_tests[i, 1] != j) continue
                k = grp_tests[i, 2]
                if (deal.ct_type[k] == "oc") {
                    num_v = end_b :+ tot_prin :+ deal.ct_haircut[k] * pipe_rec
                    den_v = rowsum(cur_bal[., 1..j] :+ cur_pik[., 1..j])
                    br = active :& (den_v :> 1e-15) :& (num_v :< deal.ct_trigger[k] * den_v)
                    if (sum(br) > 0) {
                        breach_ever[., k] = breach_ever[., k] :| br
                        any_breached = any_breached :| br
                        req = br :* rowmax((zeros_n, den_v :- num_v :/ deal.ct_trigger[k]))
                        rem = rowmin((rowmax((i_rem, zeros_n)), req, den_v))
                        budget = rem
                        for (u = 1; u <= j; u++) {
                            dp = rowmin((rem, cur_pik[., u]))
                            cur_pik[., u] = cur_pik[., u] :- dp
                            pik_paid[., u] = pik_paid[., u] :+ dp
                            rem = rem :- dp
                            dn = rowmin((rem, cur_bal[., u]))
                            cum_prin[., u] = cum_prin[., u] :+ dn
                            cur_bal[., u] = rowmax((deal.tr_init_bal[u] :- cum_prin[., u], zeros_n))
                            div_prin[., u] = div_prin[., u] :+ dn
                            rem = rem :- dn
                        }
                        i_rem = i_rem :- (budget :- rem)
                    }
                }
                else {
                    num_v = rowmax((gross_int :- serv_fee :- trust_fee, zeros_n))
                    den_v = rowsum((cur_bal[., 1..j] :+ cur_pik[., 1..j]) :* m_coupons[., 1..j])
                    br = active :& (den_v :> 1e-15) :& (num_v :< deal.ct_trigger[k] * den_v)
                    if (sum(br) > 0) {
                        breach_ever[., k] = breach_ever[., k] :| br
                        any_breached = any_breached :| br
                        delta_i = br :* rowmax((zeros_n, den_v :- num_v :/ deal.ct_trigger[k]))
                        req = zeros_n
                        for (u = 1; u <= j; u++) {
                            cu = m_coupons[., u]
                            carry = cur_bal[., u] :+ cur_pik[., u]
                            ok = (cu :> 0.0) :& (carry :> 0.0) :& (delta_i :> 0.0)
                            xu = ok :* rowmin((carry, delta_i :/ ((cu :> 0.0) :* cu :+ (cu :<= 0.0))))
                            req = req :+ xu
                            delta_i = rowmax((zeros_n, delta_i :- cu :* xu))
                        }
                        rem = rowmin((rowmax((i_rem, zeros_n)), req))
                        budget = rem
                        for (u = 1; u <= j; u++) {
                            dp = rowmin((rem, cur_pik[., u]))
                            cur_pik[., u] = cur_pik[., u] :- dp
                            pik_paid[., u] = pik_paid[., u] :+ dp
                            rem = rem :- dp
                            dn = rowmin((rem, cur_bal[., u]))
                            cum_prin[., u] = cum_prin[., u] :+ dn
                            cur_bal[., u] = rowmax((deal.tr_init_bal[u] :- cum_prin[., u], zeros_n))
                            div_prin[., u] = div_prin[., u] :+ dn
                            rem = rem :- dn
                        }
                        i_rem = i_rem :- (budget :- rem)
                    }
                }
            }
        }

        if (has_res) {
            dep = (active :& (reserve_bal :< res_target) :& (i_rem :> 0.0)) :* rowmin((rowmax((i_rem, zeros_n)), rowmax((res_target :- reserve_bal, zeros_n))))
            reserve_bal = reserve_bal :+ dep
            i_rem = i_rem :- dep
        }

        if (deal.turbo_enabled & period >= deal.turbo_start_month) {
            t_on = active :& (i_rem :> 0.0) :& (deal.turbo_on_breach_only ? any_breached : ones_n)
            t_budget = t_on :* (deal.turbo_share * i_rem)
            t_rem = t_budget
            for (i = 1; i <= rows(deal.turbo_targets); i++) {
                tidx = deal.turbo_targets[i]
                if (tidx > num_rated) continue
                dp = rowmin((t_rem, cur_pik[., tidx]))
                cur_pik[., tidx] = cur_pik[., tidx] :- dp
                pik_paid[., tidx] = pik_paid[., tidx] :+ dp
                t_rem = t_rem :- dp
                dn = rowmin((t_rem, cur_bal[., tidx]))
                cum_prin[., tidx] = cum_prin[., tidx] :+ dn
                cur_bal[., tidx] = rowmax((deal.tr_init_bal[tidx] :- cum_prin[., tidx], zeros_n))
                turbo_prin[., tidx] = turbo_prin[., tidx] :+ dn
                t_rem = t_rem :- dn
            }
            i_rem = i_rem :- (t_budget :- t_rem)
        }

        if (!missing(equity_idx)) int_paid[., equity_idx] = int_paid[., equity_idx] :+ rowmax((i_rem, zeros_n)) :* active

        p_rem = tot_prin :* active
        c_fee = rowmin((rowmax((p_rem, zeros_n)), unpaid_fee))
        p_rem = p_rem :- c_fee
        for (j = 1; j <= num_rated; j++) {
            c_int = rowmin((rowmax((p_rem, zeros_n)), unpaid_sen[., j]))
            p_rem = p_rem :- c_int
            int_paid[., j] = int_paid[., j] :+ c_int
        }
        for (j = 1; j <= num_rated; j++) {
            dp = rowmin((rowmax((p_rem, zeros_n)), cur_pik[., j]))
            cur_pik[., j] = cur_pik[., j] :- dp
            pik_paid[., j] = pik_paid[., j] :+ dp
            p_rem = p_rem :- dp
            dn = rowmin((rowmax((p_rem, zeros_n)), cur_bal[., j]))
            cum_prin[., j] = cum_prin[., j] :+ dn
            cur_bal[., j] = rowmax((deal.tr_init_bal[j] :- cum_prin[., j], zeros_n))
            reg_prin[., j] = reg_prin[., j] :+ dn
            p_rem = p_rem :- dn
        }
        if (!missing(equity_idx)) {
            pt = rowmax((p_rem, zeros_n))
            reg_prin[., equity_idx] = reg_prin[., equity_idx] :+ pt
            cum_prin[., equity_idx] = cum_prin[., equity_idx] :+ pt
            cur_bal[., equity_idx] = rowmax((deal.tr_init_bal[equity_idx] :- cum_prin[., equity_idx], zeros_n))
        }

        t_yr = period / 12.0
        for (j = 1; j <= m; j++) {
            cf = int_paid[., j] :+ pik_paid[., j] :+ reg_prin[., j] :+ div_prin[., j] :+ turbo_prin[., j]
            prin = reg_prin[., j] :+ div_prin[., j] :+ turbo_prin[., j]
            dcf = cf :* discount_factors[., p_idx]
            pv_acc[., j] = pv_acc[., j] :+ dcf
            mean_disc_cf[p_idx, j] = mean(dcf)
            wal_num[., j] = wal_num[., j] :+ t_yr * prin
            wal_den[., j] = wal_den[., j] :+ prin
        }

        bal = active :* end_b
        prev_pipe_rec = active :* pipe_rec
        active = active :& (1 :- triggered)
    }

    t_out = McTrancheOut(m, 1)
    t_yr_vec = (1::horizon) :/ 12.0
    for (j = 1; j <= m; j++) {
        pvs = pv_acc[., j]
        wals = (wal_den[., j] :> 0.0) :* (wal_num[., j] :/ ((wal_den[., j] :> 0.0) :* wal_den[., j] :+ (wal_den[., j] :<= 0.0)))
        losses = cur_bal[., j]
        ves = var_and_es_acerbi_tasche(losses, 0.999)
        target_price = deal.tr_price[j] * deal.tr_init_bal[j]
        oas_sol = solve_spread_over_dcf(mean_disc_cf[., j], target_price)
        oas_dec = oas_sol[1]
        oas_res = oas_sol[2]
        oas_disc = mean_disc_cf[., j] :* exp(-oas_dec * t_yr_vec)
        oas_disc_sum = quadsum(oas_disc)
        oas_sdur = (oas_disc_sum > 0.0 ? quadsum(t_yr_vec :* oas_disc) / oas_disc_sum : 0.0)
        s_pvs = sort(pvs, 1)
        pv_mean = mean(pvs)
        pv_std = (num_paths > 1 ? sqrt(quadsum((pvs :- pv_mean):^2) / (num_paths - 1)) : 0.0)
        wal_std = (num_paths > 1 ? sqrt(quadsum((wals :- mean(wals)):^2) / (num_paths - 1)) : 0.0)

        t_out[j].name = deal.tr_name[j]
        t_out[j].pv_mean = pv_mean
        t_out[j].pv_std_dev = pv_std
        t_out[j].pv_std_error = pv_std / sqrt(num_paths)
        t_out[j].pv_p05 = type7_quantile(s_pvs, 0.05)
        t_out[j].pv_p50 = type7_quantile(s_pvs, 0.50)
        t_out[j].pv_p95 = type7_quantile(s_pvs, 0.95)
        t_out[j].wal_mean_years = mean(wals)
        t_out[j].wal_std_error = wal_std / sqrt(num_paths)
        t_out[j].loss_mean = mean(losses)
        t_out[j].loss_var_999 = ves[1]
        t_out[j].loss_es_999 = ves[2]
        t_out[j].loss_probability = mean(losses :> 1e-8)
        t_out[j].oas_bps = oas_dec * 10000.0
        t_out[j].oas_price_residual = oas_res
        t_out[j].oas_spread_duration_years = oas_sdur
    }

    res.num_paths = num_paths
    res.seed = seed
    res.trigger_breach_probabilities = mean(breach_ever)'
    res.tranches = t_out
    return(res)
}

struct RarocMcOut scalar solve_raroc_hurdle_mc_vec(
    struct LoanSpec scalar spec,
    real scalar r0,
    real scalar num_paths,
    real scalar seed
)
{
    real scalar horizon, dt, kappa, sigma, corr_rc, phi_c, rho, ma, p0_m, z0, inv_s1mr, a_vas, b_vas, fj_k, ftp_spread
    real scalar exp_k, vol_step, sqrt_1m_c2, sqrt_1m_p2, half, m_idx, af, sum_wcf, undrawn_ead, lo, hi, c_star, iters
    real scalar mean_loss, se_ann, ec, pv_bal, pv_ead, pv_rf, int_inc, fee_inc, fund_cost, op_cost, el, cap_ret, pre_tax, post_tax
    real matrix z0_h, z1_h, z0_all, z1_all, eps_c, disc_loss_w
    real colvector y0_h, y, idx_odd, idx_even, r_state, cum_r, surv, path_af, mean_w_cf, mean_w_rf, zeros_n, ones_n, ones_m
    real colvector df_t, arg, mdr, safe_mdr, lgd_t, dq, w_cf, bals, eads, pv_losses
    real rowvector ves
    struct BrentCtx scalar ctx
    struct RarocMcOut scalar out

    horizon = max((1, round(spec.maturity_years * 12.0)))
    dt = 1.0 / 12.0
    kappa = 0.20; sigma = 0.012; corr_rc = -0.20; phi_c = 0.80
    rho = basel_asset_correlation_corp(spec.pd)
    ma = basel_maturity_adjustment_corp(spec.pd, spec.maturity_years)
    p0_m = cpr_to_smm(spec.pd)
    z0 = invnormal(p0_m)
    inv_s1mr = 1.0 / sqrt(1.0 - rho)
    a_vas = z0 * inv_s1mr
    b_vas = sqrt(rho) * inv_s1mr
    fj_k = (z0 - invnormal(p0_m * spec.lgd)) * inv_s1mr
    ftp_spread = spec.funding_rate - r0

    exp_k = exp(-kappa * dt)
    vol_step = sigma * sqrt(abs(expm1(-2.0 * kappa * dt)) / (2.0 * kappa))
    sqrt_1m_c2 = sqrt(max((0.0, 1.0 - corr_rc * corr_rc)))
    sqrt_1m_p2 = sqrt(1.0 - phi_c * phi_c)

    rseed(seed)
    half = floor((num_paths + 1) / 2)
    y0_h = rnormal(half, 1, 0, 1)
    z0_h = rnormal(half, horizon, 0, 1)
    z1_h = rnormal(half, horizon, 0, 1)

    idx_odd = (1::half) :* 2 :- 1
    idx_even = (1::half) :* 2
    y = J(2 * half, 1, 0); y[idx_odd] = y0_h; y[idx_even] = -y0_h
    z0_all = J(2 * half, horizon, 0); z0_all[idx_odd, .] = z0_h; z0_all[idx_even, .] = -z0_h
    z1_all = J(2 * half, horizon, 0); z1_all[idx_odd, .] = z1_h; z1_all[idx_even, .] = -z1_h
    if (2 * half > num_paths) {
        y = y[1..num_paths]
        z0_all = z0_all[1..num_paths, .]
        z1_all = z1_all[1..num_paths, .]
    }
    eps_c = corr_rc * z0_all + sqrt_1m_c2 * z1_all

    zeros_n = J(num_paths, 1, 0)
    ones_n = J(num_paths, 1, 1)
    ones_m = J(num_paths, 1, 1.0 - 1e-12)
    r_state = J(num_paths, 1, r0)
    cum_r = zeros_n
    surv = ones_n
    path_af = zeros_n
    disc_loss_w = J(num_paths, horizon, 0)
    mean_w_cf = J(horizon, 1, 0)
    mean_w_rf = J(horizon, 1, 0)

    for (m_idx = 1; m_idx <= horizon; m_idx++) {
        r_state = r_state * exp_k :+ r0 * (1.0 - exp_k) :+ vol_step * z0_all[., m_idx]
        cum_r = cum_r :+ r_state * dt
        df_t = exp(-cum_r)
        path_af = path_af :+ df_t * dt

        y = phi_c * y :+ sqrt_1m_p2 * eps_c[., m_idx]
        arg = a_vas :- b_vas * y
        mdr = rowmin((rowmax((normal(arg), zeros_n)), ones_m))
        safe_mdr = (mdr :> 1e-15) :* mdr :+ (mdr :<= 1e-15)
        lgd_t = (mdr :> 1e-15) :* (
            (mdr :>= 1.0 - 1e-15) :* ones_n :+
            (mdr :< 1.0 - 1e-15) :* rowmin((rowmax((normal(arg :- fj_k) :/ safe_mdr, zeros_n)), ones_n))
        )
        dq = surv :* mdr
        surv = surv :* (1.0 :- mdr)
        w_cf = df_t :* surv * dt
        disc_loss_w[., m_idx] = df_t :* dq :* lgd_t
        mean_w_cf[m_idx] = mean(w_cf)
        mean_w_rf[m_idx] = mean(w_cf :* (r_state :+ ftp_spread))
    }

    af = mean(path_af)
    sum_wcf = quadsum(mean_w_cf)
    ctx.mode = 3
    ctx.disc_loss_w = disc_loss_w
    ctx.mean_w_cf = mean_w_cf
    ctx.mean_w_rf = mean_w_rf
    ctx.af = af
    ctx.sum_wcf = sum_wcf
    ctx.loan = spec

    lo = 0.0
    hi = max((max((spec.funding_rate, 0.02)) + 0.15, 0.20))
    while (brent_obj_eval(hi, ctx) < 0.0 & hi < 5.0) hi = hi * 2.0
    iters = 0
    c_star = brent_solve(lo, hi, ctx, 1e-12, 4.0 * epsilon(1.0), 200, iters)

    bals = level_pay_beg_balances(spec.drawn_principal, c_star, horizon)
    undrawn_ead = spec.ccf * spec.undrawn_commitment
    eads = bals :+ undrawn_ead
    pv_losses = disc_loss_w * eads
    mean_loss = mean(pv_losses)
    se_ann = (num_paths > 1 ? sqrt(quadsum((pv_losses :- mean_loss):^2) / (num_paths - 1)) / sqrt(num_paths) / af : 0.0)
    ves = var_and_es_acerbi_tasche(pv_losses, 0.999)
    ec = max((ves[1] - mean_loss, 0.0))
    pv_bal = quadsum(mean_w_cf :* bals)
    pv_ead = quadsum(mean_w_cf :* eads)
    pv_rf = quadsum(mean_w_rf :* bals)
    int_inc = c_star * pv_bal / af
    fee_inc = (spec.origination_fee_rate * pv_bal + spec.commitment_fee_rate * spec.undrawn_commitment * sum_wcf) / af
    fund_cost = pv_rf / af
    op_cost = (spec.operating_cost_rate * pv_ead + spec.fixed_operating_cost * sum_wcf) / af
    el = mean_loss / af
    cap_ret = spec.capital_return_rate * ec
    pre_tax = int_inc + fee_inc + cap_ret - fund_cost - op_cost - el
    post_tax = (1.0 - spec.tax_rate) * pre_tax

    out.breakeven_coupon = c_star
    out.credit_spread_over_ftp_bps = (c_star - spec.funding_rate) * 10000.0
    out.achieved_raroc_after_tax = post_tax / ec
    out.eva_residual = post_tax - spec.hurdle_rate * ec
    out.eir_at_hurdle = loan_eir_from_bals(spec, c_star, bals)
    out.iterations = iters
    out.ead = spec.drawn_principal + undrawn_ead
    out.asset_correlation = rho
    out.maturity_adjustment = ma
    out.expected_loss = el
    out.economic_capital = ec
    out.raroc_pre_tax = pre_tax / ec
    out.raroc_after_tax = post_tax / ec
    out.var_loss = ves[1]
    out.es_loss = ves[2]
    out.mc_std_error = se_ann
    return(out)
}

/* JSON serialization helpers returning string colvectors */
string colvector j_tranches_det(struct TrancheMetric colvector trs, string scalar ind)
{
    string colvector L
    real scalar n, j
    string scalar sep
    L = (ind + "[")
    n = rows(trs)
    for (j = 1; j <= n; j++) {
        sep = (j < n ? "," : "")
        L = L \ (ind + "  {")
        L = L \ (ind + "    " + jquote("name") + ": " + jquote(trs[j].name) + ",")
        L = L \ (ind + "    " + jquote("initial_balance") + ": " + jnum(trs[j].initial_balance) + ",")
        L = L \ (ind + "    " + jquote("wal_years") + ": " + jnum(trs[j].wal_years) + ",")
        L = L \ (ind + "    " + jquote("irr_periodic") + ": " + jnum(trs[j].irr_periodic) + ",")
        L = L \ (ind + "    " + jquote("irr_nominal_annual") + ": " + jnum(trs[j].irr_nominal_annual) + ",")
        L = L \ (ind + "    " + jquote("irr_bey") + ": " + jnum(trs[j].irr_bey) + ",")
        L = L \ (ind + "    " + jquote("irr_ear") + ": " + jnum(trs[j].irr_ear) + ",")
        L = L \ (ind + "    " + jquote("irr_npv_residual") + ": " + jnum(trs[j].irr_npv_residual) + ",")
        L = L \ (ind + "    " + jquote("macaulay_duration") + ": " + jnum(trs[j].macaulay_duration) + ",")
        L = L \ (ind + "    " + jquote("modified_duration") + ": " + jnum(trs[j].modified_duration) + ",")
        L = L \ (ind + "    " + jquote("analytic_convexity") + ": " + jnum(trs[j].analytic_convexity) + ",")
        L = L \ (ind + "    " + jquote("dv01") + ": " + jnum(trs[j].dv01) + ",")
        L = L \ (ind + "    " + jquote("z_spread_bps") + ": " + jnum(trs[j].z_spread_bps) + ",")
        L = L \ (ind + "    " + jquote("ytw_bey") + ": " + jnum(trs[j].ytw_bey) + ",")
        L = L \ (ind + "    " + jquote("ytw_ear") + ": " + jnum(trs[j].ytw_ear) + ",")
        L = L \ (ind + "    " + jquote("ytw_worst_month") + ": " + jint(trs[j].ytw_worst_month) + ",")
        L = L \ (ind + "    " + jquote("total_interest") + ": " + jnum(trs[j].total_interest) + ",")
        L = L \ (ind + "    " + jquote("total_principal") + ": " + jnum(trs[j].total_principal) + ",")
        L = L \ (ind + "    " + jquote("principal_loss") + ": " + jnum(trs[j].principal_loss) + ",")
        L = L \ (ind + "    " + jquote("loss_severity") + ": " + jnum(trs[j].loss_severity))
        L = L \ (ind + "  }" + sep)
    }
    L = L \ (ind + "]")
    return(L)
}

string colvector j_mc_wf(struct McWfOut scalar mc, string scalar ind)
{
    string colvector L
    real scalar n, k, j
    string scalar sep
    L = (ind + "{")
    L = L \ (ind + "  " + jquote("num_paths") + ": " + jint(mc.num_paths) + ",")
    L = L \ (ind + "  " + jquote("seed") + ": " + jint(mc.seed) + ",")
    L = L \ (ind + "  " + jquote("trigger_breach_probabilities") + ": [")
    for (k = 1; k <= rows(mc.trigger_breach_probabilities); k++) {
        sep = (k < rows(mc.trigger_breach_probabilities) ? "," : "")
        L = L \ (ind + "    " + jnum(mc.trigger_breach_probabilities[k]) + sep)
    }
    L = L \ (ind + "  ],")
    L = L \ (ind + "  " + jquote("tranches") + ": [")
    n = rows(mc.tranches)
    for (j = 1; j <= n; j++) {
        sep = (j < n ? "," : "")
        L = L \ (ind + "    {")
        L = L \ (ind + "      " + jquote("name") + ": " + jquote(mc.tranches[j].name) + ",")
        L = L \ (ind + "      " + jquote("pv_mean") + ": " + jnum(mc.tranches[j].pv_mean) + ",")
        L = L \ (ind + "      " + jquote("pv_std_dev") + ": " + jnum(mc.tranches[j].pv_std_dev) + ",")
        L = L \ (ind + "      " + jquote("pv_std_error") + ": " + jnum(mc.tranches[j].pv_std_error) + ",")
        L = L \ (ind + "      " + jquote("pv_p05") + ": " + jnum(mc.tranches[j].pv_p05) + ",")
        L = L \ (ind + "      " + jquote("pv_p50") + ": " + jnum(mc.tranches[j].pv_p50) + ",")
        L = L \ (ind + "      " + jquote("pv_p95") + ": " + jnum(mc.tranches[j].pv_p95) + ",")
        L = L \ (ind + "      " + jquote("wal_mean_years") + ": " + jnum(mc.tranches[j].wal_mean_years) + ",")
        L = L \ (ind + "      " + jquote("wal_std_error") + ": " + jnum(mc.tranches[j].wal_std_error) + ",")
        L = L \ (ind + "      " + jquote("loss_mean") + ": " + jnum(mc.tranches[j].loss_mean) + ",")
        L = L \ (ind + "      " + jquote("loss_var_999") + ": " + jnum(mc.tranches[j].loss_var_999) + ",")
        L = L \ (ind + "      " + jquote("loss_es_999") + ": " + jnum(mc.tranches[j].loss_es_999) + ",")
        L = L \ (ind + "      " + jquote("loss_probability") + ": " + jnum(mc.tranches[j].loss_probability) + ",")
        L = L \ (ind + "      " + jquote("oas_bps") + ": " + jnum(mc.tranches[j].oas_bps) + ",")
        L = L \ (ind + "      " + jquote("oas_price_residual") + ": " + jnum(mc.tranches[j].oas_price_residual) + ",")
        L = L \ (ind + "      " + jquote("oas_spread_duration_years") + ": " + jnum(mc.tranches[j].oas_spread_duration_years))
        L = L \ (ind + "    }" + sep)
    }
    L = L \ (ind + "  ]")
    L = L \ (ind + "}")
    return(L)
}

string colvector j_raroc_mc(struct RarocMcOut scalar rm, string scalar ind)
{
    string colvector L
    L = (ind + "{")
    L = L \ (ind + "  " + jquote("breakeven_coupon") + ": " + jnum(rm.breakeven_coupon) + ",")
    L = L \ (ind + "  " + jquote("credit_spread_over_ftp_bps") + ": " + jnum(rm.credit_spread_over_ftp_bps) + ",")
    L = L \ (ind + "  " + jquote("achieved_raroc_after_tax") + ": " + jnum(rm.achieved_raroc_after_tax) + ",")
    L = L \ (ind + "  " + jquote("eva_residual") + ": " + jnum(rm.eva_residual) + ",")
    L = L \ (ind + "  " + jquote("eir_at_hurdle") + ": " + jnum(rm.eir_at_hurdle) + ",")
    L = L \ (ind + "  " + jquote("iterations") + ": " + jint(rm.iterations) + ",")
    L = L \ (ind + "  " + jquote("ead") + ": " + jnum(rm.ead) + ",")
    L = L \ (ind + "  " + jquote("asset_correlation") + ": " + jnum(rm.asset_correlation) + ",")
    L = L \ (ind + "  " + jquote("maturity_adjustment") + ": " + jnum(rm.maturity_adjustment) + ",")
    L = L \ (ind + "  " + jquote("expected_loss") + ": " + jnum(rm.expected_loss) + ",")
    L = L \ (ind + "  " + jquote("economic_capital") + ": " + jnum(rm.economic_capital) + ",")
    L = L \ (ind + "  " + jquote("raroc_pre_tax") + ": " + jnum(rm.raroc_pre_tax) + ",")
    L = L \ (ind + "  " + jquote("raroc_after_tax") + ": " + jnum(rm.raroc_after_tax) + ",")
    L = L \ (ind + "  " + jquote("var_loss") + ": " + jnum(rm.var_loss) + ",")
    L = L \ (ind + "  " + jquote("es_loss") + ": " + jnum(rm.es_loss) + ",")
    L = L \ (ind + "  " + jquote("mc_std_error") + ": " + jnum(rm.mc_std_error))
    L = L \ (ind + "}")
    return(L)
}

string colvector j_raroc_hurdle_analytic(struct RarocAnalyticFull scalar ra, string scalar ind)
{
    string colvector L
    L = (ind + "{")
    L = L \ (ind + "  " + jquote("breakeven_coupon") + ": " + jnum(ra.breakeven_coupon) + ",")
    L = L \ (ind + "  " + jquote("credit_spread_over_ftp_bps") + ": " + jnum(ra.credit_spread_over_ftp_bps) + ",")
    L = L \ (ind + "  " + jquote("achieved_raroc_after_tax") + ": " + jnum(ra.achieved_raroc_after_tax) + ",")
    L = L \ (ind + "  " + jquote("eva_residual") + ": " + jnum(ra.eva_residual) + ",")
    L = L \ (ind + "  " + jquote("eir_at_hurdle") + ": " + jnum(ra.eir_at_hurdle) + ",")
    L = L \ (ind + "  " + jquote("iterations") + ": 1,")
    L = L \ (ind + "  " + jquote("ead") + ": " + jnum(ra.ead) + ",")
    L = L \ (ind + "  " + jquote("asset_correlation") + ": " + jnum(ra.asset_correlation) + ",")
    L = L \ (ind + "  " + jquote("maturity_adjustment") + ": " + jnum(ra.maturity_adjustment) + ",")
    L = L \ (ind + "  " + jquote("expected_loss") + ": " + jnum(ra.expected_loss) + ",")
    L = L \ (ind + "  " + jquote("economic_capital") + ": " + jnum(ra.economic_capital) + ",")
    L = L \ (ind + "  " + jquote("raroc_pre_tax") + ": " + jnum(ra.raroc_pre_tax) + ",")
    L = L \ (ind + "  " + jquote("raroc_after_tax") + ": " + jnum(ra.raroc_after_tax) + ",")
    L = L \ (ind + "  " + jquote("var_loss") + ": null,")
    L = L \ (ind + "  " + jquote("es_loss") + ": null,")
    L = L \ (ind + "  " + jquote("mc_std_error") + ": null")
    L = L \ (ind + "}")
    return(L)
}

end

* ---------------------------------------------------------------------------
* Stata Helper: Empirical Z.1 Securitization Calibration from Loaded Dataset
* ---------------------------------------------------------------------------
capture program drop calibrate_z1_loaded
program define calibrate_z1_loaded
    recast double value
    local n_rows = _N

    sort date
    local latest_date = date[`n_rows']

    preserve
    keep if series_id == "BOGZ1FL673065105Q" & value > 0
    sort date
    local private_rmbs = cond(_N > 0, value[_N], 597125.0)
    generate double log_ret = ln(value / value[_n-1]) if _n > 1
    quietly summarize log_ret
    local q_vol_ann = cond(r(N) >= 2, r(sd) * 2.0, 0.10)
    local prepay_vol = min(0.25, max(0.05, `q_vol_ann'))
    restore

    preserve
    keep if series_id == "BOGZ1FL673065005Q"
    sort date
    local private_total = cond(_N > 0, value[_N], 1211183.0)
    restore

    preserve
    keep if series_id == "IABSDSL"
    sort date
    local abs_liab = cond(_N > 0, value[_N], 2010595.0)
    restore

    local rmbs_share = cond(`private_total' > 0, min(1.0, max(0.0, `private_rmbs' / `private_total')), 0.50)

    scalar cal_row_count = `n_rows'
    global cal_latest_date "`latest_date'"
    scalar cal_private_rmbs = `private_rmbs'
    scalar cal_private_total = `private_total'
    scalar cal_abs_liab = `abs_liab'
    scalar cal_rmbs_share = `rmbs_share'
    scalar cal_prepay_vol = `prepay_vol'
end

* ---------------------------------------------------------------------------
* Stage 1: Parity Suite on benchmarks/data/parity.csv (timer 1)
* ---------------------------------------------------------------------------
mata:
struct ParityOut {
    struct ZeroCurve scalar curve
    real scalar max_par_err
    struct DealDef scalar deal
    struct DetWfResult scalar wf
    struct TrancheMetric colvector tranches
    struct DetWfResult scalar stress_wf
    real scalar prem_ytw_bey
    real scalar prem_ytw_m
    struct RarocAnalyticFull scalar raroc_a
    struct McWfOut scalar mc_wf
    struct RarocMcOut scalar raroc_mc
}

struct PipelineOut {
    struct CalibOut scalar cal
    struct DetWfResult scalar wf
    struct TrancheMetric colvector det_tr
    struct McWfOut scalar mc_wf
    struct RarocAnalyticFull scalar raroc_a
    struct RarocMcOut scalar raroc_mc
}

struct ParityOut scalar run_parity_suite_mata(real scalar mc_paths, real scalar seed)
{
    real matrix quotes, cands
    real scalar index_rate, prem_price, k, cm, bey
    struct DealDef scalar stress
    struct DetWfResult scalar cwf
    struct LoanSpec scalar loan
    real rowvector nat_irr, cirr
    struct ParityOut scalar out

    quotes = canonical_ust_quotes()
    out.curve = bootstrap_par_curve(quotes)
    out.max_par_err = max_par_repricing_error(out.curve, quotes)
    index_rate = 0.045
    out.deal = canonical_clo_500m_deal()
    out.wf = run_det_waterfall(out.deal, index_rate, .)
    out.tranches = analyze_all_tranches(out.deal, out.wf, out.curve, index_rate, (24 \ 36 \ 48 \ 60))

    stress = oc_ic_stress_deal()
    out.stress_wf = run_det_waterfall(stress, 0.0, .)
    prem_price = 80000000.0 * 1.04
    nat_irr = solve_irr(prem_price, out.stress_wf.tranche_cf[., 1])
    out.prem_ytw_m = out.stress_wf.periods_executed
    out.prem_ytw_bey = nat_irr[3]
    cands = (12 \ 24 \ 36)
    for (k = 1; k <= rows(cands); k++) {
        cm = cands[k]
        cwf = run_det_waterfall(stress, 0.0, cm)
        cirr = solve_irr(prem_price, cwf.tranche_cf[., 1])
        bey = cirr[3]
        if (bey < out.prem_ytw_bey) {
            out.prem_ytw_bey = bey
            out.prem_ytw_m = cm
        }
    }

    loan = canonical_loan_spec(0.047, 0.045)
    out.raroc_a = solve_raroc_analytic_full(loan)
    out.mc_wf = run_mc_waterfall_vec(out.deal, out.curve, mc_paths, seed, 0.10)
    out.raroc_mc = solve_raroc_hurdle_mc_vec(loan, 0.045, mc_paths, seed)
    return(out)
}
end

timer on 1
import delimited using "benchmarks/data/parity.csv", clear
mata: _p_out = run_parity_suite_mata(1000, 42)
timer off 1
quietly timer list 1
local parity_ms = r(t1) * 1000.0

* ---------------------------------------------------------------------------
* Stage 2: Estimation Pipeline & Bench Suite (parity_bench + scale_bench)
* ---------------------------------------------------------------------------
mata:
struct PipelineOut scalar run_estimation_pipeline_mata(real scalar num_paths, real scalar seed)
{
    struct ZeroCurve scalar curve
    struct DealDef scalar deal
    struct LoanSpec scalar loan
    struct PipelineOut scalar out
    real scalar short_rate, funding_3y, cap_ret_1y

    out.cal.row_count = st_numscalar("cal_row_count")
    out.cal.latest_date = st_global("cal_latest_date")
    out.cal.private_rmbs_millions = st_numscalar("cal_private_rmbs")
    out.cal.private_total_mortgages_millions = st_numscalar("cal_private_total")
    out.cal.abs_liabilities_millions = st_numscalar("cal_abs_liab")
    out.cal.private_rmbs_share = st_numscalar("cal_rmbs_share")
    out.cal.calibrated_prepay_shock_vol = st_numscalar("cal_prepay_vol")

    curve = bootstrap_par_curve(canonical_ust_quotes())
    short_rate = curve_zero_rate(curve, 0.25)
    funding_3y = curve_zero_rate(curve, 3.0)
    cap_ret_1y = curve_zero_rate(curve, 1.0)

    deal = canonical_clo_500m_deal()
    out.wf = run_det_waterfall(deal, short_rate, .)
    out.det_tr = analyze_all_tranches(deal, out.wf, curve, short_rate, J(0, 1, 0))
    out.mc_wf = run_mc_waterfall_vec(deal, curve, num_paths, seed, out.cal.calibrated_prepay_shock_vol)

    loan = canonical_loan_spec(funding_3y, cap_ret_1y)
    out.raroc_a = solve_raroc_analytic_full(loan)
    out.raroc_mc = solve_raroc_hurdle_mc_vec(loan, short_rate, num_paths, seed)
    return(out)
}
end

* parity_bench (cold + 1 warm run at 1,000 paths)
timer on 3
import delimited using "benchmarks/data/parity.csv", clear
calibrate_z1_loaded
mata: _pb_out = run_estimation_pipeline_mata(1000, 42)
timer off 3
quietly timer list 3
local pb_cold_ms = r(t3) * 1000.0

timer on 4
import delimited using "benchmarks/data/parity.csv", clear
calibrate_z1_loaded
mata: _pb_out = run_estimation_pipeline_mata(1000, 42)
timer off 4
quietly timer list 4
local pb_warm_ms = r(t4) * 1000.0
local pb_pps = 1000.0 / (`pb_warm_ms' / 1000.0)

* scale_bench on benchmarks/data/scale.csv (10,000 paths: cold + 3 warm runs)
timer on 2
timer on 10
import delimited using "benchmarks/data/scale.csv", clear
calibrate_z1_loaded
mata: _sb_out = run_estimation_pipeline_mata(10000, 42)
timer off 10
quietly timer list 10
local sb_cold_ms = r(t10) * 1000.0

timer on 11
import delimited using "benchmarks/data/scale.csv", clear
calibrate_z1_loaded
mata: _sb_out = run_estimation_pipeline_mata(10000, 42)
timer off 11
quietly timer list 11
local sb_w1_ms = r(t11) * 1000.0

timer on 12
import delimited using "benchmarks/data/scale.csv", clear
calibrate_z1_loaded
mata: _sb_out = run_estimation_pipeline_mata(10000, 42)
timer off 12
quietly timer list 12
local sb_w2_ms = r(t12) * 1000.0

timer on 13
import delimited using "benchmarks/data/scale.csv", clear
calibrate_z1_loaded
mata: _sb_out = run_estimation_pipeline_mata(10000, 42)
timer off 13
quietly timer list 13
local sb_w3_ms = r(t13) * 1000.0
timer off 2
quietly timer list 2
local scale_total_ms = r(t2) * 1000.0

mata:
_sb_warm = (`sb_w1_ms' \ `sb_w2_ms' \ `sb_w3_ms')
_sb_warm_sorted = sort(_sb_warm, 1)
_sb_median_ms = _sb_warm_sorted[2]
_sb_min_ms = _sb_warm_sorted[1]
_sb_max_ms = _sb_warm_sorted[3]
_sb_mean_ms = mean(_sb_warm)
_sb_pps = 10000.0 / (_sb_median_ms / 1000.0)
st_local("sb_median_ms", strofreal(_sb_median_ms, "%24.17g"))
st_local("sb_min_ms", strofreal(_sb_min_ms, "%24.17g"))
st_local("sb_max_ms", strofreal(_sb_max_ms, "%24.17g"))
st_local("sb_mean_ms", strofreal(_sb_mean_ms, "%24.17g"))
st_local("sb_pps", strofreal(_sb_pps, "%24.17g"))
end

* ---------------------------------------------------------------------------
* Stage 3: Build Complete JSON Lines in Mata & Write via Stata file open/write
* ---------------------------------------------------------------------------
mata:
string colvector build_parity_obj(string scalar ind, real scalar parity_ms_val, struct ParityOut scalar po)
{
    string colvector L
    real colvector snaps, snap_seen
    real scalar i, sp, already, k, nr
    string scalar sep

    L = (ind + "{")
    L = L \ (ind + "  " + jquote("command") + ": " + jquote("parity") + ",")
    L = L \ (ind + "  " + jquote("input_path") + ": " + jquote("benchmarks/data/parity.csv") + ",")
    L = L \ (ind + "  " + jquote("input_schema") + ": " + jquote("securitization_z1") + ",")
    L = L \ (ind + "  " + jquote("mc_paths") + ": 1000,")
    L = L \ (ind + "  " + jquote("seed") + ": 42,")
    L = L \ (ind + "  " + jquote("index_rate") + ": 0.045,")
    L = L \ (ind + "  " + jquote("elapsed_ms") + ": " + jnum(parity_ms_val) + ",")

    /* curve_bootstrap_parity */
    L = L \ (ind + "  " + jquote("curve_bootstrap_parity") + ": {")
    L = L \ (ind + "    " + jquote("max_par_repricing_error") + ": " + jnum(po.max_par_err) + ",")
    L = L \ (ind + "    " + jquote("points") + ": [")
    nr = rows(po.curve.times)
    for (i = 1; i <= nr; i++) {
        sep = (i < nr ? "," : "")
        L = L \ (ind + "      {")
        L = L \ (ind + "        " + jquote("maturity_years") + ": " + jnum(po.curve.times[i]) + ",")
        L = L \ (ind + "        " + jquote("zero_rate") + ": " + jnum(po.curve.zero_rates[i]) + ",")
        L = L \ (ind + "        " + jquote("discount_factor") + ": " + jnum(po.curve.discount_factors[i]))
        L = L \ (ind + "      }" + sep)
    }
    L = L \ (ind + "    ]")
    L = L \ (ind + "  },")

    /* collateral_summary */
    L = L \ (ind + "  " + jquote("collateral_summary") + ": {")
    L = L \ (ind + "    " + jquote("initial_balance") + ": " + jnum(po.deal.initial_balance) + ",")
    L = L \ (ind + "    " + jquote("total_interest") + ": " + jnum(po.wf.total_interest) + ",")
    L = L \ (ind + "    " + jquote("total_scheduled_principal") + ": " + jnum(po.wf.total_scheduled_principal) + ",")
    L = L \ (ind + "    " + jquote("total_prepayments") + ": " + jnum(po.wf.total_prepayments) + ",")
    L = L \ (ind + "    " + jquote("total_defaults") + ": " + jnum(po.wf.total_defaults) + ",")
    L = L \ (ind + "    " + jquote("total_recoveries") + ": " + jnum(po.wf.total_recoveries) + ",")
    L = L \ (ind + "    " + jquote("total_realized_losses") + ": " + jnum(po.wf.total_realized_losses) + ",")
    L = L \ (ind + "    " + jquote("balance_conservation_error") + ": " + jnum(po.wf.balance_conservation_error) + ",")
    L = L \ (ind + "    " + jquote("period_snapshots") + ": [")
    snaps = (1 \ 12 \ 30 \ 60 \ 120 \ po.wf.periods_executed)
    snap_seen = J(0, 1, 0)
    for (i = 1; i <= rows(snaps); i++) {
        sp = snaps[i]
        if (sp >= 1 & sp <= po.wf.periods_executed) {
            already = 0
            for (k = 1; k <= rows(snap_seen); k++) {
                if (snap_seen[k] == sp) already = 1
            }
            if (!already) snap_seen = snap_seen \ sp
        }
    }
    for (i = 1; i <= rows(snap_seen); i++) {
        sp = snap_seen[i]
        sep = (i < rows(snap_seen) ? "," : "")
        L = L \ (ind + "      {")
        L = L \ (ind + "        " + jquote("period") + ": " + jint(po.wf.snapshots[sp, 1]) + ",")
        L = L \ (ind + "        " + jquote("beginning_balance") + ": " + jnum(po.wf.snapshots[sp, 2]) + ",")
        L = L \ (ind + "        " + jquote("smm") + ": " + jnum(po.wf.snapshots[sp, 3]) + ",")
        L = L \ (ind + "        " + jquote("mdr") + ": " + jnum(po.wf.snapshots[sp, 4]) + ",")
        L = L \ (ind + "        " + jquote("default_amount") + ": " + jnum(po.wf.snapshots[sp, 5]) + ",")
        L = L \ (ind + "        " + jquote("gross_interest") + ": " + jnum(po.wf.snapshots[sp, 6]) + ",")
        L = L \ (ind + "        " + jquote("scheduled_principal") + ": " + jnum(po.wf.snapshots[sp, 9]) + ",")
        L = L \ (ind + "        " + jquote("prepayment_principal") + ": " + jnum(po.wf.snapshots[sp, 10]) + ",")
        L = L \ (ind + "        " + jquote("recovery_inflow") + ": " + jnum(po.wf.snapshots[sp, 11]) + ",")
        L = L \ (ind + "        " + jquote("realized_loss") + ": " + jnum(po.wf.snapshots[sp, 12]) + ",")
        L = L \ (ind + "        " + jquote("ending_balance") + ": " + jnum(po.wf.snapshots[sp, 14]))
        L = L \ (ind + "      }" + sep)
    }
    L = L \ (ind + "    ]")
    L = L \ (ind + "  },")

    /* waterfall_summary */
    L = L \ (ind + "  " + jquote("waterfall_summary") + ": {")
    L = L \ (ind + "    " + jquote("periods_executed") + ": " + jint(po.wf.periods_executed) + ",")
    L = L \ (ind + "    " + jquote("call_executed_month") + ": " + jint(po.wf.call_executed_month) + ",")
    L = L \ (ind + "    " + jquote("max_period_imbalance") + ": " + jnum(po.wf.max_period_imbalance) + ",")
    L = L \ (ind + "    " + jquote("total_sources_minus_uses") + ": " + jnum(po.wf.total_sources_minus_uses) + ",")
    L = L \ (ind + "    " + jquote("first_breach_period") + ": [")
    nr = rows(po.wf.first_breach_period)
    for (i = 1; i <= nr; i++) {
        sep = (i < nr ? "," : "")
        L = L \ (ind + "      " + jint(po.wf.first_breach_period[i]) + sep)
    }
    L = L \ (ind + "    ],")
    L = L \ (ind + "    " + jquote("breach_counts") + ": [")
    nr = rows(po.wf.breach_counts)
    for (i = 1; i <= nr; i++) {
        sep = (i < nr ? "," : "")
        L = L \ (ind + "      " + jint(po.wf.breach_counts[i]) + sep)
    }
    L = L \ (ind + "    ]")
    L = L \ (ind + "  },")

    /* tranches */
    L = L \ (ind + "  " + jquote("tranches") + ":")
    L = L \ j_tranches_det(po.tranches, ind + "  ")
    L[rows(L)] = L[rows(L)] + ","

    /* oc_ic_stress_parity */
    L = L \ (ind + "  " + jquote("oc_ic_stress_parity") + ": {")
    L = L \ (ind + "    " + jquote("oc_first_breach_period") + ": " + jint(po.stress_wf.first_breach_period[1]) + ",")
    L = L \ (ind + "    " + jquote("ic_first_breach_period") + ": " + jint(po.stress_wf.first_breach_period[2]) + ",")
    L = L \ (ind + "    " + jquote("oc_breach_count") + ": " + jint(po.stress_wf.breach_counts[1]) + ",")
    L = L \ (ind + "    " + jquote("ic_breach_count") + ": " + jint(po.stress_wf.breach_counts[2]) + ",")
    L = L \ (ind + "    " + jquote("oc_p1_numerator") + ": " + jnum(po.stress_wf.oc_p1_num) + ",")
    L = L \ (ind + "    " + jquote("oc_p1_denominator") + ": " + jnum(po.stress_wf.oc_p1_den) + ",")
    L = L \ (ind + "    " + jquote("oc_p1_ratio") + ": " + jnum(po.stress_wf.oc_p1_ratio) + ",")
    L = L \ (ind + "    " + jquote("oc_p1_cure_required") + ": " + jnum(po.stress_wf.oc_p1_req) + ",")
    L = L \ (ind + "    " + jquote("oc_p1_diverted_interest") + ": " + jnum(po.stress_wf.oc_p1_div) + ",")
    L = L \ (ind + "    " + jquote("oc_p1_post_cure_ratio") + ": " + jnum(po.stress_wf.oc_p1_post) + ",")
    L = L \ (ind + "    " + jquote("stress_max_period_imbalance") + ": " + jnum(po.stress_wf.max_period_imbalance) + ",")
    L = L \ (ind + "    " + jquote("premium_senior_ytw_bey") + ": " + jnum(po.prem_ytw_bey) + ",")
    L = L \ (ind + "    " + jquote("premium_senior_ytw_worst_month") + ": " + jint(po.prem_ytw_m))
    L = L \ (ind + "  },")

    /* raroc_analytic_parity */
    L = L \ (ind + "  " + jquote("raroc_analytic_parity") + ": {")
    L = L \ (ind + "    " + jquote("ead") + ": " + jnum(po.raroc_a.ead) + ",")
    L = L \ (ind + "    " + jquote("asset_correlation") + ": " + jnum(po.raroc_a.asset_correlation) + ",")
    L = L \ (ind + "    " + jquote("maturity_adjustment") + ": " + jnum(po.raroc_a.maturity_adjustment) + ",")
    L = L \ (ind + "    " + jquote("capital_ratio_k") + ": " + jnum(po.raroc_a.capital_ratio_k) + ",")
    L = L \ (ind + "    " + jquote("expected_loss") + ": " + jnum(po.raroc_a.expected_loss) + ",")
    L = L \ (ind + "    " + jquote("economic_capital") + ": " + jnum(po.raroc_a.economic_capital) + ",")
    L = L \ (ind + "    " + jquote("risk_weighted_assets") + ": " + jnum(po.raroc_a.risk_weighted_assets) + ",")
    L = L \ (ind + "    " + jquote("initial_coupon_raroc_pre_tax") + ": " + jnum(po.raroc_a.initial_coupon_raroc_pre_tax) + ",")
    L = L \ (ind + "    " + jquote("initial_coupon_raroc_after_tax") + ": " + jnum(po.raroc_a.initial_coupon_raroc_after_tax) + ",")
    L = L \ (ind + "    " + jquote("initial_coupon_eva") + ": " + jnum(po.raroc_a.initial_coupon_eva) + ",")
    L = L \ (ind + "    " + jquote("hurdle") + ":")
    L = L \ j_raroc_hurdle_analytic(po.raroc_a, ind + "    ")
    L = L \ (ind + "  },")

    /* raroc_mc_parity */
    L = L \ (ind + "  " + jquote("raroc_mc_parity") + ":")
    L = L \ j_raroc_mc(po.raroc_mc, ind + "  ")
    L[rows(L)] = L[rows(L)] + ","

    /* monte_carlo_waterfall_parity */
    L = L \ (ind + "  " + jquote("monte_carlo_waterfall_parity") + ":")
    L = L \ j_mc_wf(po.mc_wf, ind + "  ")

    L = L \ (ind + "}")
    return(L)
}

string colvector build_bench_obj(
    string scalar ind,
    string scalar input_path,
    real scalar runs,
    real scalar num_paths,
    real scalar cold_ms,
    real colvector warm_ms,
    real scalar median_ms,
    real scalar min_ms,
    real scalar max_ms,
    real scalar mean_ms,
    real scalar pps,
    struct PipelineOut scalar pl
)
{
    string colvector L
    real scalar i
    string scalar sep

    L = (ind + "{")
    L = L \ (ind + "  " + jquote("command") + ": " + jquote("bench") + ",")
    L = L \ (ind + "  " + jquote("input_path") + ": " + jquote(input_path) + ",")
    L = L \ (ind + "  " + jquote("input_schema") + ": " + jquote("securitization_z1") + ",")
    L = L \ (ind + "  " + jquote("runs") + ": " + jint(runs) + ",")
    L = L \ (ind + "  " + jquote("num_paths") + ": " + jint(num_paths) + ",")
    L = L \ (ind + "  " + jquote("seed") + ": 42,")
    L = L \ (ind + "  " + jquote("cold_ms") + ": " + jnum(cold_ms) + ",")
    L = L \ (ind + "  " + jquote("warm_runs_ms") + ": [")
    for (i = 1; i <= rows(warm_ms); i++) {
        sep = (i < rows(warm_ms) ? "," : "")
        L = L \ (ind + "    " + jnum(warm_ms[i]) + sep)
    }
    L = L \ (ind + "  ],")
    L = L \ (ind + "  " + jquote("median_ms") + ": " + jnum(median_ms) + ",")
    L = L \ (ind + "  " + jquote("min_ms") + ": " + jnum(min_ms) + ",")
    L = L \ (ind + "  " + jquote("max_ms") + ": " + jnum(max_ms) + ",")
    L = L \ (ind + "  " + jquote("mean_ms") + ": " + jnum(mean_ms) + ",")
    L = L \ (ind + "  " + jquote("paths_per_sec") + ": " + jnum(pps) + ",")
    L = L \ (ind + "  " + jquote("estimates") + ": {")
    L = L \ (ind + "    " + jquote("empirical_securitization") + ": {")
    L = L \ (ind + "      " + jquote("row_count") + ": " + jint(pl.cal.row_count) + ",")
    L = L \ (ind + "      " + jquote("latest_date") + ": " + jquote(pl.cal.latest_date) + ",")
    L = L \ (ind + "      " + jquote("private_rmbs_millions") + ": " + jnum(pl.cal.private_rmbs_millions) + ",")
    L = L \ (ind + "      " + jquote("private_total_mortgages_millions") + ": " + jnum(pl.cal.private_total_mortgages_millions) + ",")
    L = L \ (ind + "      " + jquote("abs_liabilities_millions") + ": " + jnum(pl.cal.abs_liabilities_millions) + ",")
    L = L \ (ind + "      " + jquote("private_rmbs_share") + ": " + jnum(pl.cal.private_rmbs_share) + ",")
    L = L \ (ind + "      " + jquote("calibrated_prepay_shock_vol") + ": " + jnum(pl.cal.calibrated_prepay_shock_vol))
    L = L \ (ind + "    },")
    L = L \ (ind + "    " + jquote("deterministic_waterfall") + ": {")
    L = L \ (ind + "      " + jquote("periods_executed") + ": " + jint(pl.wf.periods_executed) + ",")
    L = L \ (ind + "      " + jquote("call_executed_month") + ": " + jint(pl.wf.call_executed_month) + ",")
    L = L \ (ind + "      " + jquote("max_period_imbalance") + ": " + jnum(pl.wf.max_period_imbalance) + ",")
    L = L \ (ind + "      " + jquote("collateral_balance_conservation_error") + ": " + jnum(pl.wf.balance_conservation_error) + ",")
    L = L \ (ind + "      " + jquote("tranches") + ":")
    L = L \ j_tranches_det(pl.det_tr, ind + "      ")
    L = L \ (ind + "    },")
    L = L \ (ind + "    " + jquote("monte_carlo_waterfall") + ":")
    L = L \ j_mc_wf(pl.mc_wf, ind + "    ")
    L[rows(L)] = L[rows(L)] + ","
    L = L \ (ind + "    " + jquote("raroc_analytic") + ":")
    L = L \ j_raroc_hurdle_analytic(pl.raroc_a, ind + "    ")
    L[rows(L)] = L[rows(L)] + ","
    L = L \ (ind + "    " + jquote("raroc_monte_carlo") + ":")
    L = L \ j_raroc_mc(pl.raroc_mc, ind + "    ")
    L = L \ (ind + "  }")
    L = L \ (ind + "}")
    return(L)
}

_json_lines = ("{")
_json_lines = _json_lines \ ("  " + jquote("engine") + ": " + jquote("StataNow 19.5 SE") + ",")
_json_lines = _json_lines \ ("  " + jquote("stata_version") + ": " + jquote(strofreal(c("stata_version"))) + ",")
_json_lines = _json_lines \ ("  " + jquote("parity_ms") + ": " + jnum(`parity_ms') + ",")
_json_lines = _json_lines \ ("  " + jquote("scale_ms_median") + ": " + jnum(`sb_median_ms') + ",")
_json_lines = _json_lines \ ("  " + jquote("scale_total_ms") + ": " + jnum(`scale_total_ms') + ",")
_json_lines = _json_lines \ ("  " + jquote("scale_note") + ": " + jquote("Uncapped: full 2,898 rows in scale.csv and 10,000 Monte Carlo paths (1 cold + 3 warm runs)") + ",")
_json_lines = _json_lines \ ("  " + jquote("parity") + ":")
_json_lines = _json_lines \ build_parity_obj("  ", `parity_ms', _p_out)
_json_lines[rows(_json_lines)] = _json_lines[rows(_json_lines)] + ","
_json_lines = _json_lines \ ("  " + jquote("parity_metrics") + ":")
_json_lines = _json_lines \ build_parity_obj("  ", `parity_ms', _p_out)
_json_lines[rows(_json_lines)] = _json_lines[rows(_json_lines)] + ","
_json_lines = _json_lines \ ("  " + jquote("parity_bench") + ":")
_json_lines = _json_lines \ build_bench_obj("  ", "benchmarks/data/parity.csv", 1, 1000, `pb_cold_ms', (`pb_warm_ms'), `pb_warm_ms', `pb_warm_ms', `pb_warm_ms', `pb_warm_ms', `pb_pps', _pb_out)
_json_lines[rows(_json_lines)] = _json_lines[rows(_json_lines)] + ","
_json_lines = _json_lines \ ("  " + jquote("scale_bench") + ":")
_json_lines = _json_lines \ build_bench_obj("  ", "benchmarks/data/scale.csv", 3, 10000, `sb_cold_ms', (`sb_w1_ms' \ `sb_w2_ms' \ `sb_w3_ms'), `sb_median_ms', `sb_min_ms', `sb_max_ms', `sb_mean_ms', `sb_pps', _sb_out)
_json_lines = _json_lines \ ("}")
st_numscalar("json_n_lines", rows(_json_lines))
end

file open fh using "benchmarks/stata_results.json", write replace
local n_lines = scalar(json_n_lines)
quietly forvalues i = 1/`n_lines' {
    mata: st_local("jline", _json_lines[`i'])
    file write fh `"`jline'"' _n
}
file close fh

display as text "StataNow 19.5 SE benchmark complete:"
display as text "  parity_ms       = " %12.3f `parity_ms'
display as text "  pb_median_ms    = " %12.3f `pb_warm_ms'
display as text "  scale_cold_ms   = " %12.3f `sb_cold_ms'
display as text "  scale_ms_median = " %12.3f `sb_median_ms'
display as text "  scale_pps       = " %12.1f `sb_pps'

exit, clear
