*! version 0.1.0 2026-12-29 loanprice -- Zero-dependency Stata wrapper for loanprice-rs
*! Wraps the compiled pure-Rust `loanprice-cli` binary via temporary CSV + `shell`,
*! parses JSON output in built-in Mata (zero SSC packages), and stores results
*! in both `e()` and `r()` scalars, macros, and matrices.
*!
*! Examples:
*!   adopath ++ "wrappers/stata"
*!
*!   * 1. Analytic vs. Monte Carlo RAROC hurdle coupon (no dataset required)
*!   loanprice, mode(raroc) pd(0.015) lgd(0.45) hurdle(0.15) paths(2000)
*!   display e(breakeven_coupon) "  " e(spread_bps) "  " r(economic_capital)
*!
*!   * 2. Deterministic $500M 6-tranche CLO/RMBS waterfall
*!   loanprice, mode(waterfall) indexrate(0.045)
*!   matrix list e(tranches)
*!
*!   * 3. Parallel loan-portfolio pricing from active Stata dataset
*!   loanprice drawn_principal pd lgd, paths(0) generate(lp_) replace
*!   ereturn list
*!   return list

program define loanprice, eclass
    version 14.0

    syntax [varlist(default=none)] [if] [in] [, ///
        Mode(string) ///
        Paths(integer 1000) ///
        Seed(integer 42) ///
        Threads(integer 0) ///
        Pd(real 0.015) ///
        Lgd(real 0.45) ///
        Hurdle(real 0.15) ///
        INDEXrate(real 0.045) ///
        USTcsv(string) ///
        BIN(string) ///
        GENerate(name) ///
        REPLACE ///
        NOIsily ]

    * Default mode: estimate when data/varlist provided, otherwise raroc
    local mode = lower(strtrim(`"`mode'"'))
    if `"`mode'"' == "" {
        if `"`varlist'"' != "" | _N > 0 {
            local mode "estimate"
        }
        else {
            local mode "raroc"
        }
    }
    if !inlist(`"`mode'"', "estimate", "raroc", "waterfall", "montecarlo", "monte-carlo") {
        display as error `"loanprice: invalid mode(`mode'); expected estimate, raroc, waterfall, or montecarlo"'
        exit 198
    }
    if `"`mode'"' == "monte-carlo" {
        local mode "montecarlo"
    }
    if `paths' < 0 {
        display as error "loanprice: paths() must be >= 0"
        exit 198
    }
    if `threads' < 0 {
        display as error "loanprice: threads() must be >= 0"
        exit 198
    }

    local gen_prefix `"`generate'"'
    local gen_replace = (`"`replace'"' != "")
    if `"`gen_prefix'"' != "" & `"`mode'"' != "estimate" {
        display as error "loanprice: generate() is only supported with mode(estimate)"
        exit 198
    }
    if `"`gen_prefix'"' != "" & `gen_replace' == 0 {
        foreach suf in coupon spread_bps ec el eva_res {
            capture confirm new variable `gen_prefix'`suf'
            if _rc != 0 {
                display as error "loanprice: variable `gen_prefix'`suf' already exists (specify replace)"
                exit 110
            }
        }
    }

    * Locate compiled loanprice-cli executable
    _loanprice_find_bin `"`bin'"'
    local exe `"`r(bin)'"'

    * Allocate temporary files for CSV marshaling, JSON output, and stderr capture
    tempfile tmpcsv tmpjson tmperr
    local used_csv 0
    local n_sample 0
    tempvar touse

    if `"`mode'"' == "estimate" {
        if _N == 0 {
            display as error "loanprice: no observations in memory for mode(estimate)"
            exit 2000
        }
        marksample touse, novarlist
        quietly count if `touse'
        local n_sample = r(N)
        if `n_sample' == 0 {
            display as error "loanprice: no observations satisfy if/in condition"
            exit 2000
        }

        preserve
        quietly keep if `touse'
        if `"`varlist'"' != "" {
            quietly keep `varlist'
            * If user passed 3 custom numeric variables (prin, pd, lgd), map to loan_portfolio headers
            local nvars : word count `varlist'
            if `nvars' == 3 {
                local has_known 0
                foreach kv in drawn_principal series_id tenor param key total_loans_net {
                    capture confirm variable `kv'
                    if _rc == 0 {
                        local has_known 1
                    }
                }
                if `has_known' == 0 {
                    local v1 : word 1 of `varlist'
                    local v2 : word 2 of `varlist'
                    local v3 : word 3 of `varlist'
                    capture confirm numeric variable `v1' `v2' `v3'
                    if _rc == 0 {
                        rename `v1' drawn_principal
                        rename `v2' pd
                        rename `v3' lgd
                    }
                }
            }
        }
        quietly export delimited using `"`tmpcsv'"', replace
        restore
        local used_csv 1
    }

    * Build CLI flags
    local cli_args ""
    if `"`mode'"' == "estimate" {
        local cli_args `"estimate --input "`tmpcsv'" --paths `paths' --seed `seed'"'
        if `threads' > 0 {
            local cli_args `"`cli_args' --threads `threads'"'
        }
        if `"`ustcsv'"' != "" {
            local cli_args `"`cli_args' --ust-csv "`ustcsv'""'
        }
    }
    else if `"`mode'"' == "raroc" {
        local cli_args `"raroc --pd `pd' --lgd `lgd' --hurdle `hurdle' --paths `paths' --seed `seed'"'
        if `threads' > 0 {
            local cli_args `"`cli_args' --threads `threads'"'
        }
    }
    else if `"`mode'"' == "waterfall" {
        local cli_args `"waterfall --index-rate `indexrate'"'
        if `"`ustcsv'"' != "" {
            local cli_args `"`cli_args' --ust-csv "`ustcsv'""'
        }
    }
    else if `"`mode'"' == "montecarlo" {
        local cli_args `"monte-carlo --paths `paths' --seed `seed'"'
        if `threads' > 0 {
            local cli_args `"`cli_args' --threads `threads'"'
        }
        if `"`ustcsv'"' != "" {
            local cli_args `"`cli_args' --ust-csv "`ustcsv'""'
        }
    }

    local cli_args `"`cli_args' --output "`tmpjson'""'

    * Execute compiled Rust binary via OS shell
    if `"`c(os)'"' == "Windows" {
        local shcmd `"""`exe'" `cli_args' > NUL 2> "`tmperr'"""'
    }
    else {
        local shcmd `""`exe'" `cli_args' > /dev/null 2> "`tmperr'""'
    }
    if `"`noisily'"' != "" {
        display as text `". shell `shcmd'"'
    }
    quietly shell `shcmd'

    * Verify JSON output exists and is non-empty
    capture confirm file `"`tmpjson'"'
    local json_ok = (_rc == 0)
    if `json_ok' {
        mata: st_local("json_rows", strofreal(rows(cat(st_local("tmpjson")))))
        if real("`json_rows'") == 0 | missing(real("`json_rows'")) {
            local json_ok 0
        }
    }
    if `json_ok' == 0 {
        display as error "loanprice: loanprice-cli failed to execute or produce JSON output."
        capture confirm file `"`tmperr'"'
        if _rc == 0 {
            type `"`tmperr'"'
        }
        capture erase `"`tmpcsv'"'
        capture erase `"`tmpjson'"'
        capture erase `"`tmperr'"'
        exit 198
    }

    * Parse JSON in built-in Mata and transfer results to Stata e() storage
    tempname mat_tranches mat_mc mat_loans
    local has_tranches 0
    local has_mc 0
    local has_loans 0
    local schema ""
    local scalar_names ""
    local macro_names ""

    mata: _lp_parse_and_stage( ///
        st_local("tmpjson"), ///
        st_local("mode"), ///
        st_local("mat_tranches"), ///
        st_local("mat_mc"), ///
        st_local("mat_loans"), ///
        st_local("touse"), ///
        st_local("gen_prefix"), ///
        strtoreal(st_local("gen_replace")))

    * Populate e() results
    ereturn clear
    ereturn local cmd "loanprice"
    ereturn local mode `"`mode'"'
    ereturn local binary `"`exe'"'
    if `"`schema'"' != "" {
        ereturn local input_schema `"`schema'"'
    }
    if `n_sample' > 0 {
        ereturn scalar N = `n_sample'
    }

    foreach s of local scalar_names {
        ereturn scalar `s' = scalar(_lp_sc_`s')
        scalar drop _lp_sc_`s'
    }
    foreach m of local macro_names {
        ereturn local `m' `"`_lp_mc_`m''"'
    }

    if `has_tranches' == 1 {
        ereturn matrix tranches = `mat_tranches'
    }
    if `has_mc' == 1 {
        ereturn matrix mc_tranches = `mat_mc'
    }
    if `has_loans' == 1 {
        ereturn matrix loans = `mat_loans'
    }

    * Clean up temporary files
    capture erase `"`tmpcsv'"'
    capture erase `"`tmpjson'"'
    capture erase `"`tmperr'"'

    * Print concise econometric/financial summary table
    _loanprice_display `"`mode'"' `"`schema'"'

    * Mirror all e() scalars, macros, and matrices into r() so both e() and r() work
    _loanprice_mirror_e_to_r
end

* ---------------------------------------------------------------------------
* Internal: Locate loanprice-cli Binary
* ---------------------------------------------------------------------------
program define _loanprice_find_bin, rclass
    version 14.0
    args explicit_bin

    local is_win = (`"`c(os)'"' == "Windows")
    local exe_name = cond(`is_win', "loanprice-cli.exe", "loanprice-cli")

    if `"`explicit_bin'"' != "" {
        capture confirm file `"`explicit_bin'"'
        if _rc != 0 {
            display as error `"loanprice: specified bin(`explicit_bin') not found"'
            exit 601
        }
        return local bin `"`explicit_bin'"'
        exit
    }

    local env_bin : env LOANPRICE_CLI
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local bin `"`env_bin'"'
            exit
        }
        display as error `"loanprice: LOANPRICE_CLI points to missing binary: `env_bin'"'
        exit 601
    }

    local tdir : env CARGO_TARGET_DIR
    if `"`tdir'"' != "" {
        foreach prof in release debug {
            local cand `"`tdir'/`prof'/`exe_name'"'
            capture confirm file `"`cand'"'
            if _rc == 0 {
                return local bin `"`cand'"'
                exit
            }
        }
    }

    * Repo-relative search based on location of loanprice.ado
    capture quietly findfile loanprice.ado
    if _rc == 0 {
        local ado_path `"`r(fn)'"'
        mata: _lp_repo_root_from_ado(st_local("ado_path"))
        if `"`repo_root'"' != "" {
            foreach prof in release debug {
                local cand `"`repo_root'/target/`prof'/`exe_name'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin `"`cand'"'
                    exit
                }
            }
        }
    }

    * Current working directory target/{release,debug}
    foreach prof in release debug {
        local cand `"target/`prof'/`exe_name'"'
        capture confirm file `"`cand'"'
        if _rc == 0 {
            return local bin `"`cand'"'
            exit
        }
    }

    * Final fallback: resolve via OS PATH inside `shell`
    return local bin `"`exe_name'"'
end

* ---------------------------------------------------------------------------
* Internal: Mirror e() Scalars, Macros, and Matrices into r()
* ---------------------------------------------------------------------------
program define _loanprice_mirror_e_to_r, rclass
    version 14.0

    local scalars : e(scalars)
    foreach s of local scalars {
        return scalar `s' = e(`s')
    }
    local macros : e(macros)
    foreach m of local macros {
        return local `m' `"`e(`m')'"'
    }
    local matrices : e(matrices)
    foreach mat of local matrices {
        tempname M
        matrix `M' = e(`mat')
        return matrix `mat' = `M'
    }
end

* ---------------------------------------------------------------------------
* Internal: Concise Summary Output Display
* ---------------------------------------------------------------------------
program define _loanprice_display
    version 14.0
    args mode schema

    display as text ""
    display as text "{hline 72}"
    if `"`schema'"' != "" {
        display as text "loanprice-rs (Rust engine)  |  mode: " as result `"`mode'"' ///
            as text "  |  schema: " as result `"`schema'"'
    }
    else {
        display as text "loanprice-rs (Rust engine)  |  mode: " as result `"`mode'"'
    }
    display as text "{hline 72}"

    if `"`mode'"' == "raroc" {
        display as text "  Analytic IRB  : coupon = " as result %8.4f (e(breakeven_coupon)*100) as text "%" ///
            as text "  spread = " as result %7.2f e(spread_bps) as text " bps" ///
            as text "  EC = " as result %12.2fc e(economic_capital)
        display as text "  Monte Carlo   : coupon = " as result %8.4f (e(mc_breakeven_coupon)*100) as text "%" ///
            as text "  spread = " as result %7.2f e(mc_spread_bps) as text " bps" ///
            as text "  EC = " as result %12.2fc e(mc_economic_capital)
        display as text "  MC VaR(99.9%) : " as result %12.2fc e(mc_var_loss) ///
            as text "  ES(99.9%) = " as result %12.2fc e(mc_es_loss) ///
            as text "  elapsed = " as result %6.2f e(elapsed_ms) as text " ms"
    }
    else if `"`mode'"' == "waterfall" {
        display as text "  Periods = " as result e(periods_executed) ///
            as text "  |  Call month = " as result e(call_month) ///
            as text "  |  Max imbalance = " as result %9.2e e(max_imbalance)
        display as text "  AAA WAL = " as result %6.3f e(aaa_wal) as text " yr" ///
            as text "  |  AAA BEY = " as result %6.3f (e(aaa_bey)*100) as text "%" ///
            as text "  |  AAA Z-spread = " as result %6.2f e(aaa_z_spread_bps) as text " bps"
    }
    else if `"`mode'"' == "montecarlo" {
        display as text "  Paths = " as result e(num_paths) ///
            as text "  |  Seed = " as result e(seed) ///
            as text "  |  Elapsed = " as result %7.2f e(elapsed_ms) as text " ms"
        display as text "  AAA MC PV = " as result %14.2fc e(aaa_pv_mean) ///
            as text "  |  AAA OAS = " as result %6.2f e(aaa_oas_bps) as text " bps" ///
            as text "  |  Equity OAS = " as result %7.2f e(equity_oas_bps) as text " bps"
    }
    else if `"`schema'"' == "loan_portfolio" {
        display as text "  Loans priced = " as result e(loans_priced) ///
            as text "  |  Mean spread = " as result %7.2f e(mean_spread_bps) as text " bps" ///
            as text "  |  Elapsed = " as result %6.2f e(elapsed_ms) as text " ms"
        display as text "  Aggregate EC = " as result %15.2fc e(aggregate_ec)
    }
    else if `"`schema'"' == "fdic_call_reports" {
        display as text "  Banks priced = " as result e(banks_priced) ///
            as text "  |  Median spread = " as result %7.2f e(median_spread_bps) as text " bps" ///
            as text "  |  Elapsed = " as result %6.2f e(elapsed_ms) as text " ms"
        display as text "  Aggregate EC = " as result %15.2fc e(aggregate_ec)
    }
    else {
        display as text "  Periods = " as result e(periods_executed) ///
            as text "  |  AAA OAS = " as result %6.2f e(aaa_oas_bps) as text " bps" ///
            as text "  |  Analytic coupon = " as result %7.4f (e(breakeven_coupon)*100) as text "%"
        display as text "  Elapsed = " as result %7.2f e(elapsed_ms) as text " ms" ///
            as text "  |  Paths = " as result e(num_paths) ///
            as text "  |  Threads = " as result e(threads)
    }
    display as text "{hline 72}"
end

* ===========================================================================
* Built-in Zero-Dependency Mata JSON Parser & Stata Result Stager
* ===========================================================================
mata:

void _lp_repo_root_from_ado(string scalar ado_path)
{
    string scalar norm
    real scalar slash1, slash2, slash3, i

    norm = subinstr(ado_path, "\", "/", .)
    slash1 = 0
    slash2 = 0
    slash3 = 0
    for (i = strlen(norm); i >= 1; i--) {
        if (substr(norm, i, 1) == "/") {
            if (slash1 == 0) slash1 = i
            else if (slash2 == 0) slash2 = i
            else if (slash3 == 0) {
                slash3 = i
                break
            }
        }
    }
    if (slash3 > 1) {
        st_local("repo_root", substr(norm, 1, slash3 - 1))
    }
    else {
        st_local("repo_root", "")
    }
}

real scalar _lp_skip_ws(string scalar s, real scalar p, real scalar n)
{
    real scalar c
    while (p <= n) {
        c = ascii(substr(s, p, 1))
        if (c == 32 | c == 9 | c == 10 | c == 13) {
            p++
        }
        else {
            break
        }
    }
    return(p)
}

real scalar _lp_scan_string_end(string scalar s, real scalar p, real scalar n)
{
    string scalar ch
    p++
    while (p <= n) {
        ch = substr(s, p, 1)
        if (ch == "\") {
            p = p + 2
            continue
        }
        if (ch == char(34)) {
            return(p)
        }
        p++
    }
    return(n)
}

real scalar _lp_scan_value_end(string scalar s, real scalar p, real scalar n)
{
    string scalar first, ch
    real scalar depth, in_str

    p = _lp_skip_ws(s, p, n)
    if (p > n) return(n)
    first = substr(s, p, 1)
    if (first == char(34)) {
        return(_lp_scan_string_end(s, p, n))
    }
    if (first == "{" | first == "[") {
        depth = 0
        in_str = 0
        while (p <= n) {
            ch = substr(s, p, 1)
            if (in_str) {
                if (ch == "\") {
                    p = p + 2
                    continue
                }
                if (ch == char(34)) {
                    in_str = 0
                }
            }
            else {
                if (ch == char(34)) {
                    in_str = 1
                }
                else if (ch == "{" | ch == "[") {
                    depth++
                }
                else if (ch == "}" | ch == "]") {
                    depth--
                    if (depth == 0) return(p)
                }
            }
            p++
        }
        return(n)
    }
    while (p <= n) {
        ch = substr(s, p, 1)
        if (ch == "," | ch == "}" | ch == "]" | ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            return(p - 1)
        }
        p++
    }
    return(n)
}

string scalar _lp_unescape_json_str(string scalar raw)
{
    string scalar inner
    real scalar len
    raw = strtrim(raw)
    len = strlen(raw)
    if (len < 2) return("")
    if (substr(raw, 1, 1) != char(34) | substr(raw, len, 1) != char(34)) {
        return(raw)
    }
    inner = substr(raw, 2, len - 2)
    inner = subinstr(inner, "\" + char(34), char(34), .)
    inner = subinstr(inner, "\\", "\", .)
    return(inner)
}

string scalar _lp_json_get_raw(string scalar obj, string scalar key)
{
    real scalar n, p, kend, vstart, vend
    string scalar kstr

    obj = strtrim(obj)
    n = strlen(obj)
    if (n < 2) return("")
    if (substr(obj, 1, 1) != "{") return("")

    p = _lp_skip_ws(obj, 2, n)
    while (p < n) {
        if (substr(obj, p, 1) == "}") break
        if (substr(obj, p, 1) != char(34)) break

        kend = _lp_scan_string_end(obj, p, n)
        kstr = _lp_unescape_json_str(substr(obj, p, kend - p + 1))
        p = _lp_skip_ws(obj, kend + 1, n)
        if (p > n | substr(obj, p, 1) != ":") break
        vstart = _lp_skip_ws(obj, p + 1, n)
        vend = _lp_scan_value_end(obj, vstart, n)

        if (kstr == key) {
            return(substr(obj, vstart, vend - vstart + 1))
        }

        p = _lp_skip_ws(obj, vend + 1, n)
        if (p <= n & substr(obj, p, 1) == ",") {
            p = _lp_skip_ws(obj, p + 1, n)
        }
        else {
            break
        }
    }
    return("")
}

real scalar _lp_json_num(string scalar obj, string scalar key)
{
    string scalar raw
    raw = strtrim(_lp_json_get_raw(obj, key))
    if (raw == "" | raw == "null") return(.)
    return(strtoreal(raw))
}

string scalar _lp_json_str(string scalar obj, string scalar key)
{
    string scalar raw
    raw = strtrim(_lp_json_get_raw(obj, key))
    if (raw == "" | raw == "null") return("")
    return(_lp_unescape_json_str(raw))
}

string colvector _lp_json_array_items(string scalar arr)
{
    real scalar n, p, vend, count, cap
    string colvector out

    arr = strtrim(arr)
    n = strlen(arr)
    if (n < 2) return(J(0, 1, ""))
    if (substr(arr, 1, 1) != "[") return(J(0, 1, ""))

    cap = 16
    out = J(cap, 1, "")
    count = 0
    p = _lp_skip_ws(arr, 2, n)
    while (p < n) {
        if (substr(arr, p, 1) == "]") break
        vend = _lp_scan_value_end(arr, p, n)
        count++
        if (count > cap) {
            cap = cap * 2
            out = out \ J(cap - rows(out), 1, "")
        }
        out[count] = substr(arr, p, vend - p + 1)
        p = _lp_skip_ws(arr, vend + 1, n)
        if (p <= n & substr(arr, p, 1) == ",") {
            p = _lp_skip_ws(arr, p + 1, n)
        }
        else {
            break
        }
    }
    if (count == 0) return(J(0, 1, ""))
    return(out[1..count])
}

string scalar _lp_safe_stripe(string scalar raw, real scalar fallback_idx)
{
    string scalar out, ch
    real scalar i, c
    out = ""
    for (i = 1; i <= strlen(raw); i++) {
        ch = substr(raw, i, 1)
        c = ascii(ch)
        if ((c >= 65 & c <= 90) | (c >= 97 & c <= 122) | (c >= 48 & c <= 57) | ch == "_") {
            out = out + ch
        }
        else {
            out = out + "_"
        }
    }
    if (strlen(out) == 0) {
        out = "row_" + strofreal(fallback_idx)
    }
    c = ascii(substr(out, 1, 1))
    if (c >= 48 & c <= 57) {
        out = "L_" + out
    }
    if (strlen(out) > 30) {
        out = substr(out, 1, 30)
    }
    return(out)
}

void _lp_stage_scalar(string scalar name, real scalar val, string scalar list_local)
{
    string scalar cur
    st_numscalar("_lp_sc_" + name, val)
    cur = st_local(list_local)
    if (cur == "") st_local(list_local, name)
    else st_local(list_local, cur + " " + name)
}

void _lp_stage_macro(string scalar name, string scalar val, string scalar list_local)
{
    string scalar cur
    st_local("_lp_mc_" + name, val)
    cur = st_local(list_local)
    if (cur == "") st_local(list_local, name)
    else st_local(list_local, cur + " " + name)
}

void _lp_stage_raroc_block(string scalar obj, string scalar prefix)
{
    if (strtrim(obj) == "" | strtrim(obj) == "null") return
    _lp_stage_scalar(prefix + "breakeven_coupon", _lp_json_num(obj, "breakeven_coupon"), "scalar_names")
    _lp_stage_scalar(prefix + "spread_bps", _lp_json_num(obj, "credit_spread_over_ftp_bps"), "scalar_names")
    _lp_stage_scalar(prefix + "achieved_raroc", _lp_json_num(obj, "achieved_raroc_after_tax"), "scalar_names")
    _lp_stage_scalar(prefix + "eva_residual", _lp_json_num(obj, "eva_residual"), "scalar_names")
    _lp_stage_scalar(prefix + "eir_at_hurdle", _lp_json_num(obj, "eir_at_hurdle"), "scalar_names")
    _lp_stage_scalar(prefix + "ead", _lp_json_num(obj, "ead"), "scalar_names")
    _lp_stage_scalar(prefix + "asset_correlation", _lp_json_num(obj, "asset_correlation"), "scalar_names")
    _lp_stage_scalar(prefix + "maturity_adjustment", _lp_json_num(obj, "maturity_adjustment"), "scalar_names")
    _lp_stage_scalar(prefix + "expected_loss", _lp_json_num(obj, "expected_loss"), "scalar_names")
    _lp_stage_scalar(prefix + "economic_capital", _lp_json_num(obj, "economic_capital"), "scalar_names")
    _lp_stage_scalar(prefix + "raroc_pre_tax", _lp_json_num(obj, "raroc_pre_tax"), "scalar_names")
    _lp_stage_scalar(prefix + "raroc_after_tax", _lp_json_num(obj, "raroc_after_tax"), "scalar_names")
    if (prefix == "mc_") {
        _lp_stage_scalar("mc_var_loss", _lp_json_num(obj, "var_loss"), "scalar_names")
        _lp_stage_scalar("mc_es_loss", _lp_json_num(obj, "es_loss"), "scalar_names")
        _lp_stage_scalar("mc_std_error", _lp_json_num(obj, "mc_std_error"), "scalar_names")
    }
}

void _lp_stage_det_tranches(string scalar wf_obj, string scalar mat_name)
{
    string colvector items
    real scalar m, i
    real matrix M
    string matrix rstripe, cstripe
    string scalar item, tname

    items = _lp_json_array_items(_lp_json_get_raw(wf_obj, "tranches"))
    m = rows(items)
    if (m == 0) return

    M = J(m, 8, .)
    rstripe = J(m, 2, "")
    for (i = 1; i <= m; i++) {
        item = items[i]
        tname = _lp_json_str(item, "name")
        rstripe[i, 2] = _lp_safe_stripe(tname, i)
        M[i, 1] = _lp_json_num(item, "wal_years")
        M[i, 2] = _lp_json_num(item, "irr_bey")
        M[i, 3] = _lp_json_num(item, "irr_ear")
        M[i, 4] = _lp_json_num(item, "modified_duration")
        M[i, 5] = _lp_json_num(item, "z_spread_bps")
        M[i, 6] = _lp_json_num(item, "total_interest")
        M[i, 7] = _lp_json_num(item, "total_principal")
        M[i, 8] = _lp_json_num(item, "principal_loss")
        if (tname == "AAA") {
            _lp_stage_scalar("aaa_wal", M[i, 1], "scalar_names")
            _lp_stage_scalar("aaa_bey", M[i, 2], "scalar_names")
            _lp_stage_scalar("aaa_mod_dur", M[i, 4], "scalar_names")
            _lp_stage_scalar("aaa_z_spread_bps", M[i, 5], "scalar_names")
        }
        else if (tname == "Equity") {
            _lp_stage_scalar("equity_bey", M[i, 2], "scalar_names")
            _lp_stage_scalar("equity_z_spread_bps", M[i, 5], "scalar_names")
        }
    }

    cstripe = (J(8, 1, ""), ("wal_years" \ "irr_bey" \ "irr_ear" \ "mod_dur" \ "z_spread_bps" \ "total_interest" \ "total_principal" \ "principal_loss"))
    st_matrix(mat_name, M)
    st_matrixrowstripe(mat_name, rstripe)
    st_matrixcolstripe(mat_name, cstripe)
    st_local("has_tranches", "1")
}

void _lp_stage_mc_tranches(string scalar mc_obj, string scalar mat_name)
{
    string colvector items
    real scalar m, i
    real matrix M
    string matrix rstripe, cstripe
    string scalar item, tname

    items = _lp_json_array_items(_lp_json_get_raw(mc_obj, "tranches"))
    m = rows(items)
    if (m == 0) return

    M = J(m, 10, .)
    rstripe = J(m, 2, "")
    for (i = 1; i <= m; i++) {
        item = items[i]
        tname = _lp_json_str(item, "name")
        rstripe[i, 2] = _lp_safe_stripe(tname, i)
        M[i, 1] = _lp_json_num(item, "pv_mean")
        M[i, 2] = _lp_json_num(item, "pv_std_dev")
        M[i, 3] = _lp_json_num(item, "pv_std_error")
        M[i, 4] = _lp_json_num(item, "pv_p05")
        M[i, 5] = _lp_json_num(item, "pv_p50")
        M[i, 6] = _lp_json_num(item, "pv_p95")
        M[i, 7] = _lp_json_num(item, "wal_mean_years")
        M[i, 8] = _lp_json_num(item, "loss_mean")
        M[i, 9] = _lp_json_num(item, "loss_probability")
        M[i, 10] = _lp_json_num(item, "oas_bps")
        if (tname == "AAA") {
            _lp_stage_scalar("aaa_pv_mean", M[i, 1], "scalar_names")
            _lp_stage_scalar("aaa_oas_bps", M[i, 10], "scalar_names")
        }
        else if (tname == "Equity") {
            _lp_stage_scalar("equity_pv_mean", M[i, 1], "scalar_names")
            _lp_stage_scalar("equity_oas_bps", M[i, 10], "scalar_names")
        }
    }

    cstripe = (J(10, 1, ""), ("pv_mean" \ "pv_sd" \ "pv_se" \ "pv_p05" \ "pv_p50" \ "pv_p95" \ "wal_mean" \ "loss_mean" \ "loss_prob" \ "oas_bps"))
    st_matrix(mat_name, M)
    st_matrixrowstripe(mat_name, rstripe)
    st_matrixcolstripe(mat_name, cstripe)
    st_local("has_mc", "1")
}

void _lp_write_generated_vars(
    real matrix M,
    string scalar touse_var,
    string scalar prefix,
    real scalar allow_replace)
{
    string rowvector suffixes
    real colvector touse_vec, idx
    real scalar k, vid
    string scalar vname

    suffixes = ("coupon", "spread_bps", "ec", "el", "eva_res")
    touse_vec = st_data(., touse_var)
    idx = selectindex(touse_vec :== 1)
    if (rows(idx) != rows(M)) {
        errprintf("loanprice: sample row count (%f) differs from returned loans (%f)\n", rows(idx), rows(M))
        exit(498)
    }

    for (k = 1; k <= cols(suffixes); k++) {
        vname = prefix + suffixes[k]
        vid = _st_varindex(vname)
        if (!missing(vid)) {
            if (allow_replace) {
                stata("drop " + vname)
            }
            else {
                errprintf("loanprice: variable %s already exists (specify replace)\n", vname)
                exit(110)
            }
        }
        (void) st_addvar("double", vname)
        st_store(idx, vname, M[, k])
    }
}

void _lp_parse_and_stage(
    string scalar json_path,
    string scalar mode,
    string scalar mat_tranches,
    string scalar mat_mc,
    string scalar mat_loans,
    string scalar touse_var,
    string scalar gen_prefix,
    real scalar gen_replace)
{
    string scalar text, est, dwf, mcw, emp, inner, schema
    string colvector items
    real scalar m, i, max_mat
    real matrix M
    string matrix rstripe, cstripe

    text = invtokens(cat(json_path)', char(10))

    if (mode == "raroc") {
        _lp_stage_scalar("elapsed_ms", _lp_json_num(text, "elapsed_ms"), "scalar_names")
        _lp_stage_raroc_block(_lp_json_get_raw(text, "analytic"), "")
        _lp_stage_raroc_block(_lp_json_get_raw(text, "monte_carlo"), "mc_")
        return
    }

    if (mode == "waterfall") {
        _lp_stage_scalar("index_rate", _lp_json_num(text, "index_rate"), "scalar_names")
        _lp_stage_scalar("periods_executed", _lp_json_num(text, "periods_executed"), "scalar_names")
        _lp_stage_scalar("call_month", _lp_json_num(text, "call_executed_month"), "scalar_names")
        _lp_stage_scalar("max_imbalance", _lp_json_num(text, "max_period_imbalance"), "scalar_names")
        _lp_stage_scalar("balance_error", _lp_json_num(text, "collateral_balance_conservation_error"), "scalar_names")
        _lp_stage_det_tranches(text, mat_tranches)
        return
    }

    if (mode == "montecarlo") {
        _lp_stage_scalar("elapsed_ms", _lp_json_num(text, "elapsed_ms"), "scalar_names")
        inner = _lp_json_get_raw(text, "result")
        _lp_stage_scalar("num_paths", _lp_json_num(inner, "num_paths"), "scalar_names")
        _lp_stage_scalar("seed", _lp_json_num(inner, "seed"), "scalar_names")
        _lp_stage_mc_tranches(inner, mat_mc)
        return
    }

    /* mode == "estimate" */
    schema = _lp_json_str(text, "input_schema")
    st_local("schema", schema)
    _lp_stage_scalar("elapsed_ms", _lp_json_num(text, "elapsed_ms"), "scalar_names")
    _lp_stage_scalar("threads", _lp_json_num(text, "threads"), "scalar_names")
    _lp_stage_scalar("num_paths", _lp_json_num(text, "num_paths"), "scalar_names")
    _lp_stage_scalar("seed", _lp_json_num(text, "seed"), "scalar_names")

    est = _lp_json_get_raw(text, "estimates")

    if (schema == "loan_portfolio") {
        _lp_stage_scalar("loans_priced", _lp_json_num(est, "loans_priced"), "scalar_names")
        _lp_stage_scalar("mean_spread_bps", _lp_json_num(est, "mean_credit_spread_bps"), "scalar_names")
        _lp_stage_scalar("aggregate_ec", _lp_json_num(est, "aggregate_economic_capital"), "scalar_names")
        _lp_stage_raroc_block(_lp_json_get_raw(est, "first_loan_mc_raroc"), "mc_")

        items = _lp_json_array_items(_lp_json_get_raw(est, "loans"))
        m = rows(items)
        if (m > 0) {
            M = J(m, 5, .)
            rstripe = J(m, 2, "")
            for (i = 1; i <= m; i++) {
                rstripe[i, 2] = _lp_safe_stripe(_lp_json_str(items[i], "loan_id"), i)
                M[i, 1] = _lp_json_num(items[i], "breakeven_coupon")
                M[i, 2] = _lp_json_num(items[i], "credit_spread_over_ftp_bps")
                M[i, 3] = _lp_json_num(items[i], "economic_capital")
                M[i, 4] = _lp_json_num(items[i], "expected_loss")
                M[i, 5] = _lp_json_num(items[i], "eva_residual")
            }
            _lp_stage_scalar("mean_coupon", mean(M[, 1]), "scalar_names")
            _lp_stage_scalar("total_expected_loss", colsum(M[, 4]), "scalar_names")

            if (gen_prefix != "") {
                _lp_write_generated_vars(M, touse_var, gen_prefix, gen_replace)
            }

            max_mat = (c("stata_version") >= 16 ? c("max_matsize") : c("matsize"))
            if (missing(max_mat) | max_mat < 100) max_mat = 800
            if (m <= max_mat) {
                cstripe = (J(5, 1, ""), ("breakeven_coupon" \ "spread_bps" \ "economic_capital" \ "expected_loss" \ "eva_residual"))
                st_matrix(mat_loans, M)
                st_matrixrowstripe(mat_loans, rstripe)
                st_matrixcolstripe(mat_loans, cstripe)
                st_local("has_loans", "1")
            }
        }
        return
    }

    if (schema == "fdic_call_reports") {
        _lp_stage_scalar("banks_priced", _lp_json_num(est, "banks_priced"), "scalar_names")
        _lp_stage_scalar("mean_coupon", _lp_json_num(est, "mean_breakeven_coupon"), "scalar_names")
        _lp_stage_scalar("median_coupon", _lp_json_num(est, "median_breakeven_coupon"), "scalar_names")
        _lp_stage_scalar("mean_spread_bps", _lp_json_num(est, "mean_credit_spread_bps"), "scalar_names")
        _lp_stage_scalar("median_spread_bps", _lp_json_num(est, "median_credit_spread_bps"), "scalar_names")
        _lp_stage_scalar("p95_spread_bps", _lp_json_num(est, "p95_credit_spread_bps"), "scalar_names")
        _lp_stage_scalar("aggregate_ec", _lp_json_num(est, "aggregate_economic_capital"), "scalar_names")
        _lp_stage_scalar("max_eva_residual", _lp_json_num(est, "max_eva_residual"), "scalar_names")
        _lp_stage_raroc_block(_lp_json_get_raw(est, "representative_bank_mc_raroc"), "mc_")
        return
    }

    /* securitization_z1, ust_yield_curve, key_value_params */
    dwf = _lp_json_get_raw(est, "deterministic_waterfall")
    if (dwf != "") {
        _lp_stage_scalar("periods_executed", _lp_json_num(dwf, "periods_executed"), "scalar_names")
        _lp_stage_scalar("call_month", _lp_json_num(dwf, "call_executed_month"), "scalar_names")
        _lp_stage_scalar("max_imbalance", _lp_json_num(dwf, "max_period_imbalance"), "scalar_names")
        _lp_stage_det_tranches(dwf, mat_tranches)
    }
    mcw = _lp_json_get_raw(est, "monte_carlo_waterfall")
    if (mcw != "") {
        _lp_stage_mc_tranches(mcw, mat_mc)
    }
    _lp_stage_raroc_block(_lp_json_get_raw(est, "raroc_analytic"), "")
    _lp_stage_raroc_block(_lp_json_get_raw(est, "raroc_monte_carlo"), "mc_")

    if (schema == "securitization_z1") {
        emp = _lp_json_get_raw(est, "empirical_securitization")
        _lp_stage_scalar("empirical_rows", _lp_json_num(emp, "row_count"), "scalar_names")
        _lp_stage_scalar("private_rmbs_share", _lp_json_num(emp, "private_rmbs_share"), "scalar_names")
        _lp_stage_scalar("prepay_shock_vol", _lp_json_num(emp, "calibrated_prepay_shock_vol"), "scalar_names")
        _lp_stage_macro("latest_date", _lp_json_str(emp, "latest_date"), "macro_names")
    }
    else if (schema == "ust_yield_curve") {
        _lp_stage_scalar("ust_tenor_count", _lp_json_num(est, "ust_tenor_count"), "scalar_names")
        _lp_stage_scalar("zero_rate_3m", _lp_json_num(est, "zero_rate_3m"), "scalar_names")
        _lp_stage_scalar("zero_rate_3y", _lp_json_num(est, "zero_rate_3y"), "scalar_names")
        _lp_stage_scalar("zero_rate_10y", _lp_json_num(est, "zero_rate_10y"), "scalar_names")
        _lp_stage_macro("anchor_date", _lp_json_str(est, "anchor_date"), "macro_names")
    }
}

end
