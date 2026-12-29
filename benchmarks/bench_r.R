#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle & benchmark for loanprice-rs.
#
# Implements the mathematical specification in `docs/MATH_SPEC.md` and matches
# `benchmarks/bench_python.py` using ONLY installed packages (`base`, `stats`,
# `data.table` — zero `install.packages()`, zero `jsonlite`):
#   - Par-to-zero UST curve bootstrapping (log-linear discount interpolation + uniroot)
#   - Federal Reserve Z.1 securitization empirical calibration (`data.table::fread`)
#   - Canonical $500M 5-debt + equity (AAA/AA/A/BBB/BB/Equity) 360-month CLO/RMBS
#     collateral pool & waterfall (PSA/SMM, SDA/MDR, 6-month LGD recovery lag,
#     reserve account, OC/IC exact algebraic diversion cures, turbo amortization,
#     10% clean-up call)
#   - WAL, IRR/EIR (periodic, nominal, BEY, EAR via uniroot), Macaulay/Modified
#     Duration, Analytic Convexity, DV01, Z-spread, and Yield-to-Worst (YTW)
#   - OC/IC diversion trigger & premium senior YTW stress test
#   - Basel II/III IRB ASRF & RAROC/EVA analytic hurdle pricing
#   - Vectorized multi-path Hull-White 1F Monte Carlo CLO/RMBS waterfall + OAS
#   - Vectorized multi-path Vasicek + Frye-Jacobs LGD stochastic RAROC hurdle solver
#
# Usage:
#   Rscript benchmarks/bench_r.R [--parity-input ...] [--scale-input ...]
#       [--parity-paths 1000] [--scale-paths 10000] [--runs 3] [--seed 42]
#       [--output benchmarks/r_results.json]

options(scipen = 999, digits = 17L)

# ---------------------------------------------------------------------------
# Path & CLI Helpers
# ---------------------------------------------------------------------------

detect_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- "--file="
  matched <- grep(paste0("^", file_flag), cmd_args, value = TRUE)
  if (length(matched) > 0L) {
    script_path <- sub(paste0("^", file_flag), "", matched[1L])
    return(dirname(normalizePath(script_path, mustWork = TRUE)))
  }
  if (file.exists(file.path("benchmarks", "data", "parity.csv"))) {
    return(normalizePath("benchmarks", mustWork = TRUE))
  }
  normalizePath(getwd(), mustWork = TRUE)
}

parse_cli_args <- function(repo_root) {
  cfg <- list(
    parity_input = file.path(repo_root, "benchmarks", "data", "parity.csv"),
    scale_input = file.path(repo_root, "benchmarks", "data", "scale.csv"),
    parity_paths = 1000L,
    scale_paths = 10000L,
    runs = 3L,
    seed = 42L,
    output = file.path(repo_root, "benchmarks", "r_results.json")
  )
  args <- commandArgs(trailingOnly = TRUE)
  i <- 1L
  n <- length(args)
  while (i <= n) {
    key <- args[i]
    if (i == n) {
      stop(sprintf("Missing value for argument: %s", key))
    }
    val <- args[i + 1L]
    if (key == "--parity-input") {
      cfg$parity_input <- val
    } else if (key == "--scale-input") {
      cfg$scale_input <- val
    } else if (key == "--parity-paths") {
      cfg$parity_paths <- as.integer(val)
    } else if (key == "--scale-paths") {
      cfg$scale_paths <- as.integer(val)
    } else if (key == "--runs") {
      cfg$runs <- as.integer(val)
    } else if (key == "--seed") {
      cfg$seed <- as.integer(val)
    } else if (key == "--output") {
      cfg$output <- val
    } else {
      stop(sprintf("Unknown argument: %s", key))
    }
    i <- i + 2L
  }
  if (!is.finite(cfg$parity_paths) || cfg$parity_paths < 1L) {
    stop("--parity-paths must be >= 1")
  }
  if (!is.finite(cfg$scale_paths) || cfg$scale_paths < 1L) {
    stop("--scale-paths must be >= 1")
  }
  if (!is.finite(cfg$runs) || cfg$runs < 1L) {
    stop("--runs must be >= 1")
  }
  cfg
}

# ---------------------------------------------------------------------------
# Minimal Base-R JSON Serializer (no jsonlite dependency)
# ---------------------------------------------------------------------------

as_json_array <- function(x) {
  structure(as.list(x), class = "json_array")
}

json_escape_string <- function(s) {
  if (length(s) == 0L || is.na(s)) {
    return("null")
  }
  out <- gsub("\\", "\\\\", s, fixed = TRUE)
  out <- gsub("\"", "\\\"", out, fixed = TRUE)
  out <- gsub("\b", "\\b", out, fixed = TRUE)
  out <- gsub("\f", "\\f", out, fixed = TRUE)
  out <- gsub("\n", "\\n", out, fixed = TRUE)
  out <- gsub("\r", "\\r", out, fixed = TRUE)
  out <- gsub("\t", "\\t", out, fixed = TRUE)
  raw_bytes <- charToRaw(enc2utf8(out))
  byte_ints <- as.integer(raw_bytes)
  if (any(byte_ints < 32L)) {
    pieces <- character(length(raw_bytes))
    for (k in seq_along(raw_bytes)) {
      b <- byte_ints[k]
      if (b < 32L) {
        pieces[k] <- sprintf("\\u%04x", b)
      } else {
        pieces[k] <- rawToChar(raw_bytes[k])
      }
    }
    out <- paste0(pieces, collapse = "")
  }
  paste0("\"", out, "\"")
}

json_format_scalar <- function(x) {
  if (is.null(x) || length(x) == 0L) {
    return("null")
  }
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (isTRUE(x)) "true" else "false")
  }
  if (is.integer(x)) {
    if (is.na(x)) return("null")
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (is.na(x) || !is.finite(x)) return("null")
    if (x == 0.0) return("0.0")
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) {
    return(json_escape_string(x))
  }
  stop(sprintf("Unsupported JSON scalar class: %s", paste(class(x), collapse = ",")))
}

to_json <- function(x, indent = 0L) {
  pad <- paste(rep(" ", indent), collapse = "")
  pad_in <- paste(rep(" ", indent + 2L), collapse = "")

  if (is.null(x)) {
    return("null")
  }
  if (inherits(x, "json_array")) {
    n <- length(x)
    if (n == 0L) {
      return("[]")
    }
    elems <- vapply(x, function(el) to_json(el, indent + 2L), character(1L))
    return(paste0("[\n", paste0(pad_in, elems, collapse = ",\n"), "\n", pad, "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    n <- length(x)
    if (n == 0L) {
      return(if (!is.null(nms)) "{}" else "[]")
    }
    if (!is.null(nms)) {
      entries <- character(n)
      for (k in seq_len(n)) {
        key_str <- json_escape_string(nms[k])
        val_str <- to_json(x[[k]], indent + 2L)
        entries[k] <- paste0(pad_in, key_str, ": ", val_str)
      }
      return(paste0("{\n", paste(entries, collapse = ",\n"), "\n", pad, "}"))
    }
    elems <- vapply(x, function(el) to_json(el, indent + 2L), character(1L))
    return(paste0("[\n", paste0(pad_in, elems, collapse = ",\n"), "\n", pad, "]"))
  }
  if (length(x) > 1L) {
    elems <- vapply(seq_along(x), function(k) json_format_scalar(x[k]), character(1L))
    return(paste0("[", paste(elems, collapse = ", "), "]"))
  }
  if (length(x) == 0L) {
    return("[]")
  }
  json_format_scalar(x)
}

# ---------------------------------------------------------------------------
# Canonical Definitions (matching loanprice-cli & benchmarks/bench_python.py)
# ---------------------------------------------------------------------------

CANONICAL_UST_QUOTES <- list(
  maturity = c(0.25, 0.50, 1.00, 2.00, 5.00, 10.00, 30.00),
  yield = c(0.0439, 0.0458, 0.0469, 0.0472, 0.0470, 0.0486, 0.0524),
  freq = c(2L, 2L, 2L, 2L, 2L, 2L, 2L)
)

make_tranche <- function(name, initial_balance, coupon_type, rate_or_spread,
                         floor, cap, deferrable, issue_price) {
  list(
    name = name,
    initial_balance = as.numeric(initial_balance),
    coupon_type = coupon_type,
    rate_or_spread = as.numeric(rate_or_spread),
    floor = as.numeric(floor),
    cap = if (is.null(cap)) NULL else as.numeric(cap),
    deferrable = isTRUE(deferrable),
    issue_price = as.numeric(issue_price)
  )
}

make_coverage_test <- function(name, test_type, tested_tranche_index,
                               trigger_ratio, haircut = 1.0) {
  list(
    name = name,
    test_type = test_type,
    tested_tranche_index = as.integer(tested_tranche_index), # 1-based R index
    trigger_ratio = as.numeric(trigger_ratio),
    haircut = as.numeric(haircut)
  )
}

canonical_clo_500m_deal <- function() {
  list(
    name = "Canonical $500M 5-Tranche CLO/RMBS Benchmark",
    initial_balance = 500000000.0,
    pool_coupon_type = "floating",
    pool_rate_or_spread = 0.0375,
    pool_floor = 0.0500,
    pool_cap = 0.1400,
    servicing_fee_rate = 0.0025,
    trustee_fee_rate = 0.0005,
    term_months = 360L,
    seasoning_months = 0L,
    amortization = "level_pay",
    prepay_type = "psa",
    psa_mult = 1.5,
    psa_ramp = 30L,
    psa_peak = 0.06,
    default_type = "sda",
    default_param = 1.5,
    lgd = 0.40,
    lag_months = 6L,
    tranches = list(
      make_tranche("AAA", 315000000.0, "floating", 0.0135, 0.0135, NULL, FALSE, 1.00),
      make_tranche("AA",   60000000.0, "floating", 0.0185, 0.0185, NULL, FALSE, 1.00),
      make_tranche("A",    35000000.0, "floating", 0.0250, 0.0250, NULL, TRUE,  1.00),
      make_tranche("BBB",  30000000.0, "floating", 0.0365, 0.0365, NULL, TRUE,  1.00),
      make_tranche("BB",   20000000.0, "floating", 0.0650, 0.0650, NULL, TRUE,  0.98),
      make_tranche("Equity", 40000000.0, "equity", 0.0,    0.0,    NULL, FALSE, 0.95)
    ),
    # 1-based tranche indices: AA = 2, BBB = 4, BB = 5
    coverage_tests = list(
      make_coverage_test("Class AA OC Test",  "oc", 2L, 1.22, 1.0),
      make_coverage_test("Class AA IC Test",  "ic", 2L, 1.20, 1.0),
      make_coverage_test("Class BBB OC Test", "oc", 4L, 1.08, 1.0),
      make_coverage_test("Class BB OC Test",  "oc", 5L, 1.04, 1.0)
    ),
    turbo_enabled = TRUE,
    turbo_start_month = 61L,
    turbo_targets = c(5L, 4L), # 1-based: BB, BBB
    turbo_share = 0.50,
    turbo_on_breach_only = FALSE,
    reserve_initial = 2500000.0,
    reserve_target = 1000000.0,
    reserve_factor = 0.005,
    cleanup_call_factor = 0.10,
    optional_redemption_month = 24L,
    call_price_factor = 1.0
  )
}

oc_ic_stress_deal <- function() {
  list(
    name = "OC/IC Cure Verification Deal",
    initial_balance = 100000000.0,
    pool_coupon_type = "fixed",
    pool_rate_or_spread = 0.12,
    pool_floor = 0.0,
    pool_cap = NULL,
    servicing_fee_rate = 0.0025,
    trustee_fee_rate = 0.0005,
    term_months = 60L,
    seasoning_months = 0L,
    amortization = "bullet",
    prepay_type = "constant",
    psa_mult = 0.0,
    psa_ramp = 30L,
    psa_peak = 0.06,
    default_type = "constant",
    default_param = 0.05,
    lgd = 0.60,
    lag_months = 0L,
    tranches = list(
      make_tranche("Senior", 80000000.0, "fixed",  0.05, 0.0, NULL, FALSE, 1.0),
      make_tranche("Mezz",   15000000.0, "fixed",  0.08, 0.0, NULL, TRUE,  1.0),
      make_tranche("Equity",  5000000.0, "equity", 0.0,  0.0, NULL, FALSE, 1.0)
    ),
    coverage_tests = list(
      make_coverage_test("Senior OC", "oc", 1L, 1.255, 1.0),
      make_coverage_test("Senior IC", "ic", 1L, 3.00,  1.0)
    ),
    turbo_enabled = FALSE,
    turbo_start_month = 1L,
    turbo_targets = integer(0),
    turbo_share = 0.0,
    turbo_on_breach_only = FALSE,
    reserve_initial = NULL,
    reserve_target = 0.0,
    reserve_factor = 0.0,
    cleanup_call_factor = NULL,
    optional_redemption_month = 12L,
    call_price_factor = 1.0
  )
}

canonical_loan_spec <- function(funding_rate, capital_return_rate) {
  list(
    drawn_principal = 10000000.0,
    undrawn_commitment = 2000000.0,
    ccf = 0.50,
    coupon_rate = funding_rate + 0.028,
    maturity_years = 3.0,
    origination_fee_rate = 0.0050,
    commitment_fee_rate = 0.0025,
    transaction_cost = 15000.0,
    funding_rate = funding_rate,
    operating_cost_rate = 0.0035,
    fixed_operating_cost = 12000.0,
    pd = 0.015,
    lgd = 0.45,
    capital_return_rate = capital_return_rate,
    tax_rate = 0.21,
    hurdle_rate = 0.15,
    confidence_level = 0.999,
    ead = 10000000.0 + 0.50 * 2000000.0
  )
}

# ---------------------------------------------------------------------------
# Zero-Curve Bootstrapping (Log-Linear Discount Interpolation + uniroot)
# ---------------------------------------------------------------------------

eval_log_linear_df <- function(times, dfs, t) {
  if (t <= 0.0) return(1.0)
  n <- length(times)
  if (t <= times[1L]) {
    z0 <- -log(dfs[1L]) / times[1L]
    return(exp(-z0 * t))
  }
  if (t >= times[n]) {
    zl <- -log(dfs[n]) / times[n]
    return(exp(-zl * t))
  }
  seg <- findInterval(t, times, rightmost.closed = TRUE)
  if (seg < 1L) seg <- 1L
  if (seg >= n) seg <- n - 1L
  w <- (t - times[seg]) / (times[seg + 1L] - times[seg])
  exp((1.0 - w) * log(dfs[seg]) + w * log(dfs[seg + 1L]))
}

curve_log_discount_vec <- function(curve, ts) {
  n <- length(curve$times)
  ln_d <- stats::approx(curve$times, curve$ln_dfs, xout = ts, rule = 2)$y
  low <- ts <= curve$times[1L]
  high <- ts >= curve$times[n]
  if (any(low)) ln_d[low] <- -curve$zero_rates[1L] * ts[low]
  if (any(high)) ln_d[high] <- -curve$zero_rates[n] * ts[high]
  ln_d
}

curve_discount_factor <- function(curve, t) {
  if (t == 0.0) return(1.0)
  exp(curve_log_discount_vec(curve, t))
}

curve_zero_rate <- function(curve, t) {
  -curve_log_discount_vec(curve, t) / t
}

curve_monthly_dfs <- function(curve, n_months) {
  ts <- seq_len(n_months) / 12.0
  exp(curve_log_discount_vec(curve, ts))
}

curve_forward_grid <- function(curve, dt, horizon) {
  ts <- seq_len(horizon) * dt
  ln_d <- curve_log_discount_vec(curve, ts)
  prev <- c(0.0, ln_d[-horizon])
  -(ln_d - prev) / dt
}

bootstrap_par_curve <- function(quotes) {
  n_q <- length(quotes$maturity)
  times <- numeric(0)
  zeros <- numeric(0)
  dfs <- numeric(0)

  for (idx in seq_len(n_q)) {
    t_i <- quotes$maturity[idx]
    y_i <- quotes$yield[idx]
    freq <- quotes$freq[idx]
    step <- 1.0 / freq

    if (t_i <= step + 1e-12) {
      d_i <- exp(-freq * t_i * log1p(y_i / freq))
    } else {
      pay_dates <- numeric(0)
      u <- t_i
      while (u > 1e-9) {
        pay_dates <- c(pay_dates, u)
        u <- u - step
      }
      pay_dates <- rev(pay_dates)
      m_p <- length(pay_dates)
      prev_u <- c(0.0, pay_dates[-m_p])
      coupons <- y_i * (pay_dates - prev_u)
      c_final <- coupons[m_p]

      n_t <- length(times)
      t_prev <- if (n_t > 0L) times[n_t] else 0.0
      d_prev <- if (n_t > 0L) dfs[n_t] else 1.0

      known_sum <- 0.0
      unk_w <- numeric(0)
      unk_c <- numeric(0)
      if (m_p > 1L) {
        for (k in seq_len(m_p - 1L)) {
          du <- pay_dates[k]
          cu <- coupons[k]
          if (du <= t_prev + 1e-12 && n_t > 0L) {
            known_sum <- known_sum + cu * eval_log_linear_df(times, dfs, du)
          } else {
            unk_w <- c(unk_w, (du - t_prev) / (t_i - t_prev))
            unk_c <- c(unk_c, cu)
          }
        }
      }

      if (length(unk_w) == 0L) {
        d_i <- (1.0 - known_sum) / (1.0 + c_final)
      } else {
        obj <- function(d) {
          known_sum - 1.0 + (1.0 + c_final) * d +
            sum(unk_c * (d_prev ^ (1.0 - unk_w)) * (d ^ unk_w))
        }
        d_i <- stats::uniroot(
          obj,
          lower = 1e-15,
          upper = max(d_prev * 2.5, 2.0),
          tol = 1e-15,
          maxiter = 1000L
        )$root
      }
    }

    times <- c(times, t_i)
    dfs <- c(dfs, d_i)
    zeros <- c(zeros, -log(d_i) / t_i)
  }

  list(
    times = times,
    zero_rates = zeros,
    discount_factors = dfs,
    ln_dfs = log(dfs)
  )
}

max_par_repricing_error <- function(curve, quotes) {
  err <- 0.0
  for (idx in seq_along(quotes$maturity)) {
    t_i <- quotes$maturity[idx]
    y_i <- quotes$yield[idx]
    freq <- quotes$freq[idx]
    if (t_i > 0.5) {
      n_c <- as.integer(round(t_i * freq))
      c_half <- y_i / freq
      pv <- 0.0
      for (k in seq_len(n_c)) {
        cf <- if (k == n_c) 1.0 + c_half else c_half
        pv <- pv + cf * curve_discount_factor(curve, k / freq)
      }
      err <- max(err, abs(pv - 1.0))
    }
  }
  err
}

# ---------------------------------------------------------------------------
# Federal Reserve Z.1 Securitization Empirical Calibration (data.table::fread)
# ---------------------------------------------------------------------------

calibrate_securitization_csv <- function(path) {
  dt <- data.table::fread(
    path,
    colClasses = c(series_id = "character", date = "character", value = "numeric"),
    showProgress = FALSE
  )
  sids <- trimws(as.character(dt[["series_id"]]))
  dates <- trimws(as.character(dt[["date"]]))
  vals <- as.numeric(dt[["value"]])
  row_count <- length(vals)
  latest_date <- max(dates)

  latest_val_for <- function(target_sid, default_val) {
    idx <- which(sids == target_sid)
    if (length(idx) == 0L) return(default_val)
    d_sub <- dates[idx]
    max_d <- max(d_sub)
    matches <- idx[d_sub == max_d]
    vals[matches[length(matches)]]
  }

  rmbs_idx <- which(sids == "BOGZ1FL673065105Q" & vals > 0.0)
  if (length(rmbs_idx) >= 3L) {
    ord <- order(dates[rmbs_idx])
    rmbs_vals <- vals[rmbs_idx[ord]]
    log_rets <- diff(log(rmbs_vals))
    q_vol_ann <- stats::sd(log_rets) * 2.0
  } else {
    q_vol_ann <- 0.10
  }

  private_rmbs <- latest_val_for("BOGZ1FL673065105Q", 597125.0)
  private_total <- latest_val_for("BOGZ1FL673065005Q", 1211183.0)
  abs_liab <- latest_val_for("IABSDSL", 2010595.0)
  share <- if (private_total > 0.0) max(0.0, min(1.0, private_rmbs / private_total)) else 0.50
  prepay_vol <- max(0.05, min(0.25, q_vol_ann))

  list(
    row_count = as.integer(row_count),
    latest_date = latest_date,
    private_rmbs_millions = private_rmbs,
    private_total_mortgages_millions = private_total,
    abs_liabilities_millions = abs_liab,
    private_rmbs_share = share,
    calibrated_prepay_shock_vol = prepay_vol
  )
}

# ---------------------------------------------------------------------------
# Prepayment / Default / Coupon Helpers
# ---------------------------------------------------------------------------

cpr_to_smm <- function(cpr) {
  -expm1(log1p(-cpr) / 12.0)
}

psa_cpr <- function(seasoning_month, mult, ramp, peak) {
  pmin(mult * peak * pmin(seasoning_month / ramp, 1.0), 1.0 - 1e-12)
}

sda_cdr <- function(seasoning_month, mult) {
  base <- numeric(length(seasoning_month))
  m1 <- seasoning_month <= 30.0
  m2 <- !m1 & (seasoning_month <= 60.0)
  m3 <- !m1 & !m2 & (seasoning_month <= 120.0)
  m4 <- !m1 & !m2 & !m3
  if (any(m1)) base[m1] <- 0.0002 * seasoning_month[m1]
  if (any(m2)) base[m2] <- 0.0060
  if (any(m3)) base[m3] <- 0.0060 - 0.000095 * (seasoning_month[m3] - 60.0)
  if (any(m4)) base[m4] <- 0.0003
  pmin(mult * base, 1.0 - 1e-12)
}

pool_wac <- function(deal, idx_rate) {
  if (deal$pool_coupon_type == "fixed") {
    return(deal$pool_rate_or_spread)
  }
  rate <- max(idx_rate + deal$pool_rate_or_spread, deal$pool_floor)
  if (!is.null(deal$pool_cap)) {
    rate <- min(rate, deal$pool_cap)
  }
  max(rate, 0.0)
}

tranche_coupon <- function(tr, idx_rate) {
  if (tr$coupon_type == "equity") {
    return(0.0)
  }
  if (tr$coupon_type == "fixed") {
    return(tr$rate_or_spread)
  }
  rate <- max(idx_rate + tr$rate_or_spread, tr$floor)
  if (!is.null(tr$cap)) {
    rate <- min(rate, tr$cap)
  }
  max(rate, 0.0)
}

group_tests_by_tranche <- function(deal) {
  m <- length(deal$tranches)
  grouped <- vector("list", m)
  n_t <- length(deal$coverage_tests)
  for (j in seq_len(m)) {
    items <- list()
    if (n_t > 0L) {
      for (idx in seq_len(n_t)) {
        t_obj <- deal$coverage_tests[[idx]]
        if (t_obj$tested_tranche_index == j && t_obj$test_type == "oc") {
          items[[length(items) + 1L]] <- list(idx = idx, test = t_obj)
        }
      }
      for (idx in seq_len(n_t)) {
        t_obj <- deal$coverage_tests[[idx]]
        if (t_obj$tested_tranche_index == j && t_obj$test_type == "ic") {
          items[[length(items) + 1L]] <- list(idx = idx, test = t_obj)
        }
      }
    }
    grouped[[j]] <- items
  }
  grouped
}

find_equity_index <- function(deal) {
  for (i in seq_along(deal$tranches)) {
    if (deal$tranches[[i]]$coupon_type == "equity") {
      return(i)
    }
  }
  NULL
}

# ---------------------------------------------------------------------------
# Deterministic Collateral + Multi-Tranche Waterfall Engine
# ---------------------------------------------------------------------------

run_deterministic_waterfall <- function(deal, index_rate, forced_call_month = NULL) {
  term <- deal$term_months
  lag <- deal$lag_months
  t_end <- term + lag
  m <- length(deal$tranches)
  equity_idx <- find_equity_index(deal)
  num_rated <- if (!is.null(equity_idx)) equity_idx - 1L else m
  grouped_tests <- group_tests_by_tranche(deal)

  q_len <- term + lag + 2L
  sched_par <- numeric(q_len)
  sched_rec <- numeric(q_len)
  sched_loss <- numeric(q_len)

  raw_periods <- vector("list", t_end)
  bal <- deal$initial_balance
  cum_dep <- 0.0

  for (period in seq_len(t_end)) {
    age <- deal$seasoning_months + period
    beg <- bal
    if (period <= term && beg > 0.0) {
      wac <- pool_wac(deal, index_rate)
      wac_m <- wac / 12.0
      mdr <- if (deal$default_type == "sda") {
        cpr_to_smm(sda_cdr(age, deal$default_param))
      } else {
        cpr_to_smm(deal$default_param)
      }
      smm <- if (deal$prepay_type == "psa") {
        cpr_to_smm(psa_cpr(age, deal$psa_mult, deal$psa_ramp, deal$psa_peak))
      } else {
        cpr_to_smm(deal$psa_mult)
      }
      d_amt <- beg * mdr
      surv <- max(beg - d_amt, 0.0)
      settle <- period + lag
      sched_par[settle] <- sched_par[settle] + d_amt
      sched_rec[settle] <- sched_rec[settle] + d_amt * (1.0 - deal$lgd)
      sched_loss[settle] <- sched_loss[settle] + d_amt * deal$lgd
      gross_int <- surv * wac_m
      serv_fee <- beg * (deal$servicing_fee_rate / 12.0)
      trust_fee <- beg * (deal$trustee_fee_rate / 12.0)
      rem_n <- term - period + 1L
      if (period == term) {
        sched_p <- surv
      } else if (deal$amortization == "bullet") {
        sched_p <- 0.0
      } else if (wac_m > 0.0) {
        sched_p <- min(surv * (wac_m / expm1(rem_n * log1p(wac_m))), surv)
      } else {
        sched_p <- surv / rem_n
      }
      prep_p <- if (period < term) max(surv - sched_p, 0.0) * smm else 0.0
      cum_dep <- cum_dep + d_amt + sched_p + prep_p
      end_b <- if (period == term) 0.0 else max(deal$initial_balance - cum_dep, 0.0)
    } else {
      smm <- 0.0; mdr <- 0.0; d_amt <- 0.0; gross_int <- 0.0
      serv_fee <- 0.0; trust_fee <- 0.0; sched_p <- 0.0; prep_p <- 0.0; end_b <- 0.0
    }

    rec_in <- sched_rec[period]
    loss_in <- sched_loss[period]
    q_lo <- period + 1L
    q_hi <- min(period + lag, q_len)
    if (lag > 0L && q_lo <= q_hi) {
      pipe_par <- sum(sched_par[seq.int(q_lo, q_hi)])
      pipe_rec <- sum(sched_rec[seq.int(q_lo, q_hi)])
    } else {
      pipe_par <- 0.0
      pipe_rec <- 0.0
    }

    raw_periods[[period]] <- list(
      period = period,
      beginning_balance = beg,
      smm = smm,
      mdr = mdr,
      default_amount = d_amt,
      gross_interest = gross_int,
      servicing_fee = serv_fee,
      trustee_fee = trust_fee,
      scheduled_principal = sched_p,
      prepayment_principal = prep_p,
      recovery_inflow = rec_in,
      realized_loss = loss_in,
      total_principal_proceeds = sched_p + prep_p + rec_in,
      ending_balance = end_b,
      pipeline_default_par = pipe_par,
      pipeline_expected_recovery = pipe_rec
    )
    bal <- end_b
  }

  init_bal <- vapply(deal$tranches, function(tr) tr$initial_balance, numeric(1L))
  cur_bal <- init_bal
  cum_prin <- numeric(m)
  cur_pik <- numeric(m)
  has_res <- !is.null(deal$reserve_initial)
  reserve_bal <- if (has_res) deal$reserve_initial else 0.0

  tranche_cf_mat <- matrix(0.0, nrow = m, ncol = t_end)
  tranche_prin_mat <- matrix(0.0, nrow = m, ncol = t_end)
  tranche_int_mat <- matrix(0.0, nrow = m, ncol = t_end)
  realized_periods <- vector("list", t_end)

  num_tests <- length(deal$coverage_tests)
  first_breach <- vector("list", num_tests) # NULL = never breached
  breach_counts <- integer(num_tests)
  oc_p1 <- NULL
  call_month <- NULL
  max_imb <- 0.0
  total_sources_all <- 0.0
  total_uses_all <- 0.0
  prev_pipe_par <- 0.0
  prev_pipe_rec <- 0.0
  periods_executed <- 0L

  m_coupons <- vapply(deal$tranches, function(tr) tranche_coupon(tr, index_rate) / 12.0, numeric(1L))

  for (p_idx in seq_len(t_end)) {
    raw_p <- raw_periods[[p_idx]]
    period <- raw_p$period
    if (!is.null(forced_call_month)) {
      triggered <- (period == forced_call_month)
    } else if (!is.null(deal$cleanup_call_factor)) {
      triggered <- (
        period > 1L &&
        raw_p$beginning_balance > 0.0 &&
        (raw_p$beginning_balance / deal$initial_balance) <= deal$cleanup_call_factor
      )
    } else {
      triggered <- FALSE
    }

    if (triggered) {
      call_month <- period
      beg <- raw_p$beginning_balance
      wac <- pool_wac(deal, index_rate)
      sched_p <- beg * deal$call_price_factor
      rec_in <- prev_pipe_rec
      p <- list(
        period = period,
        beginning_balance = beg,
        smm = 0.0,
        mdr = 0.0,
        default_amount = 0.0,
        gross_interest = beg * (wac / 12.0),
        servicing_fee = beg * (deal$servicing_fee_rate / 12.0),
        trustee_fee = beg * (deal$trustee_fee_rate / 12.0),
        scheduled_principal = sched_p,
        prepayment_principal = 0.0,
        recovery_inflow = rec_in,
        realized_loss = max(prev_pipe_par - rec_in, 0.0),
        total_principal_proceeds = sched_p + rec_in,
        ending_balance = 0.0,
        pipeline_default_par = 0.0,
        pipeline_expected_recovery = 0.0
      )
    } else {
      p <- raw_p
    }
    realized_periods[[p_idx]] <- p
    periods_executed <- p_idx

    beg_bal <- cur_bal
    beg_pik <- cur_pik
    int_paid <- numeric(m)
    pik_paid <- numeric(m)
    unpaid_sen <- numeric(m)
    reg_prin <- numeric(m)
    div_prin <- numeric(m)
    turbo_prin <- numeric(m)

    i_rem <- p$gross_interest
    res_draw <- 0.0
    res_dep <- 0.0
    is_last <- triggered || (p_idx == t_end)

    if (has_res) {
      res_target <- if (is_last || p$ending_balance <= 1e-12) {
        0.0
      } else {
        max(deal$reserve_target, deal$reserve_factor * p$ending_balance)
      }
      if (reserve_bal > res_target) {
        rel <- reserve_bal - res_target
        reserve_bal <- reserve_bal - rel
        res_draw <- res_draw + rel
        i_rem <- i_rem + rel
      }
    } else {
      res_target <- 0.0
    }

    total_fees <- p$trustee_fee + p$servicing_fee
    if (i_rem < total_fees && reserve_bal > 0.0) {
      draw <- min(total_fees - i_rem, reserve_bal)
      reserve_bal <- reserve_bal - draw
      res_draw <- res_draw + draw
      i_rem <- i_rem + draw
    }
    admin_paid <- min(max(i_rem, 0.0), p$trustee_fee)
    i_rem <- i_rem - admin_paid
    serv_paid <- min(max(i_rem, 0.0), p$servicing_fee)
    i_rem <- i_rem - serv_paid
    fees_paid <- admin_paid + serv_paid
    unpaid_fee <- max(total_fees - fees_paid, 0.0)

    any_breached <- FALSE
    if (num_rated > 0L) {
      for (j in seq_len(num_rated)) {
        tr <- deal$tranches[[j]]
        due <- (beg_bal[j] + beg_pik[j]) * m_coupons[j]
        if (!tr$deferrable && i_rem < due && reserve_bal > 0.0) {
          draw <- min(due - i_rem, reserve_bal)
          reserve_bal <- reserve_bal - draw
          res_draw <- res_draw + draw
          i_rem <- i_rem + draw
        }
        paid <- min(max(i_rem, 0.0), due)
        i_rem <- i_rem - paid
        int_paid[j] <- int_paid[j] + paid
        shortfall <- max(due - paid, 0.0)
        if (shortfall > 0.0) {
          if (tr$deferrable) {
            cur_pik[j] <- cur_pik[j] + shortfall
          } else {
            unpaid_sen[j] <- unpaid_sen[j] + shortfall
          }
        }

        if (tr$deferrable && beg_pik[j] > 0.0 && i_rem > 0.0) {
          cure_pik <- min(i_rem, beg_pik[j], cur_pik[j])
          i_rem <- i_rem - cure_pik
          cur_pik[j] <- cur_pik[j] - cure_pik
          pik_paid[j] <- pik_paid[j] + cure_pik
        }

        t_list <- grouped_tests[[j]]
        if (length(t_list) > 0L) {
          for (item in t_list) {
            test_idx <- item$idx
            test <- item$test
            if (test$test_type == "oc") {
              num <- p$ending_balance + p$total_principal_proceeds +
                test$haircut * p$pipeline_expected_recovery
              den <- sum(cur_bal[seq_len(j)] + cur_pik[seq_len(j)])
              if (den <= 1e-15) {
                ratio <- Inf; breached <- FALSE; req <- 0.0; applied <- 0.0
              } else {
                ratio <- num / den
                if (ratio < test$trigger_ratio) {
                  req <- max(0.0, den - num / test$trigger_ratio)
                  budget <- min(max(i_rem, 0.0), req, den)
                  rem <- budget
                  for (u in seq_len(j)) {
                    if (rem <= 0.0) break
                    if (cur_pik[u] > 0.0) {
                      dp <- min(rem, cur_pik[u])
                      cur_pik[u] <- cur_pik[u] - dp
                      pik_paid[u] <- pik_paid[u] + dp
                      rem <- rem - dp
                    }
                    if (rem > 0.0 && cur_bal[u] > 0.0) {
                      dn <- min(rem, cur_bal[u])
                      cum_prin[u] <- cum_prin[u] + dn
                      cur_bal[u] <- max(init_bal[u] - cum_prin[u], 0.0)
                      div_prin[u] <- div_prin[u] + dn
                      rem <- rem - dn
                    }
                  }
                  applied <- budget - rem
                  i_rem <- i_rem - applied
                  breached <- TRUE
                } else {
                  breached <- FALSE; req <- 0.0; applied <- 0.0
                }
              }
              if (period == 1L && test_idx == 1L && is.null(oc_p1)) {
                oc_p1 <- list(
                  numerator = num,
                  denominator = den,
                  ratio = ratio,
                  cure_required = req,
                  diverted_interest = applied,
                  post_cure_ratio = if (den > applied) num / (den - applied) else Inf
                )
              }
            } else {
              num <- max(p$gross_interest - p$servicing_fee - p$trustee_fee, 0.0)
              den <- sum((cur_bal[seq_len(j)] + cur_pik[seq_len(j)]) * m_coupons[seq_len(j)])
              if (den <= 1e-15) {
                ratio <- Inf; breached <- FALSE; req <- 0.0; applied <- 0.0
              } else {
                ratio <- num / den
                if (ratio < test$trigger_ratio) {
                  delta_i <- max(0.0, den - num / test$trigger_ratio)
                  req <- 0.0
                  for (u in seq_len(j)) {
                    cu <- m_coupons[u]
                    carry <- cur_bal[u] + cur_pik[u]
                    if (cu > 0.0 && carry > 0.0 && delta_i > 0.0) {
                      xu <- min(carry, delta_i / cu)
                      req <- req + xu
                      delta_i <- max(0.0, delta_i - cu * xu)
                    }
                  }
                  budget <- min(max(i_rem, 0.0), req)
                  rem <- budget
                  for (u in seq_len(j)) {
                    if (rem <= 0.0) break
                    if (cur_pik[u] > 0.0) {
                      dp <- min(rem, cur_pik[u])
                      cur_pik[u] <- cur_pik[u] - dp
                      pik_paid[u] <- pik_paid[u] + dp
                      rem <- rem - dp
                    }
                    if (rem > 0.0 && cur_bal[u] > 0.0) {
                      dn <- min(rem, cur_bal[u])
                      cum_prin[u] <- cum_prin[u] + dn
                      cur_bal[u] <- max(init_bal[u] - cum_prin[u], 0.0)
                      div_prin[u] <- div_prin[u] + dn
                      rem <- rem - dn
                    }
                  }
                  applied <- budget - rem
                  i_rem <- i_rem - applied
                  breached <- TRUE
                } else {
                  breached <- FALSE; req <- 0.0; applied <- 0.0
                }
              }
            }
            if (breached) {
              any_breached <- TRUE
              breach_counts[test_idx] <- breach_counts[test_idx] + 1L
              if (is.null(first_breach[[test_idx]])) {
                first_breach[[test_idx]] <- period
              }
            }
          }
        }
      }
    }

    if (has_res && reserve_bal < res_target && i_rem > 0.0) {
      dep <- min(i_rem, res_target - reserve_bal)
      reserve_bal <- reserve_bal + dep
      res_dep <- res_dep + dep
      i_rem <- i_rem - dep
    }

    if (
      deal$turbo_enabled &&
      period >= deal$turbo_start_month &&
      i_rem > 0.0 &&
      (!deal$turbo_on_breach_only || any_breached)
    ) {
      t_budget <- deal$turbo_share * i_rem
      t_rem <- t_budget
      for (tidx in deal$turbo_targets) {
        if (t_rem <= 0.0) break
        if (tidx > num_rated) next
        if (cur_pik[tidx] > 0.0) {
          dp <- min(t_rem, cur_pik[tidx])
          cur_pik[tidx] <- cur_pik[tidx] - dp
          pik_paid[tidx] <- pik_paid[tidx] + dp
          t_rem <- t_rem - dp
        }
        if (t_rem > 0.0 && cur_bal[tidx] > 0.0) {
          dn <- min(t_rem, cur_bal[tidx])
          cum_prin[tidx] <- cum_prin[tidx] + dn
          cur_bal[tidx] <- max(init_bal[tidx] - cum_prin[tidx], 0.0)
          turbo_prin[tidx] <- turbo_prin[tidx] + dn
          t_rem <- t_rem - dn
        }
      }
      i_rem <- i_rem - (t_budget - t_rem)
    }

    unalloc <- 0.0
    if (!is.null(equity_idx)) {
      int_paid[equity_idx] <- int_paid[equity_idx] + max(i_rem, 0.0)
    } else {
      unalloc <- unalloc + max(i_rem, 0.0)
    }

    p_rem <- p$total_principal_proceeds
    if (unpaid_fee > 0.0 && p_rem > 0.0) {
      cure <- min(p_rem, unpaid_fee)
      p_rem <- p_rem - cure
      fees_paid <- fees_paid + cure
    }
    if (num_rated > 0L) {
      for (j in seq_len(num_rated)) {
        if (unpaid_sen[j] > 0.0 && p_rem > 0.0) {
          cure <- min(p_rem, unpaid_sen[j])
          p_rem <- p_rem - cure
          int_paid[j] <- int_paid[j] + cure
          unpaid_sen[j] <- unpaid_sen[j] - cure
        }
      }
      for (j in seq_len(num_rated)) {
        if (p_rem <= 0.0) break
        if (cur_pik[j] > 0.0) {
          dp <- min(p_rem, cur_pik[j])
          cur_pik[j] <- cur_pik[j] - dp
          pik_paid[j] <- pik_paid[j] + dp
          p_rem <- p_rem - dp
        }
        if (p_rem > 0.0 && cur_bal[j] > 0.0) {
          dn <- min(p_rem, cur_bal[j])
          cum_prin[j] <- cum_prin[j] + dn
          cur_bal[j] <- max(init_bal[j] - cum_prin[j], 0.0)
          reg_prin[j] <- reg_prin[j] + dn
          p_rem <- p_rem - dn
        }
      }
    }
    if (!is.null(equity_idx)) {
      ptail <- max(p_rem, 0.0)
      reg_prin[equity_idx] <- reg_prin[equity_idx] + ptail
      cum_prin[equity_idx] <- cum_prin[equity_idx] + ptail
      cur_bal[equity_idx] <- max(init_bal[equity_idx] - cum_prin[equity_idx], 0.0)
    } else {
      unalloc <- unalloc + max(p_rem, 0.0)
    }

    sources <- p$gross_interest + p$total_principal_proceeds + res_draw
    prin_vec <- reg_prin + div_prin + turbo_prin
    int_vec <- int_paid + pik_paid
    cf_vec <- int_vec + prin_vec
    uses <- fees_paid + res_dep + unalloc + sum(cf_vec)
    tranche_cf_mat[, p_idx] <- cf_vec
    tranche_prin_mat[, p_idx] <- prin_vec
    tranche_int_mat[, p_idx] <- int_vec

    max_imb <- max(max_imb, abs(sources - uses))
    total_sources_all <- total_sources_all + sources
    total_uses_all <- total_uses_all + uses

    prev_pipe_par <- p$pipeline_default_par
    prev_pipe_rec <- p$pipeline_expected_recovery
    if (triggered) break
  }

  realized_periods <- realized_periods[seq_len(periods_executed)]
  tranche_cf <- lapply(seq_len(m), function(j) tranche_cf_mat[j, seq_len(periods_executed)])
  tranche_prin <- lapply(seq_len(m), function(j) tranche_prin_mat[j, seq_len(periods_executed)])
  tranche_int <- lapply(seq_len(m), function(j) tranche_int_mat[j, seq_len(periods_executed)])

  total_int <- sum(vapply(realized_periods, function(x) x$gross_interest, numeric(1L)))
  total_sched <- sum(vapply(realized_periods, function(x) x$scheduled_principal, numeric(1L)))
  total_prep <- sum(vapply(realized_periods, function(x) x$prepayment_principal, numeric(1L)))
  total_def <- sum(vapply(realized_periods, function(x) x$default_amount, numeric(1L)))
  total_rec <- sum(vapply(realized_periods, function(x) x$recovery_inflow, numeric(1L)))
  total_loss <- sum(vapply(realized_periods, function(x) x$realized_loss, numeric(1L)))
  last_p <- realized_periods[[periods_executed]]
  cons_err <- abs(
    deal$initial_balance -
      (last_p$ending_balance + last_p$pipeline_default_par +
       total_sched + total_prep + total_rec + total_loss)
  )

  list(
    periods = realized_periods,
    periods_executed = periods_executed,
    tranche_cf = tranche_cf,
    tranche_prin = tranche_prin,
    tranche_int = tranche_int,
    ending_balances = cur_bal,
    first_breach_period = first_breach,
    breach_counts = breach_counts,
    call_executed_month = call_month,
    max_period_imbalance = max_imb,
    total_sources_minus_uses = total_sources_all - total_uses_all,
    total_interest = total_int,
    total_scheduled_principal = total_sched,
    total_prepayments = total_prep,
    total_defaults = total_def,
    total_recoveries = total_rec,
    total_realized_losses = total_loss,
    balance_conservation_error = cons_err,
    oc_p1 = oc_p1
  )
}

# ---------------------------------------------------------------------------
# Fixed-Income Analytics: IRR (uniroot), WAL, Duration, Convexity, Z-spread, YTW
# ---------------------------------------------------------------------------

solve_irr <- function(initial_outflow, cfs) {
  t_idx <- seq_along(cfs)
  npv_u <- function(u) {
    sum(cfs * exp(-t_idx * u)) - initial_outflow
  }

  f0 <- npv_u(0.0)
  if (abs(f0) <= 1e-14) {
    u <- 0.0
  } else if (f0 > 0.0) {
    lo <- 0.0
    hi <- 0.01
    while (npv_u(hi) > 0.0 && hi < 50.0) {
      lo <- hi
      hi <- hi * 2.0
    }
    u <- stats::uniroot(npv_u, lower = lo, upper = hi, tol = 1e-15, maxiter = 1000L)$root
  } else {
    u_min <- -min(650.0 / length(cfs), 20.0)
    hi <- 0.0
    lo <- max(-0.005, u_min)
    while (npv_u(lo) < 0.0 && lo > u_min) {
      hi <- lo
      lo <- max(lo * 2.0, u_min)
    }
    u <- stats::uniroot(npv_u, lower = lo, upper = hi, tol = 1e-15, maxiter = 1000L)$root
  }

  r_m <- expm1(u)
  list(
    periodic_rate = r_m,
    nominal_annual_rate = 12.0 * r_m,
    bond_equivalent_yield = 2.0 * expm1(6.0 * u),
    effective_annual_rate = expm1(12.0 * u),
    npv_residual = npv_u(u)
  )
}

solve_spread_over_dcf <- function(dcf, target_price) {
  t_yr <- seq_along(dcf) / 12.0
  obj <- function(s) {
    sum(dcf * exp(-s * t_yr)) - target_price
  }

  f0 <- obj(0.0)
  if (abs(f0) <= 1e-14) {
    return(list(spread = 0.0, residual = f0))
  }
  if (f0 > 0.0) {
    lo <- 0.0
    hi <- 0.02
    while (obj(hi) > 0.0 && hi < 50.0) {
      lo <- hi
      hi <- hi * 2.0
    }
  } else {
    s_min <- -min(600.0 / max(length(dcf) / 12.0, 1.0), 20.0)
    hi <- 0.0
    lo <- max(-0.02, s_min)
    while (obj(lo) < 0.0 && lo > s_min) {
      hi <- lo
      lo <- max(lo * 2.0, s_min)
    }
  }
  s_star <- stats::uniroot(obj, lower = lo, upper = hi, tol = 1e-15, maxiter = 1000L)$root
  list(spread = s_star, residual = obj(s_star))
}

analyze_all_tranches <- function(deal, wf, curve, index_rate, candidate_calls = NULL) {
  m <- length(deal$tranches)
  out <- vector("list", m)

  no_cleanup_wf <- NULL
  ytw_wfs <- list()
  if (!is.null(candidate_calls)) {
    if (!is.null(wf$call_executed_month)) {
      no_cleanup <- deal
      no_cleanup$cleanup_call_factor <- NULL
      no_cleanup_wf <- run_deterministic_waterfall(no_cleanup, index_rate, NULL)
    }
    u_calls <- sort(unique(as.integer(candidate_calls)))
    max_m <- deal$term_months + deal$lag_months
    for (cm in u_calls) {
      if (cm >= 1L && cm <= max_m) {
        ytw_wfs[[as.character(cm)]] <- run_deterministic_waterfall(deal, index_rate, cm)
      }
    }
  }

  for (j in seq_len(m)) {
    tr <- deal$tranches[[j]]
    cfs <- wf$tranche_cf[[j]]
    prin <- wf$tranche_prin[[j]]
    t_idx <- seq_along(cfs)
    total_prin <- sum(prin)
    wal <- if (total_prin > 0.0) sum((t_idx / 12.0) * prin) / total_prin else 0.0
    price <- tr$issue_price * tr$initial_balance
    irr <- solve_irr(price, cfs)
    r_m <- irr$periodic_rate
    u <- log1p(r_m)
    pv_vec <- cfs * exp(-t_idx * u)
    pv_sum <- sum(pv_vec)
    mac_dur <- sum((t_idx / 12.0) * pv_vec) / pv_sum
    mod_dur <- mac_dur / (1.0 + r_m)
    conv <- sum((t_idx * (t_idx + 1.0) / 144.0) * pv_vec) / (pv_sum * (1.0 + r_m) ^ 2)
    dv01 <- pv_sum * mod_dur * 1e-4

    dfs <- curve_monthly_dfs(curve, length(cfs))
    z_res <- solve_spread_over_dcf(cfs * dfs, price)

    ytw_bey <- NULL
    ytw_ear <- NULL
    ytw_month <- NULL
    if (!is.null(candidate_calls)) {
      nat_m <- if (!is.null(wf$call_executed_month)) wf$call_executed_month else wf$periods_executed
      best_m <- nat_m
      best_bey <- irr$bond_equivalent_yield
      best_ear <- irr$effective_annual_rate

      if (!is.null(no_cleanup_wf)) {
        mirr <- solve_irr(price, no_cleanup_wf$tranche_cf[[j]])
        if (mirr$bond_equivalent_yield < best_bey) {
          best_m <- no_cleanup_wf$periods_executed
          best_bey <- mirr$bond_equivalent_yield
          best_ear <- mirr$effective_annual_rate
        }
      }
      if (length(ytw_wfs) > 0L) {
        for (nm in names(ytw_wfs)) {
          cm <- as.integer(nm)
          cwf <- ytw_wfs[[nm]]
          cirr <- solve_irr(price, cwf$tranche_cf[[j]])
          if (cirr$bond_equivalent_yield < best_bey) {
            best_m <- cm
            best_bey <- cirr$bond_equivalent_yield
            best_ear <- cirr$effective_annual_rate
          }
        }
      }
      ytw_month <- as.integer(best_m)
      ytw_bey <- best_bey
      ytw_ear <- best_ear
    }

    loss <- wf$ending_balances[j]
    out[[j]] <- list(
      name = tr$name,
      initial_balance = tr$initial_balance,
      wal_years = wal,
      irr_periodic = irr$periodic_rate,
      irr_nominal_annual = irr$nominal_annual_rate,
      irr_bey = irr$bond_equivalent_yield,
      irr_ear = irr$effective_annual_rate,
      irr_npv_residual = irr$npv_residual,
      macaulay_duration = mac_dur,
      modified_duration = mod_dur,
      analytic_convexity = conv,
      dv01 = dv01,
      z_spread_bps = z_res$spread * 10000.0,
      ytw_bey = ytw_bey,
      ytw_ear = ytw_ear,
      ytw_worst_month = ytw_month,
      total_interest = sum(wf$tranche_int[[j]]),
      total_principal = total_prin,
      principal_loss = loss,
      loss_severity = loss / tr$initial_balance
    )
  }
  out
}

# ---------------------------------------------------------------------------
# Basel II/III IRB ASRF & RAROC Analytic Engine
# ---------------------------------------------------------------------------

basel_asset_correlation_corp <- function(pd_val) {
  psi <- (-expm1(-50.0 * pd_val)) / (-expm1(-50.0))
  0.12 * psi + 0.24 * (1.0 - psi)
}

basel_maturity_adjustment_corp <- function(pd_val, maturity_years) {
  m_val <- max(1.0, min(5.0, maturity_years))
  b <- (0.11852 - 0.05478 * log(pd_val)) ^ 2
  (1.0 + (m_val - 2.5) * b) / (1.0 - 1.5 * b)
}

basel_irb_capital <- function(spec) {
  rho <- basel_asset_correlation_corp(spec$pd)
  ma <- basel_maturity_adjustment_corp(spec$pd, spec$maturity_years)
  cond_pd <- stats::pnorm(
    (stats::qnorm(spec$pd) + sqrt(rho) * stats::qnorm(spec$confidence_level)) / sqrt(1.0 - rho)
  )
  k <- max((spec$lgd * cond_pd - spec$pd * spec$lgd) * ma, 0.0)
  ead <- spec$ead
  el <- ead * spec$pd * spec$lgd
  ec <- ead * k
  list(
    ead = ead,
    asset_correlation = rho,
    maturity_adjustment = ma,
    capital_ratio_k = k,
    expected_loss = el,
    economic_capital = ec,
    risk_weighted_assets = 12.5 * ec
  )
}

level_pay_beg_balances <- function(principal, coupon_rate, horizon) {
  bals <- numeric(horizon)
  bal <- principal
  r_m <- coupon_rate / 12.0
  for (m_idx in seq_len(horizon)) {
    bals[m_idx] <- bal
    rem <- horizon - m_idx + 1L
    if (m_idx == horizon) {
      prin <- bal
    } else if (r_m > 0.0) {
      prin <- min(bal * (r_m / expm1(rem * log1p(r_m))), bal)
    } else {
      prin <- bal / rem
    }
    bal <- max(bal - prin, 0.0)
  }
  bals
}

loan_eir_from_bals <- function(spec, coupon_rate, bals) {
  r_m <- coupon_rate / 12.0
  n <- length(bals)
  nxt <- if (n > 1L) c(bals[-1L], 0.0) else 0.0
  cfs <- pmax(bals - nxt, 0.0) + bals * r_m
  net_outflow <- spec$drawn_principal * (1.0 - spec$origination_fee_rate) + spec$transaction_cost
  solve_irr(net_outflow, cfs)$effective_annual_rate
}

evaluate_raroc_analytic <- function(spec, coupon_override = NULL) {
  c_rate <- if (is.null(coupon_override)) spec$coupon_rate else coupon_override
  cap <- basel_irb_capital(spec)
  int_inc <- c_rate * spec$drawn_principal
  fee_inc <- spec$origination_fee_rate * spec$drawn_principal +
    spec$commitment_fee_rate * spec$undrawn_commitment
  cap_ret <- spec$capital_return_rate * cap$economic_capital
  fund_cost <- spec$funding_rate * spec$drawn_principal
  op_cost <- spec$operating_cost_rate * cap$ead + spec$fixed_operating_cost
  pre_tax <- int_inc + fee_inc + cap_ret - fund_cost - op_cost - cap$expected_loss
  post_tax <- (1.0 - spec$tax_rate) * pre_tax
  ec <- cap$economic_capital
  c(cap, list(
    raroc_pre_tax = pre_tax / ec,
    raroc_after_tax = post_tax / ec,
    eva = post_tax - spec$hurdle_rate * ec
  ))
}

solve_raroc_hurdle_analytic <- function(spec) {
  cap <- basel_irb_capital(spec)
  op_cost <- spec$operating_cost_rate * cap$ead + spec$fixed_operating_cost
  fee_inc <- spec$origination_fee_rate * spec$drawn_principal +
    spec$commitment_fee_rate * spec$undrawn_commitment
  req_spread <- spec$hurdle_rate / (1.0 - spec$tax_rate) - spec$capital_return_rate
  c_star <- spec$funding_rate + (
    op_cost + cap$expected_loss - fee_inc + req_spread * cap$economic_capital
  ) / spec$drawn_principal
  ev <- evaluate_raroc_analytic(spec, c_star)
  horizon <- max(1L, as.integer(round(spec$maturity_years * 12.0)))
  bals <- level_pay_beg_balances(spec$drawn_principal, c_star, horizon)
  eir <- loan_eir_from_bals(spec, c_star, bals)
  list(
    breakeven_coupon = c_star,
    credit_spread_over_ftp_bps = (c_star - spec$funding_rate) * 10000.0,
    achieved_raroc_after_tax = ev$raroc_after_tax,
    eva_residual = ev$eva,
    eir_at_hurdle = eir,
    iterations = 1L,
    ead = cap$ead,
    asset_correlation = cap$asset_correlation,
    maturity_adjustment = cap$maturity_adjustment,
    expected_loss = cap$expected_loss,
    economic_capital = cap$economic_capital,
    raroc_pre_tax = ev$raroc_pre_tax,
    raroc_after_tax = ev$raroc_after_tax,
    var_loss = NULL,
    es_loss = NULL,
    mc_std_error = NULL
  )
}

# ---------------------------------------------------------------------------
# Vectorized Monte Carlo Engines (Hull-White 1F Waterfall + Vasicek RAROC)
# ---------------------------------------------------------------------------

var_and_es_acerbi_tasche <- function(losses, alpha) {
  s <- sort(losses)
  n <- length(s)
  if (n == 1L) {
    return(list(var = s[1L], es = s[1L]))
  }
  h <- alpha * (n - 1L)
  fl_h <- floor(h)
  lo0 <- min(as.integer(fl_h), n - 1L)
  hi0 <- min(lo0 + 1L, n - 1L)
  g <- h - fl_h
  var_val <- (1.0 - g) * s[lo0 + 1L] + g * s[hi0 + 1L]

  alpha_n <- alpha * n
  m0 <- min(as.integer(floor(alpha_n)), n - 1L)
  bw <- (m0 + 1.0) - alpha_n
  tail_sum <- if ((m0 + 2L) <= n) sum(s[seq.int(m0 + 2L, n)]) else 0.0
  es_val <- (bw * s[m0 + 1L] + tail_sum) / (n * (1.0 - alpha))
  list(var = var_val, es = es_val)
}

run_mc_waterfall_vectorized <- function(deal, curve, num_paths, seed, prepay_shock_vol,
                                        kappa = 0.15, sigma = 0.012,
                                        corr_rc = -0.25, corr_rp = -0.35, corr_cp = 0.20) {
  term <- deal$term_months
  lag <- deal$lag_months
  horizon <- term + lag
  dt <- 1.0 / 12.0
  m <- length(deal$tranches)
  equity_idx <- find_equity_index(deal)
  num_rated <- if (!is.null(equity_idx)) equity_idx - 1L else m
  grouped_tests <- group_tests_by_tranche(deal)
  num_tests <- length(deal$coverage_tests)

  corr_mat <- matrix(
    c(1.0, corr_rc, corr_rp,
      corr_rc, 1.0, corr_cp,
      corr_rp, corr_cp, 1.0),
    nrow = 3L, ncol = 3L, byrow = TRUE
  )
  # R's chol() returns upper-triangular U; transpose to lower-triangular L (L %*% t(L) == Sigma)
  chol_l <- t(chol(corr_mat))

  set.seed(seed)
  half <- (num_paths + 1L) %/% 2L
  odd_idx <- seq.int(1L, 2L * half, by = 2L)
  even_idx <- seq.int(2L, 2L * half, by = 2L)

  z0_h <- matrix(stats::rnorm(half * horizon), nrow = half, ncol = horizon)
  z1_h <- matrix(stats::rnorm(half * horizon), nrow = half, ncol = horizon)
  z2_h <- matrix(stats::rnorm(half * horizon), nrow = half, ncol = horizon)

  z0 <- matrix(0.0, nrow = 2L * half, ncol = horizon)
  z0[odd_idx, ] <- z0_h
  z0[even_idx, ] <- -z0_h
  z0 <- z0[seq_len(num_paths), , drop = FALSE]

  z1 <- matrix(0.0, nrow = 2L * half, ncol = horizon)
  z1[odd_idx, ] <- z1_h
  z1[even_idx, ] <- -z1_h
  z1 <- z1[seq_len(num_paths), , drop = FALSE]

  z2 <- matrix(0.0, nrow = 2L * half, ncol = horizon)
  z2[odd_idx, ] <- z2_h
  z2[even_idx, ] <- -z2_h
  z2 <- z2[seq_len(num_paths), , drop = FALSE]
  rm(z0_h, z1_h, z2_h)

  eps_r <- chol_l[1L, 1L] * z0
  eps_p <- chol_l[3L, 1L] * z0 + chol_l[3L, 2L] * z1 + chol_l[3L, 3L] * z2
  rm(z0, z1, z2)

  # Exact Hull-White 1F G1++ simulation
  fwds <- curve_forward_grid(curve, dt, horizon)
  t_grid <- seq_len(horizon) * dt
  hw_shifts <- fwds + (sigma * sigma / (2.0 * kappa * kappa)) * (1.0 - exp(-kappa * t_grid)) ^ 2
  exp_k <- exp(-kappa * dt)
  vol_step <- sigma * sqrt(abs(expm1(-2.0 * kappa * dt)) / (2.0 * kappa))

  short_rates <- matrix(0.0, nrow = num_paths, ncol = horizon)
  x_state <- numeric(num_paths)
  for (t_idx in seq_len(horizon)) {
    x_state <- x_state * exp_k + vol_step * eps_r[, t_idx]
    short_rates[, t_idx] <- x_state + hw_shifts[t_idx]
  }
  rm(eps_r, x_state)

  if (prepay_shock_vol > 0.0) {
    prepay_drift <- -0.5 * prepay_shock_vol * prepay_shock_vol
    prepay_shocks <- prepay_shock_vol * eps_p + prepay_drift
  } else {
    prepay_shocks <- matrix(0.0, nrow = num_paths, ncol = horizon)
  }
  rm(eps_p)

  ages <- deal$seasoning_months + seq_len(term)
  mdr_sched <- cpr_to_smm(sda_cdr(ages, deal$default_param))
  base_cpr_sched <- psa_cpr(ages, deal$psa_mult, deal$psa_ramp, deal$psa_peak)

  bal <- rep(deal$initial_balance, num_paths)
  cum_dep <- numeric(num_paths)
  active <- rep(TRUE, num_paths)
  cum_r <- numeric(num_paths)
  q_cols <- horizon + lag + 2L
  sched_rec <- matrix(0.0, nrow = num_paths, ncol = q_cols)
  prev_pipe_rec <- numeric(num_paths)

  init_bal <- vapply(deal$tranches, function(tr) tr$initial_balance, numeric(1L))
  cur_bal <- matrix(init_bal, nrow = m, ncol = num_paths)
  cum_prin <- matrix(0.0, nrow = m, ncol = num_paths)
  cur_pik <- matrix(0.0, nrow = m, ncol = num_paths)
  has_res <- !is.null(deal$reserve_initial)
  reserve_bal <- rep(if (has_res) deal$reserve_initial else 0.0, num_paths)

  pv_acc <- matrix(0.0, nrow = m, ncol = num_paths)
  wal_num <- matrix(0.0, nrow = m, ncol = num_paths)
  wal_den <- matrix(0.0, nrow = m, ncol = num_paths)
  mean_disc_cf <- matrix(0.0, nrow = m, ncol = horizon)
  breach_ever <- matrix(FALSE, nrow = num_tests, ncol = num_paths)

  inv_init <- 1.0 / deal$initial_balance
  serv_m <- deal$servicing_fee_rate / 12.0
  trust_m <- deal$trustee_fee_rate / 12.0
  cleanup <- deal$cleanup_call_factor

  for (p_idx in seq_len(horizon)) {
    if (!any(active)) break
    period <- p_idx
    idx_r <- short_rates[, p_idx]
    cum_r <- cum_r + idx_r * dt
    df_t <- exp(-cum_r)
    beg <- bal

    if (!is.null(cleanup) && period > 1L) {
      triggered <- active & (beg > 0.0) & ((beg * inv_init) <= cleanup)
    } else {
      triggered <- rep(FALSE, num_paths)
    }
    normal <- active & (!triggered)

    wac <- pmax(idx_r + deal$pool_rate_or_spread, deal$pool_floor)
    if (!is.null(deal$pool_cap)) {
      wac <- pmin(wac, deal$pool_cap)
    }
    wac_m <- pmax(wac, 0.0) / 12.0

    gross_int <- numeric(num_paths)
    serv_fee <- numeric(num_paths)
    trust_fee <- numeric(num_paths)
    sched_p <- numeric(num_paths)
    prep_p <- numeric(num_paths)
    rec_in <- numeric(num_paths)
    end_b <- numeric(num_paths)
    pipe_rec <- numeric(num_paths)

    if (period <= term) {
      idx_n <- which(normal & (beg > 0.0))
      if (length(idx_n) > 0L) {
        bn <- beg[idx_n]
        mdr <- mdr_sched[p_idx]
        cpr <- pmin(pmax(base_cpr_sched[p_idx] * exp(prepay_shocks[idx_n, p_idx]), 0.0), 1.0 - 1e-12)
        smm <- cpr_to_smm(cpr)
        d_amt <- bn * mdr
        surv <- pmax(bn - d_amt, 0.0)
        settle_col <- period + lag
        sched_rec[idx_n, settle_col] <- sched_rec[idx_n, settle_col] + d_amt * (1.0 - deal$lgd)
        wm <- wac_m[idx_n]
        gross_int[idx_n] <- surv * wm
        serv_fee[idx_n] <- bn * serv_m
        trust_fee[idx_n] <- bn * trust_m
        rem_n <- term - period + 1L
        if (period == term) {
          sp <- surv
          pp <- numeric(length(idx_n))
          eb <- numeric(length(idx_n))
        } else {
          sp <- surv / rem_n
          pos_w <- wm > 0.0
          if (any(pos_w)) {
            sp[pos_w] <- pmin(
              surv[pos_w] * (wm[pos_w] / expm1(rem_n * log1p(wm[pos_w]))),
              surv[pos_w]
            )
          }
          pp <- pmax(surv - sp, 0.0) * smm
          cum_dep[idx_n] <- cum_dep[idx_n] + d_amt + sp + pp
          eb <- pmax(deal$initial_balance - cum_dep[idx_n], 0.0)
        }
        sched_p[idx_n] <- sp
        prep_p[idx_n] <- pp
        end_b[idx_n] <- eb
      }
    }

    idx_norm <- which(normal)
    if (length(idx_norm) > 0L) {
      rec_in[idx_norm] <- sched_rec[idx_norm, period]
      if (lag > 0L) {
        q_lo <- period + 1L
        q_hi <- min(period + lag, q_cols)
        if (q_lo <= q_hi) {
          pipe_rec[idx_norm] <- rowSums(sched_rec[idx_norm, seq.int(q_lo, q_hi), drop = FALSE])
        }
      }
    }

    idx_trig <- which(triggered)
    if (length(idx_trig) > 0L) {
      bt <- beg[idx_trig]
      gross_int[idx_trig] <- bt * wac_m[idx_trig]
      serv_fee[idx_trig] <- bt * serv_m
      trust_fee[idx_trig] <- bt * trust_m
      sched_p[idx_trig] <- bt * deal$call_price_factor
      rec_in[idx_trig] <- prev_pipe_rec[idx_trig]
      end_b[idx_trig] <- 0.0
      pipe_rec[idx_trig] <- 0.0
    }

    tot_prin <- sched_p + prep_p + rec_in
    act_f <- as.numeric(active)

    m_coupons <- matrix(0.0, nrow = m, ncol = num_paths)
    for (j in seq_len(m)) {
      tr <- deal$tranches[[j]]
      if (tr$coupon_type != "equity") {
        cr <- pmax(idx_r + tr$rate_or_spread, tr$floor)
        if (!is.null(tr$cap)) cr <- pmin(cr, tr$cap)
        m_coupons[j, ] <- pmax(cr, 0.0) / 12.0
      }
    }

    beg_bal_t <- cur_bal
    beg_pik_t <- cur_pik
    int_paid <- matrix(0.0, nrow = m, ncol = num_paths)
    pik_paid <- matrix(0.0, nrow = m, ncol = num_paths)
    unpaid_sen <- matrix(0.0, nrow = m, ncol = num_paths)
    reg_prin <- matrix(0.0, nrow = m, ncol = num_paths)
    div_prin <- matrix(0.0, nrow = m, ncol = num_paths)
    turbo_prin <- matrix(0.0, nrow = m, ncol = num_paths)

    i_rem <- gross_int * act_f
    is_last <- triggered | (p_idx == horizon)
    if (has_res) {
      res_target <- pmax(deal$reserve_target, deal$reserve_factor * end_b)
      res_target[is_last | (end_b <= 1e-12)] <- 0.0
      rel_mask <- active & (reserve_bal > res_target)
      if (any(rel_mask)) {
        rel <- reserve_bal[rel_mask] - res_target[rel_mask]
        reserve_bal[rel_mask] <- reserve_bal[rel_mask] - rel
        i_rem[rel_mask] <- i_rem[rel_mask] + rel
      }
    } else {
      res_target <- numeric(num_paths)
    }

    tot_fees <- trust_fee + serv_fee
    if (has_res) {
      fm <- active & (i_rem < tot_fees) & (reserve_bal > 0.0)
      if (any(fm)) {
        f_draw <- pmin(tot_fees[fm] - i_rem[fm], reserve_bal[fm])
        reserve_bal[fm] <- reserve_bal[fm] - f_draw
        i_rem[fm] <- i_rem[fm] + f_draw
      }
    }
    admin_p <- pmin(pmax(i_rem, 0.0), trust_fee)
    i_rem <- i_rem - admin_p
    serv_p <- pmin(pmax(i_rem, 0.0), serv_fee)
    i_rem <- i_rem - serv_p
    unpaid_fee <- pmax(tot_fees - (admin_p + serv_p), 0.0) * act_f

    any_breached <- rep(FALSE, num_paths)
    if (num_rated > 0L) {
      for (j in seq_len(num_rated)) {
        tr <- deal$tranches[[j]]
        due <- (beg_bal_t[j, ] + beg_pik_t[j, ]) * m_coupons[j, ]
        if (!tr$deferrable && has_res) {
          dm <- active & (i_rem < due) & (reserve_bal > 0.0)
          if (any(dm)) {
            d_r <- pmin(due[dm] - i_rem[dm], reserve_bal[dm])
            reserve_bal[dm] <- reserve_bal[dm] - d_r
            i_rem[dm] <- i_rem[dm] + d_r
          }
        }
        paid <- pmin(pmax(i_rem, 0.0), due) * act_f
        i_rem <- i_rem - paid
        int_paid[j, ] <- int_paid[j, ] + paid
        shortfall <- pmax(due - paid, 0.0) * act_f
        if (tr$deferrable) {
          cur_pik[j, ] <- cur_pik[j, ] + shortfall
          cm_mask <- active & (beg_pik_t[j, ] > 0.0) & (i_rem > 0.0)
          if (any(cm_mask)) {
            cp <- pmin(i_rem[cm_mask], beg_pik_t[j, cm_mask], cur_pik[j, cm_mask])
            i_rem[cm_mask] <- i_rem[cm_mask] - cp
            cur_pik[j, cm_mask] <- cur_pik[j, cm_mask] - cp
            pik_paid[j, cm_mask] <- pik_paid[j, cm_mask] + cp
          }
        } else {
          unpaid_sen[j, ] <- unpaid_sen[j, ] + shortfall
        }

        t_list <- grouped_tests[[j]]
        if (length(t_list) > 0L) {
          for (item in t_list) {
            test_idx <- item$idx
            test <- item$test
            if (test$test_type == "oc") {
              num <- end_b + tot_prin + test$haircut * pipe_rec
              den <- colSums(cur_bal[seq_len(j), , drop = FALSE] +
                               cur_pik[seq_len(j), , drop = FALSE])
              br <- active & (den > 1e-15) & (num < test$trigger_ratio * den)
              if (any(br)) {
                breach_ever[test_idx, br] <- TRUE
                any_breached[br] <- TRUE
                bidx <- which(br)
                req <- pmax(0.0, den[bidx] - num[bidx] / test$trigger_ratio)
                rem <- pmin(pmax(i_rem[bidx], 0.0), req, den[bidx])
                budget <- rem
                for (u in seq_len(j)) {
                  dp <- pmin(rem, cur_pik[u, bidx])
                  cur_pik[u, bidx] <- cur_pik[u, bidx] - dp
                  pik_paid[u, bidx] <- pik_paid[u, bidx] + dp
                  rem <- rem - dp
                  dn <- pmin(rem, cur_bal[u, bidx])
                  cum_prin[u, bidx] <- cum_prin[u, bidx] + dn
                  cur_bal[u, bidx] <- pmax(init_bal[u] - cum_prin[u, bidx], 0.0)
                  div_prin[u, bidx] <- div_prin[u, bidx] + dn
                  rem <- rem - dn
                }
                i_rem[bidx] <- i_rem[bidx] - (budget - rem)
              }
            } else {
              num <- pmax(gross_int - serv_fee - trust_fee, 0.0)
              den <- colSums(
                (cur_bal[seq_len(j), , drop = FALSE] + cur_pik[seq_len(j), , drop = FALSE]) *
                  m_coupons[seq_len(j), , drop = FALSE]
              )
              br <- active & (den > 1e-15) & (num < test$trigger_ratio * den)
              if (any(br)) {
                breach_ever[test_idx, br] <- TRUE
                any_breached[br] <- TRUE
                bidx <- which(br)
                delta_i <- pmax(0.0, den[bidx] - num[bidx] / test$trigger_ratio)
                req <- numeric(length(bidx))
                for (u in seq_len(j)) {
                  cu <- m_coupons[u, bidx]
                  carry <- cur_bal[u, bidx] + cur_pik[u, bidx]
                  ok <- (cu > 0.0) & (carry > 0.0) & (delta_i > 0.0)
                  if (any(ok)) {
                    xu <- pmin(carry[ok], delta_i[ok] / cu[ok])
                    req[ok] <- req[ok] + xu
                    delta_i[ok] <- pmax(0.0, delta_i[ok] - cu[ok] * xu)
                  }
                }
                rem <- pmin(pmax(i_rem[bidx], 0.0), req)
                budget <- rem
                for (u in seq_len(j)) {
                  dp <- pmin(rem, cur_pik[u, bidx])
                  cur_pik[u, bidx] <- cur_pik[u, bidx] - dp
                  pik_paid[u, bidx] <- pik_paid[u, bidx] + dp
                  rem <- rem - dp
                  dn <- pmin(rem, cur_bal[u, bidx])
                  cum_prin[u, bidx] <- cum_prin[u, bidx] + dn
                  cur_bal[u, bidx] <- pmax(init_bal[u] - cum_prin[u, bidx], 0.0)
                  div_prin[u, bidx] <- div_prin[u, bidx] + dn
                  rem <- rem - dn
                }
                i_rem[bidx] <- i_rem[bidx] - (budget - rem)
              }
            }
          }
        }
      }
    }

    if (has_res) {
      dep_m <- active & (reserve_bal < res_target) & (i_rem > 0.0)
      if (any(dep_m)) {
        dep <- pmin(i_rem[dep_m], res_target[dep_m] - reserve_bal[dep_m])
        reserve_bal[dep_m] <- reserve_bal[dep_m] + dep
        i_rem[dep_m] <- i_rem[dep_m] - dep
      }
    }

    if (deal$turbo_enabled && period >= deal$turbo_start_month) {
      t_on <- if (deal$turbo_on_breach_only) {
        active & (i_rem > 0.0) & any_breached
      } else {
        active & (i_rem > 0.0)
      }
      if (any(t_on)) {
        tidx_on <- which(t_on)
        t_budget <- deal$turbo_share * i_rem[tidx_on]
        t_rem <- t_budget
        for (tidx in deal$turbo_targets) {
          if (tidx > num_rated) next
          dp <- pmin(t_rem, cur_pik[tidx, tidx_on])
          cur_pik[tidx, tidx_on] <- cur_pik[tidx, tidx_on] - dp
          pik_paid[tidx, tidx_on] <- pik_paid[tidx, tidx_on] + dp
          t_rem <- t_rem - dp
          dn <- pmin(t_rem, cur_bal[tidx, tidx_on])
          cum_prin[tidx, tidx_on] <- cum_prin[tidx, tidx_on] + dn
          cur_bal[tidx, tidx_on] <- pmax(init_bal[tidx] - cum_prin[tidx, tidx_on], 0.0)
          turbo_prin[tidx, tidx_on] <- turbo_prin[tidx, tidx_on] + dn
          t_rem <- t_rem - dn
        }
        i_rem[tidx_on] <- i_rem[tidx_on] - (t_budget - t_rem)
      }
    }

    if (!is.null(equity_idx)) {
      int_paid[equity_idx, ] <- int_paid[equity_idx, ] + pmax(i_rem, 0.0) * act_f
    }

    p_rem <- tot_prin * act_f
    c_fee <- pmin(pmax(p_rem, 0.0), unpaid_fee)
    p_rem <- p_rem - c_fee
    if (num_rated > 0L) {
      for (j in seq_len(num_rated)) {
        c_int <- pmin(pmax(p_rem, 0.0), unpaid_sen[j, ])
        p_rem <- p_rem - c_int
        int_paid[j, ] <- int_paid[j, ] + c_int
      }
      for (j in seq_len(num_rated)) {
        dp <- pmin(pmax(p_rem, 0.0), cur_pik[j, ])
        cur_pik[j, ] <- cur_pik[j, ] - dp
        pik_paid[j, ] <- pik_paid[j, ] + dp
        p_rem <- p_rem - dp
        dn <- pmin(pmax(p_rem, 0.0), cur_bal[j, ])
        cum_prin[j, ] <- cum_prin[j, ] + dn
        cur_bal[j, ] <- pmax(init_bal[j] - cum_prin[j, ], 0.0)
        reg_prin[j, ] <- reg_prin[j, ] + dn
        p_rem <- p_rem - dn
      }
    }
    if (!is.null(equity_idx)) {
      pt <- pmax(p_rem, 0.0)
      reg_prin[equity_idx, ] <- reg_prin[equity_idx, ] + pt
      cum_prin[equity_idx, ] <- cum_prin[equity_idx, ] + pt
      cur_bal[equity_idx, ] <- pmax(init_bal[equity_idx] - cum_prin[equity_idx, ], 0.0)
    }

    t_yr <- period / 12.0
    for (j in seq_len(m)) {
      prin_j <- reg_prin[j, ] + div_prin[j, ] + turbo_prin[j, ]
      cf_j <- int_paid[j, ] + pik_paid[j, ] + prin_j
      dcf_j <- cf_j * df_t
      pv_acc[j, ] <- pv_acc[j, ] + dcf_j
      mean_disc_cf[j, p_idx] <- mean(dcf_j)
      wal_num[j, ] <- wal_num[j, ] + t_yr * prin_j
      wal_den[j, ] <- wal_den[j, ] + prin_j
    }

    bal <- end_b
    bal[!active] <- 0.0
    prev_pipe_rec <- pipe_rec
    prev_pipe_rec[!active] <- 0.0
    active <- active & (!triggered)
  }

  t_yr_vec <- seq_len(horizon) / 12.0
  inv_sqrt_n <- 1.0 / sqrt(num_paths)
  tranches_out <- vector("list", m)
  for (j in seq_len(m)) {
    tr <- deal$tranches[[j]]
    pvs <- pv_acc[j, ]
    wals <- numeric(num_paths)
    wd_pos <- wal_den[j, ] > 0.0
    if (any(wd_pos)) {
      wals[wd_pos] <- wal_num[j, wd_pos] / wal_den[j, wd_pos]
    }
    losses <- cur_bal[j, ]
    ve <- var_and_es_acerbi_tasche(losses, 0.999)
    target_price <- tr$issue_price * tr$initial_balance
    oas_res <- solve_spread_over_dcf(mean_disc_cf[j, ], target_price)
    oas_disc <- mean_disc_cf[j, ] * exp(-oas_res$spread * t_yr_vec)
    oas_disc_sum <- sum(oas_disc)
    oas_spread_dur <- if (oas_disc_sum > 0.0) {
      sum(t_yr_vec * oas_disc) / oas_disc_sum
    } else {
      0.0
    }
    pv_sd <- if (num_paths > 1L) stats::sd(pvs) else 0.0
    wal_sd <- if (num_paths > 1L) stats::sd(wals) else 0.0
    qs <- stats::quantile(pvs, probs = c(0.05, 0.50, 0.95), type = 7L, names = FALSE)

    tranches_out[[j]] <- list(
      name = tr$name,
      pv_mean = mean(pvs),
      pv_std_dev = pv_sd,
      pv_std_error = pv_sd * inv_sqrt_n,
      pv_p05 = qs[1L],
      pv_p50 = qs[2L],
      pv_p95 = qs[3L],
      wal_mean_years = mean(wals),
      wal_std_error = wal_sd * inv_sqrt_n,
      loss_mean = mean(losses),
      loss_var_999 = ve$var,
      loss_es_999 = ve$es,
      loss_probability = mean(losses > 1e-8),
      oas_bps = oas_res$spread * 10000.0,
      oas_price_residual = oas_res$residual,
      oas_spread_duration_years = oas_spread_dur
    )
  }

  breach_probs <- if (num_tests > 0L) {
    as_json_array(vapply(seq_len(num_tests), function(k) mean(breach_ever[k, ]), numeric(1L)))
  } else {
    as_json_array(list())
  }

  list(
    num_paths = as.integer(num_paths),
    seed = as.integer(seed),
    trigger_breach_probabilities = breach_probs,
    tranches = tranches_out
  )
}

solve_raroc_hurdle_mc_vectorized <- function(spec, r0, num_paths, seed,
                                             kappa = 0.20, sigma = 0.012,
                                             corr_rc = -0.20, phi_c = 0.80) {
  horizon <- max(1L, as.integer(round(spec$maturity_years * 12.0)))
  dt <- 1.0 / 12.0
  rho <- basel_asset_correlation_corp(spec$pd)
  ma <- basel_maturity_adjustment_corp(spec$pd, spec$maturity_years)
  p0_m <- cpr_to_smm(spec$pd)
  z0 <- stats::qnorm(p0_m)
  inv_s1mr <- 1.0 / sqrt(1.0 - rho)
  a_vas <- z0 * inv_s1mr
  b_vas <- sqrt(rho) * inv_s1mr
  fj_k <- (z0 - stats::qnorm(p0_m * spec$lgd)) * inv_s1mr
  ftp_spread <- spec$funding_rate - r0

  exp_k <- exp(-kappa * dt)
  vol_step <- sigma * sqrt(abs(expm1(-2.0 * kappa * dt)) / (2.0 * kappa))
  sqrt_1m_c2 <- sqrt(max(0.0, 1.0 - corr_rc * corr_rc))
  sqrt_1m_p2 <- sqrt(1.0 - phi_c * phi_c)

  set.seed(seed)
  half <- (num_paths + 1L) %/% 2L
  odd_idx <- seq.int(1L, 2L * half, by = 2L)
  even_idx <- seq.int(2L, 2L * half, by = 2L)

  y0_h <- stats::rnorm(half)
  z0_h <- matrix(stats::rnorm(half * horizon), nrow = half, ncol = horizon)
  z1_h <- matrix(stats::rnorm(half * horizon), nrow = half, ncol = horizon)

  y <- numeric(2L * half)
  y[odd_idx] <- y0_h
  y[even_idx] <- -y0_h
  y <- y[seq_len(num_paths)]

  z0_all <- matrix(0.0, nrow = 2L * half, ncol = horizon)
  z0_all[odd_idx, ] <- z0_h
  z0_all[even_idx, ] <- -z0_h
  z0_all <- z0_all[seq_len(num_paths), , drop = FALSE]

  z1_all <- matrix(0.0, nrow = 2L * half, ncol = horizon)
  z1_all[odd_idx, ] <- z1_h
  z1_all[even_idx, ] <- -z1_h
  z1_all <- z1_all[seq_len(num_paths), , drop = FALSE]
  rm(y0_h, z0_h, z1_h)

  eps_c <- corr_rc * z0_all + sqrt_1m_c2 * z1_all
  rm(z1_all)

  r_state <- rep(r0, num_paths)
  cum_r <- numeric(num_paths)
  surv <- rep(1.0, num_paths)
  path_af <- numeric(num_paths)

  disc_loss_weights <- matrix(0.0, nrow = num_paths, ncol = horizon)
  mean_w_cf <- numeric(horizon)
  mean_w_rf <- numeric(horizon)

  for (m_idx in seq_len(horizon)) {
    r_state <- r_state * exp_k + r0 * (1.0 - exp_k) + vol_step * z0_all[, m_idx]
    cum_r <- cum_r + r_state * dt
    df_t <- exp(-cum_r)
    path_af <- path_af + df_t * dt

    y <- phi_c * y + sqrt_1m_p2 * eps_c[, m_idx]
    arg <- a_vas - b_vas * y
    mdr <- pmin(pmax(stats::pnorm(arg), 0.0), 1.0 - 1e-12)
    lgd_t <- numeric(num_paths)
    mid_m <- (mdr > 1e-15) & (mdr < 1.0 - 1e-15)
    hi_m <- mdr >= 1.0 - 1e-15
    if (any(mid_m)) {
      lgd_t[mid_m] <- pmin(pmax(stats::pnorm(arg[mid_m] - fj_k) / mdr[mid_m], 0.0), 1.0)
    }
    if (any(hi_m)) {
      lgd_t[hi_m] <- 1.0
    }
    dq <- surv * mdr
    surv <- surv * (1.0 - mdr)
    w_cf <- df_t * surv * dt
    disc_loss_weights[, m_idx] <- df_t * dq * lgd_t
    mean_w_cf[m_idx] <- mean(w_cf)
    mean_w_rf[m_idx] <- mean(w_cf * (r_state + ftp_spread))
  }
  rm(z0_all, eps_c)

  af <- mean(path_af)
  undrawn_ead <- spec$ccf * spec$undrawn_commitment
  sum_wcf <- sum(mean_w_cf)
  inv_sqrt_n <- 1.0 / sqrt(num_paths)

  eval_coupon <- function(c_rate) {
    bals <- level_pay_beg_balances(spec$drawn_principal, c_rate, horizon)
    eads <- bals + undrawn_ead
    pv_losses <- as.numeric(disc_loss_weights %*% eads)
    mean_loss <- mean(pv_losses)
    se_ann <- if (num_paths > 1L) stats::sd(pv_losses) * inv_sqrt_n / af else 0.0
    ve <- var_and_es_acerbi_tasche(pv_losses, 0.999)
    ec <- max(ve$var - mean_loss, 0.0)
    pv_bal <- sum(mean_w_cf * bals)
    pv_ead <- sum(mean_w_cf * eads)
    pv_rf <- sum(mean_w_rf * bals)
    int_inc <- c_rate * pv_bal / af
    fee_inc <- (spec$origination_fee_rate * pv_bal +
                  spec$commitment_fee_rate * spec$undrawn_commitment * sum_wcf) / af
    fund_cost <- pv_rf / af
    op_cost <- (spec$operating_cost_rate * pv_ead + spec$fixed_operating_cost * sum_wcf) / af
    el <- mean_loss / af
    cap_ret <- spec$capital_return_rate * ec
    pre_tax <- int_inc + fee_inc + cap_ret - fund_cost - op_cost - el
    post_tax <- (1.0 - spec$tax_rate) * pre_tax
    list(
      eva = post_tax - spec$hurdle_rate * ec,
      raroc_pre_tax = pre_tax / ec,
      raroc_after_tax = post_tax / ec,
      expected_loss = el,
      economic_capital = ec,
      var_loss = ve$var,
      es_loss = ve$es,
      mc_std_error = se_ann,
      bals = bals
    )
  }

  lo <- 0.0
  hi <- max(max(spec$funding_rate, 0.02) + 0.15, 0.20)
  while (eval_coupon(hi)$eva < 0.0 && hi < 5.0) {
    hi <- hi * 2.0
  }
  root_res <- stats::uniroot(
    function(c_rate) eval_coupon(c_rate)$eva,
    lower = lo,
    upper = hi,
    tol = 1e-12,
    maxiter = 1000L
  )
  c_star <- root_res$root
  res <- eval_coupon(c_star)
  eir <- loan_eir_from_bals(spec, c_star, res$bals)

  list(
    breakeven_coupon = c_star,
    credit_spread_over_ftp_bps = (c_star - spec$funding_rate) * 10000.0,
    achieved_raroc_after_tax = res$raroc_after_tax,
    eva_residual = res$eva,
    eir_at_hurdle = eir,
    iterations = as.integer(root_res$iter),
    ead = spec$ead,
    asset_correlation = rho,
    maturity_adjustment = ma,
    expected_loss = res$expected_loss,
    economic_capital = res$economic_capital,
    raroc_pre_tax = res$raroc_pre_tax,
    raroc_after_tax = res$raroc_after_tax,
    var_loss = res$var_loss,
    es_loss = res$es_loss,
    mc_std_error = res$mc_std_error
  )
}

# ---------------------------------------------------------------------------
# Entrypoints Matching loanprice-cli & benchmarks/bench_python.py
# ---------------------------------------------------------------------------

run_parity_suite <- function(csv_path, mc_paths, seed) {
  t0 <- proc.time()[["elapsed"]]
  # Read parity.csv via data.table::fread as required
  parity_cal <- calibrate_securitization_csv(csv_path)

  curve <- bootstrap_par_curve(CANONICAL_UST_QUOTES)
  max_par_err <- max_par_repricing_error(curve, CANONICAL_UST_QUOTES)
  index_rate <- 0.045
  deal <- canonical_clo_500m_deal()
  wf <- run_deterministic_waterfall(deal, index_rate, NULL)
  tranches <- analyze_all_tranches(deal, wf, curve, index_rate, c(24L, 36L, 48L, 60L))

  snap_targets <- unique(c(1L, 12L, 30L, 60L, 120L, wf$periods_executed))
  snapshots <- list()
  for (sp in snap_targets) {
    if (sp >= 1L && sp <= wf$periods_executed) {
      cp <- wf$periods[[sp]]
      snapshots[[length(snapshots) + 1L]] <- list(
        period = as.integer(cp$period),
        beginning_balance = cp$beginning_balance,
        smm = cp$smm,
        mdr = cp$mdr,
        default_amount = cp$default_amount,
        gross_interest = cp$gross_interest,
        scheduled_principal = cp$scheduled_principal,
        prepayment_principal = cp$prepayment_principal,
        recovery_inflow = cp$recovery_inflow,
        realized_loss = cp$realized_loss,
        ending_balance = cp$ending_balance
      )
    }
  }

  stress <- oc_ic_stress_deal()
  stress_wf <- run_deterministic_waterfall(stress, 0.0, NULL)
  oc_p1 <- stress_wf$oc_p1
  if (is.null(oc_p1)) {
    stop("Internal error: OC period-1 snapshot missing on stress deal")
  }
  prem_price <- 80000000.0 * 1.04
  nat_s_irr <- solve_irr(prem_price, stress_wf$tranche_cf[[1L]])
  worst_m <- stress_wf$periods_executed
  worst_bey <- nat_s_irr$bond_equivalent_yield
  for (cm in c(12L, 24L, 36L)) {
    cwf <- run_deterministic_waterfall(stress, 0.0, cm)
    cbey <- solve_irr(prem_price, cwf$tranche_cf[[1L]])$bond_equivalent_yield
    if (cbey < worst_bey) {
      worst_m <- cm
      worst_bey <- cbey
    }
  }

  loan <- canonical_loan_spec(0.047, 0.045)
  cap <- basel_irb_capital(loan)
  raroc_init <- evaluate_raroc_analytic(loan)
  raroc_hurdle <- solve_raroc_hurdle_analytic(loan)

  mc_wf <- run_mc_waterfall_vectorized(deal, curve, mc_paths, seed, prepay_shock_vol = 0.10)
  raroc_mc <- solve_raroc_hurdle_mc_vectorized(loan, 0.045, mc_paths, seed)
  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  curve_points <- lapply(seq_along(curve$times), function(i) {
    list(
      maturity_years = curve$times[i],
      zero_rate = curve$zero_rates[i],
      discount_factor = curve$discount_factors[i]
    )
  })

  first_breach_out <- as_json_array(lapply(wf$first_breach_period, function(x) {
    if (is.null(x)) NULL else as.integer(x)
  }))
  breach_counts_out <- as_json_array(as.list(as.integer(wf$breach_counts)))

  metrics <- list(
    command = "parity",
    input_path = normalizePath(csv_path, mustWork = FALSE),
    input_schema = "securitization_z1",
    mc_paths = as.integer(mc_paths),
    seed = as.integer(seed),
    index_rate = index_rate,
    elapsed_ms = elapsed_ms,
    curve_bootstrap_parity = list(
      max_par_repricing_error = max_par_err,
      points = curve_points
    ),
    collateral_summary = list(
      initial_balance = deal$initial_balance,
      total_interest = wf$total_interest,
      total_scheduled_principal = wf$total_scheduled_principal,
      total_prepayments = wf$total_prepayments,
      total_defaults = wf$total_defaults,
      total_recoveries = wf$total_recoveries,
      total_realized_losses = wf$total_realized_losses,
      balance_conservation_error = wf$balance_conservation_error,
      period_snapshots = snapshots
    ),
    waterfall_summary = list(
      periods_executed = as.integer(wf$periods_executed),
      call_executed_month = if (is.null(wf$call_executed_month)) NULL else as.integer(wf$call_executed_month),
      max_period_imbalance = wf$max_period_imbalance,
      total_sources_minus_uses = wf$total_sources_minus_uses,
      first_breach_period = first_breach_out,
      breach_counts = breach_counts_out
    ),
    tranches = tranches,
    oc_ic_stress_parity = list(
      oc_first_breach_period = if (is.null(stress_wf$first_breach_period[[1L]])) NULL else as.integer(stress_wf$first_breach_period[[1L]]),
      ic_first_breach_period = if (is.null(stress_wf$first_breach_period[[2L]])) NULL else as.integer(stress_wf$first_breach_period[[2L]]),
      oc_breach_count = as.integer(stress_wf$breach_counts[1L]),
      ic_breach_count = as.integer(stress_wf$breach_counts[2L]),
      oc_p1_numerator = oc_p1$numerator,
      oc_p1_denominator = oc_p1$denominator,
      oc_p1_ratio = oc_p1$ratio,
      oc_p1_cure_required = oc_p1$cure_required,
      oc_p1_diverted_interest = oc_p1$diverted_interest,
      oc_p1_post_cure_ratio = oc_p1$post_cure_ratio,
      stress_max_period_imbalance = stress_wf$max_period_imbalance,
      premium_senior_ytw_bey = worst_bey,
      premium_senior_ytw_worst_month = as.integer(worst_m)
    ),
    raroc_analytic_parity = c(cap, list(
      initial_coupon_raroc_pre_tax = raroc_init$raroc_pre_tax,
      initial_coupon_raroc_after_tax = raroc_init$raroc_after_tax,
      initial_coupon_eva = raroc_init$eva,
      hurdle = raroc_hurdle
    )),
    raroc_mc_parity = raroc_mc,
    monte_carlo_waterfall_parity = mc_wf
  )

  list(metrics = metrics, elapsed_ms = elapsed_ms, parity_cal = parity_cal)
}

run_estimation_pipeline <- function(csv_path, num_paths, seed) {
  cal <- calibrate_securitization_csv(csv_path)
  curve <- bootstrap_par_curve(CANONICAL_UST_QUOTES)
  short_rate <- curve_zero_rate(curve, 0.25)
  funding_3y <- curve_zero_rate(curve, 3.0)
  cap_ret_1y <- curve_zero_rate(curve, 1.0)

  deal <- canonical_clo_500m_deal()
  wf <- run_deterministic_waterfall(deal, short_rate, NULL)
  det_tranches <- analyze_all_tranches(deal, wf, curve, short_rate, NULL)
  mc_wf <- run_mc_waterfall_vectorized(
    deal, curve, num_paths, seed, cal$calibrated_prepay_shock_vol
  )

  loan <- canonical_loan_spec(funding_3y, cap_ret_1y)
  raroc_a <- solve_raroc_hurdle_analytic(loan)
  raroc_mc <- solve_raroc_hurdle_mc_vectorized(loan, short_rate, num_paths, seed)

  list(
    empirical_securitization = cal,
    deterministic_waterfall = list(
      periods_executed = as.integer(wf$periods_executed),
      call_executed_month = if (is.null(wf$call_executed_month)) NULL else as.integer(wf$call_executed_month),
      max_period_imbalance = wf$max_period_imbalance,
      collateral_balance_conservation_error = wf$balance_conservation_error,
      tranches = det_tranches
    ),
    monte_carlo_waterfall = mc_wf,
    raroc_analytic = raroc_a,
    raroc_monte_carlo = raroc_mc
  )
}

run_bench_suite <- function(csv_path, num_paths, runs, seed) {
  t_cold <- proc.time()[["elapsed"]]
  cold_est <- run_estimation_pipeline(csv_path, num_paths, seed)
  cold_ms <- (proc.time()[["elapsed"]] - t_cold) * 1000.0

  warm_ms <- numeric(runs)
  last_est <- cold_est
  for (r in seq_len(runs)) {
    t_r <- proc.time()[["elapsed"]]
    last_est <- run_estimation_pipeline(csv_path, num_paths, seed)
    warm_ms[r] <- (proc.time()[["elapsed"]] - t_r) * 1000.0
  }

  median_ms <- stats::median(warm_ms)
  list(
    command = "bench",
    input_path = normalizePath(csv_path, mustWork = FALSE),
    input_schema = "securitization_z1",
    runs = as.integer(runs),
    num_paths = as.integer(num_paths),
    seed = as.integer(seed),
    cold_ms = cold_ms,
    warm_runs_ms = as_json_array(as.list(warm_ms)),
    median_ms = median_ms,
    min_ms = min(warm_ms),
    max_ms = max(warm_ms),
    mean_ms = mean(warm_ms),
    paths_per_sec = if (median_ms > 0.0) num_paths / (median_ms / 1000.0) else 0.0,
    estimates = last_est
  )
}

main <- function() {
  script_dir <- detect_script_dir()
  repo_root <- dirname(script_dir)
  cfg <- parse_cli_args(repo_root)

  if (!file.exists(cfg$parity_input)) {
    stop(sprintf("Parity input not found: %s", cfg$parity_input))
  }
  if (!file.exists(cfg$scale_input)) {
    stop(sprintf("Scale input not found: %s", cfg$scale_input))
  }

  # 1. Parity run on parity.csv (1,000 MC paths)
  parity_res <- run_parity_suite(cfg$parity_input, cfg$parity_paths, cfg$seed)

  # 2. Fair cold + warm parity_bench (1 cold + 1 warm) and scale_bench (1 cold + cfg$runs warm)
  parity_bench <- run_bench_suite(cfg$parity_input, cfg$parity_paths, 1L, cfg$seed)
  scale_bench <- run_bench_suite(cfg$scale_input, cfg$scale_paths, cfg$runs, cfg$seed)
  scale_n <- as.integer(scale_bench$estimates$empirical_securitization$row_count)

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    parity = parity_res$metrics,
    parity_metrics = parity_res$metrics,
    parity_bench = parity_bench,
    scale_bench = scale_bench,
    parity_ms = parity_res$elapsed_ms,
    scale_cold_ms = scale_bench$cold_ms,
    scale_ms_median = scale_bench$median_ms,
    scale_runs_ms = scale_bench$warm_runs_ms,
    scale_n = scale_n,
    scale_paths = as.integer(cfg$scale_paths),
    parity_paths = as.integer(cfg$parity_paths),
    seed = as.integer(cfg$seed),
    scale_empirical = scale_bench$estimates$empirical_securitization,
    scale_deterministic_waterfall = scale_bench$estimates$deterministic_waterfall,
    scale_raroc_analytic = scale_bench$estimates$raroc_analytic,
    scale_raroc_mc = scale_bench$estimates$raroc_monte_carlo,
    scale_mc_waterfall = scale_bench$estimates$monte_carlo_waterfall
  )

  out_dir <- dirname(cfg$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  writeLines(to_json(payload), con = cfg$output, useBytes = TRUE)

  summary_obj <- list(
    output = cfg$output,
    r_version = R.version.string,
    parity_ms = round(parity_res$elapsed_ms, 2),
    parity_bench_median_ms = round(parity_bench$median_ms, 2),
    scale_n = scale_n,
    scale_cold_ms = round(scale_bench$cold_ms, 2),
    scale_runs_completed = as.integer(cfg$runs),
    scale_ms_median = round(scale_bench$median_ms, 2),
    scale_paths_per_sec = round(scale_bench$paths_per_sec, 1)
  )
  cat(to_json(summary_obj), "\n", sep = "")
}

main()
