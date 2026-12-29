# Zero-extra-crate R wrapper for the pure-Rust `loanprice-cli` engine.
#
# Marshals R data.frame / data.table / named parameter lists to temporary CSV
# via `data.table::fwrite()`, invokes the compiled `loanprice-cli` binary, and
# returns tidy R lists and data.frames. Includes a built-in base-R JSON parser
# so it runs with zero extra package installations beyond `data.table`.
#
# Quick start:
#   source("wrappers/r/loanprice.R")
#   loans <- data.frame(
#     loan_id = c("CORP_1", "SME_2"),
#     drawn_principal = c(10e6, 5e6),
#     undrawn_commitment = c(2e6, 0),
#     ccf = c(0.5, 0.5),
#     funding_rate = c(0.047, 0.045),
#     maturity_years = c(3, 5),
#     pd = c(0.015, 0.008),
#     lgd = c(0.45, 0.35),
#     exposure_class = c("corporate", "sme"),
#     stringsAsFactors = FALSE
#   )
#   res <- loanprice_portfolio(loans, paths = 0L)
#   print(res$loans)

# ---------------------------------------------------------------------------
# Internal: Capture Wrapper Directory at source() Time for Binary Discovery
# ---------------------------------------------------------------------------

.loanprice_detect_script_dir <- function() {
  # 1. Rscript --file=...
  cmd_args <- commandArgs(trailingOnly = FALSE)
  matched <- grep("^--file=", cmd_args, value = TRUE)
  if (length(matched) > 0L) {
    path <- sub("^--file=", "", matched[1L])
    if (file.exists(path)) {
      return(dirname(normalizePath(path, mustWork = TRUE)))
    }
  }
  # 2. source(".../wrappers/r/loanprice.R")
  n_frames <- sys.nframe()
  if (n_frames > 0L) {
    for (i in seq_len(n_frames)) {
      env_i <- sys.frame(i)
      if (exists("ofile", envir = env_i, inherits = FALSE)) {
        of <- get("ofile", envir = env_i, inherits = FALSE)
        if (is.character(of) && length(of) == 1L && file.exists(of)) {
          return(dirname(normalizePath(of, mustWork = TRUE)))
        }
      }
    }
  }
  normalizePath(getwd(), mustWork = TRUE)
}

.LOANPRICE_WRAPPER_DIR <- .loanprice_detect_script_dir()

# ---------------------------------------------------------------------------
# Binary Discovery
# ---------------------------------------------------------------------------

#' Locate the compiled `loanprice-cli` executable.
#'
#' Search order: explicit `binary` argument, `LOANPRICE_CLI` env var,
#' `$CARGO_TARGET_DIR/{release,debug}`, `<repo_root>/target/{release,debug}`,
#' `./target/{release,debug}`, and `PATH`.
loanprice_find_bin <- function(binary = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  exe_names <- if (is_win) c("loanprice-cli.exe", "loanprice-cli") else "loanprice-cli"

  if (!is.null(binary)) {
    cand <- path.expand(as.character(binary)[1L])
    if (file.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
    stop(sprintf("Specified loanprice-cli binary not found: %s", cand), call. = FALSE)
  }

  env_bin <- Sys.getenv("LOANPRICE_CLI", unset = "")
  if (nzchar(env_bin)) {
    cand <- path.expand(env_bin)
    if (file.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
    stop(sprintf("LOANPRICE_CLI points to missing binary: %s", cand), call. = FALSE)
  }

  search_dirs <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    tdir <- path.expand(cargo_target)
    search_dirs <- c(search_dirs, file.path(tdir, "release"), file.path(tdir, "debug"))
  }

  repo_root <- normalizePath(file.path(.LOANPRICE_WRAPPER_DIR, "..", ".."), mustWork = FALSE)
  search_dirs <- c(
    search_dirs,
    file.path(repo_root, "target", "release"),
    file.path(repo_root, "target", "debug"),
    file.path(getwd(), "target", "release"),
    file.path(getwd(), "target", "debug")
  )

  for (folder in unique(search_dirs)) {
    for (exe in exe_names) {
      cand <- file.path(folder, exe)
      if (file.exists(cand) && !dir.exists(cand)) {
        return(normalizePath(cand, mustWork = TRUE))
      }
    }
  }

  for (exe in exe_names) {
    found <- Sys.which(exe)
    if (nzchar(found)) {
      return(normalizePath(unname(found), mustWork = TRUE))
    }
  }

  stop(
    "Could not locate `loanprice-cli`. Build it with `cargo build --release` ",
    "or set the LOANPRICE_CLI environment variable.",
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Zero-Dependency Pure Base-R Recursive-Descent JSON Parser
# ---------------------------------------------------------------------------

loanprice_parse_json <- function(text) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(text, simplifyVector = FALSE))
  }
  if (length(text) > 1L) {
    text <- paste(text, collapse = "\n")
  }
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  st <- new.env(parent = emptyenv())
  st$pos <- 1L

  skip_ws <- function() {
    while (st$pos <= n) {
      ch <- chars[st$pos]
      if (ch == " " || ch == "\t" || ch == "\n" || ch == "\r") {
        st$pos <- st$pos + 1L
      } else {
        break
      }
    }
  }

  parse_string <- function() {
    if (st$pos > n || chars[st$pos] != "\"") {
      stop(sprintf("JSON parse error at char %d: expected '\"'", st$pos), call. = FALSE)
    }
    st$pos <- st$pos + 1L
    start <- st$pos
    chunks <- list()
    chunk_idx <- 0L

    while (st$pos <= n) {
      ch <- chars[st$pos]
      if (ch == "\"") {
        if (st$pos > start) {
          chunk_idx <- chunk_idx + 1L
          chunks[[chunk_idx]] <- paste(chars[start:(st$pos - 1L)], collapse = "")
        }
        st$pos <- st$pos + 1L
        if (chunk_idx == 0L) {
          return("")
        }
        return(paste(unlist(chunks, use.names = FALSE), collapse = ""))
      }
      if (ch == "\\") {
        if (st$pos > start) {
          chunk_idx <- chunk_idx + 1L
          chunks[[chunk_idx]] <- paste(chars[start:(st$pos - 1L)], collapse = "")
        }
        st$pos <- st$pos + 1L
        if (st$pos > n) {
          stop("JSON parse error: unterminated escape sequence", call. = FALSE)
        }
        esc <- chars[st$pos]
        st$pos <- st$pos + 1L
        decoded <- switch(
          esc,
          "\"" = "\"",
          "\\" = "\\",
          "/" = "/",
          "b" = "\b",
          "f" = "\f",
          "n" = "\n",
          "r" = "\r",
          "t" = "\t",
          "u" = {
            if (st$pos + 3L > n) {
              stop("JSON parse error: truncated \\u escape", call. = FALSE)
            }
            hex <- paste(chars[st$pos:(st$pos + 3L)], collapse = "")
            st$pos <- st$pos + 4L
            intToUtf8(strtoi(hex, base = 16L))
          },
          stop(sprintf("JSON parse error: invalid escape \\%s", esc), call. = FALSE)
        )
        chunk_idx <- chunk_idx + 1L
        chunks[[chunk_idx]] <- decoded
        start <- st$pos
      } else {
        st$pos <- st$pos + 1L
      }
    }
    stop("JSON parse error: unterminated string", call. = FALSE)
  }

  digits <- c("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
  is_digit <- function(ch) ch %in% digits

  parse_number <- function() {
    start <- st$pos
    if (st$pos <= n && chars[st$pos] == "-") {
      st$pos <- st$pos + 1L
    }
    while (st$pos <= n && is_digit(chars[st$pos])) {
      st$pos <- st$pos + 1L
    }
    if (st$pos <= n && chars[st$pos] == ".") {
      st$pos <- st$pos + 1L
      while (st$pos <= n && is_digit(chars[st$pos])) {
        st$pos <- st$pos + 1L
      }
    }
    if (st$pos <= n && (chars[st$pos] == "e" || chars[st$pos] == "E")) {
      st$pos <- st$pos + 1L
      if (st$pos <= n && (chars[st$pos] == "+" || chars[st$pos] == "-")) {
        st$pos <- st$pos + 1L
      }
      while (st$pos <= n && is_digit(chars[st$pos])) {
        st$pos <- st$pos + 1L
      }
    }
    token <- paste(chars[start:(st$pos - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(token))
    if (is.na(val)) {
      stop(sprintf("JSON parse error: invalid number '%s'", token), call. = FALSE)
    }
    val
  }

  parse_array <- function() {
    st$pos <- st$pos + 1L
    skip_ws()
    out <- list()
    if (st$pos <= n && chars[st$pos] == "]") {
      st$pos <- st$pos + 1L
      return(out)
    }
    idx <- 0L
    repeat {
      skip_ws()
      val <- parse_value()
      idx <- idx + 1L
      # Single-bracket assignment preserves JSON `null` (`NULL`) slots in R lists.
      out[idx] <- list(val)
      skip_ws()
      if (st$pos > n) {
        stop("JSON parse error: unterminated array", call. = FALSE)
      }
      ch <- chars[st$pos]
      if (ch == ",") {
        st$pos <- st$pos + 1L
      } else if (ch == "]") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("JSON parse error at char %d: expected ',' or ']'", st$pos), call. = FALSE)
      }
    }
    out
  }

  parse_object <- function() {
    st$pos <- st$pos + 1L
    skip_ws()
    out <- structure(list(), names = character(0L))
    if (st$pos <= n && chars[st$pos] == "}") {
      st$pos <- st$pos + 1L
      return(out)
    }
    repeat {
      skip_ws()
      key <- parse_string()
      skip_ws()
      if (st$pos > n || chars[st$pos] != ":") {
        stop(sprintf("JSON parse error at char %d: expected ':'", st$pos), call. = FALSE)
      }
      st$pos <- st$pos + 1L
      skip_ws()
      val <- parse_value()
      out[key] <- list(val)
      skip_ws()
      if (st$pos > n) {
        stop("JSON parse error: unterminated object", call. = FALSE)
      }
      ch <- chars[st$pos]
      if (ch == ",") {
        st$pos <- st$pos + 1L
      } else if (ch == "}") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("JSON parse error at char %d: expected ',' or '}'", st$pos), call. = FALSE)
      }
    }
    out
  }

  parse_value <- function() {
    skip_ws()
    if (st$pos > n) {
      stop("JSON parse error: unexpected end of input", call. = FALSE)
    }
    ch <- chars[st$pos]
    if (ch == "{") {
      return(parse_object())
    }
    if (ch == "[") {
      return(parse_array())
    }
    if (ch == "\"") {
      return(parse_string())
    }
    if (ch == "t") {
      if (st$pos + 3L <= n && paste(chars[st$pos:(st$pos + 3L)], collapse = "") == "true") {
        st$pos <- st$pos + 4L
        return(TRUE)
      }
      stop(sprintf("JSON parse error at char %d: expected 'true'", st$pos), call. = FALSE)
    }
    if (ch == "f") {
      if (st$pos + 4L <= n && paste(chars[st$pos:(st$pos + 4L)], collapse = "") == "false") {
        st$pos <- st$pos + 5L
        return(FALSE)
      }
      stop(sprintf("JSON parse error at char %d: expected 'false'", st$pos), call. = FALSE)
    }
    if (ch == "n") {
      if (st$pos + 3L <= n && paste(chars[st$pos:(st$pos + 3L)], collapse = "") == "null") {
        st$pos <- st$pos + 4L
        return(NULL)
      }
      stop(sprintf("JSON parse error at char %d: expected 'null'", st$pos), call. = FALSE)
    }
    if (ch == "-" || is_digit(ch)) {
      return(parse_number())
    }
    stop(sprintf("JSON parse error at char %d: unexpected '%s'", st$pos, ch), call. = FALSE)
  }

  result <- parse_value()
  skip_ws()
  if (st$pos <= n) {
    stop(sprintf("JSON parse error: trailing characters at char %d", st$pos), call. = FALSE)
  }
  result
}

# ---------------------------------------------------------------------------
# Internal CSV Marshaling (`data.table::fwrite`) & CLI Execution Helpers
# ---------------------------------------------------------------------------

.loanprice_write_csv <- function(df, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = path)
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, quote = TRUE)
  }
}

.loanprice_fmt_scalar <- function(x) {
  if (is.character(x)) {
    return(x[1L])
  }
  if (is.logical(x)) {
    return(if (isTRUE(x[1L])) "true" else "false")
  }
  if (is.numeric(x)) {
    if (!is.finite(x[1L])) {
      stop("Non-finite numeric value cannot be marshaled to loanprice-cli.", call. = FALSE)
    }
    return(sprintf("%.17g", x[1L]))
  }
  as.character(x[1L])
}

.loanprice_materialize_csv <- function(data, tmp_dir) {
  if (is.character(data) && length(data) == 1L) {
    path <- path.expand(data)
    if (!file.exists(path)) {
      stop(sprintf("Input CSV file not found: %s", path), call. = FALSE)
    }
    return(normalizePath(path, mustWork = TRUE))
  }

  csv_path <- file.path(tmp_dir, "input.csv")

  if (is.data.frame(data)) {
    if (nrow(data) == 0L) {
      stop("Input data.frame/data.table has zero rows.", call. = FALSE)
    }
    .loanprice_write_csv(data, csv_path)
    return(csv_path)
  }

  # Named list or named atomic vector: scalar key-value params OR columnar list
  if ((is.list(data) || is.atomic(data)) && !is.null(names(data)) && length(data) > 0L) {
    as_lst <- as.list(data)
    lens <- vapply(as_lst, length, integer(1L))
    if (all(lens == 1L)) {
      kv_df <- data.frame(
        param = names(as_lst),
        value = vapply(as_lst, .loanprice_fmt_scalar, character(1L)),
        stringsAsFactors = FALSE
      )
      .loanprice_write_csv(kv_df, csv_path)
      return(csv_path)
    }
    if (length(unique(lens)) != 1L || lens[1L] == 0L) {
      stop(
        "Named list columns must all have equal positive length (or all length 1 for key-value parameters).",
        call. = FALSE
      )
    }
    df <- as.data.frame(as_lst, stringsAsFactors = FALSE, check.names = FALSE)
    .loanprice_write_csv(df, csv_path)
    return(csv_path)
  }

  stop(
    "Unsupported `data` input. Supply a CSV file path, data.frame/data.table, ",
    "columnar named list, or named scalar parameter vector/list.",
    call. = FALSE
  )
}

.loanprice_run_json <- function(args, binary = NULL) {
  bin <- loanprice_find_bin(binary)
  tmp_dir <- tempfile("loanprice_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  out_json <- file.path(tmp_dir, "output.json")
  full_args <- c(args, "--output", shQuote(out_json))

  captured <- suppressWarnings(
    system2(bin, args = full_args, stdout = TRUE, stderr = TRUE)
  )
  status <- attr(captured, "status")
  if (!is.null(status) && status != 0L) {
    msg <- paste(captured, collapse = "\n")
    stop(
      sprintf("loanprice-cli exited with status %d: %s", status, msg),
      call. = FALSE
    )
  }
  if (!file.exists(out_json)) {
    stop("loanprice-cli did not produce an output JSON file.", call. = FALSE)
  }
  raw_text <- paste(readLines(out_json, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  loanprice_parse_json(raw_text)
}

# ---------------------------------------------------------------------------
# Internal Tidy data.frame Builders
# ---------------------------------------------------------------------------

.loanprice_records_to_df <- function(records) {
  if (length(records) == 0L) {
    return(data.frame())
  }
  col_names <- unique(unlist(lapply(records, names), use.names = FALSE))
  n_rows <- length(records)
  cols <- vector("list", length(col_names))
  names(cols) <- col_names

  for (col in col_names) {
    vals <- lapply(records, function(r) r[[col]])
    non_null <- Filter(Negate(is.null), vals)
    if (length(non_null) == 0L) {
      cols[[col]] <- rep(NA_real_, n_rows)
    } else if (any(vapply(non_null, is.character, logical(1L)))) {
      cols[[col]] <- vapply(
        vals,
        function(v) if (is.null(v)) NA_character_ else as.character(v)[1L],
        character(1L)
      )
    } else if (all(vapply(non_null, is.logical, logical(1L)))) {
      cols[[col]] <- vapply(
        vals,
        function(v) if (is.null(v)) NA else isTRUE(v),
        logical(1L)
      )
    } else {
      cols[[col]] <- vapply(
        vals,
        function(v) if (is.null(v)) NA_real_ else as.numeric(v)[1L],
        numeric(1L)
      )
    }
  }
  as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
}

.loanprice_scalar_list_to_df <- function(obj, method = NULL) {
  if (is.null(obj)) {
    return(NULL)
  }
  rec <- if (is.null(method)) obj else c(list(method = method), obj)
  .loanprice_records_to_df(list(rec))
}

.loanprice_num_or_na <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)[1L]
}

.loanprice_int_or_na <- function(x) {
  if (is.null(x)) NA_integer_ else as.integer(x)[1L]
}

# ---------------------------------------------------------------------------
# Public R Wrapper Functions
# ---------------------------------------------------------------------------

#' Run `loanprice-cli estimate` on a data.frame/data.table, parameter list, or CSV.
#'
#' @param data CSV file path, `data.frame`/`data.table` (loan portfolio, UST CMT,
#'   Fed Z.1, FDIC Call Reports, or key-value table), or named scalar list/vector.
#' @param paths Monte Carlo path count (`0L` skips MC on `loan_portfolio`).
#' @param seed Deterministic 64-bit RNG seed.
#' @param threads Optional thread count (`NULL` uses all CPU cores).
#' @param ust_csv Optional path to a U.S. Treasury CMT yield curve CSV.
#' @param binary Optional explicit path to `loanprice-cli`.
#' @return A tidy list of class `"loanprice_result"` containing schema-specific
#'   `data.frame`s (`$loans`, `$waterfall`, `$monte_carlo`, `$raroc`, `$summary`)
#'   plus `$elapsed_ms` and `$raw`.
loanprice_estimate <- function(
  data,
  paths = 10000L,
  seed = 42L,
  threads = NULL,
  ust_csv = NULL,
  binary = NULL
) {
  tmp_dir <- tempfile("loanprice_in_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  csv_path <- .loanprice_materialize_csv(data, tmp_dir)
  args <- c(
    "estimate",
    "--input", shQuote(csv_path),
    "--paths", as.character(as.integer(paths)),
    "--seed", as.character(as.integer(seed))
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  if (!is.null(ust_csv)) {
    args <- c(args, "--ust-csv", shQuote(normalizePath(path.expand(ust_csv), mustWork = TRUE)))
  }

  payload <- .loanprice_run_json(args, binary = binary)
  schema <- as.character(payload$input_schema)
  est <- payload$estimates

  res <- list(
    command = "estimate",
    input_schema = schema,
    elapsed_ms = as.numeric(payload$elapsed_ms),
    threads = as.integer(payload$threads),
    num_paths = as.integer(payload$num_paths),
    seed = as.integer(payload$seed)
  )

  if (identical(schema, "loan_portfolio")) {
    res$loans <- .loanprice_records_to_df(est$loans)
    res$summary <- data.frame(
      loans_priced = as.integer(est$loans_priced),
      mean_credit_spread_bps = as.numeric(est$mean_credit_spread_bps),
      aggregate_economic_capital = as.numeric(est$aggregate_economic_capital),
      elapsed_ms = res$elapsed_ms,
      stringsAsFactors = FALSE
    )
    res$first_loan_mc_raroc <- .loanprice_scalar_list_to_df(est$first_loan_mc_raroc, method = "monte_carlo")
  } else if (identical(schema, "fdic_call_reports")) {
    summary_fields <- est[setdiff(names(est), "representative_bank_mc_raroc")]
    res$summary <- .loanprice_scalar_list_to_df(summary_fields)
    res$representative_bank_mc_raroc <- .loanprice_scalar_list_to_df(
      est$representative_bank_mc_raroc,
      method = "monte_carlo"
    )
  } else {
    if (!is.null(est$deterministic_waterfall)) {
      dwf <- est$deterministic_waterfall
      res$waterfall <- .loanprice_records_to_df(dwf$tranches)
      res$waterfall_meta <- list(
        periods_executed = .loanprice_int_or_na(dwf$periods_executed),
        call_executed_month = .loanprice_int_or_na(dwf$call_executed_month),
        max_period_imbalance = .loanprice_num_or_na(dwf$max_period_imbalance),
        collateral_balance_conservation_error = .loanprice_num_or_na(
          dwf$collateral_balance_conservation_error
        )
      )
    }
    if (!is.null(est$monte_carlo_waterfall)) {
      mcw <- est$monte_carlo_waterfall
      res$monte_carlo <- .loanprice_records_to_df(mcw$tranches)
      res$trigger_breach_probabilities <- as.numeric(unlist(mcw$trigger_breach_probabilities))
    }
    if (!is.null(est$raroc_analytic) && !is.null(est$raroc_monte_carlo)) {
      res$raroc <- .loanprice_records_to_df(list(
        c(list(method = "analytic"), est$raroc_analytic),
        c(list(method = "monte_carlo"), est$raroc_monte_carlo)
      ))
    }
    if (identical(schema, "securitization_z1") && !is.null(est$empirical_securitization)) {
      res$empirical <- .loanprice_scalar_list_to_df(est$empirical_securitization)
    } else if (identical(schema, "ust_yield_curve")) {
      res$empirical <- data.frame(
        anchor_date = as.character(est$anchor_date),
        ust_tenor_count = as.integer(est$ust_tenor_count),
        zero_rate_3m = as.numeric(est$zero_rate_3m),
        zero_rate_3y = as.numeric(est$zero_rate_3y),
        zero_rate_10y = as.numeric(est$zero_rate_10y),
        stringsAsFactors = FALSE
      )
    }
  }

  res$raw <- payload
  structure(res, class = "loanprice_result")
}

#' Batch-price a loan portfolio under parallel Basel II/III IRB RAROC.
#'
#' Writes `loans` via `data.table::fwrite()` and returns a tidy list containing
#' `$loans` (per-loan `data.frame`), `$summary`, and `$first_loan_mc_raroc`.
loanprice_portfolio <- function(
  loans,
  paths = 0L,
  seed = 42L,
  threads = NULL,
  binary = NULL
) {
  res <- loanprice_estimate(
    data = loans,
    paths = paths,
    seed = seed,
    threads = threads,
    binary = binary
  )
  if (!identical(res$input_schema, "loan_portfolio")) {
    stop(
      sprintf(
        "Expected `loan_portfolio` schema (columns drawn_principal, pd, lgd), got `%s`.",
        res$input_schema
      ),
      call. = FALSE
    )
  }
  res
}

#' Solve analytic Basel II/III IRB and stochastic MC RAROC hurdle coupons.
loanprice_raroc <- function(
  pd = 0.015,
  lgd = 0.45,
  hurdle = 0.15,
  paths = 2000L,
  seed = 42L,
  threads = NULL,
  binary = NULL
) {
  args <- c(
    "raroc",
    "--pd", sprintf("%.17g", as.numeric(pd)),
    "--lgd", sprintf("%.17g", as.numeric(lgd)),
    "--hurdle", sprintf("%.17g", as.numeric(hurdle)),
    "--paths", as.character(as.integer(paths)),
    "--seed", as.character(as.integer(seed))
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  payload <- .loanprice_run_json(args, binary = binary)
  summary_df <- .loanprice_records_to_df(list(
    c(list(method = "analytic"), payload$analytic),
    c(list(method = "monte_carlo"), payload$monte_carlo)
  ))
  structure(
    list(
      command = "raroc",
      elapsed_ms = as.numeric(payload$elapsed_ms),
      summary = summary_df,
      analytic = .loanprice_scalar_list_to_df(payload$analytic, method = "analytic"),
      monte_carlo = .loanprice_scalar_list_to_df(payload$monte_carlo, method = "monte_carlo"),
      raw = payload
    ),
    class = "loanprice_result"
  )
}

#' Run the deterministic $500M 6-tranche CLO/RMBS waterfall in Rust.
loanprice_waterfall <- function(
  index_rate = 0.045,
  ust_csv = NULL,
  binary = NULL
) {
  args <- c("waterfall", "--index-rate", sprintf("%.17g", as.numeric(index_rate)))
  if (!is.null(ust_csv)) {
    args <- c(args, "--ust-csv", shQuote(normalizePath(path.expand(ust_csv), mustWork = TRUE)))
  }
  payload <- .loanprice_run_json(args, binary = binary)
  structure(
    list(
      command = "waterfall",
      deal_name = as.character(payload$deal_name),
      index_rate = as.numeric(payload$index_rate),
      periods_executed = .loanprice_int_or_na(payload$periods_executed),
      call_executed_month = .loanprice_int_or_na(payload$call_executed_month),
      max_period_imbalance = .loanprice_num_or_na(payload$max_period_imbalance),
      collateral_balance_conservation_error = .loanprice_num_or_na(
        payload$collateral_balance_conservation_error
      ),
      tranches = .loanprice_records_to_df(payload$tranches),
      raw = payload
    ),
    class = "loanprice_result"
  )
}

#' Run multi-core stochastic Hull-White 1F CLO/RMBS OAS simulation in Rust.
loanprice_monte_carlo <- function(
  paths = 1000L,
  seed = 42L,
  threads = NULL,
  ust_csv = NULL,
  binary = NULL
) {
  args <- c(
    "monte-carlo",
    "--paths", as.character(as.integer(paths)),
    "--seed", as.character(as.integer(seed))
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  if (!is.null(ust_csv)) {
    args <- c(args, "--ust-csv", shQuote(normalizePath(path.expand(ust_csv), mustWork = TRUE)))
  }
  payload <- .loanprice_run_json(args, binary = binary)
  inner <- payload$result
  structure(
    list(
      command = "monte-carlo",
      elapsed_ms = as.numeric(payload$elapsed_ms),
      num_paths = as.integer(inner$num_paths),
      seed = as.integer(inner$seed),
      trigger_breach_probabilities = as.numeric(unlist(inner$trigger_breach_probabilities)),
      tranches = .loanprice_records_to_df(inner$tranches),
      raw = payload
    ),
    class = "loanprice_result"
  )
}

#' Run `loanprice-cli parity` and return tidy curve, waterfall, MC, and RAROC tables.
loanprice_parity <- function(
  data,
  paths = 1000L,
  seed = 42L,
  threads = NULL,
  binary = NULL
) {
  tmp_dir <- tempfile("loanprice_par_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  csv_path <- .loanprice_materialize_csv(data, tmp_dir)
  args <- c(
    "parity",
    "--input", shQuote(csv_path),
    "--paths", as.character(as.integer(paths)),
    "--seed", as.character(as.integer(seed))
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  payload <- .loanprice_run_json(args, binary = binary)
  structure(
    list(
      command = "parity",
      input_schema = as.character(payload$input_schema),
      elapsed_ms = as.numeric(payload$elapsed_ms),
      curve = .loanprice_records_to_df(payload$curve_bootstrap_parity$points),
      tranches = .loanprice_records_to_df(payload$tranches),
      monte_carlo = .loanprice_records_to_df(payload$monte_carlo_waterfall_parity$tranches),
      oc_ic_stress = .loanprice_scalar_list_to_df(payload$oc_ic_stress_parity),
      raroc = .loanprice_records_to_df(list(
        c(list(method = "analytic"), payload$raroc_analytic_parity$hurdle),
        c(list(method = "monte_carlo"), payload$raroc_mc_parity)
      )),
      raw = payload
    ),
    class = "loanprice_result"
  )
}

# ---------------------------------------------------------------------------
# S3 Helpers
# ---------------------------------------------------------------------------

as.data.frame.loanprice_result <- function(x, ...) {
  for (field in c("loans", "tranches", "waterfall", "summary", "raroc")) {
    if (!is.null(x[[field]]) && is.data.frame(x[[field]])) {
      return(x[[field]])
    }
  }
  stop("No primary data.frame found in loanprice_result.", call. = FALSE)
}

print.loanprice_result <- function(x, ...) {
  cat(sprintf("<loanprice_result: %s", x$command))
  if (!is.null(x$input_schema)) {
    cat(sprintf(" [%s]", x$input_schema))
  }
  if (!is.null(x$elapsed_ms)) {
    cat(sprintf(" | %.2f ms", x$elapsed_ms))
  }
  cat(">\n")
  df <- tryCatch(as.data.frame(x), error = function(e) NULL)
  if (!is.null(df)) {
    print(df, row.names = FALSE)
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# Runnable Example (executed only via `Rscript wrappers/r/loanprice.R`)
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  cat(sprintf("Binary: %s\n\n", loanprice_find_bin()))

  loans <- data.frame(
    loan_id = c("CORP_IG", "CORP_HY", "SME_5Y"),
    drawn_principal = c(10e6, 8e6, 4e6),
    undrawn_commitment = c(2e6, 1e6, 0),
    ccf = c(0.50, 0.50, 0.50),
    funding_rate = c(0.047, 0.047, 0.045),
    maturity_years = c(3.0, 4.0, 5.0),
    pd = c(0.015, 0.045, 0.008),
    lgd = c(0.45, 0.50, 0.35),
    exposure_class = c("corporate", "corporate", "sme"),
    stringsAsFactors = FALSE
  )

  cat("[1] Loan Portfolio RAROC (data.table::fwrite -> Rust -> tidy data.frame)\n")
  port <- loanprice_portfolio(loans, paths = 0L)
  print(port)

  cat("\n[2] $500M 6-Tranche CLO/RMBS Deterministic Waterfall\n")
  wf <- loanprice_waterfall(index_rate = 0.045)
  print(wf)

  cat("\n[3] Analytic vs. Monte Carlo RAROC Hurdle\n")
  rr <- loanprice_raroc(pd = 0.015, lgd = 0.45, hurdle = 0.15, paths = 2000L, seed = 42L)
  print(rr)
}
