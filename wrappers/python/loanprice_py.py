"""Zero-extra-crate Python wrapper for the pure-Rust ``loanprice-cli`` engine.

Wraps the compiled ``loanprice-cli`` binary with automatic CSV/JSON marshaling
(temporary files cleaned up automatically) and returns NumPy arrays for
tranche analytics, Monte Carlo distributions, and loan-portfolio RAROC pricing.

Dependencies
------------
Python standard library + ``numpy`` (no PyO3, no Cython, no extra Rust crates).
Pandas DataFrames are accepted transparently via duck-typing (``.to_csv``)
without importing ``pandas``.

Quick Doctest Examples
----------------------
>>> import numpy as np
>>>
>>> # 1. Batch-price a loan portfolio directly from NumPy arrays (analytic Basel IRB)
>>> res = price_loan_portfolio(
...     {
...         "loan_id": ["CORP_1", "SME_2"],
...         "drawn_principal": np.array([10_000_000.0, 5_000_000.0]),
...         "undrawn_commitment": np.array([2_000_000.0, 0.0]),
...         "ccf": np.array([0.50, 0.50]),
...         "funding_rate": np.array([0.047, 0.045]),
...         "maturity_years": np.array([3.0, 5.0]),
...         "pd": np.array([0.015, 0.008]),
...         "lgd": np.array([0.45, 0.35]),
...         "exposure_class": ["corporate", "sme"],
...     },
...     paths=0,
...     threads=2,
... )
>>> isinstance(res.breakeven_coupon, np.ndarray)
True
>>> res.loans_priced == 2 and res.breakeven_coupon.shape == (2,)
True
>>> bool(res.breakeven_coupon[0] > res.breakeven_coupon[1] > 0.05)
True
>>> bool(np.all(np.abs(res.eva_residual) < 1e-8))
True
>>>
>>> # 2. Deterministic 6-tranche $500M CLO/RMBS waterfall analytics
>>> wf = waterfall(index_rate=0.045)
>>> wf.tranche_names.tolist()
['AAA', 'AA', 'A', 'BBB', 'BB', 'Equity']
>>> wf.wal_years.dtype == np.float64 and wf.wal_years.shape == (6,)
True
>>> bool(wf.max_period_imbalance < 1e-9)
True
>>>
>>> # 3. Analytic vs. Monte Carlo RAROC break-even hurdle coupon
>>> rr = raroc(pd=0.015, lgd=0.45, hurdle=0.15, paths=200, seed=42, threads=2)
>>> bool(abs(rr.analytic.achieved_raroc_after_tax - 0.15) < 1e-12)
True
>>> bool(rr.monte_carlo.var_loss is not None and rr.monte_carlo.es_loss is not None)
True
>>>
>>> # 4. Seeded Monte Carlo CLO/RMBS OAS simulation
>>> mc = monte_carlo(paths=100, seed=42, threads=2)
>>> mc.oas_bps.shape == (6,) and bool(np.all(np.isfinite(mc.oas_bps)))
True
>>>
>>> # 5. Key-value parameter dictionary marshaled automatically to CSV
>>> est = estimate(
...     {"initial_balance": 100_000_000.0, "remaining_term_months": 120, "index_rate": 0.045, "pd": 0.012, "lgd": 0.40},
...     paths=60,
...     seed=42,
...     threads=2,
... )
>>> est.input_schema
'key_value_params'
>>> est.deterministic_waterfall is not None and est.monte_carlo_waterfall is not None
True
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "EstimateResult",
    "LoanPortfolioResult",
    "LoanpriceError",
    "MonteCarloWaterfallResult",
    "RarocPairResult",
    "RarocResult",
    "WaterfallResult",
    "estimate",
    "find_binary",
    "monte_carlo",
    "parity",
    "price_loan_portfolio",
    "raroc",
    "waterfall",
]

PathLike = str | os.PathLike[str]
TableInput = (
    PathLike
    | Mapping[str, Any]
    | Sequence[Mapping[str, Any]]
    | np.ndarray
    | Any  # e.g., pandas.DataFrame via duck-typing
)


class LoanpriceError(RuntimeError):
    """Raised when ``loanprice-cli`` cannot be located or exits with an error."""


@dataclass(frozen=True)
class RarocResult:
    """Break-even RAROC/EVA hurdle pricing metrics (analytic IRB or Monte Carlo)."""

    breakeven_coupon: float
    credit_spread_over_ftp_bps: float
    achieved_raroc_after_tax: float
    eva_residual: float
    eir_at_hurdle: float | None
    iterations: int
    ead: float
    asset_correlation: float
    maturity_adjustment: float
    expected_loss: float
    economic_capital: float
    raroc_pre_tax: float
    raroc_after_tax: float
    var_loss: float | None
    es_loss: float | None
    mc_std_error: float | None

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RarocResult:
        """Construct from a ``loanprice-cli`` hurdle-result JSON object."""
        return cls(
            breakeven_coupon=float(data["breakeven_coupon"]),
            credit_spread_over_ftp_bps=float(data["credit_spread_over_ftp_bps"]),
            achieved_raroc_after_tax=float(data["achieved_raroc_after_tax"]),
            eva_residual=float(data["eva_residual"]),
            eir_at_hurdle=_opt_float(data.get("eir_at_hurdle")),
            iterations=int(data["iterations"]),
            ead=float(data["ead"]),
            asset_correlation=float(data["asset_correlation"]),
            maturity_adjustment=float(data["maturity_adjustment"]),
            expected_loss=float(data["expected_loss"]),
            economic_capital=float(data["economic_capital"]),
            raroc_pre_tax=float(data["raroc_pre_tax"]),
            raroc_after_tax=float(data["raroc_after_tax"]),
            var_loss=_opt_float(data.get("var_loss")),
            es_loss=_opt_float(data.get("es_loss")),
            mc_std_error=_opt_float(data.get("mc_std_error")),
        )

    def as_array(self) -> np.ndarray:
        """Return core numeric metrics as a 1-D ``float64`` NumPy vector.

        Order: ``[breakeven_coupon, credit_spread_over_ftp_bps, ead,
        expected_loss, economic_capital, raroc_after_tax, eva_residual,
        var_loss, es_loss]`` (``np.nan`` where optional MC fields are ``None``).
        """
        return np.array(
            [
                self.breakeven_coupon,
                self.credit_spread_over_ftp_bps,
                self.ead,
                self.expected_loss,
                self.economic_capital,
                self.raroc_after_tax,
                self.eva_residual,
                np.nan if self.var_loss is None else self.var_loss,
                np.nan if self.es_loss is None else self.es_loss,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class RarocPairResult:
    """Paired analytic Basel II/III IRB and stochastic Monte Carlo RAROC outputs."""

    elapsed_ms: float
    analytic: RarocResult
    monte_carlo: RarocResult
    raw: dict[str, Any]

    def as_array(self) -> np.ndarray:
        """Return a ``(2, 9)`` ``float64`` NumPy array stacking ``[analytic, monte_carlo]``."""
        return np.vstack([self.analytic.as_array(), self.monte_carlo.as_array()])


@dataclass(frozen=True)
class LoanPortfolioResult:
    """Vectorized NumPy outputs from parallel batch RAROC loan-portfolio pricing."""

    loans_priced: int
    mean_credit_spread_bps: float
    aggregate_economic_capital: float
    elapsed_ms: float
    loan_ids: np.ndarray
    breakeven_coupon: np.ndarray
    credit_spread_over_ftp_bps: np.ndarray
    economic_capital: np.ndarray
    expected_loss: np.ndarray
    eva_residual: np.ndarray
    first_loan_mc_raroc: RarocResult | None
    raw: dict[str, Any]

    def as_matrix(self) -> np.ndarray:
        """Return an ``(N, 5)`` ``float64`` matrix of numeric loan outputs.

        Columns: ``[breakeven_coupon, credit_spread_over_ftp_bps,
        economic_capital, expected_loss, eva_residual]``.
        """
        return np.column_stack(
            [
                self.breakeven_coupon,
                self.credit_spread_over_ftp_bps,
                self.economic_capital,
                self.expected_loss,
                self.eva_residual,
            ]
        )


@dataclass(frozen=True)
class WaterfallResult:
    """Deterministic multi-tranche CLO/RMBS waterfall analytics as NumPy arrays."""

    periods_executed: int
    call_executed_month: int | None
    max_period_imbalance: float
    collateral_balance_conservation_error: float | None
    tranche_names: np.ndarray
    initial_balance: np.ndarray
    wal_years: np.ndarray
    irr_periodic: np.ndarray
    irr_nominal_annual: np.ndarray
    irr_bey: np.ndarray
    irr_ear: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    analytic_convexity: np.ndarray
    dv01: np.ndarray
    z_spread_bps: np.ndarray
    ytw_bey: np.ndarray
    ytw_ear: np.ndarray
    total_interest: np.ndarray
    total_principal: np.ndarray
    principal_loss: np.ndarray
    loss_severity: np.ndarray
    deal_name: str | None = None
    index_rate: float | None = None
    raw: dict[str, Any] | None = None

    @classmethod
    def from_json(
        cls,
        data: Mapping[str, Any],
        *,
        raw: dict[str, Any] | None = None,
    ) -> WaterfallResult:
        """Construct from a deterministic waterfall JSON payload."""
        tranches = data["tranches"]
        return cls(
            deal_name=data.get("deal_name"),
            index_rate=_opt_float(data.get("index_rate")),
            periods_executed=int(data["periods_executed"]),
            call_executed_month=_opt_int(data.get("call_executed_month")),
            max_period_imbalance=float(data["max_period_imbalance"]),
            collateral_balance_conservation_error=_opt_float(
                data.get("collateral_balance_conservation_error")
            ),
            tranche_names=np.array([str(t["name"]) for t in tranches], dtype=str),
            initial_balance=_col_f64(tranches, "initial_balance"),
            wal_years=_col_f64(tranches, "wal_years"),
            irr_periodic=_col_f64(tranches, "irr_periodic"),
            irr_nominal_annual=_col_f64(tranches, "irr_nominal_annual"),
            irr_bey=_col_f64(tranches, "irr_bey"),
            irr_ear=_col_f64(tranches, "irr_ear"),
            macaulay_duration=_col_f64(tranches, "macaulay_duration"),
            modified_duration=_col_f64(tranches, "modified_duration"),
            analytic_convexity=_col_f64(tranches, "analytic_convexity"),
            dv01=_col_f64(tranches, "dv01"),
            z_spread_bps=_col_f64(tranches, "z_spread_bps"),
            ytw_bey=_col_f64(tranches, "ytw_bey"),
            ytw_ear=_col_f64(tranches, "ytw_ear"),
            total_interest=_col_f64(tranches, "total_interest"),
            total_principal=_col_f64(tranches, "total_principal"),
            principal_loss=_col_f64(tranches, "principal_loss"),
            loss_severity=_col_f64(tranches, "loss_severity"),
            raw=raw,
        )


@dataclass(frozen=True)
class MonteCarloWaterfallResult:
    """Stochastic multi-tranche CLO/RMBS PV, tail-loss, and OAS distributions."""

    num_paths: int
    seed: int
    elapsed_ms: float | None
    trigger_breach_probabilities: np.ndarray
    tranche_names: np.ndarray
    pv_mean: np.ndarray
    pv_std_dev: np.ndarray
    pv_std_error: np.ndarray
    pv_p05: np.ndarray
    pv_p50: np.ndarray
    pv_p95: np.ndarray
    wal_mean_years: np.ndarray
    wal_std_error: np.ndarray
    loss_mean: np.ndarray
    loss_var_999: np.ndarray
    loss_es_999: np.ndarray
    loss_probability: np.ndarray
    oas_bps: np.ndarray
    oas_price_residual: np.ndarray
    raw: dict[str, Any] | None = None

    @classmethod
    def from_json(
        cls,
        data: Mapping[str, Any],
        *,
        elapsed_ms: float | None = None,
        raw: dict[str, Any] | None = None,
    ) -> MonteCarloWaterfallResult:
        """Construct from a Monte Carlo waterfall JSON block."""
        tranches = data["tranches"]
        return cls(
            num_paths=int(data["num_paths"]),
            seed=int(data["seed"]),
            elapsed_ms=elapsed_ms,
            trigger_breach_probabilities=np.asarray(
                data["trigger_breach_probabilities"], dtype=np.float64
            ),
            tranche_names=np.array([str(t["name"]) for t in tranches], dtype=str),
            pv_mean=_col_f64(tranches, "pv_mean"),
            pv_std_dev=_col_f64(tranches, "pv_std_dev"),
            pv_std_error=_col_f64(tranches, "pv_std_error"),
            pv_p05=_col_f64(tranches, "pv_p05"),
            pv_p50=_col_f64(tranches, "pv_p50"),
            pv_p95=_col_f64(tranches, "pv_p95"),
            wal_mean_years=_col_f64(tranches, "wal_mean_years"),
            wal_std_error=_col_f64(tranches, "wal_std_error"),
            loss_mean=_col_f64(tranches, "loss_mean"),
            loss_var_999=_col_f64(tranches, "loss_var_999"),
            loss_es_999=_col_f64(tranches, "loss_es_999"),
            loss_probability=_col_f64(tranches, "loss_probability"),
            oas_bps=_col_f64(tranches, "oas_bps"),
            oas_price_residual=_col_f64(tranches, "oas_price_residual"),
            raw=raw,
        )


@dataclass(frozen=True)
class EstimateResult:
    """Unified typed container for ``loanprice-cli estimate`` outputs."""

    input_schema: str
    elapsed_ms: float
    threads: int
    num_paths: int
    seed: int
    raw: dict[str, Any]
    deterministic_waterfall: WaterfallResult | None = None
    monte_carlo_waterfall: MonteCarloWaterfallResult | None = None
    raroc_analytic: RarocResult | None = None
    raroc_monte_carlo: RarocResult | None = None
    loan_portfolio: LoanPortfolioResult | None = None
    empirical_summary: dict[str, Any] | None = None


def _opt_float(val: Any) -> float | None:
    return None if val is None else float(val)


def _opt_int(val: Any) -> int | None:
    return None if val is None else int(val)


def _col_f64(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.array(
        [np.nan if row.get(key) is None else float(row[key]) for row in rows],
        dtype=np.float64,
    )


def find_binary(binary: PathLike | None = None) -> Path:
    """Locate the compiled ``loanprice-cli`` executable.

    Search order:
    1. Explicit ``binary`` argument.
    2. ``LOANPRICE_CLI`` environment variable.
    3. ``$CARGO_TARGET_DIR/{release,debug}/loanprice-cli[.exe]``.
    4. ``<repo_root>/target/{release,debug}/loanprice-cli[.exe]``.
    5. ``./target/{release,debug}/loanprice-cli[.exe]``.
    6. ``loanprice-cli`` on ``PATH``.
    """
    exe_names = ("loanprice-cli.exe", "loanprice-cli") if os.name == "nt" else ("loanprice-cli",)

    if binary is not None:
        candidate = Path(binary).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise LoanpriceError(f"Specified loanprice-cli binary does not exist: {candidate}")

    env_bin = os.environ.get("LOANPRICE_CLI")
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise LoanpriceError(f"LOANPRICE_CLI points to missing binary: {candidate}")

    search_dirs: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        tdir = Path(cargo_target).expanduser()
        search_dirs.extend([tdir / "release", tdir / "debug"])

    repo_root = Path(__file__).resolve().parents[2]
    search_dirs.extend(
        [
            repo_root / "target" / "release",
            repo_root / "target" / "debug",
            Path.cwd() / "target" / "release",
            Path.cwd() / "target" / "debug",
        ]
    )

    for folder in search_dirs:
        for exe in exe_names:
            candidate = folder / exe
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate.resolve()

    for exe in exe_names:
        found = shutil.which(exe)
        if found:
            return Path(found).resolve()

    raise LoanpriceError(
        "Could not locate `loanprice-cli`. Build it with `cargo build --release` "
        "or set the LOANPRICE_CLI environment variable."
    )


def _is_scalar_value(val: Any) -> bool:
    return isinstance(val, (str, bytes, int, float, bool, np.generic)) or val is None


def _format_csv_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if not np.isfinite(val):
            raise ValueError(f"Non-finite floating-point value cannot be marshaled to CSV: {val!r}")
        return repr(val)
    return str(val)


def _materialize_input_csv(data: TableInput, tmp_dir: Path) -> Path:
    """Convert supported Python/NumPy/DataFrame inputs to a CSV path on disk."""
    if isinstance(data, (str, os.PathLike)):
        path = Path(data).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {path}")
        return path

    csv_path = tmp_dir / "input.csv"

    # Duck-typed pandas/polars-like DataFrame support without importing pandas
    if hasattr(data, "to_csv") and hasattr(data, "columns"):
        data.to_csv(csv_path, index=False)
        return csv_path

    # Structured NumPy array (dtype.names is a tuple of field names)
    if isinstance(data, np.ndarray):
        if not data.dtype.names:
            raise TypeError(
                "Unstructured NumPy arrays have no column headers; pass a structured "
                "array, a dict mapping column names to 1-D NumPy arrays, or a CSV path."
            )
        headers = list(data.dtype.names)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in data:
                writer.writerow([_format_csv_cell(row[col]) for col in headers])
        return csv_path

    # Mapping: either scalar key-value params OR columnar dict of equal-length 1-D sequences
    if isinstance(data, Mapping):
        if not data:
            raise ValueError("Input mapping must not be empty.")
        values = list(data.values())
        if all(_is_scalar_value(v) for v in values):
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["param", "value"])
                for key, val in data.items():
                    writer.writerow([str(key), _format_csv_cell(val)])
            return csv_path

        headers = [str(k) for k in data]
        columns: list[list[Any]] = []
        n_rows: int | None = None
        for key, col_val in data.items():
            if _is_scalar_value(col_val):
                raise ValueError(
                    f"Mixed scalar and array values in mapping (column `{key}`); "
                    "either pass all scalars for key_value_params or equal-length sequences."
                )
            col_list = col_val.tolist() if isinstance(col_val, np.ndarray) else list(col_val)
            if n_rows is None:
                n_rows = len(col_list)
            elif len(col_list) != n_rows:
                raise ValueError(
                    f"Column `{key}` has length {len(col_list)}, expected {n_rows}."
                )
            columns.append(col_list)

        if not n_rows:
            raise ValueError("Tabular input contains zero rows.")

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for idx in range(n_rows):
                writer.writerow([_format_csv_cell(col[idx]) for col in columns])
        return csv_path

    # Sequence of row dictionaries
    if isinstance(data, Sequence) and len(data) > 0 and isinstance(data[0], Mapping):
        headers: list[str] = []
        seen: set[str] = set()
        for row in data:
            for key in row:
                k_str = str(key)
                if k_str not in seen:
                    seen.add(k_str)
                    headers.append(k_str)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in data:
                writer.writerow([_format_csv_cell(row.get(h)) for h in headers])
        return csv_path

    raise TypeError(
        "Unsupported input type for loanprice-cli marshaling. Pass a CSV path, "
        "dict of 1-D NumPy arrays/lists, dict of scalar parameters, list of row dicts, "
        "structured NumPy array, or pandas DataFrame."
    )


def _run_cli_json(args: Sequence[str], binary: PathLike | None = None) -> dict[str, Any]:
    """Execute ``loanprice-cli`` with ``--output`` temp file and parse JSON."""
    exe = find_binary(binary)
    with tempfile.TemporaryDirectory(prefix="loanprice_py_") as tmp_str:
        out_json = Path(tmp_str) / "output.json"
        cmd = [str(exe), *args, "--output", str(out_json)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise LoanpriceError(f"`loanprice-cli {' '.join(args)}` failed: {err_msg}")
        text = out_json.read_text(encoding="utf-8") if out_json.is_file() else proc.stdout
        return json.loads(text)


def _parse_loan_portfolio_payload(payload: dict[str, Any]) -> LoanPortfolioResult:
    est = payload["estimates"]
    loans = est["loans"]
    mc_block = est.get("first_loan_mc_raroc")
    return LoanPortfolioResult(
        loans_priced=int(est["loans_priced"]),
        mean_credit_spread_bps=float(est["mean_credit_spread_bps"]),
        aggregate_economic_capital=float(est["aggregate_economic_capital"]),
        elapsed_ms=float(payload["elapsed_ms"]),
        loan_ids=np.array([str(r["loan_id"]) for r in loans], dtype=str),
        breakeven_coupon=_col_f64(loans, "breakeven_coupon"),
        credit_spread_over_ftp_bps=_col_f64(loans, "credit_spread_over_ftp_bps"),
        economic_capital=_col_f64(loans, "economic_capital"),
        expected_loss=_col_f64(loans, "expected_loss"),
        eva_residual=_col_f64(loans, "eva_residual"),
        first_loan_mc_raroc=None if mc_block is None else RarocResult.from_json(mc_block),
        raw=payload,
    )


def estimate(
    data: TableInput,
    *,
    paths: int = 10_000,
    seed: int = 42,
    threads: int | None = None,
    ust_csv: PathLike | None = None,
    binary: PathLike | None = None,
) -> EstimateResult:
    """Run ``loanprice-cli estimate`` on any supported schema with NumPy outputs.

    Parameters
    ----------
    data:
        Existing CSV path, dict of 1-D NumPy arrays/sequences, dict of scalar
        parameters (``key_value_params``), list of row dicts, structured NumPy
        array, or pandas DataFrame.
    paths:
        Monte Carlo path count (use ``0`` on ``loan_portfolio`` for analytic-only
        parallel Basel II/III IRB pricing).
    seed:
        Deterministic 64-bit PRNG seed.
    threads:
        Optional worker thread count (defaults to all CPU threads).
    ust_csv:
        Optional U.S. Treasury CMT yield-curve CSV override.
    binary:
        Optional explicit path to ``loanprice-cli``.
    """
    with tempfile.TemporaryDirectory(prefix="loanprice_est_") as tmp_str:
        tmp_dir = Path(tmp_str)
        csv_path = _materialize_input_csv(data, tmp_dir)
        args: list[str] = [
            "estimate",
            "--input",
            str(csv_path),
            "--paths",
            str(int(paths)),
            "--seed",
            str(int(seed)),
        ]
        if threads is not None:
            args.extend(["--threads", str(int(threads))])
        if ust_csv is not None:
            args.extend(["--ust-csv", str(Path(ust_csv).expanduser())])

        payload = _run_cli_json(args, binary=binary)

    schema = str(payload["input_schema"])
    est = payload["estimates"]
    elapsed_ms = float(payload["elapsed_ms"])

    det_wf = (
        WaterfallResult.from_json(est["deterministic_waterfall"])
        if "deterministic_waterfall" in est
        else None
    )
    mc_wf = (
        MonteCarloWaterfallResult.from_json(est["monte_carlo_waterfall"])
        if "monte_carlo_waterfall" in est
        else None
    )
    raroc_a = RarocResult.from_json(est["raroc_analytic"]) if "raroc_analytic" in est else None
    raroc_mc = (
        RarocResult.from_json(est["raroc_monte_carlo"])
        if "raroc_monte_carlo" in est
        else (
            RarocResult.from_json(est["representative_bank_mc_raroc"])
            if "representative_bank_mc_raroc" in est
            else None
        )
    )
    portfolio = _parse_loan_portfolio_payload(payload) if schema == "loan_portfolio" else None

    empirical: dict[str, Any] | None = None
    if schema == "securitization_z1":
        empirical = dict(est["empirical_securitization"])
    elif schema == "ust_yield_curve":
        empirical = {
            "anchor_date": est["anchor_date"],
            "ust_tenor_count": est["ust_tenor_count"],
            "zero_rate_3m": est["zero_rate_3m"],
            "zero_rate_3y": est["zero_rate_3y"],
            "zero_rate_10y": est["zero_rate_10y"],
        }
    elif schema == "fdic_call_reports":
        empirical = {k: v for k, v in est.items() if k != "representative_bank_mc_raroc"}

    return EstimateResult(
        input_schema=schema,
        elapsed_ms=elapsed_ms,
        threads=int(payload["threads"]),
        num_paths=int(payload["num_paths"]),
        seed=int(payload["seed"]),
        raw=payload,
        deterministic_waterfall=det_wf,
        monte_carlo_waterfall=mc_wf,
        raroc_analytic=raroc_a,
        raroc_monte_carlo=raroc_mc,
        loan_portfolio=portfolio,
        empirical_summary=empirical,
    )


def price_loan_portfolio(
    loans: TableInput,
    *,
    paths: int = 0,
    seed: int = 42,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> LoanPortfolioResult:
    """Batch-price a loan portfolio under Basel II/III IRB RAROC in Rust.

    Requires columns ``drawn_principal``, ``pd``, and ``lgd`` (optional columns
    such as ``loan_id``, ``undrawn_commitment``, ``ccf``, ``funding_rate``,
    ``maturity_years``, ``amortization``, ``exposure_class``, ``hurdle_rate``,
    and ``tax_rate`` are forwarded automatically).
    """
    res = estimate(loans, paths=paths, seed=seed, threads=threads, binary=binary)
    if res.loan_portfolio is None:
        raise LoanpriceError(
            f"Expected `loan_portfolio` schema (columns drawn_principal, pd, lgd), "
            f"got `{res.input_schema}`."
        )
    return res.loan_portfolio


def raroc(
    *,
    pd: float = 0.015,
    lgd: float = 0.45,
    hurdle: float = 0.15,
    paths: int = 2_000,
    seed: int = 42,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> RarocPairResult:
    """Solve analytic Basel II/III IRB and stochastic MC RAROC hurdle coupons."""
    args: list[str] = [
        "raroc",
        "--pd",
        repr(float(pd)),
        "--lgd",
        repr(float(lgd)),
        "--hurdle",
        repr(float(hurdle)),
        "--paths",
        str(int(paths)),
        "--seed",
        str(int(seed)),
    ]
    if threads is not None:
        args.extend(["--threads", str(int(threads))])
    payload = _run_cli_json(args, binary=binary)
    return RarocPairResult(
        elapsed_ms=float(payload["elapsed_ms"]),
        analytic=RarocResult.from_json(payload["analytic"]),
        monte_carlo=RarocResult.from_json(payload["monte_carlo"]),
        raw=payload,
    )


def waterfall(
    *,
    index_rate: float = 0.045,
    ust_csv: PathLike | None = None,
    binary: PathLike | None = None,
) -> WaterfallResult:
    """Run the deterministic $500M 6-tranche CLO/RMBS waterfall in Rust."""
    args: list[str] = ["waterfall", "--index-rate", repr(float(index_rate))]
    if ust_csv is not None:
        args.extend(["--ust-csv", str(Path(ust_csv).expanduser())])
    payload = _run_cli_json(args, binary=binary)
    return WaterfallResult.from_json(payload, raw=payload)


def monte_carlo(
    *,
    paths: int = 1_000,
    seed: int = 42,
    threads: int | None = None,
    ust_csv: PathLike | None = None,
    binary: PathLike | None = None,
) -> MonteCarloWaterfallResult:
    """Run multi-core stochastic Hull-White 1F CLO/RMBS OAS simulation in Rust."""
    args: list[str] = ["monte-carlo", "--paths", str(int(paths)), "--seed", str(int(seed))]
    if threads is not None:
        args.extend(["--threads", str(int(threads))])
    if ust_csv is not None:
        args.extend(["--ust-csv", str(Path(ust_csv).expanduser())])
    payload = _run_cli_json(args, binary=binary)
    return MonteCarloWaterfallResult.from_json(
        payload["result"], elapsed_ms=float(payload["elapsed_ms"]), raw=payload
    )


def parity(
    data: TableInput,
    *,
    paths: int = 1_000,
    seed: int = 42,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> dict[str, Any]:
    """Run ``loanprice-cli parity`` and attach NumPy arrays for curve and tranches."""
    with tempfile.TemporaryDirectory(prefix="loanprice_par_") as tmp_str:
        csv_path = _materialize_input_csv(data, Path(tmp_str))
        args: list[str] = [
            "parity",
            "--input",
            str(csv_path),
            "--paths",
            str(int(paths)),
            "--seed",
            str(int(seed)),
        ]
        if threads is not None:
            args.extend(["--threads", str(int(threads))])
        payload = _run_cli_json(args, binary=binary)

    pts = payload["curve_bootstrap_parity"]["points"]
    payload["curve_arrays"] = {
        "maturity_years": _col_f64(pts, "maturity_years"),
        "zero_rate": _col_f64(pts, "zero_rate"),
        "discount_factor": _col_f64(pts, "discount_factor"),
    }
    payload["waterfall_result"] = WaterfallResult.from_json(
        {
            **payload["waterfall_summary"],
            "collateral_balance_conservation_error": payload["collateral_summary"][
                "balance_conservation_error"
            ],
            "tranches": payload["tranches"],
        }
    )
    payload["monte_carlo_result"] = MonteCarloWaterfallResult.from_json(
        payload["monte_carlo_waterfall_parity"]
    )
    return payload


def _run_example() -> None:
    """Self-contained runnable example for Economics/Finance workflows."""
    print(f"Binary: {find_binary()}")

    # 1. Batch-price corporate & SME loans from NumPy arrays
    portfolio = price_loan_portfolio(
        {
            "loan_id": ["CORP_IG", "CORP_HY", "SME_5Y"],
            "drawn_principal": np.array([10_000_000.0, 8_000_000.0, 4_000_000.0]),
            "undrawn_commitment": np.array([2_000_000.0, 1_000_000.0, 0.0]),
            "ccf": np.array([0.50, 0.50, 0.50]),
            "funding_rate": np.array([0.047, 0.047, 0.045]),
            "maturity_years": np.array([3.0, 4.0, 5.0]),
            "pd": np.array([0.015, 0.045, 0.008]),
            "lgd": np.array([0.45, 0.50, 0.35]),
            "exposure_class": ["corporate", "corporate", "sme"],
        },
        paths=0,
    )
    print(
        f"\n[1] Loan Portfolio RAROC ({portfolio.loans_priced} loans, {portfolio.elapsed_ms:.2f} ms)"
    )
    for idx in range(portfolio.loans_priced):
        print(
            f"    {portfolio.loan_ids[idx]:<8s}  coupon={portfolio.breakeven_coupon[idx]*100:6.3f}%  "
            f"spread={portfolio.credit_spread_over_ftp_bps[idx]:6.1f} bps  "
            f"EC=${portfolio.economic_capital[idx]/1e6:5.2f}M"
        )

    # 2. Deterministic CLO/RMBS waterfall + stochastic OAS
    wf = waterfall(index_rate=0.045)
    mc = monte_carlo(paths=1_000, seed=42)
    print(
        f"\n[2] $500M 6-Tranche CLO/RMBS Waterfall (call m={wf.call_executed_month}) "
        f"& 1,000-Path OAS ({mc.elapsed_ms:.2f} ms)"
    )
    for i, name in enumerate(wf.tranche_names):
        print(
            f"    {name:<6s}  WAL={wf.wal_years[i]:6.3f}y  BEY={wf.irr_bey[i]*100:6.2f}%  "
            f"ModDur={wf.modified_duration[i]:5.2f}  Z={wf.z_spread_bps[i]:7.1f}bp  "
            f"OAS={mc.oas_bps[i]:7.1f}bp"
        )

    # 3. Single-facility analytic vs. Monte Carlo RAROC
    rr = raroc(pd=0.015, lgd=0.45, hurdle=0.15, paths=2_000, seed=42)
    print(f"\n[3] Single-Loan RAROC Hurdle ({rr.elapsed_ms:.2f} ms)")
    print(
        f"    Analytic IRB : coupon={rr.analytic.breakeven_coupon*100:.4f}%  "
        f"spread={rr.analytic.credit_spread_over_ftp_bps:.1f} bps  "
        f"EC=${rr.analytic.economic_capital/1e6:.3f}M"
    )
    print(
        f"    Monte Carlo  : coupon={rr.monte_carlo.breakeven_coupon*100:.4f}%  "
        f"spread={rr.monte_carlo.credit_spread_over_ftp_bps:.1f} bps  "
        f"EC=${rr.monte_carlo.economic_capital/1e6:.3f}M  "
        f"VaR99.9=${(rr.monte_carlo.var_loss or 0.0)/1e6:.3f}M"
    )


if __name__ == "__main__":
    if "--doctest" in sys.argv[1:]:
        import doctest

        failures, attempted = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _run_example()
