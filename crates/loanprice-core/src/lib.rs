//! # `loanprice-core`
//!
//! Pure base Rust (`std`-only, zero external dependencies) quantitative banking and
//! structured-credit library implementing:
//!
//! - **Collateral Pool Cash-Flow Engine** ([`collateral`]): monthly PSA/CPR prepayment,
//!   SDA/CDR default, Vasicek factor-conditioned defaults, and lag-adjusted fixed or
//!   Frye–Jacobs LGD recovery pipelines.
//! - **Multi-Tranche CLO/RMBS Waterfall Engine** ([`waterfall`]): AAA/AA/A/BBB/BB/Equity
//!   interest and principal waterfalls with exact algebraic Overcollateralization (OC) and
//!   Interest Coverage (IC) cure diversions, mezzanine PIK capitalization, turbo
//!   amortization, and clean-up / optional redemption calls.
//! - **Zero-Curve Bootstrapping & Fixed-Income Analytics** ([`curve`], [`analytics`]):
//!   US Treasury CMT par-to-zero bootstrapping, safeguarded Brent–Dekker & Newton–Brent
//!   root-finding, IFRS 9 / ASC 310-20 Effective Interest Rate (EIR) & IRR, WAL,
//!   Macaulay/Modified/Effective Duration & Convexity, Yield-to-Worst (YTW), and Z-spread.
//! - **Multi-Core Stochastic Simulation & OAS** ([`stochastic`]): 10,000-path correlated
//!   short-rate (Vasicek, CIR, Hull–White 1F), credit, and prepayment simulation via
//!   `std::thread::scope` with antithetic variates and exact Option-Adjusted Spread (OAS).
//! - **Risk-Adjusted Loan Pricing (RAROC) & EVA** ([`raroc`]): Basel II/III IRB ASRF and
//!   10,000-path Monte Carlo VaR / Expected Shortfall Economic Capital, Economic Value Added,
//!   and break-even hurdle coupon solver.
//!
//! All mathematical derivations and academic citations live in `docs/MATH_SPEC.md`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod analytics;
pub mod collateral;
pub mod curve;
pub mod error;
pub mod io;
pub mod linalg;
pub mod raroc;
pub mod rng;
pub mod stochastic;
pub mod waterfall;

pub use crate::error::{LoanpriceError, Result};
