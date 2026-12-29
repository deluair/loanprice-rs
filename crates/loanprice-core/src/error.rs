//! Error types and `Result` alias for `loanprice-core`.
//!
//! All public and internal library routines return `Result<T>` rather than panicking.

use std::fmt;

/// Convenience result alias using [`LoanpriceError`].
pub type Result<T> = std::result::Result<T, LoanpriceError>;

/// Structured error enumeration covering validation, linear algebra, root-finding,
/// waterfall conservation invariants, I/O, and parsing failures.
#[derive(Debug, Clone, PartialEq)]
pub enum LoanpriceError {
    /// One or more domain inputs failed validation (NaN, infinity, out-of-range, or empty).
    InvalidInput {
        /// Parameter or field name that failed validation.
        field: &'static str,
        /// Human-readable explanation of the violated invariant.
        message: String,
    },
    /// Matrix, vector, or schedule dimensions do not conform.
    DimensionMismatch {
        /// Description of the expected dimensions.
        expected: String,
        /// Description of the actual dimensions provided.
        actual: String,
    },
    /// Matrix is singular or nearly singular during linear system solution.
    SingularMatrix {
        /// Pivot index where singularity was detected.
        pivot_index: usize,
        /// Magnitude of the offending pivot element.
        pivot_value: f64,
    },
    /// Symmetric matrix failed positive-definiteness check (e.g., invalid correlation matrix).
    NotPositiveDefinite {
        /// Diagonal index where Cholesky factorization failed.
        index: usize,
        /// Non-positive Schur complement value encountered.
        value: f64,
    },
    /// Numerical instability such as non-finite intermediate values or division by zero.
    NumericalInstability {
        /// Algorithmic context where instability arose.
        context: &'static str,
        /// Detailed diagnostic message.
        message: String,
    },
    /// Iterative solver failed to converge within its iteration budget or tolerance.
    ConvergenceFailure {
        /// Name of the solver or routine (e.g., `"brent_root"`, `"solve_oas"`).
        solver: &'static str,
        /// Number of iterations executed before aborting.
        iterations: usize,
        /// Final residual magnitude.
        last_residual: f64,
    },
    /// Root-finding bracket `[a, b]` did not contain a sign change or valid domain root.
    BracketFailure {
        /// Name of the solver or routine.
        solver: &'static str,
        /// Lower bracket endpoint.
        a: f64,
        /// Upper bracket endpoint.
        b: f64,
        /// Function value at lower endpoint.
        fa: f64,
        /// Function value at upper endpoint.
        fb: f64,
    },
    /// Waterfall or collateral period cash-flow conservation invariant was violated.
    WaterfallInvariantViolation {
        /// Period index (1-based) where imbalance occurred.
        period: u32,
        /// Signed difference `sources - uses`.
        imbalance: f64,
        /// Configured absolute tolerance threshold.
        tolerance: f64,
    },
    /// Filesystem or stream I/O failure.
    IoError {
        /// Operation or file path context.
        context: String,
        /// Underlying OS/IO error message.
        message: String,
    },
    /// CSV, JSON, or numeric parsing failure.
    ParseError {
        /// Location description (e.g., line/column or field name).
        location: String,
        /// Underlying parse failure message.
        message: String,
    },
    /// Scaffolded Stage 1 API entry point scheduled for Stage 2 implementation.
    NotImplemented {
        /// Name of the unimplemented algorithm or routine.
        feature: &'static str,
    },
}

impl LoanpriceError {
    /// Construct an [`LoanpriceError::InvalidInput`] with a field label and message.
    pub fn invalid_input(field: &'static str, message: impl Into<String>) -> Self {
        Self::InvalidInput {
            field,
            message: message.into(),
        }
    }

    /// Construct an [`LoanpriceError::NotImplemented`] for scaffolded routines.
    pub fn not_implemented(feature: &'static str) -> Self {
        Self::NotImplemented { feature }
    }
}

impl fmt::Display for LoanpriceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, message } => {
                write!(f, "invalid input `{field}`: {message}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::SingularMatrix {
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "singular matrix at pivot index {pivot_index} (|pivot| = {pivot_value:.3e})"
            ),
            Self::NotPositiveDefinite { index, value } => write!(
                f,
                "matrix is not symmetric positive definite at index {index} (value = {value:.3e})"
            ),
            Self::NumericalInstability { context, message } => {
                write!(f, "numerical instability in {context}: {message}")
            }
            Self::ConvergenceFailure {
                solver,
                iterations,
                last_residual,
            } => write!(
                f,
                "solver `{solver}` failed to converge after {iterations} iterations (residual = {last_residual:.3e})"
            ),
            Self::BracketFailure {
                solver,
                a,
                b,
                fa,
                fb,
            } => write!(
                f,
                "solver `{solver}` bracket failure on [{a:.6e}, {b:.6e}]: f(a)={fa:.6e}, f(b)={fb:.6e}"
            ),
            Self::WaterfallInvariantViolation {
                period,
                imbalance,
                tolerance,
            } => write!(
                f,
                "waterfall conservation violated at period {period}: |sources - uses| = {imbalance:.3e} > {tolerance:.3e}"
            ),
            Self::IoError { context, message } => {
                write!(f, "I/O error ({context}): {message}")
            }
            Self::ParseError { location, message } => {
                write!(f, "parse error at {location}: {message}")
            }
            Self::NotImplemented { feature } => {
                write!(f, "feature `{feature}` is not yet implemented")
            }
        }
    }
}

impl std::error::Error for LoanpriceError {}

impl From<std::io::Error> for LoanpriceError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            context: "std::io".to_string(),
            message: err.to_string(),
        }
    }
}
