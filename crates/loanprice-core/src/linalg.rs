//! Pure-`std` numerical linear algebra, compensated summation, online statistics,
//! high-precision Gaussian special functions, and exact finite-sample risk quantiles.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{LoanpriceError, Result};

/// Reusable scratch buffers for zero-allocation dense linear algebra routines
/// ([`lu_solve_with_workspace`], [`qr_householder_with_workspace`]).
#[derive(Debug, Clone, Default)]
pub struct DenseWorkspace {
    lu: Vec<f64>,
    rhs: Vec<f64>,
    qr_v: Vec<f64>,
    qr_dots: Vec<NeumaierAccumulator>,
    qr_scales: Vec<f64>,
}

impl DenseWorkspace {
    /// Pre-allocate reusable workspace buffers sized for dense systems up to `rows x cols`.
    pub fn with_capacity(rows: usize, cols: usize) -> Self {
        let max_sq = rows.max(cols);
        Self {
            lu: Vec::with_capacity(max_sq * max_sq),
            rhs: Vec::with_capacity(max_sq),
            qr_v: Vec::with_capacity(rows),
            qr_dots: Vec::with_capacity(cols),
            qr_scales: Vec::with_capacity(cols),
        }
    }
}

/// Cache-blocked/tiled matrix multiplication micro-kernel (`C = A * B`, row-major).
///
/// Uses `MC=64, KC=64, NC=64` L1/L2 tiling and a `4x4` register-tiled FMA-friendly
/// accumulator (`c += a * b` so LLVM fuses to `vfmadd` when `+fma` is enabled and avoids
/// slow libm `fma()` fallback on baseline x86-64 targets).
fn matmul_tiled_raw(a: &[f64], b: &[f64], out: &mut [f64], m: usize, k_len: usize, n: usize) {
    out.fill(0.0);

    // Small-matrix fast path avoids tiling loop overhead.
    if m < 16 && n < 16 && k_len < 16 {
        for i in 0..m {
            let a_row = &a[i * k_len..(i + 1) * k_len];
            let c_row = &mut out[i * n..(i + 1) * n];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = &b[k * n..(k + 1) * n];
                axpy_unrolled4_raw(c_row, aik, b_row);
            }
        }
        return;
    }

    const MC: usize = 64;
    const KC: usize = 64;
    const NC: usize = 64;

    let mut ii = 0;
    while ii < m {
        let i_end = (ii + MC).min(m);
        let mut kk = 0;
        while kk < k_len {
            let k_end = (kk + KC).min(k_len);
            let mut jj = 0;
            while jj < n {
                let j_end = (jj + NC).min(n);

                // 4x4 register-tiled body
                let mut i = ii;
                while i + 4 <= i_end {
                    let mut j = jj;
                    while j + 4 <= j_end {
                        let c0 = i * n + j;
                        let c1 = (i + 1) * n + j;
                        let c2 = (i + 2) * n + j;
                        let c3 = (i + 3) * n + j;

                        let mut t00 = out[c0];
                        let mut t01 = out[c0 + 1];
                        let mut t02 = out[c0 + 2];
                        let mut t03 = out[c0 + 3];

                        let mut t10 = out[c1];
                        let mut t11 = out[c1 + 1];
                        let mut t12 = out[c1 + 2];
                        let mut t13 = out[c1 + 3];

                        let mut t20 = out[c2];
                        let mut t21 = out[c2 + 1];
                        let mut t22 = out[c2 + 2];
                        let mut t23 = out[c2 + 3];

                        let mut t30 = out[c3];
                        let mut t31 = out[c3 + 1];
                        let mut t32 = out[c3 + 2];
                        let mut t33 = out[c3 + 3];

                        for k in kk..k_end {
                            let b_idx = k * n + j;
                            let b0 = b[b_idx];
                            let b1 = b[b_idx + 1];
                            let b2 = b[b_idx + 2];
                            let b3 = b[b_idx + 3];

                            let a0 = a[i * k_len + k];
                            t00 += a0 * b0;
                            t01 += a0 * b1;
                            t02 += a0 * b2;
                            t03 += a0 * b3;

                            let a1 = a[(i + 1) * k_len + k];
                            t10 += a1 * b0;
                            t11 += a1 * b1;
                            t12 += a1 * b2;
                            t13 += a1 * b3;

                            let a2 = a[(i + 2) * k_len + k];
                            t20 += a2 * b0;
                            t21 += a2 * b1;
                            t22 += a2 * b2;
                            t23 += a2 * b3;

                            let a3 = a[(i + 3) * k_len + k];
                            t30 += a3 * b0;
                            t31 += a3 * b1;
                            t32 += a3 * b2;
                            t33 += a3 * b3;
                        }

                        out[c0] = t00;
                        out[c0 + 1] = t01;
                        out[c0 + 2] = t02;
                        out[c0 + 3] = t03;

                        out[c1] = t10;
                        out[c1 + 1] = t11;
                        out[c1 + 2] = t12;
                        out[c1 + 3] = t13;

                        out[c2] = t20;
                        out[c2 + 1] = t21;
                        out[c2 + 2] = t22;
                        out[c2 + 3] = t23;

                        out[c3] = t30;
                        out[c3 + 1] = t31;
                        out[c3 + 2] = t32;
                        out[c3 + 3] = t33;

                        j += 4;
                    }
                    // Remaining columns j..j_end for the 4-row strip
                    for ir in i..(i + 4) {
                        for k in kk..k_end {
                            let aik = a[ir * k_len + k];
                            if aik == 0.0 {
                                continue;
                            }
                            let b_row = &b[k * n + j..k * n + j_end];
                            let c_row = &mut out[ir * n + j..ir * n + j_end];
                            for (cv, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                                *cv += aik * bv;
                            }
                        }
                    }
                    i += 4;
                }
                // Remaining rows i..i_end
                for ir in i..i_end {
                    let c_row = &mut out[ir * n + jj..ir * n + j_end];
                    for k in kk..k_end {
                        let aik = a[ir * k_len + k];
                        if aik == 0.0 {
                            continue;
                        }
                        let b_row = &b[k * n + jj..k * n + j_end];
                        axpy_unrolled4_raw(c_row, aik, b_row);
                    }
                }

                jj += NC;
            }
            kk += KC;
        }
        ii += MC;
    }
}

/// Row-major dense matrix of IEEE-754 `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Construct a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(LoanpriceError::invalid_input(
                "matrix_shape",
                format!("matrix dimensions must be positive, got {rows}x{cols}"),
            ));
        }
        let len = rows.checked_mul(cols).ok_or_else(|| {
            LoanpriceError::invalid_input("matrix_shape", "matrix element count overflow")
        })?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    /// Construct a `rows x cols` matrix from row-major values, rejecting non-finite entries.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(LoanpriceError::invalid_input(
                "matrix_shape",
                format!("matrix dimensions must be positive, got {rows}x{cols}"),
            ));
        }
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            LoanpriceError::invalid_input("matrix_shape", "matrix element count overflow")
        })?;
        if data.len() != expected {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("{rows}x{cols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(LoanpriceError::invalid_input(
                "matrix_data",
                "matrix contains NaN or infinite entry",
            ));
        }
        Ok(Self { rows, cols, data })
    }

    /// Construct an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.set(i, i, 1.0)?;
        }
        Ok(m)
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Underlying contiguous row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Checked element lookup at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("index in 0..{} x 0..{}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Checked element mutation at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(LoanpriceError::invalid_input(
                "matrix_value",
                "matrix element must be finite",
            ));
        }
        if row >= self.rows || col >= self.cols {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("index in 0..{} x 0..{}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Matrix-vector product `self * x` using compensated dot products.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.rows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    /// Matrix-vector product writing directly into a caller-provided slice `out` (zero allocation).
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("vector of length {}", self.cols),
                actual: format!("vector of length {}", x.len()),
            });
        }
        if out.len() != self.rows {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("output buffer of length {}", self.rows),
                actual: format!("output buffer of length {}", out.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(LoanpriceError::invalid_input(
                "x",
                "matvec input vector contains NaN or infinite entry",
            ));
        }
        for (r, slot) in out.iter_mut().enumerate() {
            let row_start = r * self.cols;
            let row_slice = &self.data[row_start..row_start + self.cols];
            *slot = dot_unrolled4_raw(row_slice, x);
        }
        Ok(())
    }

    /// Matrix-matrix product `self * rhs` using a cache-blocked `64x64x64` tiled `4x4`
    /// register-accumulated kernel with zero transpose allocation.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let mut out = Self::zeros(self.rows, rhs.cols)?;
        self.matmul_into(rhs, &mut out.data)?;
        Ok(out)
    }

    /// Matrix-matrix product `self * rhs` writing directly into a caller-provided row-major
    /// buffer `out` (zero heap allocation).
    pub fn matmul_into(&self, rhs: &Self, out: &mut [f64]) -> Result<()> {
        if self.cols != rhs.rows {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("rhs with {} rows", self.cols),
                actual: format!("rhs with {} rows", rhs.rows),
            });
        }
        let expected_out = self.rows.checked_mul(rhs.cols).ok_or_else(|| {
            LoanpriceError::invalid_input("matrix_shape", "output matrix element count overflow")
        })?;
        if out.len() != expected_out {
            return Err(LoanpriceError::DimensionMismatch {
                expected: format!("output buffer of length {expected_out}"),
                actual: format!("output buffer of length {}", out.len()),
            });
        }
        matmul_tiled_raw(&self.data, &rhs.data, out, self.rows, self.cols, rhs.cols);
        Ok(())
    }

    /// Matrix transpose `self^T`.
    pub fn transpose(&self) -> Result<Self> {
        let mut out = Self::zeros(self.cols, self.rows)?;
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        Ok(out)
    }

    /// Infinity norm `max_i sum_j |A_{ij}|`.
    pub fn inf_norm(&self) -> f64 {
        let mut max_row = 0.0_f64;
        for i in 0..self.rows {
            let mut sum = 0.0_f64;
            let row_offset = i * self.cols;
            for j in 0..self.cols {
                sum += self.data[row_offset + j].abs();
            }
            if sum > max_row {
                max_row = sum;
            }
        }
        max_row
    }
}

/// Compute the lower-triangular Cholesky factor `L` such that `A = L * L^T`.
///
/// Validates symmetry within `1e-12` and strict positive definiteness (`L_ii^2 > 1e-15`).
pub fn cholesky_lower(a: &Matrix) -> Result<Matrix> {
    if a.rows() != a.cols() {
        return Err(LoanpriceError::DimensionMismatch {
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    let n = a.rows();
    let a_data = a.as_slice();
    for i in 0..n {
        for j in (i + 1)..n {
            let aij = a_data[i * n + j];
            let aji = a_data[j * n + i];
            if (aij - aji).abs() > 1e-12 * (1.0 + aij.abs().max(aji.abs())) {
                return Err(LoanpriceError::invalid_input(
                    "matrix",
                    format!("matrix is not symmetric at ({i},{j}): {aij} vs {aji}"),
                ));
            }
        }
    }

    let mut max_diag = 0.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(a_data[i * n + i].abs());
    }
    let diag_tol = 1e-15 * max_diag;

    let mut l = Matrix::zeros(n, n)?;
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut acc = NeumaierAccumulator::new();
            for k in 0..j {
                acc.add(l.data[row_i + k] * l.data[row_j + k]);
            }
            let diff = a_data[row_i + j] - acc.sum();
            if i == j {
                if !diff.is_finite() || diff <= 0.0 || diff <= diag_tol {
                    return Err(LoanpriceError::NotPositiveDefinite {
                        index: i,
                        value: diff,
                    });
                }
                l.data[row_i + j] = diff.sqrt();
            } else {
                let diag = l.data[row_j + j];
                l.data[row_i + j] = diff / diag;
            }
        }
    }
    Ok(l)
}

/// Solve the dense linear system `A x = b` via LU factorization with partial pivoting.
pub fn lu_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let mut ws = DenseWorkspace::with_capacity(a.rows(), a.cols());
    let mut x = vec![0.0; a.rows()];
    lu_solve_with_workspace(a, b, &mut ws, &mut x)?;
    Ok(x)
}

/// Solve the dense linear system `A x = b` via LU factorization with partial pivoting,
/// reusing `ws` and writing directly into `x_out` (zero inner-loop allocations).
pub fn lu_solve_with_workspace(
    a: &Matrix,
    b: &[f64],
    ws: &mut DenseWorkspace,
    x_out: &mut [f64],
) -> Result<()> {
    if a.rows() != a.cols() {
        return Err(LoanpriceError::DimensionMismatch {
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    let n = a.rows();
    if b.len() != n {
        return Err(LoanpriceError::DimensionMismatch {
            expected: format!("rhs length {n}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    if x_out.len() != n {
        return Err(LoanpriceError::DimensionMismatch {
            expected: format!("x_out length {n}"),
            actual: format!("x_out length {}", x_out.len()),
        });
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "rhs",
            "right-hand side contains non-finite value",
        ));
    }

    ws.lu.clear();
    ws.lu.extend_from_slice(a.as_slice());
    ws.rhs.clear();
    ws.rhs.extend_from_slice(b);
    let lu = &mut ws.lu;
    let rhs = &mut ws.rhs;

    let scale = a.inf_norm();
    if !scale.is_finite() || scale == 0.0 {
        return Err(LoanpriceError::SingularMatrix {
            pivot_index: 0,
            pivot_value: 0.0,
        });
    }
    let pivot_tol = 1e-14 * scale;

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_abs = lu[k * n + k].abs();
        for r in (k + 1)..n {
            let val = lu[r * n + k].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs <= pivot_tol {
            return Err(LoanpriceError::SingularMatrix {
                pivot_index: k,
                pivot_value: max_abs,
            });
        }
        if pivot_row != k {
            for c in k..n {
                lu.swap(k * n + c, pivot_row * n + c);
            }
            rhs.swap(k, pivot_row);
        }
        let pivot = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / pivot;
            lu[i * n + k] = factor;
            let (head, tail) = lu.split_at_mut(i * n);
            let pivot_slice = &head[k * n + (k + 1)..k * n + n];
            let target_slice = &mut tail[(k + 1)..n];
            axpy_unrolled4_raw(target_slice, -factor, pivot_slice);
            rhs[i] -= factor * rhs[k];
        }
    }

    for i in (0..n).rev() {
        let mut acc = NeumaierAccumulator::new();
        for j in (i + 1)..n {
            acc.add(lu[i * n + j] * x_out[j]);
        }
        let diag = lu[i * n + i];
        let val = (rhs[i] - acc.sum()) / diag;
        if !val.is_finite() {
            return Err(LoanpriceError::NumericalInstability {
                context: "lu_solve",
                message: format!("non-finite solution entry at index {i}"),
            });
        }
        x_out[i] = val;
    }
    Ok(())
}

/// Neumaier (1974) improved Kahan compensated floating-point accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NeumaierAccumulator {
    sum: f64,
    compensation: f64,
}

impl NeumaierAccumulator {
    /// Create a zero-initialized compensated accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Add one value with Neumaier error compensation.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Merge another accumulator into `self`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.compensation);
    }

    /// Return the compensated total.
    #[inline]
    pub fn sum(&self) -> f64 {
        self.sum + self.compensation
    }

    /// Compensated difference `self - other` preserving sub-ULP accuracy when
    /// `self` and `other` are large and nearly equal (Sterbenz exact cancellation).
    #[inline]
    pub fn diff(&self, other: Self) -> f64 {
        let mut acc = Self::new();
        acc.add(self.sum - other.sum);
        acc.add(self.compensation);
        acc.add(-other.compensation);
        acc.sum()
    }
}

/// One-pass Welford (1962) / Chan–Golub–LeVeque (1979) streaming statistics
/// with exact Bessel (`N - 1`) degrees-of-freedom variance and parallel merge support.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WelfordStats {
    count: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl Default for WelfordStats {
    fn default() -> Self {
        Self::new()
    }
}

impl WelfordStats {
    /// Initialize an empty streaming statistics accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Push a single finite observation.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Exact parallel merge of two independent [`WelfordStats`] accumulators.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other;
            return;
        }
        let n_a = self.count as f64;
        let n_b = other.count as f64;
        let n_ab = n_a + n_b;
        let delta = other.mean - self.mean;
        self.mean += delta * (n_b / n_ab);
        self.m2 += other.m2 + delta * delta * (n_a * n_b / n_ab);
        self.count += other.count;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
    }

    /// Number of observations accumulated.
    #[inline]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Sample arithmetic mean.
    #[inline]
    pub fn mean(&self) -> f64 {
        self.mean
    }

    /// Unbiased sample variance using exact Bessel degrees of freedom (`N - 1`).
    /// Returns `0.0` when `count < 2`.
    #[inline]
    pub fn sample_variance(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            (self.m2 / ((self.count - 1) as f64)).max(0.0)
        }
    }

    /// Unbiased sample standard deviation (`sqrt(sample_variance)`).
    #[inline]
    pub fn sample_std_dev(&self) -> f64 {
        self.sample_variance().sqrt()
    }

    /// Standard error of the sample mean (`s / sqrt(N)`).
    #[inline]
    pub fn std_error(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            self.sample_std_dev() / (self.count as f64).sqrt()
        }
    }

    /// Minimum observed value (`f64::INFINITY` if empty).
    #[inline]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// Maximum observed value (`f64::NEG_INFINITY` if empty).
    #[inline]
    pub const fn max(&self) -> f64 {
        self.max
    }
}

/// Numerically stable `log(sum_i exp(v_i))`.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "values",
            "log_sum_exp requires at least one element",
        ));
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return Err(LoanpriceError::invalid_input(
                "values",
                "log_sum_exp input must be finite",
            ));
        }
        if v > max_v {
            max_v = v;
        }
    }
    let mut acc = NeumaierAccumulator::new();
    for &v in values {
        acc.add((v - max_v).exp());
    }
    Ok(max_v + acc.sum().ln())
}

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Clenshaw evaluation of a Chebyshev series `sum_{j=0}^{N-1} c_j T_j(u)` with `u in [-1, 1]`.
#[inline]
fn eval_chebyshev_clenshaw<const N: usize>(coeffs: &[f64; N], u: f64) -> f64 {
    let t2 = 2.0 * u;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut j = N - 1;
    while j >= 1 {
        let b0 = t2 * b1 - b2 + coeffs[j];
        b2 = b1;
        b1 = b0;
        j -= 1;
    }
    u * b1 - b2 + coeffs[0]
}

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)` for `x >= 0`
/// using loop-free Chebyshev Clenshaw expansions on `[0.0, 4.0]` (99.994% of standard normal draws,
/// verified against `scipy.special.erfcx`) and exact Laplace continued fraction on `(4.0, inf)`.
#[inline]
fn erfcx_cheb(x: f64) -> f64 {
    const ERFCX_C1: [f64; 19] = [
        0.5806860754007735,
        -0.3222702542077243,
        0.07683088455779495,
        -0.01634904123634433,
        0.0031767680033552015,
        -0.0005722479111716083,
        9.6597415286483e-05,
        -1.540386159678962e-05,
        2.3350447699270396e-06,
        -3.381703917244338e-07,
        4.6981646000488516e-08,
        -6.282816454229514e-09,
        8.110870571667156e-10,
        -1.0133160976977251e-10,
        1.2277377944700984e-11,
        -1.446153138760421e-12,
        1.6631725236792541e-13,
        -1.8593314022932883e-14,
        1.977949967555871e-15,
    ];
    const ERFCX_C2: [f64; 19] = [
        0.21084514886877034,
        -0.08875911965092473,
        0.017795683113772238,
        -0.0034178095059801523,
        0.0006315843285274429,
        -0.000112696492883684,
        1.9474094087353723e-05,
        -3.2669199870590625e-06,
        5.331651926737971e-07,
        -8.480266249455999e-08,
        1.3166285824752882e-08,
        -1.998125340623976e-09,
        2.967695767493245e-10,
        -4.3184718958705635e-11,
        6.162745752310397e-12,
        -8.635007913382926e-13,
        1.1901152578050904e-13,
        -1.6053678854102838e-14,
        2.0776509168067482e-15,
    ];
    if x <= 1.5 {
        let u = x * (4.0 / 3.0) - 1.0;
        eval_chebyshev_clenshaw(&ERFCX_C1, u)
    } else if x <= 4.0 {
        let u = x * 0.8 - 2.2;
        eval_chebyshev_clenshaw(&ERFCX_C2, u)
    } else {
        erfcx_laplace_tail_cold(x)
    }
}

/// Exact modified Lentz Laplace continued fraction for `erfcx(x)` at `x > 4.0`.
#[cold]
#[inline(never)]
fn erfcx_laplace_tail_cold(x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const INV_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI * 0.5;
    let mut f = x;
    let mut c = f;
    let mut d = 0.0_f64;
    let mut k = 1_u32;
    while k < 100 {
        let a_k = 0.5 * (k as f64);
        d = x + a_k * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = x + a_k / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= 1e-16 {
            break;
        }
        k += 1;
    }
    INV_SQRT_PI / f
}

/// Complementary error function `erfc(x)` accurate to full IEEE-754 precision via loop-free
/// piecewise Chebyshev Clenshaw evaluation of the scaled `erfcx(x)` function.
#[inline]
pub fn erfc_exact(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc_exact(-x);
    }
    if x == 0.0 {
        return 1.0;
    }
    if x > 27.5 {
        return 0.0;
    }
    ((-x * x).exp() * erfcx_cheb(x)).max(0.0)
}

/// Standard normal cumulative distribution function `Phi(x)` accurate to `< 1e-14`
/// across the full double-precision range, including extreme credit tails (`x = +/- 8`).
#[inline]
pub fn normal_cdf(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 - 0.5 * erfc_exact(x * FRAC_1_SQRT_2)
    } else {
        0.5 * erfc_exact(-x * FRAC_1_SQRT_2)
    }
}

/// Standard normal inverse CDF `Phi^{-1}(p)` for `p in (0, 1)`, achieving `< 1e-15`
/// residual accuracy via Abramowitz-Stegun 26.2.23 initial estimate plus Halley refinement.
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "p",
            format!("normal_inv_cdf requires p in (0, 1), got {p}"),
        ));
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }

    // Solve in lower tail q = min(p, 1 - p) <= 0.5 for exact tail symmetry (no 1 - Phi cancellation).
    let upper = p > 0.5;
    let q = if upper { 1.0 - p } else { p };

    // Abramowitz & Stegun 26.2.23 rational approximation for z = -Phi^{-1}(q) > 0 (max error 4.5e-4).
    let t = (-2.0 * q.ln()).sqrt();
    let num = 2.515517 + t * (0.802853 + t * 0.010328);
    let den = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308));
    let mut z = t - num / den; // positive magnitude: Phi(-z) == q

    // Halley iterations on g(z) = 0.5 * erfc(z / sqrt(2)) - q = 0.
    // g'(z) = -phi(z), g''(z) = z * phi(z) => g'' / (2 g') = -z / 2,
    // so z_{n+1} = z_n - u / (1 - (g''/(2 g')) u) = z_n - u / (1 + 0.5 * z * u).
    for _ in 0..6 {
        let tail = 0.5 * erfc_exact(z * FRAC_1_SQRT_2);
        let err = tail - q;
        let pdf = normal_pdf(z);
        if pdf <= 0.0 {
            break;
        }
        let u = err / (-pdf); // Newton step: z_new = z - u
        let step = u / (1.0 + 0.5 * z * u);
        z -= step;
        if step.abs() <= f64::EPSILON * (1.0 + z.abs()) {
            break;
        }
    }

    Ok(if upper { z } else { -z })
}

/// Compute the Type-7 (Hyndman & Fan 1996) linearly interpolated empirical quantile at `alpha in [0, 1]`.
///
/// Sorts `samples` in place after rejecting empty slices or non-finite values.
pub fn empirical_quantile(samples: &mut [f64], alpha: f64) -> Result<f64> {
    if samples.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "samples",
            "empirical_quantile requires at least one sample",
        ));
    }
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(LoanpriceError::invalid_input(
            "alpha",
            format!("quantile level must lie in [0, 1], got {alpha}"),
        ));
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "samples",
            "samples contain NaN or infinity",
        ));
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    if n == 1 {
        return Ok(samples[0]);
    }
    let h = alpha * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let g = h - (lo as f64);
    Ok((1.0 - g) * samples[lo] + g * samples[hi])
}

/// Compute empirical Value-at-Risk (`VaR_alpha`) and exact coherent finite-sample
/// Expected Shortfall (`ES_alpha`, Acerbi & Tasche 2002) for a loss sample at `alpha in (0, 1)`.
pub fn var_and_expected_shortfall(losses: &[f64], alpha: f64) -> Result<(f64, f64)> {
    if losses.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "losses",
            "var_and_expected_shortfall requires at least one observation",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "alpha",
            format!("confidence level alpha must lie in (0, 1), got {alpha}"),
        ));
    }
    if losses.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "losses",
            "losses contain NaN or infinity",
        ));
    }

    let mut sorted = losses.to_vec();
    sorted.sort_by(f64::total_cmp);
    var_and_expected_shortfall_presorted(&sorted, alpha)
}

/// Compute empirical Value-at-Risk (`VaR_alpha`) and coherent finite-sample Expected Shortfall
/// (`ES_alpha`) reusing a caller-owned `scratch` buffer (zero heap allocations when pre-sized).
pub fn var_and_expected_shortfall_with_scratch(
    losses: &[f64],
    scratch: &mut Vec<f64>,
    alpha: f64,
) -> Result<(f64, f64)> {
    if losses.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "losses",
            "var_and_expected_shortfall requires at least one observation",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(LoanpriceError::invalid_input(
            "alpha",
            format!("confidence level alpha must lie in (0, 1), got {alpha}"),
        ));
    }
    if losses.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "losses",
            "losses contain NaN or infinity",
        ));
    }
    scratch.clear();
    scratch.extend_from_slice(losses);
    scratch.sort_by(f64::total_cmp);
    var_and_expected_shortfall_presorted(scratch, alpha)
}

/// Compute empirical `VaR_alpha` and exact Acerbi–Tasche `ES_alpha` on an already ascending-sorted slice.
pub(crate) fn var_and_expected_shortfall_presorted(
    sorted: &[f64],
    alpha: f64,
) -> Result<(f64, f64)> {
    let n = sorted.len();

    // Type-7 VaR
    let var = if n == 1 {
        sorted[0]
    } else {
        let h = alpha * ((n - 1) as f64);
        let lo = (h.floor() as usize).min(n - 1);
        let hi = (lo + 1).min(n - 1);
        let g = h - (lo as f64);
        (1.0 - g) * sorted[lo] + g * sorted[hi]
    };

    // Exact finite-sample Expected Shortfall (Acerbi & Tasche 2002):
    // ES_alpha = [ (m + 1 - alpha*N) * L_(m+1) + sum_{i=m+2..N} L_(i) ] / (N * (1 - alpha))
    let nf = n as f64;
    let alpha_n = alpha * nf;
    let m = (alpha_n.floor() as usize).min(n - 1);
    let boundary_weight = ((m + 1) as f64) - alpha_n;
    let mut acc = NeumaierAccumulator::new();
    acc.add(boundary_weight * sorted[m]);
    for &v in &sorted[(m + 1)..n] {
        acc.add(v);
    }
    let tail_mass = nf * (1.0 - alpha);
    let es = acc.sum() / tail_mass;

    Ok((var, es))
}

/// 4x-unrolled inner dot product `sum_i a[i] * b[i]` enabling auto-vectorization on AVX2 and NEON
/// while preserving deterministic IEEE-754 pairwise lane reduction.
pub fn dot_product_unrolled4(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(LoanpriceError::DimensionMismatch {
            expected: format!("equal slice lengths ({})", a.len()),
            actual: format!("length {}", b.len()),
        });
    }
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "dot_product_unrolled4",
            "input slices must contain only finite f64 values",
        ));
    }
    Ok(dot_unrolled4_raw(a, b))
}

/// Unchecked-length 4x-unrolled inner dot product on equal-length slices.
#[inline]
pub(crate) fn dot_unrolled4_raw(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }

    let mut tail = 0.0_f64;
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        tail += av * bv;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// 4x-unrolled slice reduction `sum_i values[i]` enabling SIMD lane parallelism on AVX2 and NEON.
#[inline]
pub fn sum_unrolled4(values: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let (chunks, rem) = values.as_chunks::<4>();
    for c in chunks {
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
    }

    let mut tail = 0.0_f64;
    for &v in rem {
        tail += v;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// 4x-unrolled SAXPY/DAXPY `y[i] += alpha * x[i]` on equal-length slices.
#[inline]
pub(crate) fn axpy_unrolled4_raw(y: &mut [f64], alpha: f64, x: &[f64]) {
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    for (cy, cx) in y_chunks.iter_mut().zip(x_chunks.iter()) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (yv, &xv) in y_rem.iter_mut().zip(x_rem.iter()) {
        *yv += alpha * xv;
    }
}

/// Compensated sum of a floating-point slice via Neumaier (1974) summation.
#[inline]
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut acc = NeumaierAccumulator::new();
    for &v in values {
        acc.add(v);
    }
    acc.sum()
}

/// Compute the full Householder QR factorization `A = Q * R` for an `m x n` matrix (`m >= n`),
/// where `Q` is `m x m` orthogonal and `R` is `m x n` upper triangular.
pub fn qr_householder(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let mut ws = DenseWorkspace::with_capacity(a.rows(), a.cols());
    qr_householder_with_workspace(a, &mut ws)
}

/// Compute the full Householder QR factorization `A = Q * R` using row-major cache-friendly
/// loops, 4x-unrolled AXPY updates, and reusable scratch buffers in `ws`.
pub fn qr_householder_with_workspace(
    a: &Matrix,
    ws: &mut DenseWorkspace,
) -> Result<(Matrix, Matrix)> {
    let m = a.rows();
    let n = a.cols();
    if m < n {
        return Err(LoanpriceError::DimensionMismatch {
            expected: format!("rows >= cols (m >= n), got {m}x{n}"),
            actual: format!("{m}x{n}"),
        });
    }
    let mut r = a.clone();
    let mut q = Matrix::identity(m)?;
    ws.qr_v.clear();
    ws.qr_v.resize(m, 0.0);
    ws.qr_dots.clear();
    ws.qr_dots.resize(n, NeumaierAccumulator::new());
    ws.qr_scales.clear();
    ws.qr_scales.resize(n, 0.0);
    let v = &mut ws.qr_v;
    let dots = &mut ws.qr_dots;
    let scales = &mut ws.qr_scales;

    for k in 0..n {
        // LAPACK-style column scaling eliminates overflow at ~1e154 and underflow at ~1e-154.
        let mut col_max = 0.0_f64;
        for i in k..m {
            let abs_v = r.data[i * n + k].abs();
            if abs_v > col_max {
                col_max = abs_v;
            }
        }
        if col_max == 0.0 {
            continue;
        }
        let mut norm_sq = NeumaierAccumulator::new();
        for i in k..m {
            let s = r.data[i * n + k] / col_max;
            norm_sq.add(s * s);
        }
        let norm_scaled = norm_sq.sum().sqrt();
        if norm_scaled == 0.0 {
            continue;
        }
        let s_kk = r.data[k * n + k] / col_max;
        let sign = if s_kk >= 0.0 { 1.0 } else { -1.0 };
        let u0 = s_kk + sign * norm_scaled;

        v[k] = 1.0;
        let mut v_norm_sq = NeumaierAccumulator::new();
        v_norm_sq.add(1.0);
        for (i, slot) in v.iter_mut().enumerate().skip(k + 1) {
            let vi = (r.data[i * n + k] / col_max) / u0;
            *slot = vi;
            v_norm_sq.add(vi * vi);
        }
        let beta = 2.0 / v_norm_sq.sum();

        // Row-major left application H = I - beta * v * v^T to R[k..m, k..n]
        let width = n - k;
        dots[..width].fill(NeumaierAccumulator::new());
        for (i, &vi) in v.iter().enumerate().skip(k) {
            let r_row = &r.data[i * n + k..i * n + n];
            for (acc, &rv) in dots[..width].iter_mut().zip(r_row.iter()) {
                acc.add(vi * rv);
            }
        }
        for (sc, acc) in scales[..width].iter_mut().zip(dots[..width].iter()) {
            *sc = beta * acc.sum();
        }
        for (i, &vi) in v.iter().enumerate().skip(k) {
            let r_row = &mut r.data[i * n + k..i * n + n];
            axpy_unrolled4_raw(r_row, -vi, &scales[..width]);
        }
        // Clean numerical sub-diagonal dust in column k
        for i in (k + 1)..m {
            r.data[i * n + k] = 0.0;
        }

        // Accumulate Q <- Q * H (apply from the right to columns k..m of Q)
        for i in 0..m {
            let q_row = &mut q.data[i * m..(i + 1) * m];
            let dot = dot_unrolled4_raw(&q_row[k..m], &v[k..m]);
            let scale = beta * dot;
            axpy_unrolled4_raw(&mut q_row[k..m], -scale, &v[k..m]);
        }
    }

    Ok((q, r))
}

/// Solve the full-rank linear least-squares problem `min_x ||A x - b||_2` via Householder QR.
pub fn qr_solve_least_squares(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let m = a.rows();
    let n = a.cols();
    if b.len() != m {
        return Err(LoanpriceError::DimensionMismatch {
            expected: format!("rhs length {m}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(LoanpriceError::invalid_input(
            "rhs",
            "right-hand side contains non-finite value",
        ));
    }
    let (q, r) = qr_householder(a)?;
    let qt = q.transpose()?;
    let qtb = qt.matvec(b)?;
    let scale = a.inf_norm();
    if !scale.is_finite() || scale == 0.0 {
        return Err(LoanpriceError::SingularMatrix {
            pivot_index: 0,
            pivot_value: 0.0,
        });
    }
    let tol = 1e-13 * scale;

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let diag = r.get(i, i)?;
        if !diag.is_finite() || diag.abs() <= tol {
            return Err(LoanpriceError::SingularMatrix {
                pivot_index: i,
                pivot_value: diag.abs(),
            });
        }
        let mut acc = NeumaierAccumulator::new();
        for (j, &xj) in x.iter().enumerate().skip(i + 1) {
            acc.add(r.get(i, j)? * xj);
        }
        x[i] = (qtb[i] - acc.sum()) / diag;
    }
    Ok(x)
}

/// Compute all eigenvalues (sorted descending) and orthonormal eigenvectors `V` of a real
/// symmetric matrix `A` (`A = V * diag(lambda) * V^T`) using cyclic Jacobi rotations.
pub fn jacobi_eigen_symmetric(
    a: &Matrix,
    tol: f64,
    max_sweeps: usize,
) -> Result<(Vec<f64>, Matrix)> {
    if a.rows() != a.cols() {
        return Err(LoanpriceError::DimensionMismatch {
            expected: "square symmetric matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    if !tol.is_finite() || tol <= 0.0 || max_sweeps == 0 {
        return Err(LoanpriceError::invalid_input(
            "jacobi",
            "tol must be positive finite and max_sweeps > 0",
        ));
    }
    let n = a.rows();
    for i in 0..n {
        for j in (i + 1)..n {
            let aij = a.get(i, j)?;
            let aji = a.get(j, i)?;
            if (aij - aji).abs() > 1e-12 * (1.0 + aij.abs().max(aji.abs())) {
                return Err(LoanpriceError::invalid_input(
                    "matrix",
                    format!("matrix is not symmetric at ({i},{j}): {aij} vs {aji}"),
                ));
            }
        }
    }

    let mut d = a.as_slice().to_vec();
    let mut v = Matrix::identity(n)?;
    let scale = a.inf_norm();
    if scale == 0.0 {
        return Ok((vec![0.0; n], v));
    }
    let stop_tol = tol * scale;

    let mut converged = false;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= stop_tol {
            converged = true;
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq == 0.0 || apq.abs() <= stop_tol * 0.1 {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = (1.0 / (tau.abs() + tau.hypot(1.0))).copysign(tau);
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d[p * n + p] = app - t * apq;
                d[q * n + q] = aqq + t * apq;
                d[p * n + q] = 0.0;
                d[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = d[r * n + p];
                    let arq = d[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    d[r * n + p] = new_rp;
                    d[p * n + r] = new_rp;
                    d[r * n + q] = new_rq;
                    d[q * n + r] = new_rq;
                }

                for r in 0..n {
                    let base = r * n;
                    let vrp = v.data[base + p];
                    let vrq = v.data[base + q];
                    v.data[base + p] = c * vrp - s * vrq;
                    v.data[base + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    if !converged {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(d[p * n + q].abs());
            }
        }
        return Err(LoanpriceError::ConvergenceFailure {
            solver: "jacobi_eigen_symmetric",
            iterations: max_sweeps,
            last_residual: max_off,
        });
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j * n + j].total_cmp(&d[i * n + i]));

    let mut eigenvals = Vec::with_capacity(n);
    let mut eigenvecs = Matrix::zeros(n, n)?;
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvals.push(d[old_col * n + old_col]);
        for row in 0..n {
            eigenvecs.set(row, new_col, v.get(row, old_col)?)?;
        }
    }
    Ok((eigenvals, eigenvecs))
}

/// Natural logarithm of the Gamma function `ln Gamma(x)` for `x > 0` via Lanczos approximation
/// (`g = 7`, 9 coefficients; accuracy `< 2e-15`).
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "x",
            format!("ln_gamma requires finite x > 0, got {x}"),
        ));
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let reflected = ln_gamma(1.0 - x)?;
        let sin_term = (PI * x).sin();
        return Ok(PI.ln() - sin_term.ln() - reflected);
    }
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + (i as f64));
    }
    let t = z + 7.5;
    Ok(0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + acc.ln())
}

/// Lower regularized incomplete gamma function `P(a, x) = (1/Gamma(a)) int_0^x t^{a-1} e^{-t} dt`
/// for `a > 0, x >= 0` accurate to `< 1e-14`.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(LoanpriceError::invalid_input(
            "regularized_gamma_p",
            format!("requires finite a > 0 and x >= 0, got a={a}, x={x}"),
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let gln = ln_gamma(a)?;
    let max_iter = (500 + (20.0 * a.sqrt().ceil()) as usize).min(50_000);
    if x < a + 1.0 {
        // Series representation for P(a, x)
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..max_iter {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                let res = sum * (-x + a * x.ln() - gln).exp();
                return Ok(res.clamp(0.0, 1.0));
            }
        }
        Err(LoanpriceError::ConvergenceFailure {
            solver: "regularized_gamma_p_series",
            iterations: max_iter,
            last_residual: term.abs(),
        })
    } else {
        // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=max_iter {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                let q = (-x + a * x.ln() - gln).exp() * h;
                return Ok((1.0 - q).clamp(0.0, 1.0));
            }
        }
        Err(LoanpriceError::ConvergenceFailure {
            solver: "regularized_gamma_p_cf",
            iterations: max_iter,
            last_residual: 1.0,
        })
    }
}

/// Compute `ln(Gamma(a + 0.5) / Gamma(a))` without subtractive cancellation for large `a`.
#[inline]
fn ln_gamma_ratio_half(a: f64) -> Result<f64> {
    if a >= 500.0 {
        let inv_a = 1.0 / a;
        let inv_a2 = inv_a * inv_a;
        let inv_a3 = inv_a2 * inv_a;
        let inv_a5 = inv_a3 * inv_a2;
        Ok(0.5 * a.ln() - 0.125 * inv_a + inv_a3 / 192.0 - inv_a5 / 640.0)
    } else {
        Ok(ln_gamma(a + 0.5)? - ln_gamma(a)?)
    }
}

/// Regularized incomplete beta function `I_x(a, b)` taking both `x` and `one_minus_x = 1 - x`
/// explicitly to eliminate subtractive cancellation when `x` is close to `1.0` (e.g. large `df` Student-t).
fn regularized_incomplete_beta_pair(x: f64, one_minus_x: f64, a: f64, b: f64) -> Result<f64> {
    if x == 0.0 {
        return Ok(0.0);
    }
    if one_minus_x == 0.0 || x == 1.0 {
        return Ok(1.0);
    }
    let ln_gamma_diff = if (b - 0.5).abs() == 0.0 {
        ln_gamma_ratio_half(a)? - ln_gamma(b)?
    } else if (a - 0.5).abs() == 0.0 {
        ln_gamma_ratio_half(b)? - ln_gamma(a)?
    } else {
        ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)?
    };
    let ln_x = if one_minus_x < 0.5 {
        (-one_minus_x).ln_1p()
    } else {
        x.ln()
    };
    let ln_1mx = if x < 0.5 {
        (-x).ln_1p()
    } else {
        one_minus_x.ln()
    };
    let ln_bt = ln_gamma_diff + a * ln_x + b * ln_1mx;
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        let cf = beta_continued_fraction(x, a, b)?;
        Ok((bt * cf / a).clamp(0.0, 1.0))
    } else {
        let cf = beta_continued_fraction(one_minus_x, b, a)?;
        Ok((1.0 - bt * cf / b).clamp(0.0, 1.0))
    }
}

/// Regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0`, `b > 0`,
/// evaluated via Lentz continued fraction to `< 1e-13` precision.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite()
        || !(0.0..=1.0).contains(&x)
        || !a.is_finite()
        || a <= 0.0
        || !b.is_finite()
        || b <= 0.0
    {
        return Err(LoanpriceError::invalid_input(
            "regularized_incomplete_beta",
            format!("requires x in [0, 1], a > 0, b > 0; got x={x}, a={a}, b={b}"),
        ));
    }
    regularized_incomplete_beta_pair(x, 1.0 - x, a, b)
}

fn beta_continued_fraction(x: f64, a: f64, b: f64) -> Result<f64> {
    const TINY: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=2000 {
        let fm = m as f64;
        let m2 = 2.0 * fm;
        let aa_even = fm * (b - fm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            return Ok(h);
        }
    }
    Err(LoanpriceError::ConvergenceFailure {
        solver: "beta_continued_fraction",
        iterations: 2000,
        last_residual: 1.0,
    })
}

/// Chi-squared cumulative distribution function `P(X <= x)` for `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "chi2_cdf",
            format!("requires finite x and df > 0, got x={x}, df={df}"),
        ));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Student-t cumulative distribution function `P(T <= t)` for `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "student_t_cdf",
            format!("requires finite t and df > 0, got t={t}, df={df}"),
        ));
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let t2 = t * t;
    let denom = df + t2;
    let x = df / denom;
    let one_minus_x = t2 / denom;
    let ib = regularized_incomplete_beta_pair(x, one_minus_x, 0.5 * df, 0.5)?;
    if t > 0.0 {
        Ok((1.0 - 0.5 * ib).clamp(0.0, 1.0))
    } else {
        Ok((0.5 * ib).clamp(0.0, 1.0))
    }
}

/// Student-t inverse CDF (quantile function) for `p in (0, 1)` and `df > 0`, accurate to `< 1e-12`
/// across both central probabilities and extreme heavy tails (`q -> 0`, small `df`).
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "student_t_inv_cdf",
            format!("requires p in (0, 1) and df > 0, got p={p}, df={df}"),
        ));
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }

    // Solve directly in tail probability q = min(p, 1 - p) in (0, 0.5) with S(x) = 0.5 * I_{df/(df+x^2)}(df/2, 1/2)
    // to eliminate 1 - p cancellation completely.
    let upper = p > 0.5;
    let q = if upper { 1.0 - p } else { p };
    let ln_q = q.ln();
    let ln_norm = ln_gamma_ratio_half(0.5 * df)? - 0.5 * (df * PI).ln();

    let eval_tail = |x: f64| -> Result<f64> {
        let x2 = x * x;
        let denom = df + x2;
        let z = df / denom;
        let one_minus_z = x2 / denom;
        Ok(0.5 * regularized_incomplete_beta_pair(z, one_minus_z, 0.5 * df, 0.5)?)
    };

    // Bracket [lo, hi] with S(lo) > q >= S(hi)
    let mut lo = 0.0_f64;
    // Use exact lower-tail symmetry -Phi^{-1}(q) rather than Phi^{-1}(1 - q),
    // preventing 1.0 - q == 1.0 underflow when q <= 1e-17.
    let z_norm = (-normal_inv_cdf(q)?).max(1.0);
    // Exact asymptotic heavy-tail estimate: S(x) ~ (C / df) * x^(-df) with ln C = ln_norm + ((df+1)/2)*ln(df).
    let asymp = ((ln_norm + 0.5 * (df + 1.0) * df.ln() - (df * q).ln()) / df).exp();
    let mut hi = z_norm.max(if asymp.is_finite() && asymp > 0.0 {
        asymp.min(1e120)
    } else {
        1.0
    });
    while eval_tail(hi)? > q {
        lo = hi;
        hi *= 2.0;
        if !hi.is_finite() || hi > 1e150 {
            return Err(LoanpriceError::BracketFailure {
                solver: "student_t_inv_cdf",
                a: lo,
                b: hi,
                fa: eval_tail(lo)? - q,
                fb: -q,
            });
        }
    }

    let mut x = if lo > 0.0 { (lo * hi).sqrt() } else { 0.5 * hi };
    let mut last_rel = 1.0_f64;
    for _ in 0..120 {
        let tail = eval_tail(x)?;
        let diff = tail - q;
        last_rel = diff.abs() / q;
        if last_rel <= 1e-13 {
            return Ok(if upper { x } else { -x });
        }
        if diff > 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        // Solve h(x) = ln(S(x)) - ln(q) = 0 using h'(x) = -pdf(x) / S(x)
        let ln_pdf = ln_norm - 0.5 * (df + 1.0) * (x * x / df).ln_1p();
        let next = if tail > 0.0 {
            let h_val = tail.ln() - ln_q;
            let slope = -(ln_pdf - tail.ln()).exp();
            if slope.is_finite() && slope.abs() > 1e-300 {
                let cand = x - h_val / slope;
                if cand.is_finite() && cand > lo && cand < hi {
                    cand
                } else if lo > 0.0 && hi / lo > 4.0 {
                    (lo * hi).sqrt()
                } else {
                    0.5 * (lo + hi)
                }
            } else if lo > 0.0 && hi / lo > 4.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-14 * (1.0 + x.abs()) {
            return Ok(if upper { next } else { -next });
        }
        x = next;
    }
    Err(LoanpriceError::ConvergenceFailure {
        solver: "student_t_inv_cdf",
        iterations: 120,
        last_residual: last_rel,
    })
}

/// Snedecor's F cumulative distribution function `P(F <= x)` for `df1 > 0, df2 > 0`.
pub fn f_dist_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() || !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "f_dist_cdf",
            format!("requires finite x, df1 > 0, df2 > 0; got x={x}, df1={df1}, df2={df2}"),
        ));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let num = df1 * x;
    let z = num / (num + df2);
    regularized_incomplete_beta(z, 0.5 * df1, 0.5 * df2)
}

/// Standard bivariate normal CDF `P(X <= x, Y <= y)` with correlation `rho in [-1, 1]`,
/// computed to `< 1e-13` precision via Genz (2004) Gauss–Legendre quadrature.
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    if !x.is_finite() || !y.is_finite() || !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(LoanpriceError::invalid_input(
            "bivariate_normal_cdf",
            format!("requires finite x, y and rho in [-1, 1], got x={x}, y={y}, rho={rho}"),
        ));
    }
    if rho == 0.0 {
        return Ok(normal_cdf(x) * normal_cdf(y));
    }
    if rho >= 1.0 - 1e-15 {
        return Ok(normal_cdf(x.min(y)));
    }
    if rho <= -1.0 + 1e-15 {
        return Ok((normal_cdf(x) + normal_cdf(y) - 1.0).max(0.0));
    }

    // 20-point Gauss-Legendre positive nodes and weights on [0, 1] (symmetric on [-1, 1])
    const GL_X: [f64; 10] = [
        0.076_526_521_133_497_33,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_56,
        0.510_867_001_950_827_1,
        0.636_053_680_726_515,
        0.746_331_906_460_150_8,
        0.839_116_971_822_218_8,
        0.912_234_428_251_326,
        0.963_971_927_277_913_8,
        0.993_128_599_185_094_9,
    ];
    const GL_W: [f64; 10] = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_75,
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_06,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_12,
    ];

    // Standard upper-tail convention: BVN_upper(h, k, r) = P(X >= h, Y >= k) = P(-X <= -h, -Y <= -k)
    // So P(X <= x, Y <= y) = BVN_upper(-x, -y, rho).
    let h = -x;
    let k = -y;
    let hk = h * k;
    let mut bvn = 0.0_f64;

    if rho.abs() < 0.925 {
        let hs = 0.5 * (h * h + k * k);
        let asr = rho.asin();
        for i in 0..10 {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let sn = (0.5 * asr * (sign * GL_X[i] + 1.0)).sin();
                bvn += GL_W[i] * ((sn * hk - hs) / (1.0 - sn * sn)).exp();
            }
        }
        bvn = bvn * asr / (4.0 * PI) + normal_cdf(-h) * normal_cdf(-k);
    } else {
        let h_eff = h;
        let mut k_eff = k;
        let mut hk_eff = hk;
        if rho < 0.0 {
            k_eff = -k_eff;
            hk_eff = -hk_eff;
        }
        let ass = (1.0 - rho) * (1.0 + rho);
        let a = ass.sqrt();
        let bs = (h_eff - k_eff) * (h_eff - k_eff);
        let c = (4.0 - hk_eff) / 8.0;
        let d = (12.0 - hk_eff) / 16.0;
        let asr = -(bs / ass + hk_eff) / 2.0;
        if asr > -100.0 {
            bvn = a
                * asr.exp()
                * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0);
        }
        if -hk_eff < 100.0 {
            let b = bs.sqrt();
            bvn -= (-0.5 * hk_eff).exp()
                * (2.0 * PI).sqrt()
                * normal_cdf(-b / a)
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        let half_a = 0.5 * a;
        for i in 0..10 {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let xs = (half_a * (sign * GL_X[i] + 1.0)).powi(2);
                let rs = (1.0 - xs).sqrt();
                let asr_i = -(bs / xs + hk_eff) / 2.0;
                if asr_i > -100.0 {
                    bvn += half_a
                        * GL_W[i]
                        * asr_i.exp()
                        * ((-hk_eff * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs
                            - (1.0 + c * xs * (1.0 + d * xs)));
                }
            }
        }
        bvn = -bvn / (2.0 * PI);
        if rho > 0.0 {
            bvn += normal_cdf(-h_eff.max(k_eff));
        } else {
            bvn = -bvn;
            if k_eff > h_eff {
                // When both h_eff and k_eff are positive, evaluate via lower-tail symmetry
                // Phi(-h) - Phi(-k) to avoid catastrophic cancellation near 1.0.
                if h_eff > 0.0 {
                    bvn += normal_cdf(-h_eff) - normal_cdf(-k_eff);
                } else {
                    bvn += normal_cdf(k_eff) - normal_cdf(h_eff);
                }
            }
        }
    }

    Ok(bvn.clamp(0.0, 1.0))
}
