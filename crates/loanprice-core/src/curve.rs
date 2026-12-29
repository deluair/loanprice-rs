//! Risk-free yield curve representation, interpolation, and US Treasury CMT
//! par-to-zero bootstrapping (see `docs/MATH_SPEC.md`, Section 4.1).

use crate::analytics::{newton_brent_root, RootSolverConfig};
use crate::error::{LoanpriceError, Result};
use crate::io::UstYieldPoint;
use crate::linalg::NeumaierAccumulator;

/// Interest rate compounding convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compounding {
    /// Continuous compounding: `D(t) = exp(-r * t)`.
    Continuous,
    /// Annual compounding: `D(t) = (1 + r)^(-t)`.
    Annual,
    /// Semi-annual bond-equivalent compounding: `D(t) = (1 + r/2)^(-2t)`.
    SemiAnnual,
    /// Monthly compounding: `D(t) = (1 + r/12)^(-12t)`.
    Monthly,
    /// Simple money-market compounding: `D(t) = 1 / (1 + r * t)`.
    Simple,
}

/// Standard fixed-income day-count fraction convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DayCountConvention {
    /// 30/360 US bond basis (standard for RMBS/ABS monthly coupons).
    Thirty360,
    /// Actual/360 (standard for SOFR/floating CLO tranches).
    Actual360,
    /// Actual/365 Fixed.
    Actual365Fixed,
    /// Actual/Actual ISDA.
    ActualActualIsda,
}

/// Term-structure interpolation scheme between bootstrapped knot maturities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationMethod {
    /// Piecewise linear interpolation on `ln D(t)` (guarantees piecewise-constant positive forwards).
    LogLinearDiscount,
    /// Piecewise linear interpolation on continuously compounded zero rates `z(t)`.
    LinearZero,
    /// Fritsch–Carlson (1980) monotone cubic Hermite interpolation on zero rates `z(t)`.
    MonotoneCubicHermite,
}

/// Single par-yield benchmark instrument quote used for zero-curve bootstrapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParYieldQuote {
    /// Maturity in years (strictly positive, e.g., `0.25`, `2.0`, `10.0`, `30.0`).
    pub maturity_years: f64,
    /// Annualized par yield as a decimal (e.g., `0.0486` for `4.86%`).
    pub par_yield: f64,
    /// Coupon payments per year (2 for semi-annual US Treasury CMT yields).
    pub frequency: u32,
}

/// Bootstrapped continuously compounded zero-rate and discount-factor term structure.
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroCurve {
    /// Strictly ascending knot maturities in years.
    pub times: Vec<f64>,
    /// Continuously compounded spot zero rates `z(t_i) = -ln(D(t_i)) / t_i`.
    pub zero_rates: Vec<f64>,
    /// Discount factors `D(t_i) = exp(-z(t_i) * t_i)`.
    pub discount_factors: Vec<f64>,
    /// Interpolation method used between knots.
    pub interpolation: InterpolationMethod,
}

impl ZeroCurve {
    /// Construct a validated [`ZeroCurve`] from knot times and continuous zero rates.
    pub fn from_zero_rates(
        times: Vec<f64>,
        zero_rates: Vec<f64>,
        interpolation: InterpolationMethod,
    ) -> Result<Self> {
        if times.is_empty() || times.len() != zero_rates.len() {
            return Err(LoanpriceError::DimensionMismatch {
                expected: "non-empty equal-length times and zero_rates".to_string(),
                actual: format!("times={}, zero_rates={}", times.len(), zero_rates.len()),
            });
        }
        let mut discount_factors = Vec::with_capacity(times.len());
        for (&t, &z) in times.iter().zip(zero_rates.iter()) {
            discount_factors.push((-z * t).exp());
        }
        let curve = Self {
            times,
            zero_rates,
            discount_factors,
            interpolation,
        };
        curve.validate()?;
        Ok(curve)
    }

    /// Construct a flat continuously compounded zero curve across `[1/12, 30]` years.
    pub fn flat(continuous_rate: f64) -> Result<Self> {
        Self::from_zero_rates(
            vec![1.0 / 12.0, 1.0, 5.0, 10.0, 30.0],
            vec![continuous_rate; 5],
            InterpolationMethod::LogLinearDiscount,
        )
    }

    /// Validate knot monotonicity, finiteness, and positive discount factors.
    pub fn validate(&self) -> Result<()> {
        if self.times.is_empty()
            || self.times.len() != self.zero_rates.len()
            || self.times.len() != self.discount_factors.len()
        {
            return Err(LoanpriceError::DimensionMismatch {
                expected: "non-empty matching curve vectors".to_string(),
                actual: format!(
                    "times={}, zero_rates={}, discount_factors={}",
                    self.times.len(),
                    self.zero_rates.len(),
                    self.discount_factors.len()
                ),
            });
        }
        let mut prev_t = 0.0_f64;
        for i in 0..self.times.len() {
            let t = self.times[i];
            let z = self.zero_rates[i];
            let d = self.discount_factors[i];
            if !t.is_finite() || t <= prev_t {
                return Err(LoanpriceError::invalid_input(
                    "times",
                    format!("curve knot times must be strictly increasing positive values (idx {i}: {t})"),
                ));
            }
            if !z.is_finite() {
                return Err(LoanpriceError::invalid_input(
                    "zero_rates",
                    format!("non-finite zero rate at index {i}"),
                ));
            }
            if !d.is_finite() || d <= 0.0 {
                return Err(LoanpriceError::invalid_input(
                    "discount_factors",
                    format!("discount factor must be strictly positive at index {i}: {d}"),
                ));
            }
            prev_t = t;
        }
        Ok(())
    }

    /// Evaluate the interpolated discount factor `D(0, t)` at maturity `t >= 0` years.
    pub fn discount_factor(&self, t: f64) -> Result<f64> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 {
            return Err(LoanpriceError::invalid_input(
                "t",
                format!("maturity must be finite and non-negative, got {t}"),
            ));
        }
        if t == 0.0 {
            return Ok(1.0);
        }
        let ln_d = self.log_discount(t);
        Ok(ln_d.exp())
    }

    /// Evaluate the continuously compounded spot zero rate `z(t)` at maturity `t > 0` years.
    pub fn zero_rate(&self, t: f64) -> Result<f64> {
        self.validate()?;
        if !t.is_finite() || t <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "t",
                format!("maturity must be finite and positive, got {t}"),
            ));
        }
        Ok(-self.log_discount(t) / t)
    }

    /// Evaluate the instantaneous forward rate `f(0, t) = -d/dt ln D(0, t)` at maturity `t > 0`.
    pub fn instantaneous_forward_rate(&self, t: f64) -> Result<f64> {
        self.validate()?;
        if !t.is_finite() || t <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "t",
                format!("maturity must be finite and positive, got {t}"),
            ));
        }
        let n = self.times.len();
        match self.interpolation {
            InterpolationMethod::LogLinearDiscount => {
                if t <= self.times[0] {
                    return Ok(self.zero_rates[0]);
                }
                if t >= self.times[n - 1] {
                    return Ok(self.zero_rates[n - 1]);
                }
                let seg = locate_segment(&self.times, t);
                let dt = self.times[seg + 1] - self.times[seg];
                let ln_d0 = self.discount_factors[seg].ln();
                let ln_d1 = self.discount_factors[seg + 1].ln();
                Ok(-(ln_d1 - ln_d0) / dt)
            }
            InterpolationMethod::LinearZero => {
                if t <= self.times[0] {
                    return Ok(self.zero_rates[0]);
                }
                if t >= self.times[n - 1] {
                    return Ok(self.zero_rates[n - 1]);
                }
                let seg = locate_segment(&self.times, t);
                let dt = self.times[seg + 1] - self.times[seg];
                let slope = (self.zero_rates[seg + 1] - self.zero_rates[seg]) / dt;
                let z = self.zero_rates[seg] + slope * (t - self.times[seg]);
                Ok(z + t * slope)
            }
            InterpolationMethod::MonotoneCubicHermite => {
                let (z, dz) = self.eval_hermite_zero_and_deriv(t);
                Ok(z + t * dz)
            }
        }
    }

    /// Evaluate the continuously compounded forward rate over `[t1, t2]` with `0 <= t1 < t2`.
    pub fn forward_rate(&self, t1: f64, t2: f64) -> Result<f64> {
        self.validate()?;
        if !t1.is_finite() || !t2.is_finite() || t1 < 0.0 || t2 <= t1 {
            return Err(LoanpriceError::invalid_input(
                "t1/t2",
                format!("require 0 <= t1 < t2, got [{t1}, {t2}]"),
            ));
        }
        let ln_d1 = if t1 == 0.0 {
            0.0
        } else {
            self.log_discount(t1)
        };
        let ln_d2 = self.log_discount(t2);
        Ok(-(ln_d2 - ln_d1) / (t2 - t1))
    }

    /// Compute monthly discount factors `D(0, k / 12)` for `k = 1..=n_months`.
    pub fn monthly_discount_factors(&self, n_months: usize) -> Result<Vec<f64>> {
        self.validate()?;
        if n_months == 0 {
            return Err(LoanpriceError::invalid_input(
                "n_months",
                "n_months must be positive",
            ));
        }
        let mut out = Vec::with_capacity(n_months);
        let hermite_slopes = if self.interpolation == InterpolationMethod::MonotoneCubicHermite {
            Some(self.compute_hermite_slopes())
        } else {
            None
        };
        let ln_dfs: Vec<f64> = if self.interpolation == InterpolationMethod::LogLinearDiscount {
            self.discount_factors.iter().map(|d| d.ln()).collect()
        } else {
            Vec::new()
        };
        for m in 1..=n_months {
            let t = (m as f64) / 12.0;
            let ln_d = self.log_discount_precomputed(t, &ln_dfs, hermite_slopes.as_deref());
            out.push(ln_d.exp());
        }
        Ok(out)
    }

    /// Precompute uniform-step forward rates `f(0, (m-1)*dt, m*dt)` for `m = 1..=horizon`
    /// with a single upfront validation and zero per-step allocations.
    pub(crate) fn precompute_forward_grid(&self, dt: f64, horizon: usize) -> Result<Vec<f64>> {
        self.validate()?;
        let hermite_slopes = if self.interpolation == InterpolationMethod::MonotoneCubicHermite {
            Some(self.compute_hermite_slopes())
        } else {
            None
        };
        let ln_dfs: Vec<f64> = if self.interpolation == InterpolationMethod::LogLinearDiscount {
            self.discount_factors.iter().map(|d| d.ln()).collect()
        } else {
            Vec::new()
        };
        let mut fwds = Vec::with_capacity(horizon);
        let mut ln_d_prev = 0.0_f64;
        for m in 1..=horizon {
            let t_cur = (m as f64) * dt;
            let ln_d_cur = self.log_discount_precomputed(t_cur, &ln_dfs, hermite_slopes.as_deref());
            fwds.push(-(ln_d_cur - ln_d_prev) / dt);
            ln_d_prev = ln_d_cur;
        }
        Ok(fwds)
    }

    /// Return a new [`ZeroCurve`] shifted in parallel by `shift_bps` basis points on zero rates.
    pub fn parallel_shift(&self, shift_bps: f64) -> Result<Self> {
        self.validate()?;
        if !shift_bps.is_finite() {
            return Err(LoanpriceError::invalid_input(
                "shift_bps",
                "parallel curve shift must be finite",
            ));
        }
        let delta = shift_bps * 1e-4;
        let shifted_zeros: Vec<f64> = self.zero_rates.iter().map(|&z| z + delta).collect();
        Self::from_zero_rates(self.times.clone(), shifted_zeros, self.interpolation)
    }

    fn log_discount(&self, t: f64) -> f64 {
        let n = self.times.len();
        match self.interpolation {
            InterpolationMethod::LogLinearDiscount => {
                if t <= self.times[0] {
                    // Anchor (0, ln D(0) = 0) -> flat short zero rate z(t_0)
                    return -self.zero_rates[0] * t;
                }
                if t >= self.times[n - 1] {
                    return -self.zero_rates[n - 1] * t;
                }
                let seg = locate_segment(&self.times, t);
                let w = (t - self.times[seg]) / (self.times[seg + 1] - self.times[seg]);
                let ln_d0 = self.discount_factors[seg].ln();
                let ln_d1 = self.discount_factors[seg + 1].ln();
                (1.0 - w) * ln_d0 + w * ln_d1
            }
            InterpolationMethod::LinearZero => {
                let z = if t <= self.times[0] {
                    self.zero_rates[0]
                } else if t >= self.times[n - 1] {
                    self.zero_rates[n - 1]
                } else {
                    let seg = locate_segment(&self.times, t);
                    let w = (t - self.times[seg]) / (self.times[seg + 1] - self.times[seg]);
                    (1.0 - w) * self.zero_rates[seg] + w * self.zero_rates[seg + 1]
                };
                -z * t
            }
            InterpolationMethod::MonotoneCubicHermite => {
                let (z, _) = self.eval_hermite_zero_and_deriv(t);
                -z * t
            }
        }
    }

    fn log_discount_precomputed(
        &self,
        t: f64,
        ln_dfs: &[f64],
        hermite_slopes: Option<&[f64]>,
    ) -> f64 {
        let n = self.times.len();
        match self.interpolation {
            InterpolationMethod::LogLinearDiscount => {
                if t <= self.times[0] {
                    return -self.zero_rates[0] * t;
                }
                if t >= self.times[n - 1] {
                    return -self.zero_rates[n - 1] * t;
                }
                let seg = locate_segment(&self.times, t);
                let w = (t - self.times[seg]) / (self.times[seg + 1] - self.times[seg]);
                (1.0 - w) * ln_dfs[seg] + w * ln_dfs[seg + 1]
            }
            InterpolationMethod::LinearZero => self.log_discount(t),
            InterpolationMethod::MonotoneCubicHermite => {
                if let Some(m) = hermite_slopes {
                    let (z, _) = self.eval_hermite_with_slopes(t, m);
                    -z * t
                } else {
                    let (z, _) = self.eval_hermite_zero_and_deriv(t);
                    -z * t
                }
            }
        }
    }

    fn compute_hermite_slopes(&self) -> Vec<f64> {
        let n = self.times.len();
        if n <= 2 {
            return vec![0.0; n];
        }
        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..(n - 1) {
            let hk = self.times[k + 1] - self.times[k];
            h.push(hk);
            delta.push((self.zero_rates[k + 1] - self.zero_rates[k]) / hk);
        }

        let mut m = vec![0.0_f64; n];
        for k in 1..(n - 1) {
            if delta[k - 1] * delta[k] > 0.0 {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                m[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
            }
        }
        let mut m0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
        if m0 * delta[0] <= 0.0 {
            m0 = 0.0;
        } else if m0.abs() > 3.0 * delta[0].abs() {
            m0 = 3.0 * delta[0];
        }
        m[0] = m0;

        let last = n - 2;
        let mut mn = ((2.0 * h[last] + h[last - 1]) * delta[last] - h[last] * delta[last - 1])
            / (h[last] + h[last - 1]);
        if mn * delta[last] <= 0.0 {
            mn = 0.0;
        } else if mn.abs() > 3.0 * delta[last].abs() {
            mn = 3.0 * delta[last];
        }
        m[n - 1] = mn;

        for k in 0..(n - 1) {
            if delta[k].abs() <= 1e-15 {
                m[k] = 0.0;
                m[k + 1] = 0.0;
            } else {
                let alpha = m[k] / delta[k];
                let beta = m[k + 1] / delta[k];
                let r2 = alpha * alpha + beta * beta;
                if r2 > 9.0 {
                    let tau = 3.0 / r2.sqrt();
                    m[k] = tau * alpha * delta[k];
                    m[k + 1] = tau * beta * delta[k];
                }
            }
        }
        m
    }

    fn eval_hermite_with_slopes(&self, t: f64, m: &[f64]) -> (f64, f64) {
        let n = self.times.len();
        if n == 1 || t <= self.times[0] {
            return (self.zero_rates[0], 0.0);
        }
        if t >= self.times[n - 1] {
            return (self.zero_rates[n - 1], 0.0);
        }
        if n == 2 {
            let slope = (self.zero_rates[1] - self.zero_rates[0]) / (self.times[1] - self.times[0]);
            let z = self.zero_rates[0] + slope * (t - self.times[0]);
            return (z, slope);
        }
        let seg = locate_segment(&self.times, t);
        let hk = self.times[seg + 1] - self.times[seg];
        let s = (t - self.times[seg]) / hk;
        let s2 = s * s;
        let s3 = s2 * s;
        let z0 = self.zero_rates[seg];
        let z1 = self.zero_rates[seg + 1];
        let m0k = m[seg];
        let m1k = m[seg + 1];

        let z = (2.0 * s3 - 3.0 * s2 + 1.0) * z0
            + (s3 - 2.0 * s2 + s) * hk * m0k
            + (-2.0 * s3 + 3.0 * s2) * z1
            + (s3 - s2) * hk * m1k;
        let dz = ((6.0 * s2 - 6.0 * s) * z0
            + (3.0 * s2 - 4.0 * s + 1.0) * hk * m0k
            + (-6.0 * s2 + 6.0 * s) * z1
            + (3.0 * s2 - 2.0 * s) * hk * m1k)
            / hk;
        (z, dz)
    }

    fn eval_hermite_zero_and_deriv(&self, t: f64) -> (f64, f64) {
        let m = self.compute_hermite_slopes();
        self.eval_hermite_with_slopes(t, &m)
    }
}

fn locate_segment(times: &[f64], t: f64) -> usize {
    let idx = times.partition_point(|&tk| tk <= t);
    idx.saturating_sub(1).min(times.len().saturating_sub(2))
}

/// Bootstrap a continuously compounded [`ZeroCurve`] from ascending par-yield quotes
/// (e.g., US Treasury CMT par rates).
pub fn bootstrap_par_curve(
    quotes: &[ParYieldQuote],
    interpolation: InterpolationMethod,
) -> Result<ZeroCurve> {
    if quotes.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "quotes",
            "at least one par yield quote is required",
        ));
    }

    let mut prev_t = 0.0_f64;
    for (i, q) in quotes.iter().enumerate() {
        if !q.maturity_years.is_finite() || q.maturity_years <= prev_t {
            return Err(LoanpriceError::invalid_input(
                "quotes",
                format!(
                    "quote maturities must be strictly increasing positive values (idx {i}: {})",
                    q.maturity_years
                ),
            ));
        }
        if q.frequency == 0 {
            return Err(LoanpriceError::invalid_input(
                "frequency",
                format!("quote frequency must be >= 1 (idx {i})"),
            ));
        }
        if !q.par_yield.is_finite() || q.par_yield <= -(f64::from(q.frequency)) {
            return Err(LoanpriceError::invalid_input(
                "par_yield",
                format!("invalid par yield at idx {i}: {}", q.par_yield),
            ));
        }
        prev_t = q.maturity_years;
    }

    let mut times: Vec<f64> = Vec::with_capacity(quotes.len());
    let mut zero_rates: Vec<f64> = Vec::with_capacity(quotes.len());
    let mut discount_factors: Vec<f64> = Vec::with_capacity(quotes.len());

    let solver_cfg = RootSolverConfig {
        tol_x: 1e-14,
        tol_f: 1e-14,
        max_iter: 100,
    };

    for q in quotes {
        let freq = f64::from(q.frequency);
        let step = 1.0 / freq;
        let t_i = q.maturity_years;
        let y_i = q.par_yield;

        let d_i = if t_i <= step + 1e-12 {
            // Zero-coupon money-market / bill region: D(t) = (1 + y/f)^(-f*t)
            (-freq * t_i * (y_i / freq).ln_1p()).exp()
        } else {
            // Generate coupon payment dates backward from t_i in decrements of step
            let mut pay_dates = Vec::new();
            let mut u = t_i;
            while u > 1e-9 {
                pay_dates.push(u);
                u -= step;
            }
            pay_dates.reverse();

            // Coupon amounts (with exact short first-stub support if t_i is not an integer multiple of step)
            let mut coupons = Vec::with_capacity(pay_dates.len());
            let mut prev_u = 0.0_f64;
            for &du in &pay_dates {
                let dt_u = du - prev_u;
                coupons.push(y_i * dt_u);
                prev_u = du;
            }
            let c_final = *coupons.last().unwrap_or(&(y_i * step));

            let t_prev = times.last().copied().unwrap_or(0.0);
            let d_prev = discount_factors.last().copied().unwrap_or(1.0);

            let mut known_pv = NeumaierAccumulator::new();
            let mut unknown_coupons: Vec<(f64, f64)> = Vec::new(); // (weight w in (0, 1), coupon)

            for (&du, &cu) in pay_dates[..pay_dates.len() - 1]
                .iter()
                .zip(coupons[..coupons.len() - 1].iter())
            {
                if du <= t_prev + 1e-12 && !times.is_empty() {
                    let partial_d = eval_log_linear_discount(&times, &discount_factors, du);
                    known_pv.add(cu * partial_d);
                } else {
                    let w = (du - t_prev) / (t_i - t_prev);
                    unknown_coupons.push((w, cu));
                }
            }

            let known_sum = known_pv.sum();
            if unknown_coupons.is_empty() {
                (1.0 - known_sum) / (1.0 + c_final)
            } else {
                // Solve g(D_i) = known_sum + sum c_u * D_prev^(1-w) * D_i^w + (1 + c_final) * D_i - 1 = 0
                let eval_g = |d: f64| -> (f64, f64) {
                    let mut f_acc = NeumaierAccumulator::new();
                    let mut df_acc = NeumaierAccumulator::new();
                    f_acc.add(known_sum - 1.0);
                    f_acc.add((1.0 + c_final) * d);
                    df_acc.add(1.0 + c_final);
                    for &(w, cu) in &unknown_coupons {
                        let base = d_prev.powf(1.0 - w);
                        let dw = d.powf(w);
                        f_acc.add(cu * base * dw);
                        df_acc.add(cu * base * w * d.powf(w - 1.0));
                    }
                    (f_acc.sum(), df_acc.sum())
                };
                let lo = 1e-15_f64;
                let mut hi = (d_prev * 2.5).max(2.0);
                while eval_g(hi).0 < 0.0 && hi < 1e100 {
                    hi *= 2.0;
                }
                let x0 = (d_prev * (-y_i * (t_i - t_prev)).exp()).clamp(lo * 10.0, hi * 0.9);
                let sol = newton_brent_root(eval_g, x0, lo, hi, solver_cfg)?;
                sol.root
            }
        };

        if !d_i.is_finite() || d_i <= 0.0 {
            return Err(LoanpriceError::NumericalInstability {
                context: "bootstrap_par_curve",
                message: format!("non-positive discount factor {d_i} at maturity {t_i}"),
            });
        }
        let z_i = -d_i.ln() / t_i;
        times.push(t_i);
        zero_rates.push(z_i);
        discount_factors.push(d_i);
    }

    let curve = ZeroCurve {
        times,
        zero_rates,
        discount_factors,
        interpolation,
    };
    curve.validate()?;
    Ok(curve)
}

fn eval_log_linear_discount(times: &[f64], discounts: &[f64], t: f64) -> f64 {
    if t <= 0.0 {
        return 1.0;
    }
    if t <= times[0] {
        let z0 = -discounts[0].ln() / times[0];
        return (-z0 * t).exp();
    }
    let last = times.len() - 1;
    if t >= times[last] {
        let zl = -discounts[last].ln() / times[last];
        return (-zl * t).exp();
    }
    let seg = locate_segment(times, t);
    let w = (t - times[seg]) / (times[seg + 1] - times[seg]);
    let ln_d0 = discounts[seg].ln();
    let ln_d1 = discounts[seg + 1].ln();
    ((1.0 - w) * ln_d0 + w * ln_d1).exp()
}

/// Convert real US Treasury CMT rows loaded from `ust_yield_curve_real.csv` into a
/// bootstrapped [`ZeroCurve`].
pub fn zero_curve_from_ust_points(
    points: &[UstYieldPoint],
    interpolation: InterpolationMethod,
) -> Result<ZeroCurve> {
    let quotes: Vec<ParYieldQuote> = points
        .iter()
        .map(|p| ParYieldQuote {
            maturity_years: p.maturity_years,
            par_yield: p.par_yield,
            frequency: 2,
        })
        .collect();
    bootstrap_par_curve(&quotes, interpolation)
}
