//! Pure-`std` deterministic pseudorandom number generation (`SplitMix64`, `Xoshiro256PlusPlus`)
//! with stream-splittable per-path seeding, polar Box–Muller standard normals, and
//! Cholesky-correlated multivariate Gaussian draws.

use crate::error::{LoanpriceError, Result};
use crate::linalg::{cholesky_lower, log_sum_exp, Matrix};

/// Golden-ratio odd Weyl constant for deterministic per-path seed decorrelation.
const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64 generator used solely for deterministic seed expansion and per-path stream splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a new [`SplitMix64`] stream from a 64-bit seed.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance state and return the next uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN_GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Xoshiro256++ (Blackman & Vigna 2021) 256-bit state PRNG in pure `std`.
///
/// Period `2^256 - 1`; passes BigCrush and PractRand; supports deterministic
/// independent per-path initialization so single-thread and `std::thread::scope`
/// multi-core Monte Carlo runs produce bit-for-bit identical realizations.
#[derive(Debug, Clone, PartialEq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Seed a generator from a 64-bit master seed via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = GOLDEN_GAMMA;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Deterministically derive an independent per-path PRNG stream from `(master_seed, path_id)`.
    ///
    /// Guarantees identical path sequences regardless of thread count or work chunking.
    pub fn for_path(master_seed: u64, path_id: u64) -> Self {
        let mixed = master_seed ^ path_id.wrapping_mul(GOLDEN_GAMMA);
        let mut sm = SplitMix64::new(mixed);
        // Run one extra mixing step to thoroughly decorrelate adjacent path IDs.
        let _ = sm.next_u64();
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = GOLDEN_GAMMA;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generate the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generate a uniform `f64` strictly inside `(0, 1)` with 53 bits of precision.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        // Map top 53 bits onto (0.5 / 2^53, 1 - 0.5 / 2^53) so ln(u) never hits -inf.
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generate a standard normal variate `Z ~ N(0, 1)` via Marsaglia polar Box–Muller.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        loop {
            let u1 = 2.0 * self.next_open01() - 1.0;
            let u2 = 2.0 * self.next_open01() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(u2 * scale);
                return u1 * scale;
            }
        }
    }

    /// Fill `out` with independent standard normal variates `Z ~ N(0, I)`.
    pub fn fill_standard_normals(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_standard_normal();
        }
    }

    /// Sample an exponential variate with rate `lambda > 0` (mean `1 / lambda`).
    pub fn next_exponential(&mut self, rate: f64) -> Result<f64> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "rate",
                format!("exponential rate must be finite and positive, got {rate}"),
            ));
        }
        Ok(-self.next_open01().ln() / rate)
    }

    /// Sample a Gamma(`shape`, `scale`) variate via Marsaglia–Tsang (2000) rejection sampling.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        sample_gamma(self, shape, scale)
    }

    /// Sample a Beta(`alpha`, `beta`) variate in `[0, 1]` using log-space Gamma draws
    /// (immune to underflow and `0/0 = NaN` even for tiny `alpha, beta << 1`).
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        sample_beta(self, alpha, beta)
    }

    /// Sample a Dirichlet(`alphas`) probability vector summing to `1.0` via log-sum-exp normalization.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        sample_dirichlet(self, alphas)
    }

    /// Sample a Student-t variate with `df > 0` degrees of freedom using log-space chi-squared scaling.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        sample_student_t(self, df)
    }
}

/// Xoshiro256** (Blackman & Vigna 2021) 256-bit state PRNG in pure `std`.
///
/// Offers stream-splittable per-path seeding and full Normal/Gamma/Beta/Dirichlet/Student-t
/// sampling for reproducible Monte Carlo and bootstrap simulations.
#[derive(Debug, Clone, PartialEq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Seed a generator from a 64-bit master seed via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = GOLDEN_GAMMA;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Deterministically derive an independent per-path PRNG stream from `(master_seed, path_id)`.
    pub fn for_path(master_seed: u64, path_id: u64) -> Self {
        let mixed = master_seed ^ path_id.wrapping_mul(GOLDEN_GAMMA);
        let mut sm = SplitMix64::new(mixed);
        let _ = sm.next_u64();
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = GOLDEN_GAMMA;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generate the next 64-bit unsigned integer using the `xoshiro256**` scrambler.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generate a uniform `f64` strictly inside `(0, 1)` with 53 bits of precision.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generate a standard normal variate `Z ~ N(0, 1)` via Marsaglia polar Box–Muller.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        loop {
            let u1 = 2.0 * self.next_open01() - 1.0;
            let u2 = 2.0 * self.next_open01() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(u2 * scale);
                return u1 * scale;
            }
        }
    }

    /// Fill `out` with independent standard normal variates `Z ~ N(0, I)`.
    pub fn fill_standard_normals(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_standard_normal();
        }
    }

    /// Sample an exponential variate with rate `lambda > 0`.
    pub fn next_exponential(&mut self, rate: f64) -> Result<f64> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "rate",
                format!("exponential rate must be finite and positive, got {rate}"),
            ));
        }
        Ok(-self.next_open01().ln() / rate)
    }

    /// Sample a Gamma(`shape`, `scale`) variate via Marsaglia–Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        sample_gamma(self, shape, scale)
    }

    /// Sample a Beta(`alpha`, `beta`) variate in `[0, 1]` using log-space Gamma draws.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        sample_beta(self, alpha, beta)
    }

    /// Sample a Dirichlet(`alphas`) probability vector summing to `1.0` via log-sum-exp normalization.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        sample_dirichlet(self, alphas)
    }

    /// Sample a Student-t variate with `df > 0` degrees of freedom using log-space chi-squared scaling.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        sample_student_t(self, df)
    }
}

trait RngDistCore {
    fn open01(&mut self) -> f64;
    fn std_normal(&mut self) -> f64;
}

impl RngDistCore for Xoshiro256PlusPlus {
    #[inline]
    fn open01(&mut self) -> f64 {
        self.next_open01()
    }
    #[inline]
    fn std_normal(&mut self) -> f64 {
        self.next_standard_normal()
    }
}

impl RngDistCore for Xoshiro256StarStar {
    #[inline]
    fn open01(&mut self) -> f64 {
        self.next_open01()
    }
    #[inline]
    fn std_normal(&mut self) -> f64 {
        self.next_standard_normal()
    }
}

fn sample_gamma_ge1<R: RngDistCore>(rng: &mut R, a: f64) -> f64 {
    let d = a - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let z = rng.std_normal();
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = rng.open01();
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 {
            return d * v3;
        }
        if u.ln() < 0.5 * z2 + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
}

fn sample_ln_gamma<R: RngDistCore>(rng: &mut R, shape: f64, scale: f64) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "gamma",
            format!("Gamma requires finite shape > 0 and scale > 0, got ({shape}, {scale})"),
        ));
    }
    if shape < 1.0 {
        let base = sample_gamma_ge1(rng, shape + 1.0);
        Ok(base.ln() + scale.ln() + rng.open01().ln() / shape)
    } else {
        let base = sample_gamma_ge1(rng, shape);
        Ok(base.ln() + scale.ln())
    }
}

fn sample_gamma<R: RngDistCore>(rng: &mut R, shape: f64, scale: f64) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "gamma",
            format!("Gamma requires finite shape > 0 and scale > 0, got ({shape}, {scale})"),
        ));
    }
    if shape < 1.0 {
        let ln_g = sample_ln_gamma(rng, shape, scale)?;
        Ok(ln_g.exp())
    } else {
        Ok(sample_gamma_ge1(rng, shape) * scale)
    }
}

fn sample_beta<R: RngDistCore>(rng: &mut R, alpha: f64, beta: f64) -> Result<f64> {
    let lg1 = sample_ln_gamma(rng, alpha, 1.0)?;
    let lg2 = sample_ln_gamma(rng, beta, 1.0)?;
    let val = if lg1 >= lg2 {
        1.0 / (1.0 + (lg2 - lg1).exp())
    } else {
        let e = (lg1 - lg2).exp();
        e / (1.0 + e)
    };
    Ok(val.clamp(0.0, 1.0))
}

fn sample_dirichlet<R: RngDistCore>(rng: &mut R, alphas: &[f64]) -> Result<Vec<f64>> {
    if alphas.is_empty() {
        return Err(LoanpriceError::invalid_input(
            "alphas",
            "Dirichlet requires at least one concentration parameter",
        ));
    }
    let mut ln_draws = Vec::with_capacity(alphas.len());
    for &a in alphas {
        ln_draws.push(sample_ln_gamma(rng, a, 1.0)?);
    }
    let lse = log_sum_exp(&ln_draws)?;
    Ok(ln_draws.into_iter().map(|lg| (lg - lse).exp()).collect())
}

fn sample_student_t<R: RngDistCore>(rng: &mut R, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(LoanpriceError::invalid_input(
            "df",
            format!("Student-t df must be finite and positive, got {df}"),
        ));
    }
    let z = rng.std_normal();
    let ln_chi2 = sample_ln_gamma(rng, 0.5 * df, 2.0)?;
    let ln_scale = -0.5 * (ln_chi2 - df.ln());
    let val = z * ln_scale.exp();
    if !val.is_finite() {
        return Err(LoanpriceError::NumericalInstability {
            context: "next_student_t",
            message: format!("Student-t draw overflowed IEEE-754 f64 range for df={df}"),
        });
    }
    Ok(val)
}

/// Correlated multivariate normal generator backed by a lower-triangular Cholesky factor `L`
/// such that `L * L^T = Sigma`.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelatedNormalSampler {
    dim: usize,
    cholesky_l: Matrix,
}

impl CorrelatedNormalSampler {
    /// Construct a sampler from a symmetric positive-definite covariance or correlation matrix.
    pub fn from_covariance(sigma: &Matrix) -> Result<Self> {
        let cholesky_l = cholesky_lower(sigma)?;
        Ok(Self {
            dim: cholesky_l.rows(),
            cholesky_l,
        })
    }

    /// Construct a 3-factor unit-variance correlation sampler for
    /// `(short_rate, systematic_credit, prepayment)` innovations.
    pub fn from_three_factor_corr(
        corr_rate_credit: f64,
        corr_rate_prepay: f64,
        corr_credit_prepay: f64,
    ) -> Result<Self> {
        for (name, val) in [
            ("corr_rate_credit", corr_rate_credit),
            ("corr_rate_prepay", corr_rate_prepay),
            ("corr_credit_prepay", corr_credit_prepay),
        ] {
            if !val.is_finite() || !(-1.0..=1.0).contains(&val) {
                return Err(LoanpriceError::invalid_input(
                    name,
                    format!("correlation must lie in [-1, 1], got {val}"),
                ));
            }
        }
        let sigma = Matrix::from_row_major(
            3,
            3,
            vec![
                1.0,
                corr_rate_credit,
                corr_rate_prepay,
                corr_rate_credit,
                1.0,
                corr_credit_prepay,
                corr_rate_prepay,
                corr_credit_prepay,
                1.0,
            ],
        )?;
        Self::from_covariance(&sigma)
    }

    /// Factor dimensionality.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Reference to the lower-triangular Cholesky factor `L`.
    #[inline]
    pub fn cholesky_factor(&self) -> &Matrix {
        &self.cholesky_l
    }

    /// Transform an independent standard normal draw `z` into a correlated draw `L * z`.
    pub fn correlate(&self, z: &[f64]) -> Result<Vec<f64>> {
        self.cholesky_l.matvec(z)
    }

    /// Draw a single correlated multivariate normal vector from `rng`.
    pub fn sample(&self, rng: &mut Xoshiro256PlusPlus) -> Result<Vec<f64>> {
        let mut z = vec![0.0; self.dim];
        rng.fill_standard_normals(&mut z);
        self.correlate(&z)
    }

    /// Draw an antithetic pair `(L * z, -L * z)` from `rng`.
    pub fn sample_antithetic_pair(
        &self,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let pos = self.sample(rng)?;
        let neg = pos.iter().map(|&v| -v).collect();
        Ok((pos, neg))
    }
}
