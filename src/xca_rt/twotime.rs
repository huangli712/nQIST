// Project : nQIST (real-time XCA)
// File    : src/xca_rt/twotime.rs
// Purpose : Two-time separable expansion of a hybridization channel on
//           the real-time grid: the general-bath route of the order-1
//           and order-2 real-time XCA kernels.
//
//           An exponential-sum reconstruction of every
//           component of a line from one sample column needs a
//           time-translation invariant bath; self-consistent
//           non-equilibrium DMFT does not provide one (after a quench
//           the Bethe bath deviates from time translation invariance at
//           the percent level). Here each component is factorized
//           where it is defined on the grid,
//
//             gtr(t_i, t_j)   = sum_q a[q][i] b[q][j],    i >= j
//             les(t_j, t_i)   = sum_q a[q][i] b[q][j],    j <= i
//             tv (t_i, tau_m) = sum_q a[q][i] b[q][j=m],  all i, m
//
//           The triangle components are fitted by a cross
//           approximation: the last `r` rows (observed over the whole
//           width) are the skeleton, the factors of the other rows
//           follow by least squares over the observed prefix. A bath
//           built from `p` exact exponentials is fitted exactly at
//           rank `p`; for a smooth bath the rank grows until the
//           maximum residual on the support is within the tolerance.
//
//           The factors come from two variants: the cross
//           approximation ([`factorize`]) and the truncated singular
//           value decomposition ([`factorize_svd`]), which reaches the
//           optimal rank of the data ([`TwoTimeLine::new_svd`]).
//
//           The solver keeps the decompositions of one step to
//           complete those of the next by its new row ([`LineCache`]):
//           the appended row is written over the conjugated right
//           singular basis, and the small coupling matrix of the old
//           singular values, the new coefficients and the out-of-span
//           remainder is decomposed to rotate both bases.

use super::{gtr_c, les_c, tv_c};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::ContourGreen;

/// Point reads of one hybridization line on the window `0..=n1` of a
/// real-time step, in the conventions of the reference NCA / OCA
/// kernels (`sgtr`, `stv`, `svt`, `sles`); implemented by
/// [`TwoTimeLine`].
pub(crate) trait RtLine {
    /// Greater `sgtr(n, j)`: `ret - les^dag` in the triangle, the
    /// equal-time contact, the Hermitian continuation out of it.
    fn gtr(&self, n: i64, j: i64) -> Complex;
    /// Mixed `stv(n, m)` (the lmix component).
    fn tv(&self, n: i64, m: i64) -> Complex;
    /// Conjugated mixed `svt(tau, t) = -sign lmix(t, ntau - tau)^dag`.
    fn vt(&self, tau: i64, t: i64) -> Complex;
    /// Lesser `sles(j, n)`: `less(j, n)` in the triangle, the
    /// Hermitian continuation out of it.
    fn les(&self, j: i64, n: i64) -> Complex;
    /// Number of separable terms of the conjugated mixed component.
    fn vt_nterms(&self) -> usize;
    /// Term `q` of the conjugated mixed component: `(profile over the
    /// Matsubara axis m = 0..=ntau, factor over t = 0..=n1)` with
    /// `vt(m, t) = sum_q factor[q][t] * profile[q][m]`.
    fn vt_term(&self, q: usize) -> (Vec<Complex>, Vec<Complex>);
}

/// Alternating-least-squares polishing sweeps of a nearly converged
/// fit.
const MAX_SWEEPS: usize = 40;
/// A rank whose residual lies within this factor of the tolerance is
/// polished instead of grown further.
const POLISH_FACTOR: f64 = 100.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Support {
    /// entry (i, j) belongs to the fit if `i >= j` (square data); the
    /// equal-time entries are not part of the residual the fits are held
    /// to: the line reads them from the data
    Lower,
    /// every entry belongs to the fit
    Full,
}

/// A masked `rows x cols` view of row-major data: entry (i, j) is
/// `data[i * cols + j]`; only the entries of the support are read.
///
/// The rows may hold `rs` entries per point and the columns `cs` (data
/// in blocks: a state per entry, a point per block of them): the
/// support is decided per point, `i / rs` against `j / cs`, and the
/// entries of one point count as one for the triangle (the equal-time
/// entries). Both are 1 for scalar data.
struct Masked<'a> {
    rows: usize,
    cols: usize,
    data: &'a [Complex],
    support: Support,
    rs: usize,
    cs: usize,
}

impl<'a> Masked<'a> {
    fn new(rows: usize, cols: usize, data: &'a [Complex], support: Support) -> Self {
        Masked::strided(rows, cols, data, support, 1, 1)
    }

    /// [`Masked::new`] with `rs` entries per row point and `cs` per
    /// column point.
    fn strided(
        rows: usize,
        cols: usize,
        data: &'a [Complex],
        support: Support,
        rs: usize,
        cs: usize,
    ) -> Self {
        Masked {
            rows,
            cols,
            data,
            support,
            rs,
            cs,
        }
    }

    /// rows of column `j` that belong to the support, as a range
    fn col_rows(&self, j: usize) -> std::ops::Range<usize> {
        match self.support {
            Support::Lower => (j / self.cs) * self.rs..self.rows,
            Support::Full => 0..self.rows,
        }
    }

    /// columns of row `i` that belong to the support, as a range
    fn row_cols(&self, i: usize) -> std::ops::Range<usize> {
        match self.support {
            Support::Lower => 0..(i / self.rs + 1) * self.cs,
            Support::Full => 0..self.cols,
        }
    }

    /// whether row `i` and column `j` sit on the same point
    #[inline]
    fn same_point(&self, i: usize, j: usize) -> bool {
        i / self.rs == j / self.cs
    }

    /// Largest magnitude on the support.
    fn max_abs(&self) -> f64 {
        let mut s = 0.0f64;
        for i in 0..self.rows {
            for j in self.row_cols(i) {
                s = s.max(self.data[i * self.cols + j].abs());
            }
        }
        s
    }

    /// Largest residual magnitude `|data - sum_q a[q][i] b[q][j]|` on
    /// the support, the equal-time entries of a triangle aside (see
    /// [`Support::Lower`]).
    fn residual(&self, a: &[Vec<Complex>], b: &[Vec<Complex>]) -> f64 {
        let mut worst = 0.0f64;
        for i in 0..self.rows {
            for j in self.row_cols(i) {
                if self.support == Support::Lower && self.same_point(i, j) {
                    continue;
                }
                let mut acc = self.data[i * self.cols + j];
                for (aq, bq) in a.iter().zip(b) {
                    acc -= aq[i] * bq[j];
                }
                worst = worst.max(acc.abs());
            }
        }
        worst
    }
}

/// A separable form `sum_q a[q][i] b[q][j]` and its maximum residual
/// on the support it was fitted to.
#[derive(Clone)]
pub(crate) struct LowRank {
    pub a: Vec<Vec<Complex>>,
    pub b: Vec<Vec<Complex>>,
    pub max_abs: f64,
}

impl LowRank {
    /// The empty form: a kernel that vanishes on its block pair.
    pub(crate) fn empty() -> LowRank {
        LowRank {
            a: Vec::new(),
            b: Vec::new(),
            max_abs: 0.0,
        }
    }

    /// The form `sum_q a[q][i] b[q][j]` whose largest residual on its
    /// support is `max_abs`.
    pub(crate) fn from_factors(
        a: Vec<Vec<Complex>>,
        b: Vec<Vec<Complex>>,
        max_abs: f64,
    ) -> LowRank {
        LowRank { a, b, max_abs }
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.a.len()
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> Complex {
        let mut acc = Complex::ZERO;
        for (a, b) in self.a.iter().zip(&self.b) {
            acc += a[i] * b[j];
        }
        acc
    }
}

/// Solve the full-rank `n x n` linear system `g x = rhs` (Gaussian
/// elimination with partial pivoting; the arguments are consumed).
fn solve(mut g: Vec<Complex>, mut rhs: Vec<Complex>, n: usize) -> Vec<Complex> {
    for k in 0..n {
        let mut p = k;
        for i in (k + 1)..n {
            if g[i * n + k].abs_sqr() > g[p * n + k].abs_sqr() {
                p = i;
            }
        }
        if p != k {
            for j in 0..n {
                g.swap(k * n + j, p * n + j);
            }
            rhs.swap(k, p);
        }
        let piv = g[k * n + k];
        if piv.abs_sqr() == 0.0 {
            rhs[k] = Complex::ZERO;
            continue;
        }
        for i in (k + 1)..n {
            let f = g[i * n + k] / piv;
            if f.abs_sqr() == 0.0 {
                continue;
            }
            for j in k..n {
                let pivot = g[k * n + j];
                g[i * n + j] -= f * pivot;
            }
            let b = rhs[k];
            rhs[i] -= f * b;
        }
    }
    let mut x = vec![Complex::ZERO; n];
    for i in (0..n).rev() {
        let mut acc = rhs[i];
        for j in (i + 1)..n {
            acc -= g[i * n + j] * x[j];
        }
        if g[i * n + i].abs_sqr() > 0.0 {
            x[i] = acc / g[i * n + i];
        }
    }
    x
}

/// Least squares `min_w sum_k |sum_q cols[q][k] w_q - rhs[k]|^2`:
/// Householder QR with at least as many equations as unknowns (a
/// deficient column gets the weight 0), otherwise the minimum-norm
/// solution of the ridge normal equations.
fn ls_solve(cols: &[&[Complex]], rhs: &[Complex]) -> Vec<Complex> {
    let (r, m) = (cols.len(), rhs.len());
    if r == 0 {
        return Vec::new();
    }
    if m >= r {
        let mut x: Vec<Vec<Complex>> = cols.iter().map(|c| c.to_vec()).collect();
        let mut d = rhs.to_vec();
        let mut v = vec![Complex::ZERO; m];
        for k in 0..r {
            let mut norm2 = 0.0f64;
            for i in k..m {
                norm2 += x[k][i].abs_sqr();
            }
            if norm2 == 0.0 {
                continue;
            }
            let norm = norm2.sqrt();
            let alpha = x[k][k];
            // x[k][k] <- -sign(alpha) * norm makes v = x - beta e_1
            let beta = if alpha.abs_sqr() == 0.0 {
                -Complex::new(norm, 0.0)
            } else {
                -alpha * (norm / alpha.abs())
            };
            v[k] = alpha - beta;
            for i in (k + 1)..m {
                v[i] = x[k][i];
                x[k][i] = Complex::ZERO;
            }
            let mut vv = 0.0f64;
            for i in k..m {
                vv += v[i].abs_sqr();
            }
            if vv == 0.0 {
                continue;
            }
            for q in k..r {
                let mut s = Complex::ZERO;
                for i in k..m {
                    s += v[i].conj() * x[q][i];
                }
                let f = Complex::new(2.0 / vv, 0.0) * s;
                for i in k..m {
                    x[q][i] -= f * v[i];
                }
            }
            let mut s = Complex::ZERO;
            for i in k..m {
                s += v[i].conj() * d[i];
            }
            let f = Complex::new(2.0 / vv, 0.0) * s;
            for i in k..m {
                d[i] -= f * v[i];
            }
            x[k][k] = beta;
        }
        let mut w = vec![Complex::ZERO; r];
        for k in (0..r).rev() {
            if x[k][k].abs_sqr() == 0.0 {
                continue;
            }
            let mut acc = d[k];
            for j in (k + 1)..r {
                acc -= x[j][k] * w[j];
            }
            w[k] = acc / x[k][k];
        }
        return w;
    }
    // underdetermined: ridge normal equations
    let mut g = vec![Complex::ZERO; r * r];
    let mut rr = vec![Complex::ZERO; r];
    for k in 0..m {
        for p in 0..r {
            let cp = cols[p][k].conj();
            for q in 0..r {
                g[p * r + q] += cp * cols[q][k];
            }
            rr[p] += cp * rhs[k];
        }
    }
    let mut trace = 0.0f64;
    for q in 0..r {
        trace += g[q * r + q].re;
    }
    let ridge = 1.0e-12 * trace / r as f64 + 1.0e-300;
    for q in 0..r {
        g[q * r + q] += Complex::new(ridge, 0.0);
    }
    solve(g, rr, r)
}

/// One alternating-least-squares sweep: every column factor, then
/// every row factor.
fn als_sweep(m: &Masked, a: &mut [Vec<Complex>], b: &mut [Vec<Complex>]) {
    let r = a.len();
    if r == 0 {
        return;
    }
    for j in 0..m.cols {
        let rows = m.col_rows(j);
        let design: Vec<&[Complex]> = a.iter().map(|c| &c[rows.clone()]).collect();
        let rhs: Vec<Complex> = rows.clone().map(|i| m.data[i * m.cols + j]).collect();
        let w = ls_solve(&design, &rhs);
        for q in 0..r {
            b[q][j] = w[q];
        }
    }
    for i in 0..m.rows {
        let cols = m.row_cols(i);
        let design: Vec<&[Complex]> = b.iter().map(|c| &c[cols.clone()]).collect();
        let rhs = m.data[i * m.cols..i * m.cols + cols.end].to_vec();
        let w = ls_solve(&design, &rhs);
        for q in 0..r {
            a[q][i] = w[q];
        }
    }
}

/// Rank-`r` cross approximation of the masked data: the last `r` rows
/// are the skeleton (their `a` factors are the unit matrix), the
/// skeleton entries over the leading columns are the `b` factors
/// there, and the factors of the other rows follow by least squares
/// over their observed prefix. The trailing columns of the triangle
/// (observed on skeleton rows only) take their observed entries as
/// `b` factors.
fn cross_approx(m: &Masked, r: usize) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
    let (rows, cols) = (m.rows, m.cols);
    let first = rows - r;
    // leading columns covered by the skeleton; a triangle keeps its
    // trailing `r` columns for the second stage below
    let lead = match m.support {
        Support::Lower => cols - r,
        Support::Full => cols,
    };
    let mut b: Vec<Vec<Complex>> = (0..r)
        .map(|q| (0..lead).map(|j| m.data[(first + q) * cols + j]).collect())
        .collect();
    let mut a: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; rows]; r];
    for q in 0..r {
        a[q][first + q] = Complex::ONE;
    }
    for i in 0..first {
        let width = m.row_cols(i).end;
        let design: Vec<&[Complex]> = b.iter().map(|c| &c[..width]).collect();
        let rhs = m.data[i * cols..i * cols + width].to_vec();
        let w = ls_solve(&design, &rhs);
        for q in 0..r {
            a[q][i] = w[q];
        }
    }
    for q in 0..r {
        b[q].resize(cols, Complex::ZERO);
    }
    for j in lead..cols {
        for q in 0..r {
            let i = first + q;
            if m.row_cols(i).contains(&j) {
                b[q][j] = m.data[i * cols + j];
            }
        }
    }
    (a, b)
}

/// Masked low-rank fit: the rank grows from 1 until the maximum
/// residual is within `tol_abs` (up to `max_rank`); a rank whose
/// residual is already within [`POLISH_FACTOR`] of the tolerance is
/// polished by alternating least squares first.
fn factorize(m: &Masked, tol_abs: f64, max_rank: usize) -> LowRank {
    let width = match m.support {
        Support::Lower => m.rows,
        Support::Full => m.cols,
    };
    let rmax = max_rank.min(m.rows).min(width).max(1);
    if m.max_abs() == 0.0 {
        return LowRank {
            a: Vec::new(),
            b: Vec::new(),
            max_abs: 0.0,
        };
    }
    let mut best: Option<LowRank> = None;
    for r in 1..=rmax {
        let (mut a, mut b) = cross_approx(m, r);
        let mut err = m.residual(&a, &b);
        if err > tol_abs && err <= POLISH_FACTOR * tol_abs {
            for _ in 0..MAX_SWEEPS {
                let before = err;
                als_sweep(m, &mut a, &mut b);
                err = m.residual(&a, &b);
                if err <= tol_abs || err >= before {
                    break;
                }
            }
        }
        let fit = LowRank { a, b, max_abs: err };
        if err <= tol_abs || best.as_ref().map_or(true, |o| fit.max_abs < o.max_abs) {
            if err <= tol_abs {
                return fit;
            }
            best = Some(fit);
        }
    }
    best.expect("at least one rank is tried")
}

/// A pair of columns is rotated as long as the cosine of their angle
/// exceeds this; the sweep cap of the Jacobi iteration. The cosines
/// left after the rotations sit at the rounding level of the
/// inner-product sums (the largest one over all pairs is 0.95 to 1.00
/// times 1e-15 on each of sixty dumped bath matrices), so the threshold
/// is kept well above it. On the dumped n = 300 bath the thresholds
/// 1e-14 to 1e-12 give the same singular values, ranks and residuals
/// as 1e-15.
const SVD_TOL: f64 = 1e-13;
const SVD_MAX_SWEEPS: usize = 100;

/// A column below this fraction of the Frobenius norm of the matrix is
/// at the rounding level of the data: it is a zero singular value and
/// takes no part in the rotations. Without this rule an exactly
/// dependent column is driven to rounding noise, whose cosines never
/// settle: a square mixed component whose last row is still zero (the
/// bath at the first inner iteration of the time step n = ntau) did not
/// converge in any number of sweeps.
const SVD_NEGLIGIBLE: f64 = 16.0 * f64::EPSILON;

/// Thin singular value decomposition `A = U Sigma V^dag` of a complex
/// matrix given by its columns, by the one-sided Jacobi method:
/// singular values in descending order, the left singular vectors as
/// columns of the length of the data, the right ones as columns of the
/// column count. Columns at the rounding level of the matrix ([
/// `SVD_NEGLIGIBLE`]) come out with a zero singular value.
fn svd_columns(
    mut cols: Vec<Vec<Complex>>,
) -> Result<(Vec<f64>, Vec<Vec<Complex>>, Vec<Vec<Complex>>), String> {
    let n = cols.len();
    let m = cols.first().map_or(0, |c| c.len());
    if n == 0 || m == 0 || cols.iter().any(|c| c.len() != m) {
        return Err(format!(
            "svd_columns: expected {n} columns of one nonzero length, got {m} rows"
        ));
    }
    let mut v: Vec<Vec<Complex>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { Complex::ONE } else { Complex::ZERO })
                .collect()
        })
        .collect();
    let tiny: f64 = SVD_NEGLIGIBLE
        * SVD_NEGLIGIBLE
        * cols
            .iter()
            .map(|c| c.iter().map(|x| x.abs_sqr()).sum::<f64>())
            .sum::<f64>();
    let mut converged = false;
    for _ in 0..SVD_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (0.0f64, 0.0f64, Complex::ZERO);
                for i in 0..m {
                    let (x, y) = (cols[p][i], cols[q][i]);
                    alpha += x.abs_sqr();
                    beta += y.abs_sqr();
                    gamma += x.conj() * y;
                }
                if alpha <= tiny || beta <= tiny {
                    continue;
                }
                if gamma.abs_sqr() <= SVD_TOL * SVD_TOL * alpha * beta {
                    continue;
                }
                rotated = true;
                // the phase of <a, b> is removed from b, the real
                // rotation orthogonalizes the pair, the phase is restored
                let e = gamma / gamma.abs();
                let zeta = (beta - alpha) / (2.0 * gamma.abs());
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..m {
                    let x = cols[p][i];
                    let y = cols[q][i] / e;
                    cols[p][i] = x * c - y * s;
                    cols[q][i] = (x * s + y * c) * e;
                }
                for i in 0..n {
                    let x = v[p][i];
                    let y = v[q][i] / e;
                    v[p][i] = x * c - y * s;
                    v[q][i] = (x * s + y * c) * e;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err("svd_columns: the Jacobi iteration did not converge".to_string());
    }
    let norm: Vec<f64> = cols
        .iter()
        .map(|c| {
            let n2: f64 = c.iter().map(|x| x.abs_sqr()).sum();
            if n2 <= tiny { 0.0 } else { n2.sqrt() }
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| norm[b].partial_cmp(&norm[a]).unwrap());
    let sigma: Vec<f64> = order.iter().map(|&i| norm[i]).collect();
    let u = order
        .iter()
        .map(|&i| {
            if norm[i] > 0.0 {
                cols[i].iter().map(|x| *x / norm[i]).collect()
            } else {
                vec![Complex::ZERO; m]
            }
        })
        .collect();
    let v = order.iter().map(|&i| v[i].clone()).collect();
    Ok((sigma, u, v))
}

/// Report that the singular value decomposition did not converge and
/// the cross approximation was used instead, with the shape of the
/// matrix and its number of non-finite entries (once per process on
/// stderr unless `NQIST_FIT_DEBUG` is set, then on every occurrence):
/// the same tolerance at a higher rank.
fn report_svd_fallback(m: &Masked) {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    let non_finite = m.data.iter().filter(|x| !x.abs_sqr().is_finite()).count();
    let msg = format!(
        "nQIST: two-time line: the singular value decomposition did not converge for a {}x{} matrix ({} non-finite entries); the cross approximation is used instead (the same tolerance at a higher rank).",
        m.rows, m.cols, non_finite
    );
    if std::env::var_os("NQIST_FIT_DEBUG").is_some() {
        eprintln!("{msg}");
    } else {
        ONCE.call_once(|| eprintln!("{msg}"));
    }
}

/// Report a line that did not reach its tolerance (the rank cap was
/// hit first): once per process on stderr unless `NQIST_FIT_DEBUG` is
/// set, then on every build. The best fit is used either way.
fn report_unmet_twotime_tol(rel: [f64; 3], tol_rel: f64, ranks: [usize; 3]) {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    let msg = format!(
        "nQIST: two-time separable line did not reach its tolerance: max-entry errors gtr {:.3e}, les {:.3e}, tv {:.3e} > tol {:.3e} (ranks {}/{}/{}); using the best fit",
        rel[0], rel[1], rel[2], tol_rel, ranks[0], ranks[1], ranks[2]
    );
    if std::env::var_os("NQIST_FIT_DEBUG").is_some() {
        eprintln!("{msg}");
    } else {
        ONCE.call_once(|| eprintln!("{msg}"));
    }
}

/// One component of a line in singular value form on its window:
/// `M[i, j] = sum_q u[q][i] s[q] conj(v[q][j])` with the columns `u[q]`
/// orthonormal over the rows and `v[q]` orthonormal over the columns,
/// `s` in descending order. This is the form the incremental update of
/// [`LineCache`] works in; the separable terms of [`LowRank`] are
/// `u[q] sqrt(s[q])` and `conj(v[q]) sqrt(s[q])`.
#[derive(Clone)]
struct Svd {
    rows: usize,
    cols: usize,
    /// only the entries `j <= i` are fitted (a triangle); the rest of
    /// the matrix is its Hermitian mirror
    lower: bool,
    u: Vec<Vec<Complex>>,
    s: Vec<f64>,
    v: Vec<Vec<Complex>>,
}

impl Svd {
    #[inline]
    fn rank(&self) -> usize {
        self.s.len()
    }

    /// The separable form of the kernels, whose largest residual on the
    /// support is `max_abs`.
    fn low_rank(&self, max_abs: f64) -> LowRank {
        LowRank {
            a: self
                .u
                .iter()
                .zip(&self.s)
                .map(|(u, s)| u.iter().map(|x| *x * s.sqrt()).collect())
                .collect(),
            b: self
                .v
                .iter()
                .zip(&self.s)
                .map(|(v, s)| v.iter().map(|x| x.conj() * s.sqrt()).collect())
                .collect(),
            max_abs,
        }
    }

    /// Largest deviation `|data[i, j] - M[i, j]|` over the support of
    /// the window (row `i` of `data` starts at `i * stride`), the
    /// equal-time entries of a triangle aside: the line reads those from
    /// the data.
    fn deviation(&self, data: &[Complex], stride: usize) -> f64 {
        let mut worst = 0.0f64;
        for i in 0..self.rows {
            let width = if self.lower { i + 1 } else { self.cols };
            for j in 0..width {
                if self.lower && j == i {
                    continue;
                }
                let mut acc = data[i * stride + j];
                for q in 0..self.s.len() {
                    acc -= self.u[q][i] * self.v[q][j].conj() * self.s[q];
                }
                worst = worst.max(acc.abs());
            }
        }
        worst
    }

    /// Keep the first `k` singular values.
    fn truncate(&mut self, k: usize) {
        self.u.truncate(k);
        self.s.truncate(k);
        self.v.truncate(k);
    }
}

/// Singular value decomposition of the masked data, truncated to the
/// tolerance. A triangle is completed by its Hermitian mirror
/// (`K(j, i) = -K(i, j)^*`, the continuation the line reads use out of
/// the triangle) and the full matrix is decomposed; the terms are
/// taken in descending order of the singular values until the residual
/// on the support (the equal-time entries of a triangle aside: the line
/// reads them from the data) is within `tol_abs` (at most `max_rank`).
/// Unlike the
/// cross approximation this reaches the optimal rank of the data: a
/// kernel of `p` exact exponentials is recovered at rank `p`, a smooth
/// kernel at a rank far below the grid size. The completion is the
/// smooth continuation of the data for the greater and lesser
/// components of a physical bath (a purely imaginary equal-time value);
/// data without that symmetry carries a kink along the diagonal and
/// needs a higher rank. A phonon bath (`boson.rs`) read the same way
/// obeys the same relation: the free oscillator is recovered at rank 2
/// in every component (`phonon_bath_is_factorized_at_rank_two`).
///
/// The largest residual is updated term by term (a fresh product of
/// all terms at every rank would cost one pass over the support per
/// term). Errors when the Jacobi iteration does not converge.
fn decompose(m: &Masked, tol_abs: f64, max_rank: usize) -> Result<(Svd, f64), String> {
    let (rows, cols) = (m.rows, m.cols);
    let lower = matches!(m.support, Support::Lower);
    let mut a = vec![Complex::ZERO; rows * cols];
    for i in 0..rows {
        for j in m.row_cols(i) {
            a[i * cols + j] = m.data[i * cols + j];
        }
    }
    if lower && rows == cols {
        // the mirror of an entry outside the support (the point of its
        // row behind the point of its column) lies inside it
        for i in 0..rows {
            for j in 0..cols {
                if i / m.rs < j / m.cs {
                    a[i * cols + j] = -m.data[j * cols + i].conj();
                }
            }
        }
        // the completed matrix is Hermitian: its equal-point entries are
        // the anti-Hermitian part of the equal-time data, the diagonal
        // of scalar data its imaginary part (a real part there, which
        // the completion cannot carry, is not read by the line either)
        if m.rs == 1 && m.cs == 1 {
            for i in 0..rows {
                a[i * cols + i] = Complex::new(0.0, a[i * cols + i].im);
            }
        } else {
            for i in 0..rows {
                for j in 0..cols {
                    if m.same_point(i, j) {
                        a[i * cols + j] =
                            (m.data[i * cols + j] - m.data[j * cols + i].conj()) * 0.5;
                    }
                }
            }
        }
    }
    // one-sided Jacobi needs at least as many rows as columns: a wide
    // matrix is decomposed through its transpose, where U and V swap
    let transposed = cols > rows;
    let columns: Vec<Vec<Complex>> = if transposed {
        (0..rows)
            .map(|i| a[i * cols..(i + 1) * cols].to_vec())
            .collect()
    } else {
        (0..cols)
            .map(|j| (0..rows).map(|i| a[i * cols + j]).collect())
            .collect()
    };
    let (sigma, u, v) = svd_columns(columns)?;
    // A = U Sigma V^dag; for the transposed input (A^dag = U' Sigma
    // V'^dag) the left factors come from V' and the right ones from U',
    // with the conjugation moved to the other side; the sum below is
    // `u[i] s conj(v[j])` in both cases
    let mut sv = Svd {
        rows,
        cols,
        lower,
        u: Vec::new(),
        s: Vec::new(),
        v: Vec::new(),
    };
    let mut res: Vec<Complex> = m.data.to_vec();
    let mut err = m.max_abs();
    for k in 0..max_rank.min(sigma.len()) {
        if !(sigma[k] > 0.0) {
            break;
        }
        let (u_k, v_k): (Vec<Complex>, Vec<Complex>) = if transposed {
            (
                v[k].iter().map(|x| x.conj()).collect(),
                u[k].iter().map(|x| x.conj()).collect(),
            )
        } else {
            (u[k].clone(), v[k].clone())
        };
        let mut worst = 0.0f64;
        for i in 0..rows {
            for j in m.row_cols(i) {
                if lower && m.same_point(i, j) {
                    continue;
                }
                let r = &mut res[i * cols + j];
                *r -= u_k[i] * v_k[j].conj() * sigma[k];
                let v = r.abs_sqr();
                // a non-finite residual stays non-finite (it is never
                // within the tolerance, so the terms are not cut short)
                if v > worst || v.is_nan() {
                    worst = v;
                }
            }
        }
        sv.u.push(u_k);
        sv.s.push(sigma[k]);
        sv.v.push(v_k);
        err = worst.sqrt();
        if err <= tol_abs {
            break;
        }
    }
    Ok((sv, err))
}

/// The truncated singular value decomposition as a separable form, for
/// the tests of the fitter ([`decompose`], or the cross approximation
/// at the same tolerance when the Jacobi iteration does not converge).
#[cfg(test)]
fn factorize_svd(m: &Masked, tol_abs: f64, max_rank: usize) -> LowRank {
    match decompose(m, tol_abs, max_rank) {
        Ok((sv, err)) => sv.low_rank(err),
        Err(_) => {
            report_svd_fallback(m);
            factorize(m, tol_abs, max_rank)
        }
    }
}

/// A kernel of the chain evaluator as a separable form (for the
/// orders `>= 3`): the singular value decomposition [`decompose`], the
/// cross approximation when the Jacobi iteration does not converge.
/// `data` is row-major `rows x cols`, the entry `(i, j)` for the
/// chain-earlier point `i` and the chain-later `j`; with `triangle`
/// only the entries `j <= i` are fitted (the equal-time entries
/// aside, as for a line). The terms are taken until the residual on
/// the fitted entries is within `tol_abs`, at most `max_rank`.
pub(crate) fn fit_kernel(
    data: &[Complex],
    rows: usize,
    cols: usize,
    triangle: bool,
    tol_abs: f64,
    max_rank: usize,
) -> LowRank {
    fit_kernel_strided(data, rows, cols, triangle, tol_abs, max_rank, 1, 1)
}

/// [`fit_kernel`] for data in blocks, `rs` entries per row point and
/// `cs` per column point ([`Masked`]): the triangle is decided per
/// point and completed by the mirror that transposes the states with
/// the times, `K(t', t)^dag`, the continuation of a propagator read
/// out of its triangle.
pub(crate) fn fit_kernel_strided(
    data: &[Complex],
    rows: usize,
    cols: usize,
    triangle: bool,
    tol_abs: f64,
    max_rank: usize,
    rs: usize,
    cs: usize,
) -> LowRank {
    let support = if triangle {
        Support::Lower
    } else {
        Support::Full
    };
    let m = Masked::strided(rows, cols, data, support, rs, cs);
    match decompose(&m, tol_abs, max_rank) {
        Ok((sv, err)) => sv.low_rank(err),
        Err(_) => {
            report_svd_fallback(&m);
            factorize(&m, tol_abs, max_rank)
        }
    }
}

/// The three components of a channel on the window `0..=n` as the line
/// reads them, with their largest magnitudes: greater and lesser in the
/// lower triangle (`size x size`), mixed in full (`size x ntau`).
struct Components {
    size: usize,
    ntau: usize,
    gtr: Vec<Complex>,
    les: Vec<Complex>,
    tv: Vec<Complex>,
    scale: [f64; 3],
}

impl Components {
    fn read(lam: &ContourGreen, n: usize) -> Self {
        let size = n + 1;
        let ntau = lam.ntau as usize + 1;
        let mut gtr = vec![Complex::ZERO; size * size];
        let mut les = vec![Complex::ZERO; size * size];
        for i in 0..size {
            for j in 0..=i {
                gtr[i * size + j] = gtr_c(lam, i as i64, j as i64);
                les[i * size + j] = les_c(lam, j as i64, i as i64);
            }
        }
        let mut tv = vec![Complex::ZERO; size * ntau];
        for i in 0..size {
            for m in 0..ntau {
                tv[i * ntau + m] = tv_c(lam, i as i64, m as i64);
            }
        }
        let mut comp = Components {
            size,
            ntau,
            gtr,
            les,
            tv,
            scale: [0.0; 3],
        };
        for c in 0..3 {
            let scale = comp.masked(c).max_abs();
            comp.scale[c] = scale;
        }
        comp
    }

    /// Component `c` (`0` greater, `1` lesser, `2` mixed) as masked data.
    fn masked(&self, c: usize) -> Masked<'_> {
        match c {
            0 => Masked::new(self.size, self.size, &self.gtr, Support::Lower),
            1 => Masked::new(self.size, self.size, &self.les, Support::Lower),
            _ => Masked::new(self.size, self.ntau, &self.tv, Support::Full),
        }
    }

    /// The relative tolerance `tol_rel` of a line per component, of the
    /// largest magnitude on its support.
    fn tolerances(&self, tol_rel: f64) -> [f64; 3] {
        [
            tol_rel * self.scale[0],
            tol_rel * self.scale[1],
            tol_rel * self.scale[2],
        ]
    }

    /// Row `i` of component `c` over its support.
    fn row(&self, c: usize, i: usize) -> &[Complex] {
        match c {
            0 => &self.gtr[i * self.size..i * self.size + i + 1],
            1 => &self.les[i * self.size..i * self.size + i + 1],
            _ => &self.tv[i * self.ntau..(i + 1) * self.ntau],
        }
    }
}

/// The outcome of a decomposition from scratch.
struct Scratch {
    low: [LowRank; 3],
    /// the singular value forms when every component converged
    states: Option<[Svd; 3]>,
    /// largest residuals of the components, absolute and relative
    dev: [f64; 3],
    rel: [f64; 3],
    scale: [f64; 3],
}

/// Decompose the three components of `lam` on `0..=n` from scratch to
/// the relative tolerance `tol_rel`, up to the rank `max_rank`. A
/// component whose Jacobi iteration does not converge keeps the cross
/// approximation, which has no singular value form: such a window is
/// not cached.
fn from_scratch(lam: &ContourGreen, n: usize, tol_rel: f64, max_rank: usize) -> Scratch {
    let comp = Components::read(lam, n);
    let tol = comp.tolerances(tol_rel);
    let done: Vec<Result<(Svd, f64), LowRank>> = (0..3)
        .map(|c| {
            let m = comp.masked(c);
            if m.max_abs() == 0.0 {
                return Ok((
                    Svd {
                        rows: m.rows,
                        cols: m.cols,
                        lower: matches!(m.support, Support::Lower),
                        u: Vec::new(),
                        s: Vec::new(),
                        v: Vec::new(),
                    },
                    0.0,
                ));
            }
            decompose(&m, tol[c], max_rank)
                .map_err(|_| ())
                .or_else(|()| {
                    report_svd_fallback(&m);
                    Err(factorize(&m, tol[c], max_rank))
                })
        })
        .collect();
    let mut low: Vec<LowRank> = Vec::with_capacity(3);
    let mut states: [Option<Svd>; 3] = [None, None, None];
    let mut dev = [0.0f64; 3];
    for (c, r) in done.into_iter().enumerate() {
        match r {
            Ok((sv, err)) => {
                dev[c] = err;
                low.push(sv.low_rank(err));
                states[c] = Some(sv);
            }
            Err(fit) => {
                dev[c] = fit.max_abs;
                low.push(fit);
            }
        }
    }
    let rel = rel_of(&dev, &comp.scale);
    let ranks = [low[0].rank(), low[1].rank(), low[2].rank()];
    if rel.iter().any(|r| *r > tol_rel) {
        report_unmet_twotime_tol(rel, tol_rel, ranks);
    }
    let mut fits = low.into_iter();
    let low = [
        fits.next().expect("three components"),
        fits.next().expect("three components"),
        fits.next().expect("three components"),
    ];
    let states = match states {
        [Some(a), Some(b), Some(c)] => Some([a, b, c]),
        _ => None,
    };
    Scratch {
        low,
        states,
        dev,
        rel,
        scale: comp.scale,
    }
}

/// The smallest prefix of the singular values of `sv` whose largest
/// residual on the support of `m` (the equal-time entries of a triangle
/// aside, see [`decompose`]) is within `tol_abs`, and that
/// residual; `None` when the prefix allowed (at most `max_rank` terms)
/// is not within the tolerance.
fn truncate_to_tolerance(
    sv: &Svd,
    m: &Masked,
    tol_abs: f64,
    max_rank: usize,
) -> Option<(usize, f64)> {
    let mut res: Vec<Complex> = m.data.to_vec();
    let lower = matches!(m.support, Support::Lower);
    let (cols, mut err) = (m.cols, m.max_abs());
    for k in 0..sv.rank().min(max_rank) {
        let mut worst = 0.0f64;
        for i in 0..m.rows {
            for j in m.row_cols(i) {
                if lower && m.same_point(i, j) {
                    continue;
                }
                let r = &mut res[i * cols + j];
                *r -= sv.u[k][i] * sv.v[k][j].conj() * sv.s[k];
                let v = r.abs_sqr();
                if v > worst || v.is_nan() {
                    worst = v;
                }
            }
        }
        err = worst.sqrt();
        if err <= tol_abs {
            return Some((k + 1, err));
        }
    }
    let k = sv.rank().min(max_rank);
    (err <= tol_abs).then_some((k, err))
}

/// The separable form of one component with a row appended,
/// `M' = [[M], [d]]`. A zero row adds no term. Below [`FOLD_MAX_RANK`]
/// the row is folded into the kept terms: projected onto their right
/// factors, what lies beyond their span a term of its own, and the terms
/// rotated back to singular vectors ([`canonicalize`]), so that a row
/// within the span adds no term and the smallest prefix within the
/// tolerance can drop what became redundant. At a larger rank the
/// rotation would cost more than it saves and the row is a term of its
/// own (the unit vector of the row as its left factor, its conjugate as
/// its right one): nothing of the kept terms is touched and no
/// decomposition is made; such terms are exact rows rather than singular
/// vectors and the next decomposition from scratch replaces them.
fn append_row(sv: &Svd, d: &[Complex]) -> Result<Svd, String> {
    debug_assert_eq!(d.len(), sv.cols);
    let grown = |mut base: Svd| {
        for u in &mut base.u {
            u.push(Complex::ZERO);
        }
        base.rows += 1;
        base
    };
    if d.iter().all(|x| *x == Complex::ZERO) {
        return Ok(grown(sv.clone()));
    }
    if sv.rank() >= FOLD_MAX_RANK {
        let mut out = grown(sv.clone());
        // the terms read `u[i] s conj(v[j])`: the conjugate right factor carries the row
        let mut e = vec![Complex::ZERO; out.rows];
        e[sv.rows] = Complex::new(1.0, 0.0);
        out.u.push(e);
        out.s.push(1.0);
        out.v.push(d.iter().map(|x| x.conj()).collect());
        return Ok(out);
    }
    // the projection needs orthonormal right factors: the kept terms may
    // have been appended as they were
    let mut out = grown(canonicalize(sv)?);
    let norm = |x: &[Complex]| x.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
    let mut rest = d.to_vec();
    for q in 0..out.rank() {
        // d = sum_q x_q conj(v_q) + rest over the span of the right factors
        let x: Complex = d.iter().zip(&out.v[q]).map(|(a, b)| *a * *b).sum();
        out.u[q][sv.rows] = x / out.s[q];
        for j in 0..out.cols {
            rest[j] -= x * out.v[q][j].conj();
        }
    }
    let rho = norm(&rest);
    if rho > 64.0 * f64::EPSILON * norm(d) {
        let mut u = vec![Complex::ZERO; out.rows];
        u[sv.rows] = Complex::ONE;
        out.u.push(u);
        out.s.push(rho);
        out.v.push(rest.iter().map(|z| z.conj() / rho).collect());
    }
    canonicalize(&out)
}

/// Rank up to which a new row is folded into the kept terms of a line
/// ([`append_row`]): projected onto their right factors and the terms
/// rotated back to singular vectors by one Jacobi decomposition of a
/// (rank + 1) x (rank + 1) matrix, which keeps the rank at the optimal
/// one (a bath of `p` poles stays at rank `p` however many rows are
/// appended). The rotation grows as the cube of the rank and would cost
/// more than the terms it saves at a larger rank; there the terms
/// appended as they are wait for the periodic decomposition from
/// scratch.
const FOLD_MAX_RANK: usize = 32;

/// Modified Gram–Schmidt on the columns of a matrix, in place: the
/// columns come out orthonormal and the returned upper triangle `r` the
/// coefficients, `column q = sum_{p <= q} new column p r[p][q]` (two
/// passes keep the columns orthogonal down to rounding level). A column
/// within the rounding level of the span of the ones before it has no
/// direction of its own: it comes out zero with a zero diagonal
/// coefficient, its coefficients onto the earlier columns kept.
fn gram_schmidt(cols: &mut [Vec<Complex>]) -> Vec<Vec<Complex>> {
    let k = cols.len();
    let m = cols.first().map_or(0, |c| c.len());
    let mut r = vec![vec![Complex::ZERO; k]; k];
    for q in 0..k {
        let before: f64 = cols[q].iter().map(|x| x.abs_sqr()).sum();
        if before == 0.0 {
            continue;
        }
        for _ in 0..2 {
            for p in 0..q {
                let a: Complex = cols[p]
                    .iter()
                    .zip(&cols[q])
                    .map(|(x, y)| x.conj() * *y)
                    .sum();
                if a == Complex::ZERO {
                    continue;
                }
                r[p][q] += a;
                for i in 0..m {
                    let t = a * cols[p][i];
                    cols[q][i] -= t;
                }
            }
        }
        let after: f64 = cols[q].iter().map(|x| x.abs_sqr()).sum();
        let norm = after.sqrt();
        if norm <= 64.0 * f64::EPSILON * before.sqrt() {
            for x in &mut cols[q] {
                *x = Complex::ZERO;
            }
            continue;
        }
        r[q][q] = Complex::new(norm, 0.0);
        for x in &mut cols[q] {
            *x = *x / norm;
        }
    }
    r
}

/// The singular value form of a separable state whose factors are no
/// longer orthonormal singular vectors (terms appended as they were, or
/// the entries of a removed row taken off them): the columns of each
/// factor are orthonormalized ([`gram_schmidt`]), which leaves a
/// (rank x rank) coupling matrix between the two new bases, and that
/// matrix is decomposed ([`svd_columns`]). Errors when the Jacobi
/// iteration does not converge.
fn canonicalize(sv: &Svd) -> Result<Svd, String> {
    let k = sv.rank();
    let (mut qa, mut qb) = (sv.u.clone(), sv.v.clone());
    let mut out = Svd {
        rows: sv.rows,
        cols: sv.cols,
        lower: sv.lower,
        u: Vec::new(),
        s: Vec::new(),
        v: Vec::new(),
    };
    if k == 0 {
        return Ok(out);
    }
    let ra = gram_schmidt(&mut qa);
    let rb = gram_schmidt(&mut qb);
    // coupling[i][j] = sum_p ra[i][p] s[p] conj(rb[j][p])
    let coupling: Vec<Vec<Complex>> = (0..k)
        .map(|j| {
            (0..k)
                .map(|i| (0..k).map(|p| ra[i][p] * sv.s[p] * rb[j][p].conj()).sum())
                .collect()
        })
        .collect();
    let (sigma, left, right) = svd_columns(coupling)?;
    for q in 0..sigma.len() {
        if !(sigma[q] > 0.0) {
            break;
        }
        let fold = |basis: &[Vec<Complex>], w: &[Complex]| -> Vec<Complex> {
            (0..basis[0].len())
                .map(|i| (0..k).map(|p| basis[p][i] * w[p]).sum())
                .collect()
        };
        out.u.push(fold(&qa, &left[q]));
        out.v.push(fold(&qb, &right[q]));
        out.s.push(sigma[q]);
    }
    Ok(out)
}

/// The decompositions `states` of a window with their last row (a
/// triangle also the column of its Hermitian mirror) removed: those of
/// the window with one row less. The terms that carried the removed row
/// alone are empty and dropped; the surviving terms of a rotated state
/// ([`append_row`]) are brought back to singular vectors, since taking
/// entries off their factors spoils their orthogonality
/// ([`canonicalize`]); when that fails they are left as they are and the
/// deviation checked at the next use decides.
fn trimmed(states: &[Svd; 3]) -> [Svd; 3] {
    let mut out = states.clone();
    for s in &mut out {
        let cols = if s.lower { s.cols - 1 } else { s.cols };
        s.rows -= 1;
        s.cols = cols;
        for u in &mut s.u {
            u.truncate(s.rows);
        }
        for v in &mut s.v {
            v.truncate(cols);
        }
    }
    // the terms that carried the removed row (or column) alone are empty now
    for s in &mut out {
        let mut u = Vec::with_capacity(s.rank());
        let mut w = Vec::with_capacity(s.rank());
        let mut v = Vec::with_capacity(s.rank());
        for q in 0..s.rank() {
            let live = s.u[q].iter().any(|x| *x != Complex::ZERO)
                && s.v[q].iter().any(|x| *x != Complex::ZERO);
            if live {
                u.push(std::mem::take(&mut s.u[q]));
                w.push(s.s[q]);
                v.push(std::mem::take(&mut s.v[q]));
            }
        }
        s.u = u;
        s.s = w;
        s.v = v;
        if s.rank() < FOLD_MAX_RANK {
            if let Ok(renewed) = canonicalize(s) {
                *s = renewed;
            }
        }
    }
    out
}

/// The separable forms of the window of `comp` from those `prev` of a
/// smaller window: every component takes its rows from the one `prev`
/// ends at, one at a time, each as a term of its own ([`append_row`]; a
/// triangle also the column of its Hermitian mirror, so that the
/// completed matrix is the one the decomposition from scratch
/// decomposes) and keeps the smallest prefix of terms within the
/// tolerance; `None` when a component has no such prefix. The
/// returned deviations are absolute.
fn extend(
    prev: &[Svd; 3],
    comp: &Components,
    tol: &[f64; 3],
    max_rank: usize,
) -> Option<([Svd; 3], [f64; 3])> {
    let conjugated = |x: &[Vec<Complex>]| -> Vec<Vec<Complex>> {
        x.iter()
            .map(|v| v.iter().map(|y| y.conj()).collect())
            .collect()
    };
    let size = comp.size;
    let first = prev[0].rows;
    let mut states = Vec::with_capacity(3);
    let mut dev = [0.0f64; 3];
    for c in 0..3 {
        let m = comp.masked(c);
        let triangle = m.support == Support::Lower;
        let mut sv = prev[c].clone();
        for r in first..size {
            let last = comp.row(c, r);
            // the new row of a triangle without its equal-time entry, which
            // is the entry of the column appended below
            let row = if triangle { &last[..r] } else { last };
            sv = append_row(&sv, row).ok()?;
            if triangle {
                // the last column of the completed square is the mirror of
                // the new row, `-K(new, i)^*` above its diagonal entry:
                // append it as a row of the (plain) transpose
                let mirror: Vec<Complex> = (0..r)
                    .map(|i| -last[i].conj())
                    .chain(std::iter::once(last[r]))
                    .collect();
                let flipped = Svd {
                    rows: sv.cols,
                    cols: sv.rows,
                    lower: false,
                    u: conjugated(&sv.v),
                    s: sv.s.clone(),
                    v: conjugated(&sv.u),
                };
                let grown = append_row(&flipped, &mirror).ok()?;
                // back to the matrix (the plain transpose of the grown
                // state): the factors swap and are conjugated
                let (rows, cols) = (grown.cols, grown.rows);
                let Svd { u, s, v, .. } = grown;
                sv = Svd {
                    rows,
                    cols,
                    lower: true,
                    u: conjugated(&v),
                    s,
                    v: conjugated(&u),
                };
            }
        }
        let (k, err) = truncate_to_tolerance(&sv, &m, tol[c], max_rank)?;
        sv.truncate(k);
        dev[c] = err;
        states.push(sv);
    }
    let states: [Svd; 3] = states.try_into().ok()?;
    Some((states, dev))
}

/// Largest deviation of the decompositions of a window from the data
/// of `comp` (whose window contains it), per component.
/// The decompositions of the backward channel of a fermion bath from
/// those `fwd` of its forward channel: the driver keeps the backward
/// channel the adjoint mirror of the forward one
/// (`crate::dmft::set_bwd_from_fwd_tstp`), so the greater component of
/// the backward channel is the lesser one of the forward channel and vice
/// versa, and its mixed component is the conjugate of the forward one
/// along the reversed Matsubara axis.
fn mirrored(fwd: &[Svd; 3]) -> [Svd; 3] {
    let flip = |sv: &Svd| Svd {
        rows: sv.rows,
        cols: sv.cols,
        lower: sv.lower,
        u: sv
            .u
            .iter()
            .map(|c| c.iter().map(|x| x.conj()).collect())
            .collect(),
        s: sv.s.clone(),
        v: sv
            .v
            .iter()
            .map(|c| c.iter().rev().map(|x| x.conj()).collect())
            .collect(),
    };
    [fwd[1].clone(), fwd[0].clone(), flip(&fwd[2])]
}

fn deviations(states: &[Svd; 3], comp: &Components) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        let (data, stride) = match c {
            0 => (&comp.gtr[..], comp.size),
            1 => (&comp.les[..], comp.size),
            _ => (&comp.tv[..], comp.ntau),
        };
        out[c] = states[c].deviation(data, stride);
    }
    out
}

/// Relative deviations `dev / scale` per component.
fn rel_of(dev: &[f64; 3], scale: &[f64; 3]) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        out[c] = if scale[c] > 0.0 {
            dev[c] / scale[c]
        } else {
            0.0
        };
    }
    out
}

/// Windows completed between two decompositions from scratch of a
/// channel: the incremental update is exact up to rounding, this bounds
/// the rounding and the truncation inherited from one window to the
/// next.
const REBUILD_EVERY: usize = 32;

/// The decompositions of the lines of one channel across the real-time
/// steps: those of the window `n` are completed from those of `n - 1`
/// by their new row instead of being made again from the stored data.
struct Cached {
    /// address of the channel's data, its Matsubara points, and the
    /// tolerance and rank cap the lines are made for
    key: (usize, usize, u64, usize),
    /// decompositions of a smaller window (while kept) and `n`
    prev: Option<Box<[Svd; 3]>>,
    cur: [Svd; 3],
    /// largest residuals of the components of `cur`, absolute
    dev: [f64; 3],
    n: usize,
    /// windows completed since the last decomposition from scratch
    since_full: usize,
}

/// The lines of the solver's channels across the real-time steps, so
/// that the self-energy and the Green's functions of a step share them
/// and that a step completes the lines of the previous one by its new
/// row (an incremental singular value decomposition) instead of
/// decomposing the stored data again.
#[derive(Default)]
pub(crate) struct LineCache {
    entries: Vec<Cached>,
    /// decompositions from scratch (a diagnostic of the tests).
    #[cfg(test)]
    pub from_scratch: usize,
    /// uses of the kept window, completed windows, failed completions
    /// and rebuilds forced by [`REBUILD_EVERY`] (diagnostics of the
    /// tests).
    #[cfg(test)]
    pub reused: usize,
    #[cfg(test)]
    pub extended: usize,
    #[cfg(test)]
    pub extend_failed: usize,
    #[cfg(test)]
    pub periodic: usize,
    /// lines of backward channels made from their forward ones (a
    /// diagnostic of the tests).
    #[cfg(test)]
    pub mirrored: usize,
}

impl LineCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// The line of `lam` on `0..=n` to the relative tolerance `tol_rel`
    /// (of the largest magnitude on each support), up to the rank
    /// `max_rank`.
    ///
    /// The kept decompositions are used only when they reproduce the
    /// stored data of their window within the tolerance (checked over
    /// the whole support at every use), so data rewritten under the
    /// same address is never read through a stale line. A window is
    /// completed from the one before it, or made from scratch when
    /// none applies, every [`REBUILD_EVERY`] completed windows, and
    /// when the completed decompositions do not reach the tolerance.
    /// A kept window whose data changed in its last row alone (the
    /// driver rewrites that row after the last line of a step was made)
    /// is used with that row aside, as the window before it.
    pub fn line<'a>(
        &mut self,
        lam: &'a ContourGreen,
        n: usize,
        tol_rel: f64,
        max_rank: usize,
    ) -> TwoTimeLine<'a> {
        let comp = Components::read(lam, n);
        let tol = comp.tolerances(tol_rel);
        let key = (
            lam as *const ContourGreen as usize,
            comp.ntau,
            tol_rel.to_bits(),
            max_rank,
        );
        let pos = self.entries.iter().position(|e| e.key == key);
        // the kept decompositions that reproduce the data: the states,
        // their window, their deviations and the number of windows
        // completed since the last decomposition from scratch. The last
        // row of the kept window is set aside when the data changed
        // there: the driver's inner iterations of a step keep rewriting
        // the row of that step, the last one after its line was made, so
        // the line of the next step finds the kept window changed in
        // that row alone; it is then the decomposition of the window
        // before that row.
        let mut base: Option<([Svd; 3], usize, [f64; 3], usize)> = None;
        if let Some(p) = pos {
            let e = &self.entries[p];
            let reproduces = |s: &[Svd; 3]| {
                if s[0].rows > comp.size {
                    return (false, [f64::INFINITY; 3]);
                }
                let dev = deviations(s, &comp);
                (dev.iter().zip(tol).all(|(d, t)| *d <= t), dev)
            };
            let (ok, dev) = reproduces(&e.cur);
            if ok && e.since_full <= REBUILD_EVERY {
                base = Some((e.cur.clone(), e.n, dev, e.since_full));
            } else if e.cur[0].rows >= 2 && e.since_full <= REBUILD_EVERY {
                let cut = trimmed(&e.cur);
                let (ok, dev) = reproduces(&cut);
                if ok {
                    base = Some((cut, e.cur[0].rows - 2, dev, e.since_full));
                }
            }
            if base.is_none() && e.since_full <= REBUILD_EVERY {
                if let Some(prev) = e.prev.as_deref() {
                    let (ok, dev) = reproduces(prev);
                    if ok {
                        base = Some((prev.clone(), prev[0].rows - 1, dev, e.since_full));
                    }
                }
            }
        }
        // whether a decomposition from scratch here is the periodic one
        #[cfg(test)]
        let periodic = pos
            .map(|p| self.entries[p].since_full > REBUILD_EVERY)
            .unwrap_or(false);
        // the line's decompositions and deviations, and whether the
        // window was completed from a smaller one
        let kept: Option<([Svd; 3], [f64; 3], bool)> = match &base {
            Some((s, nb, dev, _)) if *nb == n => {
                #[cfg(test)]
                {
                    self.reused += 1;
                }
                Some((s.clone(), *dev, false))
            }
            Some((s, nb, _, _)) if *nb < n => {
                let done = extend(s, &comp, &tol, max_rank);
                #[cfg(test)]
                {
                    if done.is_some() {
                        self.extended += 1;
                    } else {
                        self.extend_failed += 1;
                    }
                }
                done.map(|(cur, dev)| (cur, dev, true))
            }
            _ => None,
        };
        let (states, dev, scale) = match kept {
            Some((cur, dev, completed)) => {
                let e = &mut self.entries[pos.expect("the kept channel")];
                if completed {
                    let (prev, _, _, since) = base.take().expect("completed from a kept window");
                    e.prev = Some(Box::new(prev));
                    e.since_full = since + 1;
                }
                e.n = n;
                e.cur = cur;
                e.dev = dev;
                (e.cur.clone(), e.dev, comp.scale)
            }
            None => {
                // the START window is decomposed again whenever the outer
                // loop rewrites the bath: only a real-time window that is
                // not the periodic rebuild is reported
                #[cfg(test)]
                if let Some(p) = pos {
                    let e = &self.entries[p];
                    if !periodic && e.n > comp.ntau {
                        eprintln!(
                            "line cache: window {n} decomposed from scratch (kept window {}, {} windows since the last one from scratch; deviations {:?}, its last row aside {:?}, tolerances {:?})",
                            e.n,
                            e.since_full,
                            deviations(&e.cur, &comp),
                            deviations(&trimmed(&e.cur), &comp),
                            tol
                        );
                    }
                }
                let s = from_scratch(lam, n, tol_rel, max_rank);
                #[cfg(test)]
                {
                    self.from_scratch += 1;
                    if periodic {
                        self.periodic += 1;
                    }
                }
                let states = match s.states {
                    Some(states) => states,
                    None => {
                        // no singular value form: nothing to keep
                        self.entries.retain(|e| e.key != key);
                        return TwoTimeLine::from_low_rank(lam, s.low, s.rel);
                    }
                };
                let entry = Cached {
                    key,
                    prev: None,
                    cur: states.clone(),
                    dev: s.dev,
                    n,
                    since_full: 0,
                };
                match pos {
                    Some(p) => self.entries[p] = entry,
                    None => self.entries.push(entry),
                }
                (states, s.dev, s.scale)
            }
        };
        TwoTimeLine::from_states(lam, &states, dev, &scale)
    }

    /// The line of the backward channel `lam` on `0..=n` (the
    /// tolerance and the rank cap as in [`Self::line`]): the mirror of the
    /// line the cache holds for the forward channel `fwd` of the same
    /// bath function on the same window ([`mirrored`]) when it reproduces
    /// the stored data of `lam` within the tolerance, checked over the
    /// whole support; otherwise the line made of `lam` itself.
    pub fn mirror_line<'a>(
        &mut self,
        lam: &'a ContourGreen,
        fwd: &'a ContourGreen,
        n: usize,
        tol_rel: f64,
        max_rank: usize,
    ) -> TwoTimeLine<'a> {
        let comp = Components::read(lam, n);
        let tol = comp.tolerances(tol_rel);
        let key_of = |g: &ContourGreen| {
            (
                g as *const ContourGreen as usize,
                comp.ntau,
                tol_rel.to_bits(),
                max_rank,
            )
        };
        let within = |dev: &[f64; 3]| dev.iter().zip(tol).all(|(d, t)| *d <= t);
        if let Some(e) = self.entries.iter().find(|e| e.key == key_of(lam)) {
            if e.n == n {
                let dev = deviations(&e.cur, &comp);
                if within(&dev) {
                    return TwoTimeLine::from_states(lam, &e.cur, dev, &comp.scale);
                }
            }
        }
        let forward = self
            .entries
            .iter()
            .find(|e| e.key == key_of(fwd) && e.n == n)
            .map(|e| mirrored(&e.cur));
        if let Some((states, dev)) = forward
            .as_ref()
            .map(|states| (states, deviations(states, &comp)))
        {
            if within(&dev) {
                #[cfg(test)]
                {
                    self.mirrored += 1;
                }
                return TwoTimeLine::from_states(lam, states, dev, &comp.scale);
            }
        }
        self.line(lam, n, tol_rel, max_rank)
    }
}

/// Two-time separable line of a hybridization channel on the window
/// `0..=n` of a real-time step.
pub(crate) struct TwoTimeLine<'a> {
    lam: &'a ContourGreen,
    gtr: LowRank,
    les: LowRank,
    tv: LowRank,
    /// Relative residuals `(gtr, les, tv)` of the three fits; read by
    /// the tests only.
    #[cfg(test)]
    rel: [f64; 3],
    ntau: usize,
    sign: f64,
}

impl<'a> TwoTimeLine<'a> {
    /// Factorize the three components of `lam` on `0..=n` to the
    /// relative tolerance `tol_rel` (of the largest magnitude on each
    /// support), up to the rank `max_rank`, by the cross approximation
    /// ([`factorize`]): the test route of that fitter (the kernels take
    /// the singular value decomposition; the cross approximation is
    /// reached in production only as its fallback).
    #[cfg(test)]
    pub fn new(lam: &'a ContourGreen, n: usize, tol_rel: f64, max_rank: usize) -> Self {
        Self::build(lam, n, tol_rel, max_rank, factorize)
    }

    /// The line of the kernels decomposed from scratch (the tests'
    /// route; the solver completes its lines from one window to the
    /// next through [`LineCache`]): the factors come from the truncated
    /// singular value decomposition, the optimal rank of the data for
    /// any bath.
    #[cfg(test)]
    pub fn new_svd(lam: &'a ContourGreen, n: usize, tol_rel: f64, max_rank: usize) -> Self {
        let s = from_scratch(lam, n, tol_rel, max_rank);
        match s.states {
            Some(states) => Self::from_states(lam, &states, s.dev, &s.scale),
            None => Self::from_low_rank(lam, s.low, s.rel),
        }
    }

    #[cfg(test)]
    fn build(
        lam: &'a ContourGreen,
        n: usize,
        tol_rel: f64,
        max_rank: usize,
        fitter: fn(&Masked, f64, usize) -> LowRank,
    ) -> Self {
        let size = n + 1;
        let ntau = lam.ntau as usize + 1;
        let mut gtr = vec![Complex::ZERO; size * size];
        let mut les = vec![Complex::ZERO; size * size];
        for i in 0..size {
            for j in 0..=i {
                gtr[i * size + j] = gtr_c(lam, i as i64, j as i64);
                les[i * size + j] = les_c(lam, j as i64, i as i64);
            }
        }
        let mut tv = vec![Complex::ZERO; size * ntau];
        for i in 0..size {
            for m in 0..ntau {
                tv[i * ntau + m] = tv_c(lam, i as i64, m as i64);
            }
        }
        let fit = |data: &Vec<Complex>, rows: usize, cols: usize, support: Support| {
            let m = Masked::new(rows, cols, data, support);
            let scale = m.max_abs();
            let f = fitter(&m, tol_rel * scale, max_rank);
            let rel = if scale > 0.0 { f.max_abs / scale } else { 0.0 };
            (f, rel)
        };
        let (gtr_fit, rel_gtr) = fit(&gtr, size, size, Support::Lower);
        let (les_fit, rel_les) = fit(&les, size, size, Support::Lower);
        let (tv_fit, rel_tv) = fit(&tv, size, ntau, Support::Full);
        Self::from_low_rank(lam, [gtr_fit, les_fit, tv_fit], [rel_gtr, rel_les, rel_tv])
    }

    fn from_low_rank(lam: &'a ContourGreen, [gtr, les, tv]: [LowRank; 3], rel: [f64; 3]) -> Self {
        #[cfg(not(test))]
        let _ = rel;
        TwoTimeLine {
            lam,
            gtr,
            les,
            tv,
            #[cfg(test)]
            rel,
            ntau: lam.ntau as usize,
            sign: lam.sign.as_i64() as f64,
        }
    }

    /// The line of singular value forms whose largest residuals are the
    /// absolute `dev`.
    fn from_states(
        lam: &'a ContourGreen,
        states: &[Svd; 3],
        dev: [f64; 3],
        scale: &[f64; 3],
    ) -> Self {
        Self::from_low_rank(
            lam,
            [
                states[0].low_rank(dev[0]),
                states[1].low_rank(dev[1]),
                states[2].low_rank(dev[2]),
            ],
            rel_of(&dev, scale),
        )
    }

    /// Ranks `(gtr, les, tv)` (a diagnostic of the tests).
    #[cfg(test)]
    pub fn ranks(&self) -> (usize, usize, usize) {
        (self.gtr.rank(), self.les.rank(), self.tv.rank())
    }

    /// Relative residuals `(gtr, les, tv)` of the three fits; the
    /// tolerance is met when every entry is at most the `tol_rel` the
    /// line was built with (a diagnostic of the tests).
    #[cfg(test)]
    pub fn relative_residuals(&self) -> [f64; 3] {
        self.rel
    }
}

impl RtLine for TwoTimeLine<'_> {
    /// The greater component: the separable form inside the triangle,
    /// the data at equal times (the fit does not cover those entries).
    fn gtr(&self, n: i64, j: i64) -> Complex {
        if j < n {
            self.gtr.at(n as usize, j as usize)
        } else {
            gtr_c(self.lam, n, j)
        }
    }

    fn tv(&self, n: i64, m: i64) -> Complex {
        self.tv.at(n as usize, m as usize)
    }

    fn vt(&self, tau: i64, t: i64) -> Complex {
        // -sign lmix(t, ntau - tau)^dag
        -Complex::new(self.sign, 0.0) * self.tv(t, self.ntau as i64 - tau).conj()
    }

    /// The lesser component: the separable form inside the triangle,
    /// the data at equal times (the fit does not cover those entries).
    fn les(&self, j: i64, n: i64) -> Complex {
        if j < n {
            self.les.at(n as usize, j as usize)
        } else if j == n {
            les_c(self.lam, n, n)
        } else {
            -self.les.at(j as usize, n as usize).conj()
        }
    }

    fn vt_nterms(&self) -> usize {
        self.tv.rank()
    }

    fn vt_term(&self, q: usize) -> (Vec<Complex>, Vec<Complex>) {
        // vt(m, t) = -sign conj(sum_q tb[q][ntau - m] ta[q][t])
        let ntau = self.ntau;
        let profile = (0..=ntau)
            .map(|m| -Complex::new(self.sign, 0.0) * self.tv.b[q][ntau - m].conj())
            .collect();
        let factor = self.tv.a[q].iter().map(|x| x.conj()).collect();
        (profile, factor)
    }
}

/// The order-2 families' line reads through the two-time line (its
/// window is fixed by the construction of the line).
impl super::eval2::LineRead for TwoTimeLine<'_> {
    fn gtr(&self, a: i64, b: i64, _nsamp: usize) -> Complex {
        RtLine::gtr(self, a, b)
    }

    fn vt(&self, m: i64, t: i64, _nsamp: usize) -> Complex {
        RtLine::vt(self, m, t)
    }

    fn les(&self, j: i64, t: i64, _nsamp: usize) -> Complex {
        RtLine::les(self, j, t)
    }

    fn vt_nterms(&self) -> usize {
        RtLine::vt_nterms(self)
    }

    fn vt_profile(&self, q: usize, mmax: usize, _nsamp: usize) -> Vec<Complex> {
        RtLine::vt_term(self, q).0[..=mmax].to_vec()
    }

    fn vt_factor(&self, q: usize, t: i64) -> Complex {
        RtLine::vt_term(self, q).1[t as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kadanoffbaym::types::{Contour, Sign};

    fn fit(data: &[Complex], rows: usize, cols: usize, support: Support, tol: f64) -> LowRank {
        let m = Masked::new(rows, cols, data, support);
        factorize(&m, tol * m.max_abs(), rows.max(cols))
    }

    /// A phonon bath read with the conventions of the line (`gtr = ret -
    /// les^dag`, `les`, `tv`) is a smooth kernel: the free oscillator,
    /// forward and backward channel, with a time-dependent coupling, is
    /// a sum of two exponentials in every component, so the truncated
    /// singular value decomposition recovers it at rank 2 and the line
    /// reproduces the direct reads.
    #[test]
    fn phonon_bath_is_factorized_at_rank_two() {
        use crate::xca_rt::{gtr_c, les_c, tv_c, vt_c};
        let (nt, ntau, beta, h, omega) = (40usize, 16usize, 5.0, 0.1, 1.0);
        let mut fwd = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, omega);
        // coupling quench 0.3 -> 0.2 for t > 2: the bath is not
        // translation invariant
        let gvec: Vec<f64> = (0..=nt + 1)
            .map(|k| if k > 21 { 0.2 } else { 0.3 })
            .collect();
        crate::boson::scale_phonon(&mut fwd, &gvec);
        let mut bwd = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, omega);
        for t in 0..=nt as i64 {
            crate::boson::set_bwd_from_fwd_boson_tstp(t, &mut bwd, &fwd);
        }
        for bath in [&fwd, &bwd] {
            let line = TwoTimeLine::new_svd(bath, nt, 1e-12, 48);
            let (ranks, res) = (line.ranks(), line.relative_residuals());
            eprintln!("phonon bath: ranks {ranks:?}, residuals {res:?}");
            assert_eq!(ranks, (2, 2, 2), "two exponentials per component");
            assert!(res.iter().all(|r| *r < 1e-12), "residuals {res:?}");
            let (mut scale, mut worst) = (0.0f64, 0.0f64);
            let mut check = |a: Complex, b: Complex| {
                scale = scale.max(b.abs());
                worst = worst.max((a - b).abs());
            };
            for i in 0..=nt as i64 {
                for j in 0..=i {
                    check(line.gtr(i, j), gtr_c(bath, i, j));
                    check(line.les(j, i), les_c(bath, j, i));
                }
                for m in 0..=ntau as i64 {
                    check(line.tv(i, m), tv_c(bath, i, m));
                    check(line.vt(m, i), vt_c(bath, m, i));
                }
            }
            let rel = worst / scale;
            eprintln!("phonon bath: line reads vs direct reads, worst rel dev {rel:.3e}");
            assert!(rel < 1e-12, "line reads deviate by {rel:.3e}");
        }
    }

    #[test]
    fn exact_low_rank_is_recovered() {
        let n = 12usize;
        let mut data = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..=i {
                let d = 0.1 * (i - j) as f64;
                data[i * n + j] = Complex::new(0.7 * (-0.4 * d).exp(), 0.0)
                    * (-Complex::I * 2.0 * d).exp()
                    + Complex::new(0.3, 0.1) * (-Complex::I * 3.0 * d).exp();
            }
        }
        let f = fit(&data, n, n, Support::Lower, 1e-12);
        assert_eq!(f.rank(), 2, "rank of an exact rank-2 kernel");
        assert!(f.max_abs < 1e-12, "residual {}", f.max_abs);
        let mut full_data = data.clone();
        for i in 0..n {
            for j in (i + 1)..n {
                let d = 0.1 * (i as f64 - j as f64);
                full_data[i * n + j] = Complex::new(0.7 * (-0.4 * d).exp(), 0.0)
                    * (-Complex::I * 2.0 * d).exp()
                    + Complex::new(0.3, 0.1) * (-Complex::I * 3.0 * d).exp();
            }
        }
        let full = fit(&full_data, n, n, Support::Full, 1e-12);
        assert_eq!(full.rank(), 2, "rank of the full matrix");
        assert!(full.max_abs < 1e-12, "full residual {}", full.max_abs);
    }

    #[test]
    fn smooth_kernel_reaches_tolerance() {
        let n = 40usize;
        let mut data = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..=i {
                let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
                let d = ti - tj;
                // non-translation-invariant smooth kernel
                data[i * n + j] = Complex::new(
                    (-(d / 0.3).powi(2) - (ti + tj) / 4.0).exp(),
                    (-(d / 0.5).powi(2)).exp() * (ti - tj),
                );
            }
        }
        let f = fit(&data, n, n, Support::Lower, 1e-10);
        assert!(f.max_abs <= 1e-10, "residual {}", f.max_abs);
        assert!(f.rank() < n, "rank {} of a smooth kernel", f.rank());
    }

    /// Two-pole time-translation invariant bath on a real-time grid.
    struct Bath {
        nt: usize,
        lam: ContourGreen,
    }

    impl Bath {
        fn new(nt: usize, ntau: usize) -> Self {
            let (h, beta) = (0.05f64, 5.0f64);
            let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
            let mut lam = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            let eps = [-0.3f64, 0.7];
            let v2 = [0.16f64, 0.09];
            let f: Vec<f64> = eps.iter().map(|e| 1.0 / (1.0 + (beta * e).exp())).collect();
            let ret = |tau: f64| {
                Complex::new(0.0, -1.0)
                    * (0..2)
                        .map(|k| Complex::new(v2[k], 0.0) * (-Complex::I * eps[k] * tau).exp())
                        .sum::<Complex>()
            };
            for i in 0..=nt {
                for j in 0..=i {
                    lam.ret.raw_block_at_mut(i as i64, j as i64)[0] = ret(h * (i - j) as f64);
                    lam.less.raw_block_at_mut(j as i64, i as i64)[0] = Complex::new(0.0, 1.0)
                        * (0..2)
                            .map(|k| {
                                Complex::new(v2[k] * f[k], 0.0)
                                    * (-Complex::I * eps[k] * h * (j as f64 - i as f64)).exp()
                            })
                            .sum::<Complex>();
                }
                for m in 0..=ntau {
                    lam.lmix.raw_block_at_mut(i as i64, m as i64)[0] = Complex::new(0.0, 1.0)
                        * (0..2)
                            .map(|k| {
                                Complex::new(v2[k], 0.0)
                                    * (-Complex::I * eps[k] * h * i as f64).exp()
                                    * (-eps[k] * beta * m as f64 / ntau as f64).exp()
                            })
                            .sum::<Complex>();
                }
            }
            Bath { nt, lam }
        }
    }

    #[test]
    fn line_reads_match_the_raw_points() {
        let b = Bath::new(20, 40);
        let n = b.nt;
        let line = TwoTimeLine::new(&b.lam, n, 1e-10, 32);
        assert_eq!(line.ranks(), (2, 2, 2), "ranks of a two-pole bath");
        assert!(line.relative_residuals().iter().all(|r| *r <= 1e-10));
        let mut worst = 0.0f64;
        for i in 0..=n as i64 {
            for j in 0..=i {
                worst = worst.max((line.gtr(i, j) - gtr_c(&b.lam, i, j)).abs());
                worst = worst.max((line.les(j, i) - les_c(&b.lam, j, i)).abs());
                worst = worst.max((line.les(i, j) - les_c(&b.lam, i, j)).abs());
            }
            for m in 0..=40 {
                worst = worst.max((line.tv(i, m) - tv_c(&b.lam, i, m)).abs());
                worst = worst.max((line.vt(m, i) - super::super::vt_c(&b.lam, m, i)).abs());
            }
        }
        assert!(worst < 1e-9, "line read deviation {worst}");
        // separable form of the conjugated mixed component
        let terms = line.vt_nterms();
        for t in 0..=n {
            for m in 0..=40i64 {
                let mut acc = Complex::ZERO;
                for q in 0..terms {
                    let (profile, factor) = line.vt_term(q);
                    acc += factor[t] * profile[m as usize];
                }
                assert!(
                    (acc - line.vt(m, t as i64)).abs() < 1e-12,
                    "vt term {t} {m}"
                );
            }
        }
    }

    /// A smooth channel that is not translation invariant: greater and
    /// lesser `-i` times a smooth symmetric kernel (so that the
    /// completed triangles are smooth and of an intermediate rank),
    /// mixed `-i` times a smooth function of the two times, stored as
    /// the line reads them (`gtr = ret - les^dag` in the triangle, the
    /// contact `ret + les`): `ret = -0.7 i K` and `less = -0.3 i K`
    /// give `gtr = -i K` and `les = -0.3 i K` everywhere.
    fn smooth_channel(nt: usize, ntau: usize) -> ContourGreen {
        let (h, beta) = (0.1f64, 5.0f64);
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let mut lam = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        // a Gaussian ridge times a smooth symmetric factor: smooth, not
        // a finite sum of separable terms, of an intermediate rank
        let kernel = |ti: f64, tj: f64| (-(ti - tj).powi(2) / 0.3).exp() * (1.0 + ti * tj / 4.0);
        for i in 0..=nt {
            for j in 0..=i {
                let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
                let k = kernel(ti, tj);
                lam.ret.raw_block_at_mut(i as i64, j as i64)[0] = -Complex::I * 0.7 * k;
                lam.less.raw_block_at_mut(j as i64, i as i64)[0] = -Complex::I * 0.3 * k;
            }
            for m in 0..=ntau {
                let (ti, tau) = (0.1 * i as f64, beta * m as f64 / ntau as f64);
                lam.lmix.raw_block_at_mut(i as i64, m as i64)[0] = -Complex::I
                    * (-((0.7 * ti - tau).powi(2)) / 0.5).exp()
                    * (1.0 + ti * tau / 8.0);
            }
        }
        lam
    }

    /// Largest deviation of the reads of `line` from the direct reads
    /// of `lam` over the window of the line, relative to the largest
    /// magnitude read.
    fn line_deviation(lam: &ContourGreen, line: &TwoTimeLine<'_>, n: usize) -> f64 {
        let ntau = lam.ntau as usize;
        let (mut scale, mut worst) = (0.0f64, 0.0f64);
        let mut check = |a: Complex, b: Complex| {
            scale = scale.max(b.abs());
            worst = worst.max((a - b).abs());
        };
        for i in 0..=n as i64 {
            for j in 0..=i {
                check(line.gtr(i, j), gtr_c(lam, i, j));
                check(line.les(j, i), les_c(lam, j, i));
            }
            for m in 0..=ntau as i64 {
                check(line.tv(i, m), tv_c(lam, i, m));
                check(line.vt(m, i), super::super::vt_c(lam, m, i));
            }
        }
        worst / scale
    }

    /// The backward channel the driver builds from a forward one
    /// (`dmft::set_bwd_from_fwd_tstp`) reads through the mirror of the
    /// forward line: within the tolerance of its own data, at the ranks
    /// of the forward line, without a decomposition from scratch. The
    /// equal-time entries are no exception when the greater component of
    /// the forward channel has a real part at equal times (as the solver's
    /// does, at the 1e-8 level): the mirror differs there, by twice that
    /// real part, and the line reads those entries from the data.
    #[test]
    fn backward_line_is_the_mirror_of_the_forward_one() {
        let (nt, ntau, n, tol) = (30usize, 16usize, 20usize, 1e-10f64);
        let mut fwd = smooth_channel(nt, ntau);
        for i in 0..=nt {
            fwd.ret.raw_block_at_mut(i as i64, i as i64)[0] +=
                Complex::new(1.0e-8 * (i as f64 + 1.0), 0.0);
        }
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, 0.1 * nt as f64, 5.0);
        let mut bwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for t in 0..=nt as i64 {
            crate::dmft::set_bwd_from_fwd_tstp(t, &mut bwd, &fwd);
        }
        let mut cache = LineCache::new();
        let f = cache.line(&fwd, n, tol, usize::MAX);
        let b = cache.mirror_line(&bwd, &fwd, n, tol, usize::MAX);
        eprintln!(
            "forward: ranks {:?}, rel {:?}, dev {:.3e}; backward: rel {:?}, dev {:.3e}",
            f.ranks(),
            f.relative_residuals(),
            line_deviation(&fwd, &f, n),
            b.relative_residuals(),
            line_deviation(&bwd, &b, n)
        );
        assert_eq!(cache.mirrored, 1, "the backward line is mirrored");
        assert_eq!(cache.from_scratch, 1, "only the forward line is decomposed");
        // the greater and the lesser components are swapped
        assert_eq!(b.ranks(), (f.ranks().1, f.ranks().0, f.ranks().2));
        assert!(line_deviation(&bwd, &b, n) <= tol);
        // the equal-time entries are the data themselves, on either line
        for i in 0..=n as i64 {
            assert_eq!(b.gtr(i, i), gtr_c(&bwd, i, i));
            assert_eq!(b.les(i, i), les_c(&bwd, i, i));
            assert_eq!(f.gtr(i, i), gtr_c(&fwd, i, i));
            assert_eq!(f.les(i, i), les_c(&fwd, i, i));
        }
    }

    /// Rewrite the real-time row `t` of the channel (its greater and
    /// lesser components), as the driver's inner iterations of a step do.
    fn rewrite_row(lam: &mut ContourGreen, t: usize) {
        let d = Complex::new(3.0e-3, -1.0e-3);
        for j in 0..=t {
            lam.ret.raw_block_at_mut(t as i64, j as i64)[0] += d;
            lam.less.raw_block_at_mut(j as i64, t as i64)[0] -= d;
        }
    }

    /// A channel whose last row is rewritten after its line was made (the
    /// driver's last inner iteration of a step writes that row once more):
    /// the lines that follow are completed from the kept decompositions
    /// with that row aside, without a decomposition from scratch.
    #[test]
    fn a_rewritten_last_row_costs_no_decomposition_from_scratch() {
        let (nt, ntau, n, tol) = (30usize, 16usize, 20usize, 1e-10f64);
        let mut lam = smooth_channel(nt, ntau);
        let mut cache = LineCache::new();
        let _ = cache.line(&lam, n - 2, tol, usize::MAX);
        let _ = cache.line(&lam, n - 1, tol, usize::MAX);
        rewrite_row(&mut lam, n - 1);
        let before = cache.from_scratch;
        // the first inner iteration of the next step
        let l = cache.line(&lam, n, tol, usize::MAX);
        assert_eq!(
            cache.from_scratch, before,
            "the next window is completed from the kept one, its last row aside"
        );
        assert!(line_deviation(&lam, &l, n) <= tol);
        // the second inner iteration of that step: its row is rewritten
        rewrite_row(&mut lam, n);
        let l = cache.line(&lam, n, tol, usize::MAX);
        assert_eq!(
            cache.from_scratch, before,
            "the same window is completed from its own line, its last row aside"
        );
        assert!(line_deviation(&lam, &l, n) <= tol);
    }

    /// A channel whose window grows one row at a time (fewer windows
    /// than the periodic rebuild): the line of every window is completed
    /// from the one before it, stays within the tolerance like a
    /// decomposition from scratch, and keeps a rank close to the optimal
    /// one.
    #[test]
    fn completed_lines_track_the_lines_decomposed_from_scratch() {
        let (nt, ntau, tol) = (30usize, 16usize, 1e-10f64);
        let lam = smooth_channel(nt, ntau);
        let mut cache = LineCache::new();
        let (mut worst_rank_excess, mut worst_rel) = (0isize, 0.0f64);
        for n in 2..=nt {
            let kept = cache.line(&lam, n, tol, 64);
            let fresh = TwoTimeLine::new_svd(&lam, n, tol, 64);
            let (rk, rs) = (kept.ranks(), fresh.ranks());
            let rel = kept.relative_residuals();
            eprintln!("window {n}: ranks kept {rk:?} vs from scratch {rs:?}, rel {rel:?}");
            assert!(rel.iter().all(|r| *r <= tol), "window {n}: rel {rel:?}");
            let dev = line_deviation(&lam, &kept, n);
            assert!(dev <= tol, "window {n}: line reads deviate by {dev:.3e}");
            for (k, s) in [rk.0, rk.1, rk.2].iter().zip([rs.0, rs.1, rs.2]) {
                worst_rank_excess = worst_rank_excess.max(*k as isize - s as isize);
            }
            worst_rel = worst_rel.max(rel[0].max(rel[1]).max(rel[2]));
        }
        eprintln!("worst rank excess {worst_rank_excess}, worst rel {worst_rel:.3e}");
        assert_eq!(
            cache.from_scratch, 1,
            "only the first window is decomposed from scratch"
        );
        assert!(
            worst_rank_excess <= 2,
            "the completed lines keep at most two more terms: {worst_rank_excess}"
        );
    }

    /// The inner iterations of a time step rewrite the new row of the
    /// bath (zero at the first one): the line of the step follows it
    /// from the kept window of the step before, at the rank of the bath.
    #[test]
    fn cache_follows_the_inner_iterations_of_a_time_step() {
        let tol = 1e-10f64;
        let mut b = Bath::new(20, 40);
        let mut cache = LineCache::new();
        let _ = cache.line(&b.lam, 19, tol, 32);
        // first inner iteration of step 20: its row is still zero
        for j in 0..=20 {
            b.lam.ret.raw_block_at_mut(20, j)[0] = Complex::ZERO;
            b.lam.less.raw_block_at_mut(j, 20)[0] = Complex::ZERO;
        }
        for m in 0..=40 {
            b.lam.lmix.raw_block_at_mut(20, m)[0] = Complex::ZERO;
        }
        let line = cache.line(&b.lam, 20, tol, 32);
        assert_eq!(line.ranks(), (2, 2, 2), "a zero row adds no term");
        assert!(line_deviation(&b.lam, &line, 20) <= tol);
        // the bath writes the row of step 20
        let fresh = Bath::new(20, 40);
        for j in 0..=20 {
            b.lam.ret.raw_block_at_mut(20, j)[0] = fresh.lam.ret.raw_block_at(20, j)[0];
            b.lam.less.raw_block_at_mut(j, 20)[0] = fresh.lam.less.raw_block_at(j, 20)[0];
        }
        for m in 0..=40 {
            b.lam.lmix.raw_block_at_mut(20, m)[0] = fresh.lam.lmix.raw_block_at(20, m)[0];
        }
        let line = cache.line(&b.lam, 20, tol, 32);
        assert_eq!(line.ranks(), (2, 2, 2), "the rank of the two-pole bath");
        assert!(line_deviation(&b.lam, &line, 20) <= tol);
        assert_eq!(
            cache.from_scratch, 1,
            "no decomposition from scratch behind the kept window"
        );
    }

    /// Data rewritten under the address of a kept channel (a new DMFT
    /// iteration) is never read through the kept decompositions: the
    /// whole window is checked against the data at every use.
    #[test]
    fn cache_does_not_read_rewritten_data_through_a_kept_line() {
        let tol = 1e-10f64;
        let mut b = Bath::new(20, 40);
        let mut cache = LineCache::new();
        let _ = cache.line(&b.lam, 20, tol, 32);
        for i in 0..=20 {
            for j in 0..=i {
                for z in b.lam.ret.raw_block_at_mut(i, j) {
                    *z = *z * 1.1;
                }
                for z in b.lam.less.raw_block_at_mut(j, i) {
                    *z = *z * 1.1;
                }
            }
            for m in 0..=40 {
                for z in b.lam.lmix.raw_block_at_mut(i, m) {
                    *z = *z * 1.1;
                }
            }
        }
        let line = cache.line(&b.lam, 20, tol, 32);
        assert!(
            line_deviation(&b.lam, &line, 20) <= tol,
            "the line follows the rewritten data"
        );
        assert_eq!(
            cache.from_scratch, 2,
            "the rewritten window is decomposed from scratch"
        );
    }

    /// The lines of a bath without hybridization are empty on every
    /// window.
    #[test]
    fn zero_bath_lines_stay_empty_across_the_windows() {
        let contour = Contour::new(6, 8, 1, 1, 0.6, 5.0);
        let lam = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut cache = LineCache::new();
        for n in 1..=6 {
            let line = cache.line(&lam, n, 1e-9, 16);
            assert_eq!(line.ranks(), (0, 0, 0), "window {n}");
        }
        assert_eq!(cache.from_scratch, 1);
    }

    /// Cost of the completed lines against decompositions from scratch
    /// on a large window.
    #[test]
    #[ignore = "timing diagnostic"]
    fn completed_lines_against_decompositions_from_scratch_in_time() {
        let (nt, ntau, tol) = (300usize, 250usize, 1e-9f64);
        let lam = smooth_channel(nt, ntau);
        let mut cache = LineCache::new();
        let start = std::time::Instant::now();
        let mut ranks = (0, 0, 0);
        for n in 2..=nt {
            // the self-energy and the Green's functions of a step share
            // the line of its window
            ranks = cache.line(&lam, n, tol, usize::MAX).ranks();
            let _ = cache.line(&lam, n, tol, usize::MAX);
        }
        let completed = start.elapsed();
        let start = std::time::Instant::now();
        for n in (nt - 8)..=nt {
            let _ = TwoTimeLine::new_svd(&lam, n, tol, usize::MAX);
        }
        let scratch = start.elapsed() / 9;
        eprintln!(
            "window {nt}: ranks {ranks:?}; completed lines for the windows 2..={nt} (twice each): {completed:?}; one decomposition from scratch near window {nt}: {scratch:?}"
        );
        assert!(cache.from_scratch <= nt / REBUILD_EVERY + 1);
        assert!(completed < scratch * nt as u32);
    }

    fn fit_svd(data: &[Complex], rows: usize, cols: usize, support: Support, tol: f64) -> LowRank {
        let m = Masked::new(rows, cols, data, support);
        factorize_svd(&m, tol * m.max_abs(), rows.max(cols))
    }

    #[test]
    fn svd_exact_low_rank_is_recovered() {
        // two real-frequency exponentials with purely imaginary
        // coefficients: the Hermitian mirror of the triangle is the same
        // two exponentials (the structure of a bath greater function)
        let n = 12usize;
        let mut data = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..=i {
                let d = 0.1 * (i - j) as f64;
                data[i * n + j] = Complex::new(0.0, -1.0)
                    * (Complex::new(0.7, 0.0) * (-Complex::I * 2.0 * d).exp()
                        + Complex::new(0.3, 0.0) * (-Complex::I * 3.0 * d).exp());
            }
        }
        let f = fit_svd(&data, n, n, Support::Lower, 1e-12);
        assert_eq!(f.rank(), 2, "rank of an exact rank-2 kernel");
        assert!(f.max_abs < 1e-12, "residual {}", f.max_abs);
    }

    #[test]
    fn svd_reaches_the_optimal_rank_of_a_general_separable_kernel() {
        // -i times a REAL kernel symmetric in the two times, an exact
        // rank-3 sum of separable terms that is NOT a sum of
        // exponentials in the time difference: not translation
        // invariant, and its Hermitian mirror is itself
        let n = 40usize;
        let mut data = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..=i {
                let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
                data[i * n + j] = Complex::new(
                    0.0,
                    -(ti.cos() * tj.cos() + 0.5 * (-0.3 * (ti + tj)).exp() * (1.0 + ti * tj / 4.0)),
                );
            }
        }
        let svd = fit_svd(&data, n, n, Support::Lower, 1e-12);
        let cross = fit(&data, n, n, Support::Lower, 1e-12);
        eprintln!(
            "general separable kernel at 1e-12: rank {} (SVD) vs {} (cross approximation)",
            svd.rank(),
            cross.rank()
        );
        assert!(svd.max_abs <= 1e-12, "residual {}", svd.max_abs);
        assert_eq!(svd.rank(), 3, "rank of an exact rank-3 kernel");
    }

    #[test]
    fn svd_smooth_kernel_residual_is_that_of_the_returned_terms() {
        // -i times a REAL symmetric kernel that is smooth but not a
        // finite sum of separable terms, so the terms are cut at an
        // intermediate rank: the residual reported for the cut has to
        // be the residual of the returned terms themselves (recomputed
        // from them) and to meet the tolerance
        let n = 40usize;
        let mut data = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..=i {
                let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
                data[i * n + j] = -Complex::I
                    * (-(ti - tj).powi(2) / 0.3 - (ti + tj) / 4.0).exp()
                    * (1.0 + ti * tj / 4.0);
            }
        }
        let tol = 1e-10f64;
        let scale = data.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        let f = fit_svd(&data, n, n, Support::Lower, tol);
        assert!(
            f.rank() > 2 && f.rank() < n,
            "rank {} of a smooth kernel",
            f.rank()
        );
        assert!(f.max_abs <= tol * scale, "residual {}", f.max_abs / scale);
        let m = Masked::new(n, n, &data, Support::Lower);
        let again = m.residual(&f.a, &f.b);
        assert!(
            (again - f.max_abs).abs() <= 1e-12 * scale,
            "reported residual {} vs {} recomputed from the returned terms",
            f.max_abs / scale,
            again / scale
        );
        assert!(
            again <= tol * scale,
            "recomputed residual {}",
            again / scale
        );
    }

    #[test]
    fn svd_converges_on_an_exactly_dependent_column() {
        // a square mixed component at the time step n = ntau, seen at the
        // first inner iteration of the step: its last row is still zero,
        // so the columns are exactly dependent. Without the rule for
        // negligible columns the Jacobi iteration never settles on it.
        let n = 12usize;
        let mut data = vec![Complex::ZERO; n * n];
        for i in 0..n - 1 {
            for j in 0..n {
                let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
                data[i * n + j] = Complex::new(1.0, 0.1 * ti)
                    * (-(ti - tj).powi(2) / 0.3 - (ti + tj) / 4.0).exp()
                    * (1.0 + ti * tj / 4.0)
                    + Complex::new(0.3, -0.2) * (-(ti - 2.0 * tj).powi(2) / 0.5).exp();
            }
        }
        let columns: Vec<Vec<Complex>> = (0..n)
            .map(|j| (0..n).map(|i| data[i * n + j]).collect())
            .collect();
        let (sigma, u, v) = svd_columns(columns).expect("the Jacobi iteration settles");
        let live = sigma.iter().filter(|s| **s > 0.0).count();
        assert_eq!(live, n - 1, "singular values above the rounding level");
        // A = U Sigma V^dag reproduces the data to rounding
        let mut err2 = 0.0f64;
        let mut norm2 = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let mut acc = Complex::ZERO;
                for k in 0..n {
                    acc += u[k][i] * sigma[k] * v[k][j].conj();
                }
                err2 += (acc - data[i * n + j]).abs_sqr();
                norm2 += data[i * n + j].abs_sqr();
            }
        }
        assert!(
            err2 <= 1e-26 * norm2,
            "reconstruction error {} (squared, relative)",
            err2 / norm2
        );
    }

    #[test]
    fn svd_wide_matrix_is_decomposed_through_its_transpose() {
        // more columns than rows (the shape of a mixed component on a
        // long Matsubara axis), an exact rank-2 kernel of complex
        // non-exponential factors
        let (rows, cols) = (5usize, 9usize);
        let mut data = vec![Complex::ZERO; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let (ti, tj) = (0.3 * i as f64, 0.2 * j as f64);
                data[i * cols + j] = Complex::new(0.7, -0.2) * (ti + 1.0) * (Complex::I * tj).exp()
                    + Complex::new(-0.4, 0.5) * ti.cos() * (-tj * tj / 4.0).exp();
            }
        }
        let f = fit_svd(&data, rows, cols, Support::Full, 1e-12);
        assert_eq!(f.rank(), 2, "rank of an exact rank-2 kernel");
        assert!(f.max_abs < 1e-12, "residual {}", f.max_abs);
        // and the square case through the same factors
        let mut square = vec![Complex::ZERO; cols * cols];
        for i in 0..cols {
            for j in 0..cols {
                let (ti, tj) = (0.1 * i as f64, 0.2 * j as f64);
                square[i * cols + j] =
                    Complex::new(0.7, -0.2) * (ti + 1.0) * (Complex::I * tj).exp()
                        + Complex::new(-0.4, 0.5) * ti.cos() * (-tj * tj / 4.0).exp();
            }
        }
        let g = fit_svd(&square, cols, cols, Support::Full, 1e-12);
        assert_eq!(g.rank(), 2, "rank of an exact rank-2 kernel (square)");
        assert!(g.max_abs < 1e-12, "residual {}", g.max_abs);
    }

    #[test]
    fn svd_line_reads_match_the_raw_points() {
        let b = Bath::new(20, 40);
        let n = b.nt;
        let line = TwoTimeLine::new_svd(&b.lam, n, 1e-12, 32);
        assert_eq!(line.ranks(), (2, 2, 2), "ranks of a two-pole bath");
        assert!(line.relative_residuals().iter().all(|r| *r <= 1e-12));
        let mut worst = 0.0f64;
        for i in 0..=n as i64 {
            for j in 0..=i {
                worst = worst.max((line.gtr(i, j) - gtr_c(&b.lam, i, j)).abs());
                worst = worst.max((line.les(j, i) - les_c(&b.lam, j, i)).abs());
                worst = worst.max((line.les(i, j) - les_c(&b.lam, i, j)).abs());
            }
            for m in 0..=40 {
                worst = worst.max((line.tv(i, m) - tv_c(&b.lam, i, m)).abs());
                worst = worst.max((line.vt(m, i) - super::super::vt_c(&b.lam, m, i)).abs());
            }
        }
        assert!(worst < 1e-11, "line read deviation {worst}");
        // separable form of the conjugated mixed component
        let terms = line.vt_nterms();
        for t in 0..=n {
            for m in 0..=40i64 {
                let mut acc = Complex::ZERO;
                for q in 0..terms {
                    let (profile, factor) = line.vt_term(q);
                    acc += factor[t] * profile[m as usize];
                }
                assert!(
                    (acc - line.vt(m, t as i64)).abs() < 1e-12,
                    "vt term {t} {m}"
                );
            }
        }
    }
}
