// Project : nQIST
// File    : src/xca/spectral.rs
// Purpose : real least squares by Jacobi SVD, eigenvalues of complex matrices

//! Dense real least squares and complex eigenvalues for the DLR-grid XCA,
//! used by the compression of the hybridization: a thin singular value
//! decomposition by the one-sided Jacobi method (Hestenes), the eigenvalues
//! of a general complex matrix (balancing, Householder reduction to
//! Hessenberg form, shifted QR iteration), and the poles of a barycentric
//! rational function, i.e. the finite eigenvalues of an arrowhead matrix
//! pencil.

use kadanoffbaym::complex::Complex;

/// Thin singular value decomposition `A = U Sigma V^T` of a real matrix
/// given by its columns, by the one-sided Jacobi method of Hestenes.
pub struct JacobiSvd {
    /// Rows of `A`.
    pub m: usize,
    /// Columns of `A`.
    pub n: usize,
    /// Singular values, in descending order.
    pub sigma: Vec<f64>,
    /// Left singular vectors (unit length), one per singular value.
    u: Vec<Vec<f64>>,
    /// Right singular vectors (unit length), one per singular value.
    v: Vec<Vec<f64>>,
}

/// A pair of columns is rotated as long as the cosine of their angle
/// exceeds this.
const JACOBI_TOL: f64 = 1e-15;
const JACOBI_MAX_SWEEPS: usize = 100;

impl JacobiSvd {
    /// Factors the matrix given by its `columns`, all of the same nonzero
    /// length. The right singular vector of the smallest singular value is
    /// resolved to about `eps sigma_max / (sigma_2 - sigma_min)`; forming
    /// the Gram matrix instead loses all accuracy when `sigma_min` is tiny.
    pub fn new(mut columns: Vec<Vec<f64>>) -> Result<Self, String> {
        let n = columns.len();
        let m = columns.first().map_or(0, |c| c.len());
        if n == 0 || m == 0 || columns.iter().any(|c| c.len() != m) {
            return Err(format!(
                "jacobi_svd: expected {n} columns of one nonzero length, got {m} rows"
            ));
        }
        let mut v: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut e = vec![0.0; n];
                e[i] = 1.0;
                e
            })
            .collect();
        let mut converged = false;
        for _ in 0..JACOBI_MAX_SWEEPS {
            let mut rotated = false;
            for p in 0..n {
                for q in p + 1..n {
                    let (mut alpha, mut beta, mut gamma) = (0.0f64, 0.0f64, 0.0f64);
                    for i in 0..m {
                        let (x, y) = (columns[p][i], columns[q][i]);
                        alpha += x * x;
                        beta += y * y;
                        gamma += x * y;
                    }
                    if gamma == 0.0 || gamma.abs() <= JACOBI_TOL * (alpha * beta).sqrt() {
                        continue;
                    }
                    rotated = true;
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = c * t;
                    for i in 0..m {
                        let (x, y) = (columns[p][i], columns[q][i]);
                        columns[p][i] = c * x - s * y;
                        columns[q][i] = s * x + c * y;
                    }
                    for i in 0..n {
                        let (x, y) = (v[p][i], v[q][i]);
                        v[p][i] = c * x - s * y;
                        v[q][i] = s * x + c * y;
                    }
                }
            }
            if !rotated {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err("jacobi_svd: the Jacobi iteration did not converge".to_string());
        }
        let sigma: Vec<f64> = columns
            .iter()
            .map(|c| c.iter().map(|x| x * x).sum::<f64>().sqrt())
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| sigma[b].partial_cmp(&sigma[a]).unwrap());
        let u: Vec<Vec<f64>> = order
            .iter()
            .map(|&i| {
                if sigma[i] > 0.0 {
                    columns[i]
                        .iter()
                        .map(|x| x / sigma[i])
                        .collect::<Vec<f64>>()
                } else {
                    vec![0.0; m]
                }
            })
            .collect();
        let v: Vec<Vec<f64>> = order.iter().map(|&i| v[i].clone()).collect();
        let sigma: Vec<f64> = order.iter().map(|&i| sigma[i]).collect();
        Ok(JacobiSvd { m, n, sigma, u, v })
    }

    /// Right singular vector of the smallest singular value: a unit
    /// vector, defined up to its sign.
    pub fn smallest_right_vector(&self) -> &[f64] {
        self.v.last().expect("at least one singular value")
    }

    /// Minimum-norm least-squares solution `X` of `A X = B`, with `B` of
    /// shape `m x k` (row-major). Singular values at or below `rcond`
    /// times the largest one are treated as zero.
    pub fn solve(&self, b: &[Complex], k: usize, rcond: f64) -> Vec<Complex> {
        let cut = rcond * self.sigma[0];
        let mut x = vec![Complex::ZERO; self.n * k];
        for i in 0..self.n {
            let s = self.sigma[i];
            if s <= cut {
                continue;
            }
            for j in 0..k {
                let mut beta = Complex::ZERO;
                for l in 0..self.m {
                    beta += b[l * k + j] * self.u[i][l];
                }
                let beta = beta / s;
                for c in 0..self.n {
                    x[c * k + j] += beta * self.v[i][c];
                }
            }
        }
        x
    }
}

/// Eigenvalues of the `n x n` complex matrix `a` (row-major): balancing,
/// Householder reduction to Hessenberg form and a shifted QR iteration
/// with Givens rotations. The order of the eigenvalues is unspecified.
pub fn eigenvalues(a: &[Complex], n: usize) -> Result<Vec<Complex>, String> {
    if a.len() != n * n {
        return Err(format!(
            "eigenvalues: expected an {n} x {n} matrix, got {} entries",
            a.len()
        ));
    }
    let mut h = a.to_vec();
    balance(&mut h, n);
    hessenberg(&mut h, n);
    qr_eigenvalues(&mut h, n)
}

/// The roots of `d(lambda) = sum_i w_i / (lambda - z_i)`: the finite
/// eigenvalues of the arrowhead pencil `A x = lambda B x` with
/// `A = [[0, w^T], [1, diag(z)]]` and `B = diag(0, 1, .., 1)` (its two
/// infinite eigenvalues are dropped), sorted by real and imaginary part.
///
/// With `v = V u` on the hyperplane `e^perp` of the constraint
/// `w^T v = 0`, where `e = w^* / |w|` and `V` is an orthonormal basis of
/// that hyperplane, the row along `e` gives
/// `x_0 = -(e^H diag(z) V u) / (e^H 1)`, and the remaining rows are the
/// standard eigenvalue problem `H u = lambda u` of size `n - 1` with
/// `H = V^H diag(z) V - (V^H 1) (e^H diag(z) V)^T / (e^H 1)`. This form is
/// accurate where the eigenvalues of `B A^-1` are not (a root near zero
/// makes `A` nearly singular).
pub fn arrowhead_roots(z: &[Complex], w: &[Complex]) -> Result<Vec<Complex>, String> {
    let n = z.len();
    let norm = w.iter().map(|c| c.abs_sqr()).sum::<f64>().sqrt();
    if n == 0 || w.len() != n || norm == 0.0 {
        return Err(
            "arrowhead_roots: empty or mismatched point and weight lists, or zero weights"
                .to_string(),
        );
    }
    let e: Vec<Complex> = w.iter().map(|c| c.conj() / norm).collect();
    let s = e.iter().fold(Complex::ZERO, |acc, c| acc + c.conj());
    if s.abs_sqr() == 0.0 {
        return Err("arrowhead_roots: the weights sum to zero (a pole at infinity)".to_string());
    }
    let basis = null_basis(w);
    let k = n - 1;
    let mut h = vec![Complex::ZERO; k * k];
    for (a, va) in basis.iter().enumerate() {
        let t = va.iter().fold(Complex::ZERO, |acc, c| acc + c.conj());
        for (b, vb) in basis.iter().enumerate() {
            let (mut vhzv, mut ezv) = (Complex::ZERO, Complex::ZERO);
            for l in 0..n {
                vhzv += va[l].conj() * z[l] * vb[l];
                ezv += e[l].conj() * z[l] * vb[l];
            }
            h[a * k + b] = vhzv - t * ezv / s;
        }
    }
    let mut roots = eigenvalues(&h, k)?;
    roots.sort_by(|x, y| {
        x.re.partial_cmp(&y.re)
            .unwrap()
            .then(x.im.partial_cmp(&y.im).unwrap())
    });
    Ok(roots)
}

/// Orthonormal basis (as columns) of the null space of `w^T` without
/// conjugation: unit vectors `v` with `sum_i w_i v_i = 0`, as the columns
/// `1 .. n` of the Householder reflector that maps `w^* / |w|` onto a
/// multiple of the first unit vector.
fn null_basis(w: &[Complex]) -> Vec<Vec<Complex>> {
    let n = w.len();
    if n < 2 {
        return vec![];
    }
    let norm = w.iter().map(|c| c.abs_sqr()).sum::<f64>().sqrt();
    if norm == 0.0 {
        return vec![];
    }
    let mut v: Vec<Complex> = w.iter().map(|c| c.conj() / norm).collect();
    let phase = if v[0].abs_sqr() == 0.0 {
        Complex::ONE
    } else {
        v[0] / v[0].abs()
    };
    v[0] += phase;
    let tau = 2.0 / v.iter().map(|c| c.abs_sqr()).sum::<f64>();
    (1..n)
        .map(|i| {
            (0..n)
                .map(|l| {
                    (if l == i { Complex::ONE } else { Complex::ZERO }) - v[l] * (tau * v[i].conj())
                })
                .collect()
        })
        .collect()
}

/// Diagonal similarity scaling that makes the row and column norms of
/// `a` comparable (Parlett and Reinsch, as in EISPACK `balanc`): for
/// row norms `c` and column norms `r`, a factor `f` with `c f ~ r / f`
/// is sought and row `i` is multiplied by `f`, column `i` by `1 / f`.
fn balance(a: &mut [Complex], n: usize) {
    const RADIX: f64 = 2.0;
    for _ in 0..100 {
        let mut changed = false;
        for i in 0..n {
            let (mut c, mut r) = (0.0f64, 0.0f64);
            for j in 0..n {
                if j != i {
                    c += a[i * n + j].abs();
                    r += a[j * n + i].abs();
                }
            }
            if c == 0.0 || r == 0.0 || !c.is_finite() || !r.is_finite() {
                continue;
            }
            // `c` is carried as `c f^2` while `f` is determined
            let (mut g, mut f) = (r / RADIX, 1.0f64);
            let s = c + r;
            while c < g && c.is_finite() && f.is_finite() {
                f *= RADIX;
                c *= RADIX * RADIX;
            }
            g *= RADIX;
            while c >= g && c.is_finite() && f.is_finite() {
                f /= RADIX;
                c /= RADIX * RADIX;
            }
            if f.is_finite() && f > 0.0 && (c + r) / f < 0.95 * s {
                changed = true;
                let column = 1.0 / f;
                for j in 0..n {
                    a[i * n + j] = a[i * n + j] * f;
                    a[j * n + i] = a[j * n + i] * column;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Unitary similarity transformation of `a` to upper Hessenberg form by
/// Householder reflectors.
fn hessenberg(a: &mut [Complex], n: usize) {
    for k in 0..n.saturating_sub(2) {
        let norm = (k + 1..n)
            .map(|i| a[i * n + k].abs_sqr())
            .sum::<f64>()
            .sqrt();
        let x0 = a[(k + 1) * n + k];
        if norm == 0.0 {
            continue;
        }
        let phase = if x0.abs_sqr() == 0.0 {
            Complex::ONE
        } else {
            x0 / x0.abs()
        };
        // the reflector maps the column below the diagonal onto -phase |x| e_1
        let mut v: Vec<Complex> = (k + 1..n).map(|i| a[i * n + k]).collect();
        v[0] += phase * norm;
        let tau = 2.0 / v.iter().map(|c| c.abs_sqr()).sum::<f64>();
        for col in k..n {
            let mut s = Complex::ZERO;
            for (l, i) in (k + 1..n).enumerate() {
                s += v[l].conj() * a[i * n + col];
            }
            let s = s * tau;
            for (l, i) in (k + 1..n).enumerate() {
                a[i * n + col] -= v[l] * s;
            }
        }
        for row in 0..n {
            let mut s = Complex::ZERO;
            for (l, col) in (k + 1..n).enumerate() {
                s += a[row * n + col] * v[l];
            }
            let s = s * tau;
            for (l, col) in (k + 1..n).enumerate() {
                a[row * n + col] -= s * v[l].conj();
            }
        }
        for i in k + 2..n {
            a[i * n + k] = Complex::ZERO;
        }
    }
}

/// Eigenvalues of an upper Hessenberg matrix: shifted QR steps with
/// Givens rotations on the active block `lo .. hi`.
fn qr_eigenvalues(h: &mut [Complex], n: usize) -> Result<Vec<Complex>, String> {
    let norm = h.iter().map(|c| c.abs()).fold(0.0f64, |m, x| m.max(x));
    let mut eig = vec![Complex::ZERO; n];
    let (mut hi, mut iter) = (n, 0usize);
    while hi > 0 {
        // split the active block above a negligible subdiagonal entry
        let mut lo = hi - 1;
        while lo > 0 {
            let test = h[(lo - 1) * n + lo - 1].abs() + h[lo * n + lo].abs();
            if h[lo * n + lo - 1].abs() <= f64::EPSILON * (if test > 0.0 { test } else { norm }) {
                h[lo * n + lo - 1] = Complex::ZERO;
                break;
            }
            lo -= 1;
        }
        match hi - lo {
            1 => {
                eig[hi - 1] = h[(hi - 1) * n + hi - 1];
                hi -= 1;
                iter = 0;
            }
            2 => {
                let (l1, l2) = eig_2x2(
                    h[(hi - 2) * n + hi - 2],
                    h[(hi - 2) * n + hi - 1],
                    h[(hi - 1) * n + hi - 2],
                    h[(hi - 1) * n + hi - 1],
                );
                eig[hi - 2] = l1;
                eig[hi - 1] = l2;
                hi -= 2;
                iter = 0;
            }
            _ => {
                iter += 1;
                if iter > 40 * n {
                    return Err("eigenvalues: the QR iteration did not converge".to_string());
                }
                // the Wilkinson shift, and every twelfth iteration an exceptional one
                let shift = if iter % 12 == 0 {
                    h[(hi - 1) * n + hi - 1] + h[(hi - 1) * n + hi - 2] * 0.75
                } else {
                    let (l1, l2) = eig_2x2(
                        h[(hi - 2) * n + hi - 2],
                        h[(hi - 2) * n + hi - 1],
                        h[(hi - 1) * n + hi - 2],
                        h[(hi - 1) * n + hi - 1],
                    );
                    let d = h[(hi - 1) * n + hi - 1];
                    if (l1 - d).abs_sqr() <= (l2 - d).abs_sqr() {
                        l1
                    } else {
                        l2
                    }
                };
                qr_step(h, n, lo, hi, shift);
            }
        }
    }
    Ok(eig)
}

/// One explicit single-shift QR step on the block `lo .. hi` of the
/// Hessenberg matrix `h`: `H - s I = Q R`, then `H <- R Q + s I`.
fn qr_step(h: &mut [Complex], n: usize, lo: usize, hi: usize, shift: Complex) {
    let mut rotations = Vec::with_capacity(hi - lo - 1);
    for i in lo..hi {
        h[i * n + i] -= shift;
    }
    // R = G_{hi-2} .. G_lo (H - s I), G_k acting on the rows k and k+1
    for k in lo..hi - 1 {
        let a = h[k * n + k];
        let b = h[(k + 1) * n + k];
        let r = (a.abs_sqr() + b.abs_sqr()).sqrt();
        let (c, s) = if r == 0.0 {
            (1.0, Complex::ZERO)
        } else if a.abs_sqr() == 0.0 {
            (0.0, Complex::ONE)
        } else {
            (a.abs() / r, (a / a.abs()) * b.conj() * (1.0 / r))
        };
        rotations.push((c, s));
        for j in k..hi {
            let (x, y) = (h[k * n + j], h[(k + 1) * n + j]);
            h[k * n + j] = x * c + y * s;
            h[(k + 1) * n + j] = x * (-s.conj()) + y * c;
        }
    }
    // R G_lo^H .. G_{hi-2}^H
    for (i, &(c, s)) in rotations.iter().enumerate() {
        let k = lo + i;
        for row in lo..=k + 1 {
            let (x, y) = (h[row * n + k], h[row * n + k + 1]);
            h[row * n + k] = x * c + y * s.conj();
            h[row * n + k + 1] = x * (-s) + y * c;
        }
    }
    for i in lo..hi {
        h[i * n + i] += shift;
    }
}

/// Eigenvalues of `[[a, b], [c, d]]`: the larger one first.
fn eig_2x2(a: Complex, b: Complex, c: Complex, d: Complex) -> (Complex, Complex) {
    let half = (a - d) * 0.5;
    let disc = csqrt(half * half + b * c);
    let (l1, l2) = (d + half + disc, d + half - disc);
    let det = a * d - b * c;
    let split = |big: Complex, small: Complex| {
        if big.abs_sqr() == 0.0 {
            small
        } else {
            det / big
        }
    };
    if l1.abs_sqr() >= l2.abs_sqr() {
        (l1, split(l1, l2))
    } else {
        (l2, split(l2, l1))
    }
}

/// Principal square root.
fn csqrt(z: Complex) -> Complex {
    let r = z.abs();
    let re = ((r + z.re) / 2.0).max(0.0).sqrt();
    let mut im = ((r - z.re) / 2.0).max(0.0).sqrt();
    if z.im < 0.0 {
        im = -im;
    }
    Complex::new(re, im)
}

#[cfg(test)]
#[path = "../../tests/units/xca/spectral_tests.rs"]
mod tests;
