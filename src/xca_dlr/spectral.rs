// Project : nQIST
// File    : src/xca_dlr/spectral.rs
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
mod tests {
    use super::*;

    /// Deterministic pseudo-random number in `[-0.5, 0.5)`.
    fn rnd(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    #[test]
    fn jacobi_svd_factors_a_matrix_and_solves_least_squares() {
        let (m, n) = (40usize, 7usize);
        let mut seed = 20261201u64;
        let mut cols: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                (0..m)
                    .map(|_| rnd(&mut seed) * 3.0f64.powi(-(j as i32)))
                    .collect()
            })
            .collect();
        // the last column is an exact combination of three others
        for i in 0..m {
            cols[6][i] = cols[0][i] - 2.0 * cols[1][i] + 0.5 * cols[3][i];
        }
        let svd = JacobiSvd::new(cols.clone()).unwrap();
        let (mut worst_factorization, mut worst_orthogonality) = (0.0f64, 0.0f64);
        for i in 0..n {
            assert!(i == 0 || svd.sigma[i] <= svd.sigma[i - 1]);
            for j in 0..n {
                let uu: f64 = (0..m).map(|l| svd.u[i][l] * svd.u[j][l]).sum();
                let vv: f64 = (0..n).map(|l| svd.v[i][l] * svd.v[j][l]).sum();
                let delta = if i == j { 1.0 } else { 0.0 };
                worst_orthogonality = worst_orthogonality
                    .max((uu - delta).abs())
                    .max((vv - delta).abs());
            }
            for l in 0..m {
                for k in 0..n {
                    let a: f64 = (0..n)
                        .map(|q| svd.u[q][l] * svd.sigma[q] * svd.v[q][k])
                        .sum();
                    worst_factorization = worst_factorization.max((a - cols[k][l]).abs());
                }
            }
        }
        println!(
            "40 x 7 Jacobi SVD: max |U S V^T - A| = {worst_factorization:.3e}, max orthogonality defect = {worst_orthogonality:.3e}"
        );
        assert!(worst_factorization < 1e-14 && worst_orthogonality < 1e-14);
        // the smallest right singular vector is the dependency between the columns
        let v = svd.smallest_right_vector();
        let want = [1.0, -2.0, 0.0, 0.5, 0.0, 0.0, -1.0];
        let norm = want.iter().map(|x| x * x).sum::<f64>().sqrt();
        let sign = if v[0] * want[0] >= 0.0 { 1.0 } else { -1.0 };
        let dev = v
            .iter()
            .zip(want)
            .map(|(&a, w)| (a * sign - w / norm).abs())
            .fold(0.0f64, f64::max);
        println!(
            "smallest singular value {}, the dependency of the columns is recovered to {dev:.3e}",
            svd.sigma[6]
        );
        assert!(dev < 1e-12);
        // least squares on the six independent columns recovers an exact solution
        let independent: Vec<Vec<f64>> = cols[..6].to_vec();
        let x: Vec<Complex> = (0..12)
            .map(|_| Complex::new(2.0 * rnd(&mut seed), 2.0 * rnd(&mut seed)))
            .collect();
        let mut b = vec![Complex::ZERO; m * 2];
        for l in 0..m {
            for j in 0..2 {
                for k in 0..6 {
                    b[l * 2 + j] += x[k * 2 + j] * independent[k][l];
                }
            }
        }
        let solved = JacobiSvd::new(independent.clone())
            .unwrap()
            .solve(&b, 2, 1e-14);
        let dev = solved
            .iter()
            .zip(&x)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        println!("least-squares solution of a full-rank system recovered to {dev:.3e}");
        assert!(dev < 1e-11);
        // a zero column is dropped instead of spoiling the solution
        let mut with_zero = independent;
        with_zero.push(vec![0.0; m]);
        let solved = JacobiSvd::new(with_zero).unwrap().solve(&b, 2, 1e-14);
        assert_eq!(solved[12].abs_sqr() + solved[13].abs_sqr(), 0.0);
        assert!(
            solved[..12]
                .iter()
                .zip(&x)
                .all(|(&a, &b)| (a - b).abs() < 1e-11)
        );
        assert!(JacobiSvd::new(vec![]).is_err());
        assert!(JacobiSvd::new(vec![vec![1.0], vec![1.0, 2.0]]).is_err());
    }

    #[test]
    fn eigenvalues_of_complex_matrices() {
        // the companion matrix of (z - 1)(z - 2)...(z - 8) has the eigenvalues 1 .. 8
        let n = 8usize;
        let mut poly = vec![1.0f64];
        for k in 1..=n {
            let mut next = vec![0.0; poly.len() + 1];
            for (i, &c) in poly.iter().enumerate() {
                next[i] += c;
                next[i + 1] -= k as f64 * c;
            }
            poly = next;
        }
        let mut a = vec![Complex::ZERO; n * n];
        for i in 1..n {
            a[i * n + i - 1] = Complex::ONE;
        }
        for i in 0..n {
            a[i * n + n - 1] = Complex::new(-poly[n - i], 0.0);
        }
        let mut eig = eigenvalues(&a, n).unwrap();
        eig.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
        let dev = eig
            .iter()
            .enumerate()
            .map(|(i, &e)| (e.re - (i + 1) as f64).hypot(e.im))
            .fold(0.0f64, f64::max);
        println!(
            "companion matrix of degree {n}: the eigenvalues 1 .. 8 are recovered to {dev:.3e}"
        );
        assert!(dev < 1e-9);
        // a badly scaled matrix: the block [[1e-8, 1], [0, 2e-8]] and the
        // symmetric block [[1e8, 1e8], [1e8, -1e8]] (eigenvalues +-sqrt(2) 1e8)
        // under a similarity of condition number 1e12 (possible only with balancing)
        let roots = 2.0f64.sqrt() * 1e8;
        let targets = [1e-8, 2e-8, roots, -roots];
        let entries = [
            (0, 1e-8),
            (1, 1.0),
            (5, 2e-8),
            (10, 1e8),
            (11, 1e8),
            (14, 1e8),
            (15, -1e8),
        ];
        let scale = [1e6, 1e-6, 1e5, 1e-5];
        let mut a = vec![Complex::ZERO; 16];
        for &(index, value) in &entries {
            let (i, j) = (index / 4, index % 4);
            a[index] = Complex::new(value * scale[j] / scale[i], 0.0);
        }
        let eig = eigenvalues(&a, 4).unwrap();
        for &t in &targets {
            let dev = eig
                .iter()
                .map(|e| (*e - t).abs())
                .fold(f64::INFINITY, f64::min);
            println!("badly scaled 4 x 4 matrix: the eigenvalue {t:.0e} is recovered to {dev:.3e}");
            assert!(dev < 1e-6 * t.abs());
        }
        assert!(eigenvalues(&a, 3).is_err());
    }

    #[test]
    fn arrowhead_roots_vanish_the_denominator() {
        let mut seed = 20261202u64;
        for m in 1..=6 {
            // m conjugate pairs of support points with random weights
            let (mut z, mut w) = (Vec::new(), Vec::new());
            for j in 0..m {
                let zj = Complex::new(0.3 * rnd(&mut seed), 3.0 * (j as f64 + 0.4));
                let wj = Complex::new(rnd(&mut seed), rnd(&mut seed));
                z.push(zj);
                z.push(zj.conj());
                w.push(wj);
                w.push(wj.conj());
            }
            let roots = arrowhead_roots(&z, &w).unwrap();
            assert_eq!(roots.len(), 2 * m - 1);
            let mut worst = 0.0f64;
            for &r in &roots {
                let (d, scale) = w
                    .iter()
                    .zip(&z)
                    .fold((Complex::ZERO, 0.0f64), |(acc, s), (&wi, &zi)| {
                        (acc + wi / (r - zi), s + wi.abs() / (r - zi).abs())
                    });
                worst = worst.max(d.abs() / scale.max(1e-300));
            }
            println!(
                "arrowhead with {m} conjugate pairs: max |d(root)| relative to its terms = {worst:.3e}"
            );
            assert!(worst < 1e-9);
            assert!(
                roots
                    .windows(2)
                    .all(|p| p[0].re < p[1].re || (p[0].re == p[1].re && p[0].im <= p[1].im))
            );
            let basis = null_basis(&w);
            assert_eq!(basis.len(), 2 * m - 1);
            for (i, v) in basis.iter().enumerate() {
                let constraint = v
                    .iter()
                    .zip(&w)
                    .fold(Complex::ZERO, |acc, (&vi, &wi)| acc + wi * vi);
                let norm = v.iter().map(|c| c.abs_sqr()).sum::<f64>();
                assert!(constraint.abs() < 1e-14 && (norm - 1.0).abs() < 1e-14);
                for (j, u) in basis.iter().enumerate() {
                    let ip = v
                        .iter()
                        .zip(u)
                        .map(|(&a, &b)| a.conj() * b)
                        .sum::<Complex>();
                    assert!(ip.abs() < 1e-14 || i == j);
                }
            }
        }
        assert!(arrowhead_roots(&[], &[]).is_err());
        let (z, w) = (
            vec![Complex::ONE, Complex::I],
            vec![Complex::ONE, -Complex::ONE],
        );
        assert!(arrowhead_roots(&z, &w).is_err());
    }
}
