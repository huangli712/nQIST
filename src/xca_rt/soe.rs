// Project : nQIST (real-time XCA)
// File    : src/xca_rt/soe.rs
// Purpose : the sum-of-exponentials numerics of the real-time
//           hybridization fits: Hankel rank estimate, Prony
//           annihilator, Durand-Kerner roots and the Jacobi
//           eigensolver / one-sided SVD they rest on

use kadanoffbaym::complex::Complex;

/// Jacobi eigenvalue decomposition of a real symmetric `n x n` matrix
/// (consumes `a`). Returns `(values, vectors)` column-major with
/// `a = V diag(values) V^T`.
pub(crate) fn jacobi_eigh(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..50 * n.max(2) * n.max(2) {
        let mut off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off < 1.0e-16 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1.0e-30 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let values: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    (values, v)
}

pub(crate) fn cdiv(a: Complex, b: Complex) -> Complex {
    let d = b.re * b.re + b.im * b.im;
    Complex::new(
        (a.re * b.re + a.im * b.im) / d,
        (a.im * b.re - a.re * b.im) / d,
    )
}

/// Half the numerical rank of the stacked real Hankel matrix of the
/// samples: the exponential order estimate the growth loop starts
/// from (the complex rank of an exact order-p sum is p, its stacked
/// real rank 2p).
pub(crate) fn hankel_order(values: &[Complex], pmax: usize) -> usize {
    let n = values.len() - 1;
    let cols = ((n + 1) / 2).min(pmax + 2).max(2);
    if n + 1 < cols + 2 {
        return 1;
    }
    let rows = n + 1 - cols;
    let c2 = 2 * cols;
    let mut a = vec![0.0f64; 2 * rows * c2];
    for m in 0..rows {
        for k in 0..cols {
            let v = values[m + k];
            a[m * c2 + k] = v.re;
            a[m * c2 + cols + k] = -v.im;
            a[(rows + m) * c2 + k] = v.im;
            a[(rows + m) * c2 + cols + k] = v.re;
        }
    }
    let (_, sigma, _) = jacobi_svd(a, 2 * rows, c2);
    let smax = sigma.iter().cloned().fold(0.0f64, f64::max).max(1.0e-300);
    let rank = sigma.iter().filter(|s| **s > 1.0e-9 * smax).count();
    ((rank + 1) / 2).clamp(1, pmax)
}

/// Prony annihilator of order `p`: a complex vector `a` with
/// `sum_{k=0..p} a_k v_{m+k} = 0` for every `m` with `m + p <= n`, the
/// null vector of the `(n - p + 1) x (p + 1)` Hankel matrix of the
/// samples. Its null space is the span of `a` and `i a`, so the null
/// vector of the stacked real matrix `[Re H, -Im H; Im H, Re H]` is
/// `a` up to a complex factor, which the roots of `sum_k a_k z^k` do
/// not see. Returns `None` when the sample count cannot support the
/// order.
pub(crate) fn prony_annihilator(values: &[Complex], p: usize) -> Option<Vec<Complex>> {
    let n = values.len() - 1;
    let rows = n.checked_sub(p)?.checked_add(1)?;
    if p == 0 || rows < 2 {
        return None;
    }
    let cols = 2 * (p + 1);
    let mut a = vec![0.0f64; 2 * rows * cols];
    for m in 0..rows {
        for k in 0..=p {
            let v = values[m + k];
            a[m * cols + k] = v.re;
            a[m * cols + p + 1 + k] = -v.im;
            a[(rows + m) * cols + k] = v.im;
            a[(rows + m) * cols + p + 1 + k] = v.re;
        }
    }
    // equilibrate the columns; the null vector transforms back with
    // the inverse scales
    let mut scale = vec![0.0f64; cols];
    for c in 0..cols {
        let norm: f64 = (0..2 * rows)
            .map(|r| {
                let x = a[r * cols + c];
                x * x
            })
            .sum();
        scale[c] = norm.sqrt().max(1.0e-300);
        for r in 0..2 * rows {
            a[r * cols + c] /= scale[c];
        }
    }
    let (_, sigma, v) = jacobi_svd(a, 2 * rows, cols);
    let k = (0..cols).min_by(|&x, &y| sigma[x].partial_cmp(&sigma[y]).unwrap())?;
    Some(
        (0..=p)
            .map(|j| {
                Complex::new(
                    v[j * cols + k] / scale[j],
                    v[(p + 1 + j) * cols + k] / scale[p + 1 + j],
                )
            })
            .collect(),
    )
}

/// All roots of `sum_k a_k z^k`: Durand-Kerner's simultaneous Newton
/// iteration on the monic form. The polynomial is normalized at
/// whichever end has the larger coefficient (a reversed polynomial
/// yields the reciprocal roots), so the roots stay of order one for a
/// filter of oscillatory or decaying exponentials.
pub(crate) fn dk_roots(a: &[Complex]) -> Vec<Complex> {
    let amax = a.iter().map(|c| c.abs()).fold(0.0f64, f64::max);
    if amax == 0.0 {
        return Vec::new();
    }
    let lo = a.iter().position(|c| c.abs() > 1.0e-13 * amax).unwrap_or(0);
    let hi = a
        .iter()
        .rposition(|c| c.abs() > 1.0e-13 * amax)
        .unwrap_or(0);
    if hi <= lo {
        return Vec::new();
    }
    let c = &a[lo..=hi];
    let m = c.len() - 1;
    let reversed = c[0].abs() > c[m].abs();
    let monic: Vec<Complex> = (0..=m)
        .map(|k| {
            if reversed {
                cdiv(c[m - k], c[0])
            } else {
                cdiv(c[k], c[m])
            }
        })
        .collect();
    let eval = |z: Complex| -> Complex {
        monic
            .iter()
            .rev()
            .fold(Complex::ZERO, |acc, &ck| acc * z + ck)
    };
    // classic off-axis starting points on a circle of radius 0.7
    let mut z: Vec<Complex> = Vec::with_capacity(m);
    let mut cur = Complex::new(0.7f64, 0.0);
    let turn = Complex::new(0.4 / 0.9849, 0.9 / 0.9849);
    for _ in 0..m {
        z.push(cur);
        cur = cur * turn;
    }
    for _ in 0..500 {
        let mut step_max = 0.0f64;
        for k in 0..m {
            let mut den = Complex::new(1.0, 0.0);
            for j in 0..m {
                if j != k {
                    den = den * (z[k] - z[j]);
                }
            }
            if den.abs() == 0.0 {
                z[k] = z[k] + Complex::new(1.0e-6 * (k + 1) as f64, 1.0e-6);
                continue;
            }
            let dq = cdiv(eval(z[k]), den);
            if !dq.re.is_finite() || !dq.im.is_finite() {
                z[k] = z[k] + Complex::new(1.0e-6 * (k + 1) as f64, 1.0e-6);
                continue;
            }
            let len = dq.abs();
            let cap = 10.0 * (1.0 + z[k].abs());
            let dq = if len > cap { dq * (cap / len) } else { dq };
            z[k] = z[k] - dq;
            step_max = step_max.max(dq.abs());
        }
        if step_max <= 1.0e-14 {
            break;
        }
    }
    if reversed {
        z.iter()
            .map(|zz| cdiv(Complex::new(1.0, 0.0), *zz))
            .collect()
    } else {
        z
    }
}

/// One-sided Jacobi SVD: orthogonalize the columns of the `rows x n`
/// matrix `a` (row-major, consumed) by right rotations. Returns the
/// rotated matrix `a V` (columns `sigma_k U_k`), the singular values
/// `sigma_k`, and the right singular vectors `V` (column-major). One-
/// sided Jacobi keeps the small singular values accurate to
/// `eps * sigma_max` in absolute terms, which the normal equations
/// `a^T a` do not (there the accuracy is `sqrt(eps) * sigma_max`).
pub(crate) fn jacobi_svd(mut a: Vec<f64>, rows: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let (mut alpha, mut beta, mut gamma) = (0.0f64, 0.0f64, 0.0f64);
                for r in 0..rows {
                    let ap = a[r * n + p];
                    let aq = a[r * n + q];
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                if alpha == 0.0 || beta == 0.0 || gamma.abs() <= 1.0e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for r in 0..rows {
                    let ap = a[r * n + p];
                    let aq = a[r * n + q];
                    a[r * n + p] = c * ap - s * aq;
                    a[r * n + q] = s * ap + c * aq;
                }
                for r in 0..n {
                    let vp = v[r * n + p];
                    let vq = v[r * n + q];
                    v[r * n + p] = c * vp - s * vq;
                    v[r * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let sigma: Vec<f64> = (0..n)
        .map(|q| {
            (0..rows)
                .map(|r| a[r * n + q] * a[r * n + q])
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    (a, sigma, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_recovers_known_eigenpairs() {
        // [[1.5, 0.5], [0.5, 1.5]] -> eigenvalues {1, 2}
        let a = vec![1.5, 0.5, 0.5, 1.5];
        let (w, v) = jacobi_eigh(a, 2);
        let mut sorted = w.clone();
        sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((sorted[0] - 1.0).abs() < 1e-12, "{w:?}");
        assert!((sorted[1] - 2.0).abs() < 1e-12, "{w:?}");
        for i in 0..2 {
            for j in 0..2 {
                let mut acc = 0.0;
                for k in 0..2 {
                    acc += v[k * 2 + i] * v[k * 2 + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((acc - want).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn jacobi_svd_finds_the_null_vector() {
        // columns: c3 = c1 + c2 -> the smallest right singular vector
        // is +-(1, 1, -1) / sqrt(3) (`v` is column-major)
        let a = vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 9.0, //
            2.0, 2.0, 4.0, //
            -1.0, 0.5, -0.5,
        ];
        let (_, sigma, v) = jacobi_svd(a, 4, 3);
        let (k, _) = sigma
            .iter()
            .enumerate()
            .min_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .unwrap();
        assert!(sigma[k] < 1.0e-12, "{sigma:?}");
        let s = 1.0 / 3.0f64.sqrt();
        let sign = if v[k] >= 0.0 { 1.0 } else { -1.0 };
        for (r, want) in [s, s, -s].into_iter().enumerate() {
            let x = v[r * 3 + k];
            assert!((sign * x - want).abs() < 1.0e-12, "v = {v:?}");
        }
    }
}
