// Project : nQIST
// File    : src/tci/lu.rs
// Purpose : the LU factorization of a small square matrix with partial
//           pivoting, and the two triangular solves the TCI core needs.

use super::value::Value;

/// A pivot smaller than this fraction of the largest entry makes the
/// matrix singular for our purposes.
const TINY: f64 = 1e-14;

/// The LU factorization `p a = l u` of a square matrix `a` with partial
/// pivoting: `l` is unit lower triangular, `u` upper triangular.
pub(crate) struct Lu<T> {
    /// The factors below and above the diagonal, `n × n`, row-major.
    a: Vec<T>,
    /// The row permutation: row `k` of the factorized matrix is row
    /// `perm[k]` of `a`.
    perm: Vec<usize>,
}

impl<T: Value> Lu<T> {
    /// The factorization of the `n × n` matrix `a` (row-major); `None`
    /// when a pivot vanishes relative to the largest entry.
    pub(crate) fn factor(a: &[T], n: usize) -> Option<Self> {
        debug_assert_eq!(a.len(), n * n, "Lu::factor: not a square matrix");
        let mut a = a.to_vec();
        let mut perm: Vec<usize> = (0..n).collect();
        let scale = a.iter().fold(0.0f64, |m, x| m.max(x.magnitude()));
        for k in 0..n {
            let p = (k..n).max_by(|&i, &j| {
                a[i * n + k]
                    .magnitude()
                    .total_cmp(&a[j * n + k].magnitude())
            })?;
            let pivot = a[p * n + k];
            if pivot.magnitude() <= scale * TINY {
                return None;
            }
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                }
                perm.swap(k, p);
            }
            for i in k + 1..n {
                let f = a[i * n + k].over(pivot);
                a[i * n + k] = f;
                if f.magnitude() == 0.0 {
                    continue;
                }
                for j in k + 1..n {
                    a[i * n + j] = a[i * n + j].minus(f.times(a[k * n + j]));
                }
            }
        }
        Some(Lu { a, perm })
    }

    /// The solution `x` of `a x = b`, with `b` of `n × ncols` (row-major).
    pub(crate) fn solve(&self, b: &[T], ncols: usize) -> Vec<T> {
        let n = self.perm.len();
        debug_assert_eq!(b.len(), n * ncols, "Lu::solve: wrong shape of b");
        let mut x = vec![T::zero(); n * ncols];
        for i in 0..n {
            for c in 0..ncols {
                x[i * ncols + c] = b[self.perm[i] * ncols + c];
            }
        }
        for i in 0..n {
            for c in 0..ncols {
                let mut acc = x[i * ncols + c];
                for k in 0..i {
                    acc = acc.minus(self.a[i * n + k].times(x[k * ncols + c]));
                }
                x[i * ncols + c] = acc;
            }
        }
        for i in (0..n).rev() {
            for c in 0..ncols {
                let mut acc = x[i * ncols + c];
                for k in i + 1..n {
                    acc = acc.minus(self.a[i * n + k].times(x[k * ncols + c]));
                }
                x[i * ncols + c] = acc.over(self.a[i * n + i]);
            }
        }
        x
    }

    /// The solution `x` of `x a = b`, with `b` of `nrows × n` (row-major).
    pub(crate) fn solve_left(&self, b: &[T], nrows: usize) -> Vec<T> {
        let n = self.perm.len();
        debug_assert_eq!(b.len(), nrows * n, "Lu::solve_left: wrong shape of b");
        // x p^t l u = b: divide by u from the right, then by l.
        let mut x = b.to_vec();
        for j in 0..n {
            for r in 0..nrows {
                let mut acc = x[r * n + j];
                for k in 0..j {
                    acc = acc.minus(x[r * n + k].times(self.a[k * n + j]));
                }
                x[r * n + j] = acc.over(self.a[j * n + j]);
            }
        }
        for j in (0..n).rev() {
            for r in 0..nrows {
                let mut acc = x[r * n + j];
                for k in j + 1..n {
                    acc = acc.minus(x[r * n + k].times(self.a[k * n + j]));
                }
                x[r * n + j] = acc;
            }
        }
        // undo the row permutation of a, a column permutation of x
        let mut out = vec![T::zero(); nrows * n];
        for r in 0..nrows {
            for k in 0..n {
                out[r * n + self.perm[k]] = x[r * n + k];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kadanoffbaym::complex::Complex;

    fn random(n: usize, seed: u64) -> Vec<Complex> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            Complex::new(
                ((state >> 33) as f64 / 2f64.powi(31)) - 0.5,
                ((state >> 13) & 0xFFFF) as f64 / 65536.0 - 0.5,
            )
        };
        (0..n * n).map(|_| next()).collect()
    }

    #[test]
    fn both_solves_invert_their_matrix() {
        let n = 6;
        let a = random(n, 3);
        let lu = Lu::factor(&a, n).unwrap_or_else(|| panic!("the random matrix is singular"));
        let rhs = random(n, 4);
        // a x = b
        let x = lu.solve(&rhs, n);
        for i in 0..n {
            for j in 0..n {
                let product = (0..n).fold(Complex::zero(), |acc, k| {
                    acc.plus(a[i * n + k].times(x[k * n + j]))
                });
                assert!((product - rhs[i * n + j]).abs() < 1e-12);
            }
        }
        // x a = b
        let y = lu.solve_left(&rhs, n);
        for i in 0..n {
            for j in 0..n {
                let product = (0..n).fold(Complex::zero(), |acc, k| {
                    acc.plus(y[i * n + k].times(a[k * n + j]))
                });
                assert!((product - rhs[i * n + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_singular_matrix_has_no_factorization() {
        let a = vec![1.0f64, 2.0, 2.0, 4.0];
        assert!(Lu::factor(&a, 2).is_none());
        let zero = vec![Complex::zero(); 4];
        assert!(Lu::factor(&zero, 2).is_none());
    }
}
