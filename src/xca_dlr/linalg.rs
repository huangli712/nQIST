// Project : nQIST
// File    : src/xca_dlr/linalg.rs
// Purpose : dense complex linear systems

//! Dense complex linear systems `A X = B` by Gaussian elimination with
//! partial pivoting, for the Volterra form of the pseudo-particle Dyson
//! equation.

use kadanoffbaym::complex::Complex;

/// Solves `A X = B`: `a` is the `n x n` matrix (row-major), overwritten
/// with its LU factors; `x` holds `B` on entry and `X` on return
/// (`n x k`, row-major).
pub fn lu_solve(a: &mut [Complex], n: usize, x: &mut [Complex], k: usize) -> Result<(), String> {
    if a.len() != n * n || x.len() != n * k {
        return Err(format!(
            "shapes do not match: {n} x {n} matrix, {n} x {k} right-hand sides"
        ));
    }
    for col in 0..n {
        // row of the largest pivot
        let mut p = col;
        for row in col + 1..n {
            if a[row * n + col].abs_sqr() > a[p * n + col].abs_sqr() {
                p = row;
            }
        }
        let pivot = a[p * n + col];
        if pivot == Complex::ZERO || !pivot.re.is_finite() || !pivot.im.is_finite() {
            return Err(format!("singular matrix (column {col})"));
        }
        if p != col {
            for j in 0..n {
                a.swap(col * n + j, p * n + j);
            }
            for j in 0..k {
                x.swap(col * k + j, p * k + j);
            }
        }
        let inverse = Complex::ONE / pivot;
        for row in col + 1..n {
            let factor = a[row * n + col] * inverse;
            a[row * n + col] = factor;
            if factor != Complex::ZERO {
                for j in 0..n {
                    a[row * n + j] = a[row * n + j] - factor * a[col * n + j];
                }
                for j in 0..k {
                    x[row * k + j] = x[row * k + j] - factor * x[col * k + j];
                }
            }
        }
    }
    for col in (0..n).rev() {
        for j in 0..k {
            let mut s = x[col * k + j];
            for row in col + 1..n {
                s = s - a[col * n + row] * x[row * k + j];
            }
            x[col * k + j] = s / a[col * n + col];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_random_system() {
        let n = 12;
        let mut seed = 20261130u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
        };
        let mut a = vec![Complex::ZERO; n * n];
        for (i, x) in a.iter_mut().enumerate() {
            *x = Complex::new(rnd(), rnd());
            if i / n == i % n {
                *x = *x + Complex::new(4.0, 0.0);
            }
        }
        let b: Vec<Complex> = (0..n * 3).map(|_| Complex::new(rnd(), rnd())).collect();
        let mut x = b.clone();
        let original = a.clone();
        lu_solve(&mut a, n, &mut x, 3).unwrap();
        let mut residual = 0.0f64;
        for i in 0..n {
            for j in 0..3 {
                let mut s = Complex::ZERO;
                for k in 0..n {
                    s += original[i * n + k] * x[k * 3 + j];
                }
                residual = residual.max((s - b[i * 3 + j]).abs());
            }
        }
        println!("12 x 12 complex system, 3 right-hand sides: max |A X - B| = {residual:.3e}");
        assert!(residual < 1e-13);
        // a singular matrix is reported
        let mut singular = vec![Complex::ONE; 4];
        assert!(lu_solve(&mut singular, 2, &mut vec![Complex::ZERO; 2], 1).is_err());
    }
}
