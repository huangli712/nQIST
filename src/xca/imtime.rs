// Project : nQIST
// File    : src/xca/imtime.rs
// Purpose : DLR imaginary-time basis: values, coefficients, evaluation, convolution

//! The fermionic DLR imaginary-time basis of cppdlr's `imtime_ops` at the
//! inverse temperature `beta`: a function on `[0, beta]` is represented
//! by its values on the `r` nodes or by its `r` DLR coefficients `g`,
//! `f(tau) = sum_k g_k phi_k(tau)`, with the basis functions
//! `phi_k(tau) = -exp(-w_k tau) / (1 + exp(-beta w_k))` and the physical
//! DLR frequencies `w_k = rf_k / beta`.
//!
//! Coefficient vectors are ill-conditioned (the condition number of the
//! node matrix reaches `1e10` for `beta lambda ~ 100`): compare functions
//! by their values, never by their coefficients.
//!
//! The algorithms follow cppdlr (`flatironinstitute/cppdlr`,
//! Apache-2.0), reimplemented from its description; the time-ordered
//! convolution of two basis functions is evaluated in closed form.

use kadanoffbaym::complex::Complex;

use super::grid;

/// The DLR imaginary-time basis of cppdlr's `imtime_ops`.
pub struct ImTimeOps {
    /// Inverse temperature.
    pub beta: f64,
    /// DLR cutoff `beta w_max`.
    pub lambda: f64,
    /// DLR accuracy.
    pub eps: f64,
    /// Rank.
    pub r: usize,
    /// DLR frequencies scaled by `beta` (cppdlr `dlr_rf`), ascending.
    pub rf: Vec<f64>,
    /// Nodes in cppdlr's relative format `[-1/2, 1/2]`, in cppdlr's order.
    pub t_rel: Vec<f64>,
    /// Nodes `(t_rel mod 1) * beta`: ascending in `[0, beta]` (the end
    /// points need not be nodes).
    pub tau: Vec<f64>,
    /// Node matrix `cf2it[i][k] = phi_k(tau_i)`, row-major `r x r`.
    cf2it: Vec<f64>,
    /// LU factors of the node matrix.
    lu: Lu,
    /// `phi_k(0)`.
    k0: Vec<f64>,
    /// `hcoef[m][l] = phi_l(0) / (w_l - w_m)` for `l != m` and `0` on the
    /// diagonal, with the frequencies `w` scaled by `beta` (row-major
    /// `r x r`).
    hcoef: Vec<f64>,
    /// `tau / beta` of the nodes.
    x: Vec<f64>,
}

/// Relative singular-value cutoff of the sample matrix of `ImTimeOps::fit_coefs`:
/// directions of the basis that the samples resolve this poorly are
/// left out of the fit.
const FIT_RCOND: f64 = 1e-13;

impl ImTimeOps {
    /// The basis for the inverse temperature `beta`, the cutoff
    /// `lambda = beta w_max` and the accuracy `eps`.
    pub fn new(beta: f64, lambda: f64, eps: f64) -> ImTimeOps {
        assert!(beta > 0.0, "beta must be positive");
        let rf = grid::dlr_rf(lambda, eps);
        let (t_rel, cf2it) = grid::dlr_it(lambda, &rf);
        let r = rf.len();
        let tau: Vec<f64> = t_rel
            .iter()
            .map(|&t| if t < 0.0 { (t + 1.0) * beta } else { t * beta })
            .collect();
        let x: Vec<f64> = tau.iter().map(|&t| t / beta).collect();
        let k0: Vec<f64> = rf.iter().map(|&w| grid::kernel(0.0, w)).collect();
        let mut hcoef = vec![0.0; r * r];
        for m in 0..r {
            for l in 0..r {
                if l != m {
                    hcoef[m * r + l] = k0[l] / (rf[l] - rf[m]);
                }
            }
        }
        let lu = Lu::new(cf2it.clone(), r);
        ImTimeOps {
            beta,
            lambda,
            eps,
            r,
            rf,
            t_rel,
            tau,
            cf2it,
            lu,
            k0,
            hcoef,
            x,
        }
    }

    /// The basis functions `phi_k(tau)` at `0 <= tau <= beta` (cppdlr
    /// `build_evalvec`).
    pub fn basis(&self, tau: f64) -> Vec<f64> {
        let x = tau / self.beta;
        self.rf.iter().map(|&w| grid::kernel(x, w)).collect()
    }

    /// The DLR coefficients `g` with `f(tau_i) = sum_k g_k phi_k(tau_i)`
    /// (cppdlr `vals2coefs`).
    pub fn vals2coefs(&self, vals: &[Complex]) -> Vec<Complex> {
        let mut coefs = vec![Complex::ZERO; self.r];
        self.vals2coefs_into(vals, &mut coefs);
        coefs
    }

    /// [`Self::vals2coefs`] without allocating.
    pub fn vals2coefs_into(&self, vals: &[Complex], coefs: &mut [Complex]) {
        assert_eq!(vals.len(), self.r, "wrong number of node values");
        assert_eq!(coefs.len(), self.r, "wrong number of coefficients");
        self.lu.solve_into(vals, coefs);
    }

    /// The node values `sum_k g_k phi_k(tau_i)` (cppdlr `coefs2vals`).
    pub fn coefs2vals(&self, coefs: &[Complex]) -> Vec<Complex> {
        assert_eq!(coefs.len(), self.r, "wrong number of coefficients");
        (0..self.r)
            .map(|i| {
                let row = &self.cf2it[i * self.r..(i + 1) * self.r];
                row.iter()
                    .zip(coefs)
                    .fold(Complex::ZERO, |s, (&k, &g)| s + k * g)
            })
            .collect()
    }

    /// The value `sum_k g_k phi_k(tau)` at `0 <= tau <= beta` (cppdlr
    /// `coefs2eval`).
    pub fn coefs2eval(&self, coefs: &[Complex], tau: f64) -> Complex {
        assert_eq!(coefs.len(), self.r, "wrong number of coefficients");
        self.basis(tau)
            .iter()
            .zip(coefs)
            .fold(Complex::ZERO, |s, (&k, &g)| s + k * g)
    }

    /// Evaluates `k` columns of DLR coefficients (`r x k`, row-major) at
    /// `0 <= tau <= beta`: `out[j] = sum_k coefs[k][j] phi_k(tau)`.
    pub fn coefs2eval_columns_into(
        &self,
        coefs: &[Complex],
        k: usize,
        tau: f64,
        out: &mut [Complex],
    ) {
        assert_eq!(coefs.len(), self.r * k, "wrong number of coefficients");
        assert_eq!(out.len(), k, "wrong number of output values");
        let basis = self.basis(tau);
        out.fill(Complex::ZERO);
        for (t, &phi) in basis.iter().enumerate() {
            for (o, c) in out.iter_mut().zip(&coefs[t * k..(t + 1) * k]) {
                *o = *o + phi * *c;
            }
        }
    }

    /// The node values of `f(beta - tau)`, without a fermionic sign
    /// (cppdlr `reflect`).
    pub fn reflect(&self, vals: &[Complex]) -> Vec<Complex> {
        let coefs = self.vals2coefs(vals);
        self.tau
            .iter()
            .map(|&t| self.coefs2eval(&coefs, self.beta - t))
            .collect()
    }

    /// The node values of the time-ordered convolution
    /// `h(tau) = int_0^tau f(tau - t) g(t) dt` of two functions given by
    /// their coefficients (cppdlr `convolve` with `TIME_ORDERED`).
    pub fn convolve(&self, fc: &[Complex], gc: &[Complex]) -> Vec<Complex> {
        let mut out = vec![Complex::ZERO; self.r];
        self.convolve_into(fc, gc, &mut out);
        out
    }

    /// [`Self::convolve`] without allocating.
    ///
    /// The convolution of two basis functions is again a combination of
    /// basis functions, `(phi_a * phi_b)(x) = [phi_b(x) phi_a(0) - phi_a(x)
    /// phi_b(0)] / (w_a - w_b)` for `a != b` and `(phi_a * phi_a)(x) = x
    /// phi_a(x) phi_a(0)`, with `x = tau / beta` and the frequencies scaled
    /// by `beta`. Collecting the coefficient of every basis function costs
    /// `O(r^2)`, instead of contracting an `r x r x r` tensor.
    pub fn convolve_into(&self, fc: &[Complex], gc: &[Complex], out: &mut [Complex]) {
        let r = self.r;
        assert_eq!(fc.len(), r, "wrong number of coefficients of f");
        assert_eq!(gc.len(), r, "wrong number of coefficients of g");
        assert_eq!(out.len(), r, "wrong number of output values");
        // coefficients of `sum_k (e_k + d_k x) phi_k(x)`
        let (mut e, mut d) = (vec![Complex::ZERO; r], vec![Complex::ZERO; r]);
        for k in 0..r {
            let mut ek = Complex::ZERO;
            for l in 0..r {
                if l != k {
                    ek += (fc[l] * gc[k] + fc[k] * gc[l]) * self.hcoef[k * r + l];
                }
            }
            e[k] = ek;
            d[k] = fc[k] * gc[k] * self.k0[k];
        }
        for i in 0..r {
            let row = &self.cf2it[i * r..(i + 1) * r];
            let mut s = Complex::ZERO;
            for k in 0..r {
                s += row[k] * (e[k] + d[k] * self.x[i]);
            }
            out[i] = s * self.beta;
        }
    }

    /// [`Self::vals2coefs_into`] for `k` columns at once: `vals` and
    /// `coefs` are `r x k`, row-major `(t, col)`.
    pub fn vals2coefs_columns_into(&self, vals: &[Complex], k: usize, coefs: &mut [Complex]) {
        assert_eq!(vals.len(), self.r * k, "wrong number of node values");
        assert_eq!(coefs.len(), self.r * k, "wrong number of coefficients");
        self.lu.solve_columns_into(vals, coefs, k);
    }

    /// The DLR coefficients `g` with `f(tau_i) = sum_k g_k phi_k(tau_i)`
    /// in the least-squares sense for the samples `vals[i] = f(tau_i)`:
    /// the minimum-norm solution through the singular value
    /// decomposition of the sample matrix `phi_k(tau_i)`
    /// (`vals2coefs` is the special case of the node values).
    pub fn fit_coefs(&self, taus: &[f64], vals: &[Complex]) -> Result<Vec<Complex>, String> {
        let r = self.r;
        if taus.len() != vals.len() {
            return Err(format!(
                "{} sample times for {} sample values",
                taus.len(),
                vals.len()
            ));
        }
        if taus.len() < r {
            return Err(format!("{} samples for {r} basis functions", taus.len()));
        }
        let rows: Vec<Vec<f64>> = taus.iter().map(|&t| self.basis(t)).collect();
        let columns: Vec<Vec<f64>> = (0..r)
            .map(|k| rows.iter().map(|row| row[k]).collect())
            .collect();
        Ok(super::spectral::JacobiSvd::new(columns)?.solve(vals, 1, FIT_RCOND))
    }

    /// [`Self::fit_coefs`] for `k` columns at once: `vals` is the
    /// row-major matrix `(sample, column)` and the returned coefficients
    /// are row-major `(basis function, column)`. One SVD is shared by
    /// all columns.
    pub fn fit_coefs_columns(
        &self,
        taus: &[f64],
        vals: &[Complex],
        k: usize,
    ) -> Result<Vec<Complex>, String> {
        let r = self.r;
        if vals.len() != taus.len() * k {
            return Err(format!(
                "{} sample values for {} sample times and {k} columns",
                vals.len(),
                taus.len()
            ));
        }
        if taus.len() < r {
            return Err(format!("{} samples for {r} basis functions", taus.len()));
        }
        let rows: Vec<Vec<f64>> = taus.iter().map(|&t| self.basis(t)).collect();
        let columns: Vec<Vec<f64>> = (0..r)
            .map(|i| rows.iter().map(|row| row[i]).collect())
            .collect();
        Ok(super::spectral::JacobiSvd::new(columns)?.solve(vals, k, FIT_RCOND))
    }

    /// The matrix-valued time-ordered convolution of two functions given
    /// by their DLR coefficients, `h(tau) = int_0^tau f(tau - t) g(t) dt`
    /// with the matrix product at every `t`: `f` is `a x n`, `g` is
    /// `n x c`, `out` gets the node values `r x a x c` (all packed
    /// row-major). The closed form of [`Self::convolve_into`] holds matrix
    /// by matrix: the coefficient of `phi_k` collects the products
    /// `f_l g_k + f_k g_l`.
    pub fn convolve_mat_into(
        &self,
        fc: &[Complex],
        gc: &[Complex],
        a: usize,
        n: usize,
        c: usize,
        out: &mut [Complex],
    ) {
        let r = self.r;
        assert!(
            fc.len() == r * a * n && gc.len() == r * n * c && out.len() == r * a * c,
            "wrong shapes of the matrix convolution"
        );
        // products(k, l) = f_k g_l
        let mut products = vec![Complex::ZERO; r * r * a * c];
        for k in 0..r {
            for l in 0..r {
                let fk = &fc[k * a * n..(k + 1) * a * n];
                let gl = &gc[l * n * c..(l + 1) * n * c];
                let p = &mut products[(k * r + l) * a * c..(k * r + l + 1) * a * c];
                for i in 0..a {
                    for j in 0..c {
                        let mut s = Complex::ZERO;
                        for m in 0..n {
                            s += fk[i * n + m] * gl[m * c + j];
                        }
                        p[i * c + j] = s;
                    }
                }
            }
        }
        let size = a * c;
        let (mut e, mut d) = (vec![Complex::ZERO; r * size], vec![Complex::ZERO; r * size]);
        for k in 0..r {
            for l in 0..r {
                if l != k {
                    let h = self.hcoef[k * r + l];
                    let plk = &products[(l * r + k) * size..(l * r + k + 1) * size];
                    let pkl = &products[(k * r + l) * size..(k * r + l + 1) * size];
                    let ek = &mut e[k * size..(k + 1) * size];
                    for q in 0..size {
                        ek[q] += h * (plk[q] + pkl[q]);
                    }
                }
            }
            let pkk = &products[(k * r + k) * size..(k * r + k + 1) * size];
            let dk = &mut d[k * size..(k + 1) * size];
            for q in 0..size {
                dk[q] = pkk[q] * self.k0[k];
            }
        }
        for t in 0..r {
            let x = self.x[t];
            for i in 0..size {
                let mut s = Complex::ZERO;
                for k in 0..r {
                    s += self.cf2it[t * r + k] * (e[k * size + i] + x * d[k * size + i]);
                }
                out[t * size + i] = s * self.beta;
            }
        }
    }

    /// Multiplies row vectors by the inverse of the node matrix from the
    /// right: `out[row, s] = sum_l rows[row, l] (it2cf)^-1[l, s]` for
    /// `rows` and `out` with `r` entries per row.
    pub(crate) fn rows_times_inverse_into(&self, rows: &[Complex], out: &mut [Complex]) {
        assert_eq!(rows.len(), out.len(), "different numbers of rows");
        assert_eq!(rows.len() % self.r, 0, "rows must have r entries");
        for (b, y) in rows.chunks_exact(self.r).zip(out.chunks_exact_mut(self.r)) {
            self.lu.solve_transposed_into(b, y);
        }
    }

    /// The matrix of the time-ordered convolution by the matrix-valued
    /// `f` on the nodes (cppdlr `convmat`): applied to node values `x`
    /// with the row index `(t, i)`, it gives
    /// `(f * x)(tau_t, i, k) = sum_j int_0^{tau_t} f(tau_t - s, i, j) x(s, j, k) ds`.
    /// `fc` holds the DLR coefficients of `f` (`r x d x d`), `out` is the
    /// `r d x r d` matrix (row-major, row `(t, i)`, column `(s, j)`).
    ///
    /// The map is first assembled in coefficient space, where its entries
    /// are of the size of the coefficients, and the node values are
    /// resolved afterwards by one multiplication with the inverse of the
    /// node matrix per row: convolving with the node-interpolating
    /// functions instead would multiply their huge coefficients into every
    /// term and lose about five digits.
    pub fn convmat_mat_into(&self, fc: &[Complex], d: usize, out: &mut [Complex]) {
        let r = self.r;
        let n = r * d;
        assert!(
            fc.len() == r * d * d && out.len() == n * n,
            "wrong shapes of the convolution matrix"
        );
        // (hilb * fc)(m) = sum_l hcoef[m][l] f_l
        let mut hf = vec![Complex::ZERO; r * d * d];
        for m in 0..r {
            for l in 0..r {
                let h = self.hcoef[m * r + l];
                if h != 0.0 {
                    for q in 0..d * d {
                        hf[m * d * d + q] = hf[m * d * d + q] + h * fc[l * d * d + q];
                    }
                }
            }
        }
        // tmp2[(m, i), (l, k)] = hcoef[m][l] f_m[i, k] + delta_ml (hilb * fc)(m)[i, k]
        let mut tmp2 = vec![Complex::ZERO; n * n];
        for m in 0..r {
            for l in 0..r {
                let h = self.hcoef[m * r + l];
                for i in 0..d {
                    for k in 0..d {
                        let mut v = fc[(m * d + i) * d + k] * h;
                        if m == l {
                            v = v + hf[(m * d + i) * d + k];
                        }
                        tmp2[(m * d + i) * n + (l * d + k)] = v;
                    }
                }
            }
        }
        // coefficient-space map f0[(t, i), (l, k)], then node values resolved
        let (mut packed, mut resolved) = (vec![Complex::ZERO; d * r], vec![Complex::ZERO; d * r]);
        for t in 0..r {
            for i in 0..d {
                let diag = self.x[t];
                for l in 0..r {
                    for k in 0..d {
                        let mut s =
                            self.cf2it[t * r + l] * self.k0[l] * diag * fc[(l * d + i) * d + k];
                        for m in 0..r {
                            s += self.cf2it[t * r + m] * tmp2[(m * d + i) * n + (l * d + k)];
                        }
                        packed[k * r + l] = s;
                    }
                }
                self.rows_times_inverse_into(&packed, &mut resolved);
                for s in 0..r {
                    for k in 0..d {
                        out[(t * d + i) * n + (s * d + k)] = resolved[k * r + s] * self.beta;
                    }
                }
            }
        }
    }
}

/// LU factorization with partial pivoting of a real square matrix given
/// row-major: the strict lower triangle holds `L - I` (`L` unit lower
/// triangular), the upper triangle `U`; `perm[k]` is the row exchanged
/// with row `k` at step `k`.
struct Lu {
    n: usize,
    a: Vec<f64>,
    perm: Vec<usize>,
}

impl Lu {
    fn new(mut a: Vec<f64>, n: usize) -> Lu {
        let mut perm = vec![0; n];
        for k in 0..n {
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].abs() > a[p * n + k].abs() {
                    p = i;
                }
            }
            perm[k] = p;
            if p != k {
                for c in 0..n {
                    a.swap(k * n + c, p * n + c);
                }
            }
            let pivot = a[k * n + k];
            assert!(pivot.is_finite() && pivot != 0.0, "singular node matrix");
            for i in k + 1..n {
                a[i * n + k] /= pivot;
                let lik = a[i * n + k];
                for c in k + 1..n {
                    a[i * n + c] -= lik * a[k * n + c];
                }
            }
        }
        Lu { n, a, perm }
    }

    /// Solves `A x = b` by forward and backward substitution with the
    /// stored row exchanges.
    fn solve_into(&self, b: &[Complex], x: &mut [Complex]) {
        self.solve_columns_into(b, x, 1);
    }

    /// Solves `A X = B` for `k` right-hand sides at once: `b` and `x`
    /// are `n x k`, row-major, by forward and backward substitution with
    /// the stored row exchanges.
    fn solve_columns_into(&self, b: &[Complex], x: &mut [Complex], k: usize) {
        let n = self.n;
        x.copy_from_slice(b);
        for i in 0..n {
            for col in 0..k {
                x.swap(i * k + col, self.perm[i] * k + col);
            }
        }
        for i in 0..n {
            for j in 0..i {
                let lij = self.a[i * n + j];
                for col in 0..k {
                    x[i * k + col] = x[i * k + col] - lij * x[j * k + col];
                }
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                let uij = self.a[i * n + j];
                for col in 0..k {
                    x[i * k + col] = x[i * k + col] - uij * x[j * k + col];
                }
            }
            let uii = self.a[i * n + i];
            for col in 0..k {
                x[i * k + col] = x[i * k + col] / uii;
            }
        }
    }

    /// Solves `A^T y = b` by forward and backward substitution with the
    /// stored factors: `U^T z = b`, `L^T w = z`, then the row exchanges
    /// undone in reverse order.
    fn solve_transposed_into(&self, b: &[Complex], y: &mut [Complex]) {
        let n = self.n;
        for i in 0..n {
            let mut s = b[i];
            for j in 0..i {
                s = s - self.a[j * n + i] * y[j];
            }
            y[i] = s / self.a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = y[i];
            for j in i + 1..n {
                s = s - self.a[j * n + i] * y[j];
            }
            y[i] = s;
        }
        for i in (0..n).rev() {
            y.swap(i, self.perm[i]);
        }
    }
}

#[cfg(test)]
#[path = "../../tests/units/xca/imtime_tests.rs"]
mod tests;
