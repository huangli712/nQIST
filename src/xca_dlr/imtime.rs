// Project : nQIST
// File    : src/xca_dlr/imtime.rs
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
mod tests {
    use super::*;
    use crate::xca_dlr::grid::kernel;
    use crate::xca_dlr::testdata;
    use std::f64::consts::PI;
    use std::path::Path;

    /// `-ln(1 + exp(-w))` without overflow.
    fn log_fermi(w: f64) -> f64 {
        if w >= 0.0 {
            -(1.0 + (-w).exp()).ln()
        } else {
            w - (1.0 + w.exp()).ln()
        }
    }

    /// Reference convolution: `int_0^x phi_a(x - y) phi_b(y) dy` with
    /// `phi_w(x) = -exp(G_w - w x)`, evaluated as
    /// `exp(G_a + G_b - a x) x R((b - a) x)`, `R(y) = (1 - exp(-y)) / y`
    /// with `a` the smaller of the two frequencies.
    fn pair_conv(x: f64, a: f64, b: f64, ga: f64, gb: f64) -> f64 {
        let lo = a.min(b);
        let y = (a.max(b) - lo) * x;
        let r = if y == 0.0 { 1.0 } else { -(-y).exp_m1() / y };
        (ga + gb - lo * x).exp() * x * r
    }

    /// Reference implementation of the time-ordered convolution: the
    /// contraction of the tensor `conv[i][a][b]` with the coefficients.
    fn convolve_tensor(ops: &ImTimeOps, fc: &[Complex], gc: &[Complex]) -> Vec<Complex> {
        let r = ops.r;
        let lg: Vec<f64> = ops.rf.iter().map(|&w| log_fermi(w)).collect();
        (0..r)
            .map(|i| {
                let x = ops.tau[i] / ops.beta;
                let mut acc = Complex::ZERO;
                for a in 0..r {
                    for b in 0..r {
                        acc += fc[a]
                            * gc[b]
                            * (ops.beta * pair_conv(x, ops.rf[a], ops.rf[b], lg[a], lg[b]));
                    }
                }
                acc
            })
            .collect()
    }

    /// Reference cases of `data/triqs_xca/dlr`: (case, beta, lambda, eps).
    const CASES: [(&str, f64, f64, f64); 4] = [
        ("beta2_lamb40_eps1e-10", 2.0, 40.0, 1e-10),
        ("beta16_lamb320_eps1e-10", 16.0, 320.0, 1e-10),
        ("beta8_lamb80_eps1e-06", 8.0, 80.0, 1e-6),
        ("beta10_lamb60_eps1e-10", 10.0, 60.0, 1e-10),
    ];

    /// Test functions of a reference case: `f1` is the basis function of
    /// one DLR frequency, `f2` a sum of three basis functions of other poles.
    struct TestFunctions {
        f1_index: usize,
        f2: Vec<(f64, f64)>,
    }

    fn test_functions(dir: &Path) -> TestFunctions {
        let n: Vec<f64> = testdata::read_real(dir, "test_functions.txt")
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        TestFunctions {
            f1_index: n[0] as usize,
            f2: n[2..].chunks(2).map(|p| (p[0], p[1])).collect(),
        }
    }

    /// Kernel value `-exp(-w tau) / (1 + exp(-beta w))`, without overflow.
    fn lehmann(beta: f64, tau: f64, w: f64) -> f64 {
        let bw = beta * w;
        if bw >= 0.0 {
            -((-w * tau).exp()) / (1.0 + (-bw).exp())
        } else {
            -((beta - tau) * w).exp() / (1.0 + bw.exp())
        }
    }

    /// The node values of `f1` and `f2`.
    fn node_values(ops: &ImTimeOps, tf: &TestFunctions) -> (Vec<Complex>, Vec<Complex>) {
        let beta = ops.beta;
        let f1 = ops
            .tau
            .iter()
            .map(|&t| Complex::new(lehmann(beta, t, ops.rf[tf.f1_index] / beta), 0.0))
            .collect();
        let f2 = ops
            .tau
            .iter()
            .map(|&t| {
                let v: f64 = tf.f2.iter().map(|&(w, c)| c * lehmann(beta, t, w)).sum();
                Complex::new(v, 0.0)
            })
            .collect();
        (f1, f2)
    }

    fn column(dir: &Path, name: &str) -> Vec<Complex> {
        testdata::read_real(dir, name)
            .iter()
            .map(|row| Complex::new(row[0], 0.0))
            .collect()
    }

    /// Largest absolute deviation of `got` from `want`, relative to
    /// `max |want|`.
    fn rel_dev(got: &[Complex], want: &[Complex]) -> f64 {
        assert_eq!(got.len(), want.len(), "length");
        let scale = want.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
        got.iter()
            .zip(want)
            .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()))
            / scale
    }

    #[test]
    fn nodes_and_basis_match_cppdlr() {
        for (case, beta, lambda, eps) in CASES {
            let dir = testdata::dir("dlr", case);
            let ops = ImTimeOps::new(beta, lambda, eps);
            let dev_tau = ops
                .tau
                .iter()
                .zip(column(&dir, "tau.txt"))
                .fold(0.0, |m: f64, (&a, b)| m.max((a - b.re).abs()));
            let got_cf: Vec<Complex> = ops
                .tau
                .iter()
                .flat_map(|&t| ops.basis(t))
                .map(|x| Complex::new(x, 0.0))
                .collect();
            let want_cf: Vec<Complex> = testdata::read_real(&dir, "cf2it.txt")
                .iter()
                .flatten()
                .map(|&x| Complex::new(x, 0.0))
                .collect();
            let dev_cf = rel_dev(&got_cf, &want_cf);
            println!(
                "{case}: r = {}, max |tau - cppdlr| = {dev_tau:.3e}, rel |basis - cf2it| = {dev_cf:.3e}",
                ops.r
            );
            assert!(
                dev_tau <= 1e-13 * beta,
                "{case}: the nodes differ from cppdlr by {dev_tau:e}"
            );
            assert!(
                dev_cf <= 1e-13,
                "{case}: the basis functions differ from cppdlr's node matrix by {dev_cf:e}"
            );
        }
    }

    #[test]
    fn test_functions_match_cppdlr_on_the_nodes() {
        for (case, beta, lambda, eps) in CASES {
            let dir = testdata::dir("dlr", case);
            let ops = ImTimeOps::new(beta, lambda, eps);
            let (f1, f2) = node_values(&ops, &test_functions(&dir));
            let d1 = rel_dev(&f1, &column(&dir, "f1_nodes.txt"));
            let d2 = rel_dev(&f2, &column(&dir, "f2_nodes.txt"));
            println!("{case}: rel |f1 - cppdlr| = {d1:.3e}, rel |f2 - cppdlr| = {d2:.3e}");
            assert!(
                d1 <= 1e-14 && d2 <= 1e-14,
                "{case}: the test functions differ from cppdlr"
            );
        }
    }

    #[test]
    fn coefficients_reproduce_the_node_values() {
        for (case, beta, lambda, eps) in CASES {
            let dir = testdata::dir("dlr", case);
            let ops = ImTimeOps::new(beta, lambda, eps);
            let (_, f2) = node_values(&ops, &test_functions(&dir));
            let g = ops.vals2coefs(&f2);
            let roundtrip = rel_dev(&ops.coefs2vals(&g), &f2);
            // Two coefficient vectors of one function differ only in the
            // ill-determined direction of the node matrix: their difference
            // must represent (numerical) zero.
            let dg: Vec<Complex> = g
                .iter()
                .zip(column(&dir, "f2_coefs.txt"))
                .map(|(a, b)| *a - b)
                .collect();
            let dg_fun = ops.coefs2vals(&dg);
            let f2max = f2.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
            let same_function = dg_fun.iter().fold(0.0, |m: f64, z| m.max(z.abs())) / f2max;
            let gmax = g.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
            let dgmax = dg.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
            println!(
                "{case}: max |g| = {gmax:.3e}, max |g - g_cppdlr| = {dgmax:.3e}, \
                 round trip rel dev {roundtrip:.3e}, rel |cf2it (g - g_cppdlr)| = {same_function:.3e}"
            );
            assert!(
                roundtrip <= 1e-13,
                "{case}: node values -> coefficients -> node values deviates by {roundtrip:e}"
            );
            assert!(
                same_function <= 1e-12,
                "{case}: the coefficients do not represent cppdlr's function ({same_function:e})"
            );
        }
    }

    #[test]
    fn evaluation_matches_cppdlr_on_the_dense_grid() {
        for (case, beta, lambda, eps) in CASES {
            let dir = testdata::dir("dlr", case);
            let ops = ImTimeOps::new(beta, lambda, eps);
            let tf = test_functions(&dir);
            let (_, f2) = node_values(&ops, &tf);
            let g = ops.vals2coefs(&f2);
            let tau: Vec<f64> = testdata::read_real(&dir, "tau_dense.txt")
                .iter()
                .map(|row| row[0])
                .collect();
            let got: Vec<Complex> = tau.iter().map(|&t| ops.coefs2eval(&g, t)).collect();
            let exact: Vec<Complex> = tau
                .iter()
                .map(|&t| {
                    let v: f64 = tf.f2.iter().map(|&(w, c)| c * lehmann(beta, t, w)).sum();
                    Complex::new(v, 0.0)
                })
                .collect();
            let d_ref = rel_dev(&got, &column(&dir, "f2_dense.txt"));
            let d_exact = rel_dev(&got, &exact);
            println!(
                "{case}: rel |eval - cppdlr| = {d_ref:.3e}, rel |eval - exact| = {d_exact:.3e} ({} dense points)",
                tau.len()
            );
            assert!(
                d_ref <= 1e-13,
                "{case}: the dense-grid evaluation differs from cppdlr by {d_ref:e}"
            );
            assert!(
                d_exact <= 1e-12,
                "{case}: the representation error on the dense grid is {d_exact:e}"
            );
        }
    }

    #[test]
    fn fast_convolution_equals_the_tensor_contraction() {
        for (case, beta, lambda, eps) in CASES {
            let ops = ImTimeOps::new(beta, lambda, eps);
            // deterministic pseudo-random coefficients
            let mut seed = 20261128u64;
            let mut rnd = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
            };
            let mut f = vec![Complex::ZERO; ops.r];
            let mut g = vec![Complex::ZERO; ops.r];
            for k in 0..ops.r {
                f[k] = Complex::new(rnd(), rnd());
                g[k] = Complex::new(rnd(), rnd());
            }
            let fast = ops.convolve(&f, &g);
            let tensor = convolve_tensor(&ops, &f, &g);
            let scale = tensor.iter().map(|z| z.abs()).fold(0.0, f64::max);
            let dev = fast
                .iter()
                .zip(&tensor)
                .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
            println!(
                "{case}: random coefficients, r = {}: max |fast - tensor| = {dev:.3e} (scale {scale:.3e})",
                ops.r
            );
            assert!(
                dev <= 1e-9 * scale,
                "{case}: the fast convolution deviates from the tensor contraction"
            );
        }
    }

    #[test]
    fn transposed_solve_matches_the_forward_solve() {
        // On a well-conditioned random matrix, the transposed solve of
        // A^T y = e_i returns row i of A^-1, whose entries are those of the
        // columns x = A^-1 e_j (the forward solves).
        let n = 9;
        let mut seed = 20261201u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
        };
        let mut a = vec![0.0; n * n];
        for (i, x) in a.iter_mut().enumerate() {
            *x = rnd();
            if i / n == i % n {
                *x += 6.0;
            }
        }
        let lu = Lu::new(a.clone(), n);
        let mut inverse = vec![Complex::ZERO; n * n];
        for j in 0..n {
            let mut e = vec![Complex::ZERO; n];
            e[j] = Complex::ONE;
            let mut column = vec![Complex::ZERO; n];
            lu.solve_columns_into(&e, &mut column, 1);
            for (i, &c) in column.iter().enumerate() {
                inverse[i * n + j] = c;
            }
        }
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for i in 0..n {
            let mut e = vec![Complex::ZERO; n];
            e[i] = Complex::ONE;
            let mut row = vec![Complex::ZERO; n];
            lu.solve_transposed_into(&e, &mut row);
            for j in 0..n {
                worst = worst.max((row[j] - inverse[i * n + j]).abs());
                scale = scale.max(inverse[i * n + j].abs());
            }
        }
        println!(
            "transposed against forward solves on a {n} x {n} well-conditioned matrix: max difference = {worst:.3e} (largest entry of the inverse {scale:.3e})"
        );
        assert!(worst <= 1e-12 * scale);
        // On the node matrix the inverse has entries of the order of its
        // condition number: reported, not asserted.
        for (case, beta, lambda, eps) in CASES {
            let ops = ImTimeOps::new(beta, lambda, eps);
            let mut largest = 0.0f64;
            for j in 0..ops.r {
                let mut e = vec![Complex::ZERO; ops.r];
                e[j] = Complex::ONE;
                largest = largest.max(
                    ops.vals2coefs(&e)
                        .iter()
                        .fold(0.0f64, |m, z| m.max(z.abs())),
                );
            }
            println!("{case}: largest entry of the inverse node matrix = {largest:.3e}");
        }
    }

    #[test]
    fn convolution_matrix_applied_to_node_values_equals_the_convolution() {
        for (case, beta, lambda, eps) in CASES {
            let ops = ImTimeOps::new(beta, lambda, eps);
            let (r, d) = (ops.r, 2usize);
            let mut seed = 20261201u64;
            let mut rnd = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
            };
            let mut fc = vec![Complex::ZERO; r * d * d];
            let mut xc = vec![Complex::ZERO; r * d * d];
            for k in 0..r * d * d {
                fc[k] = Complex::new(rnd(), rnd());
                xc[k] = Complex::new(rnd(), rnd());
            }
            // node values of x (a function of the DLR space)
            let mut x = vec![Complex::ZERO; r * d * d];
            for t in 0..r {
                for q in 0..d * d {
                    let mut s = Complex::ZERO;
                    for k in 0..r {
                        s += ops.cf2it[t * r + k] * xc[k * d * d + q];
                    }
                    x[t * d * d + q] = s;
                }
            }
            let direct = {
                let mut out = vec![Complex::ZERO; r * d * d];
                ops.convolve_mat_into(&fc, &xc, d, d, d, &mut out);
                out
            };
            let n = r * d;
            let mut cmat = vec![Complex::ZERO; n * n];
            ops.convmat_mat_into(&fc, d, &mut cmat);
            let mut applied = vec![Complex::ZERO; r * d * d];
            for (t, i, k) in
                (0..r).flat_map(|t| (0..d).flat_map(move |i| (0..d).map(move |k| (t, i, k))))
            {
                let mut s = Complex::ZERO;
                for (snode, j) in (0..r).flat_map(|sn| (0..d).map(move |j| (sn, j))) {
                    s += cmat[(t * d + i) * n + (snode * d + j)] * x[(snode * d + j) * d + k];
                }
                applied[(t * d + i) * d + k] = s;
            }
            let scale = direct.iter().fold(0.0f64, |m, z| m.max(z.abs()));
            let dev = direct
                .iter()
                .zip(&applied)
                .fold(0.0f64, |m, (a, b)| m.max((*a - *b).abs()));
            let largest = cmat.iter().fold(0.0f64, |m, z| m.max(z.abs()));
            println!(
                "{case}: {d} x {d} matrices, random coefficients: max |C x - (f * x)| = {dev:.3e} (scale {scale:.3e}, largest entry of C {largest:.3e})"
            );
            assert!(dev <= 1e-11 * scale.max(1e-300));
        }
    }

    #[test]
    fn matrix_convolution_equals_the_tensor_contraction() {
        for (case, beta, lambda, eps) in CASES {
            let ops = ImTimeOps::new(beta, lambda, eps);
            let (a, n, c) = (2usize, 3usize, 2usize);
            let mut seed = 20261129u64;
            let mut rnd = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
            };
            let r = ops.r;
            let mut f = vec![Complex::ZERO; r * a * n];
            let mut g = vec![Complex::ZERO; r * n * c];
            for x in f.iter_mut().chain(g.iter_mut()) {
                *x = Complex::new(rnd(), rnd());
            }
            let mut out = vec![Complex::ZERO; r * a * c];
            ops.convolve_mat_into(&f, &g, a, n, c, &mut out);
            // Reference: h(t, i, j) = sum_{p, q} C_pq(tau_t) sum_m f_p[i, m] g_q[m, j]
            let lg: Vec<f64> = ops.rf.iter().map(|&w| log_fermi(w)).collect();
            let (mut dev, mut scale): (f64, f64) = (0.0, 0.0);
            for t in 0..r {
                let x = ops.tau[t] / ops.beta;
                for i in 0..a {
                    for j in 0..c {
                        let mut acc = Complex::ZERO;
                        for p in 0..r {
                            for q in 0..r {
                                let mut s = Complex::ZERO;
                                for m in 0..n {
                                    s += f[p * a * n + i * n + m] * g[q * n * c + m * c + j];
                                }
                                acc += s
                                    * (ops.beta * pair_conv(x, ops.rf[p], ops.rf[q], lg[p], lg[q]));
                            }
                        }
                        let got = out[(t * a + i) * c + j];
                        dev = dev.max((got - acc).abs());
                        scale = scale.max(acc.abs());
                    }
                }
            }
            // a 1 x 1 matrix convolution is the scalar convolution
            let (fs, gs) = (&f[..r], &g[..r]);
            let mut out_1 = vec![Complex::ZERO; r];
            ops.convolve_mat_into(fs, gs, 1, 1, 1, &mut out_1);
            let scalar = ops.convolve(fs, gs);
            let dev_1 = out_1
                .iter()
                .zip(&scalar)
                .fold(0.0, |m: f64, (x, y)| m.max((*x - *y).abs()));
            println!(
                "{case}: {a} x {n} by {n} x {c} matrices, random coefficients: max |matrix - tensor| = {dev:.3e} (scale {scale:.3e}), |1 x 1 matrix - scalar| = {dev_1:.3e}"
            );
            assert!(
                dev <= 1e-9 * scale,
                "{case}: the matrix convolution deviates"
            );
            assert!(
                dev_1 <= 1e-9 * scale,
                "{case}: the 1 x 1 matrix convolution is not the scalar one"
            );
        }
    }

    #[test]
    fn reflection_and_convolution_match_cppdlr() {
        for (case, beta, lambda, eps) in CASES {
            let dir = testdata::dir("dlr", case);
            let ops = ImTimeOps::new(beta, lambda, eps);
            let (f1, f2) = node_values(&ops, &test_functions(&dir));
            let (g1, g2) = (ops.vals2coefs(&f1), ops.vals2coefs(&f2));
            let d_refl = rel_dev(&ops.reflect(&f2), &column(&dir, "f2_reflect_nodes.txt"));
            let d_conv = rel_dev(
                &ops.convolve(&g1, &g2),
                &column(&dir, "conv_f1_f2_nodes.txt"),
            );
            println!(
                "{case}: rel |reflect - cppdlr| = {d_refl:.3e}, rel |convolve - cppdlr| = {d_conv:.3e}"
            );
            assert!(
                d_refl <= 1e-13,
                "{case}: the reflection differs from cppdlr by {d_refl:e}"
            );
            assert!(
                d_conv <= 1e-13,
                "{case}: the time-ordered convolution differs from cppdlr by {d_conv:e}"
            );
        }
    }

    /// `Delta(tau)` of the half-filled Bethe lattice of half-width 2,
    /// `rho(omega) = sqrt(4 - omega^2) / (2 pi)`: Simpson's rule on
    /// `omega = 2 cos(theta)`.
    fn bethe_delta(beta: f64, tau: f64) -> f64 {
        let n = 20000;
        let h = PI / n as f64;
        let mut s = 0.0;
        for i in 0..=n {
            let th = i as f64 * h;
            let w = match i {
                0 | 20000 => 1.0,
                i if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            s += w * th.sin().powi(2) * kernel(tau / beta, 2.0 * th.cos() * beta);
        }
        (2.0 / PI) * s * h / 3.0
    }

    /// A bath of two levels, `Delta(tau) = 0.16 K(tau, 1.3) + 0.09 K(tau, -0.7)`.
    fn discrete_bath(beta: f64, tau: f64) -> f64 {
        0.16 * kernel(tau / beta, 1.3 * beta) + 0.09 * kernel(tau / beta, -0.7 * beta)
    }

    fn taus_of_grid(beta: f64, ntau: usize) -> Vec<f64> {
        (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect()
    }

    /// Largest deviation of the fit from `exact` on a fine grid of
    /// `2001` times, and the largest magnitude of `exact` there.
    fn fit_error(itops: &ImTimeOps, ntau: usize, exact: impl Fn(f64) -> f64) -> (f64, f64) {
        let taus = taus_of_grid(itops.beta, ntau);
        let vals: Vec<Complex> = taus.iter().map(|&t| Complex::new(exact(t), 0.0)).collect();
        let g = itops.fit_coefs(&taus, &vals).unwrap();
        let (mut worst, mut scale) = (0.0f64, 0.0f64);
        for i in 0..=2000 {
            let t = itops.beta * i as f64 / 2000.0;
            let fit = itops
                .basis(t)
                .iter()
                .zip(&g)
                .fold(Complex::ZERO, |s, (&k, &c)| s + k * c);
            worst = worst.max((fit.re - exact(t)).abs());
            scale = scale.max(exact(t).abs());
        }
        (worst, scale)
    }

    #[test]
    fn fit_reproduces_a_function_of_the_span() {
        let (beta, ntau) = (5.0, 128);
        let itops = ImTimeOps::new(beta, beta * 10.0, 1e-10);
        let mut seed = 12345u64;
        let g: Vec<f64> = (0..itops.r)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect();
        let exact = |t: f64| {
            itops
                .basis(t)
                .iter()
                .zip(&g)
                .map(|(&k, &c)| k * c)
                .sum::<f64>()
        };
        let (worst, scale) = fit_error(&itops, ntau, exact);
        eprintln!("span: r = {}, worst = {worst:e} (scale {scale:e})", itops.r);
        assert!(worst <= 1e-13, "{worst:e}");
    }

    #[test]
    fn fit_of_sampled_hybridizations() {
        for (beta, ntau) in [
            (5.0, 128),
            (5.0, 250),
            (16.0, 250),
            (16.0, 512),
            (40.0, 400),
            (40.0, 1000),
        ] {
            let itops = ImTimeOps::new(beta, beta * 10.0, 1e-10);
            let (a, sa) = fit_error(&itops, ntau, |t| discrete_bath(beta, t));
            let (b, sb) = fit_error(&itops, ntau, |t| bethe_delta(beta, t));
            eprintln!(
                "beta = {beta}, ntau = {ntau}: r = {}, discrete {a:e} (scale {sa:e}), Bethe {b:e} (scale {sb:e})",
                itops.r
            );
            assert!(a <= 1e-9, "beta = {beta}, ntau = {ntau}: discrete {a:e}");
            assert!(b <= 1e-9, "beta = {beta}, ntau = {ntau}: Bethe {b:e}");
        }
    }
}
