// Project : nQIST
// File    : src/xca/compress.rs
// Purpose : compression of the hybridization to a few poles

//! Compression of a hybridization to a sum of few poles, as the
//! `fit_hybridization` of TRIQS/xca performs it through adapol's
//! `TriqsDLRCompression` (`scripts/triqs_xca/SPEC.md`, section 2.1).
//!
//! The bath is a sum of simple poles `s(z) = sum_k R_k / (z - p_k)`, the
//! DLR expansion on the DLR coefficient frequencies. Sampled on the DLR
//! imaginary-frequency nodes, a conjugate-pair constrained AAA (adapol's
//! `ConjugatedBarycentricRationalApproximation`) gives a rational
//! approximant whose poles are the new pole set; the residues are then
//! the best `L^2` approximation in imaginary time, a linear least-squares
//! problem. A search over the number of AAA steps returns the smallest
//! step count whose approximation meets the tolerance.
//!
//! The reference data in `data/triqs_xca/compress` were generated with
//! adapol itself (`scripts/triqs_xca/gen_refs.py compress`).

use crate::xca::grid;
use crate::xca::spectral::{self, JacobiSvd};
use kadanoffbaym::complex::Complex;
use std::f64::consts::PI;

/// Poles whose residue (largest absolute entry) is below this lose their
/// support points in the cleanup (adapol's `cleanup_residue_tol`).
const CLEANUP_RESIDUE_TOL: f64 = 1e-13;
/// Poles with an imaginary part above this lose their support points in
/// the cleanup (adapol's `cleanup_imag_tol`).
const CLEANUP_IMAG_TOL: f64 = 1e-4;
/// Radius of the circle around a pole on which its residue is measured.
const RESIDUE_DZ: f64 = 1e-5;
/// Gauss-Legendre nodes per panel of the imaginary-time quadrature.
const NODES_PER_PANEL: usize = 12;

/// A sum of simple poles `s(z) = sum_p R_p / (z - p_p)` with `n x n`
/// residue matrices.
#[derive(Clone)]
pub struct SumOfPoles {
    /// Poles, in any order.
    pub poles: Vec<f64>,
    /// Residue matrices (row-major `n x n`), one per pole.
    pub residues: Vec<Vec<Complex>>,
    /// Dimension of the residue matrices.
    pub n: usize,
}

impl SumOfPoles {
    pub fn new(poles: Vec<f64>, residues: Vec<Vec<Complex>>, n: usize) -> Self {
        Self { poles, residues, n }
    }

    /// `s(z)`, row-major `n x n`.
    pub fn value(&self, z: Complex) -> Vec<Complex> {
        let mut s = vec![Complex::ZERO; self.n * self.n];
        for (p, r) in self.poles.iter().zip(&self.residues) {
            let c = Complex::ONE / (z - *p);
            for (sb, &rb) in s.iter_mut().zip(r) {
                *sb += rb * c;
            }
        }
        s
    }

    /// `sum_p R_p K(tau, p_p)` at the imaginary times `tau` (`beta` is
    /// the inverse temperature): one `n x n` matrix per time.
    pub fn imtime(&self, beta: f64, tau: &[f64]) -> Vec<Vec<Complex>> {
        tau.iter()
            .map(|&t| {
                let mut s = vec![Complex::ZERO; self.n * self.n];
                for (p, r) in self.poles.iter().zip(&self.residues) {
                    let k = grid::kernel(t / beta, p * beta);
                    for (sb, &rb) in s.iter_mut().zip(r) {
                        *sb += rb * k;
                    }
                }
                s
            })
            .collect()
    }
}

/// The DLR imaginary-frequency sample points `i (2n+1) pi / beta` from
/// the node indices of [`grid::dlr_if`].
pub fn sample_points(indices: &[i64], beta: f64) -> Vec<Complex> {
    indices
        .iter()
        .map(|&n| Complex::I * ((2 * n + 1) as f64 * PI / beta))
        .collect()
}

/// Composite Gauss-Legendre quadrature on `[0, 1]` with panels doubling
/// in width away from both endpoints (adapol's `exp_quadrature`): nodes
/// and weights, ascending. The number of levels follows from `lambda`.
pub fn dyadic_quadrature(lambda: f64) -> (Vec<f64>, Vec<f64>) {
    let lambda = lambda.max(1.0);
    let levels = ((lambda.ln() / 2.0f64.ln()).ceil() as i64 - 2).max(1) as usize;
    let (xg, wg) = grid::gauss_legendre(NODES_PER_PANEL);
    let count = 2 * levels * NODES_PER_PANEL;
    let (mut t, mut w) = (Vec::with_capacity(count), Vec::with_capacity(count));
    // the left half panel by panel away from 0, then the right half panel by panel away from 1/2
    let panels: Vec<(bool, usize)> = (0..levels)
        .map(|i| (false, i))
        .chain((0..levels).rev().map(|i| (true, i)))
        .collect();
    for (mirror, i) in panels {
        let b = 2.0f64.powi(-(levels as i32 - i as i32));
        let a = if i == 0 {
            0.0
        } else {
            2.0f64.powi(-(levels as i32 - i as i32 + 1))
        };
        let (a, b) = if mirror { (1.0 - b, 1.0 - a) } else { (a, b) };
        let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
        for k in 0..NODES_PER_PANEL {
            t.push(mid + half * xg[k]);
            w.push(half * wg[k]);
        }
    }
    (t, w)
}

/// The quadrature of a sum of poles, `Lambda = 2 max|p| beta`.
fn quadrature_of(sop: &SumOfPoles, beta: f64) -> (Vec<f64>, Vec<f64>) {
    let w_max = sop.poles.iter().fold(0.0f64, |m, p| m.max(p.abs()));
    dyadic_quadrature(2.0 * w_max * beta)
}

/// Normalized imaginary-time `L^2` norm of `a - b`:
/// `sqrt(sum_i w_i |(a - b)(tau_i)|^2)` on the quadrature of the
/// difference.
pub fn l2_difference(a: &SumOfPoles, b: &SumOfPoles, beta: f64) -> f64 {
    let mut diff = a.clone();
    diff.poles.extend_from_slice(&b.poles);
    diff.residues.extend(
        b.residues
            .iter()
            .map(|r| r.iter().map(|c| *c * -1.0).collect()),
    );
    let (t, w) = quadrature_of(&diff, beta);
    let tau: Vec<f64> = t.iter().map(|x| x * beta).collect();
    diff.imtime(beta, &tau)
        .iter()
        .zip(&w)
        .map(|(f, &wi)| wi * f.iter().fold(0.0f64, |s, c| s + c.abs_sqr()))
        .fold(0.0, |s: f64, x| s + x)
        .sqrt()
}

/// The residues that make `sum_p R_p K(tau, p_p)` the best `L^2`
/// approximation of `sop` in imaginary time, and the `L^2` distance of
/// the result.
pub fn fit_residues(
    sop: &SumOfPoles,
    poles: &[f64],
    beta: f64,
) -> Result<(Vec<Vec<Complex>>, f64), String> {
    let (t, w) = quadrature_of(sop, beta);
    // the kernel is weighted by the scaled nodes, the bath is evaluated at the times tau_i = t_i beta
    let tau: Vec<f64> = t.iter().map(|x| x * beta).collect();
    let f = sop.imtime(beta, &tau);
    let cols: Vec<Vec<f64>> = poles
        .iter()
        .map(|&p| {
            t.iter()
                .zip(&w)
                .map(|(&ti, &wi)| wi.sqrt() * grid::kernel(ti, p * beta))
                .collect()
        })
        .collect();
    let svd = JacobiSvd::new(cols)?;
    let (m, nn) = (t.len(), sop.n * sop.n);
    let mut rhs = vec![Complex::ZERO; m * nn];
    for i in 0..m {
        for ab in 0..nn {
            rhs[i * nn + ab] = f[i][ab] * w[i].sqrt();
        }
    }
    let x = svd.solve(&rhs, nn, f64::EPSILON * m.max(poles.len()) as f64);
    let residues: Vec<Vec<Complex>> = (0..poles.len())
        .map(|p| x[p * nn..(p + 1) * nn].to_vec())
        .collect();
    let error = l2_difference(
        sop,
        &SumOfPoles::new(poles.to_vec(), residues.clone(), sop.n),
        beta,
    );
    Ok((residues, error))
}

/// Largest absolute entry of a flat row.
fn row_max_abs(row: &[Complex]) -> f64 {
    row.iter().fold(0.0f64, |m, c| m.max(c.abs()))
}

/// Largest absolute entry.
fn max_abs(rows: &[Vec<Complex>]) -> f64 {
    rows.iter().fold(0.0f64, |m, row| m.max(row_max_abs(row)))
}

/// Index of the first largest element.
fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for k in 1..values.len() {
        if values[k] > values[best] {
            best = k;
        }
    }
    best
}

/// Index of the first smallest element.
fn argmin(values: &[f64]) -> usize {
    let mut best = 0;
    for k in 1..values.len() {
        if values[k] < values[best] {
            best = k;
        }
    }
    best
}

/// Conjugate-pair constrained barycentric rational approximant of adapol,
/// `r(z) = [sum_j f_j w_j / (z - z_j) + f_j^+ wbar_j / (z - zbar_j)] /
/// [sum_j w_j / (z - z_j) + wbar_j / (z - zbar_j)]` with `wbar = conj(w)`
/// and `f_j^+` the conjugate transpose of `f_j`.
struct Rational {
    z: Vec<Complex>,
    /// `n x n` values at the support points, row-major.
    f: Vec<Vec<Complex>>,
    w: Vec<Complex>,
    n: usize,
    /// Largest absolute entry of the residual at the fitting points.
    residual: f64,
}

impl Rational {
    fn new(n: usize) -> Self {
        Self {
            z: vec![],
            f: vec![],
            w: vec![],
            n,
            residual: 0.0,
        }
    }

    /// `r` at the `points`, none of which is a support point.
    fn eval(&self, points: &[Complex]) -> Vec<Vec<Complex>> {
        let nn = self.n * self.n;
        points
            .iter()
            .map(|&zp| {
                let mut num = vec![Complex::ZERO; nn];
                let mut den = Complex::ZERO;
                for ((&zj, fj), &wj) in self.z.iter().zip(&self.f).zip(&self.w) {
                    let wc = wj / (zp - zj);
                    let wcb = wj.conj() / (zp - zj.conj());
                    for a in 0..self.n {
                        for b in 0..self.n {
                            num[a * self.n + b] +=
                                fj[a * self.n + b] * wc + fj[b * self.n + a].conj() * wcb;
                        }
                    }
                    den += wc + wcb;
                }
                num.iter().map(|&x| x / den).collect()
            })
            .collect()
    }

    /// The weights of the smallest residual (adapol): the left singular
    /// vector of the Loewner matrix for its smallest singular value.
    fn fit_weights(&mut self, zf: &[Complex], ff: &[Vec<Complex>]) -> Result<(), String> {
        let (m, nk, nn) = (self.z.len(), zf.len(), self.n * self.n);
        if m == 0 || nk == 0 {
            return Err("aaa: no support point or no fitting point left".to_string());
        }
        // The residual f(Z) d(Z) - n(Z) is linear in (Re w, Im w); each row
        // of the `2m x 2 N n^2` real matrix holds the coefficients of one
        // of its real or imaginary parts. The rows `m .. 2m` carry a factor i.
        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(2 * m);
        for x in 0..2 * m {
            let j = x % m;
            let mirrored = x >= m;
            let mut row = vec![0.0; 2 * nk * nn];
            for k in 0..nk {
                let c = Complex::ONE / (zf[k] - self.z[j]);
                let cb = Complex::ONE / (zf[k] - self.z[j].conj());
                let (c1, c2, c3) = if mirrored {
                    (
                        Complex::I * (c - cb),
                        Complex::I * c,
                        Complex::I * cb * -1.0,
                    )
                } else {
                    (c + cb, c, cb)
                };
                for a in 0..self.n {
                    for b in 0..self.n {
                        let v = ff[k][a * self.n + b] * c1
                            - self.f[j][a * self.n + b] * c2
                            - self.f[j][b * self.n + a].conj() * c3;
                        let col = k * nn + a * self.n + b;
                        row[col] = v.re;
                        row[nk * nn + col] = v.im;
                    }
                }
            }
            rows.push(row);
        }
        let svd = JacobiSvd::new(rows)?;
        let x = svd.smallest_right_vector();
        self.w = (0..m).map(|j| Complex::new(x[j], x[m + j])).collect();
        Ok(())
    }

    /// The poles of `r`: the finite eigenvalues of adapol's arrowhead
    /// pencil, sorted by real part.
    fn poles(&self) -> Result<Vec<Complex>, String> {
        let (mut zz, mut ww) = (Vec::new(), Vec::new());
        for (&zj, &wj) in self.z.iter().zip(&self.w) {
            zz.push(zj);
            zz.push(zj.conj());
            ww.push(wj);
            ww.push(wj.conj());
        }
        spectral::arrowhead_roots(&zz, &ww)
    }

    /// The poles and their residues, the latter as adapol measures them:
    /// the mean of `dz r(p + dz)` over four points on a circle of radius
    /// `RESIDUE_DZ` around the pole. This merges nearly degenerate real
    /// pole pairs (spacing below the radius), whose individual analytic
    /// residues would be large and cancel.
    fn poles_and_residues(&self) -> Result<(Vec<Complex>, Vec<Vec<Complex>>), String> {
        let poles = self.poles()?;
        let dz = [
            Complex::I * RESIDUE_DZ,
            Complex::new(-RESIDUE_DZ, 0.0),
            Complex::I * (-RESIDUE_DZ),
            Complex::new(RESIDUE_DZ, 0.0),
        ];
        let points: Vec<Complex> = poles
            .iter()
            .flat_map(|p| dz.iter().map(move |d| *p + *d))
            .collect();
        let values = self.eval(&points);
        let nn = self.n * self.n;
        let residues = (0..poles.len())
            .map(|k| {
                (0..nn)
                    .map(|ab| {
                        (0..4)
                            .map(|i| values[4 * k + i][ab] * dz[i])
                            .fold(Complex::ZERO, |s, x| s + x)
                            * 0.25
                    })
                    .collect()
            })
            .collect();
        Ok((poles, residues))
    }

    /// The residual `F - r(Z)` at the fitting points.
    fn residual_values(&self, zf: &[Complex], ff: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
        let r = self.eval(zf);
        ff.iter()
            .zip(r)
            .map(|(f, r)| f.iter().zip(&r).map(|(&a, &b)| a - b).collect())
            .collect()
    }

    /// One AAA step: the fitting point of the largest residual joins the
    /// support and leaves the fitting set, together with its conjugate
    /// partner if that is a fitting point too; the weights are refitted
    /// and `res` becomes the new residual.
    fn step(
        &mut self,
        zf: &mut Vec<Complex>,
        ff: &mut Vec<Vec<Complex>>,
        res: &mut Vec<Vec<Complex>>,
    ) -> Result<(), String> {
        if zf.is_empty() {
            return Err("aaa: the fitting set is exhausted".to_string());
        }
        let idx = argmax(
            &(0..zf.len())
                .map(|k| row_max_abs(&res[k]))
                .collect::<Vec<f64>>(),
        );
        let z_new = zf.remove(idx);
        self.z.push(z_new);
        self.f.push(ff.remove(idx));
        let z_conj = z_new.conj();
        if !zf.is_empty() {
            let jc = argmin(
                &(0..zf.len())
                    .map(|k| (zf[k] - z_conj).abs())
                    .collect::<Vec<f64>>(),
            );
            if (zf[jc] - z_conj).abs() < 1e-12 {
                zf.remove(jc);
                ff.remove(jc);
            }
        }
        self.fit_weights(zf, ff)?;
        *res = self.residual_values(zf, ff);
        self.residual = max_abs(res);
        Ok(())
    }

    /// adapol's cleanup: the support points closest to the flagged poles
    /// (a residue below `CLEANUP_RESIDUE_TOL`, or an imaginary part above
    /// `CLEANUP_IMAG_TOL`) go back to the fitting set. A single flagged
    /// pole is left alone. Returns the number of support points removed.
    fn remove_doublets(
        &mut self,
        zf: &mut Vec<Complex>,
        ff: &mut Vec<Vec<Complex>>,
    ) -> Result<usize, String> {
        let (poles, residues) = self.poles_and_residues()?;
        let flagged: Vec<usize> = (0..poles.len())
            .filter(|&p| {
                row_max_abs(&residues[p]) < CLEANUP_RESIDUE_TOL
                    || poles[p].im.abs() > CLEANUP_IMAG_TOL
            })
            .collect();
        if flagged.len() <= 1 {
            return Ok(0);
        }
        let m = self.z.len();
        let candidates: Vec<Complex> = self
            .z
            .iter()
            .copied()
            .chain(self.z.iter().map(|z| z.conj()))
            .collect();
        let mut remove: Vec<usize> = flagged
            .iter()
            .map(|&p| {
                let jc = argmin(
                    &(0..2 * m)
                        .map(|k| (candidates[k] - poles[p]).abs())
                        .collect::<Vec<f64>>(),
                );
                jc % m
            })
            .collect();
        remove.sort_unstable();
        remove.dedup();
        for &i in &remove {
            zf.push(self.z[i]);
            ff.push(self.f[i].clone());
        }
        for &i in remove.iter().rev() {
            self.z.remove(i);
            self.f.remove(i);
        }
        self.fit_weights(zf, ff)?;
        self.residual = max_abs(&self.residual_values(zf, ff));
        Ok(remove.len())
    }
}

/// adapol's AAA with the conjugate-pair constraint: at most `max_steps`
/// steps, stopped early once the residual drops to `tol` (if given),
/// followed by the cleanup of Froissart doublets. Returns the
/// approximant and the number of steps taken.
fn aaa(
    z: &[Complex],
    f: &[Vec<Complex>],
    n: usize,
    max_steps: usize,
    tol: Option<f64>,
) -> Result<(Rational, usize), String> {
    let (mut zf, mut ff) = (z.to_vec(), f.to_vec());
    let mut res = ff.clone();
    let mut rat = Rational::new(n);
    let mut steps = 0;
    while steps < max_steps {
        rat.step(&mut zf, &mut ff, &mut res)?;
        steps += 1;
        if tol.is_some_and(|t| rat.residual <= t) {
            break;
        }
    }
    while rat.remove_doublets(&mut zf, &mut ff)? > 0 {}
    Ok((rat, steps))
}

/// One pass of the search over the number of AAA steps.
#[derive(Clone)]
pub struct Pass {
    /// Number of AAA steps taken.
    pub steps: usize,
    /// The real poles.
    pub poles: Vec<f64>,
    /// The residues fitted in imaginary time.
    pub residues: Vec<Vec<Complex>>,
    /// Largest residual of the AAA at its fitting points.
    pub aaa_error: f64,
    /// Normalized imaginary-time `L^2` error of the pass.
    pub error: f64,
}

/// adapol's pipeline: the AAA pole step (at most `max_steps` steps, or
/// until the residual reaches `aaa_tol`), then the residue step.
fn pipeline(
    sop: &SumOfPoles,
    z: &[Complex],
    f: &[Vec<Complex>],
    beta: f64,
    max_steps: Option<usize>,
    aaa_tol: Option<f64>,
) -> Result<Pass, String> {
    let (rat, steps) = aaa(z, f, sop.n, max_steps.unwrap_or(z.len() - 1), aaa_tol)?;
    let poles: Vec<f64> = rat.poles()?.iter().map(|p| p.re).collect();
    let (residues, error) = fit_residues(sop, &poles, beta)?;
    Ok(Pass {
        steps,
        poles,
        residues,
        aaa_error: rat.residual,
        error,
    })
}

/// adapol's search over the number of AAA steps: a bracket phase (a
/// tolerance-driven AAA; on failure the step count is increased by one,
/// at most `max_upwind_steps` times) and a bisection for the smallest
/// step count that meets the tolerance. Returns every pass that was run,
/// in order, and the pass that meets the tolerance with the fewest steps,
/// if there is one.
pub fn search(
    sop: &SumOfPoles,
    z: &[Complex],
    beta: f64,
    tol: f64,
    max_upwind_steps: usize,
) -> Result<(Vec<Pass>, Option<Pass>), String> {
    let f: Vec<Vec<Complex>> = z.iter().map(|&zp| sop.value(zp)).collect();
    let mut passes = Vec::new();
    let (mut max_steps, mut aaa_tol) = (None, Some(tol));
    let mut best: Option<Pass> = None;
    for _ in 0..max_upwind_steps {
        let pass = pipeline(sop, z, &f, beta, max_steps, aaa_tol)?;
        passes.push(pass.clone());
        if pass.error < tol {
            best = Some(pass);
            break;
        }
        aaa_tol = None;
        max_steps = Some(pass.steps + 1);
    }
    let mut best = match best {
        Some(pass) => pass,
        None => return Ok((passes, None)),
    };
    let (mut low, mut high) = (0usize, best.steps);
    while low + 1 != high {
        let mid = (low + high) / 2;
        let pass = pipeline(sop, z, &f, beta, Some(mid), None)?;
        passes.push(pass.clone());
        if pass.error < tol {
            high = mid;
            best = pass;
        } else {
            low = mid;
        }
    }
    Ok((passes, Some(best)))
}

/// The result of a compression.
#[derive(Clone)]
pub struct Compressed {
    /// The poles and their residue matrices.
    pub sop: SumOfPoles,
    /// Normalized imaginary-time `L^2` error of `sop`.
    pub error: f64,
    /// Number of AAA steps of the approximation.
    pub aaa_steps: usize,
    /// The passes of the search, in the order they were run: (steps,
    /// poles, error, AAA residual).
    pub passes: Vec<(usize, usize, f64, f64)>,
}

/// Compresses `sop` (an `n x n` hybridization) to fewer poles on the
/// sample points `z`, to the normalized imaginary-time `L^2` tolerance
/// `tol`. Fails (adapol's `ValueError`; TRIQS/xca then keeps the full
/// representation) if no step count meets the tolerance.
pub fn compress(
    sop: &SumOfPoles,
    z: &[Complex],
    beta: f64,
    tol: f64,
    max_upwind_steps: usize,
) -> Result<Compressed, String> {
    let (passes, best) = search(sop, z, beta, tol, max_upwind_steps)?;
    let best = best.ok_or_else(|| {
        format!(
            "no approximation within the tolerance {tol:e} with the step counts tried \
             (at most {max_upwind_steps} steps of the bracket phase)"
        )
    })?;
    let aaa_steps = best.steps;
    let passes = passes
        .iter()
        .map(|p| (p.steps, p.poles.len(), p.error, p.aaa_error))
        .collect();
    Ok(Compressed {
        sop: SumOfPoles::new(best.poles, best.residues, sop.n),
        error: best.error,
        aaa_steps,
        passes,
    })
}

#[cfg(test)]
#[path = "../../tests/units/xca/compress_tests.rs"]
mod tests;
