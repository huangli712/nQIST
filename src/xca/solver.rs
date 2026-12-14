// Project : nQIST
// File    : src/xca/solver.rs
// Purpose : self-consistent pseudo-particle propagator of the XCA

//! The self-consistent pseudo-particle propagator of the XCA at a fixed
//! hybridization (TRIQS/xca `dyson_it_ppsc`,
//! `normalize_pseudo_particle_gf` and the iteration of
//! `BlockSparseSolver.solve`):
//!
//! ```text
//! G = G0, eta = 0
//! repeat:
//!     Sigma = sum_{k <= m} Sigma_k[G]
//!     G_new = G0 + K * G_new  with  K = eta G0 + G0 * Sigma     (per block)
//!     Z = -Tr G_new(beta),  deta = log|Z| / beta
//!     G_new(tau) <- G_new(tau) exp(-tau deta),  eta <- eta + deta
//! until max |G_new - G| < tol   (mixing G <- mix G_new + (1 - mix) G in between)
//! ```
//!
//! `G0` is the atomic propagator with its own `eta0`; the running `eta`
//! is the shift beyond it.

use kadanoffbaym::complex::Complex;

use super::boson::BosonBath;
use super::evaluator::Evaluator;
use super::imtime::ImTimeOps;
use super::sectors::{AtomicLimit, BlockOp, FockSpace, Ppgf, atomic_ppgf};
use crate::linalg::lu_solve;

/// The Volterra form of the pseudo-particle Dyson equation,
/// `G = G0 + K * G` with the kernel `K = eta G0 + G0 * Sigma` (time-ordered
/// convolution with the matrix product in the block indices), solved per
/// block as `(I - C_K) G = G0` with the convolution matrix `C_K` on the
/// nodes, then hermitized (TRIQS/xca `dyson_it_ppsc`).
pub fn dyson(
    itops: &ImTimeOps,
    fock: &FockSpace,
    g0: &Ppgf,
    sigma: &Ppgf,
    eta: f64,
) -> Result<Ppgf, String> {
    let r = itops.r;
    if g0.r != r || sigma.r != r {
        return Err(format!(
            "the propagators live on {} and {} nodes, the basis on {r}",
            g0.r, sigma.r
        ));
    }
    let mut g = Ppgf::zeros(fock, r);
    for (b, states) in fock.blocks.iter().enumerate() {
        let d = states.len();
        let (size, n) = (r * d * d, r * d);
        let mut coefs0 = vec![Complex::ZERO; size];
        let mut coefss = vec![Complex::ZERO; size];
        let mut conv = vec![Complex::ZERO; size];
        let mut kernel = vec![Complex::ZERO; size];
        itops.vals2coefs_columns_into(&g0.blocks[b], d * d, &mut coefs0);
        itops.vals2coefs_columns_into(&sigma.blocks[b], d * d, &mut coefss);
        itops.convolve_mat_into(&coefs0, &coefss, d, d, d, &mut conv);
        itops.vals2coefs_columns_into(&conv, d * d, &mut kernel);
        for q in 0..size {
            kernel[q] = kernel[q] + coefs0[q] * eta;
        }
        // A = I - C_K
        let mut a = vec![Complex::ZERO; n * n];
        itops.convmat_mat_into(&kernel, d, &mut a);
        for q in 0..n * n {
            a[q] = -a[q];
        }
        for i in 0..n {
            a[i * n + i] = a[i * n + i] + Complex::ONE;
        }
        let mut x = vec![Complex::ZERO; n * d];
        x.copy_from_slice(&g0.blocks[b]);
        lu_solve(&mut a, n, &mut x, d).map_err(|e| format!("Dyson equation of block {b}: {e}"))?;
        for t in 0..r {
            for i in 0..d {
                for j in 0..d {
                    let (gij, gji) = (x[(t * d + i) * d + j], x[(t * d + j) * d + i]);
                    g.blocks[b][(t * d + i) * d + j] = (gij + gji.conj()) * 0.5;
                }
            }
        }
    }
    Ok(g)
}

/// The propagator at `tau = beta` through the DLR representation, per
/// block (`d x d`, row-major); the nodes need not include `beta`.
pub fn at_beta(itops: &ImTimeOps, fock: &FockSpace, g: &Ppgf) -> Vec<Vec<Complex>> {
    let r = itops.r;
    fock.blocks
        .iter()
        .enumerate()
        .map(|(b, states)| {
            let d = states.len();
            let mut coefs = vec![Complex::ZERO; r * d * d];
            itops.vals2coefs_columns_into(&g.blocks[b], d * d, &mut coefs);
            let mut out = vec![Complex::ZERO; d * d];
            itops.coefs2eval_columns_into(&coefs, d * d, itops.beta, &mut out);
            out
        })
        .collect()
}

/// The trace of a propagator at `tau = beta` through the DLR
/// representation, summed over the blocks.
pub fn trace_beta(itops: &ImTimeOps, fock: &FockSpace, g: &Ppgf) -> Complex {
    let mut z = Complex::ZERO;
    for blk in at_beta(itops, fock, g) {
        let d = blk.len().isqrt();
        for i in 0..d {
            z = z + blk[i * d + i];
        }
    }
    z
}

/// The time-ordered convolution of two propagators of the Fock space,
/// with the matrix product in the block indices, on the nodes.
pub fn convolve(itops: &ImTimeOps, fock: &FockSpace, a: &Ppgf, b: &Ppgf) -> Result<Ppgf, String> {
    let r = itops.r;
    if a.r != r || b.r != r {
        return Err(format!(
            "the propagators live on {} and {} nodes, the basis on {r}",
            a.r, b.r
        ));
    }
    let mut out = Ppgf::zeros(fock, r);
    for (blk, states) in fock.blocks.iter().enumerate() {
        let d = states.len();
        let size = r * d * d;
        let (mut ca, mut cb) = (vec![Complex::ZERO; size], vec![Complex::ZERO; size]);
        itops.vals2coefs_columns_into(&a.blocks[blk], d * d, &mut ca);
        itops.vals2coefs_columns_into(&b.blocks[blk], d * d, &mut cb);
        itops.convolve_mat_into(&ca, &cb, d, d, d, &mut out.blocks[blk]);
    }
    Ok(out)
}

/// The 'classic' normalization (TRIQS/xca `normalize_pseudo_particle_gf`):
/// `Z = -Tr G(beta)`, `deta = log|Z| / beta`, `G(tau) <- G(tau) exp(-tau deta)`
/// and `eta <- eta + deta`. Returns `Z` before the shift, which is 1 at
/// self-consistency.
///
/// The magnitude of `Z` is used as in TRIQS/xca: far from self-consistency
/// the solution of the Dyson equation grows like `exp(beta |eta - eta*|)`
/// and its value at `beta` is then ill-conditioned, to the point of a
/// negative `Z`, while `log|Z| / beta` still points towards `eta*`.
pub fn normalize(
    itops: &ImTimeOps,
    fock: &FockSpace,
    g: &mut Ppgf,
    eta: &mut f64,
) -> Result<f64, String> {
    let z = -trace_beta(itops, fock, g);
    let abs_z = z.abs();
    if !abs_z.is_finite() || abs_z == 0.0 {
        return Err(format!(
            "-Tr G(beta) = ({}, {}): not a finite non-zero partition function",
            z.re, z.im
        ));
    }
    let deta = abs_z.ln() / itops.beta;
    for blk in &mut g.blocks {
        let per_node = blk.len() / itops.r;
        for (t, &tau) in itops.tau.iter().enumerate() {
            let scale = (-tau * deta).exp();
            for x in &mut blk[t * per_node..(t + 1) * per_node] {
                *x = *x * scale;
            }
        }
    }
    *eta += deta;
    Ok(z.re)
}

/// The expectation value `-Tr[O G(beta)]` with `G(beta)` through the DLR
/// representation (the density matrix is `rho = -G(beta)`), for an
/// operator that preserves the blocks.
pub fn expectation(
    itops: &ImTimeOps,
    fock: &FockSpace,
    g: &Ppgf,
    op: &BlockOp,
) -> Result<Complex, String> {
    let at_beta = at_beta(itops, fock, g);
    let mut s = Complex::ZERO;
    for (b, blk) in op.blocks.iter().enumerate() {
        if let Some(blk) = blk {
            if blk.dst != b {
                return Err(format!(
                    "the operator maps block {b} to block {}: expectation values need block-diagonal operators",
                    blk.dst
                ));
            }
            let d = fock.blocks[b].len();
            for i in 0..d {
                for j in 0..d {
                    s = s + blk.data[i * d + j] * at_beta[b][j * d + i];
                }
            }
        }
    }
    Ok(-s)
}

/// The normalization scheme of the self-consistent iteration (TRIQS/xca
/// `normalization`): how `eta` is adjusted so that `-Tr G(beta) = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    /// The solution of the Dyson equation at the current `eta` is rescaled
    /// by [`normalize`].
    Classic,
    /// `eta` solves `Z_eta = 1` at fixed self-energy with Halley's method,
    /// then `G` solves the Dyson equation there.
    Root,
    /// `eta` follows the root of `Z_alpha, eta = 1` along the adiabatic
    /// switching `alpha Sigma`, `alpha: 0 -> 1` (a RK23 integration), then
    /// [`Normalization::Root`].
    OdeRoot,
    /// As [`Normalization::OdeRoot`], then [`Normalization::Classic`].
    OdeClassic,
    /// As [`Normalization::OdeRoot`] with the continuation integrated for
    /// the propagator instead of `eta`, then [`Normalization::Root`].
    OdeGRoot,
    /// As [`Normalization::OdeGRoot`], then [`Normalization::Classic`].
    OdeGClassic,
}

/// A self-consistent solution at a fixed hybridization.
#[derive(Clone, Debug)]
pub struct SelfConsistent {
    /// The pseudo-particle propagator on the nodes.
    pub ppgf: Ppgf,
    /// The self-energy of the orders `1..=m` on the nodes, that of the
    /// last iteration.
    pub sigma: Ppgf,
    /// The shift of the pseudo-particle chemical potential beyond `eta0`.
    pub eta: f64,
    /// `-Tr G(beta)` before the last normalization (1 at self-consistency).
    pub z: f64,
    /// `max |G_new - G|` of the last iteration.
    pub diff: f64,
    /// Number of iterations.
    pub iterations: usize,
    /// `(diff, eta)` after every iteration.
    pub history: Vec<(f64, f64)>,
}

/// The XCA at a fixed hybridization, truncated at `max_order`.
pub struct Solver<'a> {
    itops: &'a ImTimeOps,
    fock: &'a FockSpace,
    atom: AtomicLimit,
    g0: Ppgf,
    ev: Evaluator<'a>,
    /// The hybridization and the bosonic bath the evaluator was built with.
    hyb_poles: Vec<f64>,
    hyb_coeffs: Vec<Vec<Complex>>,
    boson: Option<BosonBath>,
    /// Highest order of the skeleton expansion.
    pub max_order: usize,
    /// Convergence criterion on `max |G_new - G|`.
    pub tol: f64,
    /// Iteration limit.
    pub maxiter: usize,
    /// Mixing of the pseudo-particle propagator, `G <- mix G_new + (1 - mix) G`.
    pub mix: f64,
    /// Normalization scheme of every iteration.
    pub normalization: Normalization,
}

impl<'a> Solver<'a> {
    /// For the Fock-basis local Hamiltonian and the hybridization
    /// `sum_l c_l K(tau, om_l)`, truncated at `max_order`.
    pub fn new(
        itops: &'a ImTimeOps,
        fock: &'a FockSpace,
        h_loc: &[Complex],
        poles: &[f64],
        coeffs: &[Vec<Complex>],
        max_order: usize,
    ) -> Result<Solver<'a>, String> {
        let (g0, atom) = atomic_ppgf(fock, h_loc, itops);
        let ev = Evaluator::new(itops, fock, poles, coeffs)?;
        Ok(Solver {
            itops,
            fock,
            atom,
            g0,
            ev,
            hyb_poles: poles.to_vec(),
            hyb_coeffs: coeffs.to_vec(),
            boson: None,
            max_order,
            tol: 1e-9,
            maxiter: 200,
            mix: 1.0,
            normalization: Normalization::Classic,
        })
    }

    /// The DLR basis.
    pub fn itops(&self) -> &'a ImTimeOps {
        self.itops
    }

    /// `eta0` of the atomic propagator.
    pub fn eta0(&self) -> f64 {
        self.atom.eta0
    }

    /// The Fock space.
    pub fn fock(&self) -> &FockSpace {
        self.fock
    }

    /// The diagram evaluator.
    pub fn evaluator(&self) -> &Evaluator<'a> {
        &self.ev
    }

    /// Replaces the hybridization (the DMFT loop).
    pub fn set_hybridization(
        &mut self,
        poles: &[f64],
        coeffs: &[Vec<Complex>],
    ) -> Result<(), String> {
        self.rebuild_evaluator(poles, coeffs)?;
        Ok(())
    }

    /// Rebuild the evaluator for the hybridization and the bosonic bath.
    fn rebuild_evaluator(&mut self, poles: &[f64], coeffs: &[Vec<Complex>]) -> Result<(), String> {
        let mut ev = Evaluator::new(self.itops, self.fock, poles, coeffs)?;
        if let Some(bath) = &self.boson {
            ev.set_boson_bath(bath.clone())?;
        }
        self.ev = ev;
        self.hyb_poles = poles.to_vec();
        self.hyb_coeffs = coeffs.to_vec();
        Ok(())
    }

    /// Attach (or detach) the bosonic bath: its lines enter the
    /// self-energy and the correlators at every order.
    pub fn set_boson_bath(&mut self, bath: Option<BosonBath>) -> Result<(), String> {
        self.boson = bath;
        let (poles, coeffs) = (self.hyb_poles.clone(), self.hyb_coeffs.clone());
        self.rebuild_evaluator(&poles, &coeffs)
    }

    /// Iterates the pseudo-particle self-consistency.
    pub fn solve(&mut self) -> Result<SelfConsistent, String> {
        self.solve_with_progress(&mut |_, _, _| {})
    }

    /// As `solve`, calling `progress` after every iteration with the
    /// iteration number, `max |G_new - G|` and `eta`.
    pub fn solve_with_progress(
        &mut self,
        progress: &mut dyn FnMut(usize, f64, f64),
    ) -> Result<SelfConsistent, String> {
        let mut g = self.g0.clone();
        let mut eta = 0.0;
        let mut sigma = Ppgf::zeros(self.fock, self.itops.r);
        let (mut z, mut diff, mut history) = (1.0, f64::INFINITY, Vec::new());
        let mut converged = false;
        for _ in 0..self.maxiter {
            sigma = self.ev.self_energy(&g, self.max_order)?;
            let g_new = match self.normalization {
                Normalization::Classic => {
                    let mut g_new = dyson(self.itops, self.fock, &self.g0, &sigma, eta)?;
                    z = normalize(self.itops, self.fock, &mut g_new, &mut eta)?;
                    g_new
                }
                Normalization::Root => {
                    self.halley(&sigma, &mut eta)?;
                    self.at_root(&sigma, eta, &mut z)?
                }
                Normalization::OdeRoot => {
                    eta = self.ode_eta(&sigma)?;
                    self.halley(&sigma, &mut eta)?;
                    self.at_root(&sigma, eta, &mut z)?
                }
                Normalization::OdeClassic => {
                    eta = self.ode_eta(&sigma)?;
                    let mut g_new = dyson(self.itops, self.fock, &self.g0, &sigma, eta)?;
                    z = normalize(self.itops, self.fock, &mut g_new, &mut eta)?;
                    g_new
                }
                Normalization::OdeGRoot => {
                    eta = self.ode_g(&sigma)?;
                    self.halley(&sigma, &mut eta)?;
                    self.at_root(&sigma, eta, &mut z)?
                }
                Normalization::OdeGClassic => {
                    eta = self.ode_g(&sigma)?;
                    let mut g_new = dyson(self.itops, self.fock, &self.g0, &sigma, eta)?;
                    z = normalize(self.itops, self.fock, &mut g_new, &mut eta)?;
                    g_new
                }
            };
            diff = g_new.max_abs_diff(&g);
            history.push((diff, eta));
            progress(history.len(), diff, eta);
            if diff < self.tol {
                g = g_new;
                converged = true;
                break;
            }
            if self.mix == 1.0 {
                g = g_new;
            } else {
                for (x, y) in g.blocks.iter_mut().zip(&g_new.blocks) {
                    for (x, y) in x.iter_mut().zip(y) {
                        *x = *x * (1.0 - self.mix) + *y * self.mix;
                    }
                }
            }
        }
        if !converged {
            let tail: Vec<String> = history
                .iter()
                .rev()
                .take(5)
                .map(|(d, e)| format!("{d:e} (eta {e:+.9})"))
                .collect();
            return Err(format!(
                "the pseudo-particle self-consistency did not converge in {} iterations (max |G_new - G| = {diff:e}; the last five: {})",
                self.maxiter,
                tail.join(", ")
            ));
        }
        Ok(SelfConsistent {
            ppgf: g,
            sigma,
            eta,
            z,
            diff,
            iterations: history.len(),
            history,
        })
    }

    /// `G` solving the Dyson equation at `eta` and `-Tr G(beta)` in `z`.
    fn at_root(&self, sigma: &Ppgf, eta: f64, z: &mut f64) -> Result<Ppgf, String> {
        let g = dyson(self.itops, self.fock, &self.g0, sigma, eta)?;
        *z = -trace_beta(self.itops, self.fock, &g).re;
        Ok(g)
    }

    /// `Z_eta - 1 = -Tr G_eta(beta) - 1` with `G_eta` solving the Dyson
    /// equation at fixed self-energy, and its first two derivatives
    /// `-Tr (G * G)(beta)` and `-2 Tr (G * G * G)(beta)` (TRIQS/xca
    /// `Z_alpha_minus_one_and_derivative_and_2nd_derivative`).
    fn z_minus_one_and_derivatives(
        &self,
        sigma: &Ppgf,
        eta: f64,
    ) -> Result<(f64, f64, f64), String> {
        let g = dyson(self.itops, self.fock, &self.g0, sigma, eta)?;
        let gg = convolve(self.itops, self.fock, &g, &g)?;
        let ggg = convolve(self.itops, self.fock, &gg, &g)?;
        Ok((
            -trace_beta(self.itops, self.fock, &g).re - 1.0,
            -trace_beta(self.itops, self.fock, &gg).re,
            -2.0 * trace_beta(self.itops, self.fock, &ggg).re,
        ))
    }

    /// Halley's method for `Z_eta = 1` at fixed self-energy (scipy
    /// `root_scalar(method = 'halley')` as TRIQS/xca calls it): at most 50
    /// iterations, converged when the step is below `10 eps`, starting
    /// from `eta`.
    fn halley(&self, sigma: &Ppgf, eta: &mut f64) -> Result<(), String> {
        let xtol = 10.0 * self.itops.eps;
        let (mut x, mut step) = (*eta, 0.0);
        for _ in 0..50 {
            let (f, f1, f2) = self.z_minus_one_and_derivatives(sigma, x)?;
            if f1 == 0.0 {
                return Err(format!(
                    "Halley's method for eta met a vanishing derivative of Z at eta = {x:e}"
                ));
            }
            let s = f / f1;
            let x_new = x - s / (1.0 - s * f2 / (2.0 * f1));
            step = x_new - x;
            if !x_new.is_finite() {
                return Err(format!(
                    "Halley's method for eta left the finite numbers near eta = {x:e}"
                ));
            }
            x = x_new;
            if step.abs() < xtol {
                *eta = x;
                return Ok(());
            }
        }
        Err(format!(
            "Halley's method for eta did not converge in 50 iterations (eta = {x:e}, last step {step:e})"
        ))
    }

    /// `G * G` and `G * Sigma * G`.
    fn second_order(&self, g: &Ppgf, sigma: &Ppgf) -> Result<(Ppgf, Ppgf), String> {
        let gg = convolve(self.itops, self.fock, g, g)?;
        let gsg = convolve(
            self.itops,
            self.fock,
            g,
            &convolve(self.itops, self.fock, sigma, g)?,
        )?;
        Ok((gg, gsg))
    }

    /// `d eta / d alpha` along the root of `Z_alpha, eta = 1`, with `G_alpha`
    /// solving the Dyson equation for the self-energy `alpha Sigma`:
    /// `-Tr[G_alpha * Sigma * G_alpha](beta) / -Tr[G_alpha * G_alpha](beta)`
    /// (TRIQS/xca `deta_dalpha`).
    fn deta_dalpha(&self, sigma: &Ppgf, alpha: f64, eta: f64) -> Result<f64, String> {
        let g = dyson(
            self.itops,
            self.fock,
            &self.g0,
            &sigma.scaled(Complex::new(alpha, 0.0)),
            eta,
        )?;
        let (gg, gsg) = self.second_order(&g, sigma)?;
        Ok(-(-trace_beta(self.itops, self.fock, &gsg).re)
            / (-trace_beta(self.itops, self.fock, &gg).re))
    }

    /// `eta` from the adiabatic continuation of the root along the switching
    /// `alpha Sigma` (TRIQS/xca `solve_ppsc_chempot_adiabatic_ode`), from
    /// `eta(0) = 0`.
    fn ode_eta(&self, sigma: &Ppgf) -> Result<f64, String> {
        let (y, _) = rk23(
            &mut |alpha, y| {
                Ok(vec![Complex::new(
                    self.deta_dalpha(sigma, alpha, y[0].re)?,
                    0.0,
                )])
            },
            &[Complex::ZERO],
            self.ode_atol(),
        )?;
        Ok(y[0].re)
    }

    /// The propagator of the flat vector `y` (the blocks of `G0` in order).
    fn from_flat(&self, y: &[Complex]) -> Result<Ppgf, String> {
        let mut g = self.g0.clone();
        let mut k = 0;
        for blk in &mut g.blocks {
            let n = blk.len();
            let part = y
                .get(k..k + n)
                .ok_or("the propagator vector is too short")?;
            blk.copy_from_slice(part);
            k += n;
        }
        Ok(g)
    }

    /// `dG/dalpha` of the continuation of the propagator along the root of
    /// `Z_alpha, eta = 1`, with the self-energy `alpha Sigma` in the Dyson
    /// equation and `Sigma` itself in the convolutions (as TRIQS/xca):
    /// `G * Sigma * G - (G * G) Tr[G * Sigma * G] / Tr[G * G]`, the traces at
    /// `beta`. `_alpha` only fixes the type of the right-hand side.
    fn dg_dalpha(&self, sigma: &Ppgf, _alpha: f64, y: &[Complex]) -> Result<Vec<Complex>, String> {
        let g = self.from_flat(y)?;
        let (gg, mut gsg) = self.second_order(&g, sigma)?;
        let tr_gg = trace_beta(self.itops, self.fock, &gg).re;
        if tr_gg == 0.0 || !tr_gg.is_finite() {
            return Err(format!(
                "Tr[G G](beta) = {tr_gg:e} in the adiabatic continuation of the propagator"
            ));
        }
        let tr_gsg = trace_beta(self.itops, self.fock, &gsg).re;
        gsg.axpy(Complex::new(-tr_gsg / tr_gg, 0.0), &gg);
        Ok(gsg.blocks.concat())
    }

    /// `eta` from the adiabatic continuation integrated for the propagator
    /// (TRIQS/xca `solve_ppsc_chempot_adiabatic_ode_G`):
    /// `eta = Tr[G0 Sigma G] / Tr[G0 G]` with
    /// `Tr[G0 Sigma G] = Tr[G - G0 - G0 * Sigma * G]`, the traces at `beta`.
    fn ode_g(&self, sigma: &Ppgf) -> Result<f64, String> {
        let y0: Vec<Complex> = self.g0.blocks.concat();
        let (y, _) = rk23(
            &mut |alpha, y| self.dg_dalpha(sigma, alpha, y),
            &y0,
            self.ode_atol(),
        )?;
        let g = self.from_flat(&y)?;
        let g0sg = convolve(
            self.itops,
            self.fock,
            &self.g0,
            &convolve(self.itops, self.fock, sigma, &g)?,
        )?;
        let mut rest = Ppgf::zeros(self.fock, self.itops.r);
        rest.axpy(Complex::ONE, &g);
        rest.axpy(-Complex::ONE, &self.g0);
        rest.axpy(-Complex::ONE, &g0sg);
        let den = trace_beta(
            self.itops,
            self.fock,
            &convolve(self.itops, self.fock, &self.g0, &g)?,
        )
        .re;
        if den == 0.0 || !den.is_finite() {
            return Err(format!(
                "Tr[G0 G](beta) = {den:e} in the adiabatic continuation of the propagator"
            ));
        }
        Ok(trace_beta(self.itops, self.fock, &rest).re / den)
    }

    /// Absolute tolerance of the adiabatic continuations (`100 eps`, as in
    /// TRIQS/xca).
    fn ode_atol(&self) -> f64 {
        100.0 * self.itops.eps
    }

    /// The single-particle Green's function on a converged propagator,
    /// entries `(t, mu, kap)`.
    pub fn green_function(&mut self, solution: &SelfConsistent) -> Result<Vec<Complex>, String> {
        self.ev.green_function(&solution.ppgf, self.max_order)
    }

    /// The one-time correlator on a converged propagator, entries `(t, i, j)`
    /// for the operators `ops_tau[i]` at `tau` and `ops_0[j]` at `0`, of the
    /// orders `1..=max_order` (TRIQS/xca `eval_one_time_correlator`): the
    /// convention of the single-particle Green's function, which the
    /// fundamental operators `c` and `c^dag` give back.
    pub fn one_time_correlator(
        &mut self,
        solution: &SelfConsistent,
        ops_tau: &[&BlockOp],
        ops_0: &[&BlockOp],
    ) -> Result<Vec<Complex>, String> {
        self.ev
            .correlator(&solution.ppgf, self.max_order, ops_tau, ops_0)
    }
}

/// Integrates `y' = rhs(t, y)` from `t = 0` to `t = 1` with the
/// Bogacki–Shampine RK23 of scipy (`solve_ivp(method = 'RK23')`, as
/// TRIQS/xca calls it): relative tolerance `1e-3`, absolute tolerance
/// `atol`, Hairer's initial step, the root-mean-square norm of the scaled
/// error (scipy's `norm`), safety
/// factor 0.9 and step factors within `0.2 .. 10` (at most 1 after a
/// rejected step). Returns `y(1)` and the number of evaluations of the
/// right-hand side.
fn rk23(
    rhs: &mut dyn FnMut(f64, &[Complex]) -> Result<Vec<Complex>, String>,
    y0: &[Complex],
    atol: f64,
) -> Result<(Vec<Complex>, usize), String> {
    const RTOL: f64 = 1e-3;
    const SAFETY: f64 = 0.9;
    const MIN_FACTOR: f64 = 0.2;
    const MAX_FACTOR: f64 = 10.0;
    // scipy's `norm` of the IVP module: the root mean square over the components
    let norm = |v: &[Complex], s: &[f64]| {
        {
            v.iter()
                .zip(s)
                .map(|(c, a)| (c.abs() / a).powi(2))
                .sum::<f64>()
                / v.len() as f64
        }
        .sqrt()
    };
    let (mut t, mut y) = (0.0, y0.to_vec());
    let mut nfev = 1;
    let mut f = rhs(t, &y)?;
    // Hairer's initial step (scipy `select_initial_step`, error estimator order 2)
    let scale: Vec<f64> = y.iter().map(|c| atol + c.abs() * RTOL).collect();
    let (d0, d1) = (norm(&y, &scale), norm(&f, &scale));
    let mut h0 = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6
    } else {
        0.01 * d0 / d1
    };
    h0 = h0.min(1.0);
    let y1: Vec<Complex> = y.iter().zip(&f).map(|(a, b)| *a + *b * h0).collect();
    let f1 = rhs(h0, &y1)?;
    nfev += 1;
    let d2 = norm(
        &f1.iter().zip(&f).map(|(a, b)| *a - *b).collect::<Vec<_>>(),
        &scale,
    ) / h0;
    let h1 = if d1 <= 1e-15 && d2 <= 1e-15 {
        (1e-6f64).max(h0 * 1e-3)
    } else {
        (0.01 / d1.max(d2)).powf(1.0 / 3.0)
    };
    let mut h_abs = (100.0 * h0).min(h1).min(1.0);
    let mut step_rejected = false;
    let mut steps = 0usize;
    while t < 1.0 {
        steps += 1;
        if steps > 100_000 {
            return Err(
                "the RK23 integration of the adiabatic continuation did not reach alpha = 1 in 100000 steps"
                    .to_string(),
            );
        }
        // scipy: `min_step = 10 |nextafter(t, inf) - t|`
        let min_step = 10.0 * (f64::from_bits(t.to_bits() + 1) - t);
        h_abs = h_abs.max(min_step);
        let mut accepted = false;
        while !accepted {
            if h_abs < min_step {
                return Err(
                    "the RK23 integration reached a step size below the spacing of the numbers"
                        .to_string(),
                );
            }
            let t_new = (t + h_abs).min(1.0);
            let h = t_new - t;
            h_abs = h;
            let k1 = &f;
            let y2: Vec<Complex> = y.iter().zip(k1).map(|(a, b)| *a + *b * (h / 2.0)).collect();
            let k2 = rhs(t + h / 2.0, &y2)?;
            let y3: Vec<Complex> = y
                .iter()
                .zip(&k2)
                .map(|(a, b)| *a + *b * (3.0 * h / 4.0))
                .collect();
            let k3 = rhs(t + 3.0 * h / 4.0, &y3)?;
            let y_new: Vec<Complex> = (0..y.len())
                .map(|i| {
                    y[i] + (k1[i] * (2.0 / 9.0) + k2[i] * (1.0 / 3.0) + k3[i] * (4.0 / 9.0)) * h
                })
                .collect();
            let k4 = rhs(t + h, &y_new)?;
            nfev += 3;
            let scale: Vec<f64> = y
                .iter()
                .zip(&y_new)
                .map(|(a, b)| atol + a.abs().max(b.abs()) * RTOL)
                .collect();
            let err: Vec<Complex> = (0..y.len())
                .map(|i| {
                    (k1[i] * (5.0 / 72.0) - k2[i] * (1.0 / 12.0) - k3[i] * (1.0 / 9.0)
                        + k4[i] * (1.0 / 8.0))
                        * h
                })
                .collect();
            let error_norm = norm(&err, &scale);
            let factor = if error_norm == 0.0 {
                MAX_FACTOR
            } else {
                SAFETY * error_norm.powf(-1.0 / 3.0)
            };
            if error_norm < 1.0 {
                let factor = if step_rejected {
                    factor.min(1.0)
                } else {
                    factor
                };
                h_abs *= factor.min(MAX_FACTOR);
                (t, y, f) = (t_new, y_new, k4);
                accepted = true;
            } else {
                h_abs *= factor.max(MIN_FACTOR);
                step_rejected = true;
            }
        }
    }
    Ok((y, nfev))
}

#[cfg(test)]
#[path = "../../tests/units/xca/solver_tests.rs"]
mod tests;
