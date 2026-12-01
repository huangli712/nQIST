// Project : nQIST
// File    : src/xca_dlr/solver.rs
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
use super::linalg::lu_solve;
use super::sectors::{AtomicLimit, BlockOp, FockSpace, Ppgf, atomic_ppgf};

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
    /// self-energy and the correlators up to the second order.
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
mod tests {
    use super::*;
    use crate::xca_dlr::grid;
    use crate::xca_dlr::testdata::{self};
    use crate::xca_dlr::topology::connected_topologies;
    use std::path::{Path, PathBuf};

    struct Inputs {
        h_loc: Vec<Complex>,
        c_mats: Vec<Vec<Complex>>,
        poles: Vec<f64>,
        coeffs: Vec<Vec<Complex>>,
    }

    /// `H_loc.txt`, `fundamental_a.txt`, `hyb_poles.txt` and
    /// `hyb_coefs.txt` of a reference case directory.
    fn load_inputs(dir: &Path) -> Inputs {
        let h_loc: Vec<Complex> = testdata::read_complex(dir, "H_loc.txt")
            .iter()
            .flatten()
            .copied()
            .collect();
        let n = h_loc.len().isqrt().trailing_zeros() as usize;
        let c_mats: Vec<Vec<Complex>> = (0..n)
            .map(|a| {
                testdata::read_real(dir, &format!("fundamental_{a}.txt"))
                    .iter()
                    .flatten()
                    .map(|&x| Complex::new(x, 0.0))
                    .collect()
            })
            .collect();
        let (poles, coeffs) = testdata::read_hybridization(dir, n);
        Inputs {
            h_loc,
            c_mats,
            poles,
            coeffs,
        }
    }

    fn flat(dir: &Path, name: &str) -> Vec<Complex> {
        testdata::read_complex(dir, name)
            .iter()
            .flatten()
            .copied()
            .collect()
    }

    /// The largest absolute deviation of `got` from `want`, and the scale
    /// of `want`.
    fn deviation(got: &[Complex], want: &[Complex]) -> (f64, f64) {
        assert_eq!(got.len(), want.len(), "number of entries");
        let scale = want.iter().map(|z| z.abs()).fold(0.0, f64::max);
        let dev = got
            .iter()
            .zip(want)
            .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
        (dev, scale)
    }

    /// A block-wise propagator from full-Fock-space node values
    /// `(t, i, j)`.
    fn blockwise(fock: &FockSpace, r: usize, full: &[Complex]) -> Ppgf {
        let n = fock.dim;
        let mut p = Ppgf::zeros(fock, r);
        for (b, states) in fock.blocks.iter().enumerate() {
            let d = states.len();
            for t in 0..r {
                for i in 0..d {
                    for j in 0..d {
                        p.blocks[b][(t * d + i) * d + j] =
                            full[(t * n + states[i]) * n + states[j]];
                    }
                }
            }
        }
        p
    }

    /// The DLR coefficients of block `b` of a propagator.
    fn block_coefs(itops: &ImTimeOps, p: &Ppgf, b: usize) -> Vec<Complex> {
        let d = p.blocks[b].len() / itops.r;
        let d = d.isqrt();
        let mut c = vec![Complex::ZERO; itops.r * d * d];
        itops.vals2coefs_columns_into(&p.blocks[b], d * d, &mut c);
        c
    }

    /// `sum_k phi_k(tau) cf[k]` of a block, `d x d`.
    fn evaluate(itops: &ImTimeOps, cf: &[Complex], d: usize, tau: f64) -> Vec<Complex> {
        let mut out = vec![Complex::ZERO; d * d];
        for (k, &phi) in itops.basis(tau).iter().enumerate() {
            for (o, &c) in out.iter_mut().zip(&cf[k * d * d..(k + 1) * d * d]) {
                *o = *o + phi * c;
            }
        }
        out
    }

    #[test]
    fn dyson_solution_satisfies_the_volterra_equation() {
        let dir: PathBuf = testdata::dir("dimer", "beta16");
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 0]).unwrap();
        let itops = ImTimeOps::new(16.0, 320.0, 1e-10);
        let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
        let r = itops.r;
        let sigma = blockwise(&fock, r, &flat(&dir, "bare/sig_inc_m1.txt"));
        let g = dyson(&itops, &fock, &g0, &sigma, 0.0).unwrap();
        // TRIQS/xca solves the same equation in its first self-consistency
        // iteration
        let want = flat(&dir, "dyson/iter1.txt");
        let (dev, scale) = deviation(&g.assembled(&fock), &want);
        println!(
            "Dyson equation of the first self-consistency iteration (dimer/beta16, order 1): max |G - TRIQS/xca| = {dev:.3e} (scale {scale:.3e})"
        );
        assert!(
            dev <= 1e-9 * scale,
            "the Dyson solution deviates from TRIQS/xca by {dev:e}"
        );
        // Residual of G = G0 + K * G by a quadrature independent of the
        // DLR machinery (10-point Gauss-Legendre on 40 panels), with K, G0
        // and G taken from their DLR representations.
        let (xs, ws) = grid::gauss_legendre(10);
        for (b, states) in fock.blocks.iter().enumerate() {
            let d = states.len();
            let (g0c, sc, gc) = (
                block_coefs(&itops, &g0, b),
                block_coefs(&itops, &sigma, b),
                block_coefs(&itops, &g, b),
            );
            let mut kconv = vec![Complex::ZERO; r * d * d];
            itops.convolve_mat_into(&g0c, &sc, d, d, d, &mut kconv);
            let mut kc = vec![Complex::ZERO; r * d * d];
            itops.vals2coefs_columns_into(&kconv, d * d, &mut kc);
            let mut worst = 0.0f64;
            for t in [0.37_f64, 1.1, 2.9, 5.3, 8.1, 12.7, 15.3] {
                let panels = 40;
                let mut integ = vec![Complex::ZERO; d * d];
                for p in 0..panels {
                    let (a, end) = (
                        t * p as f64 / panels as f64,
                        t * (p + 1) as f64 / panels as f64,
                    );
                    let (mid, half) = (0.5 * (a + end), 0.5 * (end - a));
                    for (j, &x) in xs.iter().enumerate() {
                        let (s, w) = (mid + half * x, half * ws[j]);
                        let (ks, gs) =
                            (evaluate(&itops, &kc, d, t - s), evaluate(&itops, &gc, d, s));
                        for i in 0..d {
                            for k in 0..d {
                                let mut v = Complex::ZERO;
                                for m in 0..d {
                                    v += ks[i * d + m] * gs[m * d + k];
                                }
                                integ[i * d + k] = integ[i * d + k] + w * v;
                            }
                        }
                    }
                }
                let (gt, g0t) = (evaluate(&itops, &gc, d, t), evaluate(&itops, &g0c, d, t));
                for q in 0..d * d {
                    worst = worst.max((gt[q] - g0t[q] - integ[q]).abs());
                }
            }
            println!(
                "    block {states:?}: max |G - G0 - K * G| on a dense Gauss-Legendre quadrature = {worst:.3e}"
            );
            assert!(
                worst <= 1e-9,
                "the Dyson solution does not satisfy the Volterra equation (block {states:?}): residual {worst:e}"
            );
        }
    }

    #[test]
    fn dyson_with_zero_self_energy_rescales_the_atomic_propagator() {
        // G = G0 + eta G0 * G has the solution G0(tau) exp(-eta tau), because
        // G0(t) G0(s) = -G0(t + s) for an atomic propagator: the running eta
        // enters the Volterra equation with the sign that makes the
        // propagator decay faster, so that the effective chemical potential
        // is eta0 - eta and the converged eta is +log(Z)/beta - eta0; the
        // normalization undoes the rescaling.
        let dir: PathBuf = testdata::dir("dimer", "beta16");
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 0]).unwrap();
        let itops = ImTimeOps::new(16.0, 320.0, 1e-10);
        let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
        let zero = Ppgf::zeros(&fock, itops.r);
        let eta = 0.3;
        let g = dyson(&itops, &fock, &g0, &zero, eta).unwrap();
        let scale = g0.max_abs();
        let mut dev = 0.0f64;
        for (b, states) in fock.blocks.iter().enumerate() {
            let d = states.len();
            for (t, &tau) in itops.tau.iter().enumerate() {
                for q in 0..d * d {
                    let want = g0.blocks[b][(t * d) * d + q] * (-eta * tau).exp();
                    dev = dev.max((g.blocks[b][(t * d) * d + q] - want).abs());
                }
            }
        }
        println!(
            "Dyson equation with Sigma = 0 and eta = {eta}: max |G - G0 exp(-eta tau)| = {dev:.3e} (scale {scale:.3e})"
        );
        assert!(dev <= 1e-11 * scale);
        let mut back = g.clone();
        let mut eta_back = 0.0;
        let z = normalize(&itops, &fock, &mut back, &mut eta_back).unwrap();
        let dev_back = back.max_abs_diff(&g0);
        println!(
            "normalization of that solution: Z - exp(-eta beta) = {:.3e}, max |G - G0| = {dev_back:.3e}, eta after = {eta_back:.12}",
            z - (-eta * itops.beta).exp()
        );
        // The rescaling by exp(-/+eta tau) amplifies the 1e-12 accuracy of
        // the solution by exp(eta beta) = 121.
        assert!((z - (-eta * itops.beta).exp()).abs() <= 1e-11);
        assert!(dev_back <= 1e-9 * scale);
        assert!((eta_back + eta).abs() <= 1e-10);
    }

    /// Reference cases: (group, case, beta, lambda, eps, class of every
    /// flavour, highest order of the reference data, bound on the
    /// deviations relative to the reference scale). The reference of
    /// e_g/beta16 stopped at diff_G = 1.7e-7 and that of e_g/beta2 at
    /// 6.4e-8, so their bounds are looser than the dimer's, as is that of
    /// eg_metal/beta8: its reference (ppgf tolerance 1e-7, the full DLR
    /// basis of 20 poles because the compression fails) stopped at diff_G
    /// of about 5e-8. The metallic case has no exact diagonalization.
    /// hubbard/beta50 (Hubbard atom at half filling with two bath levels
    /// per spin, a Kramers-degenerate ground state) is the low-temperature
    /// case of the normalization schemes: its self-consistent `eta` is
    /// 0.7 .. 0.8, `beta eta` = 35 .. 40.
    const CASES: [(&str, &str, f64, f64, f64, &[usize], usize, f64); 7] = [
        ("dimer", "beta16", 16.0, 320.0, 1e-10, &[0, 0], 4, 1e-8),
        ("dimer", "beta2", 2.0, 40.0, 1e-10, &[0, 0], 4, 1e-8),
        (
            "eg_disc",
            "beta16",
            16.0,
            160.0,
            1e-10,
            &[0, 1, 0, 1],
            2,
            1e-5,
        ),
        ("eg_disc", "beta2", 2.0, 20.0, 1e-10, &[0, 1, 0, 1], 3, 1e-6),
        ("eg_metal", "beta8", 8.0, 80.0, 1e-6, &[0, 1, 0, 1], 3, 1e-6),
        ("hubbard", "beta50", 50.0, 1000.0, 1e-10, &[0, 1], 3, 1e-8),
        // a complex Hermitian H_loc (three orbitals on a ring with flux)
        ("triangle", "beta5", 5.0, 100.0, 1e-10, &[0, 0, 0], 3, 1e-8),
    ];

    type Case<'a> = (&'a str, &'a str, f64, f64, f64, &'a [usize], usize, f64);

    /// The value of `key` in the `summary.txt` of a self-consistent
    /// reference.
    /// Largest entry-wise difference of two objects on the nodes.
    fn ppgf_difference(a: &Ppgf, b: &Ppgf) -> f64 {
        a.blocks
            .iter()
            .zip(&b.blocks)
            .map(|(x, y)| {
                x.iter()
                    .zip(y)
                    .map(|(p, q)| (*p - *q).abs())
                    .fold(0.0f64, f64::max)
            })
            .fold(0.0f64, f64::max)
    }

    /// A hybridization that leaves a flavour untouched (a zero row and
    /// column of its coefficient matrices): the barred operators of that
    /// flavour vanish, the diagrams through them contribute nothing. The
    /// Hubbard atom with only its first flavour hybridizing is the limit
    /// of the atom whose second flavour hybridizes by `eps` times its bath.
    #[test]
    fn a_flavour_without_hybridization_is_the_limit_of_a_weak_one() -> Result<(), String> {
        let dir: PathBuf = testdata::dir("hubbard", "beta50");
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 1]).unwrap();
        let itops = ImTimeOps::new(50.0, 1000.0, 1e-10);
        let run = |eps: f64| {
            let coeffs: Vec<Vec<Complex>> = inp
                .coeffs
                .iter()
                .map(|c| vec![c[0], eps * c[1], eps * c[2], eps * c[3]])
                .collect();
            let mut solver = Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &coeffs, 2)?;
            solver.solve()
        };
        let (none, weak) = (run(0.0)?, run(1e-7)?);
        let (dev_g, dev_s) = (
            ppgf_difference(&none.ppgf, &weak.ppgf),
            ppgf_difference(&none.sigma, &weak.sigma),
        );
        eprintln!(
            "flavour 2 hybridizing by eps = 1e-7: max |G(eps) - G(0)| = {dev_g:e}, max |Sigma(eps) - Sigma(0)| = {dev_s:e}"
        );
        assert!(dev_g <= 1e-6, "{dev_g:e}");
        assert!(dev_s <= 1e-6, "{dev_s:e}");
        Ok(())
    }

    /// Without any hybridization the self-consistent solution is the
    /// atomic propagator: zero self-energy, no shift of the level.
    #[test]
    fn zero_hybridization_leaves_the_atomic_propagator() -> Result<(), String> {
        let dir: PathBuf = testdata::dir("hubbard", "beta50");
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 1]).unwrap();
        let itops = ImTimeOps::new(50.0, 1000.0, 1e-10);
        let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
        let coeffs = vec![vec![Complex::ZERO; 4]; inp.poles.len()];
        let mut solver = Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &coeffs, 2)?;
        let sc = solver.solve()?;
        let zero = Ppgf::zeros(&fock, itops.r);
        let (dev_g, dev_s) = (
            ppgf_difference(&sc.ppgf, &g0),
            ppgf_difference(&sc.sigma, &zero),
        );
        eprintln!(
            "zero hybridization: eta = {:e}, max |G - G0| = {dev_g:e}, max |Sigma| = {dev_s:e}",
            sc.eta
        );
        assert!(sc.eta.abs() <= 1e-12, "{}", sc.eta);
        assert!(dev_g <= 1e-12, "{dev_g:e}");
        assert!(dev_s == 0.0, "{dev_s:e}");
        Ok(())
    }

    fn summary_value(dir: &Path, key: &str) -> f64 {
        std::fs::read_to_string(dir.join("summary.txt"))
            .unwrap()
            .lines()
            .find_map(|line| {
                let mut parts = line.split_whitespace();
                if parts.next() == Some(key) {
                    parts.next().and_then(|v| v.parse().ok())
                } else {
                    None
                }
            })
            .unwrap()
    }

    /// The names of the observables in `summary.txt`.
    fn observable_names(dir: &Path) -> Vec<String> {
        std::fs::read_to_string(dir.join("summary.txt"))
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("obs_"))
            .map(|rest| rest.split_whitespace().next().unwrap().to_string())
            .collect()
    }

    /// The Fock-diagonal weight of the observable `name`, in terms of the
    /// occupation numbers `occ[a][s]` of the flavours.
    fn observable_weight(name: &str, occ: &[Vec<f64>]) -> Option<Box<dyn Fn(usize) -> f64>> {
        let n = occ.len();
        let at = |a: usize| {
            occ.get(a)
                .cloned()
                .unwrap_or_else(|| vec![0.0; occ[0].len()])
        };
        let (n0, n1, n2, n3) = (at(0), at(1), at(2), at(3));
        Some(match name {
            "n0" | "n_up0" => Box::new(move |s| n0[s]),
            "n1" => Box::new(move |s| n1[s]),
            "n0n1" | "docc" | "docc_0" => Box::new(move |s| n0[s] * n1[s]),
            "docc_1" => Box::new(move |s| n2[s] * n3[s]),
            "n_up1" | "n2" => Box::new(move |s| n2[s]),
            "n1n2" => Box::new(move |s| n1[s] * n2[s]),
            "n0_n1" => Box::new(move |s| (n0[s] + n1[s]) * (n2[s] + n3[s])),
            "n_total" => {
                let occ = occ.to_vec();
                Box::new(move |s| (0..n).map(|a| occ[a][s]).sum())
            }
            _ => return None,
        })
    }

    /// Self-consistent solutions of the orders `first..=last` against the
    /// reference data of a case and, when `with_ed`, against its exact
    /// diagonalization.
    fn check_self_consistent(case: &Case, first: usize, last: usize, with_ed: bool, tier: &str) {
        let (group, name, beta, lambda, eps, classes, _, bound) = *case;
        let dir: PathBuf = testdata::dir(group, name);
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, classes).unwrap();
        let itops = ImTimeOps::new(beta, lambda, eps);
        let occ: Vec<Vec<f64>> = (0..fock.n).map(|a| fock.occupation(a)).collect();
        let mut err_ed_previous = f64::INFINITY;
        for order in first..=last {
            let reference = dir.join(format!("sc/m{order}"));
            let mut solver =
                Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, order).unwrap();
            let start = std::time::Instant::now();
            let sc = solver.solve().unwrap();
            let g_tau = solver.green_function(&sc).unwrap();
            let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
            let diff_ref = summary_value(&reference, "diff_G");
            let iter_ref = summary_value(&reference, "n_ppsc_iter");
            println!(
                "[{tier}] {group}/{name} order {order}: {} iterations (TRIQS/xca {}), final max |G_new - G| = {:.3e} (TRIQS/xca {diff_ref:.3e}), eta = {:+.12} (TRIQS/xca {eta_ref:+.12}), -Tr G(beta) - 1 = {:+.1e}, {:.0} ms",
                sc.iterations,
                iter_ref,
                sc.diff,
                sc.eta,
                sc.z - 1.0,
                start.elapsed().as_millis()
            );
            for (i, (diff, eta)) in sc.history.iter().enumerate() {
                println!("    iteration {i}: max |G_new - G| = {diff:.3e}, eta = {eta:+.12}");
            }
            let mut worst = 0.0f64;
            let mut report = |what: &str, dev: f64, scale: f64| {
                println!(
                    "    {what}: max deviation from TRIQS/xca = {dev:.3e} (reference scale {scale:.3e})"
                );
                worst = worst.max(dev / scale.max(1e-300));
                assert!(
                    dev <= bound * scale,
                    "{what}: deviates from TRIQS/xca by {dev:e}"
                );
            };
            report("eta", (sc.eta - eta_ref).abs(), eta_ref.abs().max(1.0));
            let want = flat(&reference, "G_nodes.txt");
            report(
                "pseudo-particle propagator",
                deviation(&sc.ppgf.assembled(&fock), &want).0,
                want.iter().map(|z| z.abs()).fold(0.0, f64::max),
            );
            let want = flat(&reference, "sigma_nodes.txt");
            report(
                "self-energy",
                deviation(&sc.sigma.assembled(&fock), &want).0,
                want.iter().map(|z| z.abs()).fold(0.0, f64::max),
            );
            let want = flat(&reference, "G_tau_nodes.txt");
            report(
                "single-particle G",
                deviation(&g_tau, &want).0,
                want.iter().map(|z| z.abs()).fold(0.0, f64::max),
            );
            for name in observable_names(&reference) {
                let want = summary_value(&reference, &format!("obs_{name}"));
                let weight = observable_weight(&name, &occ).unwrap();
                let got = expectation(&itops, &fock, &sc.ppgf, &fock.diagonal(weight)).unwrap();
                let dev = (got.re - want).abs();
                println!(
                    "    observable {name}: {:.12} (TRIQS/xca {want:.12}), deviation {dev:.3e}",
                    got.re
                );
                assert!(dev <= bound.max(1e-9), "observable {name}");
            }
            if with_ed {
                // The exact diagonalization: G on the dense grid through the
                // DLR representation. The error must fall order by order and
                // equal the error of the reference.
                let ed = dir.join("ed");
                let n2 = fock.n * fock.n;
                let mut gcoef = vec![Complex::ZERO; itops.r * n2];
                itops.vals2coefs_columns_into(&g_tau, n2, &mut gcoef);
                let g_ed = flat(&ed, "G_tau_dense.txt");
                let taus: Vec<f64> = testdata::read_real(&dir, "tau_dense.txt")
                    .iter()
                    .map(|row| row[0])
                    .collect();
                let mut err_ed = 0.0f64;
                for (t, &tau) in taus.iter().enumerate() {
                    let basis = itops.basis(tau);
                    for q in 0..n2 {
                        let mut value = Complex::ZERO;
                        for k in 0..itops.r {
                            value += basis[k] * gcoef[k * n2 + q];
                        }
                        err_ed = err_ed.max((value - g_ed[t * n2 + q]).abs());
                    }
                }
                let err_ref = summary_value(&ed, &format!("err_m{order}"));
                println!(
                    "    max |G - G_ED| on the dense grid = {err_ed:.6e} (TRIQS/xca {err_ref:.6e})"
                );
                assert!(
                    err_ed <= 1.001 * err_ref + 1e-6,
                    "the error against the exact diagonalization is {err_ed:e}, the reference has {err_ref:e}"
                );
                if order > 1 {
                    assert!(
                        err_ed < err_ed_previous,
                        "the error against the exact diagonalization does not fall from order {} to {order}",
                        order - 1
                    );
                }
                err_ed_previous = err_ed;
                for name in observable_names(&ed) {
                    let Some(weight) = observable_weight(&name, &occ) else {
                        continue;
                    };
                    let want = summary_value(&ed, &format!("obs_{name}"));
                    let got = expectation(&itops, &fock, &sc.ppgf, &fock.diagonal(weight))
                        .unwrap()
                        .re;
                    println!(
                        "    against ED: {name} = {got:.9} (ED {want:.9}), deviation {:.3e}",
                        (got - want).abs()
                    );
                }
            }
            println!(
                "    worst deviation relative to the reference scale: {worst:.3e} (bound {bound:.0e})"
            );
        }
    }

    #[test]
    fn self_consistent_solutions_match_triqs_xca() {
        for (i, last) in [3, 3, 2, 2].into_iter().enumerate() {
            check_self_consistent(&CASES[i], 1, last, true, "default");
        }
        check_self_consistent(&CASES[4], 1, 2, false, "default");
        check_self_consistent(&CASES[5], 1, 3, true, "default");
        check_self_consistent(&CASES[6], 1, 3, true, "default");
    }

    /// Heavy: the highest orders (minutes in debug mode, seconds in
    /// release mode).
    #[test]
    #[ignore]
    fn highest_orders_match_triqs_xca() {
        for i in [0usize, 1, 3] {
            check_self_consistent(&CASES[i], CASES[i].6, CASES[i].6, true, "heavy");
        }
        check_self_consistent(&CASES[4], 3, 3, false, "heavy");
        let mut schemes = vec![("root", Normalization::Root)];
        schemes.extend(ODE_SCHEMES);
        check_normalization(&CASES[0], &schemes, 1, 3, "heavy");
        check_normalization(&CASES[5], &ODE_SCHEMES, 2, 3, "heavy");
    }

    /// The normalization schemes other than 'classic' and 'root' and their
    /// names in the references of TRIQS/xca (`norm/<name>/m<M>`).
    const ODE_SCHEMES: [(&str, Normalization); 4] = [
        ("ode+root", Normalization::OdeRoot),
        ("ode+classic", Normalization::OdeClassic),
        ("odeG+root", Normalization::OdeGRoot),
        ("odeG+classic", Normalization::OdeGClassic),
    ];

    /// Self-consistent solutions under the normalization schemes `schemes`
    /// for the orders `first..=last` against the references of TRIQS/xca
    /// under the same schemes (`norm/<name>/m<M>`).
    fn check_normalization(
        case: &Case,
        schemes: &[(&str, Normalization)],
        first: usize,
        last: usize,
        tier: &str,
    ) {
        let (group, name, beta, lambda, eps, classes, _, bound) = *case;
        let dir: PathBuf = testdata::dir(group, name);
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, classes).unwrap();
        let itops = ImTimeOps::new(beta, lambda, eps);
        for order in first..=last {
            for (label, scheme) in schemes {
                let reference = dir.join(format!("norm/{label}/m{order}"));
                let mut solver =
                    Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, order).unwrap();
                solver.normalization = *scheme;
                let start = std::time::Instant::now();
                let sc = solver
                    .solve()
                    .unwrap_or_else(|e| panic!("{group}/{name} {label} order {order}: {e}"));
                let g_tau = solver.green_function(&sc).unwrap();
                let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
                println!(
                    "[{tier}] {group}/{name} {label} order {order}: {} iterations (TRIQS/xca {}), final max |G_new - G| = {:.3e} (TRIQS/xca {:.3e}), eta = {:+.12} (TRIQS/xca {eta_ref:+.12}), -Tr G(beta) - 1 = {:+.1e}, {:.0} ms",
                    sc.iterations,
                    summary_value(&reference, "n_ppsc_iter"),
                    sc.diff,
                    summary_value(&reference, "diff_G"),
                    sc.eta,
                    sc.z - 1.0,
                    start.elapsed().as_millis()
                );
                let mut worst = 0.0f64;
                // without a final root finding eta keeps the relative error of the integration
                // without a final root finding a scheme keeps the relative error (1e-3) of the continuation in eta and
                // in the propagators: it is compared with a 1e-6 bound
                let scheme_bound = if matches!(
                    scheme,
                    Normalization::OdeClassic | Normalization::OdeGClassic
                ) {
                    bound.max(1e-6)
                } else {
                    bound
                };
                let (dev, scale) = ((sc.eta - eta_ref).abs(), eta_ref.abs().max(1.0));
                println!(
                    "    eta: max deviation from TRIQS/xca = {dev:.3e} (reference scale {scale:.3e})"
                );
                worst = worst.max(dev / scale);
                assert!(
                    dev <= scheme_bound * scale,
                    "eta: deviates from TRIQS/xca by {dev:e}"
                );
                let mut report = |what: &str, dev: f64, scale: f64| {
                    println!(
                        "    {what}: max deviation from TRIQS/xca = {dev:.3e} (reference scale {scale:.3e})"
                    );
                    worst = worst.max(dev / scale.max(1e-300));
                    assert!(
                        dev <= scheme_bound * scale,
                        "{what}: deviates from TRIQS/xca by {dev:e}"
                    );
                };
                let want = flat(&reference, "G_nodes.txt");
                report(
                    "pseudo-particle propagator",
                    deviation(&sc.ppgf.assembled(&fock), &want).0,
                    want.iter().map(|z| z.abs()).fold(0.0, f64::max),
                );
                let want = flat(&reference, "sigma_nodes.txt");
                report(
                    "self-energy",
                    deviation(&sc.sigma.assembled(&fock), &want).0,
                    want.iter().map(|z| z.abs()).fold(0.0, f64::max),
                );
                let want = flat(&reference, "G_tau_nodes.txt");
                report(
                    "single-particle G",
                    deviation(&g_tau, &want).0,
                    want.iter().map(|z| z.abs()).fold(0.0, f64::max),
                );
                println!(
                    "    worst deviation relative to the reference scale: {worst:.3e} (bound {bound:.0e})"
                );
            }
        }
    }

    /// 'root' on the dimer and the adiabatic schemes on the Hubbard atom at
    /// order 1 against their own references of TRIQS/xca (the adiabatic
    /// continuation costs about a minute per solution in debug mode, so
    /// the higher orders and the dimer are in the heavy tier).
    #[test]
    fn normalization_schemes_match_triqs_xca() {
        check_normalization(&CASES[0], &[("root", Normalization::Root)], 1, 3, "default");
        check_normalization(&CASES[5], &ODE_SCHEMES, 1, 1, "default");
    }

    /// At low temperature the root of `Z_eta = 1` lies far from the atomic
    /// value `eta = 0` (hubbard/beta50: `beta eta` = 35), where the solution
    /// of the Dyson equation grows like `exp(beta eta)` and its trace at
    /// `beta` is ill-conditioned: Halley's method started at `eta = 0`
    /// fails there (in TRIQS/xca it ends at `eta = -9.2e+02` after 20
    /// self-consistency iterations), the adiabatic continuation provides a
    /// starting point in the basin of the root, and the 'classic' scheme
    /// reaches the root through the magnitude of `Z` alone.
    #[test]
    fn root_finding_needs_the_adiabatic_continuation_at_low_temperature() {
        let (group, name, beta, lambda, eps, classes, ..) = CASES[5];
        let dir: PathBuf = testdata::dir(group, name);
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, classes).unwrap();
        let itops = ImTimeOps::new(beta, lambda, eps);
        let mut solver =
            Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, 1).unwrap();
        let mut ev = Evaluator::new(&itops, &fock, &inp.poles, &inp.coeffs).unwrap();
        let g0 = atomic_ppgf(&fock, &inp.h_loc, &itops).0;
        let sigma = ev.self_energy(&g0, 1).unwrap();
        let (z0, _, _) = solver.z_minus_one_and_derivatives(&sigma, 0.0).unwrap();
        let mut eta = 0.0;
        let failure = solver.halley(&sigma, &mut eta);
        let message = match &failure {
            Ok(()) => "converged".to_string(),
            Err(e) => e.clone(),
        };
        println!(
            "Z(eta = 0) - 1 = {z0:+.3e} for the self-energy of the atomic propagator; Halley's method started at eta = 0: {message}"
        );
        assert!(
            failure.is_err(),
            "Halley's method started at eta = 0 must fail here, it returned eta = {eta:e}"
        );
        for start in [
            solver.ode_eta(&sigma).unwrap(),
            solver.ode_g(&sigma).unwrap(),
        ] {
            let mut eta = start;
            solver.halley(&sigma, &mut eta).unwrap();
            let (z, _, _) = solver.z_minus_one_and_derivatives(&sigma, eta).unwrap();
            println!(
                "    started at the continuation {start:+.15}: Halley's method reaches eta = {eta:+.15}, Z - 1 = {z:+.1e}"
            );
            assert!(z.abs() < 1e-9, "the root of Z was not reached");
        }
        // the self-consistent iteration of order 1 against its 'classic' solution
        let reference = dir.join("sc/m1");
        let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
        let want = flat(&reference, "G_tau_nodes.txt");
        solver.normalization = Normalization::Root;
        let failure = solver.solve();
        assert!(
            failure.is_err(),
            "'root' started at eta = 0 must fail at this temperature"
        );
        for scheme in ODE_SCHEMES {
            solver.normalization = scheme.1;
            let sc = solver.solve().unwrap();
            let (dev, scale) = deviation(&solver.green_function(&sc).unwrap(), &want);
            println!(
                "    {:?}: {} iterations, eta = {:+.12} ('classic' {eta_ref:+.12}), max |G - G_classic| = {dev:.3e}",
                scheme.1, sc.iterations, sc.eta
            );
            if matches!(scheme.1, Normalization::OdeRoot | Normalization::OdeGRoot) {
                assert!((sc.eta - eta_ref).abs() <= 1e-9);
                assert!(
                    dev <= 1e-8 * scale,
                    "the root of a scheme with Halley's method differs from the classic solution"
                );
            } else {
                // without the final root finding eta carries the relative error of the integration
                assert!((sc.eta - eta_ref).abs() <= 1e-3);
                assert!(dev <= 1e-4 * scale);
            }
        }
    }

    /// The RK23 integrator against scipy's `solve_ivp(method = 'RK23')` on
    /// `y' = y cos t` from 0 to 1 with `atol = 1e-6` (`rtol = 1e-3`): 23
    /// evaluations of the right-hand side (5 accepted and 2 rejected steps)
    /// and `y(1) = 2.3194744277772608` (the exact value is 2.319776824715853).
    #[test]
    fn rk23_follows_scipy() {
        let y0 = [Complex::ONE, Complex::new(0.0, 1.0)];
        let (y, nfev) = rk23(
            &mut |t, y| Ok(vec![y[0] * t.cos(), y[1] * t.cos()]),
            &y0,
            1e-6,
        )
        .unwrap();
        let exact = 1.0f64.sin().exp();
        let err = y[0].re - exact;
        println!(
            "RK23: {nfev} evaluations, y(1) = {} + {} i, exact {exact}",
            y[0].re, y[1].im
        );
        assert_eq!(nfev, 23);
        assert!(
            (y[0].re - 2.3194744277772608).abs() <= 1e-14
                && (y[1].im - 2.3194744277772608).abs() <= 1e-14
        );
        // the accuracy is that of the relative tolerance 1e-3
        assert!(err.abs() <= 1e-3 * exact);
    }

    /// The spin operators of the Hubbard atom (flavours 0 = up, 1 = down)
    /// as block-sparse operators: `S_z = (n_0 - n_1) / 2`, `S_+ = c^dag_0 c_1`
    /// and `S_- = c^dag_1 c_0`.
    fn spin_operators(inp: &Inputs, fock: &FockSpace) -> (BlockOp, BlockOp, BlockOp) {
        let dim = fock.dim;
        let (n0, n1) = (fock.occupation(0), fock.occupation(1));
        let mut sz = vec![Complex::ZERO; dim * dim];
        for s in 0..dim {
            sz[s * dim + s] = Complex::new(0.5 * (n0[s] - n1[s]), 0.0);
        }
        // c^dag_a c_b = (c_a)^T c_b in the Fock basis of the real fundamental operators
        let product = |a: usize, b: usize| -> Vec<Complex> {
            let mut out = vec![Complex::ZERO; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        out[i * dim + j] += inp.c_mats[a][k * dim + i] * inp.c_mats[b][k * dim + j];
                    }
                }
            }
            out
        };
        let (sp, sm) = (product(0, 1), product(1, 0));
        (
            fock.block_sparse_operator(&sz).unwrap(),
            fock.block_sparse_operator(&sp).unwrap(),
            fock.block_sparse_operator(&sm).unwrap(),
        )
    }

    /// The one-time correlator of the fundamental operators is the
    /// single-particle Green's function, topology by topology (the
    /// consistency the test of TRIQS/xca checks).
    #[test]
    fn correlator_of_the_fundamental_operators_is_the_green_function() {
        let case = &CASES[0];
        let inp = load_inputs(&testdata::dir(case.0, case.1));
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, case.5).unwrap();
        let itops = ImTimeOps::new(case.2, case.3, case.4);
        let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
        let mut ev = Evaluator::new(&itops, &fock, &inp.poles, &inp.coeffs).unwrap();
        let (c, cdag): (Vec<&BlockOp>, Vec<&BlockOp>) =
            (fock.c.iter().collect(), fock.cdag.iter().collect());
        let mut worst = 0.0f64;
        for order in 1..=2 {
            for topo in connected_topologies(order) {
                let g = ev.green_function_topology(&g0, &topo).unwrap();
                let corr = ev.correlator_topology(&g0, &topo, &c, &cdag).unwrap();
                let (dev, scale) = deviation(&corr, &g);
                worst = worst.max(dev / scale);
            }
            let g = ev.green_function_order(&g0, order).unwrap();
            let corr = ev.correlator_order(&g0, order, &c, &cdag).unwrap();
            let (dev, scale) = deviation(&corr, &g);
            worst = worst.max(dev / scale);
        }
        println!(
            "correlator of (c, c^dag) against the single-particle Green's function, orders 1-2: {worst:.3e} (relative)"
        );
        assert!(
            worst <= 1e-14,
            "the correlator of the fundamental operators deviates from the Green's function by {worst:.3e}"
        );
    }

    /// The spin correlators `[S_z, S_+] (tau) x [S_z, S_-] (0)` of the
    /// Hubbard atom: the raw value of every topology and the
    /// self-consistent increments against TRIQS/xca, and `-C` against the
    /// exact `<T O(tau) O(0)>`.
    #[test]
    fn spin_correlator_matches_triqs_xca_and_ed() {
        let case = &CASES[5];
        let dir = testdata::dir(case.0, case.1);
        let inp = load_inputs(&dir);
        let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, case.5).unwrap();
        let itops = ImTimeOps::new(case.2, case.3, case.4);
        let (sz, sp, sm) = spin_operators(&inp, &fock);
        let (ops_tau, ops_0): (Vec<&BlockOp>, Vec<&BlockOp>) = (vec![&sz, &sp], vec![&sz, &sm]);
        let corr = dir.join("corr");
        let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
        let mut ev = Evaluator::new(&itops, &fock, &inp.poles, &inp.coeffs).unwrap();
        let mut worst = 0.0f64;
        for order in 1..=3 {
            for (k, topo) in connected_topologies(order).iter().enumerate() {
                let raw = ev.correlator_topology(&g0, topo, &ops_tau, &ops_0).unwrap();
                let want = flat(
                    &corr.join("bare"),
                    &format!("corr_m{order}_topo{k}_raw.txt"),
                );
                let (dev, scale) = deviation(&raw, &want);
                worst = worst.max(dev / scale);
            }
        }
        println!("spin correlator, bare orders 1-3 against TRIQS/xca: {worst:.3e} (relative)");
        assert!(
            worst <= 1e-12,
            "the raw spin correlator deviates from TRIQS/xca by {worst:.3e}"
        );
        // self-consistent, and against the exact diagonalization on the dense grid
        let taus: Vec<f64> = testdata::read_real(&dir, "tau_dense.txt")
            .iter()
            .map(|row| row[0])
            .collect();
        let exact = flat(&corr.join("ed"), "corr_tau_dense.txt");
        let mut err_previous = f64::INFINITY;
        for order in 1..=3 {
            let mut solver =
                Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, order).unwrap();
            let sc = solver.solve().unwrap();
            let got = solver.one_time_correlator(&sc, &ops_tau, &ops_0).unwrap();
            let want = flat(&corr.join("sc"), &format!("corr_cum_m{order}.txt"));
            let (dev, scale) = deviation(&got, &want);
            let mut cf = vec![Complex::ZERO; itops.r * 4];
            itops.vals2coefs_columns_into(&got, 4, &mut cf);
            let mut err = 0.0f64;
            for (t, &tau) in taus.iter().enumerate() {
                let basis = itops.basis(tau);
                for q in 0..4 {
                    let mut value = Complex::ZERO;
                    for k in 0..itops.r {
                        value += basis[k] * cf[k * 4 + q];
                    }
                    err = err.max((-value - exact[t * 4 + q]).abs());
                }
            }
            println!(
                "spin correlator order {order}: against TRIQS/xca {dev:.3e} (scale {scale:.3e}); max |-C - <T O O>_ED| on the dense grid = {err:.6e}"
            );
            assert!(
                dev <= 1e-8 * scale,
                "order {order}: the spin correlator deviates from TRIQS/xca by {dev:.3e}"
            );
            if order > 1 {
                assert!(
                    err < err_previous,
                    "the error of the spin correlator against the exact one does not fall at order {order}: {err:e} after {err_previous:e}"
                );
            }
            err_previous = err;
        }
    }
}
