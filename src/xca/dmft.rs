// Project : nQIST
// File    : src/xca/dmft.rs
// Purpose : Bethe-lattice DMFT with the XCA impurity solver
//
//           and the DLR-native Bethe driver of the nQIST impurity
//           solver (`run_equilibrium_xca_native`).

//! Bethe-lattice DMFT with the XCA impurity solver on the DLR grid,
//! following the workflow of the TRIQS/xca reference runs:
//!
//! ```text
//! Delta = free Bethe bath at half filling     (every order starts afresh)
//! repeat:
//!     (G, Sigma, eta) = impurity solve with Delta, orders 1..=m
//!     Delta_new(i nu) = t^2 G(i nu)
//!     err = max |Delta_new - Delta| / max |Delta_new| on the imaginary time nodes
//!     Delta <- (1 - mix) Delta + mix Delta_new          (linear mixing)
//! until err < tol; then one more impurity solve with the unmixed Delta_new
//! ```
//!
//! The hybridization is kept in pole form with the poles at the DLR
//! frequencies: the DLR coefficients `g_k` of `G(tau) = sum_k g_k K(tau, om_k)`
//! are also those of `G(i nu) = sum_k g_k / (i nu - om_k)`, so `Delta = t^2 G`
//! needs no Matsubara transform and no fit, and mixing `Delta(i nu)`
//! linearly is mixing the coefficients. The reference uses every DLR pole
//! as well in its first order and compresses the bath only at higher
//! orders.
//!
//! With [`BetheDmft::hyb_compression`] set, the hybridization is
//! compressed to a few poles before every impurity solve of second order
//! and above, as the reference does (`fit_hybridization`, see
//! [`super::compress`]); the new bath is always formed from the full-basis
//! Green's function.

use kadanoffbaym::complex::Complex;
use std::time::Instant;

use super::compress::{self, SumOfPoles};
use super::grid;
use super::imtime::ImTimeOps;
use super::solver::{SelfConsistent, Solver};
use crate::dmft::{EquilibriumLog, check_bath_map, set_bwd_from_fwd_mat};
use crate::io::{dens_pp_mu_line, iter_line};
use crate::solver::{ImpuritySolver, Solver as Family};
use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};

/// The result of one DMFT run.
#[derive(Clone, Debug)]
pub struct DmftSolution {
    /// The impurity solution with the unmixed self-consistent bath.
    pub sc: SelfConsistent,
    /// The local Green's function on the nodes, entries `(t, mu, kap)`.
    pub g_tau: Vec<Complex>,
    /// The hybridization of that solve: coefficient matrices, one per pole
    /// of `poles`.
    pub coeffs: Vec<Vec<Complex>>,
    /// The poles of that hybridization: the DLR frequencies, or fewer when
    /// the hybridization is compressed.
    pub poles: Vec<f64>,
    /// Whether the compression of that hybridization failed, so that the
    /// solve used the full DLR basis.
    pub compression_failed: bool,
    /// The same hybridization before any compression: coefficient matrices,
    /// one per DLR pole.
    pub full_coeffs: Vec<Vec<Complex>>,
    /// Normalized imaginary-time `L^2` distance between `coeffs` and
    /// `full_coeffs`, when the hybridization was compressed.
    pub compression_error: Option<f64>,
    /// The same hybridization on the imaginary time nodes, entries
    /// `(t, a, b)`.
    pub delta_nodes: Vec<Complex>,
    /// The last `err`.
    pub err: f64,
    /// Number of DMFT iterations.
    pub iterations: usize,
    /// `err` after every iteration.
    pub history: Vec<f64>,
}

/// Progress report of one DMFT iteration.
#[derive(Clone, Copy, Debug)]
pub struct DmftProgress {
    pub iteration: usize,
    pub err: f64,
    pub ppgf_iterations: usize,
    pub eta: f64,
    /// Number of poles of the hybridization of this iteration.
    pub poles: usize,
    /// Whether the compression of that hybridization failed, so that the
    /// solve used the full DLR basis.
    pub compression_failed: bool,
    pub seconds: f64,
}

/// Bethe-lattice DMFT (half bandwidth `D = 2t`) with the self-consistency
/// `Delta(i nu) = t^2 G(i nu)`.
pub struct BetheDmft {
    /// Hopping amplitude.
    pub t: f64,
    /// Convergence criterion on `err`.
    pub tol: f64,
    /// Iteration limit.
    pub maxiter: usize,
    /// Mixing of the hybridization.
    pub mix: f64,
    /// Compression of the hybridization before every impurity solve of
    /// second order and above, as TRIQS/xca's `fit_hybridization`:
    /// normalized imaginary-time `L^2` tolerance and the maximum number of
    /// bracket passes. `None` keeps every DLR pole.
    pub hyb_compression: Option<(f64, usize)>,
}

impl BetheDmft {
    /// With the defaults of the reference runs: `tol = 1e-7`, at most 100
    /// iterations, mixing 0.5.
    pub fn new(t: f64) -> BetheDmft {
        BetheDmft {
            t,
            tol: 1e-7,
            maxiter: 100,
            mix: 0.5,
            hyb_compression: None,
        }
    }

    /// The hybridization of the non-interacting Bethe lattice at half
    /// filling for `n` flavours, as coefficient matrices on the DLR poles
    /// (diagonal in the flavours): in frequency
    /// `Delta(i nu) = t^2 (2 / D^2) (i nu - sqrt((i nu)^2 - D^2))`, in time
    /// `Delta(tau) = t^2 int d(w) rho(w) K(tau, w)` with the semicircular
    /// density `rho(w) = 2 sqrt(D^2 - w^2) / (pi D^2)`.
    pub fn free_bath(&self, itops: &ImTimeOps, n: usize) -> Vec<Vec<Complex>> {
        let (r, beta, d) = (itops.r, itops.beta, 2.0 * self.t);
        let pi = std::f64::consts::PI;
        // w = D cos(theta) turns the density into (2 / pi) sin^2(theta) dtheta
        let (xs, ws) = grid::gauss_legendre(200);
        let mut nodes = vec![Complex::ZERO; r * n * n];
        for (t, &tau) in itops.tau.iter().enumerate() {
            let mut integral = 0.0;
            for (j, &x) in xs.iter().enumerate() {
                let theta = 0.5 * pi * (x + 1.0);
                integral += 0.5
                    * pi
                    * ws[j]
                    * theta.sin().powi(2)
                    * grid::kernel(tau / beta, beta * d * theta.cos());
            }
            let value = Complex::new(self.t * self.t * (2.0 / pi) * integral, 0.0);
            for a in 0..n {
                nodes[(t * n + a) * n + a] = value;
            }
        }
        let mut coefs = vec![Complex::ZERO; r * n * n];
        itops.vals2coefs_columns_into(&nodes, n * n, &mut coefs);
        (0..r)
            .map(|k| coefs[k * n * n..(k + 1) * n * n].to_vec())
            .collect()
    }

    /// The bath `t^2 G` of a local Green's function on the nodes (entries
    /// `(t, mu, kap)`): `t^2` times its DLR coefficients.
    pub fn bath_from(&self, itops: &ImTimeOps, g_tau: &[Complex]) -> Vec<Vec<Complex>> {
        let (r, n2) = (itops.r, g_tau.len() / itops.r);
        let mut coefs = vec![Complex::ZERO; r * n2];
        itops.vals2coefs_columns_into(g_tau, n2, &mut coefs);
        coefs
            .chunks_exact(n2)
            .map(|c| c.iter().map(|x| *x * (self.t * self.t)).collect())
            .collect()
    }

    /// The hybridization `coeffs` (one matrix per DLR pole `poles`) as the
    /// evaluator receives it: compressed to the tolerance when
    /// `compression` is set and the compression succeeds, on the full DLR
    /// basis otherwise (TRIQS/xca's fallback when adapol raises its
    /// `ValueError`). Returns the poles, the coefficient matrices and
    /// whether the compression failed.
    fn bath_for_solver(
        &self,
        poles: &[f64],
        sample_points: Option<&[Complex]>,
        beta: f64,
        n: usize,
        compression: Option<(f64, usize)>,
        coeffs: &[Vec<Complex>],
    ) -> Result<(Vec<f64>, Vec<Vec<Complex>>, bool), String> {
        if let (Some((tol, steps)), Some(z)) = (compression, sample_points) {
            let full = SumOfPoles::new(poles.to_vec(), coeffs.to_vec(), n);
            if let Ok(compressed) = compress::compress(&full, z, beta, tol, steps) {
                return Ok((compressed.sop.poles, compressed.sop.residues, false));
            }
            return Ok((poles.to_vec(), coeffs.to_vec(), true));
        }
        Ok((poles.to_vec(), coeffs.to_vec(), false))
    }

    /// One DMFT run of the orders `1..=max_order`, starting from the
    /// hybridization `initial`; `progress` receives a report after every
    /// iteration.
    pub fn run(
        &self,
        solver: &mut Solver,
        max_order: usize,
        initial: &[Vec<Complex>],
        progress: &mut impl FnMut(DmftProgress),
    ) -> Result<DmftSolution, String> {
        let itops = solver.itops();
        let (r, n) = (itops.r, solver.fock().n);
        let dlr_poles: Vec<f64> = itops.rf.iter().map(|&w| w / itops.beta).collect();
        // TRIQS/xca compresses the hybridization only at second order and above
        let compression = self.hyb_compression.filter(|_| max_order > 1);
        let sample_points = compression
            .as_ref()
            .map(|_| compress::sample_points(&grid::dlr_if(itops.lambda, &itops.rf), itops.beta));
        let mut coeffs: Vec<Vec<Complex>> = initial.to_vec();
        solver.max_order = max_order;
        let mut history = Vec::new();
        let mut previous: Option<Vec<Complex>> = None;
        let mut state: Option<(SelfConsistent, Vec<Complex>, Vec<Vec<Complex>>)> = None;
        let (mut err, mut converged) = (f64::INFINITY, false);
        for iteration in 1..=self.maxiter {
            let start = Instant::now();
            let (bath_poles, bath, compression_failed) = self.bath_for_solver(
                &dlr_poles,
                sample_points.as_deref(),
                itops.beta,
                n,
                compression,
                &coeffs,
            )?;
            solver.set_hybridization(&bath_poles, &bath)?;
            let sc = solver.solve()?;
            let g_tau = solver.green_function(&sc)?;
            let new_coeffs = self.bath_from(itops, &g_tau);
            if let Some(old) = &previous {
                let (mut difference, mut scale) = (0.0f64, 0.0f64);
                for (a, b) in g_tau.iter().zip(old) {
                    difference = difference.max((*a - *b).abs());
                    scale = scale.max(a.abs());
                }
                err = difference / scale;
            }
            history.push(err);
            progress(DmftProgress {
                iteration,
                err,
                ppgf_iterations: sc.iterations,
                eta: sc.eta,
                poles: bath_poles.len(),
                compression_failed,
                seconds: start.elapsed().as_secs_f64(),
            });
            previous = Some(g_tau.clone());
            state = Some((sc, g_tau, new_coeffs.clone()));
            if err < self.tol {
                converged = true;
                break;
            }
            for (c, new) in coeffs.iter_mut().zip(&new_coeffs) {
                for (x, y) in c.iter_mut().zip(new) {
                    *x = *x * (1.0 - self.mix) + *y * self.mix;
                }
            }
        }
        if !converged {
            return Err(format!(
                "DMFT did not converge in {} iterations (err = {err:e})",
                self.maxiter
            ));
        }
        let Some(state) = state else {
            return Err("no DMFT iteration was run".to_string());
        };
        let (sc, g_tau, new_coeffs) = state;
        // the hybridization of the last solve, as the evaluator receives it
        let (poles, coeffs, compression_failed) = self.bath_for_solver(
            &dlr_poles,
            sample_points.as_deref(),
            itops.beta,
            n,
            compression,
            &new_coeffs,
        )?;
        // the normalized imaginary-time L^2 distance of the compressed
        // hybridization from the full one
        let compression_error = if compression.is_some() && !compression_failed {
            Some(compress::l2_difference(
                &SumOfPoles::new(poles.clone(), coeffs.clone(), n),
                &SumOfPoles::new(dlr_poles.clone(), new_coeffs.clone(), n),
                itops.beta,
            ))
        } else {
            None
        };
        let (sc, g_tau) = if self.mix == 1.0 {
            (sc, g_tau)
        } else {
            // one more impurity solve with the unmixed self-consistent bath
            solver.set_hybridization(&poles, &coeffs)?;
            let sc = solver.solve()?;
            let g_tau = solver.green_function(&sc)?;
            (sc, g_tau)
        };
        let mut delta_nodes = vec![Complex::ZERO; r * n * n];
        for (t, row) in delta_nodes.chunks_exact_mut(n * n).enumerate() {
            for (p, c) in poles.iter().zip(&coeffs) {
                let k = grid::kernel(itops.tau[t] / itops.beta, p * itops.beta);
                for (x, &y) in row.iter_mut().zip(c) {
                    *x = *x + y * k;
                }
            }
        }
        Ok(DmftSolution {
            sc,
            g_tau,
            coeffs,
            poles,
            compression_failed,
            full_coeffs: new_coeffs,
            compression_error,
            delta_nodes,
            err,
            iterations: history.len(),
            history,
        })
    }
}

/// `sum_l c_l / (i nu - om_l)` at the real frequencies `nu`: one row of
/// `n x n` entries per frequency.
pub fn pole_sum_matsubara(coeffs: &[Vec<Complex>], poles: &[f64], nu: &[f64]) -> Vec<Vec<Complex>> {
    let size = coeffs.first().map_or(0, |c| c.len());
    nu.iter()
        .map(|&v| {
            (0..size)
                .map(|q| {
                    coeffs
                        .iter()
                        .zip(poles)
                        .fold(Complex::ZERO, |s, (c, &w)| s + c[q] / Complex::new(-w, v))
                })
                .collect()
        })
        .collect()
}

// ------------------------------------------------------------------
// the DLR-native driver of `Solver::Xca` on the nQIST impurity solver
// ------------------------------------------------------------------

/// Tie the tolerance of the XCA hybridization compression to the
/// convergence criterion (TRIQS/xca `hyb_tol = 0.1 * tol`): the
/// compression error must stay well below the tolerance the
/// self-consistency is judged against, otherwise it acts as noise on
/// the iteration. Order 1 (NCA) does not compress the hybridization.
pub(crate) fn set_xca_hyb_tolerance(solver: &mut ImpuritySolver, errmax: f64) {
    if solver.solver == Family::Xca && solver.order >= 2 {
        solver.xca_hyb_tol = 0.1 * errmax;
    }
}

/// DLR-native equilibrium DMFT for `Family::Xca` (single band): the
/// loop of [`run_equilibrium_multi`] with the lattice Dyson step
/// `Delta_c = t^2 Gloc[bath_map[c]]` and the linear mixing done on the DLR
/// coefficients of the Green's functions, which need no imaginary-time
/// grid and no fit of the bath (the coefficients of
/// `G(tau) = sum_k g_k K(tau, om_k)` are those of
/// `G(i nu) = sum_k g_k / (i nu - om_k)`); the bath is compressed as in
/// [`crate::solver::ImpuritySolver::pp_step`]. The impurity is solved on
/// the DLR basis of the engine; its last solution is written back into the
/// solver (propagator, self-energy, `pp_mu`, density matrix) and the
/// channel Green's functions `Gloc`, `Delta`, `Delta_cc` are returned on
/// the solver's imaginary-time grid, as [`run_equilibrium_multi`] returns
/// them, for [`run_start_window_multi`]. The grid must resolve the basis
/// of the engine, `ntau >= beta xca_w_max`.
pub fn run_equilibrium_xca_native(
    solver: &mut ImpuritySolver,
    tvec: &[f64],
    bath_map: &[usize],
    linear_mixing: f64,
    errmax: f64,
    itermax: usize,
) -> (
    EquilibriumLog,
    Vec<ContourGreen>,
    Vec<ContourGreen>,
    Vec<ContourGreen>,
) {
    assert_eq!(
        solver.solver,
        Family::Xca,
        "run_equilibrium_xca_native: Family::Xca"
    );
    assert_eq!(
        solver.hs.norb, 1,
        "run_equilibrium_xca_native: single-band driver"
    );
    assert!(
        solver.boson.is_none(),
        "run_equilibrium_xca_native: bosonic baths go through run_equilibrium_multi"
    );
    assert!(itermax >= 1, "itermax must be >= 1");
    let nchan = 2;
    check_bath_map(solver, bath_map, nchan);
    set_xca_hyb_tolerance(solver, errmax);
    let (nt, ntau, beta, h) = (solver.nt, solver.ntau, solver.beta, solver.h);
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mk = || ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut gloc = (0..nchan).map(|_| mk()).collect::<Vec<_>>();
    let mut delta = (0..nchan).map(|_| mk()).collect::<Vec<_>>();
    let mut delta_cc = (0..nchan).map(|_| mk()).collect::<Vec<_>>();

    let mut log = EquilibriumLog::default();
    log.atomic_line = solver.solve_atomic();
    let tsq = tvec[0] * tvec[0];

    let engine = solver.xca.as_mut().expect("Family::Xca without its engine");
    let (ntau_engine, lambda) = (engine.ntau, engine.itops.lambda);
    if (ntau_engine as f64) < lambda {
        panic!(
            "run_equilibrium_xca_native: {ntau_engine} imaginary-time points do not resolve the DLR basis of Lambda = beta w_max = {lambda}: raise ntau to at least {} or lower xca_w_max",
            lambda.ceil() as usize
        );
    }
    if let Some(hint) = engine.level_hint() {
        eprintln!("xca: {hint}");
    }
    let (r, n) = (engine.itops.r, engine.model.fock.n);
    let dlr_poles: Vec<f64> = engine.itops.rf.iter().map(|&w| w / beta).collect();
    let compression = engine
        .hyb_tol
        .filter(|_| engine.order > 1)
        .map(|tol| (tol, 4));
    let sample_points = compression.as_ref().map(|_| {
        compress::sample_points(&grid::dlr_if(engine.itops.lambda, &engine.itops.rf), beta)
    });
    // the bath starts empty (like `run_equilibrium_multi`): one `n x n`
    // matrix of coefficients per DLR pole, diagonal in the channels
    let mut coeffs: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; n * n]; r];
    // mixed local Green's functions, coefficients `r x nchan`
    let mut g_coefs = vec![Complex::ZERO; r * nchan];
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let mut previous: Vec<Complex> = vec![Complex::ZERO; ntau + 1];
    let mut converged = false;
    let prog = crate::progress::Progress::new("dmft eq (DLR)", itermax);
    for iter in 1..=itermax {
        let full = SumOfPoles::new(dlr_poles.clone(), coeffs.clone(), n);
        let (bath_poles, bath) = match compression {
            Some((tol, steps)) => {
                match compress::compress(
                    &full,
                    &sample_points.as_ref().expect("sample points"),
                    beta,
                    tol,
                    steps,
                ) {
                    Ok(compressed) => (compressed.sop.poles, compressed.sop.residues),
                    Err(_) => (full.poles, full.residues),
                }
            }
            None => (full.poles, full.residues),
        };
        let mut dlr = Solver::new(
            &engine.itops,
            &engine.model.fock,
            &engine.model.h_loc,
            &bath_poles,
            &bath,
            engine.order,
        )
        .unwrap_or_else(|e| panic!("run_equilibrium_xca_native: {e}"));
        dlr.tol = engine.tol;
        dlr.maxiter = engine.maxiter;
        dlr.normalization = engine.normalization;
        let sc = dlr
            .solve()
            .unwrap_or_else(|e| panic!("run_equilibrium_xca_native: {e}"));
        let g_tau = dlr
            .green_function(&sc)
            .unwrap_or_else(|e| panic!("run_equilibrium_xca_native: {e}"));
        engine.solution = sc;
        engine.bath = (bath_poles.clone(), bath);
        log.dens_lines
            .push(dens_pp_mu_line(engine.dens(), engine.pp_mu()));
        // the channels' Green's functions `G_cc` on the nodes, then their
        // coefficients, mixed with the previous iteration
        let mut nodes = vec![Complex::ZERO; r * nchan];
        for c in 0..nchan {
            for t in 0..r {
                nodes[t * nchan + c] = g_tau[(t * n + c) * n + c];
            }
        }
        let mut new_coefs = vec![Complex::ZERO; r * nchan];
        engine
            .itops
            .vals2coefs_columns_into(&nodes, nchan, &mut new_coefs);
        for (g, &x) in g_coefs.iter_mut().zip(&new_coefs) {
            *g = Complex::new(linear_mixing, 0.0) * *g + Complex::new(1.0 - linear_mixing, 0.0) * x;
        }
        // on the grid: Gloc, and the convergence of channel 0
        let mut row = vec![Complex::ZERO; nchan];
        let mut err = 0.0f64;
        for (m, &tau) in taus.iter().enumerate() {
            engine
                .itops
                .coefs2eval_columns_into(&g_coefs, nchan, tau, &mut row);
            for c in 0..nchan {
                gloc[c].mat.block_mut(m)[0] = row[c];
            }
            if iter > 1 {
                err = err.max((row[0] - previous[m]).abs());
            }
            previous[m] = row[0];
        }
        // Bethe self-consistency in coefficient space: Delta_c = t^2 Gloc[bath_map[c]]
        let tsq = Complex::new(tsq, 0.0);
        for k in 0..r {
            for c in 0..nchan {
                coeffs[k][c * n + c] = tsq * g_coefs[k * nchan + bath_map[c]];
            }
        }
        for c in 0..nchan {
            for m in 0..=ntau {
                delta[c].mat.block_mut(m)[0] = tsq * gloc[bath_map[c]].mat.block(m)[0];
            }
            set_bwd_from_fwd_mat(&mut delta_cc[c], &delta[c]);
        }
        prog.step(
            iter,
            &format!(
                "err={err:.3e} nchan={nchan} (DLR, {} poles)",
                bath_poles.len()
            ),
        );
        log.iter_lines.push(iter_line(iter, err));
        // the first iteration has nothing to compare with
        if iter > 1 && err < errmax {
            converged = true;
            break;
        }
    }
    let engine = solver.xca.as_mut().expect("Family::Xca without its engine");
    engine.write_back(&mut solver.pp_g, &mut solver.pp_sigma);
    solver.pp_mu = engine.pp_mu();
    solver.update_density_matrix(MATSUBARA);
    log.converged = converged;
    (log, gloc, delta, delta_cc)
}

#[cfg(test)]
#[path = "../../tests/units/xca/dmft_tests.rs"]
mod tests;
