// Project : nQIST
// File    : src/normalization.rs
// Purpose : the Matsubara normalization schemes of the grid solvers
//           (Solver::Ppsc and Solver::Tci): Classic, Root, the adiabatic
//           continuations OdeRoot/OdeClassic/OdeGRoot/OdeGClassic, all
//           on the solver's own Matsubara grid Dyson equation and
//           independent of the XCA DLR engine.

use crate::io::dens_pp_mu_line;
use crate::solver::ImpuritySolver;
use crate::xca::solver::Normalization;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::dyson::pseudo_dyson_mat;
use kadanoffbaym::linalg::{DenseMat, eigh};
use kadanoffbaym::types::{MATSUBARA, PseudoGreen};
use kadanoffbaym::weights::{GregoryIntegrationWeights, Integrator};

/// The density `Z = -sum_s Tr G_s(beta)` of the Matsubara propagators.
fn density(g: &[PseudoGreen], ntau: usize) -> f64 {
    let mut total = 0.0f64;
    for sector in g {
        let d = sector.size1;
        let block = sector.mat.block(ntau);
        let mut trace = 0.0f64;
        for i in 0..d {
            trace += block[i * d + i].re;
        }
        total -= trace;
    }
    total
}

/// The trace `Tr[(A * B)(beta)]` of the Matsubara convolution
/// `(A * B)(tau) = int_0^tau A(tau - s) B(s) ds`, by Gregory quadrature
/// on the grid.
fn trace_convolution_beta(solver: &ImpuritySolver, a: &[PseudoGreen], b: &[PseudoGreen]) -> f64 {
    let ntau = solver.ntau;
    let dtau = solver.beta / ntau as f64;
    let giw = GregoryIntegrationWeights::new(8);
    let mut total = 0.0f64;
    for s in 0..solver.hs.ns() {
        let d = a[s].size1;
        let mut sector = 0.0f64;
        for q in 0..=ntau {
            let weight = giw.at(ntau, q) * dtau;
            let left = a[s].mat.block(ntau - q);
            let right = b[s].mat.block(q);
            let mut trace = Complex::ZERO;
            for i in 0..d {
                for j in 0..d {
                    trace += left[i * d + j] * right[j * d + i];
                }
            }
            sector += weight * trace.re;
        }
        total += sector;
    }
    total
}

/// The self-energy `sigma` scaled by `alpha`.
fn scale_sigma(solver: &ImpuritySolver, sigma: &[PseudoGreen], alpha: f64) -> Vec<PseudoGreen> {
    let factor = Complex::new(alpha, 0.0);
    sigma
        .iter()
        .map(|sector| {
            let mut scaled = sector.clone();
            for m in 0..=solver.ntau {
                for value in scaled.mat.block_mut(m) {
                    *value *= factor;
                }
            }
            scaled
        })
        .collect()
}

/// The Matsubara Dyson equation at `eta` for the fixed self-energy
/// `sigma`, with the same Hermitian part as the native solver.
fn dyson_at(
    solver: &ImpuritySolver,
    sigma: &[PseudoGreen],
    eta: f64,
) -> Vec<PseudoGreen> {
    let integ = Integrator::new(solver.kt as i64);
    (0..solver.hs.ns())
        .map(|s| {
            let mut g = solver.pp_g[s].clone();
            let mut sig = sigma[s].clone();
            ImpuritySolver::force_matsubara_hermitian(&mut sig, solver.ntau);
            let d = solver.hs.sectors[s].dim;
            let h0 = DenseMat::from_slice(d, d, solver.h_func[s].block(MATSUBARA));
            pseudo_dyson_mat(&mut g, eta, &h0, &sig, &integ, solver.beta);
            ImpuritySolver::force_matsubara_hermitian(&mut g, solver.ntau);
            g
        })
        .collect()
}

/// The absolute pseudo-particle chemical potential of the atomic
/// propagator, `eta0` of `solve_atomic`.
fn atomic_pp_mu(solver: &ImpuritySolver) -> f64 {
    let mut emin = f64::INFINITY;
    let mut evals: Vec<Vec<f64>> = Vec::with_capacity(solver.hs.ns());
    for s in 0..solver.hs.ns() {
        let d = solver.hs.sectors[s].dim;
        let h0 = DenseMat::from_slice(d, d, solver.h_func[s].block(MATSUBARA));
        let (w, _) = eigh(&h0);
        emin = emin.min(w[0]);
        evals.push(w);
    }
    let mut pp_dens = 0.0f64;
    for w in &evals {
        for &e in w {
            pp_dens += (-solver.beta * (e - emin)).exp();
        }
    }
    emin - pp_dens.ln() / solver.beta
}

/// The root of `-Tr G_eta(beta) = 1` at fixed self-energy by Newton's
/// method, with the derivative `Tr[(G * G)(beta)]` of the Matsubara
/// Dyson solution, and a bisection fallback.
fn root_eta(
    solver: &ImpuritySolver,
    sigma: &[PseudoGreen],
    alpha: f64,
    start: f64,
) -> Result<(f64, Vec<PseudoGreen>), String> {
    let scaled = scale_sigma(solver, sigma, alpha);
    let mut eta = start;
    for _ in 0..60 {
        if !eta.is_finite() {
            return Err(format!("the Matsubara normalization left the finite numbers near {start:e}"));
        }
        let g = dyson_at(solver, &scaled, eta);
        let z = density(&g, solver.ntau);
        if !z.is_finite() {
            return Err(format!("-Tr G(beta) is not finite at eta = {eta:e}"));
        }
        let f = z - 1.0;
        if f.abs() <= 1e-11 {
            return Ok((eta,g));
        }
        let derivative = trace_convolution_beta(solver, &g, &g);
        if !derivative.is_finite() || derivative == 0.0 {
            return Err(format!(
                "the derivative of -Tr G(beta) vanished at eta = {eta:e}"
            ));
        }
        let step = (f / derivative).clamp(-2.0, 2.0);
        eta -= step;
    }
    // Bisection with a bracket around the Newton start.
    let g0 = dyson_at(solver, &scaled, start);
    let f0 = density(&g0, solver.ntau) - 1.0;
    if f0.abs() <= 1e-11 {
        return Ok((start, g0));
    }
    let (mut lo, mut hi) = (start, start);
    let (mut flo, mut fhi) = (f0, f0);
    let mut width = 0.1f64;
    for _ in 0..60 {
        if f0 > 0.0 {
            lo = start - width;
            let gl = dyson_at(solver, &scaled, lo);
            flo = density(&gl, solver.ntau) - 1.0;
            if flo <= 0.0 {
                break;
            }
        } else {
            hi = start + width;
            let gh = dyson_at(solver, &scaled, hi);
            fhi = density(&gh, solver.ntau) - 1.0;
            if fhi >= 0.0 {
                break;
            }
        }
        width *= 2.0;
    }
    if flo * fhi > 0.0 {
        return Err(format!(
            "the Matsubara normalization found no bracket of -Tr G(beta) = 1 around eta = {start:e}"
        ));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let gm = dyson_at(solver, &scaled, mid);
        let fm = density(&gm, solver.ntau) - 1.0;
        if fm.abs() <= 1e-11 || (hi - lo).abs() <= 1e-11 {
            return Ok((mid, gm));
        }
        if fm > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Err(format!(
        "the Matsubara normalization did not converge near eta = {start:e}"
    ))
}

/// The adiabatic continuation of the root of `-Tr G(beta) = 1` along
/// `alpha sigma`, from `alpha = 0` (the atomic propagator) to `alpha = 1`.
fn continuation_eta(
    solver: &ImpuritySolver,
    sigma: &[PseudoGreen],
) -> Result<f64, String> {
    let mut eta = atomic_pp_mu(solver);
    let steps = 8usize;
    for k in 1..=steps {
        let alpha = k as f64 / steps as f64;
        let (root, _) = root_eta(solver, sigma, alpha, eta)?;
        eta = root;
    }
    Ok(eta)
}

/// The classical rescaling of `g` to `-Tr G(beta) = 1` at `eta`.
fn classic_scale(
    solver: &ImpuritySolver,
    g: &mut [PseudoGreen],
    eta: &mut f64,
) -> Result<f64, String> {
    let z = density(g, solver.ntau);
    let abs_z = z.abs();
    if !abs_z.is_finite() || abs_z == 0.0 {
        return Err(format!(
            "-Tr G(beta) = ({}, {}): not a finite non-zero partition function",
            z, 0.0
        ));
    }
    let dlam = -abs_z.ln() / solver.beta;
    let dtau = solver.beta / solver.ntau as f64;
    for sector in g.iter_mut() {
        for m in 0..=solver.ntau {
            let scale = Complex::new((dlam * dtau * m as f64).exp(), 0.0);
            for value in sector.mat.block_mut(m) {
                *value *= scale;
            }
        }
    }
    *eta += dlam;
    Ok(z)
}

/// Normalize the Matsubara step of a grid solver
/// (`Solver::Ppsc`/`Solver::Tci`) according to
/// [`ImpuritySolver::normalization`].
pub(crate) fn normalize_matsubara(solver: &mut ImpuritySolver) -> String {
    let sigma = solver.pp_sigma.clone();
    match solver.normalization {
        Normalization::Classic => unreachable!("the classic scheme stays in ImpuritySolver::normalize_ppgf"),
        Normalization::Root => {
            let (eta, g) = root_eta(solver, &sigma, 1.0, solver.pp_mu)
                .unwrap_or_else(|e| panic!("Solver::Ppsc/Tci ({:?}): {e}", solver.normalization));
            let z = density(&g, solver.ntau);
            solver.pp_g = g;
            solver.pp_mu = eta;
            dens_pp_mu_line(z, eta)
        }
        Normalization::OdeRoot
        | Normalization::OdeClassic
        | Normalization::OdeGRoot
        | Normalization::OdeGClassic => {
            let eta_cont = continuation_eta(solver, &sigma).unwrap_or_else(|e| {
                panic!("Solver::Ppsc/Tci ({:?}): {e}", solver.normalization)
            });
            match solver.normalization {
                Normalization::OdeRoot | Normalization::OdeGRoot => {
                    let (eta, g) = root_eta(solver, &sigma, 1.0, eta_cont)
                        .unwrap_or_else(|e| panic!("Solver::Ppsc/Tci ({:?}): {e}", solver.normalization));
                    let z = density(&g, solver.ntau);
                    solver.pp_g = g;
                    solver.pp_mu = eta;
                    dens_pp_mu_line(z, eta)
                }
                Normalization::OdeClassic | Normalization::OdeGClassic => {
                    let mut g = dyson_at(solver, &sigma, eta_cont);
                    let mut eta = eta_cont;
                    let z = classic_scale(solver, &mut g, &mut eta)
                        .unwrap_or_else(|e| panic!("Solver::Ppsc/Tci ({:?}): {e}", solver.normalization));
                    solver.pp_g = g;
                    solver.pp_mu = eta;
                    dens_pp_mu_line(z, eta)
                }
                _ => unreachable!(),
            }
        }
    }
}
