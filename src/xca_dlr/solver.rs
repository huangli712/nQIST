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

/// The 'classic' normalization (TRIQS/xca `normalize_pseudo_particle_gf`):
/// `Z = -Tr G(beta)`, `deta = log|Z| / beta`, `G(tau) <- G(tau) exp(-tau deta)`
/// and `eta <- eta + deta`. Returns `Z` before the shift, which is 1 at
/// self-consistency.
pub fn normalize(
    itops: &ImTimeOps,
    fock: &FockSpace,
    g: &mut Ppgf,
    eta: &mut f64,
) -> Result<f64, String> {
    let mut z = Complex::ZERO;
    for blk in at_beta(itops, fock, g) {
        let d = blk.len().isqrt();
        for i in 0..d {
            z = z - blk[i * d + i];
        }
    }
    if !(z.re > 0.0) || z.im.abs() > 1e-8 * z.re {
        return Err(format!(
            "-Tr G(beta) = ({}, {}): the normalization needs a positive real partition function",
            z.re, z.im
        ));
    }
    let deta = z.re.ln() / itops.beta;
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
    /// Highest order of the skeleton expansion.
    pub max_order: usize,
    /// Convergence criterion on `max |G_new - G|`.
    pub tol: f64,
    /// Iteration limit.
    pub maxiter: usize,
    /// Mixing of the pseudo-particle propagator, `G <- mix G_new + (1 - mix) G`.
    pub mix: f64,
}

impl<'a> Solver<'a> {
    /// For the Fock-basis local Hamiltonian and the hybridization
    /// `sum_l c_l K(tau, om_l)`, truncated at `max_order`.
    pub fn new(
        itops: &'a ImTimeOps,
        fock: &'a FockSpace,
        h_loc: &[f64],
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
            max_order,
            tol: 1e-9,
            maxiter: 200,
            mix: 1.0,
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
        self.ev = Evaluator::new(self.itops, self.fock, poles, coeffs)?;
        Ok(())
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
            let mut g_new = dyson(self.itops, self.fock, &self.g0, &sigma, eta)?;
            z = normalize(self.itops, self.fock, &mut g_new, &mut eta)?;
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
            return Err(format!(
                "the pseudo-particle self-consistency did not converge in {} iterations (max |G_new - G| = {diff:e})",
                self.maxiter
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

    /// The single-particle Green's function on a converged propagator,
    /// entries `(t, mu, kap)`.
    pub fn green_function(&mut self, solution: &SelfConsistent) -> Result<Vec<Complex>, String> {
        self.ev.green_function(&solution.ppgf, self.max_order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xca_dlr::grid;
    use crate::xca_dlr::testdata::{self};
    use std::path::{Path, PathBuf};

    struct Inputs {
        h_loc: Vec<f64>,
        c_mats: Vec<Vec<Complex>>,
        poles: Vec<f64>,
        coeffs: Vec<Vec<Complex>>,
    }

    /// `H_loc.txt`, `fundamental_a.txt`, `hyb_poles.txt` and
    /// `hyb_coefs.txt` of a reference case directory.
    fn load_inputs(dir: &Path) -> Inputs {
        let h_loc: Vec<f64> = testdata::read_real(dir, "H_loc.txt")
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
    /// 6.4e-8, so their bounds are looser than the dimer's; that of
    /// eg_metal/beta8 (ppgf tolerance 1e-4) at diff_G about 5e-5 and its
    /// single-particle G at order 2 by 1.6e-4. The metallic case has no
    /// exact diagonalization.
    const CASES: [(&str, &str, f64, f64, f64, &[usize], usize, f64); 5] = [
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
        ("eg_metal", "beta8", 8.0, 80.0, 1e-6, &[0, 1, 0, 1], 3, 1e-3),
    ];

    type Case<'a> = (&'a str, &'a str, f64, f64, f64, &'a [usize], usize, f64);

    /// The value of `key` in the `summary.txt` of a self-consistent
    /// reference.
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
            "n_up1" => Box::new(move |s| n2[s]),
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
    }
}
