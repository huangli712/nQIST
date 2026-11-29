// Project : nQIST
// File    : src/xca_dlr/analytic.rs
// Purpose : Closed-form evaluation of the bare skeleton diagrams (tests only)

//! Closed-form evaluation of the bare skeleton diagrams on the atomic
//! propagator: a reference for the tests of `evaluator.rs` that shares
//! with it only the definition of a backbone (`backbone.rs`).
//!
//! In the eigenbasis of `H_loc` the atomic propagator is diagonal,
//! `G0_q(tau) = -exp(-eps_q tau)`, and every kernel of a backbone is an
//! exponential: `K(t, om) = K(0, om) exp(-om t)` and, along the reflected
//! special line, `K(beta - t, om) = K(0, -om) exp(om t)`. For a fixed
//! sequence of eigenstates along the chain, the time-ordered integral of a
//! backbone is the integral of a product of exponentials over the ordered
//! vertex times, in closed form ([`simplex_exponentials`]). The chain is
//! followed here with the dense fundamental operators in the eigenbasis,
//! path by path: no DLR nodes, coefficients or convolutions.
//!
//! The time structure is the one of `evaluator.rs`: the vertices
//! `0 .. 2m-1` lie on the ring with increasing time from `0` to `beta`.
//! In a self-energy diagram vertex `0` sits at time `0` and vertex `2m-1`
//! at time `tau`; the `2m-1` edges between consecutive vertices carry the
//! propagator, and the special line joins vertex `0` to its partner,
//! vertex `vct0`. In a single-particle Green's function diagram the
//! creation operator sits at vertex `0` (time `0`) and the annihilation
//! operator at vertex `vct0` (time `tau`); the arc from `0` to `tau`
//! (`vct0` edges) and the arc from `tau` to `beta` (`2m - vct0` edges,
//! the last one up to the point `beta`) are integrated separately and
//! joined by the trace.

use std::collections::HashMap;

use kadanoffbaym::complex::Complex;

use super::backbone::Backbone;
use super::sectors::{AtomicLimit, FockSpace};
use super::topology::Topology;

/// A fermionic operator in the eigenbasis of `H_loc`: the column `j`
/// lists the images `(i, <i| O |j>)`.
type SparseOp = Vec<Vec<(usize, Complex)>>;

/// Largest number of terms of the series of [`simplex_exponentials`].
const MAX_TERMS: usize = 600;

fn is_zero(c: Complex) -> bool {
    c.re == 0.0 && c.im == 0.0
}

/// `K(0, om) = -1 / (1 + exp(-beta om))`, without overflow.
fn kernel_zero(beta: f64, om: f64) -> f64 {
    let x = beta * om;
    if x >= 0.0 {
        -1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        -e / (1.0 + e)
    }
}

/// The integral of a product of exponentials over the ordered vertex
/// times. With `E = gamma.len()` edges between `E + 1` vertices at the
/// times `0 = t_0 <= t_1 <= .. <= t_E = tau` and `d_e = t_{e+1} - t_e`,
/// the result is
/// `I(tau) = int_{d_e >= 0, sum d_e = tau} prod_e exp(gamma_e d_e)`,
/// where `d_1 .. d_{E-1}` are integrated and `d_0 = tau - sum_{e >= 1} d_e`,
/// as in the iterated convolutions of the evaluator. It is returned for
/// every `tau` of `points` (`0 <= tau <= beta`).
///
/// With `g0 = min(gamma)` the integral equals
/// `exp(g0 tau) tau^(E-1) sum_N h_N(delta tau) / (E - 1 + N)!`, where
/// `h_N` is the complete homogeneous symmetric polynomial of the
/// differences `delta_e = gamma_e - g0`: a series of positive terms, so
/// that it stays accurate for equal and nearly equal exponents.
fn simplex_exponentials(gamma: &[f64], points: &[f64]) -> Result<Vec<f64>, String> {
    let edges = gamma.len();
    if edges == 1 {
        return Ok(points.iter().map(|&t| (gamma[0] * t).exp()).collect());
    }
    let k = edges - 1;
    let tau_max = points.iter().cloned().fold(0.0, f64::max);
    if tau_max <= 0.0 {
        return Ok(vec![0.0; points.len()]);
    }
    let g0 = gamma.iter().cloned().fold(f64::INFINITY, f64::min);
    let delta: Vec<f64> = gamma.iter().map(|&g| g - g0).collect();
    let scale = delta.iter().map(|&d| d * tau_max).fold(0.0, f64::max);
    // The weights `w_N = h_N(y) scale^N / (k + N)!` of the series; in
    // `tau` they scale with `(tau / tau_max)^N`, `h_N` being homogeneous
    // of degree `N`.
    let mut h = vec![0.0; MAX_TERMS + 1];
    let mut f = vec![0.0; MAX_TERMS + 1];
    let mut w = vec![0.0; MAX_TERMS + 1];
    let mut k_fact = 1.0;
    for i in 2..=k {
        k_fact *= i as f64;
    }
    h[0] = 1.0;
    f[0] = 1.0 / k_fact;
    w[0] = f[0];
    let mut terms = 1;
    if scale > 0.0 {
        // `y_e = delta_e tau_max / scale` and its running powers
        let y: Vec<f64> = delta.iter().map(|&d| d * tau_max / scale).collect();
        let mut running = y.clone();
        let mut power = vec![0.0; MAX_TERMS + 1];
        let mut sum = w[0];
        let mut quiet = 0;
        for n in 1..=MAX_TERMS {
            let mut p = 0.0;
            for (r, &yv) in running.iter_mut().zip(&y) {
                p += *r;
                *r *= yv;
            }
            power[n] = p;
            // Newton's identity `N h_N = sum_{i = 1}^N p_i h_{N - i}`
            let mut s = 0.0;
            for i in 1..=n {
                s += power[i] * h[n - i];
            }
            h[n] = s / n as f64;
            f[n] = f[n - 1] * scale / (k + n) as f64;
            w[n] = h[n] * f[n];
            sum += w[n];
            quiet = if w[n] <= 1e-18 * sum { quiet + 1 } else { 0 };
            if quiet >= 5 {
                terms = n + 1;
                break;
            }
        }
        if quiet < 5 {
            return Err(format!(
                "the series of the simplex integral did not converge in {MAX_TERMS} terms (largest exponent difference {scale:.3e})"
            ));
        }
    }
    Ok(points
        .iter()
        .map(|&t| {
            let rho = t / tau_max;
            let mut s = 0.0;
            for idx in (0..terms).rev() {
                s = s * rho + w[idx];
            }
            (g0 * t).exp() * t.powi(k as i32) * s
        })
        .collect())
}

/// The bare objects in the eigenbasis of `H_loc`.
pub struct EigenBasis {
    /// Number of flavours.
    pub n: usize,
    /// Fock-space dimension.
    pub dim: usize,
    /// Inverse temperature.
    pub beta: f64,
    /// `eps[q] = E_q - E0 - eta0` of the eigenstate `q`.
    pub eps: Vec<f64>,
    /// `u[s * dim + q]`: the eigenvector of the eigenstate `q` in the
    /// Fock basis.
    u: Vec<Complex>,
    /// Annihilation operators `c_a`.
    pub c: Vec<SparseOp>,
    /// Creation operators `c^dag_a`.
    pub cdag: Vec<SparseOp>,
    /// Physical poles of the hybridization.
    pub poles: Vec<f64>,
    /// Coefficient matrices of the hybridization (`n x n`, row-major).
    pub coeffs: Vec<Vec<Complex>>,
}

impl EigenBasis {
    /// From the Fock space, the atomic limit
    /// ([`super::sectors::atomic_ppgf`]) and the pole form of the
    /// hybridization.
    pub fn new(
        fock: &FockSpace,
        atom: &AtomicLimit,
        poles: &[f64],
        coeffs: &[Vec<Complex>],
        beta: f64,
    ) -> EigenBasis {
        let (n, dim) = (fock.n, fock.dim);
        let mut u = vec![Complex::ZERO; dim * dim];
        let mut eps = vec![0.0; dim];
        for (b, states) in fock.blocks.iter().enumerate() {
            let (e, ub) = &atom.spectra[b];
            let d = states.len();
            for (sl, &s) in states.iter().enumerate() {
                for (k, &q) in states.iter().enumerate() {
                    u[s * dim + q] = ub[sl * d + k];
                }
            }
            for (k, &q) in states.iter().enumerate() {
                eps[q] = e[k] - atom.e0 - atom.eta0;
            }
        }
        let c = (0..n)
            .map(|a| sparse_image(&fock.c[a].assembled(fock), &u, dim))
            .collect();
        let cdag = (0..n)
            .map(|a| sparse_image(&fock.cdag[a].assembled(fock), &u, dim))
            .collect();
        EigenBasis {
            n,
            dim,
            beta,
            eps,
            u,
            c,
            cdag,
            poles: poles.to_vec(),
            coeffs: coeffs.to_vec(),
        }
    }

    /// The images of the state `j` under the annihilation (`false`) or
    /// creation (`true`) operator of flavour `a`.
    fn image(&self, op: (usize, bool), j: usize) -> &[(usize, Complex)] {
        if op.1 {
            &self.cdag[op.0][j]
        } else {
            &self.c[op.0][j]
        }
    }
}

/// `u^+ op u` as a column list, with the unitary `u`.
fn sparse_image(op: &[Complex], u: &[Complex], dim: usize) -> SparseOp {
    let mut tmp = vec![Complex::ZERO; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let v = op[i * dim + j];
            if is_zero(v) {
                continue;
            }
            for q in 0..dim {
                tmp[i * dim + q] += v * u[j * dim + q];
            }
        }
    }
    let mut cols: SparseOp = vec![Vec::new(); dim];
    for q in 0..dim {
        for qp in 0..dim {
            let mut s = Complex::ZERO;
            for i in 0..dim {
                s += u[i * dim + qp].conj() * tmp[i * dim + q];
            }
            if !is_zero(s) {
                cols[q].push((qp, s));
            }
        }
    }
    cols
}

/// One alternative of an expansion site, a summed index of a barred
/// operator or of the special line: it puts the operators `ops`
/// (`(vertex, flavour, creation)`), adds the exponents `expo`
/// (`(edge, exponent)`) and contributes the constant `cst`.
struct Alt {
    cst: Complex,
    ops: Vec<(usize, usize, bool)>,
    expo: Vec<(usize, f64)>,
}

/// Evaluates the bare diagrams of one topology on the nodes `tau` with
/// the objects of `basis`.
pub struct Analytic<'a> {
    basis: &'a EigenBasis,
    tau: Vec<f64>,
    /// Simplex integrals by (reflected, exponents).
    cache: HashMap<(bool, Vec<u64>), Vec<f64>>,
}

impl<'a> Analytic<'a> {
    pub fn new(basis: &'a EigenBasis, tau: &[f64]) -> Analytic<'a> {
        Analytic {
            basis,
            tau: tau.to_vec(),
            cache: HashMap::new(),
        }
    }

    /// The simplex integral of the edges with the exponents `gamma`, at
    /// the nodes (reflected: at `beta - tau`).
    fn integral(&mut self, gamma: &[f64], reflected: bool) -> Result<Vec<f64>, String> {
        let key: Vec<u64> = gamma.iter().map(|&g| g.to_bits()).collect();
        if let Some(v) = self.cache.get(&(reflected, key.clone())) {
            return Ok(v.clone());
        }
        let points: Vec<f64> = if reflected {
            self.tau.iter().map(|&t| self.basis.beta - t).collect()
        } else {
            self.tau.clone()
        };
        let values = simplex_exponentials(gamma, &points)?;
        self.cache.insert((reflected, key), values.clone());
        Ok(values)
    }

    /// The raw self-energy of one topology on the nodes, without the
    /// pairing sign: per node the `dim x dim` matrix in the Fock basis,
    /// the dense form of what `Evaluator::self_energy_topology` returns.
    pub fn self_energy_topology(&mut self, topo: &Topology) -> Result<Vec<Vec<Complex>>, String> {
        let basis = self.basis;
        let (n, dim, beta) = (basis.n, basis.dim, basis.beta);
        let m = topo.pairs.len();
        let nv = 2 * m;
        let ne = nv - 1;
        let vct0 = topo.pairs[0].1;
        let poles = basis.poles.clone();
        let mut bb = Backbone::new(topo, false)?;
        let mut out = vec![vec![Complex::ZERO; dim * dim]; self.tau.len()];
        for f_ix in 0..bb.n_backbones(n, poles.len()) {
            bb.set_flat_index(f_ix, n, &poles);
            // the order sign, the direction of the special line, the sign
            // of the backward lines and the `2m - 1` propagators
            let mut cst = Complex::ONE;
            for s in [
                if m % 2 == 0 { -1.0 } else { 1.0 },
                if bb.fb[0] == 0 { -1.0 } else { 1.0 },
                bb.prefactor_sign as f64,
                if ne % 2 == 0 { 1.0 } else { -1.0 },
            ] {
                cst = cst * s;
            }
            let mut expo = vec![0.0; ne];
            for x in 0..m - 1 {
                let e = bb.prefactor_kexp[x];
                if e != 0 {
                    let w = bb.prefactor_ksign[x] as f64 * poles[bb.pole_inds[x]];
                    cst = cst * kernel_zero(beta, w).powi(-(e as i32));
                }
            }
            // vertex kernels `K(t_v, +-om)` at the time `t_v` of the vertex
            for v in 0..nv {
                if bb.ksign[v] != 0 {
                    let w = bb.ksign[v] as f64 * poles[bb.pole_inds[bb.hyb_ind[v]]];
                    cst = cst * kernel_zero(beta, w);
                    for ed in 0..v {
                        expo[ed] -= w;
                    }
                }
            }
            // edge kernels `K(d_e, +-om)`
            for ed in 0..ne {
                for x in 0..m - 1 {
                    let s = bb.edges[ed * (m - 1) + x];
                    if s != 0 {
                        let w = s as f64 * poles[bb.pole_inds[x]];
                        cst = cst * kernel_zero(beta, w);
                        expo[ed] -= w;
                    }
                }
            }
            // expansion sites: the special line, then the barred operator
            // of every interior line
            let mut sites: Vec<Vec<Alt>> = Vec::new();
            let forward = bb.fb[0] == 1;
            let mut alts = Vec::new();
            for l in 0..poles.len() {
                for mu in 0..n {
                    for kap in 0..n {
                        let c = if forward {
                            basis.coeffs[l][mu * n + kap]
                        } else {
                            basis.coeffs[l][kap * n + mu]
                        };
                        if is_zero(c) {
                            continue;
                        }
                        alts.push(if forward {
                            Alt {
                                cst: c * kernel_zero(beta, poles[l]),
                                ops: vec![(0, kap, false), (vct0, mu, true)],
                                expo: (0..vct0).map(|ed| (ed, -poles[l])).collect(),
                            }
                        } else {
                            // `K(beta - t, om) = K(0, -om) exp(om t)`, with the sign of the closing
                            Alt {
                                cst: -(c * kernel_zero(beta, -poles[l])),
                                ops: vec![(0, kap, true), (vct0, mu, false)],
                                expo: (0..vct0).map(|ed| (ed, poles[l])).collect(),
                            }
                        });
                    }
                }
            }
            sites.push(alts);
            sites.extend(self.interior_sites(&bb));
            let mut ops = vec![(0usize, false); nv];
            self.sigma_expand(&sites, 0, cst, &mut ops, &expo, &mut out)?;
        }
        // to the Fock basis: `U out U^+`
        let mut fock = vec![vec![Complex::ZERO; dim * dim]; self.tau.len()];
        for t in 0..self.tau.len() {
            for s in 0..dim {
                for s2 in 0..dim {
                    let mut acc = Complex::ZERO;
                    for i in 0..dim {
                        let ui = basis.u[s * dim + i];
                        if is_zero(ui) {
                            continue;
                        }
                        for j in 0..dim {
                            acc += ui * out[t][i * dim + j] * basis.u[s2 * dim + j].conj();
                        }
                    }
                    fock[t][s * dim + s2] = acc;
                }
            }
        }
        Ok(fock)
    }

    /// The expansion sites of the interior lines of the backbone: the
    /// barred operator at the upper vertex of every line,
    /// `F^dag_bar[lam, l] = sum_nu c_l[nu, lam] c^dag_nu` of a forward
    /// line and `F_bar[lam, l] = -sum_k c_l[lam, k] c_k` of a backward
    /// one.
    fn interior_sites(&self, bb: &Backbone) -> Vec<Vec<Alt>> {
        let (m, n) = (bb.m, self.basis.n);
        (1..m)
            .map(|i| {
                let (lo, hi) = bb.topology[i];
                let lam = bb.orb[lo]
                    .expect("the lower vertex of an interior line carries a flavour index");
                let l = bb.pole_inds[i - 1];
                let forward = bb.fb[i] == 1;
                (0..n)
                    .filter_map(|k| {
                        let c = if forward {
                            self.basis.coeffs[l][k * n + lam]
                        } else {
                            -self.basis.coeffs[l][lam * n + k]
                        };
                        if is_zero(c) {
                            return None;
                        }
                        Some(Alt {
                            cst: c,
                            ops: vec![(lo, lam, !forward), (hi, k, forward)],
                            expo: Vec::new(),
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// The Cartesian product of the alternatives of the sites.
    fn sigma_expand(
        &mut self,
        sites: &[Vec<Alt>],
        idx: usize,
        cst: Complex,
        ops: &mut [(usize, bool)],
        expo: &[f64],
        out: &mut [Vec<Complex>],
    ) -> Result<(), String> {
        if idx == sites.len() {
            return self.sigma_chain(ops, expo, cst, out);
        }
        for alt in &sites[idx] {
            let mut expo = expo.to_vec();
            for &(v, a, dag) in &alt.ops {
                ops[v] = (a, dag);
            }
            for &(ed, w) in &alt.expo {
                expo[ed] += w;
            }
            self.sigma_expand(sites, idx + 1, cst * alt.cst, ops, &expo, out)?;
        }
        Ok(())
    }

    /// Follows the chain of one branch from the state `j` before the
    /// operator of vertex `0` to the state `i` after the operator of
    /// vertex `2m - 1`.
    fn sigma_chain(
        &mut self,
        ops: &[(usize, bool)],
        expo: &[f64],
        cst: Complex,
        out: &mut [Vec<Complex>],
    ) -> Result<(), String> {
        let basis = self.basis;
        let mut gamma = vec![0.0; expo.len()];
        for j in 0..basis.dim {
            for &(q0, v0) in basis.image(ops[0], j) {
                gamma[0] = expo[0] - basis.eps[q0];
                self.sigma_rec(ops, expo, 1, q0, j, cst * v0, &mut gamma, out)?;
            }
        }
        Ok(())
    }

    /// Applies the operator of vertex `e` to the state `qprev` of the
    /// edge `e - 1`.
    fn sigma_rec(
        &mut self,
        ops: &[(usize, bool)],
        expo: &[f64],
        e: usize,
        qprev: usize,
        j: usize,
        acc: Complex,
        gamma: &mut [f64],
        out: &mut [Vec<Complex>],
    ) -> Result<(), String> {
        let basis = self.basis;
        if e == expo.len() {
            // the last vertex closes the chain at time `tau`
            let values = self.integral(gamma, false)?;
            for &(i, v) in basis.image(ops[e], qprev) {
                let a = acc * v;
                for (row, &x) in out.iter_mut().zip(&values) {
                    row[i * basis.dim + j] += a * x;
                }
            }
            return Ok(());
        }
        for &(qe, ve) in basis.image(ops[e], qprev) {
            gamma[e] = expo[e] - basis.eps[qe];
            self.sigma_rec(ops, expo, e + 1, qe, j, acc * ve, gamma, out)?;
        }
        Ok(())
    }

    /// The raw single-particle Green's function of one topology on the
    /// nodes, without the pairing sign: per node the `n x n` matrix
    /// `(mu, kap)`, like `Evaluator::green_function_topology`.
    pub fn green_function_topology(
        &mut self,
        topo: &Topology,
    ) -> Result<Vec<Vec<Complex>>, String> {
        let basis = self.basis;
        let (n, beta) = (basis.n, basis.beta);
        let m = topo.pairs.len();
        let nv = 2 * m;
        let vct0 = topo.pairs[0].1;
        let poles = basis.poles.clone();
        let mut bb = Backbone::new(topo, true)?;
        let mut out = vec![vec![Complex::ZERO; n * n]; self.tau.len()];
        for f_ix in 0..bb.n_backbones(n, poles.len()) {
            bb.set_flat_index(f_ix, n, &poles);
            // the sign of the backward lines
            let mut cst = Complex::ONE * bb.prefactor_sign as f64;
            // exponents of the edges of the arc `[0, tau]`, then of the
            // arc `[tau, beta]`: the edges `vct0 .. 2m - 2` and the top
            // edge up to the point `beta`
            let mut expo_r = vec![0.0; vct0];
            let mut expo_l = vec![0.0; nv - vct0];
            for x in 0..m - 1 {
                let e = bb.prefactor_kexp[x];
                if e != 0 {
                    let w = bb.prefactor_ksign[x] as f64 * poles[bb.pole_inds[x]];
                    cst = cst * kernel_zero(beta, w).powi(-(e as i32));
                }
            }
            for v in 1..nv {
                if bb.ksign[v] != 0 {
                    let w = bb.ksign[v] as f64 * poles[bb.pole_inds[bb.hyb_ind[v]]];
                    if v < vct0 {
                        // `K(t_v, +-om)` at the time `t_v` counted from `0`
                        cst = cst * kernel_zero(beta, w);
                        for ed in 0..v {
                            expo_r[ed] -= w;
                        }
                    } else {
                        // `K(s_v, -+om)` at the duration `s_v` from `beta`
                        // down to the vertex
                        cst = cst * kernel_zero(beta, -w);
                        for ed in v..nv - 1 {
                            expo_l[ed - vct0] += w;
                        }
                        expo_l[nv - 1 - vct0] += w;
                    }
                }
            }
            for ed in 1..nv - 1 {
                for x in 0..m - 1 {
                    let s = bb.edges[ed * (m - 1) + x];
                    if s != 0 {
                        let w = s as f64 * poles[bb.pole_inds[x]];
                        cst = cst * kernel_zero(beta, w);
                        if ed < vct0 {
                            expo_r[ed] -= w;
                        } else {
                            expo_l[ed - vct0] -= w;
                        }
                    }
                }
            }
            let sites = self.interior_sites(&bb);
            let mut ops = vec![(0usize, false); nv];
            self.green_expand(&sites, 0, cst, &mut ops, &expo_r, &expo_l, &mut out)?;
        }
        Ok(out)
    }

    /// The Cartesian product of the alternatives of the sites.
    fn green_expand(
        &mut self,
        sites: &[Vec<Alt>],
        idx: usize,
        cst: Complex,
        ops: &mut [(usize, bool)],
        expo_r: &[f64],
        expo_l: &[f64],
        out: &mut [Vec<Complex>],
    ) -> Result<(), String> {
        if idx == sites.len() {
            return self.green_chain(ops, expo_r, expo_l, cst, out);
        }
        for alt in &sites[idx] {
            for &(v, a, dag) in &alt.ops {
                ops[v] = (a, dag);
            }
            self.green_expand(sites, idx + 1, cst * alt.cst, ops, expo_r, expo_l, out)?;
        }
        Ok(())
    }

    /// The two arcs of one branch, joined by the trace
    /// `Tr[c^dag_kap left c_mu right]`.
    fn green_chain(
        &mut self,
        ops: &[(usize, bool)],
        expo_r: &[f64],
        expo_l: &[f64],
        cst: Complex,
        out: &mut [Vec<Complex>],
    ) -> Result<(), String> {
        let basis = self.basis;
        let (dim, n, nv) = (basis.dim, basis.n, ops.len());
        let vct0 = expo_r.len();
        let nt = self.tau.len();
        let mut right = vec![vec![Complex::ZERO; dim * dim]; nt];
        let mut left = vec![vec![Complex::ZERO; dim * dim]; nt];
        let right_vertices: Vec<usize> = (1..vct0).collect();
        let left_vertices: Vec<usize> = (vct0 + 1..nv).collect();
        for j in 0..dim {
            self.arc(&mut right, ops, &right_vertices, expo_r, j, false)?;
            self.arc(&mut left, ops, &left_vertices, expo_l, j, true)?;
        }
        let mut tmp = vec![Complex::ZERO; dim * dim];
        let mut x = vec![Complex::ZERO; dim * dim];
        for (t, o) in out.iter_mut().enumerate() {
            let (r, l) = (&right[t], &left[t]);
            for mu in 0..n {
                // tmp = c_mu right
                tmp.iter_mut().for_each(|v| *v = Complex::ZERO);
                for c in 0..dim {
                    for &(a, val) in &basis.c[mu][c] {
                        for b in 0..dim {
                            tmp[a * dim + b] += val * r[c * dim + b];
                        }
                    }
                }
                // x = left tmp
                for i in 0..dim {
                    for b in 0..dim {
                        let mut s = Complex::ZERO;
                        for c in 0..dim {
                            s += l[i * dim + c] * tmp[c * dim + b];
                        }
                        x[i * dim + b] = s;
                    }
                }
                for kap in 0..n {
                    let mut s = Complex::ZERO;
                    for qtop in 0..dim {
                        for &(q0, val) in &basis.cdag[kap][qtop] {
                            s += val * x[qtop * dim + q0];
                        }
                    }
                    o[mu * n + kap] += cst * s;
                }
            }
        }
        Ok(())
    }

    /// One arc of a Green's function diagram from the state `j` on its
    /// first edge: applies the operators of `vertices` in order and
    /// integrates over the arc (reflected: at `beta - tau`); the rows of
    /// the result are the state on the last edge.
    fn arc(
        &mut self,
        arc: &mut [Vec<Complex>],
        ops: &[(usize, bool)],
        vertices: &[usize],
        expo: &[f64],
        j: usize,
        reflected: bool,
    ) -> Result<(), String> {
        let mut gamma = vec![0.0; expo.len()];
        gamma[0] = expo[0] - self.basis.eps[j];
        self.arc_rec(
            arc,
            ops,
            vertices,
            expo,
            0,
            j,
            j,
            Complex::ONE,
            &mut gamma,
            reflected,
        )
    }

    /// Applies the operator of `vertices[idx]` to the state `qprev` of
    /// the edge `idx`.
    #[allow(clippy::too_many_arguments)]
    fn arc_rec(
        &mut self,
        arc: &mut [Vec<Complex>],
        ops: &[(usize, bool)],
        vertices: &[usize],
        expo: &[f64],
        idx: usize,
        qprev: usize,
        j: usize,
        acc: Complex,
        gamma: &mut [f64],
        reflected: bool,
    ) -> Result<(), String> {
        let basis = self.basis;
        if idx == vertices.len() {
            let values = self.integral(gamma, reflected)?;
            for (row, &x) in arc.iter_mut().zip(&values) {
                row[qprev * basis.dim + j] += acc * x;
            }
            return Ok(());
        }
        for &(qe, ve) in basis.image(ops[vertices[idx]], qprev) {
            gamma[idx + 1] = expo[idx + 1] - basis.eps[qe];
            self.arc_rec(
                arc,
                ops,
                vertices,
                expo,
                idx + 1,
                qe,
                j,
                acc * ve,
                gamma,
                reflected,
            )?;
        }
        Ok(())
    }
}

mod tests {
    use super::*;
    use crate::xca_dlr::evaluator::Evaluator;
    use crate::xca_dlr::hyb::{COUPLING_TOL, flavour_classes};
    use crate::xca_dlr::imtime::ImTimeOps;
    use crate::xca_dlr::sectors::atomic_ppgf;
    use crate::xca_dlr::testdata;
    use crate::xca_dlr::topology::connected_topologies;

    struct Setup {
        fock: FockSpace,
        h_loc: Vec<Complex>,
        poles: Vec<f64>,
        coeffs: Vec<Vec<Complex>>,
        itops: ImTimeOps,
    }

    /// The degenerate model of the analytic test of TRIQS/xca
    /// (`analytic_diagrams.py`): `H_loc = 0` and the diagonal
    /// hybridization `-1/2` for every flavour (TRIQS fills only the
    /// diagonal when a scalar expression is assigned to a matrix-valued
    /// Green's function), one pole at zero energy with the identity
    /// coefficient matrix, for `n` Jordan-Wigner fermions.
    fn degenerate(n: usize, beta: f64, lambda: f64, eps: f64) -> Setup {
        let dim = 1usize << n;
        let mut c_mats = vec![vec![Complex::ZERO; dim * dim]; n];
        for (a, c) in c_mats.iter_mut().enumerate() {
            for s in 0..dim {
                if s >> a & 1 == 1 {
                    let sign = if (s & ((1 << a) - 1)).count_ones() % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    c[(s - (1 << a)) * dim + s] = Complex::new(sign, 0.0);
                }
            }
        }
        let h_loc = vec![Complex::ZERO; dim * dim];
        let coeffs = vec![
            (0..n * n)
                .map(|ij| {
                    if ij / n == ij % n {
                        Complex::ONE
                    } else {
                        Complex::ZERO
                    }
                })
                .collect(),
        ];
        let classes = flavour_classes(n, &coeffs, COUPLING_TOL);
        let fock = FockSpace::new(&h_loc, &c_mats, &classes).unwrap();
        Setup {
            fock,
            h_loc,
            poles: vec![0.0],
            coeffs,
            itops: ImTimeOps::new(beta, lambda, eps),
        }
    }

    /// The increment of order `order` of the self-energy of the degenerate
    /// model, the common diagonal entry: the closed form of TRIQS/xca.
    fn triqs_sigma(n: usize, dim: usize, beta: f64, order: usize, tau: f64) -> f64 {
        let alpha = (dim as f64).ln() / beta;
        let g0 = -(-alpha * tau).exp();
        let nf = n as f64;
        match order {
            1 => -1.0 * -0.5 * g0 * nf,
            2 => (-0.5f64).powi(2) * (tau * tau / 2.0) * g0 * nf * (nf - 1.0),
            3 => {
                let k = nf * (4.0 * nf * nf - 9.0 * nf + 4.0);
                (-0.5f64).powi(3) * tau.powi(4) / 24.0 * g0 * (-k)
            }
            _ => unreachable!(),
        }
    }

    /// The increment of order `order` of the single-particle Green's
    /// function of the degenerate model, the common diagonal entry: the
    /// closed form of TRIQS/xca.
    fn triqs_g(n: usize, beta: f64, order: usize, tau: f64) -> f64 {
        let nf = n as f64;
        match order {
            1 => -0.5,
            2 => -0.5 * (beta - tau) * tau * (nf - 1.0) / 2.0,
            3 => {
                let c1 = 0.5 * ((nf - 2.0) * nf + (nf - 1.0) * (nf - 2.0));
                let c2 = 0.5 * (nf - 1.0) * (nf - 1.0);
                let t1 = (beta * beta - 2.0 * beta * tau + tau * tau) * tau * tau / 4.0 * c1;
                let t2 = (beta.powi(3) - 3.0 * beta * beta * tau + 3.0 * beta * tau * tau
                    - tau.powi(3))
                    * tau
                    / 6.0
                    * c2;
                let t3 = (beta - tau) * tau.powi(3) / 6.0 * c2;
                -(0.5f64).powi(2) * (t1 + t2 + t3)
            }
            _ => unreachable!(),
        }
    }

    fn max_abs(v: &[Complex]) -> f64 {
        v.iter().map(|c| c.abs()).fold(0.0, f64::max)
    }

    fn max_abs_diff(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    /// The increments of the orders `1..=3` of the degenerate model
    /// against the closed forms of TRIQS/xca, for the closed form of this
    /// module and for the DLR evaluator.
    #[test]
    fn degenerate_increments_match_the_closed_forms_of_triqs_xca() {
        // beta = 2 and w_max = 10, the setup of TRIQS/xca (eps = 1e-12 there)
        let (beta, lambda, eps) = (2.0, 20.0, 1e-10);
        for n in 1..=3 {
            let s = degenerate(n, beta, lambda, eps);
            let (g0, atom) = atomic_ppgf(&s.fock, &s.h_loc, &s.itops);
            let basis = EigenBasis::new(&s.fock, &atom, &s.poles, &s.coeffs, beta);
            let mut ev = Evaluator::new(&s.itops, &s.fock, &s.poles, &s.coeffs).unwrap();
            let mut an = Analytic::new(&basis, &s.itops.tau);
            let dim = 1 << n;
            let r = s.itops.r;
            for order in 1..=3 {
                let mut sigma = vec![vec![Complex::ZERO; dim * dim]; r];
                let mut g = vec![vec![Complex::ZERO; n * n]; r];
                for topo in connected_topologies(order) {
                    // the self-energy carries `- sign`, the Green's
                    // function `(-1)^order sign`
                    let sgn = -(topo.sign as f64);
                    let gsgn = if order % 2 == 0 {
                        topo.sign as f64
                    } else {
                        -(topo.sign as f64)
                    };
                    for (t, row) in an.self_energy_topology(&topo).unwrap().iter().enumerate() {
                        for (ij, &v) in row.iter().enumerate() {
                            sigma[t][ij] += sgn * v;
                        }
                    }
                    for (t, row) in an
                        .green_function_topology(&topo)
                        .unwrap()
                        .iter()
                        .enumerate()
                    {
                        for (ab, &v) in row.iter().enumerate() {
                            g[t][ab] += gsgn * v;
                        }
                    }
                }
                let sigma_dlr = ev.self_energy_order(&g0, order).unwrap();
                let sigma_dlr = sigma_dlr.assembled(&s.fock);
                let g_dlr = ev.green_function_order(&g0, order).unwrap();
                let (mut worst, mut worst_dlr) = (0.0f64, 0.0f64);
                for (t, &tau) in s.itops.tau.iter().enumerate() {
                    let ws = triqs_sigma(n, dim, beta, order, tau);
                    let wg = triqs_g(n, beta, order, tau);
                    for i in 0..dim {
                        for j in 0..dim {
                            let want = if i == j { ws } else { 0.0 };
                            worst = worst.max((sigma[t][i * dim + j] - want).abs());
                            worst_dlr = worst_dlr
                                .max((sigma_dlr[t * dim * dim + i * dim + j] - want).abs());
                        }
                    }
                    for a in 0..n {
                        for b in 0..n {
                            let want = if a == b { wg } else { 0.0 };
                            worst = worst.max((g[t][a * n + b] - want).abs());
                            worst_dlr = worst_dlr.max((g_dlr[(t * n + a) * n + b] - want).abs());
                        }
                    }
                }
                println!(
                    "[closed form] n = {n}, order {order}: closed form against the formulas of TRIQS/xca {worst:.3e}, DLR evaluator against them {worst_dlr:.3e}"
                );
                assert!(
                    worst <= 1e-14,
                    "n = {n}, order {order}: the closed form deviates from the formulas of TRIQS/xca by {worst:.3e}"
                );
                assert!(
                    worst_dlr <= 1e-9,
                    "n = {n}, order {order}: the DLR evaluator deviates from the formulas of TRIQS/xca by {worst_dlr:.3e}"
                );
            }
        }
    }

    /// The topologies of the orders `1..=max_order` of the degenerate
    /// model with `n` flavours: the closed form against the DLR evaluator,
    /// topology by topology, relative to the first-order increments.
    /// Returns the worst relative deviations of the self-energy and of the
    /// Green's function.
    fn check_degenerate(n: usize, max_order: usize) -> (f64, f64) {
        let (beta, lambda, eps) = (2.0, 20.0, 1e-10);
        let s = degenerate(n, beta, lambda, eps);
        let (g0, atom) = atomic_ppgf(&s.fock, &s.h_loc, &s.itops);
        let basis = EigenBasis::new(&s.fock, &atom, &s.poles, &s.coeffs, beta);
        let mut ev = Evaluator::new(&s.itops, &s.fock, &s.poles, &s.coeffs).unwrap();
        let mut an = Analytic::new(&basis, &s.itops.tau);
        let dim = 1 << n;
        let r = s.itops.r;
        let scale_sigma = max_abs(&ev.self_energy_order(&g0, 1).unwrap().assembled(&s.fock));
        let scale_g = max_abs(&ev.green_function_order(&g0, 1).unwrap());
        let (mut worst_s, mut worst_g) = (0.0f64, 0.0f64);
        for order in 1..=max_order {
            for topo in connected_topologies(order) {
                let sigma_cf = an.self_energy_topology(&topo).unwrap();
                let sigma_dlr = ev.self_energy_topology(&g0, &topo).unwrap();
                let sigma_dlr = sigma_dlr.assembled(&s.fock);
                let g_cf = an.green_function_topology(&topo).unwrap();
                let g_dlr = ev.green_function_topology(&g0, &topo).unwrap();
                for t in 0..r {
                    worst_s = worst_s.max(
                        max_abs_diff(&sigma_cf[t], &sigma_dlr[t * dim * dim..(t + 1) * dim * dim])
                            / scale_sigma,
                    );
                    worst_g = worst_g
                        .max(max_abs_diff(&g_cf[t], &g_dlr[t * n * n..(t + 1) * n * n]) / scale_g);
                }
            }
            println!(
                "[closed form] degenerate model, n = {n}: orders up to {order} against the DLR evaluator, self-energy {worst_s:.3e}, Green's function {worst_g:.3e} (relative to the first-order increments)"
            );
        }
        (worst_s, worst_g)
    }

    #[test]
    fn degenerate_topologies_match_the_dl_evaluator() {
        for n in 1..=3 {
            let (s, g) = check_degenerate(n, 3);
            assert!(
                s <= 2e-9 && g <= 2e-9,
                "n = {n}, orders up to 3: the closed form deviates from the DLR evaluator by {s:.3e} (self-energy) and {g:.3e} (Green's function)"
            );
        }
        for n in 1..=2 {
            let (s, g) = check_degenerate(n, 4);
            assert!(
                s <= 2e-9 && g <= 2e-9,
                "n = {n}, orders up to 4: the closed form deviates from the DLR evaluator by {s:.3e} (self-energy) and {g:.3e} (Green's function)"
            );
        }
    }

    #[test]
    #[ignore = "release mode: the closed form of the degenerate model at order 5"]
    fn degenerate_fifth_order_matches_the_dl_evaluator() {
        for n in 1..=2 {
            let (s, g) = check_degenerate(n, 5);
            assert!(
                s <= 2e-9 && g <= 2e-9,
                "n = {n}, orders up to 5: the closed form deviates from the DLR evaluator by {s:.3e} (self-energy) and {g:.3e} (Green's function)"
            );
        }
    }

    /// (group, case, beta, lambda, eps, class of every flavour): the dimer
    /// at beta = 2 and the ring with flux (a complex Hermitian `H_loc`).
    const DIMER_BETA2: (&str, &str, f64, f64, f64, &[usize]) =
        ("dimer", "beta2", 2.0, 40.0, 1e-10, &[0, 0]);
    const TRIANGLE_BETA5: (&str, &str, f64, f64, f64, &[usize]) =
        ("triangle", "beta5", 5.0, 100.0, 1e-10, &[0, 0, 0]);

    /// The topologies of the orders `1..=max_order` of a reference case
    /// on the atomic propagator: the closed form against the DLR evaluator
    /// and against the raw reference values of TRIQS/xca, relative to the
    /// first order. Returns the worst relative deviations of the closed
    /// form against the evaluator, of the closed form against the
    /// reference and of the evaluator against the reference.
    fn check_case(
        case: (&str, &str, f64, f64, f64, &[usize]),
        max_order: usize,
    ) -> (f64, f64, f64) {
        let (group, name, beta, lambda, eps, classes) = case;
        let dir = testdata::dir(group, name);
        let h_loc: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
            .iter()
            .flatten()
            .copied()
            .collect();
        let n = h_loc.len().isqrt().trailing_zeros() as usize;
        let c_mats: Vec<Vec<Complex>> = (0..n)
            .map(|a| {
                testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                    .iter()
                    .flatten()
                    .map(|&x| Complex::new(x, 0.0))
                    .collect()
            })
            .collect();
        let fock = FockSpace::new(&h_loc, &c_mats, classes).unwrap();
        let (poles, coeffs) = testdata::read_hybridization(&dir, n);
        let itops = ImTimeOps::new(beta, lambda, eps);
        let (g0, atom) = atomic_ppgf(&fock, &h_loc, &itops);
        let basis = EigenBasis::new(&fock, &atom, &poles, &coeffs, beta);
        let mut ev = Evaluator::new(&itops, &fock, &poles, &coeffs).unwrap();
        let mut an = Analytic::new(&basis, &itops.tau);
        let bare = dir.join("bare");
        let dim = 1 << n;
        let r = itops.r;
        let read = |name: &str| testdata::read_complex(&bare, name);
        let scale_sigma = max_abs(
            &read("sigma_m1_topo0_raw.txt")
                .iter()
                .flatten()
                .cloned()
                .collect::<Vec<_>>(),
        );
        let scale_g = max_abs(
            &read("g_m1_topo0_raw.txt")
                .iter()
                .flatten()
                .cloned()
                .collect::<Vec<_>>(),
        );
        let (mut a, mut b, mut c) = (0.0f64, 0.0f64, 0.0f64);
        for order in 1..=max_order {
            for (k, topo) in connected_topologies(order).iter().enumerate() {
                let want_s = read(&format!("sigma_m{order}_topo{k}_raw.txt"));
                let want_g = read(&format!("g_m{order}_topo{k}_raw.txt"));
                let sigma_cf = an.self_energy_topology(topo).unwrap();
                let g_cf = an.green_function_topology(topo).unwrap();
                let sigma_dlr = ev.self_energy_topology(&g0, topo).unwrap();
                let sigma_dlr = sigma_dlr.assembled(&fock);
                let g_dlr = ev.green_function_topology(&g0, topo).unwrap();
                for t in 0..r {
                    let dlr_s = &sigma_dlr[t * dim * dim..(t + 1) * dim * dim];
                    a = a.max(max_abs_diff(&sigma_cf[t], dlr_s) / scale_sigma);
                    b = b.max(max_abs_diff(&sigma_cf[t], &want_s[t]) / scale_sigma);
                    c = c.max(max_abs_diff(dlr_s, &want_s[t]) / scale_sigma);
                    let dlr_g = &g_dlr[t * n * n..(t + 1) * n * n];
                    a = a.max(max_abs_diff(&g_cf[t], dlr_g) / scale_g);
                    b = b.max(max_abs_diff(&g_cf[t], &want_g[t]) / scale_g);
                    c = c.max(max_abs_diff(dlr_g, &want_g[t]) / scale_g);
                }
            }
            println!(
                "[closed form] {group}/{name}: orders up to {order}: closed form against the DLR evaluator {a:.3e}, against the reference of TRIQS/xca {b:.3e}, DLR evaluator against the reference {c:.3e} (relative to the first order)"
            );
        }
        (a, b, c)
    }

    #[test]
    fn dimer_topologies_match_the_dl_evaluator_and_the_reference() {
        let (a, b, c) = check_case(DIMER_BETA2, 3);
        assert!(
            a <= 1e-9 && b <= 1e-9,
            "orders up to 3: the closed form deviates from the DLR evaluator by {a:.3e} and from the reference by {b:.3e}"
        );
        assert!(
            c <= 1e-12,
            "orders up to 3: the DLR evaluator deviates from the reference by {c:.3e}"
        );
    }

    #[test]
    #[ignore = "release mode: the closed form of the dimer at order 4"]
    fn dimer_fourth_order_matches_the_dl_evaluator_and_the_reference() {
        let (a, b, c) = check_case(DIMER_BETA2, 4);
        assert!(
            a <= 1e-9 && b <= 1e-9,
            "orders up to 4: the closed form deviates from the DLR evaluator by {a:.3e} and from the reference by {b:.3e}"
        );
        assert!(
            c <= 1e-12,
            "orders up to 4: the DLR evaluator deviates from the reference by {c:.3e}"
        );
    }

    /// The ring with flux: a complex Hermitian `H_loc`, complex hybridization
    /// coefficients and 3-dimensional blocks, on the atomic propagator.
    #[test]
    fn triangle_topologies_match_the_dl_evaluator_and_the_reference() {
        let (a, b, c) = check_case(TRIANGLE_BETA5, 2);
        assert!(
            a <= 1e-9 && b <= 1e-9,
            "orders up to 2: the closed form deviates from the DLR evaluator by {a:.3e} and from the reference by {b:.3e}"
        );
        assert!(
            c <= 1e-12,
            "orders up to 2: the DLR evaluator deviates from the reference by {c:.3e}"
        );
    }

    /// Heavy: order 3 (about a minute in debug mode).
    #[test]
    #[ignore = "release mode: the closed form of the ring with flux at order 3"]
    fn triangle_third_order_matches_the_dl_evaluator_and_the_reference() {
        let (a, b, c) = check_case(TRIANGLE_BETA5, 3);
        assert!(
            a <= 1e-9 && b <= 1e-9,
            "orders up to 3: the closed form deviates from the DLR evaluator by {a:.3e} and from the reference by {b:.3e}"
        );
        assert!(
            c <= 1e-12,
            "orders up to 3: the DLR evaluator deviates from the reference by {c:.3e}"
        );
    }
}
