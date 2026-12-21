// Project : nQIST
// File    : src/common.rs
// Purpose : the shared post-processing entries of the impurity solvers:
//           correlators and the frequency axis built on the XCA
//           evaluator for the families whose own core has no native
//           evaluator for them (NCA/OCA and TCI), plus the real-time
//           correlator loops through the chain evaluator. The core
//           steps of NCA/OCA, XCA and TCI stay independent; this module
//           only holds the entries they have in common.

use crate::ppsc::nca::{GfVertex, Hybridization};
use crate::solver::ImpuritySolver;
use crate::xca;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, GreenTimeStep, MATSUBARA, Sign};
use kadanoffbaym::weights::Integrator;

/// The intervals of the Filon quadrature of the imaginary-time grid:
/// panels of eight intervals, with the last remainder of at most eleven
/// intervals kept in one panel so that no panel is coarser than degree
/// eleven.
fn filon_panels(ntau: usize) -> Vec<(usize, usize)> {
    let mut panels = Vec::new();
    let mut start = 0;
    while start < ntau {
        let remaining = ntau - start;
        let length = if remaining <= 11 { remaining } else { 8 };
        panels.push((start, length));
        start += length;
    }
    panels
}

/// The Lagrange basis polynomials on the nodes `0..=p` (coefficients in
/// ascending powers of `u`).
fn filon_lagrange(p: usize) -> Vec<Vec<f64>> {
    let mut basis = Vec::with_capacity(p + 1);
    for j in 0..=p {
        let mut poly = vec![1.0f64];
        let mut denominator = 1.0f64;
        for k in 0..=p {
            if k == j {
                continue;
            }
            let mut next = vec![0.0f64; poly.len() + 1];
            for (i, &coefficient) in poly.iter().enumerate() {
                next[i] -= k as f64 * coefficient;
                next[i + 1] += coefficient;
            }
            poly = next;
            denominator *= j as f64 - k as f64;
        }
        for coefficient in &mut poly {
            *coefficient /= denominator;
        }
        basis.push(poly);
    }
    basis
}

/// The moments `I_k = int_0^p u^k exp(i kappa u) du`, `k = 0..=p`, by
/// their power series for small phases and by integration by parts
/// otherwise.
fn filon_moments(kappa: f64, p: usize) -> Vec<Complex> {
    let alpha = Complex::new(0.0, kappa);
    let mut moments = vec![Complex::ZERO; p + 1];
    if kappa.abs() * p as f64 <= 10.0 {
        for k in 0..=p {
            let mut term = Complex::new(
                (p as f64).powi((k + 1) as i32) / (k + 1) as f64,
                0.0,
            );
            let mut sum = term;
            for n in 0..120 {
                let ratio = alpha
                    * Complex::new(
                        p as f64 / (n + 1) as f64 * (k + n + 1) as f64 / (k + n + 2) as f64,
                        0.0,
                    );
                term *= ratio;
                sum += term;
                if term.abs() <= 1e-18 * sum.abs().max(1.0) {
                    break;
                }
            }
            moments[k] = sum;
        }
        return moments;
    }
    let exp = Complex::new((kappa * p as f64).cos(), (kappa * p as f64).sin());
    let inverse = Complex::ONE / alpha;
    moments[0] = (exp - Complex::ONE) * inverse;
    for k in 1..=p {
        let power = (p as f64).powi(k as i32);
        moments[k] = exp * Complex::new(power, 0.0) * inverse
            - Complex::new(k as f64, 0.0) * inverse * moments[k - 1];
    }
    moments
}

impl ImpuritySolver {
    /// Which evaluator backs [`Self::get_correlator`] and
    /// [`Self::get_correlator_tstp`]: `Solver::Xca` uses its own
    /// evaluator, while `Solver::Ppsc` and `Solver::Tci` use the shared
    /// XCA-evaluator route in this module.
    pub fn correlator_backend(&self) -> &'static str {
        match self.solver {
            crate::solver::Solver::Xca => "xca-native",
            crate::solver::Solver::Ppsc | crate::solver::Solver::Tci => "shared-xca-evaluator",
            crate::solver::Solver::Ipt => "unsupported",
        }
    }

    /// Which evaluator backs [`Self::get_gf_poles`]: `Solver::Xca` reads
    /// its engine poles, while `Solver::Ppsc` and `Solver::Tci` fit the
    /// native grid values through the shared DLR fit of this module.
    pub fn pole_form_backend(&self) -> &'static str {
        match self.solver {
            crate::solver::Solver::Xca => "xca-native-poles",
            crate::solver::Solver::Ppsc | crate::solver::Solver::Tci => "shared-xca-dlr-fit",
            crate::solver::Solver::Ipt => "unsupported",
        }
    }

    /// The cumulative report of the Form S integrals of `Solver::Tci`.
    pub fn tci_report(&self) -> crate::tci::TciReport {
        self.tci_report.borrow().clone()
    }

    /// Resets the cumulative report of the Form S integrals.
    pub fn reset_tci_report(&self) {
        *self.tci_report.borrow_mut() = crate::tci::TciReport::default();
    }

    /// The direct Matsubara Fourier transform of the stored grid values
    /// `vals` on `tau_m = m beta / ntau`, `m = 0..=ntau`, at the
    /// fermionic frequencies `nu`: Filon quadrature, the piecewise
    /// polynomial interpolation of the values on panels of the grid
    /// integrated against the exponential analytically.
    fn grid_fourier_matsubara(&self, vals: &[Complex], nu: &[f64]) -> Result<Vec<Complex>, String> {
        if vals.len() != self.ntau + 1 {
            return Err(format!(
                "the grid values live on {} points, the solver has {}",
                vals.len(),
                self.ntau + 1
            ));
        }
        let ntau = self.ntau;
        let dtau = self.beta / ntau as f64;
        let panels: Vec<(usize, usize, Vec<Vec<f64>>)> = filon_panels(ntau)
            .into_iter()
            .map(|(start, length)| (start, length, filon_lagrange(length)))
            .collect();
        let mut out = Vec::with_capacity(nu.len());
        for &w in nu {
            let mut sum = Complex::ZERO;
            let kappa = w * dtau;
            for (start, length, basis) in &panels {
                let moments = filon_moments(kappa, *length);
                let mut local = Complex::ZERO;
                for (j, coefficients) in basis.iter().enumerate() {
                    let mut weight = Complex::ZERO;
                    for (k, &coefficient) in coefficients.iter().enumerate() {
                        weight += moments[k] * Complex::new(coefficient, 0.0);
                    }
                    local += weight * vals[start + j];
                }
                let angle = w * *start as f64 * dtau;
                sum += local * Complex::new(angle.cos(), angle.sin());
            }
            out.push(sum * Complex::new(dtau, 0.0));
        }
        Ok(out)
    }

    /// The hybridization `Delta(i nu)` of the last Matsubara step on the
    /// direct grid, from its captured channels: the forward channels fill
    /// their `(created, annihilated)` entries, the backward channels the
    /// mirror `Delta_cc(tau) = -Delta(beta - tau)` when no forward one did.
    fn grid_hybridization_iw(&self, nu: &[f64]) -> Result<Vec<Vec<Complex>>, String> {
        let channels = self.last_matsubara.as_ref().ok_or_else(|| {
            "the frequency-axis entries of Solver::Ppsc and Solver::Tci need a Matsubara step"
                .to_string()
        })?;
        let n = self.hs.nflavor();
        let mut grid = vec![vec![Complex::ZERO; n * n]; self.ntau + 1];
        let mut seen = vec![false; n * n];
        for channel in channels.iter().filter(|c| !c.backward) {
            if !channel.fermion {
                return Err("a bosonic hybridization channel".to_string());
            }
            if channel.mat.len() != self.ntau + 1 {
                return Err(format!(
                    "a hybridization channel on {} imaginary-time points, the solver has {}",
                    channel.mat.len() - 1,
                    self.ntau
                ));
            }
            let cre = channel.op_cre_fl.checked_sub(n).ok_or_else(|| {
                "a forward channel without a creator and an annihilator".to_string()
            })?;
            let ann = channel.op_ann_fl;
            if cre >= n || ann >= n {
                return Err("a forward channel without a creator and an annihilator".to_string());
            }
            let index = cre * n + ann;
            seen[index] = true;
            for (m, value) in channel.mat.iter().enumerate() {
                grid[m][index] += *value;
            }
        }
        for channel in channels.iter().filter(|c| c.backward) {
            if !channel.fermion {
                return Err("a bosonic hybridization channel".to_string());
            }
            if channel.mat.len() != self.ntau + 1 {
                return Err(format!(
                    "a hybridization channel on {} imaginary-time points, the solver has {}",
                    channel.mat.len() - 1,
                    self.ntau
                ));
            }
            let cre = channel.op_cre_fl;
            let ann = channel.op_ann_fl.checked_sub(n).ok_or_else(|| {
                "a backward channel without a creator and an annihilator".to_string()
            })?;
            if cre >= n || ann >= n {
                return Err(
                    "a backward channel without a creator and an annihilator".to_string()
                );
            }
            let index = cre * n + ann;
            if !seen[index] {
                seen[index] = true;
                for m in 0..=self.ntau {
                    grid[m][index] = -channel.mat[self.ntau - m];
                }
            }
        }
        let mut out = vec![vec![Complex::ZERO; n * n]; nu.len()];
        for element in 0..n * n {
            if !seen[element] {
                continue;
            }
            let values: Vec<Complex> = (0..=self.ntau).map(|m| grid[m][element]).collect();
            let transformed = self.grid_fourier_matsubara(&values, nu)?;
            for (k, value) in transformed.into_iter().enumerate() {
                out[k][element] = value;
            }
        }
        Ok(out)
    }

    /// The Green's function `G(i nu)` of `Solver::Ppsc` and
    /// `Solver::Tci` by the direct Matsubara Fourier transform of the
    /// native grid Green's function of the last Matsubara step.
    pub(crate) fn grid_gf_iw(&self, nu: &[f64]) -> Result<Vec<Vec<Complex>>, String> {
        let channels = self.last_matsubara.as_ref().ok_or_else(|| {
            "the frequency-axis entries of Solver::Ppsc and Solver::Tci need a Matsubara step"
                .to_string()
        })?;
        let n = self.hs.nflavor();
        let mut verts = Vec::with_capacity(n * n);
        for a in 0..n {
            for b in 0..n {
                verts.push(GfVertex {
                    op_ann_fl: a,
                    op_cre_fl: n + b,
                });
            }
        }
        let deltas: Vec<ContourGreen> = channels.iter().map(|c| c.contour(self.beta)).collect();
        let pp_ints: Vec<Hybridization> = channels
            .iter()
            .zip(&deltas)
            .map(|(c, d)| Hybridization {
                delta: d,
                op_cre_fl: c.op_cre_fl,
                op_ann_fl: c.op_ann_fl,
                fermion: c.fermion,
                backward: c.backward,
            })
            .collect();
        let samples = self.get_spgf_mat(&verts, &pp_ints);
        let mut out = vec![vec![Complex::ZERO; n * n]; nu.len()];
        for element in 0..n * n {
            let transformed = self.grid_fourier_matsubara(&samples[element], nu)?;
            for (k, value) in transformed.into_iter().enumerate() {
                out[k][element] = value;
            }
        }
        Ok(out)
    }

    /// The self-energy `Sigma(i nu)` of `Solver::Ppsc` and `Solver::Tci`
    /// by the Dyson equation on the direct-grid Green's function and
    /// hybridization of the last Matsubara step.
    pub(crate) fn grid_sigma_iw(&self, nu: &[f64]) -> Result<Vec<Vec<Complex>>, String> {
        let g = self.grid_gf_iw(nu)?;
        let delta = self.grid_hybridization_iw(nu)?;
        let h = self.physical_one_body_levels();
        let n = self.hs.nflavor();
        let mut out = Vec::with_capacity(nu.len());
        for (k, &x) in nu.iter().enumerate() {
            let z = Complex::new(0.0, x);
            let g_inv = crate::linalg::invert(&g[k], n)?;
            let d = &delta[k];
            let mut s = vec![Complex::ZERO; n * n];
            for a in 0..n {
                for b in 0..n {
                    let i = a * n + b;
                    s[i] = (if a == b { z } else { Complex::ZERO }) - h[i] - d[i] - g_inv[i];
                }
            }
            out.push(s);
        }
        Ok(out)
    }

    /// The one-time correlators of `Solver::Ppsc` and `Solver::Tci` from
    /// the pseudo-particle propagator and the hybridization of the last
    /// Matsubara step, fitted to the DLR basis and evaluated by the XCA
    /// evaluator's skeleton topologies of the orders `1..=order`.
    pub(crate) fn correlator_from_matsubara(
        &self,
        ops_tau: &[&crate::xca::bridge::Operator],
        ops_0: &[&crate::xca::bridge::Operator],
    ) -> Result<Vec<Vec<Complex>>, String> {
        let channels = self.last_matsubara.as_ref().ok_or_else(|| {
            "one-time correlators of Solver::Ppsc and Solver::Tci need a Matsubara step".to_string()
        })?;
        let n = self.hs.nflavor();
        let deltas: Vec<ContourGreen> = channels.iter().map(|c| c.contour(self.beta)).collect();
        let pp_ints: Vec<Hybridization> = channels
            .iter()
            .zip(&deltas)
            .map(|(c, d)| Hybridization {
                delta: d,
                op_cre_fl: c.op_cre_fl,
                op_ann_fl: c.op_ann_fl,
                fermion: c.fermion,
                backward: c.backward,
            })
            .collect();
        let model = crate::xca::bridge::Model::new(&self.hs, &self.ham, MATSUBARA)?;
        let itops =
            crate::xca::imtime::ImTimeOps::new(self.beta, self.beta * self.xca_w_max, self.xca_eps);
        let delta_grid = crate::xca::bridge::hybridization_on_grid(&pp_ints, n, self.ntau)?;
        let (poles, coeffs) = crate::xca::bridge::hybridization_on_basis(&itops, &delta_grid)?;
        let mut ev = crate::xca::solver::Solver::new(
            &itops,
            &model.fock,
            &model.h_loc,
            &poles,
            &coeffs,
            self.order,
        )?;
        if let Some(bath) = &self.boson {
            let dlr_bath = crate::xca::bridge::boson_on_basis(&itops, bath, &model)?;
            ev.set_boson_bath(Some(dlr_bath))?;
        }
        let taus: Vec<f64> = (0..=self.ntau)
            .map(|m| self.beta * m as f64 / self.ntau as f64)
            .collect();
        let mut ppgf = crate::xca::sectors::Ppgf::zeros(&model.fock, itops.r);
        for b in 0..model.fock.n_blocks() {
            let sector = model.sector_of_block[b];
            let d = model.fock.blocks[b].len();
            let k = d * d;
            let mut vals = vec![Complex::ZERO; (self.ntau + 1) * k];
            for m in 0..=self.ntau {
                vals[m * k..(m + 1) * k].copy_from_slice(&self.pp_g[sector].mat.block(m)[..k]);
            }
            let coefs = itops.fit_coefs_columns(&taus, &vals, k).map_err(|e| {
                format!("the DLR fit of the pseudo-particle propagator of sector {sector}: {e}")
            })?;
            for (t, &tau) in itops.tau.iter().enumerate() {
                itops.coefs2eval_columns_into(
                    &coefs,
                    k,
                    tau,
                    &mut ppgf.blocks[b][t * k..(t + 1) * k],
                );
            }
        }
        let sc = crate::xca::solver::SelfConsistent {
            ppgf,
            sigma: crate::xca::sectors::Ppgf::zeros(&model.fock, itops.r),
            eta: 0.0,
            z: 1.0,
            diff: 0.0,
            iterations: 0,
            history: Vec::new(),
        };
        let ops_tau: Vec<_> = ops_tau.iter().map(|o| o.block_op(&model)).collect();
        let ops_0: Vec<_> = ops_0.iter().map(|o| o.block_op(&model)).collect();
        let refs_tau: Vec<_> = ops_tau.iter().collect();
        let refs_0: Vec<_> = ops_0.iter().collect();
        let raw = ev.one_time_correlator(&sc, &refs_tau, &refs_0)?;
        let k = ops_tau.len() * ops_0.len();
        let mut coefs = vec![Complex::ZERO; itops.r * k];
        itops.vals2coefs_columns_into(&raw, k, &mut coefs);
        let mut out = Vec::with_capacity(self.ntau + 1);
        for m in 0..=self.ntau {
            let tau = self.beta * m as f64 / self.ntau as f64;
            let mut row = vec![Complex::ZERO; k];
            itops.coefs2eval_columns_into(&coefs, k, tau, &mut row);
            for z in row.iter_mut() {
                *z = -*z;
            }
            out.push(row);
        }
        Ok(out)
    }

    /// The correlator loops of the orders 1 to `order` through the chain
    /// evaluator ([`Self::get_correlator_tstp`]): the skeletons of
    /// `xca::skeleton::correlator_k` of the pairs on the lines of the
    /// step, wrapped as the loops of the Green's functions are in
    /// [`Self::get_spgf_xca`], one step per pair.
    pub(crate) fn correlator_tstp_xca(
        &self,
        contour: &Contour,
        ops_tau: &[&crate::xca::bridge::Operator],
        ops_0: &[&crate::xca::bridge::Operator],
        tstp: i64,
        pp_ints: &[Hybridization],
    ) -> Result<Vec<GreenTimeStep>, String> {
        let verts: Vec<xca::skeleton::CorrelatorVertex> = ops_tau
            .iter()
            .zip(ops_0)
            .map(|(op_tau, op_0)| xca::skeleton::correlator_vertex(&self.hs, op_0, op_tau))
            .collect::<Result<_, String>>()?;
        let sk = crate::skeleton::lines(pp_ints, self.boson.as_ref());
        let mut out: Vec<GreenTimeStep> = (0..verts.len())
            .map(|_| GreenTimeStep::new(contour, tstp, Sign::Fermi, Complex::ZERO))
            .collect();
        let mut cache = xca::arc::WeightCache::new(self.h, self.beta / self.ntau as f64);
        let mut loops = Vec::new();
        for k in 1..=self.order {
            loops.extend(
                xca::skeleton::correlator_k(&self.hs, &verts, &sk, k)
                    .iter()
                    .map(|g| xca::chain::GreenLoop::from_green_k(g, &self.pp_g)),
            );
        }
        // the grid of the solver must resolve the Matsubara components
        // the loops read: said before anything is fitted
        let functions = self.chain_functions(pp_ints, loops.iter().map(|l| &l.chain));
        if let Some(report) = self.chain_grid_report(pp_ints, &functions) {
            return Err(report);
        }
        let integ = Integrator::new(self.kt as i64);
        xca::chain::add_green_tstp_chain(
            tstp,
            &loops,
            self.beta,
            self.kt as i64,
            &integ,
            &mut cache,
            self.rt_twotime_tol,
            self.rt_twotime_max_rank,
            &mut out,
        );
        Ok(out)
    }

    /// The Green's function `G^M(tau_m)` of `Solver::Ppsc` and
    /// `Solver::Tci` on the whole imaginary-time grid, fitted to the DLR
    /// basis as a sum of poles, from the Matsubara hybridization of the
    /// last Matsubara step.
    pub(crate) fn assembled_gf_poles(
        &self,
    ) -> Result<xca::compress::SumOfPoles, String> {
        let channels = self.last_matsubara.as_ref().ok_or_else(|| {
            "the frequency-axis entries of Solver::Ppsc and Solver::Tci need a Matsubara step"
                .to_string()
        })?;
        let n = self.hs.nflavor();
        let mut verts = Vec::with_capacity(n * n);
        for a in 0..n {
            for b in 0..n {
                verts.push(GfVertex {
                    op_ann_fl: a,
                    op_cre_fl: n + b,
                });
            }
        }
        let deltas: Vec<ContourGreen> = channels.iter().map(|c| c.contour(self.beta)).collect();
        let pp_ints: Vec<Hybridization> = channels
            .iter()
            .zip(&deltas)
            .map(|(c, d)| Hybridization {
                delta: d,
                op_cre_fl: c.op_cre_fl,
                op_ann_fl: c.op_ann_fl,
                fermion: c.fermion,
                backward: c.backward,
            })
            .collect();
        let samples = self.get_spgf_mat(&verts, &pp_ints);
        let itops =
            crate::xca::imtime::ImTimeOps::new(self.beta, self.beta * self.xca_w_max, self.xca_eps);
        let taus: Vec<f64> = (0..=self.ntau)
            .map(|m| self.beta * m as f64 / self.ntau as f64)
            .collect();
        let mut residues = vec![vec![Complex::ZERO; n * n]; itops.r];
        for a in 0..n {
            for b in 0..n {
                let vals = &samples[a * n + b];
                if vals.iter().all(|z| *z == Complex::ZERO) {
                    continue;
                }
                let coefs = itops
                    .fit_coefs(&taus, vals)
                    .map_err(|e| format!("the DLR fit of G(tau) ({a}, {b}): {e}"))?;
                for (l, &c) in coefs.iter().enumerate() {
                    residues[l][a * n + b] = c;
                }
            }
        }
        let poles = itops.rf.iter().map(|&w| w / self.beta).collect();
        Ok(xca::compress::SumOfPoles::new(poles, residues, n))
    }

    /// The one-particle block of the local Hamiltonian for the Dyson
    /// equation of [`Self::get_sigma_iw`], in the flavour order of
    /// [`crate::xca::bridge::Engine::one_body_levels`].
    pub(crate) fn physical_one_body_levels(&self) -> Vec<Complex> {
        let n = self.hs.nflavor();
        let dim = self.hs.nh();
        let h = crate::ed::hamiltonian_at(&self.ham, &self.hs, &[], &[], MATSUBARA)
            .raw()
            .to_vec();
        let mut out = vec![Complex::ZERO; n * n];
        for a in 0..n {
            for b in 0..n {
                out[a * n + b] = h[(1usize << a) * dim + (1usize << b)];
            }
        }
        out
    }
}
