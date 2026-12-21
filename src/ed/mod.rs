// Project : nQIST
// File    : src/ed/mod.rs
// Purpose : Reference-grade exact-diagonalization impurity reference.
//
//           Joint impurity + discrete-bath Fock space, dense
//           diagonalization, Lehmann correlators (Matsubara and
//           equilibrium real-time) and explicit unitary-evolution
//           correlators for quenched (piecewise-constant)
//           Hamiltonians. NOT a DMFT solver: no bath fitting, no
//           self-consistency loop.
//
//           Role: independent verification anchor for interaction
//           forms and regimes the C++ PPSC port does not cover
//           (the port is density-density only). Off-diagonal terms -
//           e.g. the planned rotationally-invariant Kanamori
//           spin-flip / pair-hopping strings - enter as `OpTerm`s
//           (coefficient times an ordered operator product) whose
//           Jordan-Wigner signs share the machinery of the bath
//           hybridization couplings.
//
//           Conventions: mode indices follow the occupation-bit
//           layout of `hamilton`/`hilbert`, bit `spin * norb + orb`
//           (two-band impurity: 0 = 1u, 1 = 2u, 2 = 1d, 3 = 2d).
//           Bath modes occupy the bits above the impurity modes, in
//           `bath` order. Operator strings act right-to-left;
//           Hermitian conjugates must be supplied explicitly (the
//           builder asserts Hermiticity).
//
//           Phonon mode (Holstein): an optional truncated Einstein
//           oscillator can be added to the joint space
//           (`PhononSpec`): `H_ph = omega b^dag b + sum_k
//           lambda_k(t) F_k (b + b^dag)`. The composite basis index
//           packs the fermion occupation bits below the phonon
//           number, so the fermion-only layout is the `nph = 1`
//           special case.

use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::{DenseMat, eigh};
use std::cell::{Ref, RefCell};

/// One bath level at energy `eps` (measured relative to any chemical
/// potential already folded into the impurity Hamiltonian) coupled
/// to impurity mode `imp_mode` with amplitude `v`.
pub struct BathCoupling {
    pub imp_mode: usize,
    pub eps: f64,
    pub v: f64,
}

// `OpTerm` (the shared off-diagonal-term declaration) lives in
// `hamilton.rs`, the declaration owner; re-exported here for the ED
// call sites.
pub use crate::hamilton::OpTerm;

/// One electron-phonon coupling term of the joint space:
/// `lambda(tstp + 1) * (fermionic string) (b + b^dag)`, with the
/// string in the `OpTerm` mode convention (Holstein: the doublon
/// `n_up n_dn`).
#[derive(Clone, Debug)]
pub struct PhononCoupling {
    pub ops: Vec<(usize, bool)>,
    /// `lambda(tstp + 1)` (length `nt + 2`, like the Hamiltonian arrays).
    pub lambda: Vec<f64>,
}

/// A truncated Einstein phonon mode added to the joint impurity +
/// bath space: `H_ph = omega b^dag b + sum_k lambda_k(t) F_k (b +
/// b^dag)` with `nph` retained number states `0..nph-1`.
#[derive(Clone, Debug)]
pub struct PhononSpec {
    /// Number of retained phonon levels.
    pub nph: usize,
    /// Phonon frequency.
    pub omega: f64,
    /// Electron-phonon coupling terms.
    pub couplings: Vec<PhononCoupling>,
}

/// Composite joint-space layout: the fermion occupation bits in the
/// low `nfbits` bits, the phonon number above them (`nph = 1` is the
/// fermion-only layout).
#[derive(Clone, Copy)]
struct Layout {
    nfbits: usize,
    nph: usize,
}

impl Layout {
    fn new(nfbits: usize, nph: usize) -> Layout {
        assert!(nph >= 1, "ed: at least one phonon level is required");
        Layout { nfbits, nph }
    }

    fn dim(&self) -> usize {
        (1usize << self.nfbits) * self.nph
    }

    fn split(&self, idx: usize) -> (usize, usize) {
        (idx & ((1usize << self.nfbits) - 1), idx >> self.nfbits)
    }

    fn join(&self, f: usize, p: usize) -> usize {
        f | (p << self.nfbits)
    }
}

/// Fermionic bit count of a fermion-only joint space of dimension `dim`.
fn nfbits_of_pow2(dim: usize) -> usize {
    assert!(
        dim.is_power_of_two(),
        "ed: {dim} is not a fermion-only dimension"
    );
    dim.trailing_zeros() as usize
}

// ------------------------------------------------------------------
// static equilibrium reference (Lehmann)
// ------------------------------------------------------------------

/// Exact diagonalization of the joint impurity + bath space with
/// Lehmann correlators for the equilibrium reference.
pub struct EdReference {
    dim: usize,
    nmodes: usize,
    /// Joint-space layout (fermion bits + optional phonon levels).
    lay: Layout,
    evals: Vec<f64>,
    evecs: DenseMat,
    /// Boltzmann weights `e^{-beta (E - Emin)}` (unnormalized).
    weights: Vec<f64>,
    zpart: f64,
    /// c matrices in the eigenbasis, compiled lazily per mode.
    c_eig: RefCell<Vec<Option<DenseMat>>>,
}

impl EdReference {
    /// Diagonalize impurity + bath at the equilibrium time slice
    /// (`tstp = -1`).
    pub fn build(
        ham: &LocalHamiltonian,
        hs_imp: &HilbertSpace,
        bath: &[BathCoupling],
        terms: &[OpTerm],
        beta: f64,
    ) -> EdReference {
        Self::build_with_phonon(ham, hs_imp, bath, terms, beta, None)
    }

    /// Diagonalize impurity + bath + phonon mode at the equilibrium
    /// time slice (`tstp = -1`); `phonon = None` is [`EdReference::build`].
    pub fn build_with_phonon(
        ham: &LocalHamiltonian,
        hs_imp: &HilbertSpace,
        bath: &[BathCoupling],
        terms: &[OpTerm],
        beta: f64,
        phonon: Option<&PhononSpec>,
    ) -> EdReference {
        let h = joint_hamiltonian(ham, hs_imp, bath, terms, -1, phonon);
        let nmodes = hs_imp.nflavor() + bath.len();
        let dim = h.size();
        let (evals, evecs) = eigh(&h);
        let emin = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = evals.iter().map(|&e| (-beta * (e - emin)).exp()).collect();
        let zpart = weights.iter().sum();
        EdReference {
            dim,
            nmodes,
            lay: Layout::new(nmodes, phonon.map_or(1, |p| p.nph)),
            evals,
            evecs,
            weights,
            zpart,
            c_eig: RefCell::new(vec![None; nmodes]),
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn nmodes(&self) -> usize {
        self.nmodes
    }

    pub fn eigenvalues(&self) -> &[f64] {
        &self.evals
    }

    /// Partition function (numerically shifted by `Emin`).
    pub fn partition(&self) -> f64 {
        self.zpart
    }

    fn c_eig(&self, mode: usize) -> Ref<'_, DenseMat> {
        if self.c_eig.borrow()[mode].is_none() {
            let cm = c_matrix(&self.lay, mode);
            let ce = self.evecs.adjoint().mat_mul(&cm).mat_mul(&self.evecs);
            self.c_eig.borrow_mut()[mode] = Some(ce);
        }
        Ref::map(self.c_eig.borrow(), |v| v[mode].as_ref().unwrap())
    }

    /// Matsubara Green's function `-<c(tau) c^dag>` for `0 < tau < beta`
    /// (Lehmann; the dimer-fixture formula).
    pub fn greens_tau(&self, mode: usize, tau: f64) -> f64 {
        let c = self.c_eig(mode);
        let mut acc = 0.0f64;
        for i in 0..self.dim {
            let wi = self.weights[i];
            for j in 0..self.dim {
                let m = c.get(i, j);
                acc += wi * (m * m.conj()).re * (-tau * (self.evals[j] - self.evals[i])).exp();
            }
        }
        -acc / self.zpart
    }

    /// Matsubara Green's function `G(i nu_n) = int_0^beta e^{i nu_n tau}
    /// G(tau) dtau` on the frequencies `nu` (the real parts; the points
    /// are `i nu`), per flavor `mode` (Lehmann: the weights and the
    /// poles of [`Self::spectral_function`]).
    pub fn greens_iw(&self, mode: usize, nu: &[f64]) -> Vec<Complex> {
        let c = self.c_eig(mode);
        let mut out = vec![Complex::ZERO; nu.len()];
        for i in 0..self.dim {
            for j in 0..self.dim {
                let m = c.get(i, j);
                let m2 = (m * m.conj()).re;
                if m2 == 0.0 {
                    continue;
                }
                let w = (self.weights[i] + self.weights[j]) / self.zpart;
                let e = self.evals[j] - self.evals[i];
                for (k, &x) in nu.iter().enumerate() {
                    out[k] += Complex::new(m2 * w, 0.0) / Complex::new(-e, x);
                }
            }
        }
        out
    }

    /// Equilibrium greater component `G^>(t) = -i <c(t) c^dag(0)>`
    /// with `t = t - t'`.
    pub fn greens_gtr(&self, mode: usize, t: f64) -> Complex {
        let c = self.c_eig(mode);
        let mut acc = Complex::ZERO;
        for i in 0..self.dim {
            for j in 0..self.dim {
                let m = c.get(i, j);
                let ph = (self.evals[i] - self.evals[j]) * t;
                acc += (m * m.conj())
                    * Complex::new(self.weights[i], 0.0)
                    * Complex::new(ph.cos(), ph.sin());
            }
        }
        acc * Complex::new(0.0, -1.0 / self.zpart)
    }

    /// Equilibrium lesser component `G^<(t) = +i <c^dag(0) c(t)>`.
    pub fn greens_les(&self, mode: usize, t: f64) -> Complex {
        let c = self.c_eig(mode);
        let mut acc = Complex::ZERO;
        for i in 0..self.dim {
            for j in 0..self.dim {
                let m = c.get(i, j);
                let ph = (self.evals[i] - self.evals[j]) * t;
                acc += (m * m.conj())
                    * Complex::new(self.weights[j], 0.0)
                    * Complex::new(ph.cos(), ph.sin());
            }
        }
        acc * Complex::new(0.0, 1.0 / self.zpart)
    }

    /// Equilibrium retarded component for `t > 0` (no theta):
    /// `-i <{c(t), c^dag(0)}>`.
    pub fn greens_ret(&self, mode: usize, t: f64) -> Complex {
        let c = self.c_eig(mode);
        let mut acc = Complex::ZERO;
        for i in 0..self.dim {
            for j in 0..self.dim {
                let m = c.get(i, j);
                let ph = (self.evals[i] - self.evals[j]) * t;
                acc += (m * m.conj())
                    * Complex::new(self.weights[i] + self.weights[j], 0.0)
                    * Complex::new(ph.cos(), ph.sin());
            }
        }
        acc * Complex::new(0.0, -1.0 / self.zpart)
    }

    /// Equilibrium spectral function `A(ω) = -(1/π) Im G^R(ω)` with a
    /// Lorentzian broadening `eta`, per flavor `mode`.
    pub fn spectral_function(&self, mode: usize, omega: &[f64], eta: f64) -> Vec<f64> {
        assert!(eta > 0.0, "spectral_function: eta must be positive");
        let c = self.c_eig(mode);
        let mut a = vec![0.0f64; omega.len()];
        let pref = 1.0 / (std::f64::consts::PI * self.zpart);
        for i in 0..self.dim {
            for j in 0..self.dim {
                let m = c.get(i, j);
                let m2 = (m * m.conj()).re;
                if m2 == 0.0 {
                    continue;
                }
                let w = self.weights[i] + self.weights[j];
                let e = self.evals[j] - self.evals[i];
                for (k, &om) in omega.iter().enumerate() {
                    let d = om - e;
                    a[k] += pref * m2 * w * eta / (d * d + eta * eta);
                }
            }
        }
        a
    }

    /// Thermal expectation `<O>` of an operator string.
    pub fn expectation(&self, ops: &[(usize, bool)]) -> Complex {
        let mut om = DenseMat::zeros(self.dim);
        for idx in 0..self.dim {
            let (f, p) = self.lay.split(idx);
            if let Some((tgt, s)) = apply_ops(ops, f as u64) {
                om.set(self.lay.join(tgt as usize, p), idx, s);
            }
        }
        let oe = self.evecs.adjoint().mat_mul(&om).mat_mul(&self.evecs);
        let mut acc = Complex::ZERO;
        for i in 0..self.dim {
            acc += oe.get(i, i) * Complex::new(self.weights[i], 0.0);
        }
        acc / Complex::new(self.zpart, 0.0)
    }

    /// Thermal phonon number `<b^dag b>` (zero without a phonon mode).
    pub fn phonon_number(&self) -> f64 {
        let mut acc = 0.0f64;
        for i in 0..self.dim {
            let mut n = 0.0f64;
            for idx in 0..self.dim {
                let a = self.evecs.get(idx, i);
                n += self.lay.split(idx).1 as f64 * (a * a.conj()).re;
            }
            acc += self.weights[i] * n;
        }
        acc / self.zpart
    }

    /// The weighted sum of operator strings `terms` (the terms of
    /// [`crate::xca::bridge::Operator::from_terms`]) in the eigenbasis,
    /// `V^dag O V`; every string acts on the fermion modes, like the
    /// string of [`Self::expectation`].
    fn operator_eig(&self, terms: &[(Complex, Vec<(usize, bool)>)]) -> DenseMat {
        let mut om = DenseMat::zeros(self.dim);
        for (coeff, ops) in terms {
            for idx in 0..self.dim {
                let (f, p) = self.lay.split(idx);
                if let Some((tgt, s)) = apply_ops(ops, f as u64) {
                    let at = self.lay.join(tgt as usize, p);
                    om.set(at, idx, om.get(at, idx) + *coeff * s);
                }
            }
        }
        self.evecs.adjoint().mat_mul(&om).mat_mul(&self.evecs)
    }

    /// The imaginary-time correlator `<T O(tau) O'(0)>` of two weighted
    /// sums of operator strings (the terms of
    /// [`crate::xca::bridge::Operator::from_terms`]) on the points `taus`
    /// in `[0, beta]` (Lehmann, `O(tau) = e^{H tau} O e^{-H tau}`). For
    /// the annihilation and the creation operator of a mode it is
    /// `-greens_tau`; at `tau = 0` it is the expectation of the product.
    pub fn correlator_tau(
        &self,
        ops_tau: &[(Complex, Vec<(usize, bool)>)],
        ops_0: &[(Complex, Vec<(usize, bool)>)],
        taus: &[f64],
    ) -> Vec<Complex> {
        let (a, b) = (self.operator_eig(ops_tau), self.operator_eig(ops_0));
        taus.iter()
            .map(|&tau| {
                let mut acc = Complex::ZERO;
                for i in 0..self.dim {
                    let wi = Complex::new(self.weights[i], 0.0);
                    for j in 0..self.dim {
                        let gap = -tau * (self.evals[j] - self.evals[i]);
                        acc += wi * (a.get(i, j) * b.get(j, i)) * Complex::new(gap.exp(), 0.0);
                    }
                }
                acc / Complex::new(self.zpart, 0.0)
            })
            .collect()
    }
}

// ------------------------------------------------------------------
// quenched real-time reference (unitary evolution)
// ------------------------------------------------------------------

/// Real-time correlators of a quenched impurity + bath system: the
/// thermal initial state comes from `h0`, and the propagation is
/// piecewise constant with the per-step Hamiltonians. Only the
/// requested `modes` are tracked, and the operators of
/// [`EdEvolution::build_quench_tracking_with_layout`] when there are.
/// Memory grows as
/// `(modes.len() + operators) * (nsteps + 1) * dim^2`.
pub struct EdEvolution {
    dt: f64,
    modes: Vec<usize>,
    rho0: DenseMat,
    /// Heisenberg-evolved annihilation operators `A(t_n) = U^dag c U`
    /// at `t_n = n * dt`, per tracked mode.
    a_t: Vec<Vec<DenseMat>>,
    /// Heisenberg-evolved tracked operators `U^dag O U` at `t_n`, per
    /// operator, and whether each is fermionic (an odd number of
    /// fermion operators in every one of its strings).
    o_t: Vec<Vec<DenseMat>>,
    odd: Vec<bool>,
}

impl EdEvolution {
    /// General piecewise-constant protocol: `h_steps[k]` acts on
    /// `[t_k, t_{k+1})`. Consecutive identical Hamiltonians share
    /// their propagator (the quench case diagonalizes once).
    pub fn build(
        h0: &DenseMat,
        h_steps: &[DenseMat],
        dt: f64,
        beta: f64,
        modes: &[usize],
    ) -> EdEvolution {
        let nfbits = nfbits_of_pow2(h0.size());
        Self::build_with_layout(h0, h_steps, dt, beta, modes, nfbits)
    }

    /// [`EdEvolution::build`] on an explicitly laid out joint space:
    /// `nfbits` is the number of fermionic bits (the phonon levels
    /// are `h0.size() / 2^nfbits`).
    pub fn build_with_layout(
        h0: &DenseMat,
        h_steps: &[DenseMat],
        dt: f64,
        beta: f64,
        modes: &[usize],
        nfbits: usize,
    ) -> EdEvolution {
        let lay = Layout::new(nfbits, h0.size() >> nfbits);
        assert_eq!(
            lay.dim(),
            h0.size(),
            "ed: layout does not match the Hamiltonian size"
        );
        let mut a_t: Vec<Vec<DenseMat>> = modes.iter().map(|&m| vec![c_matrix(&lay, m)]).collect();
        let mut u = identity(h0.size());
        let mut prop: Option<DenseMat> = None;
        for (k, hk) in h_steps.iter().enumerate() {
            let reuse = prop.is_some() && k > 0 && same_matrix(hk, &h_steps[k - 1]);
            if !reuse {
                prop = Some(spectral_propagator(hk, dt));
            }
            let p = prop.as_ref().unwrap();
            u = p.mat_mul(&u);
            let ua = u.adjoint();
            for (mi, &m) in modes.iter().enumerate() {
                let cm = c_matrix(&lay, m);
                a_t[mi].push(ua.mat_mul(&cm).mat_mul(&u));
            }
        }
        EdEvolution {
            dt,
            modes: modes.to_vec(),
            rho0: thermal_density(h0, beta),
            a_t,
            o_t: Vec::new(),
            odd: Vec::new(),
        }
    }

    /// Single instantaneous quench `h0 -> h1` at `t = 0` with `nt`
    /// steps of width `dt` (the dimer-driver protocol).
    pub fn build_quench(
        h0: &DenseMat,
        h1: &DenseMat,
        nt: usize,
        dt: f64,
        beta: f64,
        modes: &[usize],
    ) -> EdEvolution {
        let nfbits = nfbits_of_pow2(h0.size());
        Self::build_quench_with_layout(h0, h1, nt, dt, beta, modes, nfbits)
    }

    /// [`EdEvolution::build_quench`] on an explicitly laid out joint
    /// space (see [`EdEvolution::build_with_layout`]).
    pub fn build_quench_with_layout(
        h0: &DenseMat,
        h1: &DenseMat,
        nt: usize,
        dt: f64,
        beta: f64,
        modes: &[usize],
        nfbits: usize,
    ) -> EdEvolution {
        Self::build_quench_tracking_with_layout(h0, h1, nt, dt, beta, modes, &[], nfbits)
    }

    /// [`EdEvolution::build_quench_with_layout`] tracking the weighted
    /// sums of operator strings `ops` too (the terms of
    /// [`crate::xca::bridge::Operator::from_terms`]; every string acts on
    /// the fermion modes, like the string of
    /// [`EdReference::expectation`]): the two-time correlators of their
    /// pairs are [`Self::correlator_gtr`] and [`Self::correlator_les`].
    pub fn build_quench_tracking_with_layout(
        h0: &DenseMat,
        h1: &DenseMat,
        nt: usize,
        dt: f64,
        beta: f64,
        modes: &[usize],
        ops: &[Vec<(Complex, Vec<(usize, bool)>)>],
        nfbits: usize,
    ) -> EdEvolution {
        let lay = Layout::new(nfbits, h0.size() >> nfbits);
        assert_eq!(
            lay.dim(),
            h0.size(),
            "ed: layout does not match the Hamiltonian size"
        );
        let mut a_t: Vec<Vec<DenseMat>> = modes.iter().map(|&m| vec![c_matrix(&lay, m)]).collect();
        let mut o_t: Vec<Vec<DenseMat>> = ops
            .iter()
            .map(|op| vec![operator_matrix(&lay, op)])
            .collect();
        let mut u = identity(h0.size());
        let prop = spectral_propagator(h1, dt);
        for _ in 0..nt {
            u = prop.mat_mul(&u);
            let ua = u.adjoint();
            for (mi, &m) in modes.iter().enumerate() {
                let cm = c_matrix(&lay, m);
                a_t[mi].push(ua.mat_mul(&cm).mat_mul(&u));
            }
            for (oi, op) in ops.iter().enumerate() {
                let om = operator_matrix(&lay, op);
                o_t[oi].push(ua.mat_mul(&om).mat_mul(&u));
            }
        }
        EdEvolution {
            dt,
            modes: modes.to_vec(),
            rho0: thermal_density(h0, beta),
            a_t,
            o_t,
            odd: ops.iter().map(|op| operator_odd(op)).collect(),
        }
    }

    /// [`EdEvolution::build_quench_tracking_with_layout`] with the
    /// layout of [`EdEvolution::build_quench`].
    pub fn build_quench_tracking(
        h0: &DenseMat,
        h1: &DenseMat,
        nt: usize,
        dt: f64,
        beta: f64,
        modes: &[usize],
        ops: &[Vec<(Complex, Vec<(usize, bool)>)>],
    ) -> EdEvolution {
        let nfbits = nfbits_of_pow2(h0.size());
        Self::build_quench_tracking_with_layout(h0, h1, nt, dt, beta, modes, ops, nfbits)
    }

    /// Number of stored time points (`nsteps + 1`, `t_n = n * dt`).
    pub fn ntimes(&self) -> usize {
        self.a_t
            .first()
            .or_else(|| self.o_t.first())
            .map(|v| v.len())
            .unwrap_or(0)
    }

    /// `G^>(t_n, t_np) = -i Tr[rho0 A(t_n) A^dag(t_np)]`.
    pub fn greens_gtr(&self, mode: usize, n: usize, np: usize) -> Complex {
        let k = self.mode_index(mode);
        let b = self.a_t[k][n].mat_mul(&self.a_t[k][np].adjoint());
        Complex::new(0.0, -1.0) * trace_prod(&self.rho0, &b)
    }

    /// `G^<(t_n, t_np) = +i Tr[rho0 A^dag(t_np) A(t_n)]`.
    pub fn greens_les(&self, mode: usize, n: usize, np: usize) -> Complex {
        let k = self.mode_index(mode);
        let b = self.a_t[k][np].adjoint().mat_mul(&self.a_t[k][n]);
        Complex::new(0.0, 1.0) * trace_prod(&self.rho0, &b)
    }

    /// Retarded correlator with the `t^+` convention at equal times:
    /// `-i <{A(t_n), A^dag(t_np)}>` for `n >= np`, `0` otherwise.
    pub fn greens_ret(&self, mode: usize, n: usize, np: usize) -> Complex {
        if np > n {
            return Complex::ZERO;
        }
        let k = self.mode_index(mode);
        let aa = self.a_t[k][n].mat_mul(&self.a_t[k][np].adjoint());
        let ad = self.a_t[k][np].adjoint().mat_mul(&self.a_t[k][n]);
        Complex::new(0.0, -1.0) * (trace_prod(&self.rho0, &aa) + trace_prod(&self.rho0, &ad))
    }

    /// The number of tracked operators.
    pub fn noperators(&self) -> usize {
        self.o_t.len()
    }

    fn operator_index(&self, a: usize) -> usize {
        if a >= self.o_t.len() {
            panic!("ed: operator {a} not tracked");
        }
        a
    }

    /// `Tr[rho0 X_a(t_n) X_b(t_np)]` for the tracked operators `a`, `b`
    /// ([`EdEvolution::build_quench_tracking_with_layout`]).
    pub fn operator_trace(&self, a: usize, n: usize, b: usize, np: usize) -> Complex {
        let (x, y) = (self.operator_index(a), self.operator_index(b));
        trace_prod(&self.rho0, &self.o_t[x][n].mat_mul(&self.o_t[y][np]))
    }

    /// The greater component of the two-time correlator of the tracked
    /// pair `(a, b)`, the operator `a` at the later time `t_n`:
    /// `-i <X_a(t_n) X_b(t_np)>` for an odd pair, the Green's function
    /// of a mode for its annihilation and creation operators
    /// ([`Self::greens_gtr`]); `i <X_a(t_n) X_b(t_np)>` for an even
    /// pair. The operators of a pair must share one fermion parity.
    pub fn correlator_gtr(&self, a: usize, b: usize, n: usize, np: usize) -> Complex {
        self.one_parity(a, b);
        let sign = if self.odd[a] { -1.0 } else { 1.0 };
        Complex::new(0.0, sign) * self.operator_trace(a, n, b, np)
    }

    /// The lesser component of the tracked pair `(a, b)`, the operator
    /// `b` at the later time: `i <X_b(t_n) X_a(t_np)>` for a pair of
    /// either parity ([`Self::greens_les`] for an odd pair).
    pub fn correlator_les(&self, a: usize, b: usize, n: usize, np: usize) -> Complex {
        self.one_parity(a, b);
        Complex::new(0.0, 1.0) * self.operator_trace(b, n, a, np)
    }

    /// `<X_a(t_n)>` of the tracked even operator `a` at the time `t_n`:
    /// `Tr[rho0 X_a(t_n)]`, the expectation value of a number-like
    /// operator along the quench.
    pub fn expectation(&self, a: usize, n: usize) -> Complex {
        let x = self.operator_index(a);
        trace_prod(&self.rho0, &self.o_t[x][n])
    }

    fn one_parity(&self, a: usize, b: usize) {
        let (x, y) = (self.operator_index(a), self.operator_index(b));
        assert!(
            self.odd[x] == self.odd[y],
            "ed: the operators of a correlator must share one fermion parity"
        );
    }

    fn mode_index(&self, mode: usize) -> usize {
        self.modes
            .iter()
            .position(|&m| m == mode)
            .unwrap_or_else(|| panic!("ed: mode {mode} not tracked"))
    }
}

/// Apply an operator string right-to-left on the occupation-basis
/// state `st` with the Jordan-Wigner sign `(-1)^{n_below}`.
/// `None` when any operator hits an incompatible occupation.
fn apply_ops(ops: &[(usize, bool)], mut st: u64) -> Option<(u64, Complex)> {
    let mut sign = 1.0f64;
    for &(mode, cre) in ops.iter().rev() {
        let bit = 1u64 << mode;
        let odd = (st & (bit - 1)).count_ones() % 2 == 1;
        if cre {
            if st & bit != 0 {
                return None;
            }
            if odd {
                sign = -sign;
            }
            st |= bit;
        } else {
            if st & bit == 0 {
                return None;
            }
            if odd {
                sign = -sign;
            }
            st &= !bit;
        }
    }
    Some((st, Complex::new(sign, 0.0)))
}

/// Impurity diagonal energy of the occupation pattern `psi`, taken
/// from the solver Hamiltonian itself (same route as the dimer
/// fixture, so the ED is convention-identical to the solver).
fn impurity_energy(ham: &LocalHamiltonian, hs: &HilbertSpace, psi: u64, tstp: i64) -> f64 {
    for (s, sec) in hs.sectors.iter().enumerate() {
        if let Some(idx) = sec.states.iter().position(|&x| x == psi) {
            return ham.sector_block(hs, s, tstp).get(idx, idx).re;
        }
    }
    panic!("ed: impurity pattern {psi:b} not found in any sector");
}

/// The impurity part of `ham` at `tstp` as one tracked operator of
/// [`EdEvolution::build_quench_tracking_with_layout`]: the diagonal energy
/// of every impurity occupation pattern (read off the solver Hamiltonian,
/// so the reference is convention-identical to the solver) on the
/// projector of the pattern, `prod_m n_m^b (1 - n_m)^(1 - b)` over the
/// modes `m` of `hs`, expanded into operator strings. Diagonal energies
/// only: the off-diagonal elements of the Hamiltonian do not enter.
pub fn impurity_hamiltonian_terms(
    ham: &LocalHamiltonian,
    hs: &HilbertSpace,
    tstp: i64,
) -> Vec<Vec<(Complex, Vec<(usize, bool)>)>> {
    let nmode = hs.nflavor();
    let mut terms = Vec::new();
    for pattern in 0..(1u64 << nmode) {
        let energy = impurity_energy(ham, hs, pattern, tstp);
        if energy == 0.0 {
            continue;
        }
        let (filled, empty): (Vec<usize>, Vec<usize>) =
            (0..nmode).partition(|&m| (pattern >> m) & 1 == 1);
        for selection in 0..(1usize << empty.len()) {
            let mut ops = Vec::with_capacity(2 * nmode);
            for &m in &filled {
                ops.push((m, true));
                ops.push((m, false));
            }
            let mut sign = 1.0;
            for (k, &m) in empty.iter().enumerate() {
                if (selection >> k) & 1 == 1 {
                    ops.push((m, true));
                    ops.push((m, false));
                    sign = -sign;
                }
            }
            terms.push((Complex::new(sign * energy, 0.0), ops));
        }
    }
    vec![terms]
}

fn apply_term(h: &mut DenseMat, lay: &Layout, coeff: Complex, ops: &[(usize, bool)]) {
    for idx in 0..lay.dim() {
        let (f, p) = lay.split(idx);
        if let Some((tgt, s)) = apply_ops(ops, f as u64) {
            let row = lay.join(tgt as usize, p);
            let cur = h.get(row, idx);
            h.set(row, idx, cur + coeff * s);
        }
    }
}

/// The weighted sum of operator strings `terms` in the occupation
/// basis.
fn operator_matrix(lay: &Layout, terms: &[(Complex, Vec<(usize, bool)>)]) -> DenseMat {
    let mut om = DenseMat::zeros(lay.dim());
    for (coeff, ops) in terms {
        for idx in 0..lay.dim() {
            let (f, p) = lay.split(idx);
            if let Some((tgt, s)) = apply_ops(ops, f as u64) {
                let at = lay.join(tgt as usize, p);
                om.set(at, idx, om.get(at, idx) + *coeff * s);
            }
        }
    }
    om
}

/// Whether the weighted sum of operator strings `terms` is fermionic:
/// every string then has an odd number of operators (an operator
/// without strings is even).
fn operator_odd(terms: &[(Complex, Vec<(usize, bool)>)]) -> bool {
    let odd = |ops: &[(usize, bool)]| ops.len() % 2 == 1;
    let first = terms.first().is_some_and(|(_, ops)| odd(ops));
    assert!(
        terms.iter().all(|(_, ops)| odd(ops) == first),
        "ed: an operator has strings of both fermion parities"
    );
    first
}

/// Full joint-space Hamiltonian: the complete impurity sector
/// blocks via `sector_block` at time `tstp` (diagonal AND, for the
/// full-Kanamori variant, the off-diagonal spin-flip / pair-hopping
/// entries) + bath occupations + bath couplings and caller terms
/// through the operator-string machinery, plus the optional phonon
/// mode (`omega b^dag b` and the e-ph terms).
fn joint_hamiltonian(
    ham: &LocalHamiltonian,
    hs_imp: &HilbertSpace,
    bath: &[BathCoupling],
    terms: &[OpTerm],
    tstp: i64,
    phonon: Option<&PhononSpec>,
) -> DenseMat {
    let imp_modes = hs_imp.nflavor();
    let lay = Layout::new(imp_modes + bath.len(), phonon.map_or(1, |p| p.nph));
    let dim = lay.dim();
    let mut h = DenseMat::zeros(dim);
    // scatter every impurity sector block (full matrix per sector)
    // into EVERY bath configuration and phonon number subspace
    // (H_imp tensor I_bath tensor I_ph)
    let ncfg = 1usize << bath.len();
    for s in 0..hs_imp.ns() {
        let blk = ham.sector_block(hs_imp, s, tstp);
        for cfg in 0..ncfg {
            let off = ((cfg as u64) << imp_modes) as usize;
            for p in 0..lay.nph {
                for (i, &si) in hs_imp.sectors[s].states.iter().enumerate() {
                    for (j, &sj) in hs_imp.sectors[s].states.iter().enumerate() {
                        h.set(
                            lay.join(si as usize + off, p),
                            lay.join(sj as usize + off, p),
                            blk.get(i, j),
                        );
                    }
                }
            }
        }
    }
    for idx in 0..dim {
        let (f, p) = lay.split(idx);
        let mut e = match phonon {
            Some(ph) => ph.omega * p as f64,
            None => 0.0,
        };
        for (b, bc) in bath.iter().enumerate() {
            e += bc.eps * ((f >> (imp_modes + b)) & 1) as f64;
        }
        if e != 0.0 {
            let cur = h.get(idx, idx);
            h.set(idx, idx, cur + Complex::new(e, 0.0));
        }
    }
    for (b, bc) in bath.iter().enumerate() {
        let bb = imp_modes + b;
        apply_term(
            &mut h,
            &lay,
            Complex::new(bc.v, 0.0),
            &[(bc.imp_mode, true), (bb, false)],
        );
        apply_term(
            &mut h,
            &lay,
            Complex::new(bc.v, 0.0),
            &[(bb, true), (bc.imp_mode, false)],
        );
    }
    for t in terms {
        apply_term(&mut h, &lay, t.coeff, &t.ops);
    }
    // e-ph terms: lambda(tstp) * F (b + b^dag), F applied to the
    // fermion part (Jordan-Wigner signs), b / b^dag to the phonon number
    if let Some(ph) = phonon {
        let i = (tstp + 1) as usize;
        for cpl in &ph.couplings {
            assert!(
                tstp >= -1 && i < cpl.lambda.len(),
                "ed: phonon coupling index {i} out of range (len {})",
                cpl.lambda.len()
            );
            let lam = cpl.lambda[i];
            for idx in 0..dim {
                let (f, p) = lay.split(idx);
                let Some((tf, s)) = apply_ops(&cpl.ops, f as u64) else {
                    continue;
                };
                let amp = lam * s.re;
                if p >= 1 {
                    let row = lay.join(tf as usize, p - 1);
                    let cur = h.get(row, idx);
                    h.set(row, idx, cur + Complex::new(amp * (p as f64).sqrt(), 0.0));
                }
                if p + 1 < lay.nph {
                    let row = lay.join(tf as usize, p + 1);
                    let cur = h.get(row, idx);
                    h.set(
                        row,
                        idx,
                        cur + Complex::new(amp * ((p + 1) as f64).sqrt(), 0.0),
                    );
                }
            }
        }
    }
    // Hermiticity guard: a missing h.c. term fails here.
    for i in 0..dim {
        for j in (i + 1)..dim {
            let d = h.get(i, j) - h.get(j, i).conj();
            assert!(
                (d * d.conj()).re < 1e-24,
                "ed: non-Hermitian term assembly at ({i},{j}): {d:?}"
            );
        }
    }
    h
}

/// Assemble the full joint-space Hamiltonian at time slice `tstp`
/// (solver `time_index` convention; `-1` = equilibrium slice).
pub fn hamiltonian_at(
    ham: &LocalHamiltonian,
    hs_imp: &HilbertSpace,
    bath: &[BathCoupling],
    terms: &[OpTerm],
    tstp: i64,
) -> DenseMat {
    joint_hamiltonian(ham, hs_imp, bath, terms, tstp, None)
}

/// [`hamiltonian_at`] with the phonon mode of `phonon` added to the
/// joint space (dimension `2^(2 norb + nbath) * nph`).
pub fn hamiltonian_at_phonon(
    ham: &LocalHamiltonian,
    hs_imp: &HilbertSpace,
    bath: &[BathCoupling],
    terms: &[OpTerm],
    tstp: i64,
    phonon: &PhononSpec,
) -> DenseMat {
    joint_hamiltonian(ham, hs_imp, bath, terms, tstp, Some(phonon))
}

/// Annihilation matrix of `mode` on the joint space (Jordan-Wigner
/// on the fermion part, identity on the phonon levels).
fn c_matrix(lay: &Layout, mode: usize) -> DenseMat {
    let dim = lay.dim();
    let mut cm = DenseMat::zeros(dim);
    let bit = 1u64 << mode;
    for idx in 0..dim {
        let (f, p) = lay.split(idx);
        let st = f as u64;
        if st & bit != 0 {
            let sign = if (st & (bit - 1)).count_ones() % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            cm.set(
                lay.join((st & !bit) as usize, p),
                idx,
                Complex::new(sign, 0.0),
            );
        }
    }
    cm
}

fn identity(dim: usize) -> DenseMat {
    let mut m = DenseMat::zeros(dim);
    for i in 0..dim {
        m.set(i, i, Complex::new(1.0, 0.0));
    }
    m
}

/// `Tr[a b]` as a dense double sum.
fn trace_prod(a: &DenseMat, b: &DenseMat) -> Complex {
    let n = a.size();
    let mut t = Complex::ZERO;
    for i in 0..n {
        for j in 0..n {
            t += a.get(i, j) * b.get(j, i);
        }
    }
    t
}

fn same_matrix(a: &DenseMat, b: &DenseMat) -> bool {
    let n = a.size();
    let mut d2 = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let d = a.get(i, j) - b.get(i, j);
            d2 += (d * d.conj()).re;
        }
    }
    d2 < 1e-24
}

/// `exp(-i h dt)` for Hermitian `h` via its spectral decomposition.
fn spectral_propagator(h: &DenseMat, dt: f64) -> DenseMat {
    let n = h.size();
    let (e, v) = eigh(h);
    let mut ph = DenseMat::zeros(n);
    for i in 0..n {
        let x = -e[i] * dt;
        ph.set(i, i, Complex::new(x.cos(), x.sin()));
    }
    v.mat_mul(&ph).mat_mul(&v.adjoint())
}

/// Thermal density matrix `e^{-beta h0} / Z` (shifted by `Emin`).
fn thermal_density(h0: &DenseMat, beta: f64) -> DenseMat {
    let n = h0.size();
    let (e, v) = eigh(h0);
    let emin = e.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut w = DenseMat::zeros(n);
    let mut z = 0.0f64;
    for i in 0..n {
        let x = (-beta * (e[i] - emin)).exp();
        w.set(i, i, Complex::new(x, 0.0));
        z += x;
    }
    for i in 0..n {
        let cur = w.get(i, i);
        w.set(i, i, cur / Complex::new(z, 0.0));
    }
    v.mat_mul(&w).mat_mul(&v.adjoint())
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
#[path = "../../tests/units/ed/tests.rs"]
mod tests;
