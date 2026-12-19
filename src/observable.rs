// Project : nQIST
// File    : src/observable.rs
// Purpose : local observables from the pseudo-particle density
//           matrix (blueprints ppsc expectation_value /
//           hamiltonians update_exp_vals)

use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use crate::solver::ImpuritySolver;

/// Local observables of a timestep: spin densities, double
/// occupancy, interaction energy, and the density-matrix trace
/// (conservation monitor).
#[derive(Clone, Copy, Debug)]
pub struct LocalObservables {
    pub n_up: f64,
    pub n_dn: f64,
    pub docc: f64,
    pub e_int: f64,
    pub trace: f64,
}

// ------------------------------------------------------------------
// two-band multiplet observables (P7, blueprint
// two_band_hubbard.hpp update_exp_vals): the multiplet-resolved
// occupations are exact state probabilities read from the
// density-matrix diagonal (the C++ 16 one-dimensional sectors; here
// resolved through our 9-sector layout via the Fock-state ids).
// Bit convention `spin * norb + orb` (C++ identical).
// ------------------------------------------------------------------

/// Two-band local observables of a timestep.
#[derive(Clone, Copy, Debug)]
pub struct TwoBandObservables {
    pub q: f64,
    pub e_int: f64,
    pub n1: f64,
    pub n2: f64,
    pub m: f64,
    /// triplet/singlet-sector populations (PRB 96, 165104):
    /// `p13` = 1-or-3-particle states, `puu` = parallel-spin
    /// two-particle, `pud` = anti-parallel two-particle, `pdd` =
    /// intra-orbital doublons, `p04` = empty-or-full
    pub p13: f64,
    pub puu: f64,
    pub pud: f64,
    pub pdd: f64,
    pub p04: f64,
}

/// Occupation `n_{orb,spin}(state)` of a Fock state (bit
/// `spin * norb + orb`, the C++ convention).
fn occupation(hs: &HilbertSpace, state: u64, orb: usize, spin: usize) -> f64 {
    ((state >> (spin * hs.norb + orb)) & 1) as f64
}

/// Double occupancy `n_up * n_dn` of a single-band Fock state.
fn docc_occupation(hs: &HilbertSpace, state: u64) -> f64 {
    occupation(hs, state, 0, 0) * occupation(hs, state, 0, 1)
}

/// State population `Re rho[state, state]` through our sector layout.
fn state_population(hs: &HilbertSpace, rho: &[kadanoffbaym::linalg::DenseMat], state: u64) -> f64 {
    for s in 0..hs.ns() {
        if let Some(i) = hs.sectors[s].states.iter().position(|&st| st == state) {
            return rho[s].get(i, i).re;
        }
    }
    unreachable!("state {state} not found in any sector")
}

/// Evaluate the local observables at `tstp` from the solver's
/// density matrix (blueprint `update_exp_vals` + `local_obs`):
/// `n_x = sum_s sum_i Re rho_s[i,i] n_x(state_i)` for the
/// single-band Hamiltonian, `E_int = sum_s Re tr(rho_s H_s(tstp))`.
pub fn update_exp_vals(solver: &ImpuritySolver, tstp: i64) -> LocalObservables {
    let hs = &solver.hs;
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut obs = LocalObservables {
        n_up: 0.0,
        n_dn: 0.0,
        docc: 0.0,
        e_int: 0.0,
        trace: 0.0,
    };
    assert!(
        matches!(
            solver.ham,
            LocalHamiltonian::SingleBand { .. } | LocalHamiltonian::Terms(_)
        ) && hs.norb == 1,
        "update_exp_vals: only the single-band case is implemented"
    );
    for s in 0..hs.ns() {
        let d = hs.sectors[s].dim;
        let h = solver.ham.sector_block(hs, s, tstp);
        for i in 0..d {
            let w = rho[s].get(i, i).re;
            let state = hs.sectors[s].states[i];
            obs.n_up += w * occupation(hs, state, 0, 0);
            obs.n_dn += w * occupation(hs, state, 0, 1);
            obs.docc += w * docc_occupation(hs, state);
        }
        // E_int = Re tr(rho_s H_s)
        let mut tr = kadanoffbaym::complex::Complex::ZERO;
        for i in 0..d {
            for j in 0..d {
                tr += rho[s].get(i, j) * h.get(j, i);
            }
        }
        obs.e_int += tr.re;
        obs.trace += rho[s].trace().re;
    }
    obs
}

/// Evaluate the two-band observables at `tstp` (blueprint
/// `update_exp_vals` of two_band_hubbard.hpp).
pub fn update_exp_vals_two_band(solver: &ImpuritySolver, tstp: i64) -> TwoBandObservables {
    let hs = &solver.hs;
    assert!(
        matches!(
            solver.ham,
            LocalHamiltonian::TwoBand { .. }
                | LocalHamiltonian::TwoBandKanamori { .. }
                | LocalHamiltonian::Terms(_)
        ) && hs.norb == 2,
        "update_exp_vals_two_band: only the two-band case is implemented"
    );
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut obs = TwoBandObservables {
        q: 0.0,
        e_int: 0.0,
        n1: 0.0,
        n2: 0.0,
        m: 0.0,
        p13: 0.0,
        puu: 0.0,
        pud: 0.0,
        pdd: 0.0,
        p04: 0.0,
    };
    // bit convention: bit b = spin * 2 + orb
    let bits_up = [0u64, 1];
    let bits_dn = [2u64, 3u64];
    for s in 0..hs.ns() {
        let d = hs.sectors[s].dim;
        let h = solver.ham.sector_block(hs, s, tstp);
        let mut tr = kadanoffbaym::complex::Complex::ZERO;
        for i in 0..d {
            for j in 0..d {
                tr += rho[s].get(i, j) * h.get(j, i);
            }
        }
        obs.e_int += tr.re;
        obs.q += rho[s].trace().re;
        for i in 0..d {
            let w = rho[s].get(i, i).re;
            let state = hs.sectors[s].states[i];
            for (orb, b) in bits_up.iter().enumerate() {
                let nu = ((state >> b) & 1) as f64;
                obs.n1 += if orb == 0 { w * nu } else { 0.0 };
                obs.n2 += if orb == 1 { w * nu } else { 0.0 };
                obs.m += w * nu;
            }
            for b in bits_dn {
                let nd = ((state >> b) & 1) as f64;
                let orb = (b - 2) as usize;
                obs.n1 += if orb == 0 { w * nd } else { 0.0 };
                obs.n2 += if orb == 1 { w * nd } else { 0.0 };
                obs.m -= w * nd;
            }
        }
    }
    // multiplet populations (state ids per the C++ densdens table)
    let pop = |st: u64| state_population(hs, rho, st);
    obs.p04 = pop(0b0000) + pop(0b1111);
    obs.puu = pop(0b0011) + pop(0b1100);
    obs.pud = pop(0b0110) + pop(0b1001);
    obs.pdd = pop(0b0101) + pop(0b1010);
    for st in [
        0b0001u64, 0b0010, 0b0100, 0b1000, 0b1110, 0b1101, 0b1011, 0b0111,
    ] {
        obs.p13 += pop(st);
    }
    obs
}

// ------------------------------------------------------------------
// three-band observables (blueprint three_band_hubbard.hpp
// update_exp_vals): orbital densities, doublons, magnetization, the
// interaction energy and the density-matrix trace, read state by
// state from the density-matrix diagonal (bit convention
// `spin * norb + orb`, C++ identical).
// ------------------------------------------------------------------

/// Three-band local observables of a timestep.
#[derive(Clone, Copy, Debug)]
pub struct ThreeBandObservables {
    pub q: f64,
    pub e_int: f64,
    pub n1: f64,
    pub n2: f64,
    pub n3: f64,
    pub m: f64,
    /// Orbital doublon occupations `d_i = n_iu n_id`.
    pub d1: f64,
    pub d2: f64,
    pub d3: f64,
}

/// Evaluate the three-band observables at `tstp` (blueprint
/// `update_exp_vals` of three_band_hubbard.hpp).
pub fn update_exp_vals_three_band(solver: &ImpuritySolver, tstp: i64) -> ThreeBandObservables {
    let hs = &solver.hs;
    assert!(
        matches!(
            solver.ham,
            LocalHamiltonian::ThreeBand { .. }
                | LocalHamiltonian::ThreeBandKanamori { .. }
                | LocalHamiltonian::Terms(_)
        ) && hs.norb == 3,
        "update_exp_vals_three_band: only the three-band case is implemented"
    );
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut obs = ThreeBandObservables {
        q: 0.0,
        e_int: 0.0,
        n1: 0.0,
        n2: 0.0,
        n3: 0.0,
        m: 0.0,
        d1: 0.0,
        d2: 0.0,
        d3: 0.0,
    };
    for s in 0..hs.ns() {
        let d = hs.sectors[s].dim;
        let h = solver.ham.sector_block(hs, s, tstp);
        let mut tr = kadanoffbaym::complex::Complex::ZERO;
        for i in 0..d {
            for j in 0..d {
                tr += rho[s].get(i, j) * h.get(j, i);
            }
        }
        obs.e_int += tr.re;
        obs.q += rho[s].trace().re;
        for i in 0..d {
            let w = rho[s].get(i, i).re;
            let state = hs.sectors[s].states[i];
            for orb in 0..3 {
                let nu = occupation(hs, state, orb, 0);
                let nd = occupation(hs, state, orb, 1);
                match orb {
                    0 => {
                        obs.n1 += w * (nu + nd);
                        obs.d1 += w * nu * nd;
                    }
                    1 => {
                        obs.n2 += w * (nu + nd);
                        obs.d2 += w * nu * nd;
                    }
                    _ => {
                        obs.n3 += w * (nu + nd);
                        obs.d3 += w * nu * nd;
                    }
                }
                obs.m += w * (nu - nd);
            }
        }
    }
    obs
}

/// Local observables of any number of orbitals at a timestep: the
/// density-matrix trace, the interaction energy `Re tr(rho H(tstp))`,
/// spin-resolved and total orbital densities, the total magnetization
/// `sum_orb (n_up - n_dn)`, and orbital doublons.
#[derive(Clone, Debug)]
pub struct MultibandObservables {
    /// Density-matrix trace (conservation monitor).
    pub q: f64,
    /// `Re tr(rho H(tstp))`.
    pub e_int: f64,
    /// `n_{orb,up}` for every orbital.
    pub n_up: Vec<f64>,
    /// `n_{orb,dn}` for every orbital.
    pub n_dn: Vec<f64>,
    /// `n_orb = n_{orb,up} + n_{orb,dn}` for every orbital.
    pub n: Vec<f64>,
    /// Total magnetization `sum_orb (n_{orb,up} - n_{orb,dn})`.
    pub m: f64,
    /// Orbital doublon occupations `n_{orb,up} n_{orb,dn}`.
    pub d: Vec<f64>,
}

/// Evaluate the local observables of an arbitrary number of orbitals at
/// `tstp` from the solver's density matrix: the Fock-state occupations
/// are read with the bit convention `spin * norb + orb`, the energy as
/// `Re tr(rho_s H_s(tstp))`; no model variant beyond the solver's own
/// sector blocks is assumed.
pub fn update_exp_vals_multiband(solver: &ImpuritySolver, tstp: i64) -> MultibandObservables {
    let hs = &solver.hs;
    let norb = hs.norb;
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut obs = MultibandObservables {
        q: 0.0,
        e_int: 0.0,
        n_up: vec![0.0; norb],
        n_dn: vec![0.0; norb],
        n: vec![0.0; norb],
        m: 0.0,
        d: vec![0.0; norb],
    };
    for s in 0..hs.ns() {
        let d = hs.sectors[s].dim;
        let h = solver.ham.sector_block(hs, s, tstp);
        let mut tr = kadanoffbaym::complex::Complex::ZERO;
        for i in 0..d {
            for j in 0..d {
                tr += rho[s].get(i, j) * h.get(j, i);
            }
        }
        obs.e_int += tr.re;
        obs.q += rho[s].trace().re;
        for i in 0..d {
            let w = rho[s].get(i, i).re;
            let state = hs.sectors[s].states[i];
            for orb in 0..norb {
                let up = occupation(hs, state, orb, 0);
                let dn = occupation(hs, state, orb, 1);
                obs.n_up[orb] += w * up;
                obs.n_dn[orb] += w * dn;
                obs.n[orb] += w * (up + dn);
                obs.m += w * (up - dn);
                obs.d[orb] += w * up * dn;
            }
        }
    }
    obs
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/units/observable/tests.rs"]
mod tests;
