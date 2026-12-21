// Project : nQIST
// File    : src/observable.rs
// Purpose : local observables from the pseudo-particle density
//           matrix (blueprints ppsc expectation_value /
//           hamiltonians update_exp_vals)

use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use crate::ppsc::nca::{GfVertex, Hybridization};
use crate::solver::ImpuritySolver;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};
use kadanoffbaym::weights::Integrator;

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
                let dn = if hs.spin_deg >= 2 {
                    occupation(hs, state, orb, 1)
                } else {
                    0.0
                };
                let total: f64 = (0..hs.spin_deg)
                    .map(|spin| occupation(hs, state, orb, spin))
                    .sum();
                obs.n_up[orb] += w * up;
                obs.n_dn[orb] += w * dn;
                obs.n[orb] += w * total;
                obs.m += w * (up - dn);
                obs.d[orb] += w * up * dn;
            }
        }
    }
    obs
}

/// Expectation value of one operator string `ops` with coefficient
/// `coeff` at time step `tstp` (`MATSUBARA = -1` for the equilibrium
/// density matrix): `coeff * Tr[rho(tstp) O]`, summed over the sectors
/// of the solver's Hilbert space. An operator that annihilates a sector
/// or maps it to another sector contributes nothing to the block-diagonal
/// density matrix.
pub fn expectation_value(
    solver: &ImpuritySolver,
    tstp: i64,
    coeff: Complex,
    ops: &[(usize, bool)],
) -> Result<Complex, String> {
    let hs = &solver.hs;
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut total = Complex::ZERO;
    for s in 0..hs.ns() {
        let dim = hs.sectors[s].dim;
        let mut product = vec![Complex::ZERO; dim * dim];
        for i in 0..dim {
            product[i * dim + i] = Complex::ONE;
        }
        let mut cur = s;
        let mut skipped = false;
        for &(mode, cre) in ops.iter().rev() {
            let nmodes = hs.nflavor();
            if mode >= nmodes {
                return Err(format!(
                    "expectation_value: mode {mode} out of range (nmodes = {nmodes})"
                ));
            }
            let orb = mode % hs.norb;
            let spin = mode / hs.norb;
            let Some((next, op)) = hs.ops[hs.flavor(orb, spin, cre)].block(cur) else {
                skipped = true;
                break;
            };
            let out_rows = hs.sectors[*next].dim;
            let mut out = vec![Complex::ZERO; out_rows * dim];
            for r in 0..out_rows {
                for c in 0..dim {
                    let mut v = Complex::ZERO;
                    for k in 0..hs.sectors[cur].dim {
                        v += op.get(r, k) * product[k * dim + c];
                    }
                    out[r * dim + c] = v;
                }
            }
            product = out;
            cur = *next;
        }
        if skipped || cur != s {
            continue;
        }
        let mut trace = Complex::ZERO;
        for i in 0..dim {
            for j in 0..dim {
                trace += rho[s].get(i, j) * product[j * dim + i];
            }
        }
        total += trace;
    }
    Ok(coeff * total)
}

/// Expectation value of a sum of operator strings `(coeff, ops)` at
/// step `tstp`: the local building block for current and kinetic-energy
/// operators defined as operator strings.
pub fn expectation_terms(
    solver: &ImpuritySolver,
    tstp: i64,
    terms: &[(Complex, Vec<(usize, bool)>)],
) -> Result<Complex, String> {
    let mut total = Complex::ZERO;
    for (coeff, ops) in terms {
        total += expectation_value(solver, tstp, *coeff, ops)?;
    }
    Ok(total)
}

/// Expectation value of an [`Operator`] at step `tstp` (summed over
/// the sectors the operator maps onto themselves).
pub fn operator_expectation(
    solver: &ImpuritySolver,
    tstp: i64,
    op: &crate::xca::bridge::Operator,
) -> Result<Complex, String> {
    let hs = &solver.hs;
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut total = Complex::ZERO;
    for s in 0..hs.ns() {
        if let Some((dst, m)) = &op.blocks[s] {
            if *dst != s {
                continue;
            }
            let dim = hs.sectors[s].dim;
            for i in 0..dim {
                for j in 0..dim {
                    total += rho[s].get(i, j) * m.get(j, i);
                }
            }
        }
    }
    Ok(total)
}

/// Connected two-point susceptibility on the imaginary-time grid,
/// `<T A_i(tau_m) B_j(0)> - <A_i><B_j>`, for the operator pairs
/// `(ops_tau[i], ops_0[j])`; rows are `tau_m = m beta / ntau`,
/// columns are the pairs in row-major order. The self-energy,
/// hybridization and skeleton evaluation follow
/// [`ImpuritySolver::get_correlator`].
pub fn susceptibility_matsubara(
    solver: &ImpuritySolver,
    ops_tau: &[&crate::xca::bridge::Operator],
    ops_0: &[&crate::xca::bridge::Operator],
) -> Result<Vec<Vec<Complex>>, String> {
    let mut rows = solver.get_correlator(ops_tau, ops_0)?;
    let left: Vec<Complex> = ops_tau
        .iter()
        .map(|op| operator_expectation(solver, -1, op))
        .collect::<Result<_, _>>()?;
    let right: Vec<Complex> = ops_0
        .iter()
        .map(|op| operator_expectation(solver, -1, op))
        .collect::<Result<_, _>>()?;
    let n0 = right.len();
    for row in &mut rows {
        for (i, &a) in left.iter().enumerate() {
            for (j, &b) in right.iter().enumerate() {
                row[i * n0 + j] -= a * b;
            }
        }
    }
    Ok(rows)
}

/// Connected density-density susceptibility `<T (n(tau) - <n>)
/// (n(0) - <n>)>` on the imaginary-time grid.
pub fn density_susceptibility(solver: &ImpuritySolver) -> Result<Vec<Complex>, String> {
    let n = crate::xca::bridge::Operator::density(&solver.hs)?;
    let rows = susceptibility_matsubara(solver, &[&n], &[&n])?;
    Ok(rows.into_iter().map(|row| row[0]).collect())
}

/// Connected spin susceptibility `<T (S_z(tau) - <S_z>)
/// (S_z(0) - <S_z>)>` on the imaginary-time grid.
pub fn spin_susceptibility(solver: &ImpuritySolver) -> Result<Vec<Complex>, String> {
    let sz = crate::xca::bridge::Operator::spin_z(&solver.hs)?;
    let rows = susceptibility_matsubara(solver, &[&sz], &[&sz])?;
    Ok(rows.into_iter().map(|row| row[0]).collect())
}

/// Connected local pairing susceptibility
/// `<T Δ(τ_m) Δ†(0)> - <Δ><Δ†>` for the on-site pair operator
/// `Δ = c_{0,down} c_{0,up}` on the imaginary-time grid.
pub fn pairing_susceptibility_matsubara(
    solver: &ImpuritySolver,
) -> Result<Vec<Complex>, String> {
    use crate::xca::bridge::Operator;
    let hs = &solver.hs;
    if hs.spin_deg < 2 {
        return Err("pairing susceptibility needs two spin flavours".to_string());
    }
    let up = hs.flavor(0, 0, false);
    let dn = hs.flavor(0, 1, false);
    let delta = Operator::from_terms(
        hs,
        &[(Complex::ONE, vec![(dn, false), (up, false)])],
    )?;
    let delta_dag = Operator::from_terms(
        hs,
        &[(Complex::ONE, vec![(up, true), (dn, true)])],
    )?;
    let rows = susceptibility_matsubara(solver, &[&delta], &[&delta_dag])?;
    Ok(rows.into_iter().map(|row| row[0]).collect())
}

/// Heisenberg derivative `d<O>/dt = i <[H_loc(t), O]>` of a local
/// operator string at `tstp`; `tstp = -1` is the equilibrium density
/// matrix. This is the local building block for time-dependent
/// currents and energy currents represented as operator strings.
pub fn heisenberg_derivative(
    solver: &ImpuritySolver,
    tstp: i64,
    coeff: Complex,
    ops: &[(usize, bool)],
) -> Result<Complex, String> {
    use crate::xca::bridge::Operator;
    let hs = &solver.hs;
    let op = Operator::from_terms(hs, &[(coeff, ops.to_vec())])?;
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut total = Complex::ZERO;
    for s in 0..hs.ns() {
        let Some((dst, m)) = &op.blocks[s] else {
            continue;
        };
        if *dst != s {
            continue;
        }
        let h = solver.ham.sector_block(hs, s, tstp);
        let dim = hs.sectors[s].dim;
        for i in 0..dim {
            for j in 0..dim {
                let mut comm = Complex::ZERO;
                for k in 0..dim {
                    comm += h.get(j, k) * m.get(k, i) - m.get(j, k) * h.get(k, i);
                }
                total += rho[s].get(i, j) * comm;
            }
        }
    }
    Ok(Complex::new(0.0, 1.0) * total)
}

/// Sum of [`heisenberg_derivative`] over operator-string terms: the
/// time derivative of a local current or energy-current operator.
pub fn heisenberg_derivative_terms(
    solver: &ImpuritySolver,
    tstp: i64,
    terms: &[(Complex, Vec<(usize, bool)>)],
) -> Result<Complex, String> {
    let mut total = Complex::ZERO;
    for (coeff, ops) in terms {
        total += heisenberg_derivative(solver, tstp, *coeff, ops)?;
    }
    Ok(total)
}

/// Fermi function at the physical energy `x` and inverse temperature
/// `beta`, evaluated without overflow.
fn fermi_dirac(beta: f64, x: f64) -> f64 {
    let y = beta * x;
    if y >= 0.0 {
        let e = (-y).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + y.exp())
    }
}

/// `Tr(R_p R_q)` for two row-major `n x n` residue matrices.
fn residue_trace(a: &[Complex], b: &[Complex], n: usize) -> Complex {
    let mut trace = Complex::ZERO;
    for i in 0..n {
        for j in 0..n {
            trace += a[i * n + j] * b[j * n + i];
        }
    }
    trace
}

/// The zero-frequency Matsubara sum of the square of a fermionic
/// Green's function in pole form,
/// `(1/beta) sum_n e^{i omega_n 0+} Tr[G(i omega_n)^2]`, with
/// `G(z) = sum_p R_p / (z - p)`.
pub fn green_square_matsubara_from_poles(
    poles: &[f64],
    residues: &[Vec<Complex>],
    n: usize,
    beta: f64,
) -> Result<Complex, String> {
    if poles.len() != residues.len() || n == 0 {
        return Err("the pole form needs one residue per pole and n > 0".to_string());
    }
    let mut sum = Complex::ZERO;
    for (a, ra) in poles.iter().zip(residues) {
        for (b, rb) in poles.iter().zip(residues) {
            if ra.len() != n * n || rb.len() != n * n {
                return Err("a residue matrix has the wrong dimensions".to_string());
            }
            let tr = residue_trace(ra, rb, n);
            let fa = fermi_dirac(beta, *a);
            let fb = fermi_dirac(beta, *b);
            let coefficient = if (a - b).abs() < 1e-12 * a.abs().max(b.abs()).max(1.0) {
                -beta * fa * (1.0 - fa)
            } else {
                (fa - fb) / (a - b)
            };
            sum += tr * Complex::new(coefficient, 0.0);
        }
    }
    Ok(sum)
}

/// Bethe-lattice kinetic energy per site of the equilibrium solution:
/// for hopping `t` and local Green's function `G_sigma`,
/// `E_kin = t^2 * (1/beta) sum_{i omega_n} e^{i omega_n 0+} Tr[G(i omega_n)^2]`,
/// where the trace runs over the spin-orbital modes and the sum is
/// evaluated analytically from the pole representation of
/// [`ImpuritySolver::get_gf_poles`].
pub fn bethe_kinetic_energy(
    solver: &ImpuritySolver,
    t_hop: f64,
) -> Result<f64, String> {
    if !t_hop.is_finite() {
        return Err("Bethe kinetic energy: the hopping must be finite".to_string());
    }
    let gh = solver.get_gf_poles()?;
    let sum = green_square_matsubara_from_poles(
        &gh.poles,
        &gh.residues,
        gh.n,
        solver.beta,
    )?;
    let energy = t_hop * t_hop * sum.re;
    if !energy.is_finite() {
        return Err("Bethe kinetic energy is not finite".to_string());
    }
    Ok(energy)
}

/// Impurity energy `<H_loc(tstp)>` from the density matrix of the
/// solver, summed over its sectors (`MATSUBARA = -1`: equilibrium).
///
/// # Errors
///
/// A step outside `-1..=nt`.
pub fn impurity_energy(solver: &ImpuritySolver, tstp: i64) -> Result<f64, String> {
    if !(-1..=(solver.nt as i64)).contains(&tstp) {
        return Err(format!("impurity_energy: step {tstp} out of range"));
    }
    let hs = &solver.hs;
    let rho = &solver.rho[(tstp + 1) as usize];
    let mut total = 0.0;
    for s in 0..hs.ns() {
        let ham = solver.ham.sector_block(hs, s, tstp);
        let rho = &rho[s];
        let dim = hs.sectors[s].dim;
        for i in 0..dim {
            for j in 0..dim {
                total += (rho.get(i, j) * ham.get(j, i)).re;
            }
        }
    }
    Ok(total)
}

/// Flux between an impurity Green's function `g` and a hybridization
/// `delta` on the same real-time grid, at every step `n = 0..=nt`:
/// `2 Re [g * f * delta]^<(t_n, t_n)`, the lesser component at equal
/// times of the contour convolution (its Matsubara part carries the
/// correlations of the initial state), `f` a constant factor: `None`
/// for a particle flux, the energy of a single-level bath for the
/// energy flux. `integ` is the quadrature of the step `h`.
pub fn flux_from_greens(
    g: &ContourGreen,
    delta: &ContourGreen,
    factor: Option<f64>,
    integ: &Integrator,
    beta: f64,
    h: f64,
) -> Vec<f64> {
    let factor = factor.map(|energy| {
        let mut f = TimeFunction::zeros(g.nt, 1, 1);
        for tstp in -1..=(g.nt as i64) {
            f.block_mut(tstp)[0] = Complex::new(energy, 0.0);
        }
        f
    });
    (0..=g.nt as i64)
        .map(|tstp| {
            let x = kadanoffbaym::convolution::convolution_les_timediag_herm(
                tstp,
                g,
                factor.as_ref(),
                delta,
                integ,
                beta,
                h,
            );
            2.0 * x.get(0, 0).re
        })
        .collect()
}

/// The forward hybridization channel that carries the flavors of the
/// vertex `v`: the physical `Delta` of its mode.
fn forward_channel<'a>(
    pp_ints: &'a [Hybridization<'_>],
    v: &GfVertex,
) -> Result<&'a ContourGreen, String> {
    let mut found = pp_ints.iter().filter(|c| {
        !c.backward && c.fermion && c.op_ann_fl == v.op_ann_fl && c.op_cre_fl == v.op_cre_fl
    });
    let first = found.next().ok_or_else(|| {
        "currents: no forward hybridization channel carries the flavors of a vertex".to_string()
    })?;
    if found.next().is_some() {
        return Err(
            "currents: more than one forward channel carries the flavors of a vertex".to_string(),
        );
    }
    Ok(first.delta)
}

/// The impurity Green's function of every vertex of `verts` on the whole
/// real-time grid of the solver, with the hybridization channel of each:
/// the rows of `[ImpuritySolver::try_get_spgf]` at every step (their
/// retarded rows, lesser columns and left-mixing rows) assembled into one
/// contour function per vertex, as the convolutions of
/// [`flux_from_greens`] read them.
fn assembled<'a>(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    pp_ints: &'a [Hybridization<'_>],
) -> Result<(Vec<ContourGreen>, Vec<&'a ContourGreen>), String> {
    let nt = solver.nt as i64;
    let ntau = solver.ntau as i64;
    let contour = Contour::new(nt, ntau, 1, 1, nt as f64 * solver.h, solver.beta);
    let deltas = verts
        .iter()
        .map(|v| forward_channel(pp_ints, v))
        .collect::<Result<Vec<_>, _>>()?;
    let mut greens: Vec<ContourGreen> = deltas
        .iter()
        .map(|_| ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO))
        .collect();
    for tstp in 0..=nt {
        let rows = solver.try_get_spgf(verts, tstp, pp_ints)?;
        for (g, row) in greens.iter_mut().zip(&rows) {
            for j in 0..=tstp {
                g.ret.block_mut(g.ret.idx(tstp, j))[0] = row.ret.raw_block_at(tstp, j)[0];
                g.less.block_mut(g.less.idx(j, tstp))[0] = row.less.raw_block_at(j, tstp)[0];
            }
            for m in 0..=ntau {
                g.lmix.raw_block_at_mut(tstp, m)[0] = row.lmix.raw_block_at(0, m)[0];
            }
        }
    }
    Ok((greens, deltas))
}

/// The series summed over the vertices, `out[n] = sum_c series[c][n]`.
fn summed(series: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; series.first().map_or(0, Vec::len)];
    for one in series {
        for (total, value) in out.iter_mut().zip(one) {
            *total += value;
        }
    }
    out
}

/// The currents of an impurity on its real-time grid, at every step
/// `n = 0..=nt`: [`currents`] builds them in one pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Currents {
    /// The particle current into the impurity, [`Self::per_vertex`] summed
    /// over the vertices.
    pub particle: Vec<f64>,
    /// The particle current through the forward hybridization channel of
    /// every vertex, in the order of `verts`: spin resolved when the
    /// vertices are.
    pub per_vertex: Vec<Vec<f64>>,
    /// The energy current from the bath into the impurity (the entry
    /// `energy_current`); `None` without bath energies.
    pub energy: Option<Vec<f64>>,
}

/// The particle current through every hybridization channel, their sum
/// and, with the energy `bath_energy[c]` of the single bath level of the
/// vertex `c`, the energy current from the bath: the terms of
/// [`particle_current`] and [`energy_current`] in one pass. The Green's
/// function rows of the whole evolution are evaluated once
/// (`[ImpuritySolver::try_get_spgf]` at every step): under the
/// pseudo-particle solvers that is the cost of the Green's function part
/// of the evolution once more, whatever is asked of them.
///
/// # Errors
///
/// The errors of `[`ImpuritySolver::try_get_spgf`] and the channel check
/// ([`particle_current`]), a count of `bath_energy` that differs from
/// `verts` or a non-finite bath energy.
pub fn currents(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    pp_ints: &[Hybridization<'_>],
    bath_energy: Option<&[f64]>,
) -> Result<Currents, String> {
    if let Some(energies) = bath_energy {
        if energies.len() != verts.len() {
            return Err(format!(
                "currents: {} bath energies for {} vertices",
                energies.len(),
                verts.len()
            ));
        }
        if energies.iter().any(|e| !e.is_finite()) {
            return Err("currents: the bath energies must be finite".to_string());
        }
    }
    let (greens, deltas) = assembled(solver, verts, pp_ints)?;
    let integ = Integrator::new(solver.kt as i64);
    let (beta, h) = (solver.beta, solver.h);
    let flux = |g: &ContourGreen, delta: &ContourGreen, factor: Option<f64>| {
        flux_from_greens(g, delta, factor, &integ, beta, h)
    };
    let per_vertex = greens
        .iter()
        .zip(&deltas)
        .map(|(g, delta)| flux(g, delta, None))
        .collect::<Vec<_>>();
    let energy = bath_energy.map(|energies| {
        greens
            .iter()
            .zip(&deltas)
            .zip(energies)
            .map(|((g, delta), &e)| flux(g, delta, Some(e)))
            .collect::<Vec<_>>()
    });
    Ok(Currents {
        particle: summed(&per_vertex),
        per_vertex,
        energy: energy.map(|series| summed(&series)),
    })
}

/// Particle current into the impurity at every real-time step
/// `n = 0..=nt`: `J(t) = d<N_imp>/dt = 2 Re sum_c [G_c * Delta_c]^<(t,t)`
/// over the vertices `c` of `verts` (their diagonal Green's functions
/// `G_c`) and the forward hybridization channel that carries the
/// flavors of each; exact for the exact `G_c`. A vertex without exactly
/// one such channel is an error: the currents of hybridizations that
/// mix modes are not built. [`currents`] has the terms of the sum (the
/// current of every channel) in the same pass.
///
/// # Errors
///
/// The errors of `[`ImpuritySolver::try_get_spgf`] and the channel check.
pub fn particle_current(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    pp_ints: &[Hybridization<'_>],
) -> Result<Vec<f64>, String> {
    Ok(currents(solver, verts, pp_ints, None)?.particle)
}

/// Energy current from the bath into the impurity, [`particle_current`]
/// with the hybridization of the vertex `c` weighted by the energy
/// `bath_energy[c]` of its single bath level (the zero of the energies
/// of the solver): the energy the hybridized particles carry across the
/// contact, `-d<H_bath>/dt`. The impurity energy ([`impurity_energy`])
/// changes by this current minus the change of the bond energy
/// `<H_T>`. A channel of several bath levels needs its energy-weighted
/// hybridization, which this entry does not build.
///
/// # Errors
///
/// The errors of [`particle_current`], a count of `bath_energy` that
/// differs from `verts` or a non-finite bath energy.
pub fn energy_current(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    pp_ints: &[Hybridization<'_>],
    bath_energy: &[f64],
) -> Result<Vec<f64>, String> {
    Ok(currents(solver, verts, pp_ints, Some(bath_energy))?
        .energy
        .expect("energy_current: the currents built with bath energies carry the energy current"))
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/units/observable/tests.rs"]
mod tests;
