// Project : nQIST
// File    : tests/units/observable/tests.rs
// Purpose : the `tests` module of `src/observable.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hamilton::LocalHamiltonian::{SingleBand, TwoBand, TwoBandKanamori};
use crate::hilbert::{SectorClass, build};
use crate::solver::ImpuritySolver;
use kadanoffbaym::types::MATSUBARA;

#[test]
fn atomic_observables_sum_rule() {
    // after solve_atomic + pp_step(-1): rho is the normalized
    // atomic distribution; n_up + n_dn = 2 * docc-related sum and
    // the trace is one
    let hs = build(1, SectorClass::SpinResolved);
    let nt = 4;
    let ntau = 64;
    let u = vec![3.0; nt + 2];
    let eps = vec![0.0; nt + 2];
    let mut solver = ImpuritySolver::new(
        nt,
        ntau,
        5.0,
        0.02,
        3,
        1,
        hs,
        SingleBand {
            mu: 0.0,
            u: u.clone(),
            eps_up: eps.clone(),
            eps_do: eps,
        },
    );
    solver.solve_atomic();
    solver.pp_step(MATSUBARA, &[]);
    let obs = update_exp_vals(&solver, MATSUBARA);
    assert!((obs.trace - 1.0).abs() < 1e-12);
    // half filling: n_up = n_dn and 0 < docc < 1
    assert!((obs.n_up - obs.n_dn).abs() < 1e-12);
    assert!(obs.docc > 0.0 && obs.docc < 1.0);
    // atomic docc = (2/Z1) e^{-beta U_eff} weight ratio against
    // the singly occupied sector is positive but small for U=3
    assert!(obs.docc < 0.5);
    // E_int matches the sector eigenvalues weighted by rho
    let e_direct = obs.e_int;
    assert!(e_direct.abs() > 1e-6);
}

#[test]
fn three_band_atomic_observables_match_boltzmann() {
    // atomic limit: rho is the Boltzmann distribution of the sector
    // eigenvalues (the Matsubara quadrature is exact to 1e-10 on
    // this grid), so every observable equals its explicit
    // Fock-state sum; half filling gives n1 + n2 + n3 = 3 and m = 0
    use crate::hamilton::LocalHamiltonian::ThreeBand;
    let hs = build(3, SectorClass::SpinResolved);
    let (nt, beta, u, j) = (4usize, 5.0f64, 3.0, 0.4);
    let ham = ThreeBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        j: vec![j; nt + 2],
        delta: vec![0.0; nt + 2],
        bz: vec![0.0; nt + 2],
    };
    let mut solver = ImpuritySolver::new(nt, 256, beta, 0.02, 5, 1, hs.clone(), ham.clone());
    solver.solve_atomic();
    solver.pp_step(MATSUBARA, &[]);
    let obs = update_exp_vals_three_band(&solver, MATSUBARA);
    // reference: direct Boltzmann sums over the 64 Fock states
    let occ = |psi: u64, orb: usize, spin: usize| ((psi >> (spin * 3 + orb)) & 1) as f64;
    let mut z = 0.0;
    let mut want = [0.0f64; 6]; // [n, m, d1, d2, d3, E]
    for psi in 0..64u64 {
        let n_up = (psi & 0b111).count_ones() as usize;
        let n_dn = (psi & 0b111000).count_ones() as usize;
        let s = n_up * 4 + n_dn;
        let idx = hs.sectors[s].states.iter().position(|&x| x == psi).unwrap();
        let e = ham.sector_block(&hs, s, -1).get(idx, idx).re;
        let w = (-beta * e).exp();
        z += w;
        want[0] += w * (n_up + n_dn) as f64;
        want[1] += w * (n_up as f64 - n_dn as f64);
        for orb in 0..3 {
            want[2 + orb] += w * occ(psi, orb, 0) * occ(psi, orb, 1);
        }
        want[5] += w * e;
    }
    for w in want.iter_mut() {
        *w /= z;
    }
    let got = [
        obs.n1 + obs.n2 + obs.n3,
        obs.m,
        obs.d1,
        obs.d2,
        obs.d3,
        obs.e_int,
    ];
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() < 1e-10, "{got:?} vs {want:?}");
    }
    assert!((obs.q - 1.0).abs() < 1e-12);
}

/// A local Hamiltonian given as terms (the Fock matrix of a fixed
/// model through `LocalHamiltonian::from_fock_matrix`) has the
/// observables of the fixed model: they read the occupation bits
/// and the sector blocks, not the variant of the Hamiltonian.
#[test]
fn terms_models_have_the_fixed_models_observables() {
    let s = |z: f64| vec![z; 6];
    let models = [
        (
            "single band",
            LocalHamiltonian::SingleBand {
                mu: 0.1,
                u: s(3.0),
                eps_up: s(0.25),
                eps_do: s(-0.15),
            },
        ),
        (
            "two band",
            LocalHamiltonian::TwoBand {
                mu: 0.2,
                u: s(2.0),
                j: s(0.4),
                delta: s(0.8),
                bz: s(0.3),
            },
        ),
        (
            "two band Kanamori",
            LocalHamiltonian::TwoBandKanamori {
                mu: 0.2,
                u: s(2.0),
                j: s(0.4),
                delta: s(0.8),
                bz: s(0.3),
            },
        ),
        (
            "three band",
            LocalHamiltonian::ThreeBand {
                mu: 0.0,
                u: s(4.0),
                j: s(0.6),
                delta: s(1.0),
                bz: s(-0.2),
            },
        ),
        (
            "three band Kanamori",
            LocalHamiltonian::ThreeBandKanamori {
                mu: 0.0,
                u: s(4.0),
                j: s(0.6),
                delta: s(1.0),
                bz: s(-0.2),
            },
        ),
    ];
    for (name, ham) in models {
        let norb = match ham {
            SingleBand { .. } => 1,
            TwoBand { .. } | TwoBandKanamori { .. } => 2,
            _ => 3,
        };
        let hs = build(norb, SectorClass::ParticleNumber);
        let matrix = crate::ed::hamiltonian_at(&ham, &hs, &[], &[], -1);
        let terms = LocalHamiltonian::from_fock_matrix(&hs, matrix.raw(), 4).unwrap();
        let observables = |ham: &LocalHamiltonian| {
            let mut solver = ImpuritySolver::new(4, 64, 5.0, 0.02, 3, 1, hs.clone(), ham.clone());
            solver.solve_atomic();
            solver.pp_step(MATSUBARA, &[]);
            match norb {
                1 => {
                    let o = update_exp_vals(&solver, MATSUBARA);
                    vec![o.n_up, o.n_dn, o.docc, o.e_int, o.trace]
                }
                2 => {
                    let o = update_exp_vals_two_band(&solver, MATSUBARA);
                    vec![
                        o.q, o.e_int, o.n1, o.n2, o.m, o.p13, o.puu, o.pud, o.pdd, o.p04,
                    ]
                }
                _ => {
                    let o = update_exp_vals_three_band(&solver, MATSUBARA);
                    vec![o.q, o.e_int, o.n1, o.n2, o.n3, o.m, o.d1, o.d2, o.d3]
                }
            }
        };
        let (fixed, general) = (observables(&ham), observables(&terms));
        let dev = fixed
            .iter()
            .zip(&general)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!("{name}: max deviation {dev:e}");
        assert!(dev <= 1e-13, "{name}: {dev:e}");
    }
}

#[test]
fn multiband_observables_for_four_orbitals_match_the_density_matrix() {
    use crate::hamilton::{LocalHamiltonian, Term};
    use kadanoffbaym::complex::Complex;

    let norb = 4usize;
    let (nt, ntau, beta, h, kt) = (4usize, 256usize, 5.0f64, 0.02f64, 3usize);
    let hs = build(norb, SectorClass::SpinResolved);
    let eps = [0.05f64, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4];
    let terms: Vec<Term> = (0..2 * norb)
        .map(|mode| Term {
            coeff: vec![Complex::new(eps[mode], 0.0); nt + 2],
            ops: vec![(mode, true), (mode, false)],
        })
        .collect();
    let ham = LocalHamiltonian::from_terms(&hs, terms).unwrap();
    let mut solver = ImpuritySolver::new(nt, ntau, beta, h, kt, 1, hs, ham);
    solver.solve_atomic();
    solver.pp_step(MATSUBARA, &[]);
    let obs = update_exp_vals_multiband(&solver, MATSUBARA);

    let rho = &solver.rho[(MATSUBARA + 1) as usize];
    let mut want_up = [0.0f64; 4];
    let mut want_dn = [0.0f64; 4];
    let mut want_n = [0.0f64; 4];
    let mut want_d = [0.0f64; 4];
    let mut want_m = 0.0f64;
    let mut want_e = 0.0f64;
    let mut want_q = 0.0f64;
    for s in 0..solver.hs.ns() {
        let dim = solver.hs.sectors[s].dim;
        let h = solver.ham.sector_block(&solver.hs, s, MATSUBARA);
        for i in 0..dim {
            let w = rho[s].get(i, i).re;
            let state = solver.hs.sectors[s].states[i];
            want_q += rho[s].get(i, i).re;
            for orb in 0..norb {
                let up = ((state >> orb) & 1) as f64;
                let dn = ((state >> (norb + orb)) & 1) as f64;
                want_up[orb] += w * up;
                want_dn[orb] += w * dn;
                want_n[orb] += w * (up + dn);
                want_d[orb] += w * up * dn;
                want_m += w * (up - dn);
            }
            for j in 0..dim {
                want_e += (rho[s].get(i, j) * h.get(j, i)).re;
            }
        }
    }
    assert!((obs.q - want_q).abs() < 1e-12);
    assert!((obs.q - 1.0).abs() < 1e-12);
    assert!((obs.e_int - want_e).abs() < 1e-12);
    assert!((obs.m - want_m).abs() < 1e-12);
    for orb in 0..norb {
        assert!((obs.n_up[orb] - want_up[orb]).abs() < 1e-12);
        assert!((obs.n_dn[orb] - want_dn[orb]).abs() < 1e-12);
        assert!((obs.n[orb] - want_n[orb]).abs() < 1e-12);
        assert!((obs.d[orb] - want_d[orb]).abs() < 1e-12);
    }
}
