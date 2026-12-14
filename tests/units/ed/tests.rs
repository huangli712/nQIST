// Project : nQIST
// File    : tests/units/ed/tests.rs
// Purpose : the `tests` module of `src/ed/mod.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hilbert::{SectorClass, build};

const BETA: f64 = 5.0;

fn twoband_ham(u: f64, j: f64, delta: f64, len: usize) -> LocalHamiltonian {
    LocalHamiltonian::TwoBand {
        mu: 0.0,
        u: vec![u; len],
        j: vec![j; len],
        delta: vec![delta; len],
        bz: vec![0.0; len],
    }
}

fn singleband_ham(eps: f64, len: usize) -> LocalHamiltonian {
    LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![0.0; len],
        eps_up: vec![eps; len],
        eps_do: vec![eps; len],
    }
}

fn dimer_bath() -> [BathCoupling; 2] {
    [
        BathCoupling {
            imp_mode: 0,
            eps: 0.5,
            v: 0.3,
        },
        BathCoupling {
            imp_mode: 1,
            eps: -0.8,
            v: 0.35,
        },
    ]
}

#[test]
fn jw_signs_match_hand_rules() {
    // c_2 |100> = |000> (nothing below mode 2)
    let (t, s) = apply_ops(&[(2, false)], 0b100).unwrap();
    assert_eq!(t, 0);
    assert!((s.re - 1.0).abs() < 1e-15 && s.im.abs() < 1e-15);
    // c_2 |101> = -|001> (one fermion below mode 2)
    let (t, s) = apply_ops(&[(2, false)], 0b101).unwrap();
    assert_eq!(t, 0b001);
    assert!((s.re + 1.0).abs() < 1e-15);
    // hop c^dag_0 c_2 |110> = -|011> (crossing the mode-1 fermion)
    let (t, s) = apply_ops(&[(0, true), (2, false)], 0b110).unwrap();
    assert_eq!(t, 0b011);
    assert!((s.re + 1.0).abs() < 1e-15);
    // Pauli blocking
    assert!(apply_ops(&[(0, true)], 0b001).is_none());
    assert!(apply_ops(&[(0, false)], 0b000).is_none());
}

#[test]
fn op_term_two_level_block() {
    // inter-mode hopping t (c^dag_0 c_1 + h.c.) on a U = 0
    // single-band impurity: the {|01>, |10>} block is [[0, t],
    // [t, 0]], so the spectrum is {-t, 0, 0, +t}
    let hs = build(1, SectorClass::SpinResolved);
    let ham = singleband_ham(0.0, 2);
    let t = Complex::new(0.7, 0.0);
    let terms = [
        OpTerm {
            coeff: t,
            ops: vec![(0, true), (1, false)],
        },
        OpTerm {
            coeff: t,
            ops: vec![(1, true), (0, false)],
        },
    ];
    let ed = EdReference::build(&ham, &hs, &[], &terms, BETA);
    let mut w = ed.eigenvalues().to_vec();
    w.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (got, want) in w.iter().zip([-0.7, 0.0, 0.0, 0.7]) {
        assert!((got - want).abs() < 1e-12, "spectrum {w:?}");
    }
}

#[test]
fn atomic_partition_matches_sector_eigh() {
    let hs = build(2, SectorClass::SpinResolved);
    let ham = twoband_ham(2.0, 0.4, 0.8, 2);
    let ed = EdReference::build(&ham, &hs, &[], &[], BETA);
    // sector-wise reference: eigenvalues and Boltzmann sum
    let mut evals = Vec::new();
    for s in 0..hs.ns() {
        let (w, _) = eigh(&ham.sector_block(&hs, s, -1));
        evals.extend(w);
    }
    let emin = evals.iter().cloned().fold(f64::INFINITY, f64::min);
    let z: f64 = evals.iter().map(|&e| (-BETA * (e - emin)).exp()).sum();
    assert!((ed.partition() / z - 1.0).abs() < 1e-12);
    let mut got = ed.eigenvalues().to_vec();
    let mut want = evals;
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (a, b) in got.iter().zip(&want) {
        assert!((a - b).abs() < 1e-10, "evals {got:?} vs {want:?}");
    }
}

#[test]
fn equal_time_anticommutator_identity() {
    // canonical identity G^>(0) - G^<(0) = -i holds for every mode
    let hs = build(2, SectorClass::SpinResolved);
    let ham = twoband_ham(2.0, 0.4, 0.8, 2);
    let bath = dimer_bath();
    let ed = EdReference::build(&ham, &hs, &bath, &[], BETA);
    for m in 0..4 {
        let d = ed.greens_gtr(m, 0.0) - ed.greens_les(m, 0.0) + Complex::new(0.0, 1.0);
        assert!((d * d.conj()).re < 1e-20, "mode {m}: {d:?}");
    }
}

#[test]
fn no_quench_evolution_matches_lehmann() {
    // with H(t) = h0 the explicit unitary evolution must
    // reproduce the equilibrium Lehmann correlators exactly
    // (two independent computational routes)
    let hs = build(2, SectorClass::SpinResolved);
    let ham = twoband_ham(2.0, 0.4, 0.8, 8);
    let bath = dimer_bath();
    let h = hamiltonian_at(&ham, &hs, &bath, &[], -1);
    let (nt, dt) = (40usize, 0.05);
    let ev = EdEvolution::build_quench(&h, &h, nt, dt, BETA, &[0, 1]);
    let ed = EdReference::build(&ham, &hs, &bath, &[], BETA);
    for m in [0usize, 1] {
        for (n, np) in [(5usize, 0usize), (20, 3), (40, 0), (17, 16)] {
            let t = (n - np) as f64 * dt;
            let pairs = [
                (ev.greens_gtr(m, n, np), ed.greens_gtr(m, t)),
                (ev.greens_les(m, n, np), ed.greens_les(m, t)),
                (ev.greens_ret(m, n, np), ed.greens_ret(m, t)),
            ];
            for (a, b) in pairs {
                let d = a - b;
                assert!(
                    (d * d.conj()).re < 1e-18,
                    "mode {m} ({n},{np}): {a:?} vs {b:?}"
                );
            }
        }
    }
}

#[test]
fn single_level_quench_closed_form() {
    // decoupled spins at eps = 0 (rho0 = 1/4 identity) quenched
    // to eps = 0.3: mode-0 correlators are the single-level
    // closed forms with <c c^dag>_0 = <c^dag c>_0 = 1/2
    let hs = build(1, SectorClass::SpinResolved);
    let h0 = hamiltonian_at(&singleband_ham(0.0, 2), &hs, &[], &[], -1);
    let h1 = hamiltonian_at(&singleband_ham(0.3, 2), &hs, &[], &[], -1);
    let (nt, dt) = (30usize, 0.07);
    let ev = EdEvolution::build_quench(&h0, &h1, nt, dt, BETA, &[0]);
    for (n, np) in [(7usize, 0usize), (30, 12), (5, 4)] {
        let d = (n - np) as f64 * dt;
        let ph = Complex::new((-0.3f64 * d).cos(), (-0.3f64 * d).sin());
        let half = Complex::new(0.5, 0.0);
        let want_gtr = Complex::new(0.0, -1.0) * ph * half;
        let want_les = Complex::new(0.0, 1.0) * ph * half;
        let want_ret = Complex::new(0.0, -1.0) * ph;
        for (got, want, tag) in [
            (ev.greens_gtr(0, n, np), want_gtr, "gtr"),
            (ev.greens_les(0, n, np), want_les, "les"),
            (ev.greens_ret(0, n, np), want_ret, "ret"),
        ] {
            let d2 = got - want;
            assert!(
                (d2 * d2.conj()).re < 1e-24,
                "{tag} ({n},{np}): {got:?} vs {want:?}"
            );
        }
    }
}

#[test]
fn evolution_anticommutator_across_grid() {
    // unitary evolution preserves G^>(t,t) - G^<(t,t) = -i at
    // every grid point
    let hs = build(2, SectorClass::SpinResolved);
    let h0 = hamiltonian_at(&twoband_ham(2.0, 0.4, 0.8, 8), &hs, &dimer_bath(), &[], -1);
    let h1 = hamiltonian_at(&twoband_ham(3.0, 0.4, 0.8, 8), &hs, &dimer_bath(), &[], -1);
    let ev = EdEvolution::build_quench(&h0, &h1, 25, 0.06, BETA, &[0, 1, 2, 3]);
    for m in [0usize, 1, 2, 3] {
        for n in [0usize, 9, 25] {
            let d = ev.greens_gtr(m, n, n) - ev.greens_les(m, n, n) + Complex::new(0.0, 1.0);
            assert!((d * d.conj()).re < 1e-20, "mode {m} n {n}: {d:?}");
        }
    }
}

// ------------------------------------------------------------------
// phonon mode
// ------------------------------------------------------------------

/// Doublon string `n_up n_dn` (the Holstein vertex).
const DOCC: [(usize, bool); 4] = [(0, true), (0, false), (1, true), (1, false)];

#[test]
fn phonon_unit_layout_reproduces_fermion_only() {
    // a single phonon level without couplings is the fermion-only
    // space: both construction routes must agree bit for bit
    let hs = build(2, SectorClass::SpinResolved);
    let ham = twoband_ham(2.0, 0.4, 0.8, 2);
    let ham_q = twoband_ham(3.0, 0.4, 0.8, 2);
    let bath = dimer_bath();
    let phonon = PhononSpec {
        nph: 1,
        omega: 0.9,
        couplings: Vec::new(),
    };
    let a = EdReference::build(&ham, &hs, &bath, &[], BETA);
    let b = EdReference::build_with_phonon(&ham, &hs, &bath, &[], BETA, Some(&phonon));
    assert_eq!(a.dim(), b.dim());
    assert!((a.partition() / b.partition() - 1.0).abs() < 1e-12);
    for m in 0..4 {
        for i in [1usize, 12, 24, 48, 72, 95] {
            let tau = BETA * i as f64 / 96.0;
            assert!((a.greens_tau(m, tau) - b.greens_tau(m, tau)).abs() < 1e-12);
        }
    }
    let n_up = [(0usize, true), (0, false)];
    let d = a.expectation(&n_up) - b.expectation(&n_up);
    assert!((d * d.conj()).re < 1e-24);
    assert_eq!(b.phonon_number(), 0.0);
    let ha = hamiltonian_at(&ham, &hs, &bath, &[], -1);
    let hb = hamiltonian_at_phonon(&ham, &hs, &bath, &[], -1, &phonon);
    for i in 0..64usize {
        for j in 0..64usize {
            let d = ha.get(i, j) - hb.get(i, j);
            assert!((d * d.conj()).re < 1e-28);
        }
    }
    let h1a = hamiltonian_at(&ham_q, &hs, &bath, &[], 0);
    let h1b = hamiltonian_at_phonon(&ham_q, &hs, &bath, &[], 0, &phonon);
    let ev_a = EdEvolution::build_quench(&ha, &h1a, 10, 0.05, BETA, &[0, 1]);
    let ev_b = EdEvolution::build_quench_with_layout(&hb, &h1b, 10, 0.05, BETA, &[0, 1], 6);
    for (n, np) in [(5usize, 0usize), (10, 3), (10, 0)] {
        for (x, y) in [
            (ev_a.greens_gtr(0, n, np), ev_b.greens_gtr(0, n, np)),
            (ev_a.greens_les(1, np, n), ev_b.greens_les(1, np, n)),
            (ev_a.greens_ret(1, n, np), ev_b.greens_ret(1, n, np)),
        ] {
            let d = x - y;
            assert!((d * d.conj()).re < 1e-28);
        }
    }
}

#[test]
fn displaced_oscillator_spectrum() {
    // independent-boson closed form: H = eps n_up + omega b^dag b
    // + lambda n_up (b + b^dag) has the empty ladder m omega and
    // the displaced ladder eps - lambda^2/omega + m omega
    let hs = build(1, SectorClass::SpinResolved);
    let (eps, omega, lam, nph) = (0.3f64, 0.8, 0.5, 24usize);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![0.0; 2],
        eps_up: vec![eps; 2],
        eps_do: vec![50.0; 2], // the down level is pushed away
    };
    let phonon = PhononSpec {
        nph,
        omega,
        couplings: vec![PhononCoupling {
            ops: vec![(0, true), (0, false)],
            lambda: vec![lam; 2],
        }],
    };
    let ed = EdReference::build_with_phonon(&ham, &hs, &[], &[], BETA, Some(&phonon));
    assert_eq!(ed.dim(), 4 * nph);
    let mut got = ed.eigenvalues().to_vec();
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut want: Vec<f64> = (0..nph)
        .flat_map(|m| [m as f64 * omega, eps - lam * lam / omega + m as f64 * omega])
        .collect();
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // the low half of the spectrum is truncation-converged
    for (a, b) in got.iter().zip(&want).take(nph / 2) {
        assert!((a - b).abs() < 1e-9, "{got:?} vs {want:?}");
    }
}

#[test]
fn displaced_oscillator_thermal_phonon_number() {
    // doublon-projector coupling: the displaced thermal oscillator
    // on the doublon has <n> = n_B + (lambda/omega)^2, every other
    // state the free thermal value n_B, hence
    // <n_ph> = n_B(omega) + P_d (lambda/omega)^2 with P_d the
    // thermal doublon probability of the atomic impurity with the
    // polaron-shifted doublon energy E_d = -lambda^2/omega
    // (particle-hole form: E_0 = E_d^0 = 0, E_s = -U/2)
    let hs = build(1, SectorClass::SpinResolved);
    let (u, omega, lam, nph) = (3.0f64, 0.8, 0.5, 24usize);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![u; 2],
        eps_up: vec![0.0; 2],
        eps_do: vec![0.0; 2],
    };
    let phonon = PhononSpec {
        nph,
        omega,
        couplings: vec![PhononCoupling {
            ops: DOCC.to_vec(),
            lambda: vec![lam; 2],
        }],
    };
    let ed = EdReference::build_with_phonon(&ham, &hs, &[], &[], BETA, Some(&phonon));
    let e_d = -lam * lam / omega;
    let z = 1.0 + 2.0 * (BETA * u * 0.5).exp() + (-BETA * e_d).exp();
    let p_d = (-BETA * e_d).exp() / z;
    let n_b = 1.0 / ((BETA * omega).exp() - 1.0);
    let want = n_b + p_d * (lam / omega).powi(2);
    let got = ed.phonon_number();
    println!("thermal phonon number: {got:.12} vs closed form {want:.12}");
    assert!((got - want).abs() < 1e-8, "{got} vs {want}");
}

#[test]
fn phonon_truncation_convergence() {
    // doublon-coupled phonon: G_up(tau) must converge with the
    // number of retained phonon levels
    let hs = build(1, SectorClass::SpinResolved);
    let (omega, lam) = (0.8f64, 0.5);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![3.0; 2],
        eps_up: vec![0.0; 2],
        eps_do: vec![0.0; 2],
    };
    let g = |nph: usize| -> Vec<f64> {
        let phonon = PhononSpec {
            nph,
            omega,
            couplings: vec![PhononCoupling {
                ops: DOCC.to_vec(),
                lambda: vec![lam; 2],
            }],
        };
        let ed = EdReference::build_with_phonon(&ham, &hs, &[], &[], BETA, Some(&phonon));
        (1..=20)
            .map(|i| ed.greens_tau(0, BETA * i as f64 / 20.0))
            .collect()
    };
    let (g6, g9, g12) = (g(6), g(9), g(12));
    let dist = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max)
    };
    let (d69, d912) = (dist(&g6, &g9), dist(&g9, &g12));
    println!("phonon truncation: |G6 - G9| {d69:.3e}, |G9 - G12| {d912:.3e}");
    assert!(d912 < 1e-2 * d69 && d912 < 1e-9, "{d69:.3e} -> {d912:.3e}");
}

#[test]
fn no_quench_evolution_with_phonon_matches_lehmann() {
    // with a phonon-coupled impurity and H(t) = h0 the explicit
    // unitary evolution must reproduce the equilibrium Lehmann
    // correlators exactly
    let hs = build(1, SectorClass::SpinResolved);
    let (omega, lam, nph) = (0.8f64, 0.5, 12usize);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![3.0; 22],
        eps_up: vec![0.0; 22],
        eps_do: vec![0.0; 22],
    };
    let phonon = PhononSpec {
        nph,
        omega,
        couplings: vec![PhononCoupling {
            ops: DOCC.to_vec(),
            lambda: vec![lam; 22],
        }],
    };
    let h = hamiltonian_at_phonon(&ham, &hs, &[], &[], -1, &phonon);
    let ev = EdEvolution::build_quench_with_layout(&h, &h, 20, 0.05, BETA, &[0, 1], 2);
    let ed = EdReference::build_with_phonon(&ham, &hs, &[], &[], BETA, Some(&phonon));
    for m in [0usize, 1] {
        for (n, np) in [(5usize, 0usize), (20, 3), (20, 0), (17, 16)] {
            let t = (n - np) as f64 * 0.05;
            for (a, b) in [
                (ev.greens_gtr(m, n, np), ed.greens_gtr(m, t)),
                (ev.greens_les(m, n, np), ed.greens_les(m, t)),
                (ev.greens_ret(m, n, np), ed.greens_ret(m, t)),
            ] {
                let d = a - b;
                assert!(
                    (d * d.conj()).re < 1e-18,
                    "mode {m} ({n},{np}): {a:?} vs {b:?}"
                );
            }
        }
    }
}

#[test]
fn evolution_anticommutator_with_phonon_quench() {
    // a lambda quench 0.5 -> 0.8 with the phonon: the canonical
    // identity G^>(t,t) - G^<(t,t) = -i survives the evolution
    let hs = build(1, SectorClass::SpinResolved);
    let mut lambda = vec![0.8f64; 22];
    lambda[0] = 0.5;
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![3.0; 22],
        eps_up: vec![0.0; 22],
        eps_do: vec![0.0; 22],
    };
    let phonon = PhononSpec {
        nph: 12,
        omega: 0.8,
        couplings: vec![PhononCoupling {
            ops: DOCC.to_vec(),
            lambda,
        }],
    };
    let h0 = hamiltonian_at_phonon(&ham, &hs, &[], &[], -1, &phonon);
    let h1 = hamiltonian_at_phonon(&ham, &hs, &[], &[], 0, &phonon);
    // doublon state (bits 0, 1) <-> one phonon: the lambda sqrt(1)
    // coupling element
    assert_ne!(h0.get(3, 7), h1.get(3, 7));
    let ev = EdEvolution::build_quench_with_layout(&h0, &h1, 25, 0.06, BETA, &[0, 1], 2);
    for m in [0usize, 1] {
        for n in [0usize, 9, 25] {
            let d = ev.greens_gtr(m, n, n) - ev.greens_les(m, n, n) + Complex::new(0.0, 1.0);
            assert!((d * d.conj()).re < 1e-20, "mode {m} n {n}: {d:?}");
        }
    }
}

#[test]
fn spectral_function_atomic_two_peaks() {
    // Half-filled atomic limit (eps = mu = 0): the exact A(omega)
    // is 1/2 delta(omega + U/2) + 1/2 delta(omega - U/2), broadened
    // by eta. Validates the Lehmann weights and the peak signs.
    let hs = build(1, SectorClass::SpinResolved);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![2.0; 2],
        eps_up: vec![0.0; 2],
        eps_do: vec![0.0; 2],
    };
    let ed = EdReference::build(&ham, &hs, &[], &[], 5.0);
    let eta = 0.05;
    let omega = crate::spectral::omega_grid(3.0, 301);
    let a = ed.spectral_function(0, &omega, eta);
    let lor = |x: f64, e: f64| eta / (std::f64::consts::PI * ((x - e).powi(2) + eta * eta));
    let mut worst = 0.0f64;
    for (&om, &v) in omega.iter().zip(&a) {
        worst = worst.max((v - 0.5 * (lor(om, -1.0) + lor(om, 1.0))).abs());
    }
    println!("atomic ED spectral function: worst {worst:.3e}");
    assert!(worst < 1e-12, "atomic ED A(omega) mismatch: {worst:.3e}");
}

/// The density strings `n_up`, `n_dn` and the spin-flip strings
/// `S_+ = c^dag_up c_dn`, `S_- = c^dag_dn c_up` of the single band.
const N_UP: [(usize, bool); 2] = [(0, true), (0, false)];
const N_DN: [(usize, bool); 2] = [(1, true), (1, false)];
const S_PLUS: [(usize, bool); 2] = [(0, true), (1, false)];
const S_MINUS: [(usize, bool); 2] = [(1, true), (0, false)];

#[test]
fn correlator_tau_matches_greens_tau_and_the_expectations() {
    // single-band dimer with the phonon coupled to the total density:
    // the Lehmann correlator of c and c^dag is minus the Matsubara
    // Green's function; at tau = 0 the correlator is the expectation
    // of the product, also for the off-diagonal spin-flip strings; a
    // diagonal operator obeys the KMS symmetry
    let hs = build(1, SectorClass::SpinResolved);
    let ham = singleband_ham(0.3, 2);
    let phonon = PhononSpec {
        nph: 6,
        omega: 1.0,
        couplings: vec![
            PhononCoupling {
                ops: N_UP.to_vec(),
                lambda: vec![0.4; 2],
            },
            PhononCoupling {
                ops: N_DN.to_vec(),
                lambda: vec![0.4; 2],
            },
        ],
    };
    let ed = EdReference::build_with_phonon(&ham, &hs, &dimer_bath(), &[], BETA, Some(&phonon));
    let taus: Vec<f64> = (0..=16).map(|i| BETA * i as f64 / 16.0).collect();
    let mut worst = 0.0f64;
    let one = Complex::ONE;
    for mode in [0usize, 1] {
        let (c, cdag) = ([(one, vec![(mode, false)])], [(one, vec![(mode, true)])]);
        for (tau, got) in taus.iter().zip(&ed.correlator_tau(&c, &cdag, &taus)) {
            worst = worst.max((got.re + ed.greens_tau(mode, *tau)).abs());
        }
    }
    let n = [(one, N_UP.to_vec()), (one, N_DN.to_vec())];
    let chi = ed.correlator_tau(&n, &n, &taus);
    // <(n_up + n_dn)^2> = <n_up> + <n_dn> + 2 <n_up n_dn>
    let want = ed.expectation(&N_UP)
        + ed.expectation(&N_DN)
        + Complex::new(2.0, 0.0) * ed.expectation(&DOCC);
    worst = worst.max((chi[0] - want).abs());
    for i in 0..taus.len() {
        worst = worst.max((chi[i] - chi[taus.len() - 1 - i]).abs());
    }
    let flip = ed.correlator_tau(&[(one, S_PLUS.to_vec())], &[(one, S_MINUS.to_vec())], &taus);
    // S_+ S_- = n_up (1 - n_dn)
    worst = worst.max((flip[0] - (ed.expectation(&N_UP) - ed.expectation(&DOCC))).abs());
    println!("ED Lehmann correlator: worst {worst:.3e}");
    assert!(worst < 1e-13, "Lehmann correlator mismatch: {worst:.3e}");
}

/// The strings `n_up + n_dn`, `S_z`, `S_+` and `S_-` of the single
/// band as weighted sums of operator strings.
fn even_strings() -> [Vec<(Complex, Vec<(usize, bool)>)>; 4] {
    [
        vec![(Complex::ONE, N_UP.to_vec()), (Complex::ONE, N_DN.to_vec())],
        vec![
            (Complex::new(0.5, 0.0), N_UP.to_vec()),
            (Complex::new(-0.5, 0.0), N_DN.to_vec()),
        ],
        vec![(Complex::ONE, S_PLUS.to_vec())],
        vec![(Complex::ONE, S_MINUS.to_vec())],
    ]
}

#[test]
fn tracked_annihilation_and_creation_reproduce_the_greens_functions() {
    // the pair (c, c^dag) of every mode tracked as operators is
    // the Green's function of the mode, at every step of the quench
    let hs = build(2, SectorClass::SpinResolved);
    let h0 = hamiltonian_at(&twoband_ham(2.0, 0.4, 0.8, 8), &hs, &dimer_bath(), &[], -1);
    let h1 = hamiltonian_at(&twoband_ham(3.0, 0.4, 0.8, 8), &hs, &dimer_bath(), &[], -1);
    let modes = [0usize, 1, 2, 3];
    let ops: Vec<Vec<(Complex, Vec<(usize, bool)>)>> = modes
        .iter()
        .flat_map(|&m| {
            [
                vec![(Complex::ONE, vec![(m, false)])],
                vec![(Complex::ONE, vec![(m, true)])],
            ]
        })
        .collect();
    let ev = EdEvolution::build_quench_tracking(&h0, &h1, 25, 0.06, BETA, &modes, &ops);
    let plain = EdEvolution::build_quench(&h0, &h1, 25, 0.06, BETA, &modes);
    assert_eq!(ev.noperators(), 2 * modes.len());
    assert_eq!(ev.ntimes(), plain.ntimes());
    let mut worst = 0.0f64;
    for (k, &m) in modes.iter().enumerate() {
        let (c, cdag) = (2 * k, 2 * k + 1);
        for (n, np) in [(0usize, 0usize), (9, 0), (25, 12), (20, 7)] {
            worst =
                worst.max((ev.correlator_gtr(c, cdag, n, np) - plain.greens_gtr(m, n, np)).abs());
            // the lesser entry at `(np, n)`: the creation operator
            // at the later time
            worst =
                worst.max((ev.correlator_les(c, cdag, n, np) - plain.greens_les(m, np, n)).abs());
        }
    }
    println!("ED tracked (c, c^dag) against the Green's functions: worst {worst:.3e}");
    assert!(worst < 1e-13, "tracked Green's functions: {worst:.3e}");
}

#[test]
fn tracked_even_correlators_without_a_quench_match_lehmann() {
    // H(t) = h0: at equal times the greater component of an even
    // pair is i times the expectation of the product `X_a X_b` and
    // the lesser one i times that of `X_b X_a` (the Lehmann
    // correlators at tau = 0; they differ for the two spin flips:
    // the bath lifts the spin symmetry), and both components depend
    // on the time difference alone
    let hs = build(1, SectorClass::SpinResolved);
    let ham = singleband_ham(2.0, 2);
    let bath = dimer_bath();
    let h = hamiltonian_at(&ham, &hs, &bath, &[], -1);
    let ed = EdReference::build(&ham, &hs, &bath, &[], BETA);
    let ops = even_strings();
    let ev = EdEvolution::build_quench_tracking(&h, &h, 20, 0.05, BETA, &[0, 1], &ops);
    let i = Complex::new(0.0, 1.0);
    let mut worst = 0.0f64;
    for a in 0..ops.len() {
        for b in 0..ops.len() {
            let (ab, ba) = (
                ed.correlator_tau(&ops[a], &ops[b], &[0.0])[0],
                ed.correlator_tau(&ops[b], &ops[a], &[0.0])[0],
            );
            for t in [0usize, 7, 20] {
                worst = worst.max((ev.correlator_gtr(a, b, t, t) - i * ab).abs());
                worst = worst.max((ev.correlator_les(a, b, t, t) - i * ba).abs());
            }
            for (n, np) in [(12usize, 2usize), (20, 4), (9, 8)] {
                worst = worst.max(
                    (ev.correlator_gtr(a, b, n, np) - ev.correlator_gtr(a, b, n - 2, np - 2)).abs(),
                );
                worst = worst.max(
                    (ev.correlator_les(a, b, n, np) - ev.correlator_les(a, b, n - 2, np - 2)).abs(),
                );
            }
        }
    }
    println!("ED tracked even correlators without a quench: worst {worst:.3e}");
    assert!(worst < 1e-12, "tracked even correlators: {worst:.3e}");
}

#[test]
#[should_panic(expected = "share one fermion parity")]
fn tracked_correlators_refuse_a_pair_of_both_parities() {
    let hs = build(1, SectorClass::SpinResolved);
    let h = hamiltonian_at(&singleband_ham(2.0, 2), &hs, &dimer_bath(), &[], -1);
    let ops = [
        vec![(Complex::ONE, N_UP.to_vec())],
        vec![(Complex::ONE, vec![(0, false)])],
    ];
    let ev = EdEvolution::build_quench_tracking(&h, &h, 4, 0.05, BETA, &[], &ops);
    let _ = ev.correlator_gtr(0, 1, 1, 0);
}
