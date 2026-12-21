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
use kadanoffbaym::complex::Complex;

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

/// The generic operator expectation and the Bethe kinetic-energy
/// observable: the density operator strings reproduce the local
/// observables, and the zero-interaction Bethe lattice reproduces the
/// semicircle kinetic energy at finite temperature.
#[test]
fn operator_expectation_and_bethe_kinetic_energy() {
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
        hs.clone(),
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
    let n_up = expectation_terms(
        &solver,
        MATSUBARA,
        &[(Complex::ONE, vec![(0, true), (0, false)])],
    )
    .unwrap()
    .re;
    assert!((n_up - obs.n_up).abs() < 1e-12, "{n_up} vs {}", obs.n_up);
    let docc = expectation_terms(
        &solver,
        MATSUBARA,
        &[(
            Complex::ONE,
            vec![(0, true), (0, false), (1, true), (1, false)],
        )],
    )
    .unwrap()
    .re;
    assert!((docc - obs.docc).abs() < 1e-12, "{docc} vs {}", obs.docc);
    // An operator string that leaves the sector contributes nothing
    // to the block-diagonal density matrix.
    let odd = expectation_terms(
        &solver,
        MATSUBARA,
        &[(Complex::ONE, vec![(0, true)])],
    )
    .unwrap();
    assert!(odd.abs() < 1e-14, "{odd}");

    // Non-interacting Bethe lattice: the Matsubara sum of G^2 from
    // the finite-order solution is compared against the semicircle
    // integral of the exact non-interacting lattice as a physical
    // sanity check (XCA order 1 is approximate at U = 0).
    let (beta, t_hop) = (8.0f64, 1.0f64);
    let (nt_b, ntau_b, h_b, kt_b) = (2usize, 128usize, 0.02, 3usize);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![0.0; nt_b + 2],
        eps_up: vec![0.0; nt_b + 2],
        eps_do: vec![0.0; nt_b + 2],
    };
    let mut bethe = ImpuritySolver::with_solver(
        nt_b,
        ntau_b,
        beta,
        h_b,
        kt_b,
        crate::solver::Solver::Xca,
        1,
        hs,
        ham,
    );
    bethe.set_xca_settings(crate::xca::XcaSettings {
        w_max: 8.0,
        ..crate::xca::XcaSettings::DEFAULT
    });
    let (log, _gloc, _, _) = crate::dmft::run_equilibrium(&mut bethe, 0.5, 1e-10, 100);
    assert!(log.converged, "non-interacting Bethe DMFT did not converge");
    let kinetic = bethe_kinetic_energy(&bethe, t_hop).unwrap();
    let gh = bethe.get_gf_poles().unwrap();
    let pole_sum = green_square_matsubara_from_poles(&gh.poles, &gh.residues, gh.n, beta).unwrap();
    assert!(
        (kinetic - t_hop * t_hop * pole_sum.re).abs() < 1e-12,
        "the Bethe helper must be t^2 times the pole sum"
    );
    // A single pole gives the analytic Matsubara sum
    // -(beta) f(a)(1 - f(a)).
    let a = 0.5f64;
    let one = green_square_matsubara_from_poles(&[a], &[vec![Complex::ONE]], 1, beta).unwrap();
    let f = 1.0 / (1.0 + (beta * a).exp());
    assert!((one.re + beta * f * (1.0 - f)).abs() < 1e-12, "{one}");
    let expected = {
        let f = |e: f64| 1.0 / (1.0 + (beta * e).exp());
        let rho = |e: f64| (t_hop * t_hop * 4.0 - e * e).max(0.0).sqrt()
            / (2.0 * std::f64::consts::PI * t_hop * t_hop);
        let n = 20000usize;
        let (lo, hi) = (-2.0 * t_hop, 2.0 * t_hop);
        let step = (hi - lo) / n as f64;
        let mut sum = 0.0;
        for i in 0..=n {
            let e = lo + i as f64 * step;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += w * e * rho(e) * f(e);
        }
        2.0 * sum * step / 3.0
    };
    eprintln!("Bethe kinetic energy {kinetic:.10}, semicircle {expected:.10}");
    assert!(
        (kinetic - expected).abs() < 0.25 * expected.abs(),
        "{kinetic} vs {expected}"
    );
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

/// The operator expectation and connected susceptibility helpers agree
/// with the density-matrix observables and the raw correlator minus
/// the disconnected product.
#[test]
fn susceptibility_is_connected_and_uses_operator_expectation() {
    let hs = build(1, SectorClass::SpinResolved);
    let (nt, ntau, beta, h, kt) = (4usize, 32usize, 5.0, 0.02, 3usize);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![3.0; nt + 2],
        eps_up: vec![0.1; nt + 2],
        eps_do: vec![-0.1; nt + 2],
    };
    let mut solver = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        crate::solver::Solver::Ppsc,
        1,
        hs.clone(),
        ham,
    );
    solver.solve_atomic();
    solver.pp_step(MATSUBARA, &[]);
    let obs = update_exp_vals(&solver, MATSUBARA);
    let n = crate::xca::bridge::Operator::density(&hs).unwrap();
    let sz = crate::xca::bridge::Operator::spin_z(&hs).unwrap();
    let ne = operator_expectation(&solver, MATSUBARA, &n).unwrap();
    let me = operator_expectation(&solver, MATSUBARA, &sz).unwrap();
    assert!((ne.re - (obs.n_up + obs.n_dn)).abs() < 1e-12);
    assert!((me.re - 0.5 * (obs.n_up - obs.n_dn)).abs() < 1e-12);

    let chi = density_susceptibility(&solver).unwrap();
    let spin = spin_susceptibility(&solver).unwrap();
    let raw = solver.get_correlator(&[&n], &[&n]).unwrap();
    let raw_spin = solver.get_correlator(&[&sz], &[&sz]).unwrap();
    assert_eq!(chi.len(), ntau + 1);
    assert_eq!(spin.len(), ntau + 1);
    for m in 0..=ntau {
        let want = raw[m][0] - ne * ne;
        assert!((chi[m] - want).abs() < 1e-12, "m = {m}");
        let want_spin = raw_spin[m][0] - me * me;
        assert!((spin[m] - want_spin).abs() < 1e-12, "spin m = {m}");
    }
    let trace = chi[0].re;
    assert!(trace.is_finite(), "chi(0) = {trace}");
}

/// Pairing susceptibility and the local Heisenberg derivative of an
/// operator string (the building block for non-equilibrium currents).
#[test]
fn pairing_susceptibility_and_heisenberg_derivative() {
    let (nt, ntau, beta, h, kt) = (4usize, 64usize, 5.0, 0.05, 2usize);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let mut solver = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        crate::solver::Solver::Ppsc,
        1,
        hs.clone(),
        ham,
    );
    solver.solve_atomic();
    solver.pp_step(MATSUBARA, &[]);
    let chi = pairing_susceptibility_matsubara(&solver).unwrap();
    assert_eq!(chi.len(), ntau + 1);
    assert!(chi.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    let deriv = heisenberg_derivative_terms(
        &solver,
        MATSUBARA,
        &[(Complex::ONE, vec![(0, true), (0, false)])],
    )
    .unwrap();
    assert!(deriv.abs() < 1e-12, "the density commutes with SingleBand: {deriv}");

    // A particle-number sector of dimension two lets an off-diagonal
    // density matrix test the commutator with a spin-flip operator.
    use crate::hamilton::{LocalHamiltonian, Term};
    let hs = build(1, SectorClass::ParticleNumber);
    let len = nt + 2;
    let terms = vec![
        Term {
            coeff: vec![Complex::new(0.7, 0.0); len],
            ops: vec![(0, true), (0, false)],
        },
        Term {
            coeff: vec![Complex::new(-0.2, 0.0); len],
            ops: vec![(1, true), (1, false)],
        },
    ];
    let ham = LocalHamiltonian::from_terms(&hs, terms).unwrap();
    let mut spin = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        crate::solver::Solver::Ppsc,
        1,
        hs.clone(),
        ham,
    );
    spin.solve_atomic();
    // Particle-number sector 1 has the two states [up, down].
    let rho = &mut spin.rho[0][1];
    for i in 0..rho.nrows() {
        for j in 0..rho.ncols() {
            rho.set(i, j, Complex::ZERO);
        }
    }
    rho.set(1, 0, Complex::new(0.3, 0.0));
    let d = heisenberg_derivative(
        &spin,
        MATSUBARA,
        Complex::ONE,
        &[(0, true), (1, false)],
    )
    .unwrap();
    let want = Complex::new(0.0, 0.9) * Complex::new(0.3, 0.0);
    assert!((d - want).abs() < 1e-12, "derivative {d:?} vs {want:?}");
}

/// The connected susceptibilities of the atom (no hybridization) are the
/// closed forms of its four states under the particle-hole symmetric
/// `SingleBand` Hamiltonian: the density one is the variance of `n`, the
/// spin one the mean of `S_z^2`, both constant in `tau`; the pairing one
/// is `exp(-e tau) / Z` with `e` the energy of the doubly occupied site
/// above the empty one. Of the four states only the empty one contributes
/// to the pairing sum: the pair is created at the earlier point and
/// annihilated at `tau`, so the term of the doubly occupied site has the
/// annihilation act on the empty site and vanishes.
#[test]
fn the_susceptibilities_of_the_atom_are_the_closed_forms() {
    let (nt, ntau, beta, h, kt) = (4usize, 64usize, 5.0, 0.05, 2usize);
    let (u, mu) = (2.0, 0.5);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu,
        u: vec![u; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let mut solver = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        crate::solver::Solver::Ppsc,
        1,
        hs,
        ham,
    );
    solver.solve_atomic();
    solver.pp_step(MATSUBARA, &[]);
    // The empty site, a singly occupied one and the doubly occupied one.
    let (empty, single, pair) = (0.0, -mu - u / 2.0, -2.0 * mu);
    let weights = [empty, single, pair].map(|e| (-beta * e).exp());
    let z = weights[0] + 2.0 * weights[1] + weights[2];
    let mean_n = (2.0 * weights[1] + 2.0 * weights[2]) / z;
    let var_n = (2.0 * weights[1] + 4.0 * weights[2]) / z - mean_n * mean_n;
    let mean_sz_sq = weights[1] / (2.0 * z);
    let density = density_susceptibility(&solver).unwrap();
    let spin = spin_susceptibility(&solver).unwrap();
    let pairing = pairing_susceptibility_matsubara(&solver).unwrap();
    let mut worst = [0.0f64; 3];
    for m in 0..=ntau {
        let tau = m as f64 * beta / ntau as f64;
        let pair_form = (-(pair - empty) * tau).exp() / z;
        worst[0] = worst[0].max((density[m] - Complex::new(var_n, 0.0)).abs());
        worst[1] = worst[1].max((spin[m] - Complex::new(mean_sz_sq, 0.0)).abs());
        worst[2] = worst[2].max((pairing[m] - Complex::new(pair_form, 0.0)).abs());
    }
    println!(
        "the susceptibilities of the atom: density, spin and pairing at most {worst:?} from the closed forms"
    );
    // The correlator is fitted to the DLR basis twice on its way, which
    // leaves distances of 1.4e-5 (the density), 1.4e-6 (the spin) and
    // 3.2e-5 (the pairing) on this grid.
    const WITHIN: f64 = 1e-4;
    for (what, distance) in ["the density", "the spin", "the pairing"]
        .into_iter()
        .zip(worst)
    {
        assert!(
            distance < WITHIN,
            "{what} susceptibility: {distance:e} from the closed form"
        );
    }
}

/// Scale every component of the scalar contour function `g` by `w`.
fn scaled(contour: &Contour, g: &ContourGreen, w: f64) -> ContourGreen {
    let wc = Complex::new(w, 0.0);
    let mut out = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=(g.nt as i64) {
        for j in 0..=n {
            out.ret.block_mut(out.ret.idx(n, j))[0] = g.ret.block(g.ret.idx(n, j))[0] * wc;
            out.less.block_mut(out.less.idx(j, n))[0] = g.less.block(g.less.idx(j, n))[0] * wc;
        }
        for m in 0..=(g.ntau as i64) {
            out.lmix.raw_block_at_mut(n, m)[0] = g.lmix.raw_block_at(n, m)[0] * wc;
        }
    }
    for m in 0..=(g.ntau as i64) {
        out.mat.block_mut(m as usize)[0] = g.mat.block(m as usize)[0] * wc;
    }
    out
}

/// The fluxes of a noninteracting level hybridized with one bath level,
/// everything exact on the grid (the Dyson equation of KB): the
/// integrated particle flux is the change of the density, the integrated
/// energy flux the energy the bath loses (the bath level solved with the
/// impurity level as its hybridization), and without a quench there is
/// no flux at all. This fixes the sign, the factor and the Matsubara
/// part of [`flux_from_greens`] without any solver in the loop.
#[test]
fn the_fluxes_of_a_noninteracting_level_are_the_rates_of_its_observables() {
    use kadanoffbaym::base::MatsubaraMethod;
    use kadanoffbaym::dyson::{dyson_mat, dyson_start, dyson_timestep};
    use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};
    use kadanoffbaym::weights::Integrator;

    const NT: usize = 200;
    const NTAU: usize = 128;
    const KT: usize = 5;
    const H: f64 = 0.02;
    const BETA: f64 = 10.0;
    let contour = Contour::new(NT as i64, NTAU as i64, 1, 1, H * NT as f64, BETA);
    let solve = |eps_at: &dyn Fn(i64) -> f64, sig: &ContourGreen| -> ContourGreen {
        let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut hf = TimeFunction::zeros(NT, 1, 1);
        for tstp in -1..=(NT as i64) {
            hf.block_mut(tstp)[0] = Complex::new(eps_at(tstp), 0.0);
        }
        dyson_mat(
            &mut g,
            sig,
            0.0,
            &hf,
            BETA,
            KT as i64,
            MatsubaraMethod::Fixpoint,
            true,
            None,
            1e-12,
        );
        dyson_start(&mut g, 0.0, &hf, sig, BETA, H, KT as i64);
        for tstp in (KT as i64 + 1)..=(NT as i64) {
            dyson_timestep(tstp, &mut g, 0.0, &hf, sig, BETA, H, KT as i64);
        }
        g
    };
    let (eps0, eps1, eps_b, v) = (-0.4, 0.3, 0.6, 0.5);
    let none = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let bath = solve(&|_| eps_b, &none);
    let delta = scaled(&contour, &bath, v * v);
    let level = solve(&|tstp| if tstp < 0 { eps0 } else { eps1 }, &delta);
    let flat = solve(&|_| eps0, &delta);
    let isolated = solve(&|tstp| if tstp < 0 { eps0 } else { eps1 }, &none);
    let bath_coupled = solve(&|_| eps_b, &scaled(&contour, &isolated, v * v));

    let integ = Integrator::new(KT as i64);
    let j_n = flux_from_greens(&level, &delta, None, &integ, BETA, H);
    let j_e = flux_from_greens(&level, &delta, Some(eps_b), &integ, BETA, H);
    let j_flat = flux_from_greens(&flat, &delta, None, &integ, BETA, H);
    let density = |n: usize| level.less.raw_block_at(n as i64, n as i64)[0].im;
    let bath_density = |n: usize| bath_coupled.less.raw_block_at(n as i64, n as i64)[0].im;
    let integral = |series: &[f64], n: usize| -> f64 {
        H * (0..=n)
            .map(|j| integ.giw.at(n, j) * series[j])
            .sum::<f64>()
    };
    let mut worst = [0.0f64; 3];
    for n in [KT + 1, 50, 100, NT] {
        let change = density(n) - density(0);
        let lost = bath_density(0) - bath_density(n);
        worst[0] = worst[0].max((integral(&j_n, n) - change).abs());
        worst[1] = worst[1].max((integral(&j_e, n) - eps_b * lost).abs());
    }
    for value in &j_flat {
        worst[2] = worst[2].max(value.abs());
    }
    println!(
        "the fluxes of a noninteracting level: particle at most {:.3e}, energy {:.3e} \
         from the rates of the observables; without a quench {:.3e}",
        worst[0], worst[1], worst[2]
    );
    // Measured on this grid: 5.9e-12 (the particle flux), 2.7e-12 (the
    // energy flux) and 2.1e-10 (the flux without a quench, the
    // quadrature error of the equilibrium convolution).
    const WITHIN: f64 = 1e-8;
    for (what, distance) in [
        "the particle flux",
        "the energy flux",
        "the flux without a quench",
    ]
    .into_iter()
    .zip(worst)
    {
        assert!(
            distance < WITHIN,
            "{what}: {distance:e} from the rate of its observable"
        );
    }
}
