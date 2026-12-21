// Project : nQIST
// File    : tests/units/solver/tests.rs
// Purpose : the `tests` module of `src/solver.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hamilton::LocalHamiltonian::SingleBand;
use crate::xca::XcaSettings;

/// The diagnostic switches act in debug builds only: a switch that
/// is set changes nothing in a release run.
#[test]
fn diagnostic_switches_act_in_debug_builds_only() {
    assert!(!diagnostic_switch_in_force(true, false));
    assert!(diagnostic_switch_in_force(true, true));
    assert!(!diagnostic_switch_in_force(false, true));
    assert!(!diagnostic_switch_in_force(false, false));
}
use crate::hilbert::{SectorClass, build};

/// Small benchmark-like solver: same beta, U0, mu, eps as the
/// reference case; the atomic limit is independent of nt/ntau.
fn bench_solver(nt: usize, ntau: usize, kt: usize) -> ImpuritySolver {
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![3.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    ImpuritySolver::new(nt, ntau, 5.0, 0.02, kt, 1, hs, ham)
}

/// The real-time two-time correlators
/// ([`ImpuritySolver::get_correlator_tstp`]) refuse what they cannot
/// compute, before anything is evaluated: lists of different lengths,
/// a step off the real-time axis, and a pair of both fermion parities.
#[test]
fn correlator_tstp_refuses_what_it_cannot_compute() {
    use crate::xca::bridge::Operator;
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![3.0; 8],
        eps_up: vec![0.0; 8],
        eps_do: vec![0.0; 8],
    };
    let n_up = Operator::number(&hs, 0, 0).unwrap();
    let n_dn = Operator::number(&hs, 0, 1).unwrap();
    let c_up = Operator::from_terms(&hs, &[(Complex::ONE, vec![(0, false)])]).unwrap();
    let xca = ImpuritySolver::with_solver(6, 64, 5.0, 0.02, 3, Solver::Xca, 1, hs.clone(), ham);
    let err = xca
        .get_correlator_tstp(&[&n_up], &[&n_dn, &n_up], 0, &[])
        .unwrap_err();
    assert!(err.contains("operators at the time tau against"), "{err}");
    let err = xca
        .get_correlator_tstp(&[&n_up], &[&n_dn], -1, &[])
        .unwrap_err();
    assert!(err.contains("not on the real-time axis"), "{err}");
    let err = xca
        .get_correlator_tstp(&[&n_up], &[&c_up], 0, &[])
        .unwrap_err();
    assert!(
        err.contains("the operators must share one fermion parity"),
        "{err}"
    );
}

#[test]
fn solve_atomic_matches_reference_first_line() {
    // gate: digit-for-digit match with the first line of the
    // archived reference run.log (independent of nt/ntau)
    let mut solver = bench_solver(6, 32, 3);
    let line = solver.solve_atomic();
    let reference = include_str!("../../../data/ppsc/quench_u35/run.log");
    let first = reference.lines().next().expect("run.log not empty");
    assert_eq!(&line, first);
    // analytic anchor (eigenvalues {0, -1.5, -1.5, 0}, beta = 5)
    let analytic = -1.5 - (2.0 + 2.0 * (-7.5f64).exp()).ln() / 5.0;
    assert!((solver.pp_mu - analytic).abs() < 1e-12);
}

#[test]
fn solve_atomic_mat_fill_clean_grid() {
    // sector 2 (single up, E = -1.5): mat[m] = -exp(-dtau m (E - pp_mu))
    // on the clean grid dtau = beta/ntau, m = 0..=ntau (the C++
    // reference fills the full Matsubara axis, including mat[ntau])
    let ntau = 32;
    let mut solver = bench_solver(6, ntau, 3);
    solver.solve_atomic();
    let dtau = 5.0 / ntau as f64;
    let e = -1.5;
    for m in 0..=ntau {
        let want = -((-dtau) * m as f64 * (e - solver.pp_mu)).exp();
        let got = solver.pp_g[2].mat.block(m)[0].re;
        assert!((got - want).abs() < 1e-14, "m = {m}: {got} vs {want}");
    }
    // mat[ntau] carries the full beta Boltzmann weight
    let want = -((-5.0) * (e - solver.pp_mu)).exp();
    assert!((solver.pp_g[2].mat.block(ntau)[0].re - want).abs() < 1e-14);
    // mat[0] = -1 in every sector (V diag(-1) V^dag = -1)
    for s in 0..4 {
        let d = solver.pp_g[s].size1;
        for i in 0..d {
            assert_eq!(
                solver.pp_g[s].mat.block(0)[i * (d + 1)],
                Complex::new(-1.0, 0.0)
            );
        }
    }
}

#[test]
fn normalize_rescales_mat_and_shifts_pp_mu() {
    // hand-set Matsubara components: single sector value c = -2
    let ntau = 16;
    let mut solver = bench_solver(4, ntau, 3);
    for s in 0..solver.hs.ns() {
        let d = solver.pp_g[s].size1;
        for m in 0..=ntau {
            for i in 0..d {
                solver.pp_g[s].mat.block_mut(m)[i * (d + 1)] = Complex::new(-2.0, 0.0);
            }
        }
    }
    // dens = sum_s tr(-mat[ntau]) = 4 sectors * 1 * 2 = 8
    let pp_mu_before = solver.pp_mu;
    let line = solver.normalize_ppgf();
    let dens: f64 = 8.0;
    let dlam = -dens.ln() / 5.0;
    let dtau = 5.0 / ntau as f64;
    assert_eq!(
        line,
        format!(
            "dens, pp_mu = 8, {}",
            crate::io::fmt_g6(pp_mu_before + dlam)
        )
    );
    assert!((solver.pp_mu - (pp_mu_before + dlam)).abs() < 1e-15);
    // mat[m] = -2 * exp(dlam * dtau * m) on the full axis m = 0..=ntau
    for m in 0..=ntau {
        let want = -2.0 * (dlam * dtau * m as f64).exp();
        assert!((solver.pp_g[2].mat.block(m)[0].re - want).abs() < 1e-14);
    }
    // post-normalization invariant: sum of traces of rho(-1) is 1
    solver.update_density_matrix(-1);
    let tr: f64 = solver.rho[0].iter().map(|m| m.trace().re).sum();
    assert!((tr - 1.0).abs() < 1e-12);
}

/// Every Matsubara normalization scheme leaves the normalized atomic
/// state alone, and the grid schemes of Ppsc and TCI agree with the
/// classic rescaling on a one-step dimer state.
#[test]
fn grid_normalization_schemes_agree() {
    use crate::dmft::set_bwd_from_fwd_mat;
    use crate::ppsc::nca::Hybridization;
    use kadanoffbaym::types::{Contour, ContourGreen, Sign};

    let schemes = [
        Normalization::Classic,
        Normalization::Root,
        Normalization::OdeRoot,
        Normalization::OdeClassic,
        Normalization::OdeGRoot,
        Normalization::OdeGClassic,
    ];
    for scheme in schemes {
        let mut solver = bench_solver(4, 32, 3);
        solver.solve_atomic();
        solver.normalization = scheme;
        let before_mu = solver.pp_mu;
        let before: Vec<Vec<Complex>> = solver
            .pp_g
            .iter()
            .map(|g| (0..=solver.ntau).flat_map(|m| g.mat.block(m).to_vec()).collect())
            .collect();
        let _ = solver.normalize_ppgf();
        assert!(
            (solver.pp_mu - before_mu).abs() < 1e-5,
            "{scheme:?}: pp_mu moved from {before_mu} to {}",
            solver.pp_mu
        );
        for (s, old) in before.iter().enumerate() {
            let now: Vec<Complex> = (0..=solver.ntau)
                .flat_map(|m| solver.pp_g[s].mat.block(m).to_vec())
                .collect();
            let worst = old
                .iter()
                .zip(&now)
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f64, f64::max);
            assert!(worst < 2e-3, "{scheme:?}, sector {s}: {worst:e}");
        }
    }

    let build = |scheme: Normalization, family: Solver| {
        let (nt, ntau, beta, h, kt) = (4usize, 32usize, 5.0, 0.02, 3);
        let hs = build(1, SectorClass::SpinResolved);
        let ham = SingleBand {
            mu: 0.0,
            u: vec![1.0; nt + 2],
            eps_up: vec![-1.0; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let fwd: Vec<Complex> = (0..=ntau)
            .map(|m| {
                Complex::new(
                    0.16 * crate::xca::grid::kernel(m as f64 / ntau as f64, 0.5 * beta),
                    0.0,
                )
            })
            .collect();
        let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for m in 0..=ntau {
            delta.mat.block_mut(m)[0] = fwd[m];
        }
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            1,
            hs.clone(),
            ham,
        );
        solver.normalization = scheme;
        solver.solve_atomic();
        let mut cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        set_bwd_from_fwd_mat(&mut cc, &delta);
        let ints = vec![
            Hybridization {
                delta: &delta,
                op_cre_fl: hs.flavor(0, 0, true),
                op_ann_fl: hs.flavor(0, 0, false),
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &cc,
                op_cre_fl: hs.flavor(0, 0, false),
                op_ann_fl: hs.flavor(0, 0, true),
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &delta,
                op_cre_fl: hs.flavor(0, 1, true),
                op_ann_fl: hs.flavor(0, 1, false),
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &cc,
                op_cre_fl: hs.flavor(0, 1, false),
                op_ann_fl: hs.flavor(0, 1, true),
                fermion: true,
                backward: true,
            },
        ];
        for _ in 0..8 {
            let _ = solver.pp_step(MATSUBARA, &ints);
        }
        solver
    };

    for family in [Solver::Ppsc, Solver::Tci] {
        let classic = build(Normalization::Classic, family);
        for scheme in schemes {
            let solver = build(scheme, family);
            let dg = classic
                .pp_g
                .iter()
                .zip(&solver.pp_g)
                .map(|(a, b)| {
                    (0..=classic.ntau)
                        .map(|m| {
                            a.mat
                                .block(m)
                                .iter()
                                .zip(b.mat.block(m))
                                .map(|(x, y)| (*x - *y).abs())
                                .fold(0.0f64, f64::max)
                        })
                        .fold(0.0f64, f64::max)
                })
                .fold(0.0f64, f64::max);
            assert!(
                dg < 5e-3,
                "{family:?} {scheme:?} against classic: {dg:e}"
            );
            let dens: f64 = solver
                .pp_g
                .iter()
                .map(|g| {
                    let d = g.size1;
                    -(0..d)
                        .map(|i| g.mat.block(solver.ntau)[i * d + i].re)
                        .sum::<f64>()
                })
                .sum();
            assert!(
                (dens - 1.0).abs() < 1e-7,
                "{family:?} {scheme:?}: dens {dens}"
            );
        }
    }
}

/// The TCI solver exposes typed errors and the cumulative Form S report.
#[test]
fn tci_typed_errors_and_report_are_exposed() {
    use crate::ppsc::nca::Hybridization;
    use crate::tci::TciError;
    use kadanoffbaym::types::{Contour, ContourGreen, Sign};

    let (nt, ntau, beta, h, kt) = (2usize, 16usize, 5.0, 0.02, 3);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![1.0; nt + 2],
        eps_up: vec![-1.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=ntau {
        delta.mat.block_mut(m)[0] = Complex::new(
            0.04 * crate::xca::grid::kernel(m as f64 / ntau as f64, 0.5 * beta),
            0.0,
        );
    }
    let forward = |spin: usize, hs: &crate::hilbert::HilbertSpace| Hybridization {
        delta: &delta,
        op_cre_fl: hs.flavor(0, spin, true),
        op_ann_fl: hs.flavor(0, spin, false),
        fermion: true,
        backward: false,
    };
    let build_tci = || {
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Solver::Tci,
            2,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        solver
    };
    let mut solver = build_tci();
    let ints = vec![forward(0, &hs), forward(1, &hs)];
    solver
        .try_update_sigma_tci(MATSUBARA, &ints)
        .expect("the typed TCI self-energy step");
    let report = solver.tci_report();
    assert!(report.integrals > 0, "no Form S integral was recorded");
    assert!(report.max_rank > 0, "the report has no rank");
    assert!(report.max_error.is_finite());
    assert!(report.last_termination.is_some());
    solver.reset_tci_report();
    assert_eq!(solver.tci_report().integrals, 0);

    let bosonic_delta = delta.clone();
    let bad = vec![Hybridization {
        delta: &bosonic_delta,
        op_cre_fl: hs.flavor(0, 0, true),
        op_ann_fl: hs.flavor(0, 0, false),
        fermion: false,
        backward: false,
    }];
    let err = solver
        .try_update_sigma_tci(MATSUBARA, &bad)
        .expect_err("a bosonic channel in pp_ints must fail");
    assert!(
        matches!(&err, TciError::BadInput(message) if message.contains("bosonic hybridization channel")),
        "{err:?}"
    );

    let mut ppsc = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        Solver::Ppsc,
        1,
        hs.clone(),
        ham,
    );
    let err = ppsc
        .try_update_sigma_tci(MATSUBARA, &[])
        .expect_err("the typed TCI entry must refuse another family");
    assert!(matches!(err, TciError::BadInput(_)), "{err:?}");
}

/// The multi-mode boson helper builds the summed propagator of the modes
/// and the explicit XCA equilibrium lines.
#[test]
fn boson_modes_are_summed_and_reach_the_xca_lines() {
    let mut solver = bench_solver(4, 32, 3);
    let modes = [(0.7f64, 0.09f64), (1.2f64, 0.04f64)];
    solver.set_boson_modes(&modes).expect("the two modes");
    let bath = solver.boson.as_ref().expect("the boson bath");
    let mut want = crate::boson::green_from_eps_phonon(
        solver.nt,
        solver.ntau,
        solver.beta,
        solver.h,
        modes[0].0,
    );
    crate::boson::scale_boson_propagator(&mut want, modes[0].1);
    let mut second = crate::boson::green_from_eps_phonon(
        solver.nt,
        solver.ntau,
        solver.beta,
        solver.h,
        modes[1].0,
    );
    crate::boson::scale_boson_propagator(&mut second, modes[1].1);
    crate::boson::add_boson_propagator(&mut want, &second);
    // The solver counts the boson vertex once and stores half of the sum.
    crate::boson::scale_boson_propagator(&mut want, 0.5);
    for m in 0..=solver.ntau {
        assert!(
            (bath.d0.mat.block(m)[0] - want.mat.block(m)[0]).abs() < 1e-12,
            "m = {m}"
        );
    }
    assert!(solver.xca_boson_lines.is_some());
    let lines = solver.xca_boson_lines.as_ref().unwrap();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0].poles.len(), 4);
    assert!(solver.set_boson_modes(&[]).is_err());
}

#[test]
fn density_matrix_branches() {
    // Matsubara branch: rho = -mat[ntau]
    let ntau = 8;
    let mut solver = bench_solver(4, ntau, 3);
    solver.pp_g[2]
        .mat
        .block_mut(ntau)
        .copy_from_slice(&[Complex::new(0.25, -0.5)]);
    solver.update_density_matrix(-1);
    assert_eq!(solver.rho[0][2].get(0, 0), Complex::new(-0.25, 0.5));
    // real-time branch: rho = i * sig * les(t, t); sector 2 has
    // Fermi sign (-1) -> rho = -i * les
    solver.pp_g[2]
        .less
        .raw_block_at_mut(2, 2)
        .copy_from_slice(&[Complex::new(1.0, 1.0)]);
    solver.update_density_matrix(2);
    assert_eq!(solver.rho[3][2].get(0, 0), Complex::new(1.0, -1.0));
    // Bose sector 0 (+1): rho = +i * les
    solver.pp_g[0]
        .less
        .raw_block_at_mut(2, 2)
        .copy_from_slice(&[Complex::new(1.0, 1.0)]);
    solver.update_density_matrix(2);
    assert_eq!(solver.rho[3][0].get(0, 0), Complex::new(-1.0, 1.0));
}

#[test]
fn set_t0_wiring_from_atomic_mat() {
    let mut solver = bench_solver(4, 16, 3);
    solver.solve_atomic();
    solver.set_t0();
    // pseudo-particle t0 map per sector: lmix(0,m) = i*sig*mat[ntau-m],
    // less(0,0) = lmix(0,0), ret(0,0) = i*mat[0] (no -less correction)
    for s in 0..solver.hs.ns() {
        let g = &solver.pp_g[s];
        let sig = Complex::new(0.0, g.sign.as_i64() as f64);
        for m in [0usize, 5, 16] {
            let want = sig * g.mat.block(g.ntau - m)[0];
            assert!(
                (g.lmix.raw_block_at(0, m as i64)[0] - want).abs() < 1e-14,
                "s={s} m={m}"
            );
        }
        assert_eq!(g.less.raw_block_at(0, 0)[0], g.lmix.raw_block_at(0, 0)[0]);
        assert_eq!(g.ret.raw_block_at(0, 0)[0], Complex::I * g.mat.block(0)[0]);
    }
}

#[test]
fn pp_step_matsubara_atomic_fixed_point() {
    // Zero self-energy: the Matsubara solve reproduces the atomic
    // Boltzmann form on the clean grid, and because the pp_mu of
    // solve_atomic satisfies sum_E exp(-beta (E - pp_mu)) = 1 as an
    // identity, the very first normalization is already at the
    // fixed point: dens = 1 exactly and pp_mu is unchanged (the
    // C++ reference prints "dens, pp_mu = 1, -1.63874" for
    // iteration 1 of the archived run.log).
    let nt = 6;
    // benchmark ntau: the dyson discretization error (~1e-13 here)
    // must stay below the identity tolerance
    let ntau = 250;
    let kt = 3;
    let mut solver = bench_solver(nt, ntau, kt);
    solver.solve_atomic();
    let pp_mu0 = solver.pp_mu;
    let line1 = solver.pp_step(-1, &[]).expect("matsubara line");
    assert_eq!(line1, "dens, pp_mu = 1, -1.63874");
    // dlam vanished: pp_mu is unchanged
    assert!((solver.pp_mu - pp_mu0).abs() < 1e-9);
    // total density matrix trace is exactly one after normalization
    let tr: f64 = solver.rho[0].iter().map(|m| m.trace().re).sum();
    assert!((tr - 1.0).abs() < 1e-12);

    // clean-grid Boltzmann form on the full Matsubara axis,
    // including the beta point m = ntau
    let dtau = 5.0 / ntau as f64;
    let e = -1.5;
    for m in [0usize, 1, 7, ntau - 1, ntau] {
        // mat[m] = -exp(-tau_m (E - pp_mu)), tau_m = dtau * m
        let exponent = -dtau * m as f64 * (e - solver.pp_mu);
        let want = -exponent.exp();
        let got = solver.pp_g[2].mat.block(m)[0].re;
        assert!((got - want).abs() < 1e-9, "m = {m}: {got} vs {want}");
    }

    // a second sweep stays at the fixed point
    let line2 = solver.pp_step(-1, &[]).expect("matsubara line");
    assert_eq!(line2, "dens, pp_mu = 1, -1.63874");
    assert!((solver.pp_mu - pp_mu0).abs() < 1e-9);
}

/// Real-time self-energy of `Solver::Xca` at order 3: beyond the
/// orders 1 and 2 it is the chain evaluator (`xca::chain`) of
/// the order-3 skeletons on the same propagators. The solvers at
/// orders 2 and 3 start from the same atomic propagators, so the
/// difference of their self-energies is the order-3 part alone.
#[test]
fn realtime_sigma_order3_is_the_chain_evaluator() {
    use kadanoffbaym::types::ContourGreen;

    // 32 imaginary points: the chain evaluator of order 3 needs a
    // grid that resolves the Matsubara components
    let (nt, ntau, beta, h, kt) = (8usize, 32usize, 5.0f64, 0.05f64, 3usize);
    let make = |order: usize| {
        ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Solver::Xca,
            order,
            build(1, SectorClass::SpinResolved),
            SingleBand {
                mu: 0.0,
                u: vec![0.0; nt + 2],
                eps_up: vec![-1.0; nt + 2],
                eps_do: vec![0.0; nt + 2],
            },
        )
    };

    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let dtau = beta / ntau as f64;
    let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
    let bath: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
    let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=nt as i64 {
        for j in 0..=n {
            let dt = h * (n - j) as f64;
            let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
            for &(v2, eps) in &bath {
                let e = (-Complex::I * eps * dt).exp();
                g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
            }
            d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
            d1.less.block_mut(d1.less.idx(j, n))[0] = l;
            d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
            d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
        }
        for m in 0..=ntau as i64 {
            let tau = dtau * m as f64;
            let mut tv = Complex::ZERO;
            for &(v2, eps) in &bath {
                let e = (-Complex::I * eps * h * n as f64).exp();
                tv += Complex::new(0.0, 1.0)
                    * v2
                    * (1.0 - fb(eps))
                    * e
                    * Complex::new((-eps * tau).exp(), 0.0);
            }
            d1.lmix.raw_block_at_mut(n, m)[0] = tv;
            d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
        }
    }
    for i in 0..=ntau {
        let t = dtau * i as f64;
        let mut val = Complex::ZERO;
        for &(v2, eps) in &bath {
            val += Complex::new(
                -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                0.0,
            );
        }
        d1.mat.block_mut(i)[0] = val;
    }
    for i in 0..=ntau {
        let fwd = d1.mat.block(ntau - i)[0];
        d1c.mat.block_mut(i)[0] = -fwd;
    }

    let hs = build(1, SectorClass::SpinResolved);
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    let pp_ints = [
        Hybridization {
            delta: &d1,
            op_cre_fl: cuc,
            op_ann_fl: cua,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d1c,
            op_cre_fl: cua,
            op_ann_fl: cuc,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: &d1,
            op_cre_fl: cdc,
            op_ann_fl: cda,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d1c,
            op_cre_fl: cda,
            op_ann_fl: cdc,
            fermion: true,
            backward: true,
        },
    ];

    let (mut s2, mut s3) = (make(2), make(3));
    assert!(matches!(s2.solver, Solver::Xca));
    assert!(matches!(s3.solver, Solver::Xca));
    // the blueprint constructor and `solve_atomic` fill the
    // Matsubara component only: the real-time rows of every
    // sector propagator are filled with the atomic form of the
    // sector (energy `e`, `n = exp(-beta (e - pp_mu))`)
    s2.solve_atomic();
    s3.solve_atomic();
    for s in 0..s3.hs.ns() {
        let h0 = s3.ham.sector_block(&s3.hs, s, -1);
        let de = h0.get(0, 0).re - s3.pp_mu;
        let n_s = (-beta * de).exp();
        for sol in [&mut s2, &mut s3] {
            for n in 0..=nt as i64 {
                for j in 0..=n {
                    let e = (-Complex::I * de * h * (n - j) as f64).exp();
                    sol.pp_g[s].ret.raw_block_at_mut(n, j)[0] =
                        Complex::new(0.0, -1.0) * (1.0 + n_s) * e;
                    sol.pp_g[s].less.raw_block_at_mut(j, n)[0] = Complex::new(0.0, 1.0) * n_s * e;
                }
                for m in 0..=ntau as i64 {
                    let e = (-Complex::I * de * h * n as f64).exp();
                    sol.pp_g[s].lmix.raw_block_at_mut(n, m)[0] = Complex::new(0.0, 1.0)
                        * (1.0 + n_s)
                        * e
                        * Complex::new((-de * dtau * m as f64).exp(), 0.0);
                }
            }
        }
    }
    let tstp = 6i64;
    s2.update_sigma(tstp, &pp_ints);
    s3.update_sigma(tstp, &pp_ints);

    // the order-3 part alone: the chain evaluator on the same
    // propagators, into fresh buffers
    let lines = crate::skeleton::lines(&pp_ints, None);
    let sks: Vec<crate::xca::chain::SigmaSkeleton<'_>> =
        crate::skeleton::sigma_m(&s3.hs, &lines, 3)
            .iter()
            .map(|d| crate::xca::chain::SigmaSkeleton::from_sigma_m(d, &s3.pp_g))
            .collect();
    let mut buf: Vec<PseudoGreen> = (0..s3.hs.ns())
        .map(|s| PseudoGreen::new(&contour, s3.hs.sectors[s].sig, Complex::ZERO))
        .collect();
    let integ = Integrator::new(kt as i64);
    let mut cache = crate::xca::arc::WeightCache::new(h, dtau);
    crate::xca::chain::add_sigma_tstp_chain(
        tstp,
        &sks,
        beta,
        kt as i64,
        &integ,
        &mut cache,
        s3.rt_twotime_tol,
        s3.rt_twotime_max_rank,
        &mut buf,
    );

    // the deviation is judged against the larger of the orders-1
    // and 2 part (cancelled in the difference) and the order-3
    // part itself: round-off of the accumulation
    let (mut worst, mut scale, mut scale12) = (0.0f64, 0.0f64, 0.0f64);
    let mut note = |a: Complex, b: Complex, s12: Complex| {
        assert!(
            a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite(),
            "{a:?} vs {b:?}"
        );
        scale = scale.max(b.abs());
        scale12 = scale12.max(s12.abs());
        worst = worst.max((a - b).abs());
    };
    for s in 0..s3.hs.ns() {
        for j in 0..=tstp {
            note(
                s3.pp_sigma[s].ret.raw_block_at(tstp, j)[0]
                    - s2.pp_sigma[s].ret.raw_block_at(tstp, j)[0],
                buf[s].ret.raw_block_at(tstp, j)[0],
                s2.pp_sigma[s].ret.raw_block_at(tstp, j)[0],
            );
            note(
                s3.pp_sigma[s].less.raw_block_at(j, tstp)[0]
                    - s2.pp_sigma[s].less.raw_block_at(j, tstp)[0],
                buf[s].less.raw_block_at(j, tstp)[0],
                s2.pp_sigma[s].less.raw_block_at(j, tstp)[0],
            );
        }
        for m in 0..=ntau as i64 {
            note(
                s3.pp_sigma[s].lmix.raw_block_at(tstp, m)[0]
                    - s2.pp_sigma[s].lmix.raw_block_at(tstp, m)[0],
                buf[s].lmix.raw_block_at(tstp, m)[0],
                s2.pp_sigma[s].lmix.raw_block_at(tstp, m)[0],
            );
        }
    }
    assert!(
        scale > 1.0e-14,
        "the order-3 part of the self-energy is zero"
    );
    eprintln!(
        "order-3 part: magnitude {scale:.3e}, orders 1 and 2: {scale12:.3e}, deviation {:.3e}",
        worst / scale.max(scale12)
    );
    assert!(
        worst <= 1.0e-12 * scale.max(scale12),
        "relative deviation {:.3e}",
        worst / scale.max(scale12)
    );
}

/// Real-time single-particle Green's functions of `Solver::Xca` at
/// order 3: beyond the orders 1 and 2 they are the chain evaluator
/// (`xca::chain`) of the order-3 loops on the same propagators.
/// The solvers at orders 2 and 3 start from the same atomic
/// propagators, so the difference of their Green's functions is the
/// order-3 part alone.
#[test]
fn realtime_green_order3_is_the_chain_evaluator() {
    use kadanoffbaym::types::{ContourGreen, GreenTimeStep};

    // 32 imaginary points: the chain evaluator of order 3 needs a
    // grid that resolves the Matsubara components
    let (nt, ntau, beta, h, kt) = (8usize, 32usize, 5.0f64, 0.05f64, 3usize);
    let make = |order: usize| {
        ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Solver::Xca,
            order,
            build(1, SectorClass::SpinResolved),
            SingleBand {
                mu: 0.0,
                u: vec![0.0; nt + 2],
                eps_up: vec![-1.0; nt + 2],
                eps_do: vec![0.0; nt + 2],
            },
        )
    };

    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let dtau = beta / ntau as f64;
    let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
    let bath: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
    let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=nt as i64 {
        for j in 0..=n {
            let dt = h * (n - j) as f64;
            let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
            for &(v2, eps) in &bath {
                let e = (-Complex::I * eps * dt).exp();
                g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
            }
            d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
            d1.less.block_mut(d1.less.idx(j, n))[0] = l;
            d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
            d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
        }
        for m in 0..=ntau as i64 {
            let tau = dtau * m as f64;
            let mut tv = Complex::ZERO;
            for &(v2, eps) in &bath {
                let e = (-Complex::I * eps * h * n as f64).exp();
                tv += Complex::new(0.0, 1.0)
                    * v2
                    * (1.0 - fb(eps))
                    * e
                    * Complex::new((-eps * tau).exp(), 0.0);
            }
            d1.lmix.raw_block_at_mut(n, m)[0] = tv;
            d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
        }
    }
    for i in 0..=ntau {
        let t = dtau * i as f64;
        let mut val = Complex::ZERO;
        for &(v2, eps) in &bath {
            val += Complex::new(
                -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                0.0,
            );
        }
        d1.mat.block_mut(i)[0] = val;
    }
    for i in 0..=ntau {
        let fwd = d1.mat.block(ntau - i)[0];
        d1c.mat.block_mut(i)[0] = -fwd;
    }

    let hs = build(1, SectorClass::SpinResolved);
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    let pp_ints = [
        Hybridization {
            delta: &d1,
            op_cre_fl: cuc,
            op_ann_fl: cua,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d1c,
            op_cre_fl: cua,
            op_ann_fl: cuc,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: &d1,
            op_cre_fl: cdc,
            op_ann_fl: cda,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d1c,
            op_cre_fl: cda,
            op_ann_fl: cdc,
            fermion: true,
            backward: true,
        },
    ];

    let (mut s2, mut s3) = (make(2), make(3));
    assert!(matches!(s2.solver, Solver::Xca));
    assert!(matches!(s3.solver, Solver::Xca));
    // the blueprint constructor and `solve_atomic` fill the
    // Matsubara component only: the real-time rows of every
    // sector propagator are filled with the atomic form of the
    // sector (energy `e`, `n = exp(-beta (e - pp_mu))`)
    s2.solve_atomic();
    s3.solve_atomic();
    for s in 0..s3.hs.ns() {
        let h0 = s3.ham.sector_block(&s3.hs, s, -1);
        let de = h0.get(0, 0).re - s3.pp_mu;
        let n_s = (-beta * de).exp();
        for sol in [&mut s2, &mut s3] {
            for n in 0..=nt as i64 {
                for j in 0..=n {
                    let e = (-Complex::I * de * h * (n - j) as f64).exp();
                    sol.pp_g[s].ret.raw_block_at_mut(n, j)[0] =
                        Complex::new(0.0, -1.0) * (1.0 + n_s) * e;
                    sol.pp_g[s].less.raw_block_at_mut(j, n)[0] = Complex::new(0.0, 1.0) * n_s * e;
                }
                for m in 0..=ntau as i64 {
                    let e = (-Complex::I * de * h * n as f64).exp();
                    sol.pp_g[s].lmix.raw_block_at_mut(n, m)[0] = Complex::new(0.0, 1.0)
                        * (1.0 + n_s)
                        * e
                        * Complex::new((-de * dtau * m as f64).exp(), 0.0);
                }
            }
        }
    }
    let tstp = 6i64;
    let verts = crate::dmft::get_gf_verts(&s3);
    let g2 = s2.get_spgf(&verts, tstp, &pp_ints);
    let g3 = s3.get_spgf(&verts, tstp, &pp_ints);

    // the order-3 part alone: the chain evaluator on the same
    // propagators, into fresh time steps
    let lines = crate::skeleton::lines(&pp_ints, None);
    let loops: Vec<crate::xca::chain::GreenLoop<'_>> =
        crate::skeleton::green_k(&s3.hs, &verts, &lines, 3)
            .expect("fermionic lines only")
            .iter()
            .map(|g| crate::xca::chain::GreenLoop::from_green_k(g, &s3.pp_g))
            .collect();
    let mut buf: Vec<GreenTimeStep> = (0..verts.len())
        .map(|_| GreenTimeStep::new(&contour, tstp, Sign::Fermi, Complex::ZERO))
        .collect();
    let integ = Integrator::new(kt as i64);
    let mut cache = crate::xca::arc::WeightCache::new(h, beta / ntau as f64);
    crate::xca::chain::add_green_tstp_chain(
        tstp,
        &loops,
        beta,
        kt as i64,
        &integ,
        &mut cache,
        s3.rt_twotime_tol,
        s3.rt_twotime_max_rank,
        &mut buf,
    );

    // the deviation is judged against the larger of the orders-1
    // and 2 part (cancelled in the difference) and the order-3
    // part itself: round-off of the accumulation
    let (mut worst, mut scale, mut scale12) = (0.0f64, 0.0f64, 0.0f64);
    let mut note = |a: Complex, b: Complex, s12: Complex| {
        assert!(
            a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite(),
            "{a:?} vs {b:?}"
        );
        scale = scale.max(b.abs());
        scale12 = scale12.max(s12.abs());
        worst = worst.max((a - b).abs());
    };
    for ((a3, a2), b) in g3.iter().zip(&g2).zip(&buf) {
        for j in 0..=tstp {
            note(
                a3.ret.raw_block_at(tstp, j)[0] - a2.ret.raw_block_at(tstp, j)[0],
                b.ret.raw_block_at(tstp, j)[0],
                a2.ret.raw_block_at(tstp, j)[0],
            );
            note(
                a3.less.raw_block_at(j, tstp)[0] - a2.less.raw_block_at(j, tstp)[0],
                b.less.raw_block_at(j, tstp)[0],
                a2.less.raw_block_at(j, tstp)[0],
            );
        }
        for m in 0..=ntau as i64 {
            note(
                a3.lmix.raw_block_at(0, m)[0] - a2.lmix.raw_block_at(0, m)[0],
                b.lmix.raw_block_at(0, m)[0],
                a2.lmix.raw_block_at(0, m)[0],
            );
        }
    }
    assert!(
        scale > 1.0e-14,
        "the order-3 part of the Green's function is zero"
    );
    eprintln!(
        "order-3 part: magnitude {scale:.3e}, orders 1 and 2: {scale12:.3e}, deviation {:.3e}",
        worst / scale.max(scale12)
    );
    assert!(
        worst <= 1.0e-12 * scale.max(scale12),
        "relative deviation {:.3e}",
        worst / scale.max(scale12)
    );
}

/// Real-time single-particle G at the order 3 of `Solver::Xca` on
/// the propagators of the order 2: the order 3 is built on the
/// closure of the orders 1 and 2 (the native NCA and OCA kernels,
/// which the two-time kernels of the XCA solver reproduce), and its
/// own part is a small increment on them. The assertion used to be
/// that the orders 2 and 3 give the same Green's function, from the
/// time when one real-time kernel served every order and reached
/// the order 2. Since the solvers are selected explicitly, the order
/// 3 of the XCA solver is the series truncated at that order and
/// carries the three-line diagrams as well: measured 2.052e-3 on the
/// order-2 part of 3.907e-2. The grid has to resolve the Matsubara
/// components for the chain evaluator, which asks for at least 65
/// imaginary-time points on this model.
#[test]
#[ignore = "35 to 70 s in release (measured twice), 6.5 min in a debug build: the Green's functions of the orders 1, 2 and 3 at a real-time step on 128 imaginary-time points"]
fn realtime_gf_closure_of_order3_is_built_on_order2() {
    use kadanoffbaym::types::ContourGreen;

    let (nt, ntau, beta, h, kt) = (6usize, 128usize, 5.0f64, 0.05f64, 3usize);
    let make = |order: usize| {
        ImpuritySolver::new(
            nt,
            ntau,
            beta,
            h,
            kt,
            order,
            build(1, SectorClass::SpinResolved),
            SingleBand {
                mu: 0.0,
                u: vec![0.0; nt + 2],
                eps_up: vec![-1.0; nt + 2],
                eps_do: vec![0.0; nt + 2],
            },
        )
    };

    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let dtau = beta / ntau as f64;
    let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
    let bath: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
    let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=nt as i64 {
        for j in 0..=n {
            let dt = h * (n - j) as f64;
            let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
            for &(v2, eps) in &bath {
                let e = (-Complex::I * eps * dt).exp();
                g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
            }
            d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
            d1.less.block_mut(d1.less.idx(j, n))[0] = l;
            d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
            d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
        }
        for m in 0..=(ntau as i64) {
            let tau = dtau * m as f64;
            let mut tv = Complex::ZERO;
            for &(v2, eps) in &bath {
                let e = (-Complex::I * eps * h * n as f64).exp();
                tv += Complex::new(0.0, 1.0)
                    * v2
                    * (1.0 - fb(eps))
                    * e
                    * Complex::new((-eps * tau).exp(), 0.0);
            }
            d1.lmix.raw_block_at_mut(n, m)[0] = tv;
            d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
        }
    }
    for i in 0..=ntau {
        let t = dtau * i as f64;
        let mut val = Complex::ZERO;
        for &(v2, eps) in &bath {
            val += Complex::new(
                -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                0.0,
            );
        }
        d1.mat.block_mut(i)[0] = val;
    }
    for i in 0..=ntau {
        let fwd = d1.mat.block(ntau - i)[0];
        d1c.mat.block_mut(i)[0] = -fwd;
    }

    let hs = build(1, SectorClass::SpinResolved);
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    let pp_ints = [
        Hybridization {
            delta: &d1,
            op_cre_fl: cuc,
            op_ann_fl: cua,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d1c,
            op_cre_fl: cua,
            op_ann_fl: cuc,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: &d1,
            op_cre_fl: cdc,
            op_ann_fl: cda,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d1c,
            op_cre_fl: cda,
            op_ann_fl: cdc,
            fermion: true,
            backward: true,
        },
    ];

    let mut s2 = make(2);
    s2.solve_atomic();
    for _ in 0..4 {
        s2.pp_step(MATSUBARA, &pp_ints);
    }
    s2.set_t0();
    for tstp in 0..=2i64 {
        s2.pp_step(tstp, &pp_ints);
    }

    let mut s1 = make(1);
    s1.pp_g = s2.pp_g.clone();
    let mut s3 = make(3);
    s3.pp_g = s2.pp_g.clone();

    let verts = crate::dmft::get_gf_verts(&s2);
    let g1 = s1.get_spgf(&verts, 2, &pp_ints);
    let g2 = s2.get_spgf(&verts, 2, &pp_ints);
    let g3 = s3.get_spgf(&verts, 2, &pp_ints);

    let max_ret_les = |a: &GreenTimeStep, b: &GreenTimeStep| {
        let n = a.tstp as i64;
        let mut d = 0.0f64;
        for j in 0..=n {
            for (x, y) in a
                .ret
                .raw_block_at(n, j)
                .iter()
                .zip(b.ret.raw_block_at(n, j))
            {
                d = d.max((*x - *y).abs());
            }
            for (x, y) in a
                .less
                .raw_block_at(j, n)
                .iter()
                .zip(b.less.raw_block_at(j, n))
            {
                d = d.max((*x - *y).abs());
            }
        }
        d
    };
    let oca = max_ret_les(&g1[0], &g2[0]);
    assert!(oca > 1e-8, "order-2 OCA GF closure is inert: {oca:.3e}");
    // the part of the order 3: there is one, and it is a small
    // increment on the closure of the order 2, not a different one
    let third = max_ret_les(&g2[0], &g3[0]);
    eprintln!(
        "order-2 part {oca:.3e}, order-3 part {third:.3e} (ratio {:.3e})",
        third / oca
    );
    assert!(
        third > 1.0e-5,
        "the order-3 part of the Green's function is missing: {third:.3e}"
    );
    assert!(
        third < oca / 10.0,
        "the order 3 is not built on the closure of the order 2: its part {third:.3e} against the order-2 part {oca:.3e}"
    );
}

/// The imaginary-time grid the chain evaluator needs is reported
/// before a chain is fitted, with the smallest grid that resolves
/// the Matsubara components. The single-band atom `U = 4` on two
/// bath levels under `Solver::Xca` of the order 3, the default
/// settings: the grid of 28 imaginary-time points resolves the DLR
/// basis of the cutoff `w_max = 4.8` (the Matsubara step runs and
/// says the report once, as a warning), but not the Matsubara
/// components of the orders >= 3 (their largest rate is `4`): the
/// self-energy of a real-time step stops on the report.
/// One point below the smallest grid of the report it still stops;
/// on that grid the self-energy and the Green's functions of a step
/// run. On this model the report names 30 points: 28 points leave
/// 4 of the components unresolved, 29 one of them. Takes about
/// 13 s in a debug build, about 1 s in release.
#[test]
fn chain_grid_report_gives_the_smallest_resolving_grid() {
    use kadanoffbaym::types::ContourGreen;

    let (nt, beta, h, kt) = (8usize, 5.0f64, 0.05f64, 3usize);
    let (w_max, coarse, u, tstp) = (4.8f64, 28usize, 4.0f64, 6i64);
    // the solver of the order 3 on `ntau` imaginary-time points
    let solver = |ntau: usize| {
        let mut s = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Solver::Xca,
            3,
            build(1, SectorClass::SpinResolved),
            SingleBand {
                mu: 0.0,
                u: vec![u; nt + 2],
                eps_up: vec![-1.0; nt + 2],
                eps_do: vec![0.0; nt + 2],
            },
        );
        s.set_xca_settings(XcaSettings {
            w_max,
            ..XcaSettings::DEFAULT
        });
        s
    };
    // two bath levels on the contour of `ntau` imaginary-time
    // points: the forward channel and the backward one
    let bath = |ntau: usize| -> [ContourGreen; 2] {
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
        let dtau = beta / ntau as f64;
        let fb = |eps: f64| 1.0 / (1.0 + (beta * eps).exp());
        let levels: [(f64, f64); 2] = [(0.25, 0.5), (0.16, -0.8)];
        let mut d1 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut d1c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for n in 0..=nt as i64 {
            for j in 0..=n {
                let dt = h * (n - j) as f64;
                let (mut g, mut l) = (Complex::ZERO, Complex::ZERO);
                for &(v2, eps) in &levels {
                    let e = (-Complex::I * eps * dt).exp();
                    g += Complex::new(0.0, -1.0) * v2 * (1.0 - fb(eps)) * e;
                    l += Complex::new(0.0, 1.0) * v2 * fb(eps) * e;
                }
                d1.ret.block_mut(d1.ret.idx(n, j))[0] = g;
                d1.less.block_mut(d1.less.idx(j, n))[0] = l;
                d1c.ret.block_mut(d1c.ret.idx(n, j))[0] = l;
                d1c.less.block_mut(d1c.less.idx(j, n))[0] = g;
            }
            for m in 0..=ntau as i64 {
                let tau = dtau * m as f64;
                let mut tv = Complex::ZERO;
                for &(v2, eps) in &levels {
                    let e = (-Complex::I * eps * h * n as f64).exp();
                    tv += Complex::new(0.0, 1.0)
                        * v2
                        * (1.0 - fb(eps))
                        * e
                        * Complex::new((-eps * tau).exp(), 0.0);
                }
                d1.lmix.raw_block_at_mut(n, m)[0] = tv;
                d1c.lmix.raw_block_at_mut(n, m)[0] = tv.conj();
            }
        }
        for i in 0..=ntau {
            let t = dtau * i as f64;
            let mut val = Complex::ZERO;
            for &(v2, eps) in &levels {
                val += Complex::new(
                    -v2 * ((-(beta - t) * eps).exp() / (1.0 + (-beta * eps).exp())),
                    0.0,
                );
            }
            d1.mat.block_mut(i)[0] = val;
        }
        for i in 0..=ntau {
            let fwd = d1.mat.block(ntau - i)[0];
            d1c.mat.block_mut(i)[0] = -fwd;
        }
        [d1, d1c]
    };
    let hs = build(1, SectorClass::SpinResolved);
    let (cua, cuc, cda, cdc) = (
        hs.flavor(0, 0, false),
        hs.flavor(0, 0, true),
        hs.flavor(0, 1, false),
        hs.flavor(0, 1, true),
    );
    fn channels(
        d: &[ContourGreen; 2],
        cua: usize,
        cuc: usize,
        cda: usize,
        cdc: usize,
    ) -> [Hybridization<'_>; 4] {
        [
            Hybridization {
                delta: &d[0],
                op_cre_fl: cuc,
                op_ann_fl: cua,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d[1],
                op_cre_fl: cua,
                op_ann_fl: cuc,
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &d[0],
                op_cre_fl: cdc,
                op_ann_fl: cda,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &d[1],
                op_cre_fl: cda,
                op_ann_fl: cdc,
                fermion: true,
                backward: true,
            },
        ]
    }
    // the smallest grid of a report
    fn smallest(report: &str) -> usize {
        report
            .split(" has ")
            .nth(1)
            .and_then(|t| t.split(" points").next())
            .and_then(|t| t.parse().ok())
            .expect("the report gives the smallest grid")
    }
    // the real-time rows of the propagators: the atomic form of
    // every sector on the pseudo-particle level of the solver (the
    // Matsubara step fills the Matsubara component only)
    fn atomic_rows(s: &mut ImpuritySolver) {
        let (nt, ntau, beta, h) = (s.nt, s.ntau, s.beta, s.h);
        let dtau = beta / ntau as f64;
        for k in 0..s.hs.ns() {
            let h0 = s.ham.sector_block(&s.hs, k, -1);
            let de = h0.get(0, 0).re - s.pp_mu;
            let n_s = (-beta * de).exp();
            for n in 0..=nt as i64 {
                for j in 0..=n {
                    let e = (-Complex::I * de * h * (n - j) as f64).exp();
                    s.pp_g[k].ret.raw_block_at_mut(n, j)[0] =
                        Complex::new(0.0, -1.0) * (1.0 + n_s) * e;
                    s.pp_g[k].less.raw_block_at_mut(j, n)[0] = Complex::new(0.0, 1.0) * n_s * e;
                }
                for m in 0..=ntau as i64 {
                    let e = (-Complex::I * de * h * n as f64).exp();
                    s.pp_g[k].lmix.raw_block_at_mut(n, m)[0] = Complex::new(0.0, 1.0)
                        * (1.0 + n_s)
                        * e
                        * Complex::new((-de * dtau * m as f64).exp(), 0.0);
                }
            }
        }
    }
    // the message the self-energy of the step stops on, if it stops
    fn stopped_on(s: &mut ImpuritySolver, tstp: i64, ints: &[Hybridization]) -> Option<String> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.update_sigma(tstp, ints)))
            .err()
            .and_then(|p| p.downcast_ref::<String>().cloned())
    }

    // the coarse grid: the Matsubara step runs and says the report
    // once; the self-energy of the step stops on it
    let least = {
        let mut s = solver(coarse);
        let d = bath(coarse);
        let ints = channels(&d, cua, cuc, cda, cdc);
        s.pp_step(MATSUBARA, &ints);
        assert!(
            s.chain_grid_warned,
            "the Matsubara step says the report once, as a warning"
        );
        let report = s
            .chain_grid_report(&ints, &s.sigma_chain_functions(&ints))
            .expect("the coarse grid does not resolve the Matsubara components");
        eprintln!("the grid of {coarse} points: {report}");
        atomic_rows(&mut s);
        assert_eq!(
            stopped_on(&mut s, tstp, &ints).as_deref(),
            Some(report.as_str()),
            "the self-energy of the step stops on the report of the Matsubara step"
        );
        smallest(&report)
    };
    eprintln!("the smallest grid that resolves the components: {least} points");
    assert!(
        least > coarse,
        "the report names a grid beyond the one of the solver"
    );

    // one point below the smallest grid: the Matsubara step runs,
    // the self-energy of the step still stops on the report, of the
    // same grid
    {
        let mut s = solver(least - 1);
        let d = bath(least - 1);
        let ints = channels(&d, cua, cuc, cda, cdc);
        s.pp_step(MATSUBARA, &ints);
        let report = s
            .chain_grid_report(&ints, &s.sigma_chain_functions(&ints))
            .expect("one point below the smallest grid the components are not resolved");
        assert_eq!(smallest(&report), least, "{report}");
        atomic_rows(&mut s);
        assert!(
            stopped_on(&mut s, tstp, &ints).is_some(),
            "the self-energy of the step still stops on the report"
        );
    }

    // the smallest grid: the Matsubara step says nothing, the
    // self-energy and the Green's functions of a step run
    {
        let mut s = solver(least);
        let d = bath(least);
        let ints = channels(&d, cua, cuc, cda, cdc);
        s.pp_step(MATSUBARA, &ints);
        assert!(
            !s.chain_grid_warned,
            "the Matsubara step says nothing on the smallest grid"
        );
        let report = s
            .chain_grid_report(&ints, &s.sigma_chain_functions(&ints))
            .is_none();
        assert!(report, "the smallest grid resolves the components");
        atomic_rows(&mut s);
        s.update_sigma(tstp, &ints);
        eprintln!("the self-energy of the step {tstp} through the chain evaluator: done");
        let verts = crate::dmft::get_gf_verts(&s);
        let g = s.get_spgf(&verts, tstp, &ints);
        eprintln!(
            "the Green's functions of {} vertices at the step {tstp}: {} rows, done",
            verts.len(),
            g.len()
        );
    }
}

/// The unified `Result` surface propagates TCI/XCA family errors and
/// names which post-processing backend each solver family uses.
#[test]
fn solver_error_surface_and_postprocessing_backends() {
    use crate::dmft::get_gf_verts;
    use crate::ppsc::nca::Hybridization;
    use crate::tci::TciError;
    use kadanoffbaym::types::{Contour, ContourGreen, Sign};

    let (nt, ntau, beta, h, kt) = (4usize, 16usize, 5.0, 0.02, 5);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![1.0; nt + 2],
        eps_up: vec![-1.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=ntau {
        delta.mat.block_mut(m)[0] = Complex::new(
            0.04 * crate::xca::grid::kernel(m as f64 / ntau as f64, 0.5 * beta),
            0.0,
        );
    }
    let bad = [Hybridization {
        delta: &delta,
        op_cre_fl: hs.flavor(0, 0, true),
        op_ann_fl: hs.flavor(0, 0, false),
        fermion: false,
        backward: false,
    }];

    let mut tci = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        Solver::Tci,
        1,
        hs.clone(),
        ham.clone(),
    );
    tci.solve_atomic();
    assert_eq!(tci.correlator_backend(), "shared-xca-evaluator");
    assert_eq!(tci.pole_form_backend(), "shared-xca-dlr-fit");
    let err = tci
        .try_pp_step(MATSUBARA, &bad)
        .expect_err("a bosonic line must be a typed TCI failure");
    assert!(matches!(err, SolverError::Tci(TciError::BadInput(_))), "{err:?}");
    let verts = get_gf_verts(&tci);
    let err = tci
        .try_get_spgf_mat(&verts, &bad)
        .expect_err("the Matsubara Green's function must return the typed failure");
    assert!(matches!(err, SolverError::Tci(TciError::BadInput(_))), "{err:?}");

    let mut xca = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        Solver::Xca,
        1,
        hs.clone(),
        ham.clone(),
    );
    xca.solve_atomic();
    assert_eq!(xca.correlator_backend(), "xca-native");
    assert_eq!(xca.pole_form_backend(), "xca-native-poles");
    let err = xca
        .try_pp_step(0, &[])
        .expect_err("the short real-time grid must be an XCA error");
    assert!(matches!(err, SolverError::Xca(_)), "{err:?}");
    assert!(err.to_string().contains("real-time steps need nt >= kt"), "{err}");
    let xverts = get_gf_verts(&xca);
    let err = xca
        .try_get_spgf_full(&xverts, &[], -1)
        .expect_err("a negative end step must be an error");
    assert!(matches!(err, SolverError::Unsupported(_)), "{err:?}");

    let ppsc = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        Solver::Ppsc,
        1,
        hs,
        ham,
    );
    assert_eq!(ppsc.correlator_backend(), "shared-xca-evaluator");
    assert_eq!(ppsc.pole_form_backend(), "shared-xca-dlr-fit");
}
