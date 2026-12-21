// Project : nQIST
// File    : tests/units/dmft/tests.rs
// Purpose : the `tests` module of `src/dmft.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hamilton::LocalHamiltonian::SingleBand;
use crate::hilbert::{SectorClass, build};
use crate::solver::Solver;
use crate::xca::XcaSettings;
use crate::xca::dmft::run_equilibrium_xca_native;
use crate::xca::imtime::ImTimeOps;
use crate::xca::sectors::FockSpace;
use crate::xca::solver::Solver as DlrSolver;
use crate::xca::{dmft::BetheDmft, testdata};

/// `Solver::Xca` of `order` for the half-filled single-band Hubbard
/// atom (`U`; half filling is `mu = 0` in nQIST's convention, the
/// level sits at `eps - mu - U / 2`) on the Bethe lattice (`t = 1`) at `beta`
/// with the DLR cutoff `w_max`, on `ntau` imaginary-time points, with
/// a staggered seed of `seed` on the Matsubara step: `(solver, hopping
/// per time index)`.
fn bethe_case(
    order: usize,
    beta: f64,
    w_max: f64,
    u: f64,
    ntau: usize,
    seed: f64,
) -> (ImpuritySolver, Vec<f64>) {
    let nt = 4;
    let hs = build(1, SectorClass::SpinResolved);
    let mut eps_up = vec![0.0; nt + 2];
    let mut eps_do = vec![0.0; nt + 2];
    eps_up[0] = seed;
    eps_do[0] = -seed;
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up,
        eps_do,
    };
    let mut solver =
        ImpuritySolver::with_solver(nt, ntau, beta, 0.02, 5, Solver::Xca, order, hs, ham);
    solver.set_xca_settings(XcaSettings {
        w_max,
        ..XcaSettings::DEFAULT
    });
    (solver, vec![1.0; nt + 2])
}

/// Largest entry-wise difference of two lists of scalar contour
/// functions on their Matsubara components.
fn matsubara_difference(a: &[ContourGreen], b: &[ContourGreen]) -> f64 {
    let ntau = a[0].ntau;
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            (0..=ntau)
                .map(|m| (x.mat.block(m)[0] - y.mat.block(m)[0]).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max)
}

fn density_difference(a: &ImpuritySolver, b: &ImpuritySolver) -> f64 {
    a.rho[0]
        .iter()
        .zip(&b.rho[0])
        .map(|(x, y)| {
            x.raw()
                .iter()
                .zip(y.raw())
                .map(|(p, q)| (*p - *q).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max)
}

/// The DLR-native driver and the adapter ([`run_equilibrium_multi`]
/// through the Matsubara step of the solver) converge to the same
/// DMFT solution: bath Green's functions, density matrix, and `pp_mu`.
#[test]
fn native_dmft_matches_the_adapter() {
    for (order, bath_map, seed) in [(1, [0, 1], 0.0), (2, [0, 1], 0.0), (1, [1, 0], 0.1)] {
        let case = bethe_case(order, 5.0, 10.0, 5.0, 250, seed);
        let (mut native, _) = bethe_case(order, 5.0, 10.0, 5.0, 250, seed);
        let (mut adapter, tvec) = case;
        let (log_a, gloc_a, delta_a, delta_cc_a) =
            run_equilibrium_multi(&mut adapter, &tvec, &bath_map, 0.5, 1e-10, 100);
        let (log_n, gloc_n, delta_n, delta_cc_n) =
            run_equilibrium_xca_native(&mut native, &tvec, &bath_map, 0.5, 1e-10, 100);
        assert!(
            log_a.converged && log_n.converged,
            "order {order}: DMFT did not converge (adapter {}, native {})",
            log_a.converged,
            log_n.converged
        );
        let dev = matsubara_difference(&gloc_a, &gloc_n)
            .max(matsubara_difference(&delta_a, &delta_n))
            .max(matsubara_difference(&delta_cc_a, &delta_cc_n));
        let (dev_mu, dev_rho) = (
            (adapter.pp_mu - native.pp_mu).abs(),
            density_difference(&adapter, &native),
        );
        eprintln!(
            "order {order}, bath map {bath_map:?}: adapter {} iterations, native {}; max |Gloc, Delta difference| = {dev:e}, max |rho difference| = {dev_rho:e}, |pp_mu difference| = {dev_mu:e}",
            log_a.iter_lines.len(),
            log_n.iter_lines.len()
        );
        assert!(dev <= 1e-8, "order {order}: bath {dev:e}");
        assert!(dev_rho <= 1e-8, "order {order}: rho {dev_rho:e}");
        assert!(dev_mu <= 1e-8, "order {order}: pp_mu {dev_mu:e}");
        if seed != 0.0 {
            // the seeded AFM solution is ordered (the paramagnetic one is not)
            let obs = update_exp_vals(&mut native, MATSUBARA);
            let m = 0.5 * (obs.n_up - obs.n_dn);
            eprintln!("AFM cross Bethe: magnetization {m:.6}");
            assert!(m.abs() > 1e-3, "magnetization {m:e}");
        }
    }
}

/// The local-Einstein Holstein phonon in the Bethe DMFT loop: Ppsc,
/// TCI and XCA at order 1 converge to the same local Green's function
/// and density matrix with the phonon attached.
#[test]
fn holstein_bethe_dmft_converges_and_agrees_across_families() {
    let (nt, ntau, beta, h, kt) = (4usize, 64usize, 5.0, 0.02, 5usize);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let (omega0, g) = (1.0, 0.3);
    let run = |family: Solver| {
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            1,
            hs.clone(),
            ham.clone(),
        );
        let (log, gloc, delta, delta_cc) =
            run_equilibrium_holstein(&mut solver, omega0, g, 0.5, 1e-8, 200)
                .unwrap_or_else(|e| panic!("{family:?}: {e}"));
        (solver, log, gloc, delta, delta_cc)
    };
    let (ppsc, log_p, gloc_p, delta_p, _) = run(Solver::Ppsc);
    assert!(log_p.converged, "Ppsc did not converge: {}", log_p.iter_lines.len());
    let (xca, log_x, gloc_x, delta_x, _) = run(Solver::Xca);
    assert!(log_x.converged, "XCA did not converge: {}", log_x.iter_lines.len());
    let (tci, log_t, gloc_t, delta_t, _) = run(Solver::Tci);
    assert!(log_t.converged, "TCI did not converge: {}", log_t.iter_lines.len());
    let d_ppsc_xca = matsubara_difference(
        &[gloc_p.clone(), delta_p.clone()],
        &[gloc_x.clone(), delta_x.clone()],
    );
    let d_ppsc_tci = matsubara_difference(
        &[gloc_p.clone(), delta_p.clone()],
        &[gloc_t.clone(), delta_t.clone()],
    );
    let rho_ppsc_xca = density_difference(&ppsc, &xca);
    let rho_ppsc_tci = density_difference(&ppsc, &tci);
    eprintln!(
        "Holstein Bethe DMFT order 1: Ppsc-XCA Green's functions {d_ppsc_xca:e}, rho {rho_ppsc_xca:e}; Ppsc-TCI Green's functions {d_ppsc_tci:e}, rho {rho_ppsc_tci:e}"
    );
    assert!(d_ppsc_xca < 1e-5, "Ppsc vs XCA: {d_ppsc_xca:e}");
    assert!(d_ppsc_tci < 1e-5, "Ppsc vs TCI: {d_ppsc_tci:e}");
    assert!(rho_ppsc_xca < 1e-5, "Ppsc vs XCA rho: {rho_ppsc_xca:e}");
    assert!(rho_ppsc_tci < 1e-5, "Ppsc vs TCI rho: {rho_ppsc_tci:e}");
}

/// The general Weiss-field driver accepts a non-diagonal multi-channel
/// bath update and a `LocalHamiltonian::Terms` model, and reduces to
/// the Bethe multi driver for the identity update.
#[test]
fn general_bath_dmft_driver_matches_bethe_and_accepts_nondiagonal_mixing() {
    let (nt, ntau, beta, h, kt) = (4usize, 32usize, 5.0, 0.02, 5usize);
    let hs = build(1, SectorClass::SpinResolved);
    let u = vec![2.0; nt + 2];
    let eps_up = vec![0.2; nt + 2];
    let eps_do = vec![-0.2; nt + 2];
    let terms = vec![
        crate::hamilton::Term {
            coeff: u.iter().map(|&x| Complex::new(x, 0.0)).collect(),
            ops: vec![(0, true), (0, false), (1, true), (1, false)],
        },
        crate::hamilton::Term {
            coeff: eps_up
                .iter()
                .map(|&x| Complex::new(x - 1.0, 0.0))
                .collect(),
            ops: vec![(0, true), (0, false)],
        },
        crate::hamilton::Term {
            coeff: eps_do
                .iter()
                .map(|&x| Complex::new(x - 1.0, 0.0))
                .collect(),
            ops: vec![(1, true), (1, false)],
        },
    ];
    let ham = crate::hamilton::LocalHamiltonian::from_terms(&hs, terms).expect("the terms model");
    let make = || {
        ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Solver::Ppsc, 1, hs.clone(), ham.clone())
    };
    let tvec = vec![1.0; nt + 2];
    let mut bethe = make();
    let (log_b, gloc_b, delta_b, _) =
        run_equilibrium_multi(&mut bethe, &tvec, &[0, 1], 0.5, 1e-8, 100);
    assert!(log_b.converged);

    let mut general = make();
    let (log_g, gloc_g, delta_g, delta_cc_g) =
        run_equilibrium_general(&mut general, 0.5, 1e-8, 100, |_, gloc, delta| {
            for (c, (g, d)) in gloc.iter().zip(delta.iter_mut()).enumerate() {
                let _ = c;
                for m in 0..=gloc[0].ntau {
                    d.mat.block_mut(m)[0] = g.mat.block(m)[0];
                }
            }
        });
    assert!(log_g.converged);
    let dev = matsubara_difference(&gloc_b, &gloc_g).max(matsubara_difference(&delta_b, &delta_g));
    eprintln!("general bath driver against Bethe multi driver: {dev:e}");
    assert!(dev < 1e-9, "{dev:e}");
    for c in 0..2 {
        for m in 0..=ntau {
            assert!(
                (delta_cc_g[c].mat.block(m)[0] + delta_g[c].mat.block(ntau - m)[0]).abs()
                    < 1e-12
            );
        }
    }

    let mut mixing = make();
    let (log_m, gloc_m, delta_m, _) =
        run_equilibrium_general(&mut mixing, 0.5, 1e-8, 100, |_, gloc, delta| {
            for m in 0..=gloc[0].ntau {
                let g0 = gloc[0].mat.block(m)[0];
                let g1 = gloc[1].mat.block(m)[0];
                delta[0].mat.block_mut(m)[0] = Complex::new(0.8, 0.0) * g0
                    + Complex::new(0.2, 0.0) * g1;
                delta[1].mat.block_mut(m)[0] = Complex::new(0.2, 0.0) * g0
                    + Complex::new(0.8, 0.0) * g1;
            }
        });
    assert!(log_m.converged);
    for m in 0..=ntau {
        let g0 = gloc_m[0].mat.block(m)[0];
        let g1 = gloc_m[1].mat.block(m)[0];
        let want0 = Complex::new(0.8, 0.0) * g0 + Complex::new(0.2, 0.0) * g1;
        let want1 = Complex::new(0.2, 0.0) * g0 + Complex::new(0.8, 0.0) * g1;
        assert!((delta_m[0].mat.block(m)[0] - want0).abs() < 1e-9);
        assert!((delta_m[1].mat.block(m)[0] - want1).abs() < 1e-9);
    }
    let mut diff = 0.0f64;
    for m in 0..=ntau {
        diff = diff.max((gloc_m[0].mat.block(m)[0] - gloc_b[0].mat.block(m)[0]).abs());
    }
    assert!(diff > 1e-6, "the non-diagonal bath must change the solution: {diff:e}");
}

/// The DLR-native driver against the DMFT driver of `crate::xca::dmft`
/// (validated against TRIQS/xca on this case) on the reference inputs
/// of `dmft_single/beta10` (`U = 6`, `mu = 3`, `w_max = 20`) at order
/// 1: the converged local Green's function of channel 0 on the
/// imaginary-time grid.
#[test]
#[ignore = "heavy: the DLR basis of Lambda = 200"]
fn native_dmft_matches_the_xca_dlr_driver() {
    let dir = testdata::dir("dmft_single", "beta10");
    let h_loc: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
        .iter()
        .flatten()
        .copied()
        .collect();
    let c_mats: Vec<Vec<Complex>> = (0..2)
        .map(|a| {
            testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                .iter()
                .flatten()
                .map(|&x| Complex::new(x, 0.0))
                .collect()
        })
        .collect();
    let fock = FockSpace::new(&h_loc, &c_mats, &[0, 1]).unwrap();
    let itops = ImTimeOps::new(10.0, 200.0, 1e-10);
    let mut dmft = BetheDmft::new(1.0);
    dmft.tol = 1e-10;
    let initial = dmft.free_bath(&itops, 2);
    let poles: Vec<f64> = itops.rf.iter().map(|&w| w / 10.0).collect();
    let mut solver = DlrSolver::new(&itops, &fock, &h_loc, &poles, &initial, 1).unwrap();
    let sol = dmft.run(&mut solver, 1, &initial, &mut |_| {}).unwrap();
    // the reference driver's channel 0 on the grid of the native driver
    let (mut native, tvec) = bethe_case(1, 10.0, 20.0, 6.0, 400, 0.0);
    let (log, gloc, _, _) =
        run_equilibrium_xca_native(&mut native, &tvec, &[0, 1], 0.5, 1e-10, 100);
    assert!(log.converged);
    let (n, r) = (2, itops.r);
    let mut nodes = vec![Complex::ZERO; r];
    for t in 0..r {
        nodes[t] = sol.g_tau[(t * n + 0) * n + 0];
    }
    let mut coefs = vec![Complex::ZERO; r];
    itops.vals2coefs_columns_into(&nodes, 1, &mut coefs);
    let mut dev = 0.0f64;
    let mut value = vec![Complex::ZERO; 1];
    for m in 0..=400 {
        let tau = 10.0 * m as f64 / 400.0;
        itops.coefs2eval_columns_into(&coefs, 1, tau, &mut value);
        dev = dev.max((value[0] - gloc[0].mat.block(m)[0]).abs());
    }
    eprintln!(
        "native driver vs the xca driver ({} DMFT iterations): max |G difference| = {dev:e}",
        sol.iterations
    );
    assert!(dev <= 1e-9, "{dev:e}");
}

/// The general START-window and real-time drivers reduce to the Bethe
/// multi-band drivers for the identity Weiss-field update, and accept a
/// non-diagonal channel-mixing update.
#[test]
fn general_start_and_realtime_drivers_match_bethe_multi() {
    let (nt, ntau, beta, h, kt) = (4usize, 16usize, 5.0, 0.05, 1usize);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        eps_up: vec![0.2; nt + 2],
        eps_do: vec![-0.2; nt + 2],
    };
    let make = || {
        ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Solver::Ppsc,
            1,
            hs.clone(),
            ham.clone(),
        )
    };
    let tvec = vec![1.0; nt + 2];
    let bath_map = [0usize, 1];
    let mut a = make();
    let (_, mut gloc_a, mut delta_a, mut delta_cc_a) =
        run_equilibrium_multi(&mut a, &tvec, &bath_map, 0.5, 1e-8, 100);
    let mut b = make();
    let (_, mut gloc_b, mut delta_b, mut delta_cc_b) =
        run_equilibrium_multi(&mut b, &tvec, &bath_map, 0.5, 1e-8, 100);
    let start_a = run_start_window_multi(
        &mut a,
        &tvec,
        &bath_map,
        &mut gloc_a,
        &mut delta_a,
        &mut delta_cc_a,
        1e-8,
        20,
    );
    let start_b = run_start_window_general(
        &mut b,
        &mut gloc_b,
        &mut delta_b,
        &mut delta_cc_b,
        1e-8,
        20,
        |_, gloc, delta, n| {
            for c in 0..gloc.len() {
                set_delta_row(&mut delta[c], &gloc[c], n, &tvec);
            }
        },
    );
    assert!(start_a.converged && start_b.converged);
    let dev_start = matsubara_difference(&gloc_a, &gloc_b)
        .max(matsubara_difference(&delta_a, &delta_b))
        .max(matsubara_difference(&delta_cc_a, &delta_cc_b));
    assert!(dev_start < 1e-10, "start-window general vs Bethe: {dev_start:e}");
    for c in 0..2 {
        assert!(gtmp_row_distance(&gloc_a[c], &gloc_b[c], kt as i64) < 1e-10);
    }

    let mut c = make();
    let (_, mut gloc_c, mut delta_c, mut delta_cc_c) =
        run_equilibrium_multi(&mut c, &tvec, &bath_map, 0.5, 1e-8, 100);
    let _ = run_start_window_multi(
        &mut c,
        &tvec,
        &bath_map,
        &mut gloc_c,
        &mut delta_c,
        &mut delta_cc_c,
        1e-8,
        20,
    );
    let (lines_a, obs_a) = run_realtime_multi(
        &mut a,
        &tvec,
        &bath_map,
        &mut gloc_a,
        &mut delta_a,
        &mut delta_cc_a,
        2,
        (kt + 1) as i64,
        nt as i64,
        |_, _| {},
    );
    let (lines_b, obs_b) = run_realtime_general(
        &mut b,
        &mut gloc_b,
        &mut delta_b,
        &mut delta_cc_b,
        2,
        (kt + 1) as i64,
        nt as i64,
        |_, gloc, delta, n| {
            for ch in 0..gloc.len() {
                set_delta_row(&mut delta[ch], &gloc[ch], n, &tvec);
            }
        },
        |_, _| {},
    );
    assert_eq!(lines_a, lines_b);
    assert_eq!(obs_a, obs_b);
    let mut dev_row = 0.0f64;
    for ch in 0..2 {
        for n in (kt + 1) as i64..=nt as i64 {
            dev_row = dev_row.max(gtmp_row_distance(&gloc_a[ch], &gloc_b[ch], n));
        }
    }
    assert!(dev_row < 1e-10, "realtime general vs Bethe: {dev_row:e}");

    // The general drivers also propagate a channel-mixing Weiss update.
    let mut mixed = make();
    let (_, mut gloc_m, mut delta_m, mut delta_cc_m) =
        run_equilibrium_multi(&mut mixed, &tvec, &bath_map, 0.5, 1e-8, 100);
    let mixed_start = run_start_window_general(
        &mut mixed,
        &mut gloc_m,
        &mut delta_m,
        &mut delta_cc_m,
        1e-8,
        20,
        |_, gloc, delta, n| {
            for j in 0..=n {
                let f = Complex::new(1.0, 0.0);
                for ch in 0..2 {
                    let src = 1 - ch;
                    let r = Complex::new(0.8, 0.0) * gloc[ch].ret.raw_block_at(n, j)[0]
                        + Complex::new(0.2, 0.0) * gloc[src].ret.raw_block_at(n, j)[0];
                    delta[ch].ret.raw_block_at_mut(n, j)[0] = f * r;
                    let l = Complex::new(0.8, 0.0) * gloc[ch].less.raw_block_at(j, n)[0]
                        + Complex::new(0.2, 0.0) * gloc[src].less.raw_block_at(j, n)[0];
                    delta[ch].less.raw_block_at_mut(j, n)[0] = f * l;
                }
            }
            for ch in 0..2 {
                let src = 1 - ch;
                for m in 0..=(gloc[0].ntau as i64) {
                    delta[ch].lmix.raw_block_at_mut(n, m)[0] =
                        Complex::new(0.8, 0.0) * gloc[ch].lmix.raw_block_at(n, m)[0]
                            + Complex::new(0.2, 0.0) * gloc[src].lmix.raw_block_at(n, m)[0];
                }
            }
        },
    );
    assert!(mixed_start.converged);
    assert!(
        gtmp_row_distance(&gloc_m[0], &gloc_a[0], kt as i64) > 1e-8,
        "the channel-mixing update must change the start-window solution"
    );
}

/// The general bosonic-bath driver attaches the bath returned by the
/// closure, reaches the same joint fixed point as the fixed Holstein
/// driver, and changes the solution when the closure changes the bath.
#[test]
fn boson_bath_dmft_driver_matches_holstein_and_accepts_a_bath_update() {
    let (nt, ntau, beta, h, kt) = (4usize, 64usize, 5.0, 0.02, 5usize);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let tvec = vec![1.0; nt + 2];
    let bath_map = [0usize, 1];
    let (omega0, g) = (1.0, 0.3);

    let fixed_bath = |omega: f64, coupling: f64| {
        move |solver: &mut ImpuritySolver,
              _gloc: &[ContourGreen],
              bath: &mut crate::ppsc::nca::BosonBath|
              -> Result<(), String> {
            let contour = Contour::new(
                solver.nt as i64,
                solver.ntau as i64,
                1,
                1,
                solver.nt as f64 * solver.h,
                solver.beta,
            );
            let d0 = crate::boson::multi_mode_phonon(
                solver.nt,
                solver.ntau,
                solver.beta,
                solver.h,
                &[(omega, coupling * coupling)],
            )?;
            let mut d0_cc = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
            crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
            for tstp in 0..=solver.nt as i64 {
                crate::boson::set_bwd_from_fwd_boson_tstp(tstp, &mut d0_cc, &d0);
            }
            bath.d0 = d0;
            bath.d0_cc = d0_cc;
            bath.blocks = crate::boson::docc_blocks(&solver.hs);
            Ok(())
        }
    };

    let mut reference = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        Solver::Ppsc,
        1,
        hs.clone(),
        ham.clone(),
    );
    let (log_r, gloc_r, delta_r, _) =
        run_equilibrium_holstein(&mut reference, omega0, g, 0.5, 1e-8, 200).unwrap();
    assert!(log_r.converged);

    let mut calls = 0usize;
    let mut driven = ImpuritySolver::with_solver(
        nt,
        ntau,
        beta,
        h,
        kt,
        Solver::Ppsc,
        1,
        hs.clone(),
        ham.clone(),
    );
    let update = fixed_bath(omega0, g);
    let (log_d, gloc_d, delta_d, _, bath_d) = run_equilibrium_boson_general(
        &mut driven,
        &tvec,
        &bath_map,
        0.5,
        1e-8,
        200,
        |solver, gloc, bath| {
            calls += 1;
            update(solver, gloc, bath)
        },
    )
    .expect("the fixed bath closure");
    assert!(log_d.converged);
    assert!(calls > 1, "the boson closure must run on every DMFT iteration");
    let dev = matsubara_difference(&[gloc_r.clone()], &gloc_d)
        .max(matsubara_difference(&[delta_r.clone()], &delta_d));
    assert!(dev < 1e-9, "boson driver vs fixed Holstein: {dev:e}");
    assert!(bath_d.d0.mat.block(0)[0] == driven.boson.as_ref().unwrap().d0.mat.block(0)[0] * 2.0);

    let mut other = ImpuritySolver::with_solver(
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
    let (log_o, gloc_o, _, _, _) = run_equilibrium_boson_general(
        &mut other,
        &tvec,
        &bath_map,
        0.5,
        1e-8,
        200,
        fixed_bath(1.7, 0.45),
    )
    .expect("the second bath closure");
    assert!(log_o.converged);
    let change = matsubara_difference(&gloc_d, &gloc_o);
    assert!(change > 1e-5, "changing the boson bath must change the solution: {change:e}");
}

fn gtmp_row_distance(a: &ContourGreen, b: &ContourGreen, n: i64) -> f64 {
    let mut worst = 0.0f64;
    for j in 0..=n {
        worst = worst.max(
            (a.ret.raw_block_at(n, j)[0] - b.ret.raw_block_at(n, j)[0]).abs(),
        );
        worst = worst.max(
            (a.less.raw_block_at(j, n)[0] - b.less.raw_block_at(j, n)[0]).abs(),
        );
    }
    for m in 0..=(a.ntau as i64) {
        worst = worst.max(
            (a.lmix.raw_block_at(n, m)[0] - b.lmix.raw_block_at(n, m)[0]).abs(),
        );
    }
    worst
}

/// Spinless and SU(N) local spaces run through the general DMFT driver
/// and the multi-band channel builder.
#[test]
fn spinless_and_sun_models_run_general_dmft() {
    use crate::hamilton::LocalHamiltonian;
    use crate::hamilton::Term;
    use crate::hilbert::{build_spinless, build_sun};

    let (nt, ntau, beta, h, kt) = (2usize, 16usize, 4.0, 0.05, 2usize);
    let len = nt + 2;
    // Spinless single orbital: H = eps * n.
    let hs = build_spinless(1);
    let ham = LocalHamiltonian::from_terms(
        &hs,
        vec![Term {
            coeff: vec![Complex::new(-0.3, 0.0); len],
            ops: vec![(0, true), (0, false)],
        }],
    )
    .expect("spinless terms");
    let mut spinless = ImpuritySolver::with_solver(
        nt, ntau, beta, h, kt, Solver::Ppsc, 1, hs, ham,
    );
    let (log, gloc, delta, _, _) = run_equilibrium_boson_general(
        &mut spinless,
        &vec![1.0; len],
        &[0],
        0.5,
        1e-8,
        50,
        |_, _, _| Ok(()),
    )
    .expect("the empty boson closure");
    assert!(log.converged, "spinless general DMFT did not converge");
    assert_eq!(gloc.len(), 1);
    assert_eq!(delta.len(), 1);
    let mut largest = 0.0f64;
    for m in 0..=ntau {
        let g = gloc[0].mat.block(m)[0];
        assert!(g.re.is_finite() && g.im.is_finite());
        largest = largest.max(g.abs());
        assert!((delta[0].mat.block(m)[0] - g).abs() < 1e-9);
    }
    assert!(largest > 1e-3, "spinless Green's function vanishes");

    // SU(3) single orbital: H = eps sum_a n_a + U sum_{a<b} n_a n_b.
    let hs = build_sun(1, 3);
    let mut terms = Vec::new();
    for a in 0..3usize {
        terms.push(Term {
            coeff: vec![Complex::new(-0.2, 0.0); len],
            ops: vec![(a, true), (a, false)],
        });
    }
    for a in 0..3usize {
        for b in (a + 1)..3usize {
            terms.push(Term {
                coeff: vec![Complex::new(0.8, 0.0); len],
                ops: vec![
                    (a, true),
                    (a, false),
                    (b, true),
                    (b, false),
                ],
            });
        }
    }
    let ham = LocalHamiltonian::from_terms(&hs, terms).expect("SU(3) terms");
    let mut sun = ImpuritySolver::with_solver(
        nt, ntau, beta, h, kt, Solver::Ppsc, 1, hs, ham,
    );
    let (log, gloc, delta, _) = run_equilibrium_multi(
        &mut sun,
        &vec![1.0; len],
        &[0, 1, 2],
        0.5,
        1e-8,
        50,
    );
    assert!(log.converged, "SU(3) general DMFT did not converge");
    assert_eq!(gloc.len(), 3);
    assert_eq!(delta.len(), 3);
    for c in 0..3 {
        for m in 0..=ntau {
            let g = gloc[c].mat.block(m)[0];
            assert!(g.re.is_finite() && g.im.is_finite());
        }
    }
}
