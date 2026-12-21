// Project : nQIST
// File    : tests/units/xca/impurity_tests.rs
// Purpose : the `tests` module of `src/xca/impurity.rs`, included there
//           through `#[path]` (a child of the module it tests, so that
//           it reads its private items); the large tests live under
//           tests/.

use super::*;
use crate::dmft::{get_gf_verts, get_pp_ints};
use crate::ed::{BathCoupling, EdReference};
use crate::hamilton::LocalHamiltonian::SingleBand;
use crate::hilbert::{SectorClass, build};
use crate::xca::grid::kernel;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};

/// The single-band dimer: the impurity level `eps_d = -1` (up) and `0`
/// (down) with the interaction `u`, one bath site of energy `eps_b =
/// 0.5` coupled by `v = 0.4` to each spin. The solver sits after its
/// Matsubara step at the XCA `order`.
struct Dimer {
    solver: ImpuritySolver,
    delta: ContourGreen,
    delta_cc: ContourGreen,
    ed: EdReference,
    /// The first 40 positive Matsubara frequencies.
    nu: Vec<f64>,
}

impl Dimer {
    fn new(u: f64, order: usize) -> Dimer {
        let (nt, ntau, beta, h, kt) = (4usize, 128usize, 5.0, 0.02, 5);
        let (eps_d, eps_b, v) = (-1.0, 0.5, 0.4);
        let hs = build(1, SectorClass::SpinResolved);
        let ham = SingleBand {
            mu: 0.0,
            u: vec![u; nt + 2],
            eps_up: vec![eps_d; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let fwd: Vec<f64> = (0..=ntau)
            .map(|m| v * v * kernel(m as f64 / ntau as f64, eps_b * beta))
            .collect();
        let bwd: Vec<f64> = (0..=ntau)
            .map(|m| {
                let t = (ntau - m) as f64 / ntau as f64;
                -v * v * kernel(t, eps_b * beta)
            })
            .collect();
        let (delta, delta_cc) = (green(&contour, &fwd), green(&contour, &bwd));
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Solver::Xca,
            order,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver
            .pp_step(MATSUBARA, &pp_ints)
            .expect("the Matsubara step of the dimer");
        let bath = [
            BathCoupling {
                imp_mode: 0,
                eps: eps_b,
                v,
            },
            BathCoupling {
                imp_mode: 1,
                eps: eps_b,
                v,
            },
        ];
        let ed = EdReference::build(&ham, &hs, &bath, &[], beta);
        Dimer {
            solver,
            delta,
            delta_cc,
            ed,
            nu: ImpuritySolver::matsubara_frequencies(beta, 40),
        }
    }

    /// `G(tau_m)` of the solver on its imaginary-time grid, one row per
    /// vertex.
    fn green_on_grid(&self) -> Vec<Vec<Complex>> {
        let pp_ints = get_pp_ints(&self.delta, &self.delta_cc, &self.solver);
        let verts = get_gf_verts(&self.solver);
        self.solver.get_spgf_mat(&verts, &pp_ints)
    }
}

fn green(contour: &Contour, values: &[f64]) -> ContourGreen {
    let mut g = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    for (m, &v) in values.iter().enumerate() {
        g.mat.block_mut(m)[0] = Complex::new(v, 0.0);
    }
    g
}

/// The pole form is the Green's function of the solver: its
/// imaginary-time representation on the imaginary-time grid of the
/// solver is the Green's function `get_spgf_mat` returns there.
#[test]
fn pole_form_reproduces_the_green_function_on_the_grid() {
    let d = Dimer::new(1.0, 2);
    let on_grid = d.green_on_grid();
    let verts = get_gf_verts(&d.solver);
    let poles = d.solver.get_gf_poles().unwrap();
    let (beta, ntau, n) = (d.solver.beta, d.solver.ntau, poles.n);
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let imtime = poles.imtime(beta, &taus);
    let mut worst = 0.0f64;
    for (v, vert) in verts.iter().enumerate() {
        // the engine's creator of flavour `a` is the operator `n + a`
        let col = vert.op_cre_fl - n;
        for m in 0..=ntau {
            worst = worst.max((on_grid[v][m] - imtime[m][vert.op_ann_fl * n + col]).abs());
        }
    }
    eprintln!("pole form against the grid: max |difference| = {worst:e}");
    assert!(worst <= 1e-9, "pole form against the grid: {worst:e}");
}

/// In the atomic limit the XCA is exact at every order, and the
/// self-energy has a closed form. For the up spin, with the level
/// `h = eps_d - U / 2` (the form of the local Hamiltonian the engine is
/// built with) and the down occupancy `n_d = P_down + P_updown` of the
/// four-level atom:
/// `Sigma(i nu) = n_d U (i nu - h) / (i nu - h - (1 - n_d) U)`, which
/// tends to the Hartree term `U n_d`; the Green's function is the
/// two-pole Lehmann sum.
#[test]
fn sigma_iw_of_the_atom_is_the_closed_form_at_every_order() {
    let (nt, ntau, beta, h, kt, u, eps_d) = (4usize, 128usize, 5.0, 0.02, 5, 1.0, -1.0);
    for order in [1, 2, 3] {
        let hs = build(1, SectorClass::SpinResolved);
        let ham = SingleBand {
            mu: 0.0,
            u: vec![u; nt + 2],
            eps_up: vec![eps_d; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        let mut solver =
            ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Solver::Xca, order, hs, ham);
        solver.solve_atomic();
        solver
            .pp_step(MATSUBARA, &[])
            .expect("the Matsubara step of the atom");
        let nu = ImpuritySolver::matsubara_frequencies(beta, 40);
        let (g, sigma) = (
            solver.get_gf_iw(&nu).unwrap(),
            solver.get_sigma_iw(&nu).unwrap(),
        );
        // the populations of the four-level atom, levels `0`,
        // `eps_d - U / 2`, `-U / 2` (the down level `eps_do = 0`) and `eps_d`
        let weights = [0.0, eps_d - u / 2.0, -u / 2.0, eps_d].map(|e| (-beta * e).exp());
        let z: f64 = weights.iter().sum();
        let n_d = (weights[2] + weights[3]) / z;
        let level = Complex::new(eps_d - u / 2.0, 0.0);
        let (mut worst_g, mut worst_s) = (0.0f64, 0.0f64);
        for (k, &x) in nu.iter().enumerate() {
            let z = Complex::new(0.0, x);
            let want_s = n_d * u * (z - level) / (z - level - (1.0 - n_d) * u);
            let want_g = Complex::new(1.0 - n_d, 0.0) / (z - level)
                + Complex::new(n_d, 0.0) / (z - level - u);
            worst_s = worst_s.max((sigma[k][0] - want_s).abs());
            worst_g = worst_g.max((g[k][0] - want_g).abs());
        }
        let (g_hi, s_hi) = (g[39][0], sigma[39][0]);
        let moment = Complex::new(nu[39], 0.0) * g_hi;
        eprintln!(
            "atomic limit, order {order}: max |G - Lehmann| = {worst_g:e}, max |Sigma - closed form| = {worst_s:e}; i nu G at nu = {:.3}: {}, Sigma there: {} (Hartree {})",
            nu[39],
            moment,
            s_hi,
            u * n_d
        );
        assert!(worst_g <= 1e-8, "order {order}: G of the atom {worst_g:e}");
        assert!(
            worst_s <= 1e-7,
            "order {order}: Sigma of the atom {worst_s:e}"
        );
    }
}

/// On the dimer, `G(i nu)` and `Sigma(i nu)` approach the exact Lehmann
/// sums of the exact diagonalization order by order (measured: `G` 8.1e-2,
/// 4.2e-3, 8.4e-4 and `Sigma` 1.6e-1, 1.8e-2, 2.4e-3 at the orders 1, 2, 3). The exact
/// self-energy is formed with the same Dyson equation: the one-particle
/// block of the engine and the hybridization `Delta(i nu) = v^2 / (i nu
/// - eps_b)` of the bath sites.
#[test]
fn gf_iw_and_sigma_iw_approach_the_lehmann_reference_with_the_order() {
    let (eps_b, v) = (0.5, 0.4);
    let mut worst = Vec::new();
    for order in [1, 2, 3] {
        let d = Dimer::new(1.0, order);
        let (g, sigma) = (
            d.solver.get_gf_iw(&d.nu).unwrap(),
            d.solver.get_sigma_iw(&d.nu).unwrap(),
        );
        let levels = d.solver.xca.as_ref().unwrap().one_body_levels();
        let (mut worst_g, mut worst_s) = (0.0f64, 0.0f64);
        for mode in [0usize, 1] {
            let g_ed = d.ed.greens_iw(mode, &d.nu);
            let i = mode * 2 + mode;
            for (k, &x) in d.nu.iter().enumerate() {
                let z = Complex::new(0.0, x);
                worst_g = worst_g.max((g[k][i] - g_ed[k]).abs());
                let delta = Complex::new(v * v, 0.0) / (z - Complex::new(eps_b, 0.0));
                let s_ed = z - levels[i] - delta - Complex::ONE / g_ed[k];
                worst_s = worst_s.max((sigma[k][i] - s_ed).abs());
            }
        }
        eprintln!(
            "dimer, order {order}: max |G(i nu) - G_ed| = {worst_g:e}, max |Sigma(i nu) - Sigma_ed| = {worst_s:e}"
        );
        worst.push((worst_g, worst_s));
    }
    for k in 1..worst.len() {
        assert!(
            worst[k].0 < worst[k - 1].0 / 3.0,
            "G(i nu) must improve by more than 3 per order: {worst:?}"
        );
        assert!(
            worst[k].1 < worst[k - 1].1 / 3.0,
            "Sigma(i nu) must improve by more than 3 per order: {worst:?}"
        );
    }
    assert!(worst[2].0 <= 2e-3, "G(i nu) at the order 3: {worst:?}");
    assert!(worst[2].1 <= 6e-3, "Sigma(i nu) at the order 3: {worst:?}");
}

/// The equilibrium spectral function by Padé analytic continuation of
/// the Matsubara Green's function is the exact Lehmann spectrum of the
/// atomic limit, where XCA is exact; the zero off-diagonal elements
/// give zero spectra instead of a singular interpolation.
#[test]
fn pade_spectral_of_the_atom_is_the_lehmann_spectrum() {
    let (nt, ntau, beta, h, kt, u, eps_d) = (4usize, 128usize, 5.0, 0.02, 5, 1.0, -1.0);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up: vec![eps_d; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let mut solver =
        ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Solver::Xca, 1, hs, ham);
    solver.solve_atomic();
    solver
        .pp_step(MATSUBARA, &[])
        .expect("the Matsubara step of the atom");
    let weights = [0.0, eps_d - u / 2.0, -u / 2.0, eps_d].map(|e| (-beta * e).exp());
    let z: f64 = weights.iter().sum();
    let n_d = (weights[2] + weights[3]) / z;
    let level = eps_d - u / 2.0;
    let omega = crate::spectral::omega_grid(3.0, 241);
    let eta = 0.05f64;
    let a = solver
        .get_spectral_function_pade(&omega, eta, 16)
        .expect("Padé spectrum of the atom");
    let lorentz = |om: f64, e: f64| eta / (std::f64::consts::PI * ((om - e).powi(2) + eta * eta));
    let mut worst = 0.0f64;
    for (&om, &got) in omega.iter().zip(&a[0]) {
        let want = (1.0 - n_d) * lorentz(om, level) + n_d * lorentz(om, level + u);
        worst = worst.max((got - want).abs());
    }
    println!("Padé atomic spectrum: worst {worst:.3e}");
    assert!(worst < 1e-5, "atomic Padé spectrum: {worst:e}");
    assert!(a[1].iter().all(|&x| x == 0.0), "the off-diagonal spectrum must vanish");
}

/// The Matsubara frequencies are the fermionic ones, ascending; the
/// frequency-axis entries of Ppsc and TCI need a Matsubara step and say
/// so otherwise.
#[test]
fn frequency_axis_entries_need_a_matsubara_step() {
    let (nt, ntau, beta, h, kt) = (4usize, 32usize, 5.0, 0.02, 5);
    let nu = ImpuritySolver::matsubara_frequencies(beta, 3);
    let want: Vec<f64> = (0..3)
        .map(|n| (2 * n + 1) as f64 * std::f64::consts::PI / beta)
        .collect();
    assert_eq!(nu.len(), 3);
    for (a, b) in nu.iter().zip(&want) {
        assert!((a - b).abs() <= 1e-14, "{nu:?} against {want:?}");
    }
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![1.0; nt + 2],
        eps_up: vec![-1.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    fn error_of<T>(r: Result<T, String>, what: &str) -> String {
        match r {
            Err(e) => e,
            Ok(_) => panic!("{what}"),
        }
    }
    for (family, order) in [
        (Solver::Ppsc, 1),
        (Solver::Ppsc, 2),
        (Solver::Tci, 1),
        (Solver::Tci, 2),
        (Solver::Tci, 3),
    ] {
        let solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            order,
            hs.clone(),
            ham.clone(),
        );
        let needs_step = |e: String| e.contains("need a Matsubara step");
        assert!(
            needs_step(error_of(solver.get_gf_poles(), "no pole form")),
            "{family:?} order {order}"
        );
        assert!(
            needs_step(error_of(solver.get_gf_iw(&nu), "no G(i nu)")),
            "{family:?} order {order}"
        );
        assert!(
            needs_step(error_of(solver.get_sigma_iw(&nu), "no Sigma(i nu)")),
            "{family:?} order {order}"
        );
    }
}

/// In the atomic limit the frequency-axis Green's function and self-energy
/// of Ppsc and TCI are the exact closed forms at every order 1..=3.
#[test]
fn frequency_axis_entries_follow_the_atomic_limit_for_ppsc_and_tci() {
    let (nt, ntau, beta, h, kt) = (4usize, 128usize, 5.0, 0.02, 5);
    let (u, eps_d) = (1.0, -1.0);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up: vec![eps_d; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let nu = ImpuritySolver::matsubara_frequencies(beta, 10);
    let weights = [0.0, eps_d - u / 2.0, -u / 2.0, eps_d].map(|e| (-beta * e).exp());
    let z: f64 = weights.iter().sum();
    let n_d = (weights[2] + weights[3]) / z;
    let level = Complex::new(eps_d - u / 2.0, 0.0);
    for (family, order) in [
        (Solver::Ppsc, 1),
        (Solver::Ppsc, 2),
        (Solver::Tci, 1),
        (Solver::Tci, 2),
        (Solver::Tci, 3),
    ] {
        let mut s = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            order,
            hs.clone(),
            ham.clone(),
        );
        s.solve_atomic();
        let _ = s.pp_step(MATSUBARA, &[]);
        let g = s.get_gf_iw(&nu).unwrap();
        let sigma = s.get_sigma_iw(&nu).unwrap();
        let (mut worst_g, mut worst_s) = (0.0f64, 0.0f64);
        for (k, &x) in nu.iter().enumerate() {
            let z = Complex::new(0.0, x);
            let want_s = n_d * u * (z - level) / (z - level - (1.0 - n_d) * u);
            let want_g = Complex::new(1.0 - n_d, 0.0) / (z - level)
                + Complex::new(n_d, 0.0) / (z - level - u);
            worst_g = worst_g.max((g[k][0] - want_g).abs());
            worst_s = worst_s.max((sigma[k][0] - want_s).abs());
        }
        assert!(
            worst_g <= 1e-7,
            "{family:?} order {order} G(i nu): {worst_g:e}"
        );
        assert!(
            worst_s <= 1e-6,
            "{family:?} order {order} Sigma(i nu): {worst_s:e}"
        );
    }
}

/// The frequency-axis entries of Ppsc and TCI agree on the dimer (one
/// Matsubara step from the atomic propagator at orders 1 and 2).
#[test]
fn frequency_axis_entries_of_ppsc_and_tci_agree_on_the_dimer() {
    let (nt, ntau, beta, h, kt) = (5usize, 64usize, 5.0, 0.02, 5);
    let (u, eps_d, eps_b, v) = (1.0, -1.0, 0.5, 0.4);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up: vec![eps_d; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let fwd: Vec<f64> = (0..=ntau)
        .map(|m| v * v * kernel(m as f64 / ntau as f64, eps_b * beta))
        .collect();
    let bwd: Vec<f64> = (0..=ntau)
        .map(|m| {
            let t = (ntau - m) as f64 / ntau as f64;
            -v * v * kernel(t, eps_b * beta)
        })
        .collect();
    let (delta, delta_cc) = (green(&contour, &fwd), green(&contour, &bwd));
    let nu = ImpuritySolver::matsubara_frequencies(beta, 20);
    let make = |family: Solver, order: usize| {
        let mut s = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            order,
            hs.clone(),
            ham.clone(),
        );
        s.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &s);
        let _ = s.pp_step(MATSUBARA, &pp_ints);
        s
    };
    for order in [1usize, 2] {
        let a = make(Solver::Ppsc, order);
        let b = make(Solver::Tci, order);
        let (ga, sa) = (a.get_gf_iw(&nu).unwrap(), a.get_sigma_iw(&nu).unwrap());
        let (gb, sb) = (b.get_gf_iw(&nu).unwrap(), b.get_sigma_iw(&nu).unwrap());
        let (mut dg, mut ds) = (0.0f64, 0.0f64);
        for k in 0..nu.len() {
            for i in 0..ga[k].len() {
                dg = dg.max((ga[k][i] - gb[k][i]).abs());
                ds = ds.max((sa[k][i] - sb[k][i]).abs());
            }
        }
        assert!(dg <= 1e-7, "order {order} G(i nu): {dg:e}");
        assert!(ds <= 1e-5, "order {order} Sigma(i nu): {ds:e}");
    }
}

/// The one-time and real-time two-time correlators of Ppsc and TCI agree
/// with the XCA engine on the dimer at orders 1 and 2.
#[test]
fn correlators_of_ppsc_and_tci_agree_with_xca_on_the_dimer() {
    use crate::xca::bridge::Operator;
    let (nt, ntau, beta, h, kt) = (5usize, 64usize, 5.0, 0.02, 5);
    let (u, eps_d, eps_b, v) = (1.0, -1.0, 0.5, 0.4);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up: vec![eps_d; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let fwd: Vec<f64> = (0..=ntau)
        .map(|m| v * v * kernel(m as f64 / ntau as f64, eps_b * beta))
        .collect();
    let bwd: Vec<f64> = (0..=ntau)
        .map(|m| {
            let t = (ntau - m) as f64 / ntau as f64;
            -v * v * kernel(t, eps_b * beta)
        })
        .collect();
    let (delta, delta_cc) = (green(&contour, &fwd), green(&contour, &bwd));
    let n_up = Operator::number(&hs, 0, 0).unwrap();
    let n_dn = Operator::number(&hs, 0, 1).unwrap();
    let build_solver = |family: Solver, order: usize| {
        let mut s = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            order,
            hs.clone(),
            ham.clone(),
        );
        s.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &s);
        if matches!(family, Solver::Xca) {
            s.pp_step(MATSUBARA, &pp_ints).expect("XCA Matsubara");
        } else {
            for _ in 0..12 {
                s.pp_step(MATSUBARA, &pp_ints);
            }
        }
        s
    };
    for order in [1usize, 2] {
        let xca = build_solver(Solver::Xca, order);
        let xca_eq = xca.get_default_correlators().unwrap();
        for family in [Solver::Ppsc, Solver::Tci] {
            let mut s = build_solver(family, order);
            let eq = s.get_default_correlators().unwrap();
            let mut worst_eq = 0.0f64;
            for ((name, got), (_, want)) in eq.iter().zip(&xca_eq) {
                let d = got
                    .iter()
                    .zip(want)
                    .map(|(a, b)| (*a - *b).abs())
                    .fold(0.0f64, f64::max);
                worst_eq = worst_eq.max(d);
                assert!(d <= 5e-6, "{family:?} order {order} {name}: {d:e}");
            }
            let mut xca_rt = build_solver(Solver::Xca, order);
            let pp_ints = get_pp_ints(&delta, &delta_cc, &s);
            xca_rt.set_t0();
            s.set_t0();
            for tstp in 0..=kt as i64 {
                xca_rt.pp_step(tstp, &pp_ints);
                s.pp_step(tstp, &pp_ints);
            }
            let a = s
                .get_correlator_tstp(&[&n_up], &[&n_dn], kt as i64, &pp_ints)
                .unwrap();
            let b = xca_rt
                .get_correlator_tstp(&[&n_up], &[&n_dn], kt as i64, &pp_ints)
                .unwrap();
            let (mut dr, mut dl, mut dm) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..=kt as i64 {
                dr = dr.max(
                    (a[0].ret.raw_block_at(kt as i64, j)[0]
                        - b[0].ret.raw_block_at(kt as i64, j)[0])
                        .abs(),
                );
                dl = dl.max(
                    (a[0].less.raw_block_at(j, kt as i64)[0]
                        - b[0].less.raw_block_at(j, kt as i64)[0])
                        .abs(),
                );
            }
            for m in 0..=ntau as i64 {
                dm = dm
                    .max((a[0].lmix.raw_block_at(0, m)[0] - b[0].lmix.raw_block_at(0, m)[0]).abs());
            }
            eprintln!(
                "{family:?} order {order}: eq {worst_eq:e}, real-time ret {dr:e} less {dl:e} lmix {dm:e}"
            );
            assert!(
                dr <= 1e-6 && dl <= 1e-6 && dm <= 1e-6,
                "{family:?} order {order}: ret {dr:e}, less {dl:e}, lmix {dm:e}"
            );
        }
    }
}

/// The third-order TCI frequency-axis entries and correlators against
/// the XCA engine on the dimer. Heavy: the order 3 chains and rings on
/// the 64-point Matsubara grid; ignored by default and registered in
/// `scripts/heavy_gates.list`.
#[test]
#[ignore = "heavy: TCI(3) frequency axis and correlators against XCA on the dimer"]
fn tci_order3_frequency_axis_and_correlators_match_xca() {
    let (nt, ntau, beta, h, kt) = (5usize, 64usize, 5.0, 0.02, 5);
    let (u, eps_d, eps_b, v) = (1.0, -1.0, 0.5, 0.4);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up: vec![eps_d; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let fwd: Vec<f64> = (0..=ntau)
        .map(|m| v * v * kernel(m as f64 / ntau as f64, eps_b * beta))
        .collect();
    let bwd: Vec<f64> = (0..=ntau)
        .map(|m| {
            let t = (ntau - m) as f64 / ntau as f64;
            -v * v * kernel(t, eps_b * beta)
        })
        .collect();
    let (delta, delta_cc) = (green(&contour, &fwd), green(&contour, &bwd));
    let build_solver = |family: Solver| {
        let mut s = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            3,
            hs.clone(),
            ham.clone(),
        );
        s.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &s);
        if family == Solver::Xca {
            s.pp_step(MATSUBARA, &pp_ints).expect("XCA Matsubara");
        } else {
            for _ in 0..12 {
                s.pp_step(MATSUBARA, &pp_ints);
            }
        }
        s
    };
    let xca = build_solver(Solver::Xca);
    let tci = build_solver(Solver::Tci);
    let nu = ImpuritySolver::matsubara_frequencies(beta, 10);
    let (ga, sa) = (xca.get_gf_iw(&nu).unwrap(), xca.get_sigma_iw(&nu).unwrap());
    let (gb, sb) = (tci.get_gf_iw(&nu).unwrap(), tci.get_sigma_iw(&nu).unwrap());
    let (mut dg, mut ds) = (0.0f64, 0.0f64);
    for k in 0..nu.len() {
        for i in 0..ga[k].len() {
            dg = dg.max((ga[k][i] - gb[k][i]).abs());
            ds = ds.max((sa[k][i] - sb[k][i]).abs());
        }
    }
    assert!(dg <= 1e-4, "order 3 G(i nu): {dg:e}");
    assert!(ds <= 1e-4, "order 3 Sigma(i nu): {ds:e}");
    let xca_eq = xca.get_default_correlators().unwrap();
    let tci_eq = tci.get_default_correlators().unwrap();
    for ((name, a), (_, b)) in tci_eq.iter().zip(&xca_eq) {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0f64, f64::max);
        assert!(d <= 1e-4, "order 3 correlator {name}: {d:e}");
    }
}

/// In the atomic limit the one-time correlators of Ppsc and TCI follow
/// XCA at every supported order (order 3 for TCI).
#[test]
fn correlators_of_ppsc_and_tci_follow_xca_in_the_atomic_limit() {
    let (nt, ntau, beta, h, kt) = (5usize, 128usize, 5.0, 0.02, 5);
    let (u, eps_d) = (1.0, -1.0);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![u; nt + 2],
        eps_up: vec![eps_d; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let make = |family: Solver, order: usize| {
        let mut s = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            family,
            order,
            hs.clone(),
            ham.clone(),
        );
        s.solve_atomic();
        let _ = s.pp_step(MATSUBARA, &[]);
        s
    };
    for (family, order) in [
        (Solver::Ppsc, 1),
        (Solver::Ppsc, 2),
        (Solver::Tci, 1),
        (Solver::Tci, 2),
        (Solver::Tci, 3),
    ] {
        let xca = make(Solver::Xca, order).get_default_correlators().unwrap();
        let got = make(family, order).get_default_correlators().unwrap();
        for ((name, a), (_, b)) in got.iter().zip(&xca) {
            let d = a
                .iter()
                .zip(b)
                .map(|(x, y)| (*x - *y).abs())
                .fold(0.0f64, f64::max);
            assert!(d <= 1e-6, "{family:?} order {order} {name}: {d:e}");
        }
    }
}
