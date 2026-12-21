// Project : nQIST
// File    : tests/holstein_dimer/main.rs
// Purpose : Hubbard-Holstein benchmark: single-band Hubbard impurity
//           with an Einstein phonon coupled to the doublon (the PPSC
//           Holstein vertex, D0 = g D_free g), both spins hybridizing
//           with one bath site each, against exact diagonalization of
//           the joint fermion + phonon space (16 Fock states x nph
//           phonon levels) through the ED module.
//
//           Boson-line convention: `BosonBath` carries the forward and
//           the backward boson channel, which for bosons are the same
//           physical line (`D(beta - tau) = D(tau)`). The solver
//           counts the vertex once (`ImpuritySolver::set_boson_bath`
//           scales each channel by 1/2), so the bath coupling `g` is
//           the Hamiltonian coupling `lambda` in
//           `H_ph = omega0 b^dag b + lambda docc (b + b^dag)`: the
//           X = b + b^dag propagator of
//           `boson::green_from_eps_phonon` scaled by g(t) g(t') is
//           the correlator of `g docc X`. The PPSC Holstein driver
//           counts the line twice; its coupling maps to
//           `g = sqrt(2) g_ppsc` here (see tests/ppsc_ref). The
//           frequency is chosen != 1 so that a wrong normalization
//           (g omega0, g / omega0, ...) gives a visibly different
//           exact reference.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};
use nqist::dmft::set_bwd_from_fwd_mat;
use nqist::ed::{BathCoupling, EdReference, PhononCoupling, PhononSpec};
use nqist::hamilton::LocalHamiltonian;
use nqist::hamilton::LocalHamiltonian::SingleBand;
use nqist::hilbert::{HilbertSpace, SectorClass, build};
use nqist::ppsc::nca::{BosonBath, GfVertex, Hybridization};
use nqist::solver::{ImpuritySolver, Solver};

const BETA: f64 = 5.0;
const NTAU: usize = 64;
const NT: usize = 6;
const U_HUB: f64 = 2.0;
const V: f64 = 0.4;
const EPS_B: f64 = 0.5;
const OMEGA: f64 = 0.7;
const G_EP: f64 = 0.4;
const NPH: usize = 12;

/// Doublon string `n_up n_dn` (the Holstein vertex).
const DOCC: [(usize, bool); 4] = [(0, true), (0, false), (1, true), (1, false)];

/// Particle-hole symmetric single-band Hubbard series (`eps = 0`).
fn mk_ham(u: f64, len: usize) -> LocalHamiltonian {
    SingleBand {
        mu: 0.0,
        u: vec![u; len],
        eps_up: vec![0.0; len],
        eps_do: vec![0.0; len],
    }
}

/// Dimer bath: one site per spin, couplings scaled by `vscale`.
fn bath_scaled(vscale: f64) -> [BathCoupling; 2] {
    [
        BathCoupling {
            imp_mode: 0,
            eps: EPS_B,
            v: V * vscale,
        },
        BathCoupling {
            imp_mode: 1,
            eps: EPS_B,
            v: V * vscale,
        },
    ]
}

/// Dimer bath at full hybridization.
fn bath() -> [BathCoupling; 2] {
    bath_scaled(1.0)
}

/// Phonon mode coupled to the doublon through the constant `lambda`.
fn phonon(lambda: f64, nph: usize, len: usize) -> PhononSpec {
    PhononSpec {
        nph,
        omega: OMEGA,
        couplings: vec![PhononCoupling {
            ops: DOCC.to_vec(),
            lambda: vec![lambda; len],
        }],
    }
}

/// Phonon mode with a time-dependent coupling series `gvec`.
fn phonon_series(gvec: &[f64]) -> PhononSpec {
    PhononSpec {
        nph: NPH,
        omega: OMEGA,
        couplings: vec![PhononCoupling {
            ops: DOCC.to_vec(),
            lambda: gvec.to_vec(),
        }],
    }
}

/// Exact reference with the phonon coupled to the doublon with the
/// constant `lambda` on `nph` retained levels.
fn ed_reference(ham: &LocalHamiltonian, lambda: f64, nph: usize, vscale: f64) -> EdReference {
    let hs = build(1, SectorClass::SpinResolved);
    EdReference::build_with_phonon(
        ham,
        &hs,
        &bath_scaled(vscale),
        &[],
        BETA,
        Some(&phonon(lambda, nph, NT + 2)),
    )
}

fn k_tau(tau: f64, w: f64) -> f64 {
    -(-w * tau).exp() / (1.0 + (-BETA * w).exp())
}

/// Boson bath of the coupling series `gvec`: the `g(t) g(t')`-scaled
/// free phonon propagator with both boson channels (the solver counts
/// the vertex once) and the doublon vertex blocks.
fn boson_bath(hs: &HilbertSpace, nt: usize, ntau: usize, h: f64, gvec: &[f64]) -> BosonBath {
    let mut d0 = nqist::boson::green_from_eps_phonon(nt, ntau, BETA, h, OMEGA);
    nqist::boson::scale_phonon(&mut d0, gvec);
    let bcontour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, BETA);
    let mut d0_cc = ContourGreen::new(&bcontour, Sign::Bose, Complex::ZERO);
    nqist::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
    for tstp in 0..=(nt as i64) {
        nqist::boson::set_bwd_from_fwd_boson_tstp(tstp, &mut d0_cc, &d0);
    }
    BosonBath {
        d0,
        d0_cc,
        blocks: nqist::boson::docc_blocks(hs),
    }
}

/// Spin up / down Green's-function vertices.
fn spin_verts(hs: &HilbertSpace) -> [GfVertex; 2] {
    [
        GfVertex {
            op_ann_fl: hs.flavor(0, 0, false),
            op_cre_fl: hs.flavor(0, 0, true),
        },
        GfVertex {
            op_ann_fl: hs.flavor(0, 1, false),
            op_cre_fl: hs.flavor(0, 1, true),
        },
    ]
}

/// Hybridization channels of the spin-symmetric single-level bath
/// `delta` (forward + backward for both spins).
fn spin_ints<'a>(
    hs: &HilbertSpace,
    delta: &'a ContourGreen,
    delta_cc: &'a ContourGreen,
) -> [Hybridization<'a>; 4] {
    [
        Hybridization {
            delta,
            op_cre_fl: hs.flavor(0, 0, true),
            op_ann_fl: hs.flavor(0, 0, false),
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: delta_cc,
            op_cre_fl: hs.flavor(0, 0, false),
            op_ann_fl: hs.flavor(0, 0, true),
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta,
            op_cre_fl: hs.flavor(0, 1, true),
            op_ann_fl: hs.flavor(0, 1, false),
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: delta_cc,
            op_cre_fl: hs.flavor(0, 1, false),
            op_ann_fl: hs.flavor(0, 1, true),
            fermion: true,
            backward: true,
        },
    ]
}

/// Solve the Holstein dimer impurity at expansion order `order` on
/// the Matsubara axis and return the spin-up / spin-down Green's
/// functions plus the number of pseudo-particle iterations.
fn solve_holstein(
    ham: &LocalHamiltonian,
    solver_kind: Solver,
    order: usize,
    vscale: f64,
    g: f64,
    ntau: usize,
    pp_iters: usize,
) -> (Vec<Vec<f64>>, usize) {
    let hs = build(1, SectorClass::SpinResolved);
    let mut solver = ImpuritySolver::with_solver(
        NT,
        ntau,
        BETA,
        0.02,
        5,
        solver_kind,
        order,
        hs.clone(),
        ham.clone(),
    );
    solver.solve_atomic();
    solver.set_boson_bath(Some(boson_bath(&hs, NT, ntau, 0.02, &vec![g; NT + 2])));

    let contour = Contour::new(NT as i64, ntau as i64, 1, 1, 0.1, BETA);
    let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=ntau {
        let t = BETA * m as f64 / ntau as f64;
        delta.mat.block_mut(m)[0] = Complex::new((V * vscale).powi(2) * k_tau(t, EPS_B), 0.0);
    }
    let mut delta_cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut delta_cc, &delta);
    let pp_ints = spin_ints(&hs, &delta, &delta_cc);
    let verts = spin_verts(&hs);

    let mut last: Vec<Vec<f64>> = Vec::new();
    let mut iters = 0usize;
    for it in 0..pp_iters {
        solver.pp_step(-1, &pp_ints);
        let g = solver.get_spgf_mat(&verts, &pp_ints);
        let cur: Vec<Vec<f64>> = g
            .iter()
            .map(|row| row.iter().map(|z| z.re).collect())
            .collect();
        iters = it + 1;
        if !last.is_empty() {
            let diff = last
                .iter()
                .flatten()
                .zip(cur.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            if diff < 1.0e-10 {
                last = cur;
                break;
            }
        }
        last = cur;
    }
    (last, iters)
}

/// Matsubara solution with the library's single-line convention:
/// `G_EP` is the Hamiltonian coupling.
fn solve_matsubara(
    ham: &LocalHamiltonian,
    solver_kind: Solver,
    order: usize,
    vscale: f64,
) -> (Vec<Vec<f64>>, usize) {
    solve_holstein(ham, solver_kind, order, vscale, G_EP, NTAU, 200)
}

fn main() {
    println!("run via cargo test --test holstein_dimer");
}

// ------------------------------------------------------------------
// ED module self-checks with the phonon mode
// ------------------------------------------------------------------

#[test]
fn holstein_dimer_ed_selfchecks() {
    let ham = mk_ham(U_HUB, NT + 2);
    let ed = ed_reference(&ham, G_EP, NPH, 1.0);
    assert_eq!(ed.dim(), 16 * NPH);
    assert_eq!(ed.nmodes(), 4);
    // canonical identity G^>(0) - G^<(0) = -i on every fermionic mode
    for m in 0..4 {
        let d = ed.greens_gtr(m, 0.0) - ed.greens_les(m, 0.0) + Complex::new(0.0, 1.0);
        assert!((d * d.conj()).re < 1e-18, "mode {m}: {d:?}");
    }
    // lambda = 0: the phonon degrees of freedom decouple and the
    // exact Green's functions equal the fermion-only reference
    let hs = build(1, SectorClass::SpinResolved);
    let ed0 = EdReference::build(&ham, &hs, &bath(), &[], BETA);
    let ed_ph0 = ed_reference(&ham, 0.0, 4, 1.0);
    for m in 0..2 {
        for i in [1usize, 8, 16, 32, 48, 63] {
            let tau = BETA * i as f64 / 64.0;
            let d = (ed_ph0.greens_tau(m, tau) - ed0.greens_tau(m, tau)).abs();
            assert!(d < 1e-12, "lambda = 0, mode {m} tau {tau}: {d:.3e}");
        }
    }
    // spin symmetry of the exact reference
    for i in [1usize, 8, 16, 32, 48, 63] {
        let tau = BETA * i as f64 / 64.0;
        let d = (ed.greens_tau(0, tau) - ed.greens_tau(1, tau)).abs();
        assert!(d < 1e-12, "spin symmetry at tau {tau}: {d:.3e}");
    }
    // phonon-number closed form in the atomic limit (no bath, the
    // doublon is an exact eigenstate projector): <n_ph> = n_B(omega0)
    // + P_d (g / omega0)^2 with the Boltzmann doublon weight P_d
    // (particle-hole form: E_0 = 0, E_s = -U/2, E_d = -g^2 / omega0)
    let ed_at =
        EdReference::build_with_phonon(&ham, &hs, &[], &[], BETA, Some(&phonon(G_EP, NPH, NT + 2)));
    let e_d = -G_EP * G_EP / OMEGA;
    let z = 1.0 + 2.0 * (BETA * U_HUB * 0.5).exp() + (-BETA * e_d).exp();
    let p_d = (-BETA * e_d).exp() / z;
    let n_b = 1.0 / ((BETA * OMEGA).exp() - 1.0);
    let want = n_b + p_d * (G_EP / OMEGA).powi(2);
    let got = ed_at.phonon_number();
    let p_d_ed = ed_at
        .expectation(&[(0, true), (0, false), (1, true), (1, false)])
        .re;
    println!(
        "holstein atomic <n_ph>: {got:.12} vs closed form {want:.12} (P_d {p_d:.6}, ED {p_d_ed:.6})"
    );
    assert!(
        (p_d_ed - p_d).abs() < 1e-8,
        "doublon weight {p_d_ed} vs {p_d}"
    );
    assert!((got - want).abs() < 1e-7, "{got} vs {want}");
    // truncation convergence of the exact Green's function
    let g = |nph: usize| -> Vec<f64> {
        let e = ed_reference(&ham, G_EP, nph, 1.0);
        (1..=32)
            .map(|i| e.greens_tau(0, BETA * i as f64 / 32.0))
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
    println!("holstein dimer phonon truncation: |G6 - G9| {d69:.3e}, |G9 - G12| {d912:.3e}");
    assert!(d912 < 1e-2 * d69 && d912 < 1e-7, "{d69:.3e} -> {d912:.3e}");
}

// ------------------------------------------------------------------
// boson-line convention of the library
// ------------------------------------------------------------------

/// Library convention gate: the bath coupling `g` is the Hamiltonian
/// `lambda` (the phonon line is counted once). Near the atomic limit
/// the NCA error (a few 1e-4) is far below the model difference of
/// the PPSC doubled convention (`lambda = sqrt(2) g`), so the two
/// references are clearly separated.
#[test]
fn holstein_library_counts_single_boson_line() {
    let ham = mk_ham(U_HUB, NT + 2);
    let vscale = 0.1;
    let (g, _) = solve_matsubara(&ham, Solver::Ppsc, 1, vscale);
    let error = |lambda: f64| -> f64 {
        let ed = ed_reference(&ham, lambda, NPH, vscale);
        let mut err = 0.0f64;
        for m in 1..NTAU {
            err = err.max((g[0][m] - ed.greens_tau(0, BETA * m as f64 / NTAU as f64)).abs());
        }
        err
    };
    let physical = error(G_EP);
    let ppsc = error(G_EP * 2.0f64.sqrt());
    println!(
        "library convention: |G - ED(lambda=g)| {physical:.3e}, |G - ED(lambda=sqrt(2) g)| {ppsc:.3e}"
    );
    assert!(
        physical * 5.0 < ppsc,
        "the library coupling must be the Hamiltonian lambda: {physical:.3e} vs {ppsc:.3e}"
    );
}

// ------------------------------------------------------------------
// equilibrium dimer: NCA / OCA against the phonon ED (single line)
// ------------------------------------------------------------------

fn dimer_error(solver_kind: Solver, order: usize, vscale: f64) -> f64 {
    let ham = mk_ham(U_HUB, NT + 2);
    let ed = ed_reference(&ham, G_EP, NPH, vscale);
    let (g, _) = solve_matsubara(&ham, solver_kind, order, vscale);
    let mut err = 0.0f64;
    for o in 0..2 {
        for m in 1..NTAU {
            err = err.max((g[o][m] - ed.greens_tau(o, BETA * m as f64 / NTAU as f64)).abs());
        }
    }
    err
}

/// Coupling-normalization scan: the solver counts one boson line of
/// the bath coupling `g`; the exact reference must use the SAME
/// `lambda = g` in `H_ph = lambda docc (b + b^dag)`. With omega0 = 0.7
/// the candidate normalizations `g omega0`, `g / omega0`,
/// `g omega0^2`, `g / omega0^2` and the PPSC doubled convention
/// (`sqrt(2) g`) give different references, and only `lambda = g`
/// agrees with the solver to the NCA accuracy. Run near the atomic
/// limit (V = 0.04), where the NCA error (~5e-4) is far below the
/// model change of a wrong normalization (the phonon effect on G is
/// ~1.7e-2).
#[test]
fn holstein_coupling_normalization_scan() {
    check_holstein_coupling_normalization_scan(Solver::Ppsc);
}

/// Solver-selection parity: XCA order 1 on the same gates as `holstein_coupling_normalization_scan`.
#[test]
fn holstein_coupling_normalization_scan_xca() {
    check_holstein_coupling_normalization_scan(Solver::Xca);
}

/// `holstein_coupling_normalization_scan` for a solver selection.
fn check_holstein_coupling_normalization_scan(sel: Solver) {
    let ham = mk_ham(U_HUB, NT + 2);
    let vscale = 0.1;
    let (g, _) = solve_matsubara(&ham, sel, 1, vscale);
    let error = |lambda: f64| -> f64 {
        let ed = ed_reference(&ham, lambda, NPH, vscale);
        let mut err = 0.0f64;
        for m in 1..NTAU {
            err = err.max((g[0][m] - ed.greens_tau(0, BETA * m as f64 / NTAU as f64)).abs());
        }
        err
    };
    let right = error(G_EP);
    let wrong: Vec<(&str, f64)> = [
        ("g omega0", G_EP * OMEGA),
        ("g / omega0", G_EP / OMEGA),
        ("g omega0^2", G_EP * OMEGA * OMEGA),
        ("g / omega0^2", G_EP / (OMEGA * OMEGA)),
        ("sqrt(2) g (PPSC convention)", G_EP * 2.0f64.sqrt()),
        ("0", 0.0),
    ]
    .iter()
    .map(|(name, lam)| (*name, error(*lam)))
    .collect();
    println!("normalization scan: lambda = g err {right:.3e}; other candidates {wrong:?}");
    for (name, e) in &wrong {
        assert!(
            right < 0.2 * e,
            "lambda = g must be the best match: {right:.3e} vs {name} {e:.3e}"
        );
    }
}

/// Hybridization-scaling diagnostic with the phonon: the NCA dimer
/// error follows the leading missing diagrams; a defect in the boson
/// vertex algebra would not follow the scaling.
#[test]
fn holstein_dimer_nca_scaling() {
    check_holstein_dimer_nca_scaling(Solver::Ppsc);
}

/// `holstein_dimer_nca_scaling` for the order-1 solver selection.
fn check_holstein_dimer_nca_scaling(sel: Solver) {
    let full = dimer_error(sel, 1, 1.0);
    let half = dimer_error(sel, 1, 0.5);
    println!("scaling [holstein]: NCA err {full:.6e} at V, {half:.6e} at V/2");
    assert!(
        half < 0.5 * full,
        "errors must shrink with the hybridization: {full:.6e} vs {half:.6e}"
    );
}

/// Solver-selection parity: XCA order 1 on the hybridization-scaling
/// diagnostic, same assertion as `holstein_dimer_nca_scaling`.
#[test]
fn holstein_dimer_nca_scaling_xca() {
    check_holstein_dimer_nca_scaling(Solver::Xca);
}

/// Equilibrium gate: NCA and OCA against the phonon ED with the
/// physical single boson line. The budgets are absolute and
/// calibrated on the validated run.
#[test]
fn holstein_dimer_nca_oca_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let ed = ed_reference(&ham, G_EP, NPH, 1.0);
    let mut errors = Vec::new();
    for order in [1usize, 2] {
        let (g, iters) = solve_matsubara(&ham, Solver::Ppsc, order, 1.0);
        let mut err = [0.0f64; 2];
        for o in 0..2 {
            for m in 1..NTAU {
                err[o] =
                    err[o].max((g[o][m] - ed.greens_tau(o, BETA * m as f64 / NTAU as f64)).abs());
            }
        }
        println!(
            "holstein order {order} ({iters} pp iterations): max |G-Ged| up {:+.6e} dn {:+.6e}",
            err[0], err[1]
        );
        assert!((err[0] - err[1]).abs() < 1e-8, "spin symmetry: {err:?}");
        errors.push(err[0]);
    }
    assert!(errors[0] < 5.0e-2, "NCA: {errors:?}");
    assert!(errors[1] < 1.0e-2, "OCA: {errors:?}");
}

/// Solver-selection parity: the XCA backbone (order 1 = XCA(1),
/// order 2 = XCA(1)+XCA(2)) against the same phonon ED, same budgets
/// as the PPSC NCA/OCA gate above.
#[test]
fn holstein_dimer_xca_nca_oca_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let ed = ed_reference(&ham, G_EP, NPH, 1.0);
    let mut errors = Vec::new();
    for order in [1usize, 2] {
        let (g, iters) = solve_matsubara(&ham, Solver::Xca, order, 1.0);
        let mut err = [0.0f64; 2];
        for o in 0..2 {
            for m in 1..NTAU {
                err[o] =
                    err[o].max((g[o][m] - ed.greens_tau(o, BETA * m as f64 / NTAU as f64)).abs());
            }
        }
        println!(
            "holstein XCA order {order} ({iters} pp iterations): max |G-Ged| up {:+.6e} dn {:+.6e}",
            err[0], err[1]
        );
        assert!((err[0] - err[1]).abs() < 1e-8, "spin symmetry: {err:?}");
        errors.push(err[0]);
    }
    assert!(errors[0] < 5.0e-2, "XCA(1): {errors:?}");
    assert!(errors[1] < 1.0e-2, "XCA(2): {errors:?}");
}

/// `Solver::Tci` on the same phonon ED in equilibrium at orders 1 and
/// 2, with the boson line of the Holstein bath in the chains and the
/// rings, and the parity with the native kernels of `Solver::Ppsc`.
/// Measured (release): order 1 identical to the native NCA
/// (`|Tci - Ppsc| = 0`, `|G - G_ed|` 4.021e-2 both spins), order 2
/// `|Tci - Ppsc|` 1.027e-10 and `|G - G_ed|` 4.573e-3; the same
/// budgets as the NCA/OCA and XCA gates above.
#[test]
fn holstein_dimer_tci_nca_oca_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let ed = ed_reference(&ham, G_EP, NPH, 1.0);
    let mut errors = Vec::new();
    for order in [1usize, 2] {
        let (g, iters) = solve_matsubara(&ham, Solver::Tci, order, 1.0);
        let (p, _) = solve_matsubara(&ham, Solver::Ppsc, order, 1.0);
        let mut err = [0.0f64; 2];
        let mut parity = [0.0f64; 2];
        for o in 0..2 {
            for m in 1..NTAU {
                err[o] =
                    err[o].max((g[o][m] - ed.greens_tau(o, BETA * m as f64 / NTAU as f64)).abs());
                parity[o] = parity[o].max((g[o][m] - p[o][m]).abs());
            }
        }
        println!(
            "holstein TCI order {order} ({iters} pp iterations): max |G-Ged| up {:+.6e} dn {:+.6e}, |Tci-Ppsc| up {:.3e} dn {:.3e}",
            err[0], err[1], parity[0], parity[1]
        );
        assert!((err[0] - err[1]).abs() < 1e-8, "spin symmetry: {err:?}");
        assert!(
            parity[0] < 1.0e-8 && parity[1] < 1.0e-8,
            "parity with Ppsc: {parity:?}"
        );
        errors.push(err[0]);
    }
    assert!(errors[0] < 5.0e-2, "TCI(1): {errors:?}");
    assert!(errors[1] < 1.0e-2, "TCI(2): {errors:?}");
}

/// `Solver::Tci` with the bosonic line at the third order in
/// equilibrium, against the exact Holstein reference: the third-order
/// chains (Form S) and rings with the phonon. Heavy.
#[test]
#[ignore = "heavy: TCI order 3 with the phonon; registered in scripts/heavy_gates.list"]
fn holstein_dimer_tci_xca3_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let ed = ed_reference(&ham, G_EP, NPH, 1.0);
    let (g, iters) = solve_matsubara(&ham, Solver::Tci, 3, 1.0);
    let mut err = [0.0f64; 2];
    for o in 0..2 {
        for m in 1..NTAU {
            err[o] = err[o].max((g[o][m] - ed.greens_tau(o, BETA * m as f64 / NTAU as f64)).abs());
        }
    }
    println!(
        "holstein TCI order 3 ({iters} pp iterations): max |G-Ged| up {:+.6e} dn {:+.6e}",
        err[0], err[1]
    );
    assert!((err[0] - err[1]).abs() < 1e-8, "spin symmetry: {err:?}");
    assert!(err[0] < 2.0e-3, "TCI(3): {err:?}");
}

// ------------------------------------------------------------------
// real-time dimer: stationarity + g quench against EdEvolution
// ------------------------------------------------------------------

/// Real-time solver state of the Holstein dimer, with its fermionic
/// bath (forward / backward hybridization): the OCA vertex diagrams of
/// the real-time G need the hybridization list, which the caller
/// rebuilds with `spin_ints` from this pair.
struct RtRun {
    solver: ImpuritySolver,
    verts: [GfVertex; 2],
    bath: (ContourGreen, ContourGreen),
}

#[allow(clippy::too_many_arguments)]
fn run_realtime(
    solver_kind: Solver,
    order: usize,
    gvec: &[f64],
    vscale: f64,
    nt_rt: usize,
    ntau: usize,
    h_rt: f64,
) -> RtRun {
    use std::time::Instant;

    let kt = 5usize;
    let len = nt_rt + 2;
    let ham = mk_ham(U_HUB, len);

    let contour = Contour::new(nt_rt as i64, ntau as i64, 1, 1, h_rt * nt_rt as f64, BETA);
    // TTI single-level bath propagator from the KB dyson solvers
    let mk_level = |eps: f64| -> ContourGreen {
        let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let sig = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let mut hf = kadanoffbaym::types::TimeFunction::zeros(nt_rt, 1, 1);
        for tstp in -1..=(nt_rt as i64) {
            hf.block_mut(tstp)[0] = Complex::new(eps, 0.0);
        }
        kadanoffbaym::dyson::dyson_mat(
            &mut g,
            &sig,
            0.0,
            &hf,
            BETA,
            kt as i64,
            kadanoffbaym::base::MatsubaraMethod::Fixpoint,
            true,
            None,
            1e-12,
        );
        kadanoffbaym::dyson::dyson_start(&mut g, 0.0, &hf, &sig, BETA, h_rt, kt as i64);
        for tstp in (kt as i64 + 1)..=(nt_rt as i64) {
            kadanoffbaym::dyson::dyson_timestep(
                tstp, &mut g, 0.0, &hf, &sig, BETA, h_rt, kt as i64,
            );
        }
        g
    };
    let lvl = mk_level(EPS_B);
    let scale_green = |g: &ContourGreen, w: f64| -> ContourGreen {
        let wc = Complex::new(w, 0.0);
        let mut out = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for n in 0..=(nt_rt as i64) {
            for jj in 0..=n {
                out.ret.block_mut(out.ret.idx(n, jj))[0] = g.ret.block(g.ret.idx(n, jj))[0] * wc;
                out.less.block_mut(out.less.idx(jj, n))[0] =
                    g.less.block(g.less.idx(jj, n))[0] * wc;
            }
            for m in 0..=(ntau as i64) {
                out.lmix.raw_block_at_mut(n, m)[0] = g.lmix.raw_block_at(n, m)[0] * wc;
            }
        }
        for m in 0..=(ntau as i64) {
            out.mat.block_mut(m as usize)[0] = g.mat.block(m as usize)[0] * wc;
        }
        out
    };
    let mk_pair = |lvl: &ContourGreen, v: f64| -> (ContourGreen, ContourGreen) {
        let fwd = scale_green(lvl, v * v);
        let mut cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        set_bwd_from_fwd_mat(&mut cc, &fwd);
        for t in 0..=(nt_rt as i64) {
            nqist::dmft::set_bwd_from_fwd_tstp(t, &mut cc, &fwd);
        }
        (fwd, cc)
    };
    let hs = build(1, SectorClass::SpinResolved);
    let verts = spin_verts(&hs);

    let started = Instant::now();
    let mut solver = ImpuritySolver::with_solver(
        nt_rt,
        ntau,
        BETA,
        h_rt,
        kt,
        solver_kind,
        order,
        hs.clone(),
        ham,
    );
    solver.solve_atomic();
    solver.set_boson_bath(Some(boson_bath(&hs, nt_rt, ntau, h_rt, gvec)));
    let zero = || ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let (delta, delta_cc) = if vscale == 0.0 {
        (zero(), zero())
    } else {
        mk_pair(&lvl, V * vscale)
    };
    let pp_ints = spin_ints(&hs, &delta, &delta_cc);
    let mut last: Vec<f64> = Vec::new();
    let mut iters = 0usize;
    for iter in 1..=200 {
        solver.pp_step(-1, &pp_ints);
        let g = solver.get_spgf_mat(&verts, &pp_ints);
        let cur: Vec<f64> = g.iter().flatten().map(|z| z.re).collect();
        iters = iter;
        let converged =
            !last.is_empty() && last.iter().zip(&cur).all(|(a, b)| (a - b).abs() < 1.0e-10);
        if converged {
            break;
        }
        last = cur;
    }
    solver.set_t0();
    let ints: &[Hybridization] = if vscale == 0.0 { &[] } else { &pp_ints[..] };
    for tstp in 0..=(kt as i64) {
        solver.pp_step(tstp, ints);
    }
    for tstp in (kt + 1) as i64..=(nt_rt as i64) {
        solver.extrapolate_timestep(tstp - 1);
        solver.pp_step(tstp, ints);
    }
    eprintln!(
        "[holstein m={order} vscale {vscale}] equilibrium {iters} iterations, total {:.2?}",
        started.elapsed()
    );
    RtRun {
        solver,
        verts,
        bath: (delta, delta_cc),
    }
}

/// Largest drift of the equal-time observables away from their
/// `tstp = 0` values over the stored real-time rows.
fn obs_drift(run: &mut RtRun, nt_rt: usize) -> f64 {
    run.solver.update_density_matrix(0);
    let obs0 = nqist::observable::update_exp_vals(&run.solver, 0);
    let mut drift = 0.0f64;
    for tstp in 1..=nt_rt as i64 {
        run.solver.update_density_matrix(tstp);
        let obs = nqist::observable::update_exp_vals(&run.solver, tstp);
        drift = drift
            .max((obs.n_up - obs0.n_up).abs())
            .max((obs.n_dn - obs0.n_dn).abs())
            .max((obs.docc - obs0.docc).abs())
            .max((obs.e_int - obs0.e_int).abs());
    }
    drift
}

fn check_holstein_dimer_realtime(solver_kind: Solver, order: usize, with_scaling: bool) {
    use nqist::ed::{EdEvolution, hamiltonian_at_phonon};

    let h_rt = std::env::var("NQIST_H")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.025);
    let nt_rt = (0.6 / h_rt).round() as usize;
    let ntau = 128usize;
    let len = nt_rt + 2;
    let (g0, g1) = (G_EP, 0.6f64);
    let ham = mk_ham(U_HUB, len);
    let gvec_eq = vec![g0; len];
    let mut gvec_q = vec![g1; len];
    gvec_q[0] = g0;
    let hs = build(1, SectorClass::SpinResolved);

    // -- leg 1: no-quench stationarity (TTI), with and without the
    // fermionic bath (the phonon stays coupled in both legs)
    let mut atomic = run_realtime(solver_kind, order, &gvec_eq, 0.0, nt_rt, ntau, h_rt);
    let drift = obs_drift(&mut atomic, nt_rt);
    println!("realtime TTI drift [holstein m={order}, v=0]: {drift:.3e}");
    assert!(drift < 1e-8, "atomic leg must be stationary: {drift:.3e}");

    let mut steady = run_realtime(solver_kind, order, &gvec_eq, 1.0, nt_rt, ntau, h_rt);
    let drift = obs_drift(&mut steady, nt_rt);
    println!("realtime TTI drift [holstein m={order}] (n_up, n_dn, docc, e_int): {drift:.3e}");
    assert!(
        drift < 1e-6,
        "TTI stationarity broken: {drift:.3e} (gate 1e-6)"
    );

    // -- leg 2: phonon-coupling quench g0 -> g1 vs the exact unitary
    // evolution of the fermion + phonon space, at the hybridization
    // scale `vscale` of the fermionic bath couplings (1.0: the gate;
    // 0.5: the OCA V/2 point)
    let quench_error = |vscale: f64, tag: &str| -> f64 {
        let h0 = hamiltonian_at_phonon(
            &ham,
            &hs,
            &bath_scaled(vscale),
            &[],
            -1,
            &phonon_series(&gvec_eq),
        );
        let h1 = hamiltonian_at_phonon(
            &ham,
            &hs,
            &bath_scaled(vscale),
            &[],
            0,
            &phonon_series(&gvec_q),
        );
        let ev = EdEvolution::build_quench_with_layout(&h0, &h1, nt_rt, h_rt, BETA, &[0, 1], 4);
        let quench = run_realtime(solver_kind, order, &gvec_q, vscale, nt_rt, ntau, h_rt);
        let q_ints = spin_ints(&hs, &quench.bath.0, &quench.bath.1);
        let mut w = 0.0f64;
        for mode in [0usize, 1] {
            for (n, j) in [
                (5usize, 0usize),
                (nt_rt / 2, 0),
                (nt_rt / 2, nt_rt / 4),
                (nt_rt, 0),
                (nt_rt, nt_rt - 1),
            ] {
                let gf = quench.solver.get_spgf(&quench.verts, n as i64, &q_ints);
                for (tag, a, b) in [
                    (
                        "ret",
                        gf[mode].ret.raw_block_at(n as i64, j as i64)[0],
                        ev.greens_ret(mode, n, j),
                    ),
                    (
                        "les",
                        gf[mode].less.raw_block_at(j as i64, n as i64)[0],
                        ev.greens_les(mode, j, n),
                    ),
                ] {
                    let d = (a - b).abs();
                    w = w.max(d);
                    println!(
                        "g quench [holstein m={order}, hybridization {tag}] mode {mode} {tag} ({n},{j}): {d:.3e}"
                    );
                }
            }
        }
        w
    };
    let w = quench_error(1.0, "V");
    println!("realtime g-quench order {order} [holstein]: worst |G - G_ed| {w:.3e}");
    // Measured: order 1 (NCA) 4.380e-2, order 2 (OCA with its
    // one-line vertex diagrams of G) 8.651e-3 (4.847e-2 while the
    // gate passed an empty hybridization list).
    let budget = if order == 1 { 8.0e-2 } else { 2.0e-2 };
    assert!(
        w < budget,
        "quench error {w:.3e} exceeds the Holstein budget"
    );

    // -- leg 3: the V/2 point of the OCA quench error, at a FIXED
    // electron-phonon coupling (only the fermionic bath couplings are
    // halved). Measured 8.651e-3 at V and 1.148e-3 at V/2 (ratio
    // 0.13, near the V^4 of the Hubbard dimers). The leg pins the V/2
    // point and requires the error to shrink faster than the V^2 of
    // NCA.
    if with_scaling {
        let w_half = quench_error(0.5, "V/2");
        println!(
            "realtime OCA hybridization scaling [holstein]: V {w:.3e}, V/2 {w_half:.3e}, ratio {:.3e}",
            w_half / w
        );
        assert!(
            w_half < w / 4.0,
            "OCA quench error must shrink faster than V^2: V {w:.3e}, V/2 {w_half:.3e}"
        );
    }
}

/// Tier 2 gate: Holstein real-time NCA (stationarity + g quench vs
/// EdEvolution on the fermion + phonon space, single boson line).
#[test]
fn holstein_dimer_realtime_nca_vs_ed() {
    check_holstein_dimer_realtime(Solver::Ppsc, 1, false);
}

/// Tier 2 gate: Holstein real-time OCA, plus the V/2 point of the
/// quench error at a fixed electron-phonon coupling.
#[test]
fn holstein_dimer_realtime_oca_vs_ed() {
    check_holstein_dimer_realtime(Solver::Ppsc, 2, true);
}

/// Solver-selection parity: XCA order 1 through the real-time XCA
/// route with the single boson line, the same stationarity and quench
/// gates as the native NCA gate.
#[test]
fn holstein_dimer_realtime_xca_nca_vs_ed() {
    check_holstein_dimer_realtime(Solver::Xca, 1, false);
}

/// Solver-selection parity: XCA order 2 through the real-time XCA
/// route with the single boson line, the same gates as the native OCA
/// gate.
#[test]
fn holstein_dimer_realtime_xca_oca_vs_ed() {
    check_holstein_dimer_realtime(Solver::Xca, 2, false);
}

/// `Solver::Tci` in real time at the order 1 with the single boson line
/// (the chains and the rings include it), the same stationarity and
/// quench gates as the native NCA gate. Measured (release): drifts
/// 2.760e-11 and 1.184e-9, `max |G - G_ed|` 4.380e-2 under the quench.
#[test]
fn holstein_dimer_realtime_tci_nca_vs_ed() {
    check_holstein_dimer_realtime(Solver::Tci, 1, false);
}

/// `Solver::Tci` in real time at the order 2 with the single boson line,
/// the same gates as the native OCA and XCA order 2 gates. Measured
/// (release): drifts 9.356e-11 and 5.834e-9, `max |G - G_ed|` 8.651e-3
/// under the quench (the native OCA value); about 3.6 min in release;
/// ignored by default, `scripts/heavy_gates.list`.
#[test]
#[ignore = "about 4 min in release; registered in scripts/heavy_gates.list"]
fn holstein_dimer_realtime_tci_oca_vs_ed() {
    check_holstein_dimer_realtime(Solver::Tci, 2, false);
}

/// Solver-selection parity: XCA order 3 in real time through the chain
/// evaluator with the bosonic lines (the orders 1 and 2 are the gates
/// above), the same three legs: stationarity without and with the
/// bath, the phonon-coupling quench against the exact evolution on the
/// fermion + phonon space. Measured: drifts 4.065e-11 and 1.455e-9,
/// `max |G - G_ed|` 1.588e-3 under the quench (4.380e-2 and 8.651e-3
/// at the orders 1 and 2). About 24 min in release on a loaded
/// machine, most of it in the equilibrium window of each leg; ignored
/// by default, `scripts/heavy_gates.list`.
#[test]
#[ignore = "about 25 min in release; registered in scripts/heavy_gates.list"]
fn holstein_dimer_realtime_xca3_vs_ed() {
    check_holstein_dimer_realtime(Solver::Xca, 3, false);
}

/// `<T n(tau) n(0)>` of the Holstein atom (`V = 0`, the default set of
/// [`ImpuritySolver::get_default_correlators`]) at the XCA orders 1-3 and
/// `g = 0.05`: `n` is diagonal, so the correlator does not depend on
/// `tau`, and the connected skeletons from the second order on carry a
/// bosonic line. Their kernels on the reflected half of the correlators
/// and their pairing signs are pinned here: a bosonic pole without its
/// periodicity factor, or the pairing parity of all lines instead of the
/// fermionic ones, leaves the spread over the grid of the second order
/// above the one of the first order or close to it (1.47e-4 and 5.0e-5
/// against 9.7e-5).
///
/// Measured spreads, the truncation of the phonon series: 9.7e-5, 6.1e-7,
/// 3.1e-9 (a factor 160-200 per order; at `g = 0.3`, not asserted, 4.9e-3,
/// 1.1e-3, 1.8e-4); the deviation at `tau = 0` from the constant of the
/// displaced oscillator falls with the order as well (-3.9e-7, -1.5e-9,
/// -9.5e-12). About 2 s in release. The order 4 is left out: with the
/// vanishing hybridization its Matsubara step falls back to the full DLR
/// basis and takes minutes.
#[test]
fn holstein_atom_density_correlator_is_constant() {
    let ham = mk_ham(U_HUB, NT + 2);
    let hs = build(1, SectorClass::SpinResolved);
    let contour = Contour::new(NT as i64, NTAU as i64, 1, 1, 0.1, BETA);
    let delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut delta_cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut delta_cc, &delta);
    let pp_ints = spin_ints(&hs, &delta, &delta_cc);
    // the weights of the displaced oscillator: the phonon couples in the
    // doublon sector only; `E(0) = E(up dn) = 0`, `E(up) = E(dn) = -U/2`
    let (g, factor) = (0.05, 10.0);
    let w_dn = (U_HUB * BETA / 2.0).exp();
    let w_d = (BETA * g * g / OMEGA).exp();
    let z = w_d + 1.0 + 2.0 * w_dn;
    let exact = [w_dn / 2.0 / z, w_dn / z, (4.0 * w_d + 2.0 * w_dn) / z];
    let (mut last_spread, mut last_deviation) = (f64::INFINITY, f64::INFINITY);
    for order in 1..=3 {
        let t0 = std::time::Instant::now();
        let mut solver = ImpuritySolver::with_solver(
            NT,
            NTAU,
            BETA,
            0.02,
            5,
            Solver::Xca,
            order,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        solver.set_boson_bath(Some(boson_bath(&hs, NT, NTAU, 0.02, &vec![g; NT + 2])));
        for _ in 0..8 {
            solver.pp_step(-1, &pp_ints);
        }
        let corr = solver.get_default_correlators().expect("Solver::Xca");
        assert_eq!(corr.len(), exact.len(), "the default correlator set");
        for (i, (name, values)) in corr.iter().enumerate() {
            let first = values[0].re;
            let spread = values
                .iter()
                .fold(0.0f64, |a, v| a.max((v.re - first).abs()));
            let deviation = first - exact[i];
            println!(
                "holstein atom g {g} XCA order {order} [{name}]: tau=0 {first:+.9}, spread over the grid {spread:.3e}, deviation at tau=0 from the exact constant {deviation:+.3e}; {:.1} s",
                t0.elapsed().as_secs_f64()
            );
            if i == 2 {
                assert_eq!(name, "n-n", "the default correlator set changed");
                assert!(
                    spread < last_spread / factor,
                    "the spread of the order {order} ({spread:.3e}) does not fall below the one of the previous order ({last_spread:.3e}) by the factor {factor}"
                );
                assert!(
                    deviation.abs() < last_deviation.abs(),
                    "the deviation at tau=0 of the order {order} ({deviation:+.3e}) is not below the one of the previous order ({last_deviation:+.3e})"
                );
                last_spread = spread;
                last_deviation = deviation;
            }
        }
    }
}

/// Solver-selection parity beyond OCA: the XCA backbone at the orders 3
/// and 4 (the bosonic lines enter at every order) against the same
/// phonon ED as `holstein_dimer_xca_nca_oca_vs_ed`. Measured
/// `max |G - G_ed|` over both spins and the inner imaginary-time points:
/// 4.020649e-2, 4.573012e-3, 3.832509e-4, 8.070901e-5 at the orders 1-4
/// (the orders 1 and 2 are the gate named above). The orders 3 and 4
/// carry the bosonic skeletons of the correlators; the sharp gates of
/// their kernels and pairing signs are the constancy of the atom's
/// `<T n(tau) n(0)>` (`holstein_atom_density_correlator_is_constant`):
/// at this point the truncation of the series is of the size of the
/// errors of those defects (8.5e-4 and 7.5e-4 at the orders 3 and 4
/// without them). About 11 s in release, the order 4 is the expensive
/// one.
#[test]
#[ignore = "about 11 s in release; registered in scripts/heavy_gates.list"]
fn holstein_dimer_xca3_xca4_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let ed = ed_reference(&ham, G_EP, NPH, 1.0);
    let mut errors = Vec::new();
    for order in [3usize, 4] {
        let t0 = std::time::Instant::now();
        let (g, iters) = solve_matsubara(&ham, Solver::Xca, order, 1.0);
        let mut err = [0.0f64; 2];
        for o in 0..2 {
            for m in 1..NTAU {
                err[o] =
                    err[o].max((g[o][m] - ed.greens_tau(o, BETA * m as f64 / NTAU as f64)).abs());
            }
        }
        println!(
            "holstein XCA order {order} ({iters} pp iterations): max |G-Ged| up {:+.6e} dn {:+.6e}; {:.1} s",
            err[0],
            err[1],
            t0.elapsed().as_secs_f64()
        );
        assert!((err[0] - err[1]).abs() < 1e-8, "spin symmetry: {err:?}");
        errors.push(err[0]);
    }
    assert!(errors[0] < 1.5e-3, "XCA(3): {errors:?}");
    assert!(errors[1] < 3.0e-4, "XCA(4): {errors:?}");
    assert!(
        errors[1] < errors[0] / 2.0,
        "the order 4 must beat the order 3 by more than a factor 2: {errors:?}"
    );
}

// ------------------------------------------------------------------
// Correlators against the ED
// --------------------------

/// The terms of an operator on the fermion modes of the ED:
/// `(weight, string)` of `c^dag` (`true`) and `c` (`false`).
type Terms = Vec<(Complex, Vec<(usize, bool)>)>;

/// The terms of the default correlators on the fermion modes of the ED,
/// in the order of `nqist::xca::bridge::default_correlators`:
/// `(name, O, O')` of `<T O(tau) O'(0)>`.
fn correlator_terms() -> Vec<(String, Terms, Terms)> {
    let (one, half) = (Complex::ONE, Complex::new(0.5, 0.0));
    let minus = Complex::new(-0.5, 0.0);
    let (n_up, n_dn) = (vec![(0, true), (0, false)], vec![(1, true), (1, false)]);
    let sz = vec![(half, n_up.clone()), (minus, n_dn.clone())];
    let n = vec![(one, n_up.clone()), (one, n_dn.clone())];
    vec![
        ("Sz-Sz".to_string(), sz.clone(), sz),
        (
            "S+-S-".to_string(),
            vec![(one, vec![(0, true), (1, false)])],
            vec![(one, vec![(1, true), (0, false)])],
        ),
        ("n-n".to_string(), n.clone(), n),
    ]
}

/// `max |C(tau_m) - C_ed(tau_m)|` over the inner imaginary-time points
/// of the grid of `solver`, for its default correlators against the ED,
/// in the order of `correlator_terms`.
fn correlator_deviations(solver: &ImpuritySolver, ed: &EdReference) -> [f64; 3] {
    let (beta, ntau) = (solver.beta, solver.ntau);
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let corr = solver.get_default_correlators().expect("Solver::Xca");
    let mut out = [0.0f64; 3];
    for (k, (name, a, b)) in correlator_terms().iter().enumerate() {
        assert_eq!(corr[k].0, *name, "the default correlator set");
        let exact = ed.correlator_tau(a, b, &taus);
        out[k] = (1..ntau)
            .map(|m| (corr[k].1[m] - exact[m]).abs())
            .fold(0.0f64, f64::max);
    }
    out
}

/// The `Solver::Xca` dimer of the constants above at the order `order`,
/// converged on the Matsubara axis: with the doublon-coupled phonon of
/// the coupling `g`, without a phonon for `g = 0`.
fn solve_dimer(order: usize, g: f64) -> ImpuritySolver {
    let hs = build(1, SectorClass::SpinResolved);
    let mut solver = ImpuritySolver::with_solver(
        NT,
        NTAU,
        BETA,
        0.02,
        5,
        Solver::Xca,
        order,
        hs.clone(),
        mk_ham(U_HUB, NT + 2),
    );
    solver.solve_atomic();
    if g != 0.0 {
        solver.set_boson_bath(Some(boson_bath(&hs, NT, NTAU, 0.02, &vec![g; NT + 2])));
    }

    let contour = Contour::new(NT as i64, NTAU as i64, 1, 1, 0.1, BETA);
    let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=NTAU {
        let t = BETA * m as f64 / NTAU as f64;
        delta.mat.block_mut(m)[0] = Complex::new(V * V * k_tau(t, EPS_B), 0.0);
    }
    let mut delta_cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut delta_cc, &delta);
    let pp_ints = spin_ints(&hs, &delta, &delta_cc);
    let verts = spin_verts(&hs);

    let mut last: Vec<Vec<f64>> = Vec::new();
    for _ in 0..200 {
        solver.pp_step(-1, &pp_ints);
        let gf = solver.get_spgf_mat(&verts, &pp_ints);
        let cur: Vec<Vec<f64>> = gf
            .iter()
            .map(|row| row.iter().map(|z| z.re).collect())
            .collect();
        let diff = last
            .iter()
            .flatten()
            .zip(cur.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let done = !last.is_empty() && diff < 1.0e-10;
        last = cur;
        if done {
            break;
        }
    }
    solver
}

/// Checks the default correlators of the XCA orders 1-4 against the ED:
/// every order better than the previous one by at least `factor`, and
/// the fourth within the `budgets` (one per correlator).
fn check_correlators(
    label: &str,
    ed: &EdReference,
    factor: f64,
    budgets: [f64; 3],
    solve: impl Fn(usize) -> ImpuritySolver,
) {
    let names = ["Sz-Sz", "S+-S-", "n-n"];
    let mut last = [f64::INFINITY; 3];
    for order in 1..=4 {
        let t0 = std::time::Instant::now();
        let dev = correlator_deviations(&solve(order), ed);
        println!(
            "{label} XCA order {order}: max |C-Ced| Sz-Sz {:+.6e} S+-S- {:+.6e} n-n {:+.6e}; {:.1} s",
            dev[0],
            dev[1],
            dev[2],
            t0.elapsed().as_secs_f64()
        );
        for k in 0..3 {
            assert!(
                dev[k] < last[k] / factor,
                "{label} {}: the order {order} ({:.6e}) is not below the previous order ({:.6e}) by the factor {factor}",
                names[k],
                dev[k],
                last[k]
            );
            if order == 4 {
                assert!(
                    dev[k] < budgets[k],
                    "{label} {}: the order 4 ({:.6e}) exceeds the budget {:.6e}",
                    names[k],
                    dev[k],
                    budgets[k]
                );
            }
            last[k] = dev[k];
        }
    }
}

/// The default correlators of the Hubbard dimer (the dimer of the
/// constants above without the phonon) against the ED at the XCA orders
/// 1-4. With hybridization lines the correlators of even operators
/// (`n`, `S_z`, `S_+`, ...) take skeletons whose interior line crosses the
/// external operators, and the pairing sign of a bosonic correlator
/// counts its fermionic lines only: the external pair is not one of them
/// (TRIQS/xca flags its two vertices as bosonic). Counting it instead
/// drops the constant `<n_up><n_dn>` of `<T n(tau) n(0)>` for `tau != 0`:
/// the deviation of `n n` was 2.7e-1 at the order 2 and 2.6e-1 at the
/// order 3, while `S_z S_z`, `S_+ S_-` and `G` stayed the same.
///
/// Measured deviations at the order 4: `S_z S_z` 1.1e-5, `S_+ S_-`
/// 2.2e-5, `n n` 3.8e-4 (1.4e-1, 4.7e-2, 5.9e-3 at the orders 1-3); at
/// least a factor 3 per order. About 1 s.
#[test]
fn hubbard_dimer_correlators_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let hs = build(1, SectorClass::SpinResolved);
    let ed = EdReference::build(&ham, &hs, &bath_scaled(1.0), &[], BETA);
    check_correlators(
        "Hubbard dimer",
        &ed,
        2.0,
        [5.0e-5, 1.0e-4, 1.5e-3],
        |order| solve_dimer(order, 0.0),
    );
}

/// The default correlators of the Holstein dimer (the model of the gates
/// above, phonon and hybridization) against the phonon ED at the XCA
/// orders 1-4: bosonic lines and hybridization lines crossing the
/// external operators of one correlator. Measured deviations at the
/// order 4: `S_z S_z` 6.9e-6, `S_+ S_-` 1.4e-5, `n n` 1.5e-3 (2.0e-1,
/// 7.1e-2, 1.2e-2 at the orders 1-3); at least a factor 2.8 per order.
/// About 10 s; ignored by default, `scripts/heavy_gates.list`.
#[test]
#[ignore = "about 10 s in release; registered in scripts/heavy_gates.list"]
fn holstein_dimer_correlators_vs_ed() {
    let ed = ed_reference(&mk_ham(U_HUB, NT + 2), G_EP, NPH, 1.0);
    check_correlators(
        "Holstein dimer",
        &ed,
        2.0,
        [3.0e-5, 6.0e-5, 6.0e-3],
        |order| solve_dimer(order, G_EP),
    );
}

// The level with the phonon coupled to its total density: the closest
// nQIST analogue of the one-boson tutorial of TRIQS/xca
// ------------------------------------------------------------------

/// The parameters of the TRIQS/xca tutorial "One-boson retarded
/// interaction": a level `eps_0 = -0.1`, a bath level `eps_1 = +0.1`,
/// `V = 0.25`, `g = 0.5`, `omega_0 = 1`, `beta = 10`, the chemical
/// potential `mu = -g^2 / omega_0` (so `eps_0 - mu = 0.15`) and the DLR
/// cutoff `w_max = 5`. The level of the tutorial is spinless; nQIST has
/// no spinless level, so the level and the bath level carry both spins
/// here and the phonon couples to the total density,
/// `H_ph = omega_0 b^dag b + g (n_up + n_dn) (b + b^dag)`, without a
/// Coulomb repulsion (the tutorial has none). The two spins share the
/// phonon: this is a second model, not the tutorial's, so the reference
/// is the ED of nQIST and not the numbers of the tutorial.
const TUT_BETA: f64 = 10.0;
const TUT_NTAU: usize = 64;
const TUT_LEVEL: f64 = 0.15;
const TUT_EPS_B: f64 = 0.1;
const TUT_V: f64 = 0.25;
const TUT_OMEGA: f64 = 1.0;
const TUT_G: f64 = 0.5;
const TUT_NPH: usize = 20;
const TUT_W_MAX: f64 = 5.0;

/// The density strings `n_up`, `n_dn`: the phonon vertex.
const TUT_N: [[(usize, bool); 2]; 2] = [[(0, true), (0, false)], [(1, true), (1, false)]];

/// The spin-degenerate level of the tutorial's model (`U = 0`).
fn tut_ham(len: usize) -> LocalHamiltonian {
    SingleBand {
        mu: 0.0,
        u: vec![0.0; len],
        eps_up: vec![TUT_LEVEL; len],
        eps_do: vec![TUT_LEVEL; len],
    }
}

/// The bath level of the tutorial's model, one site per spin.
fn tut_bath() -> [BathCoupling; 2] {
    [
        BathCoupling {
            imp_mode: 0,
            eps: TUT_EPS_B,
            v: TUT_V,
        },
        BathCoupling {
            imp_mode: 1,
            eps: TUT_EPS_B,
            v: TUT_V,
        },
    ]
}

/// The phonon coupled to the total density through the constant `g`.
fn tut_phonon(g: f64, nph: usize, len: usize) -> PhononSpec {
    PhononSpec {
        nph,
        omega: TUT_OMEGA,
        couplings: TUT_N
            .iter()
            .map(|n| PhononCoupling {
                ops: n.to_vec(),
                lambda: vec![g; len],
            })
            .collect(),
    }
}

/// Exact reference of the density-coupled dimer: the level, the bath
/// level and `nph` phonon levels.
fn tut_ed(nph: usize) -> EdReference {
    let hs = build(1, SectorClass::SpinResolved);
    EdReference::build_with_phonon(
        &tut_ham(NT + 2),
        &hs,
        &tut_bath(),
        &[],
        TUT_BETA,
        Some(&tut_phonon(TUT_G, nph, NT + 2)),
    )
}

fn tut_k_tau(tau: f64) -> f64 {
    -(-TUT_EPS_B * tau).exp() / (1.0 + (-TUT_BETA * TUT_EPS_B).exp())
}

/// Boson bath of the density-coupled phonon: the `g(t) g(t')`-scaled
/// free phonon propagator with both boson channels (the solver counts
/// the vertex once) and the blocks of `n_up + n_dn` on the nQIST
/// sectors.
fn tut_boson_bath(hs: &HilbertSpace, g: f64) -> BosonBath {
    let h = 0.02;
    let mut d0 = nqist::boson::green_from_eps_phonon(NT, TUT_NTAU, TUT_BETA, h, TUT_OMEGA);
    nqist::boson::scale_phonon(&mut d0, &vec![g; NT + 2]);
    let bcontour = Contour::new(NT as i64, TUT_NTAU as i64, 1, 1, NT as f64 * h, TUT_BETA);
    let mut d0_cc = ContourGreen::new(&bcontour, Sign::Bose, Complex::ZERO);
    nqist::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
    for tstp in 0..=(NT as i64) {
        nqist::boson::set_bwd_from_fwd_boson_tstp(tstp, &mut d0_cc, &d0);
    }
    let density = nqist::xca::bridge::Operator::density(hs).expect("the total density");
    let blocks = density
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(s, blk)| blk.as_ref().map(|(_, m)| (s, m.clone())))
        .collect();
    BosonBath { d0, d0_cc, blocks }
}

/// The `Solver::Xca` density-coupled dimer of the XCA order `order`
/// before its first Matsubara step (the phonon coupled through `g`), and
/// the forward and the backward hybridization of the bath level, the
/// coupling `V` scaled by `vscale`.
fn density_coupled_setup(
    order: usize,
    vscale: f64,
    g: f64,
) -> (ImpuritySolver, ContourGreen, ContourGreen) {
    let hs = build(1, SectorClass::SpinResolved);
    let mut solver = ImpuritySolver::with_solver(
        NT,
        TUT_NTAU,
        TUT_BETA,
        0.02,
        5,
        Solver::Xca,
        order,
        hs.clone(),
        tut_ham(NT + 2),
    );
    solver.set_xca_settings(nqist::xca::XcaSettings {
        w_max: TUT_W_MAX,
        ..nqist::xca::XcaSettings::DEFAULT
    });
    solver.solve_atomic();
    solver.set_boson_bath(Some(tut_boson_bath(&hs, g)));

    let contour = Contour::new(NT as i64, TUT_NTAU as i64, 1, 1, 0.1, TUT_BETA);
    let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=TUT_NTAU {
        let t = TUT_BETA * m as f64 / TUT_NTAU as f64;
        delta.mat.block_mut(m)[0] = Complex::new((TUT_V * vscale).powi(2) * tut_k_tau(t), 0.0);
    }
    let mut delta_cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut delta_cc, &delta);
    (solver, delta, delta_cc)
}

/// Solve the density-coupled dimer at the XCA order `order` on the
/// Matsubara axis, the hybridization `V` scaled by `vscale` and the
/// phonon coupled through `g`: the Green's functions of the two spins,
/// the converged solver (its default correlators through
/// `ImpuritySolver::get_default_correlators`) and the number of
/// pseudo-particle iterations.
fn solve_density_coupled(
    order: usize,
    vscale: f64,
    g: f64,
) -> (Vec<Vec<f64>>, ImpuritySolver, usize) {
    let (mut solver, delta, delta_cc) = density_coupled_setup(order, vscale, g);
    let hs = build(1, SectorClass::SpinResolved);
    let pp_ints = spin_ints(&hs, &delta, &delta_cc);
    let verts = spin_verts(&hs);

    let mut last: Vec<Vec<f64>> = Vec::new();
    let mut iters = 0usize;
    for _ in 0..200 {
        solver.pp_step(-1, &pp_ints);
        let gf = solver.get_spgf_mat(&verts, &pp_ints);
        let cur: Vec<Vec<f64>> = gf
            .iter()
            .map(|row| row.iter().map(|z| z.re).collect())
            .collect();
        iters += 1;
        let diff = last
            .iter()
            .flatten()
            .zip(cur.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let done = !last.is_empty() && diff < 1.0e-10;
        last = cur;
        if done {
            break;
        }
    }
    (last, solver, iters)
}

/// `<T n(tau) n(0)>` of the density-coupled atom (`V = 0`, the default
/// set of [`ImpuritySolver::get_default_correlators`]) at the XCA orders
/// 1-3 and `g = 0.05`: the counterpart of
/// `holstein_atom_density_correlator_is_constant` for the phonon coupled
/// to the total density. `n` is diagonal, so the correlator does not
/// depend on `tau`, and its value at `tau = 0` is the one of the
/// displaced oscillator, `E(n) = eps n - g^2 n^2 / omega_0`.
///
/// Measured spreads over the grid: 4.3e-3, 6.1e-5, 9.6e-7 (a factor
/// 60-70 per order), the deviations at `tau = 0`: -6.9e-5, -6.4e-7,
/// -7.0e-9. About 4 s. The order 4 is left out: with the vanishing
/// hybridization its Matsubara step falls back to the full DLR basis and
/// does not finish.
#[test]
fn density_coupled_atom_density_correlator_is_constant() {
    // the weights of the displaced oscillator: E(n) = eps n - g^2 n^2 / omega_0
    let (g, factor) = (0.05, 10.0);
    let shift = TUT_BETA * g * g / TUT_OMEGA;
    let (w1, w2) = (
        (shift - TUT_BETA * TUT_LEVEL).exp(),
        (4.0 * shift - 2.0 * TUT_BETA * TUT_LEVEL).exp(),
    );
    let z = 1.0 + 2.0 * w1 + w2;
    let exact = [w1 / 2.0 / z, w1 / z, (2.0 * w1 + 4.0 * w2) / z];
    let (mut last_spread, mut last_deviation) = (f64::INFINITY, f64::INFINITY);
    for order in 1..=3 {
        let t0 = std::time::Instant::now();
        let (mut solver, delta, delta_cc) = density_coupled_setup(order, 0.0, g);
        let hs = build(1, SectorClass::SpinResolved);
        let pp_ints = spin_ints(&hs, &delta, &delta_cc);
        for _ in 0..8 {
            solver.pp_step(-1, &pp_ints);
        }
        let corr = solver.get_default_correlators().expect("Solver::Xca");
        assert_eq!(corr.len(), exact.len(), "the default correlator set");
        for (i, (name, values)) in corr.iter().enumerate() {
            let first = values[0].re;
            let spread = values
                .iter()
                .fold(0.0f64, |a, v| a.max((v.re - first).abs()));
            let deviation = first - exact[i];
            println!(
                "density-coupled atom g {g} XCA order {order} [{name}]: tau=0 {first:+.9}, spread over the grid {spread:.3e}, deviation at tau=0 from the exact constant {deviation:+.3e}; {:.1} s",
                t0.elapsed().as_secs_f64()
            );
            if i == 2 {
                assert_eq!(name, "n-n", "the default correlator set changed");
                assert!(
                    spread < last_spread / factor,
                    "the spread of the order {order} ({spread:.3e}) does not fall below the one of the previous order ({last_spread:.3e}) by the factor {factor}"
                );
                assert!(
                    deviation.abs() < last_deviation.abs(),
                    "the deviation at tau=0 of the order {order} ({deviation:+.3e}) is not below the one of the previous order ({last_deviation:+.3e})"
                );
                last_spread = spread;
                last_deviation = deviation;
            }
        }
    }
}

/// The density-coupled dimer against the phonon ED at the XCA orders
/// 1-4: `max |G - G_ed|` over both spins and the inner imaginary-time
/// points, and the same for the default correlators. The point is a
/// strong-coupling one (`beta g^2 / omega_0 = 2.5`, and the phonon sees
/// `2 g` in the doublon sector): the series converges slowly and
/// monotonically, so the gate takes the absolute deviations of the order
/// 4. Measured there: `G` 1.3e-2 (7.5e-2, 1.7e-2, 1.5e-2 at the orders
/// 1-3), `S_z S_z` 2.3e-3, `S_+ S_-` 4.6e-3, `n n` 1.1 (2.3, 1.8, 1.4).
/// About 85 s in release (80 to 95 s measured), 80 of them at the order
/// 4; ignored by default, `scripts/heavy_gates.list`.
#[test]
#[ignore = "about 90 s in release; registered in scripts/heavy_gates.list"]
fn density_coupled_dimer_xca1_to_xca4_vs_ed() {
    let ed = tut_ed(TUT_NPH);
    let taus: Vec<f64> = (0..=TUT_NTAU)
        .map(|m| TUT_BETA * m as f64 / TUT_NTAU as f64)
        .collect();
    let terms = correlator_terms();
    let exact: Vec<Vec<Complex>> = terms
        .iter()
        .map(|(_, a, b)| ed.correlator_tau(a, b, &taus))
        .collect();

    // the reference against itself: the phonon truncation, the density
    // sum rule at tau = 0 and the KMS symmetry of the diagonal
    // correlators
    let more = tut_ed(TUT_NPH + 4);
    let (mut trunc, mut kms) = (0.0f64, 0.0f64);
    for o in 0..2 {
        for m in 1..TUT_NTAU {
            trunc = trunc.max((ed.greens_tau(o, taus[m]) - more.greens_tau(o, taus[m])).abs());
        }
    }
    for (k, (_, a, b)) in terms.iter().enumerate() {
        for (x, y) in exact[k].iter().zip(&more.correlator_tau(a, b, &taus)) {
            trunc = trunc.max((*x - *y).abs());
        }
        for m in 0..=TUT_NTAU {
            kms = kms.max((exact[k][m] - exact[k][TUT_NTAU - m]).abs());
        }
    }
    let n2 = ed.expectation(&TUT_N[0])
        + ed.expectation(&TUT_N[1])
        + Complex::new(2.0, 0.0) * ed.expectation(&DOCC);
    let sum = (exact[2][0] - n2).abs();
    println!(
        "density-coupled dimer ED: n_up {:+.6} n_dn {:+.6} docc {:+.6} phonon {:+.6}; truncation nph {TUT_NPH} vs {} {trunc:.3e}, sum rule {sum:.3e}, KMS asymmetry {kms:.3e}",
        ed.expectation(&TUT_N[0]).re,
        ed.expectation(&TUT_N[1]).re,
        ed.expectation(&DOCC).re,
        ed.phonon_number(),
        TUT_NPH + 4,
    );
    assert!(trunc < 1e-10, "phonon truncation: {trunc:.3e}");
    assert!(sum < 1e-12, "density sum rule: {sum:.3e}");
    assert!(kms < 1e-12, "KMS asymmetry: {kms:.3e}");

    let names = ["G", "Sz-Sz", "S+-S-", "n-n"];
    let budgets = [5.0e-2, 1.0e-2, 2.0e-2, 4.5];
    let mut last = [f64::INFINITY; 4];
    for order in 1..=4 {
        let t0 = std::time::Instant::now();
        let (g, solver, iters) = solve_density_coupled(order, 1.0, TUT_G);
        let mut gerr = [0.0f64; 2];
        for o in 0..2 {
            for m in 1..TUT_NTAU {
                gerr[o] = gerr[o].max((g[o][m] - ed.greens_tau(o, taus[m])).abs());
            }
        }
        assert!(
            (gerr[0] - gerr[1]).abs() < 1e-8,
            "the spin symmetry of the order {order}: {gerr:?}"
        );
        let dev = correlator_deviations(&solver, &ed);
        let cur = [gerr[0], dev[0], dev[1], dev[2]];
        println!(
            "density-coupled dimer XCA order {order} ({iters} pp iterations): max |G-Ged| {:+.6e}; max |C-Ced| Sz-Sz {:+.6e} S+-S- {:+.6e} n-n {:+.6e}; {:.1} s",
            cur[0],
            cur[1],
            cur[2],
            cur[3],
            t0.elapsed().as_secs_f64()
        );
        for k in 0..4 {
            assert!(
                cur[k] < last[k],
                "density-coupled dimer {}: the order {order} ({:.6e}) is not below the previous order ({:.6e})",
                names[k],
                cur[k],
                last[k]
            );
            if order == 4 {
                assert!(
                    cur[k] < budgets[k],
                    "density-coupled dimer {}: the order 4 ({:.6e}) exceeds the budget {:.6e}",
                    names[k],
                    cur[k],
                    budgets[k]
                );
            }
            last[k] = cur[k];
        }
    }
}

// ---------------------------------------------------------------------------
// The two-band atom with the phonon on the total density.
//
// The vertex of the single-band Holstein bath above is the doublon: the
// order-2 loops of the Green's function with one bosonic line close in
// the odd sectors only, where the sign rules of a bosonic line that
// were tried against each other coincide. The total density of a
// two-band atom has blocks in the even sectors too, and there the
// order-2 kernel of `get_spgf` and the chain evaluator of
// `get_correlator_tstp` disagreed by one sign per loop closing in an
// even sector. The exact evolution on the fermion + phonon space
// decides between the two rules.
// ---------------------------------------------------------------------------

/// Local Hamiltonian of the two-band atom at quarter filling, without a
/// fermionic bath: the density-type series `U n_up n_dn` per orbital,
/// no Hund's coupling, no crystal field, no field.
fn two_band_atom_ham(len: usize) -> LocalHamiltonian {
    LocalHamiltonian::TwoBand {
        mu: -0.5 * U_HUB,
        u: vec![U_HUB; len],
        j: vec![0.0; len],
        delta: vec![0.0; len],
        bz: vec![0.0; len],
    }
}

/// Phonon mode coupled to the total density of the two-band atom (`n`
/// of each of the four modes) through the series `gvec`.
fn two_band_density_phonon(gvec: &[f64]) -> PhononSpec {
    PhononSpec {
        nph: NPH,
        omega: OMEGA,
        couplings: (0usize..4)
            .map(|m| PhononCoupling {
                ops: vec![(m, true), (m, false)],
                lambda: gvec.to_vec(),
            })
            .collect(),
    }
}

/// [`boson_bath`] of the constant coupling `g` with the total density
/// as the vertex (the blocks of `Operator::density`, non-zero in the
/// even and the odd sectors alike).
fn density_bath(hs: &HilbertSpace, nt: usize, ntau: usize, h: f64, g: f64) -> BosonBath {
    let mut bath = boson_bath(hs, nt, ntau, h, &vec![g; nt + 2]);
    bath.blocks = nqist::xca::bridge::Operator::density(hs)
        .expect("the total density")
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(s, blk)| blk.as_ref().map(|(_, m)| (s, m.clone())))
        .collect();
    bath
}

/// The two-band atom of the solver family `solver` at the order
/// `order`, the phonon coupled to the total density through `g` (`None`:
/// no phonon): the equilibrium solved to `1e-10`, with the Green's
/// function vertices of the two spin-up modes.
fn two_band_atom_equilibrium(
    solver: Solver,
    order: usize,
    g: Option<f64>,
    nt_rt: usize,
    ntau: usize,
    h_rt: f64,
) -> (ImpuritySolver, [GfVertex; 2]) {
    let hs = build(2, SectorClass::SpinResolved);
    let verts = [
        GfVertex {
            op_ann_fl: hs.flavor(0, 0, false),
            op_cre_fl: hs.flavor(0, 0, true),
        },
        GfVertex {
            op_ann_fl: hs.flavor(1, 0, false),
            op_cre_fl: hs.flavor(1, 0, true),
        },
    ];
    let mut solver = ImpuritySolver::with_solver(
        nt_rt,
        ntau,
        BETA,
        h_rt,
        5,
        solver,
        order,
        hs.clone(),
        two_band_atom_ham(nt_rt + 2),
    );
    solver.solve_atomic();
    solver.set_boson_bath(g.map(|g| density_bath(&hs, nt_rt, ntau, h_rt, g)));
    let mut last: Vec<f64> = Vec::new();
    for _ in 1..=200 {
        solver.pp_step(-1, &[]);
        let gm = solver.get_spgf_mat(&verts, &[]);
        let cur: Vec<f64> = gm.iter().flatten().map(|z| z.re).collect();
        let converged =
            !last.is_empty() && last.iter().zip(&cur).all(|(a, b)| (a - b).abs() < 1.0e-10);
        if converged {
            break;
        }
        last = cur;
    }
    (solver, verts)
}

/// [`two_band_atom_equilibrium`], then the propagation up to the last
/// step.
fn two_band_atom_run(
    solver: Solver,
    order: usize,
    g: Option<f64>,
    nt_rt: usize,
    ntau: usize,
    h_rt: f64,
) -> (ImpuritySolver, [GfVertex; 2]) {
    let kt = 5usize;
    let (mut solver, verts) = two_band_atom_equilibrium(solver, order, g, nt_rt, ntau, h_rt);
    solver.set_t0();
    for tstp in 0..=(kt as i64) {
        solver.pp_step(tstp, &[]);
    }
    for tstp in (kt + 1) as i64..=(nt_rt as i64) {
        solver.extrapolate_timestep(tstp - 1);
        solver.pp_step(tstp, &[]);
    }
    (solver, verts)
}

/// The two production routes of the XCA order 2 in real time next to
/// each other and to the exact evolution, on a vertex with blocks in
/// the even sectors: the two-band atom with the phonon on the total
/// density. `get_spgf` takes the two-time kernel;
/// `get_correlator_tstp` with the odd pair `(c, c^dag)` takes the chain
/// evaluator, whose loop prefactor `i^k stat xi_sd` was calibrated
/// against the exact evolution; the order-1 solver stands next to them
/// for the ratio. Measured, the worst deviations from the exact
/// evolution over both components: at `g = 0.15` 8.044e-2 at the order
/// 1 and 1.055e-2 at the order 2, at `g = 0.30` 3.109e-1 and 1.267e-1;
/// the two routes of the order 2 differ by 5.6e-10 and 3.8e-10. Until
/// 2026-12-12 the two-time kernel gave a bosonic loop closing in an
/// even sector with the other sign: 1.457e-1 from the exact evolution
/// at `g = 0.15`, worse than the order 1, and 1.357e-1 away from the
/// chain evaluator. About 4 min in release; ignored by default,
/// `scripts/heavy_gates.list`.
#[test]
#[ignore = "about 4 min in release; registered in scripts/heavy_gates.list"]
fn two_band_atom_realtime_xca2_density_phonon_vs_ed() {
    use nqist::ed::{EdEvolution, hamiltonian_at_phonon};
    use nqist::xca::bridge::Operator;

    let (h_rt, nt_rt, ntau) = (0.025, 24usize, 128usize);
    let hs = build(2, SectorClass::SpinResolved);
    let len = nt_rt + 2;
    let op = |term: Vec<(usize, bool)>| Operator::from_terms(&hs, &[(Complex::ONE, term)]).unwrap();
    let pairs = [
        (op(vec![(0, false)]), op(vec![(0, true)])),
        (op(vec![(1, false)]), op(vec![(1, true)])),
    ];
    let pts = [
        (6usize, 0usize),
        (nt_rt / 2, 0),
        (nt_rt / 2, nt_rt / 4),
        (nt_rt, 0),
        (nt_rt, nt_rt / 2),
        (nt_rt, nt_rt - 1),
    ];
    let ham = two_band_atom_ham(len);
    let ed = |g: f64| {
        let h0 = hamiltonian_at_phonon(
            &ham,
            &hs,
            &[],
            &[],
            -1,
            &two_band_density_phonon(&vec![g; len]),
        );
        EdEvolution::build_quench_with_layout(&h0, &h0, nt_rt, h_rt, BETA, &[0, 1], 4)
    };
    for g in [0.15f64, 0.30] {
        let started = std::time::Instant::now();
        let ev = ed(g);
        let (s1, v1) = two_band_atom_run(Solver::Xca, 1, Some(g), nt_rt, ntau, h_rt);
        let (s2, v2) = two_band_atom_run(Solver::Xca, 2, Some(g), nt_rt, ntau, h_rt);
        // the worst deviations: of the order 1, of the order 2 through
        // the two-time kernel and through the chain evaluator, and
        // between the two routes of the order 2
        let mut d = [0.0f64; 4];
        for (mode, (a, b)) in pairs.iter().enumerate() {
            for (n, j) in pts {
                let g1 = s1.get_spgf(&v1, n as i64, &[]);
                let g2 = s2.get_spgf(&v2, n as i64, &[]);
                let steps = s2.get_correlator_tstp(&[a], &[b], n as i64, &[]).unwrap();
                for (p1, p2, ch, exact) in [
                    (
                        g1[mode].ret.raw_block_at(n as i64, j as i64)[0],
                        g2[mode].ret.raw_block_at(n as i64, j as i64)[0],
                        steps[0].ret.raw_block_at(n as i64, j as i64)[0],
                        ev.greens_ret(mode, n, j),
                    ),
                    (
                        g1[mode].less.raw_block_at(j as i64, n as i64)[0],
                        g2[mode].less.raw_block_at(j as i64, n as i64)[0],
                        steps[0].less.raw_block_at(j as i64, n as i64)[0],
                        ev.greens_les(mode, j, n),
                    ),
                ] {
                    d[0] = d[0].max((p1 - exact).abs());
                    d[1] = d[1].max((p2 - exact).abs());
                    d[2] = d[2].max((ch - exact).abs());
                    d[3] = d[3].max((p2 - ch).abs());
                }
            }
        }
        println!(
            "two-band atom, phonon on the density g {g:.2}: |order 1 - ED| {:.3e}, |order 2 two-time - ED| {:.3e}, |order 2 chain - ED| {:.3e}, |two-time - chain| {:.3e} ({:.1} s)",
            d[0],
            d[1],
            d[2],
            d[3],
            started.elapsed().as_secs_f64()
        );
        // the two routes of one order are the same skeletons: they
        // agree to the fitting precision of the two-time lines
        assert!(d[3] < 1.0e-7, "two-time minus chain {:.3e}", d[3]);
        // and the order 2 beats the order 1 against the exact evolution
        assert!(
            d[1] < 0.5 * d[0],
            "order 2 {:.3e} does not beat order 1 {:.3e}",
            d[1],
            d[0]
        );
    }
}

/// The native OCA route (`Solver::Ppsc`) in equilibrium on a vertex
/// with blocks in the even sectors: the two-band atom with the phonon
/// on the total density, next to the exact equilibrium and to the XCA
/// solver. Without a fermionic bath the whole order-2 correction of
/// the Green's function is the vertex diagram with one bosonic line,
/// and its loops close in the odd and the even sectors alike. Until
/// 2026-12-13 the native Matsubara kernel carried the blueprint's
/// constant factor `+1` for that line: right in the even sectors, one
/// sign off in the odd ones, and the order 2 was worse than the order 1
/// (against the exact equilibrium at `g = 0.15` and `0.30`: 6.196e-2
/// and 1.223e-1, the order 1 at 2.803e-2 and 7.587e-2).
///
/// At a small coupling the order-1 deviation from the exact
/// equilibrium grows as `g^2` and the order 2 takes it away. Measured
/// (2026-12-13, release) at `g = 0.02`, divided by `g^2`: 1.756 at
/// the order 1, 0.0055 at the order 2 and 0.0041 at the XCA order 2;
/// the two routes of the order 2 differ by 0.0065, the discretization
/// of the native kernel on the coarse Matsubara grid of this gate
/// (at `ntau = 128` the order 2 stands at 0.0041; the heavy gate
/// compares the two routes at the couplings below). The couplings
/// 0.15 and 0.30, in equilibrium and in real time, are checked by the
/// heavy gate `two_band_atom_realtime_native_oca_density_phonon_vs_ed`.
/// About 1 s in a release build, 13 s in a debug one.
#[test]
fn two_band_atom_equilibrium_native_oca_density_phonon_vs_ed() {
    use nqist::ed::EdReference;

    let (nt_rt, ntau, h_rt) = (24usize, 64usize, 0.025);
    let g = 0.02f64;
    let hs = build(2, SectorClass::SpinResolved);
    let ham = two_band_atom_ham(nt_rt + 2);
    let ed = EdReference::build_with_phonon(
        &ham,
        &hs,
        &[],
        &[],
        BETA,
        Some(&two_band_density_phonon(&vec![g; nt_rt + 2])),
    );
    let solve = |solver: Solver, order: usize| {
        let (s, v) = two_band_atom_equilibrium(solver, order, Some(g), nt_rt, ntau, h_rt);
        s.get_spgf_mat(&v, &[])
    };
    let (g1, g2, gx) = (
        solve(Solver::Ppsc, 1),
        solve(Solver::Ppsc, 2),
        solve(Solver::Xca, 2),
    );
    // the worst deviations over the two spin-up modes and all `tau`,
    // divided by `g^2`: of the native orders 1 and 2 and of the XCA
    // order 2 from the exact equilibrium, and between the two routes
    // of the order 2
    let mut e = [0.0f64; 4];
    for o in 0..2 {
        for m in 1..ntau {
            let exact = ed.greens_tau(o, BETA * m as f64 / ntau as f64);
            for (k, val) in [g1[o][m].re, g2[o][m].re, gx[o][m].re]
                .into_iter()
                .enumerate()
            {
                e[k] = e[k].max((val - exact).abs() / (g * g));
            }
            e[3] = e[3].max((g2[o][m].re - gx[o][m].re).abs() / (g * g));
        }
    }
    println!(
        "native route, equilibrium, phonon on the density g {g:.2}, ntau {ntau}: divided by g^2: |order 1 - ED| {:.4e}, |order 2 - ED| {:.4e}, |XCA order 2 - ED| {:.4e}, |order 2 - XCA order 2| {:.4e}",
        e[0], e[1], e[2], e[3]
    );
    // the order 2 takes the order-`g^2` deviation away, in the odd and
    // the even sectors alike
    assert!(
        e[1] < 0.02 * e[0],
        "order 2 {:.3e} does not beat order 1 {:.3e}, divided by g^2",
        e[1],
        e[0]
    );
    // and agrees with the XCA order 2 far below that deviation
    assert!(
        e[3] < 0.01 * e[0],
        "native minus XCA {:.3e}, divided by g^2",
        e[3]
    );
}

/// The native OCA route (`Solver::Ppsc`) on the same atom at the
/// couplings 0.15 and 0.30, in equilibrium and in real time, next to
/// the exact equilibrium, the exact evolution and the XCA solver. In
/// equilibrium the order 2 stands at 3.775e-3 and 3.825e-2 from the
/// exact equilibrium (the order 1 at 2.803e-2 and 7.587e-2) and at
/// 1.5e-7 and 7.3e-7 from the XCA order 2. In real time the kernels
/// carried the blueprint's factor `+1` for a bosonic line instead of
/// `-sig_sd` until 2026-12-13: the order 2 was worse than the order 1,
/// 1.457e-1 and 5.420e-1 from the exact evolution; measured since,
/// 1.055e-2 and 1.267e-1, the values of the XCA order 2 on the same
/// points (2026-12-13, release; 170 s). About 3 min in release; ignored by
/// default, `scripts/heavy_gates.list`.
#[test]
#[ignore = "about 3 min in release; registered in scripts/heavy_gates.list"]
fn two_band_atom_realtime_native_oca_density_phonon_vs_ed() {
    use nqist::ed::{EdEvolution, EdReference, hamiltonian_at_phonon};

    let (h_rt, nt_rt, ntau) = (0.025, 24usize, 128usize);
    let hs = build(2, SectorClass::SpinResolved);
    let pts = [
        (6usize, 0usize),
        (nt_rt / 2, 0),
        (nt_rt / 2, nt_rt / 4),
        (nt_rt, 0),
        (nt_rt, nt_rt / 2),
        (nt_rt, nt_rt - 1),
    ];
    let ham = two_band_atom_ham(nt_rt + 2);
    let phonon = |g: f64| two_band_density_phonon(&vec![g; nt_rt + 2]);
    // the budgets of the order 2: in equilibrium, in real time
    for (g, share, budgets) in [
        (0.15f64, 0.2, [1.0e-2, 2.0e-2]),
        (0.30, 0.8, [1.0e-1, 2.0e-1]),
    ] {
        let started = std::time::Instant::now();
        // in equilibrium: the native orders 1 and 2 and the XCA order 2
        // against the exact equilibrium
        let ed = EdReference::build_with_phonon(&ham, &hs, &[], &[], BETA, Some(&phonon(g)));
        let solve = |solver: Solver, order: usize| {
            let (s, v) = two_band_atom_equilibrium(solver, order, Some(g), nt_rt, ntau, h_rt);
            s.get_spgf_mat(&v, &[])
        };
        let (g1, g2, gx) = (
            solve(Solver::Ppsc, 1),
            solve(Solver::Ppsc, 2),
            solve(Solver::Xca, 2),
        );
        let mut e = [0.0f64; 4];
        for o in 0..2 {
            for m in 1..ntau {
                let exact = ed.greens_tau(o, BETA * m as f64 / ntau as f64);
                for (k, val) in [g1[o][m].re, g2[o][m].re, gx[o][m].re]
                    .into_iter()
                    .enumerate()
                {
                    e[k] = e[k].max((val - exact).abs());
                }
                e[3] = e[3].max((g2[o][m].re - gx[o][m].re).abs());
            }
        }
        println!(
            "native route, equilibrium, phonon on the density g {g:.2}: |order 1 - ED| {:.3e}, |order 2 - ED| {:.3e}, |XCA order 2 - ED| {:.3e}, |order 2 - XCA order 2| {:.3e}",
            e[0], e[1], e[2], e[3]
        );
        assert!(
            e[1] < share * e[0],
            "equilibrium: order 2 {:.3e} does not beat order 1 {:.3e}",
            e[1],
            e[0]
        );
        assert!(
            e[1] < budgets[0],
            "equilibrium: order 2 {:.3e} against the budget {:.1e}",
            e[1],
            budgets[0]
        );
        assert!(
            e[3] < 1.0e-3 * e[2],
            "equilibrium: native minus XCA {:.3e}",
            e[3]
        );
        // in real time: the native orders 1 and 2 against the exact
        // evolution
        let h0 = hamiltonian_at_phonon(&ham, &hs, &[], &[], -1, &phonon(g));
        let ev = EdEvolution::build_quench_with_layout(&h0, &h0, nt_rt, h_rt, BETA, &[0, 1], 4);
        let (s1, v1) = two_band_atom_run(Solver::Ppsc, 1, Some(g), nt_rt, ntau, h_rt);
        let (s2, v2) = two_band_atom_run(Solver::Ppsc, 2, Some(g), nt_rt, ntau, h_rt);
        // the worst deviations of the orders 1 and 2 over the ret and
        // the les component
        let mut d = [0.0f64; 2];
        for mode in 0..2 {
            for (n, j) in pts {
                let q1 = s1.get_spgf(&v1, n as i64, &[]);
                let q2 = s2.get_spgf(&v2, n as i64, &[]);
                for (p1, p2, exact) in [
                    (
                        q1[mode].ret.raw_block_at(n as i64, j as i64)[0],
                        q2[mode].ret.raw_block_at(n as i64, j as i64)[0],
                        ev.greens_ret(mode, n, j),
                    ),
                    (
                        q1[mode].less.raw_block_at(j as i64, n as i64)[0],
                        q2[mode].less.raw_block_at(j as i64, n as i64)[0],
                        ev.greens_les(mode, j, n),
                    ),
                ] {
                    d[0] = d[0].max((p1 - exact).abs());
                    d[1] = d[1].max((p2 - exact).abs());
                }
            }
        }
        println!(
            "native route, real time, phonon on the density g {g:.2}: |order 1 - ED| {:.3e}, |order 2 - ED| {:.3e} ({:.1} s)",
            d[0],
            d[1],
            started.elapsed().as_secs_f64()
        );
        // the order 2 beats the order 1 against the exact evolution
        assert!(
            d[1] < 0.5 * d[0],
            "real time: order 2 {:.3e} does not beat order 1 {:.3e}",
            d[1],
            d[0]
        );
        // and lands where the XCA order 2 does
        assert!(
            d[1] < budgets[1],
            "real time: order 2 {:.3e} against the budget {:.1e}",
            d[1],
            budgets[1]
        );
    }
}
