// Project : nQIST
// File    : tests/threeband_dimer/main.rs
// Purpose : three-band benchmark: crystal-field-split Kanamori
//           impurity (norb = 3), each orbital coupled to its own bath
//           site (spin-up channels only), against exact
//           diagonalization of the 512-state Fock space through the ED
//           module (`nqist::ed`: impurity bits 0..5 = 1u, 2u, 3u, 1d,
//           2d, 3d plus the bath bits 6, 7, 8).
//
//           Mirrors `tests/xca_twoband_dimer`: equilibrium Matsubara
//           Green's functions against `EdReference`, real-time
//           propagators (stationarity + J quench) against
//           `EdEvolution`. The impurity energies of the exact
//           reference come from `LocalHamiltonian::sector_block`
//           itself, so the ED Hamiltonian is convention-identical to
//           the solver's.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};
use nqist::dmft::set_bwd_from_fwd_mat;
use nqist::hamilton::LocalHamiltonian;
use nqist::hamilton::LocalHamiltonian::ThreeBand;
use nqist::hamilton::LocalHamiltonian::ThreeBandKanamori;
use nqist::hilbert::{HilbertSpace, SectorClass, build};
use nqist::ppsc::nca::{GfVertex, Hybridization};
use nqist::solver::{ImpuritySolver, Solver};

const BETA: f64 = 5.0;
const NTAU: usize = 64;
const NT: usize = 6;
const U_HUB: f64 = 2.0;
const J_HUND: f64 = 0.4;
const CRYSTAL: f64 = 0.8; // 0.5 * delta * (n1 - n2 - n3)
const V: [f64; 3] = [0.3, 0.35, 0.3];
const EPS_B: [f64; 3] = [0.5, -0.8, 0.9];

/// Constant three-band Hamiltonian series of length `len`.
fn mk_ham(u: f64, j: f64, delta: f64, len: usize) -> LocalHamiltonian {
    ThreeBand {
        mu: 0.0,
        u: vec![u; len],
        j: vec![j; len],
        delta: vec![delta; len],
        bz: vec![0.0; len],
    }
}

/// Dimer bath: one site per spin-up orbital (mode `o` = orbital
/// `o`), couplings scaled by `vscale`.
fn bath_scaled(vscale: f64) -> [nqist::ed::BathCoupling; 3] {
    [
        nqist::ed::BathCoupling {
            imp_mode: 0,
            eps: EPS_B[0],
            v: V[0] * vscale,
        },
        nqist::ed::BathCoupling {
            imp_mode: 1,
            eps: EPS_B[1],
            v: V[1] * vscale,
        },
        nqist::ed::BathCoupling {
            imp_mode: 2,
            eps: EPS_B[2],
            v: V[2] * vscale,
        },
    ]
}

/// Dimer bath at full hybridization.
fn bath() -> [nqist::ed::BathCoupling; 3] {
    bath_scaled(1.0)
}

fn k_tau(tau: f64, w: f64) -> f64 {
    -(-w * tau).exp() / (1.0 + (-BETA * w).exp())
}

/// Spin-up Green's-function vertices of the three orbitals.
fn up_verts(hs: &HilbertSpace) -> [GfVertex; 3] {
    [
        GfVertex {
            op_ann_fl: hs.flavor(0, 0, false),
            op_cre_fl: hs.flavor(0, 0, true),
        },
        GfVertex {
            op_ann_fl: hs.flavor(1, 0, false),
            op_cre_fl: hs.flavor(1, 0, true),
        },
        GfVertex {
            op_ann_fl: hs.flavor(2, 0, false),
            op_cre_fl: hs.flavor(2, 0, true),
        },
    ]
}

/// Solve the three-band impurity at expansion order `order` on the
/// Matsubara axis and return the spin-up Green's functions of the
/// three orbitals (`G[o][m]`, `m = 0..=ntau`).
fn solve_threeband(
    ham: &LocalHamiltonian,
    solver_kind: Solver,
    order: usize,
    pp_iters: usize,
    vscale: f64,
    ntau: usize,
) -> Vec<Vec<f64>> {
    let hs = build(3, SectorClass::SpinResolved);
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

    let contour = Contour::new(NT as i64, ntau as i64, 1, 1, 0.1, BETA);
    let dtau = BETA / ntau as f64;
    // per-orbital single-level baths
    let mut fwd = Vec::new();
    let mut cc = Vec::new();
    for o in 0..3 {
        let mut d = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for m in 0..=ntau {
            let t = dtau * m as f64;
            d.mat.block_mut(m)[0] = Complex::new((V[o] * vscale).powi(2) * k_tau(t, EPS_B[o]), 0.0);
        }
        let mut c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        set_bwd_from_fwd_mat(&mut c, &d);
        fwd.push(d);
        cc.push(c);
    }

    let verts = up_verts(&hs);
    let mut last: Vec<Vec<f64>> = Vec::new();
    let t0 = std::time::Instant::now();
    for it in 0..pp_iters {
        let mut ints = Vec::new();
        for o in 0..3 {
            ints.push(Hybridization {
                delta: &fwd[o],
                op_cre_fl: hs.flavor(o, 0, true),
                op_ann_fl: hs.flavor(o, 0, false),
                fermion: true,
                backward: false,
            });
            ints.push(Hybridization {
                delta: &cc[o],
                op_cre_fl: hs.flavor(o, 0, false),
                op_ann_fl: hs.flavor(o, 0, true),
                fermion: true,
                backward: true,
            });
        }
        solver.pp_step(-1, &ints);
        let g = solver.get_spgf_mat(&verts, &ints);
        let cur: Vec<Vec<f64>> = g
            .iter()
            .map(|row| row.iter().map(|z| z.re).collect())
            .collect();
        if it == 0 || it % 10 == 0 {
            eprintln!(
                "threeband-o{order} pp iter {it:3} (t {:>7.1?}): G(0) = {:.6} {:.6} {:.6}",
                t0.elapsed(),
                cur[0][0],
                cur[1][0],
                cur[2][0]
            );
        }
        if !last.is_empty() {
            let diff = last
                .iter()
                .flatten()
                .zip(cur.iter().flatten())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            if diff < 1.0e-10 {
                eprintln!("threeband-o{order} converged after {it} iterations");
                last = cur;
                break;
            }
        }
        last = cur;
    }
    last
}

fn main() {
    println!("run via cargo test --test threeband_dimer");
}

/// Diagnostic: NCA error profile along tau for several hybridization
/// strengths (locates a V-independent offset versus a diagrammatic
/// error); solver and ED bath are scaled together.
#[test]
#[ignore = "diagnostic profile printer"]
fn threeband_diag_profile() {
    use nqist::ed::EdReference;
    let hs = build(3, SectorClass::SpinResolved);
    let ham = mk_ham(U_HUB, J_HUND, CRYSTAL, NT + 2);
    let dtau = BETA / NTAU as f64;
    for (vscale, ntau) in [
        (1.0f64, NTAU),
        (0.5, NTAU),
        (0.25, NTAU),
        (0.1, NTAU),
        (1.0, 128),
    ] {
        let ed = EdReference::build(&ham, &hs, &bath_scaled(vscale), &[], BETA);
        let g = solve_threeband(&ham, Solver::Ppsc, 1, 200, vscale, ntau);
        let step = ntau / 16;
        for o in 0..3 {
            let mut worst = (0.0f64, 0usize);
            for m in 1..ntau {
                let d = (g[o][m] - ed.greens_tau(o, BETA * m as f64 / ntau as f64)).abs();
                if d > worst.0 {
                    worst = (d, m);
                }
            }
            let mut line = String::new();
            for m in (0..=ntau).step_by(step) {
                let tau = if ntau == NTAU {
                    dtau * m as f64
                } else {
                    BETA * m as f64 / ntau as f64
                };
                line.push_str(&format!(" {:+.5}/{:+.5}", g[o][m], ed.greens_tau(o, tau)));
            }
            println!(
                "vscale {vscale} ntau {ntau} orb {o}: worst {:+.3e} at m {} | solver/ed:{}",
                worst.0, worst.1, line
            );
        }
    }
}

// ------------------------------------------------------------------
// ED module self-checks on the 512-state space
// ------------------------------------------------------------------

#[test]
fn threeband_ed_selfchecks() {
    use nqist::ed::EdReference;
    let hs = build(3, SectorClass::SpinResolved);
    let ham = mk_ham(U_HUB, J_HUND, CRYSTAL, 2);
    let ed = EdReference::build(&ham, &hs, &bath(), &[], BETA);
    assert_eq!(ed.dim(), 512);
    assert_eq!(ed.nmodes(), 9);
    // canonical identity G^>(0) - G^<(0) = -i on every mode
    for m in 0..9 {
        let d = ed.greens_gtr(m, 0.0) - ed.greens_les(m, 0.0) + Complex::new(0.0, 1.0);
        assert!((d * d.conj()).re < 1e-18, "mode {m}: {d:?}");
    }
    // tau -> 0+ limit: G(0+) = -<c c^dag> = -(1 - <n>) per impurity mode
    for m in 0..6 {
        let n = ed.expectation(&[(m, true), (m, false)]).re;
        let g0 = ed.greens_tau(m, 1e-9);
        assert!(
            (g0 + (1.0 - n)).abs() < 1e-6,
            "mode {m}: G(0+) {g0} vs -(1 - n) {}",
            -(1.0 - n)
        );
    }
    // particle-hole symmetric point (delta = 0, zero-energy bath
    // levels): every mode is half filled and the equivalent orbitals
    // 1 and 3 (same V) have identical Green's functions
    let bath_ph = [
        nqist::ed::BathCoupling {
            imp_mode: 0,
            eps: 0.0,
            v: V[0],
        },
        nqist::ed::BathCoupling {
            imp_mode: 1,
            eps: 0.0,
            v: V[1],
        },
        nqist::ed::BathCoupling {
            imp_mode: 2,
            eps: 0.0,
            v: V[2],
        },
    ];
    let ed_ph = EdReference::build(&mk_ham(U_HUB, J_HUND, 0.0, 2), &hs, &bath_ph, &[], BETA);
    for m in 0..9 {
        let n = ed_ph.expectation(&[(m, true), (m, false)]).re;
        assert!((n - 0.5).abs() < 1e-10, "PH: mode {m} <n> = {n}");
    }
    for m in [1usize, 16, 32, 63] {
        let tau = BETA * m as f64 / 64.0;
        let (g1, g3) = (ed_ph.greens_tau(0, tau), ed_ph.greens_tau(2, tau));
        assert!(
            (g1 - g3).abs() < 1e-10,
            "PH: G1 vs G3 at tau {tau}: {g1} vs {g3}"
        );
    }
}

/// Atomic-limit cross-check: with zero hybridization the solver's
/// equilibrium G(tau) IS the atomic propagator (up to the Matsubara
/// Dyson quadrature error) and must equal the ED Lehmann result. The
/// residual must also shrink under grid refinement, which identifies
/// it as quadrature error.
fn atomic_crosscheck_error(sel: Solver, order: usize, ntau: usize) -> f64 {
    use nqist::ed::EdReference;
    let hs = build(3, SectorClass::SpinResolved);
    let ham = mk_ham(U_HUB, J_HUND, CRYSTAL, NT + 2);
    let contour = Contour::new(NT as i64, ntau as i64, 1, 1, 0.1, BETA);
    let z0 = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut ints = Vec::new();
    for o in 0..3 {
        ints.push(Hybridization {
            delta: &z0,
            op_cre_fl: hs.flavor(o, 0, true),
            op_ann_fl: hs.flavor(o, 0, false),
            fermion: true,
            backward: false,
        });
        ints.push(Hybridization {
            delta: &z0,
            op_cre_fl: hs.flavor(o, 0, false),
            op_ann_fl: hs.flavor(o, 0, true),
            fermion: true,
            backward: true,
        });
    }
    let verts = up_verts(&hs);
    let mut solver =
        ImpuritySolver::with_solver(NT, ntau, BETA, 0.02, 5, sel, order, hs.clone(), ham.clone());
    solver.solve_atomic();
    solver.pp_step(-1, &ints);
    solver.pp_step(-1, &ints);
    let g = solver.get_spgf_mat(&verts, &ints);
    let ed = EdReference::build(&ham, &hs, &[], &[], BETA);
    let mut worst = 0.0f64;
    for (orb, row) in g.iter().enumerate() {
        for i in 1..ntau {
            let tau = BETA * i as f64 / ntau as f64;
            worst = worst.max((row[i].re - ed.greens_tau(orb, tau)).abs());
        }
    }
    worst
}

/// `threeband_atomic_limit_crosscheck` for a solver selection and order.
fn check_threeband_atomic_limit(sel: Solver, order: usize) {
    let coarse = atomic_crosscheck_error(sel, order, NTAU);
    let fine = atomic_crosscheck_error(sel, order, 2 * NTAU);
    println!(
        "atomic crosscheck [three-band]: worst |G_solver - G_ed| = {coarse:.3e} (ntau {NTAU}), {fine:.3e} (ntau {})",
        2 * NTAU
    );
    if sel == Solver::Xca {
        // the DLR engine is grid-converged: the residual is the DLR
        // truncation (eps = 1e-10), the same on both grids (measured
        // 9.1e-11), so there is no grid refinement to check
        assert!(
            coarse < 1.0e-9 && fine < 1.0e-9,
            "atomic: DLR accuracy expected, got {coarse:.3e} / {fine:.3e}"
        );
        return;
    }
    assert!(
        coarse < 5.0e-6,
        "atomic: quadrature-level expected, got {coarse:.3e}"
    );
    assert!(
        fine < 0.2 * coarse,
        "atomic: residual must shrink under grid refinement: {coarse:.3e} -> {fine:.3e}"
    );
}

#[test]
fn threeband_atomic_limit_crosscheck() {
    check_threeband_atomic_limit(Solver::Ppsc, 1);
}

/// Solver-selection parity: XCA order 1 and order 2 on the atomic-limit
/// cross-check, same assertion as `threeband_atomic_limit_crosscheck`.
#[test]
fn threeband_atomic_limit_crosscheck_xca() {
    for order in [1usize, 2] {
        check_threeband_atomic_limit(Solver::Xca, order);
    }
}

// ------------------------------------------------------------------
// equilibrium dimer: NCA / OCA against ED
// ------------------------------------------------------------------

fn dimer_errors(
    ham: &LocalHamiltonian,
    solver_kind: Solver,
    order: usize,
    vscale: f64,
) -> [f64; 3] {
    use nqist::ed::EdReference;
    let hs = build(3, SectorClass::SpinResolved);
    let ed = EdReference::build(ham, &hs, &bath_scaled(vscale), &[], BETA);
    let g = solve_threeband(ham, solver_kind, order, 200, vscale, NTAU);
    let dtau = BETA / NTAU as f64;
    let mut err = [0.0f64; 3];
    for o in 0..3 {
        for m in 1..NTAU {
            err[o] = err[o].max((g[o][m] - ed.greens_tau(o, dtau * m as f64)).abs());
        }
    }
    err
}

/// Hybridization-scaling diagnostic: the NCA dimer error follows the
/// leading missing diagrams (~ v^4); a structural defect in the
/// three-band vertex algebra would not follow the scaling.
#[test]
fn threeband_dimer_nca_scaling() {
    check_threeband_dimer_nca_scaling(Solver::Ppsc);
}

/// `threeband_dimer_nca_scaling` for the order-1 solver selection.
fn check_threeband_dimer_nca_scaling(sel: Solver) {
    let ham = mk_ham(U_HUB, J_HUND, CRYSTAL, NT + 2);
    let full = dimer_errors(&ham, sel, 1, 1.0);
    let half = dimer_errors(&ham, sel, 1, 0.5);
    println!(
        "scaling [three-band]: NCA err {full:?} at V, {half:?} at V/2, ratios {:.4} {:.4} {:.4}",
        half[0] / full[0],
        half[1] / full[1],
        half[2] / full[2]
    );
    for o in 0..3 {
        assert!(
            half[o] < 0.5 * full[o],
            "orbital {o}: errors must shrink with the hybridization: {full:?} vs {half:?}"
        );
    }
}

/// Solver-selection parity: XCA order 1 on the hybridization-scaling
/// diagnostic, same assertion as `threeband_dimer_nca_scaling`.
#[test]
fn threeband_dimer_nca_scaling_xca() {
    check_threeband_dimer_nca_scaling(Solver::Xca);
}

/// Regression gate of the OCA Green's-function statistics sign on the
/// three-band density dimer (the three-band counterpart of
/// `xca_twoband_dimer::kanamori_dimer_order2_gf_spread_scaling`): the
/// OCA error against ED must shrink as V^4 - at least a factor 8 per
/// halving of the hybridization, where NCA only gives 4 - and stay
/// below the NCA error at every scale. Three points V, V/2, V/4 give
/// two ratios; a V^2 contamination (the statistics-sign defect gave
/// 0.25) shows up in both. Measured OCA-ED on the NTAU = 64 grid:
/// 4.32e-4 / 6.33e-4 / 8.59e-4 at V, 2.28e-5 / 3.55e-5 / 5.47e-5 at
/// V/2 and 2.47e-6 / 2.20e-6 / 3.51e-6 at V/4, i.e. ratios
/// 0.053 / 0.056 / 0.064 and 0.109 / 0.062 / 0.064. The 0.109 of
/// orbital 0 at V/4 is the Matsubara quadrature floor of the NTAU = 64
/// grid, not a subleading term: the V^4 extrapolation of its V/2 error
/// is 1.42e-6, and the same point gives 1.37e-6 on NTAU = 96 and
/// 1.3e-5 on NTAU = 48 (all three orbitals). HEAVY: three OCA solves
/// of the 512-state dimer (~145 s each).
#[test]
#[ignore = "heavy (~8 min); run via scripts/heavy_gates.sh"]
fn threeband_dimer_oca_hybridization_scaling() {
    check_threeband_dimer_order2_hybridization_scaling(Solver::Ppsc);
}

/// Solver-selection parity: XCA order 2 against XCA order 1 on the
/// hybridization-scaling gate, same assertions as
/// `threeband_dimer_oca_hybridization_scaling`. A default gate: XCA(2)
/// solves this dimer in seconds where the native OCA needs ~145 s per
/// solve (measured 34 s; errors identical to the native gate).
#[test]
fn threeband_dimer_xca_oca_hybridization_scaling() {
    check_threeband_dimer_order2_hybridization_scaling(Solver::Xca);
}

/// `threeband_dimer_oca_hybridization_scaling` for a solver selection:
/// its order 2 against its order 1 at V, V/2 and V/4.
fn check_threeband_dimer_order2_hybridization_scaling(sel: Solver) {
    let ham = density_ham();
    let scales = [1.0f64, 0.5, 0.25];
    let mut oca = Vec::new();
    let mut nca = Vec::new();
    for &vscale in &scales {
        let o = dimer_errors(&ham, sel, 2, vscale);
        let n = dimer_errors(&ham, sel, 1, vscale);
        println!("scaling [three-band] hybridization x{vscale}: OCA err {o:?}, NCA err {n:?}");
        oca.push(o);
        nca.push(n);
    }
    for (s, &vscale) in scales.iter().enumerate() {
        for o in 0..3 {
            assert!(
                oca[s][o] < nca[s][o],
                "hybridization x{vscale}, orbital {o}: OCA error {:.3e} must stay below NCA {:.3e}",
                oca[s][o],
                nca[s][o]
            );
        }
    }
    for s in 1..scales.len() {
        for o in 0..3 {
            let ratio = oca[s][o] / oca[s - 1][o];
            println!(
                "scaling [three-band] hybridization x{} -> x{}, orbital {o}: OCA ratio {ratio:.4}",
                scales[s - 1],
                scales[s]
            );
            assert!(
                ratio <= 0.125,
                "hybridization x{} -> x{}, orbital {o}: OCA error must shrink as V^4 (ratio <= 1/8), got {ratio:.4}",
                scales[s - 1],
                scales[s]
            );
        }
    }
}

fn density_ham() -> LocalHamiltonian {
    mk_ham(U_HUB, J_HUND, CRYSTAL, NT + 2)
}

/// Full rotationally-invariant three-band Kanamori (spin flip + pair
/// hopping, verified at the multiplet level in `hamilton`) with a
/// finite field: covers the off-diagonal interaction strings and the
/// Bz != 0 path end-to-end.
fn kanamori_bz_ham() -> LocalHamiltonian {
    ThreeBandKanamori {
        mu: 0.0,
        u: vec![U_HUB; NT + 2],
        j: vec![J_HUND; NT + 2],
        delta: vec![CRYSTAL; NT + 2],
        bz: vec![0.2; NT + 2],
    }
}

/// Equilibrium dimer gate for a solver selection: every orbital's
/// error against the ED module's 512-state exact reference must stay
/// below `budget`. The budgets are absolute, with a factor ~2-3 over
/// the measured errors: the NCA error scales as V^2, the OCA error as
/// V^4. The same function serves the PPSC-like kernels and the XCA
/// series, so both pass the identical assertion at the matching order
/// (XCA(1) = NCA, XCA(1)+XCA(2) = OCA).
fn check_dimer_vs_ed(sel: Solver, order: usize, ham: LocalHamiltonian, budget: f64) {
    let err = dimer_errors(&ham, sel, order, 1.0);
    println!(
        "threeband {sel:?} order {order}: max |G-Ged| orb1 {:+.6e} orb2 {:+.6e} orb3 {:+.6e}",
        err[0], err[1], err[2]
    );
    assert!(
        err.iter().all(|e| *e < budget),
        "{sel:?} order {order}: {err:?}"
    );
}

/// Density-density three-band dimer: NCA.
#[test]
fn threeband_dimer_nca_vs_ed() {
    check_dimer_vs_ed(Solver::Ppsc, 1, density_ham(), 2.0e-2);
}

/// Density-density three-band dimer: TCI order 1 (the NCA equivalent),
/// same budget as `threeband_dimer_nca_vs_ed`; exercises the TCI core
/// on a genuine three-band sector decomposition.
#[test]
fn threeband_dimer_tci_nca_vs_ed() {
    check_dimer_vs_ed(Solver::Tci, 1, density_ham(), 2.0e-2);
}

/// Density-density three-band dimer: OCA. Measured ~145 s in release
/// (the Matsubara OCA kernel costs ~30 s per pseudo-particle
/// iteration at ntau = 64), so it is a default gate. Measured error
/// 4.32e-4 / 6.33e-4 / 8.59e-4 (2.28e-5 / 3.55e-5 / 5.47e-5 at V/2,
/// i.e. ~ V^4; 1.55e-2 / 1.88e-2 / 2.06e-2 before the statistics-sign
/// fix of the OCA one-line Green's-function diagram).
#[test]
fn threeband_dimer_oca_vs_ed() {
    check_dimer_vs_ed(Solver::Ppsc, 2, density_ham(), 2.0e-3);
}

/// Density-density three-band dimer: TCI order 2 (the OCA equivalent),
/// same budget as the native OCA gate. Heavy: the chain and ring
/// integrals of sixteen sectors; run via `scripts/heavy_gates.sh`.
#[test]
#[ignore = "heavy: three-band TCI(2) equilibrium dimer; registered in scripts/heavy_gates.list"]
fn threeband_dimer_tci_oca_vs_ed() {
    check_dimer_vs_ed(Solver::Tci, 2, density_ham(), 2.0e-3);
}

/// Density-density three-band dimer: XCA order 1 (the NCA
/// equivalent), same budget as `threeband_dimer_nca_vs_ed`.
#[test]
fn threeband_dimer_xca_nca_vs_ed() {
    check_dimer_vs_ed(Solver::Xca, 1, density_ham(), 2.0e-2);
}

/// Density-density three-band dimer: XCA order 2 (the OCA
/// equivalent), same budget as `threeband_dimer_oca_vs_ed`.
#[test]
fn threeband_dimer_xca_oca_vs_ed() {
    check_dimer_vs_ed(Solver::Xca, 2, density_ham(), 2.0e-3);
}

/// Full Kanamori three-band dimer with Bz = 0.2: NCA.
#[test]
fn threeband_kanamori_bz_nca_vs_ed() {
    check_dimer_vs_ed(Solver::Ppsc, 1, kanamori_bz_ham(), 2.5e-2);
}

/// Full Kanamori three-band dimer with Bz = 0.2: TCI order 1, same
/// budget as `threeband_kanamori_bz_nca_vs_ed`; covers the off-diagonal
/// interaction strings on the TCI path.
#[test]
fn threeband_kanamori_bz_tci_nca_vs_ed() {
    check_dimer_vs_ed(Solver::Tci, 1, kanamori_bz_ham(), 2.5e-2);
}

/// Full Kanamori three-band dimer with Bz = 0.2: OCA. Measured ~230 s
/// in release, so it is a default gate. Measured error 2.48e-4 /
/// 3.20e-4 / 6.53e-4 (1.46e-5 / 2.38e-5 / 4.16e-5 at V/2, ~ V^4;
/// 2.37e-2 / 5.30e-3 / 3.24e-2 before the statistics-sign fix).
#[test]
fn threeband_kanamori_bz_oca_vs_ed() {
    check_dimer_vs_ed(Solver::Ppsc, 2, kanamori_bz_ham(), 1.5e-3);
}

/// Full Kanamori three-band dimer with Bz = 0.2: TCI order 2, same
/// budget as the native OCA gate. Heavy.
#[test]
#[ignore = "heavy: three-band TCI(2) full Kanamori equilibrium dimer; registered in scripts/heavy_gates.list"]
fn threeband_kanamori_bz_tci_oca_vs_ed() {
    check_dimer_vs_ed(Solver::Tci, 2, kanamori_bz_ham(), 1.5e-3);
}

/// Full Kanamori three-band dimer with Bz = 0.2: XCA order 1, same
/// budget as `threeband_kanamori_bz_nca_vs_ed`.
#[test]
fn threeband_kanamori_bz_xca_nca_vs_ed() {
    check_dimer_vs_ed(Solver::Xca, 1, kanamori_bz_ham(), 2.5e-2);
}

/// Full Kanamori three-band dimer with Bz = 0.2: XCA order 2, same
/// budget as `threeband_kanamori_bz_oca_vs_ed`.
#[test]
fn threeband_kanamori_bz_xca_oca_vs_ed() {
    check_dimer_vs_ed(Solver::Xca, 2, kanamori_bz_ham(), 1.5e-3);
}

/// Equilibrium gate of the XCA series for a three-band model: the
/// errors of the orders 1, 2 and 3 against the 512-state exact
/// reference must stay below `budgets[order - 1]`, orbital by orbital,
/// and must fall by a factor of 5 from order to order (the criterion of
/// `xca_twoband_dimer_converges_to_exact` in `tests/xca_twoband_dimer`).
fn check_xca_series_vs_ed(ham: LocalHamiltonian, budgets: [[f64; 3]; 3]) {
    let mut errors: Vec<[f64; 3]> = Vec::new();
    for order in 1..=3usize {
        let started = std::time::Instant::now();
        let err = dimer_errors(&ham, Solver::Xca, order, 1.0);
        println!(
            "threeband Xca order {order}: max |G-Ged| orb1 {:+.6e} orb2 {:+.6e} orb3 {:+.6e} ({} s)",
            err[0],
            err[1],
            err[2],
            started.elapsed().as_secs()
        );
        errors.push(err);
    }
    for o in 0..3 {
        for order in 0..3 {
            assert!(
                errors[order][o] < budgets[order][o],
                "order {}, orbital {o}: {errors:?}",
                order + 1
            );
        }
        assert!(
            errors[1][o] < 0.2 * errors[0][o] && errors[2][o] < 0.2 * errors[1][o],
            "orbital {o}: the series must fall order by order: {errors:?}"
        );
    }
}

/// The XCA series on the density-density three-band dimer: orders 1 to
/// 3 against the exact reference, falling order by order. The orders 1
/// and 2 are those of the default gates above; the order 3 had not been
/// run on this dimer before. It measures 5.88e-5 / 7.13e-5 / 8.55e-5
/// against 4.33e-4 / 6.33e-4 / 8.60e-4 at the order 2 (a factor 7 to
/// 10). Its Matsubara step costs about 12 minutes (7 iterations of
/// the pseudo-particle self-consistency at 104 s each, against 1.4 s at
/// the order 2), and the outer loop takes two of them. HEAVY: 25 to
/// 32 min in a release build, depending on the load (1520 s on a quiet
/// machine, 1917 s with the machine loaded); ignored for the default
/// suite, run via `scripts/heavy_gates.sh`.
#[test]
#[ignore = "heavy: three-band XCA(3) equilibrium dimer, density model (25 to 32 min); run via scripts/heavy_gates.sh"]
fn threeband_dimer_xca_series_vs_ed() {
    check_xca_series_vs_ed(density_ham(), [[2.0e-2; 3], [2.0e-3; 3], [3.0e-4; 3]]);
}

/// The XCA series on the full Kanamori three-band dimer with Bz = 0.2:
/// orders 1 to 3 against the exact reference, falling order by order.
/// The order 3 measures 2.04e-5 / 2.45e-5 / 4.19e-5 against 2.48e-4 /
/// 3.20e-4 / 6.55e-4 at the order 2 (a factor 12 to 16). HEAVY: 30 to
/// 32 min in a release build, depending on the load (1813 s on a quiet
/// machine, 1941 s with the machine loaded); the Matsubara step of the
/// order 3 takes 14 minutes here, against 12 on the density-density
/// model. Ignored for the default suite, run via `scripts/heavy_gates.sh`.
#[test]
#[ignore = "heavy: three-band XCA(3) equilibrium dimer, full Kanamori (30 to 32 min); run via scripts/heavy_gates.sh"]
fn threeband_kanamori_bz_xca_series_vs_ed() {
    check_xca_series_vs_ed(kanamori_bz_ham(), [[2.5e-2; 3], [1.5e-3; 3], [1.5e-4; 3]]);
}

// ------------------------------------------------------------------
// real-time dimer: stationarity + J quench against EdEvolution
// ------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum RtQuench {
    J,
    Bz,
    Delta,
}

fn threeband_series(
    kanamori: bool,
    u: f64,
    j: Vec<f64>,
    delta: Vec<f64>,
    bz: Vec<f64>,
) -> LocalHamiltonian {
    if kanamori {
        ThreeBandKanamori {
            mu: 0.0,
            u: vec![u; j.len()],
            j,
            delta,
            bz,
        }
    } else {
        ThreeBand {
            mu: 0.0,
            u: vec![u; j.len()],
            j,
            delta,
            bz,
        }
    }
}

fn quench_series(value_eq: f64, value_q: f64, len: usize) -> Vec<f64> {
    let mut v = vec![value_eq; len];
    for x in v.iter_mut().skip(1) {
        *x = value_q;
    }
    v
}

/// The PPSC-like kernels (orders 1 and 2 of `check_threeband_dimer_realtime`).
fn check_threeband_dimer_realtime(
    order: usize,
    nt_rt: usize,
    ntau: usize,
    with_stationarity: bool,
    kanamori: bool,
    quench: RtQuench,
) {
    check_threeband_dimer_realtime_sel(
        Solver::Ppsc,
        order,
        nt_rt,
        ntau,
        with_stationarity,
        kanamori,
        quench,
    );
}

/// The three-band real-time dimer gates for a solver selection: both
/// legs and budgets are those described above. Returns the error of
/// the quench leg against the exact evolution.
#[allow(clippy::too_many_arguments)]
fn check_threeband_dimer_realtime_sel(
    sel: Solver,
    order: usize,
    nt_rt: usize,
    ntau: usize,
    with_stationarity: bool,
    kanamori: bool,
    quench: RtQuench,
) -> f64 {
    check_threeband_dimer_realtime_full(
        sel,
        order,
        nt_rt,
        ntau,
        with_stationarity,
        kanamori,
        quench,
        false,
    )
}

/// [`check_threeband_dimer_realtime_sel`], plus the optional V/2
/// hybridization-scaling leg of the OCA quench error.
#[allow(clippy::too_many_arguments)]
fn check_threeband_dimer_realtime_full(
    sel: Solver,
    order: usize,
    nt_rt: usize,
    ntau: usize,
    with_stationarity: bool,
    kanamori: bool,
    quench: RtQuench,
    with_scaling: bool,
) -> f64 {
    use std::time::Instant;

    use nqist::ed::{EdEvolution, hamiltonian_at};

    // NQIST_H: diagnostic real-time step override (keeps the physical
    // window nt_rt * 0.025 fixed, so nt_rt scales as 1/h)
    let h_rt: f64 = std::env::var("NQIST_H")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.025);
    let nt_rt = if std::env::var_os("NQIST_H").is_some() {
        (nt_rt as f64 * 0.025 / h_rt).round() as usize
    } else {
        nt_rt
    };
    let (h_rt, kt) = (h_rt, 5usize);
    let (j0, j1) = (0.4f64, 0.55f64);
    let (d0, d1) = (CRYSTAL, CRYSTAL * 1.25);
    let (b0, b1) = (0.2f64, 0.5f64);
    let len = nt_rt + 2;
    let bz_eq = if kanamori { b0 } else { 0.0 };
    let bz_q = if kanamori && quench == RtQuench::Bz {
        b1
    } else {
        bz_eq
    };
    let delta_q = if quench == RtQuench::Delta { d1 } else { d0 };
    let j_q = if quench == RtQuench::J { j1 } else { j0 };
    let hs = build(3, SectorClass::SpinResolved);
    let ham_eq = threeband_series(
        kanamori,
        U_HUB,
        vec![j0; len],
        vec![d0; len],
        vec![bz_eq; len],
    );
    let ham_q = threeband_series(
        kanamori,
        U_HUB,
        quench_series(j0, j_q, len),
        quench_series(d0, delta_q, len),
        quench_series(bz_eq, bz_q, len),
    );

    // static analytic single-level up-only bath on the full contour:
    // TTI propagators generated by the KB dyson solvers (Sigma = 0,
    // H = eps), scaled by v^2 (validated dimer-driver construction of
    // tests/xca_twoband_dimer)
    let contour = Contour::new(nt_rt as i64, ntau as i64, 1, 1, h_rt * nt_rt as f64, BETA);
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
    let lvl: Vec<ContourGreen> = EPS_B.iter().map(|&e| mk_level(e)).collect();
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
    let verts = up_verts(&hs);

    let run = |case: &str, ham: &LocalHamiltonian, vscale: f64| -> ImpuritySolver {
        let started = Instant::now();
        eprintln!("[threeband m={order} {case}] starting equilibrium, nt={nt_rt}, ntau={ntau}");
        let mut solver = ImpuritySolver::with_solver(
            nt_rt,
            ntau,
            BETA,
            h_rt,
            kt,
            sel,
            order,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let zero = || ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let pairs: Vec<(ContourGreen, ContourGreen)> = (0..3)
            .map(|o| {
                if vscale == 0.0 {
                    (zero(), zero())
                } else {
                    mk_pair(&lvl[o], V[o] * vscale)
                }
            })
            .collect();
        let mut pp_ints = Vec::new();
        for o in 0..3 {
            pp_ints.push(Hybridization {
                delta: &pairs[o].0,
                op_cre_fl: hs.flavor(o, 0, true),
                op_ann_fl: hs.flavor(o, 0, false),
                fermion: true,
                backward: false,
            });
            pp_ints.push(Hybridization {
                delta: &pairs[o].1,
                op_cre_fl: hs.flavor(o, 0, false),
                op_ann_fl: hs.flavor(o, 0, true),
                fermion: true,
                backward: true,
            });
        }
        let mut last: Vec<f64> = Vec::new();
        for iter in 1..=200 {
            solver.pp_step(-1, &pp_ints);
            let g = solver.get_spgf_mat(&verts, &pp_ints);
            let cur: Vec<f64> = g.iter().flatten().map(|z| z.re).collect();
            let converged =
                !last.is_empty() && last.iter().zip(&cur).all(|(a, b)| (a - b).abs() < 1.0e-10);
            if iter == 1 || iter % 10 == 0 || converged {
                eprintln!(
                    "[threeband m={order} {case}] equilibrium iteration {iter}/200 finished, converged={converged}, elapsed={:.2?}",
                    started.elapsed()
                );
            }
            if converged {
                break;
            }
            last = cur;
        }
        eprintln!(
            "[threeband m={order} {case}] starting real-time propagation after {:.2?}",
            started.elapsed()
        );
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
            "[threeband m={order} {case}] done in {:.2?}",
            started.elapsed()
        );
        solver
    };

    // -- leg 1: no-quench stationarity (TTI)
    if with_stationarity {
        // v = 0 bisect: the atomic leg must be exactly stationary
        let mut solver = run("atomic", &ham_eq, 0.0);
        solver.update_density_matrix(0);
        let obs0 = nqist::observable::update_exp_vals_three_band(&solver, 0);
        let mut drift = 0.0f64;
        for tstp in 1..=nt_rt as i64 {
            solver.update_density_matrix(tstp);
            let obs = nqist::observable::update_exp_vals_three_band(&solver, tstp);
            let parts = [
                (obs.n1 - obs0.n1).abs(),
                (obs.n2 - obs0.n2).abs(),
                (obs.n3 - obs0.n3).abs(),
                (obs.e_int - obs0.e_int).abs(),
                (obs.q - obs0.q).abs(),
            ];
            eprintln!(
                "atomic TTI tstp {tstp}: n1 {:+.3e} n2 {:+.3e} n3 {:+.3e} e_int {:+.3e} Q {:+.3e}",
                parts[0], parts[1], parts[2], parts[3], parts[4]
            );
            drift = drift
                .max(parts[0])
                .max(parts[1])
                .max(parts[2])
                .max(parts[3]);
        }
        println!("realtime TTI drift [three-band, v=0]: {drift:.3e}");
        assert!(drift < 1e-8, "atomic leg must be stationary: {drift:.3e}");

        let mut solver = run("steady", &ham_eq, 1.0);
        solver.update_density_matrix(0);
        let obs0 = nqist::observable::update_exp_vals_three_band(&solver, 0);
        let mut drift = 0.0f64;
        for tstp in 1..=nt_rt as i64 {
            solver.update_density_matrix(tstp);
            let obs = nqist::observable::update_exp_vals_three_band(&solver, tstp);
            let row_drift = 0.0f64
                .max((obs.n1 - obs0.n1).abs())
                .max((obs.n2 - obs0.n2).abs())
                .max((obs.n3 - obs0.n3).abs())
                .max((obs.e_int - obs0.e_int).abs());
            drift = drift.max(row_drift);
        }
        println!("realtime TTI drift [three-band] (n1, n2, n3, e_int): {drift:.3e}");
        // The OCA leg runs at ntau = 64 (the OCA matrix kernels cost
        // ~35 s per real-time step already at ntau = 32, so ntau = 128
        // would take ~10 min per step), where the tstp = 0 Matsubara
        // quadrature error is 2.6e-6 (`threeband_atomic_limit_crosscheck`);
        // that leg is gated at 5e-6, the NCA leg (ntau = 128) keeps 1e-6.
        // The atomic leg and the ED quench gate stay untouched.
        let steady_gate = if order >= 2 { 5e-6 } else { 1e-6 };
        assert!(
            drift < steady_gate,
            "TTI stationarity broken: {drift:.3e} (gate {steady_gate:.0e})"
        );
    }

    // -- leg 2: the quench vs the exact unitary evolution, at
    // hybridization scale `vscale` of the bath couplings (1.0: the
    // gate; 0.5: the OCA scaling leg)
    let quench_tag = match quench {
        RtQuench::J => "J",
        RtQuench::Bz => "Bz",
        RtQuench::Delta => "delta",
    };
    let quench_error = |vscale: f64| -> f64 {
        let ed_start = Instant::now();
        eprintln!(
            "[threeband m={order}] building 512-state ED quench reference (hybridization x{vscale})"
        );
        let h0 = hamiltonian_at(&ham_q, &hs, &bath_scaled(vscale), &[], -1);
        let h1 = hamiltonian_at(&ham_q, &hs, &bath_scaled(vscale), &[], 0);
        let ev = EdEvolution::build_quench(&h0, &h1, nt_rt, h_rt, BETA, &[0, 1, 2]);
        eprintln!(
            "[threeband m={order}] ED reference ready in {:.2?}",
            ed_start.elapsed()
        );
        // hybridization list of the quench leg: the OCA vertex diagrams
        // of the real-time G are built from the channels (an empty list
        // silently evaluates the bare NCA closure)
        let q_pairs: Vec<(ContourGreen, ContourGreen)> =
            (0..3).map(|o| mk_pair(&lvl[o], V[o] * vscale)).collect();
        let mut q_ints = Vec::new();
        for o in 0..3 {
            q_ints.push(Hybridization {
                delta: &q_pairs[o].0,
                op_cre_fl: hs.flavor(o, 0, true),
                op_ann_fl: hs.flavor(o, 0, false),
                fermion: true,
                backward: false,
            });
            q_ints.push(Hybridization {
                delta: &q_pairs[o].1,
                op_cre_fl: hs.flavor(o, 0, false),
                op_ann_fl: hs.flavor(o, 0, true),
                fermion: true,
                backward: true,
            });
        }
        let solver = run(
            &format!("{quench_tag} quench, hybridization x{vscale}"),
            &ham_q,
            vscale,
        );
        let points: Vec<(usize, usize)> = if nt_rt <= 12 {
            vec![(5, 0), (nt_rt, 0), (nt_rt, nt_rt / 2), (nt_rt, nt_rt - 1)]
        } else {
            vec![
                (5, 0),
                (nt_rt / 2, 0),
                (nt_rt / 2, nt_rt / 4),
                (nt_rt, 0),
                (nt_rt, nt_rt / 2),
                (nt_rt, nt_rt - 1),
            ]
        };
        let mut w = 0.0f64;
        // One call of get_spgf per comparison point: the three orbitals
        // come out of the same call, and the solver keeps nothing of the
        // loops of the order 3 between calls (minutes per call here).
        for (n, j) in points.clone() {
            let gf = solver.get_spgf(&verts, n as i64, &q_ints);
            for mode in [0usize, 1, 2] {
                let g_ret = gf[mode].ret.raw_block_at(n as i64, j as i64)[0];
                let g_les = gf[mode].less.raw_block_at(j as i64, n as i64)[0];
                for (tag, a, b) in [
                    ("ret", g_ret, ev.greens_ret(mode, n, j)),
                    ("les", g_les, ev.greens_les(mode, j, n)),
                ] {
                    let d = (a - b).abs();
                    if d > w {
                        println!(
                            "quench [threeband m={order}, hybridization x{vscale}] worst so far: mode {mode} {tag} ({n},{j}): {d:.3e}"
                        );
                    }
                    w = w.max(d);
                }
            }
        }
        w
    };
    let w = quench_error(1.0);
    println!(
        "realtime {quench_tag}-quench order {order} [three-band{}]: worst |G - G_ed| {w:.3e}",
        if kanamori { " full Kanamori" } else { "" }
    );
    // Absolute budgets. The error grows with the separation (worst
    // at t = 0.6, like on the two-band dimer); the full-Kanamori /
    // field-quench legs add the off-diagonal strings and a finite
    // field. Order 1 (NCA) measures 6.552e-2 on the density dimer.
    // Order 2 (OCA with its one-line vertex diagrams of G and the
    // statistics-sign fix) measures 1.575e-3 on the density dimer and
    // 1.190e-3 on the full-Kanamori dimer (6.627e-2 before the fix,
    // i.e. no better than NCA). Order 3 (the chain evaluator) measures
    // 1.455e-5 on the density dimer at (6, 64), against 3.529e-4 for
    // the order 2 on the same grid.
    let budget = if order == 1 {
        if kanamori { 1.0e-1 } else { 8.0e-2 }
    } else if order == 2 {
        5.0e-3
    } else {
        1.0e-4
    };
    assert!(
        w < budget,
        "quench error {w:.3e} exceeds the three-band budget {budget:.1e}"
    );

    // -- leg 3: hybridization scaling of the OCA quench error. OCA is
    // fourth order in the hybridization (about 16 per halving; NCA
    // would only give 4), so halving the couplings must shrink the
    // error by at least a factor 8.
    if with_scaling {
        let w_half = quench_error(0.5);
        println!(
            "realtime OCA hybridization scaling [three-band{}]: V {w:.3e}, V/2 {w_half:.3e}, ratio {:.3e}",
            if kanamori { " full Kanamori" } else { "" },
            w_half / w
        );
        assert!(
            w_half < w / 8.0,
            "OCA quench error must scale as V^4 (ratio ~1/16): V {w:.3e}, V/2 {w_half:.3e}"
        );
    }
    w
}

/// Tier 2 gate: three-band real-time NCA with the full dimer. Two
/// legs: (i) no-quench stationarity pre-gate - the real-time stack
/// (analytic single-level bath fill + set_t0/extrapolate/pp_step)
/// propagated from the converged Matsubara state must keep the
/// equal-time observables static to quadrature level (TTI); (ii) J
/// quench 0.4 -> 0.55 vs the exact unitary evolution (EdEvolution)
/// at NCA accuracy.
///
/// Grid notes (measured): the tstp = 0 observables carry the
/// Matsubara quadrature error (2.6e-6 at 64 points, 4.4e-8 at 128,
/// see `threeband_atomic_limit_crosscheck`), and the real-time
/// quadrature noise of the extensive `e_int` (|E| ~ 11, 16 sectors)
/// is 1.7e-8 at h = 0.05 but 3.1e-10 at h = 0.025. The two-band gates
/// (1e-8 atomic, 1e-6 steady) are therefore run at ntau = 128 and
/// h = 0.025 (window 0.6, nt = 24).
#[test]
fn threeband_dimer_realtime_nca_vs_ed() {
    check_threeband_dimer_realtime(1, 24, 128, true, false, RtQuench::J);
}

/// Solver-selection parity: XCA order 1 on the same gates as
/// `threeband_dimer_realtime_nca_vs_ed`.
#[test]
fn threeband_dimer_realtime_xca_nca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Xca, 1, 24, 128, true, false, RtQuench::J);
}

/// Three-band real-time dimer: TCI order 1 (the NCA equivalent), the
/// same stationarity and J-quench gates as the native NCA run. Heavy.
#[test]
#[ignore = "heavy: three-band TCI(1) real-time dimer; registered in scripts/heavy_gates.list"]
fn threeband_dimer_realtime_tci_nca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Tci, 1, 24, 128, true, false, RtQuench::J);
}

/// Three-band real-time dimer: TCI order 2 over the chains and rings
/// with the OCA budgets of the native gate. Heavy.
#[test]
#[ignore = "heavy: three-band TCI(2) real-time dimer; registered in scripts/heavy_gates.list"]
fn threeband_dimer_realtime_tci_oca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Tci, 2, 24, 64, true, false, RtQuench::J);
}

/// Tier 2 gate: three-band real-time OCA with the full dimer
/// (stationarity + J quench vs EdEvolution). Runs on the ntau = 64
/// grid with the OCA steady-state gate of 5e-6 (see the gate note in
/// `check_threeband_dimer_realtime`); the atomic leg is that of the
/// NCA gate, the quench budget 5e-3 (measured 1.575e-3), plus the V/2
/// hybridization-scaling leg of the quench error (OCA ~ V^4: measured
/// 9.388e-5 at V/2, ratio 0.060). HEAVY
/// (measured 55m46s before the scaling leg:
/// ~80 s per real-time step in the OCA matrix kernels at ntau = 64)
/// - ignored for the default suite; run with
/// `cargo test --release --test threeband_dimer -- --ignored`.
#[test]
#[ignore = "heavy: three-band OCA real-time dimer (~1 h); run via scripts/heavy_gates.sh"]
fn threeband_dimer_realtime_oca_vs_ed() {
    check_threeband_dimer_realtime_full(Solver::Ppsc, 2, 24, 64, true, false, RtQuench::J, true);
}

/// Solver-selection parity: XCA order 2 on the same gates as
/// `threeband_dimer_realtime_oca_vs_ed`. HEAVY.
#[test]
#[ignore = "heavy: three-band XCA(2) real-time dimer (~1 h); run via scripts/heavy_gates.sh"]
fn threeband_dimer_realtime_xca_oca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Xca, 2, 24, 64, true, false, RtQuench::J);
}

/// Solver-selection parity: XCA order 3 in real time through the chain
/// evaluator on the three-band density dimer, against the exact unitary
/// evolution, next to the order 2 on the same grid. The grid is the
/// smallest the chain evaluator accepts for this model, `(nt, ntau) =
/// (6, 64)`; the stationarity legs are left out (the orders 1 and 2
/// keep their gates above). Measured: `max |G - G_ed|` 1.455e-5 at the
/// order 3 against 3.529e-4 at the order 2, 24 times better. About
/// 2 h 50 min in release: 11 min for the order 2, then 31 min of
/// equilibrium, 101 min of propagation and 29 min for the four
/// comparisons of the order 3. Ignored by default,
/// `scripts/heavy_gates.list`.
#[test]
#[ignore = "heavy: three-band XCA(3) real-time dimer (about 2 h 50 min in release); run via scripts/heavy_gates.sh"]
fn threeband_dimer_realtime_xca3_vs_ed() {
    let w2 = check_threeband_dimer_realtime_sel(Solver::Xca, 2, 6, 64, false, false, RtQuench::J);
    let w3 = check_threeband_dimer_realtime_sel(Solver::Xca, 3, 6, 64, false, false, RtQuench::J);
    println!("realtime J-quench, orders 2 and 3 [three-band]: worst |G - G_ed| {w2:.3e}, {w3:.3e}");
    // the order 3 beats the order 2 on the same grid
    assert!(
        w3 < w2 / 10.0,
        "order 3 {w3:.3e} does not beat the order 2 {w2:.3e} by a factor of 10"
    );
}

/// Full rotationally-invariant three-band Kanamori (Bz = 0.2) in real
/// time: J quench 0.4 -> 0.55, stationarity + quench vs EdEvolution.
#[test]
fn threeband_kanamori_realtime_nca_vs_ed() {
    check_threeband_dimer_realtime(1, 24, 128, true, true, RtQuench::J);
}

/// Solver-selection parity: XCA order 1 on the same gates as
/// `threeband_kanamori_realtime_nca_vs_ed`.
#[test]
fn threeband_kanamori_realtime_xca_nca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Xca, 1, 24, 128, true, true, RtQuench::J);
}

/// Time-dependent magnetic field: Bz 0.2 -> 0.5 against the exact
/// unitary evolution (covers the field term's real-time slice).
#[test]
fn threeband_kanamori_realtime_bz_quench_nca_vs_ed() {
    check_threeband_dimer_realtime(1, 24, 128, true, true, RtQuench::Bz);
}

/// Solver-selection parity: XCA order 1 on the same gates as
/// `threeband_kanamori_realtime_bz_quench_nca_vs_ed`.
#[test]
fn threeband_kanamori_realtime_bz_quench_xca_nca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Xca, 1, 24, 128, true, true, RtQuench::Bz);
}

/// Time-dependent crystal field: delta 0.8 -> 1.0 against the exact
/// unitary evolution (covers the delta term's real-time slice).
#[test]
fn threeband_kanamori_realtime_delta_quench_nca_vs_ed() {
    check_threeband_dimer_realtime(1, 24, 128, true, true, RtQuench::Delta);
}

/// Solver-selection parity: XCA order 1 on the same gates as
/// `threeband_kanamori_realtime_delta_quench_nca_vs_ed`.
#[test]
fn threeband_kanamori_realtime_delta_quench_xca_nca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Xca, 1, 24, 128, true, true, RtQuench::Delta);
}

/// Full-Kanamori real-time OCA (J quench), plus the V/2
/// hybridization-scaling leg of the quench error (OCA ~ V^4: measured
/// 1.190e-3 at V and 7.224e-5 at V/2, ratio 0.061). HEAVY - ignored
/// for the default suite; run with `-- --ignored`.
#[test]
#[ignore = "heavy: three-band full-Kanamori OCA real-time dimer (~80 min); run via scripts/heavy_gates.sh"]
fn threeband_kanamori_realtime_oca_vs_ed() {
    check_threeband_dimer_realtime_full(Solver::Ppsc, 2, 24, 64, true, true, RtQuench::J, true);
}

/// Tier 2 gate: the field quench Bz 0.2 -> 0.5 at OCA on the
/// full-Kanamori dimer (the OCA twin of
/// `threeband_kanamori_realtime_bz_quench_nca_vs_ed`). The
/// stationarity legs are those of `threeband_kanamori_realtime_oca_vs_ed`
/// (the same equilibrium Hamiltonian), so this gate runs the quench
/// leg only. Measured 1.173e-3 against the budget 5.0e-3.
#[test]
#[ignore = "heavy: three-band full-Kanamori OCA real-time dimer; run via scripts/heavy_gates.sh"]
fn threeband_kanamori_realtime_bz_quench_oca_vs_ed() {
    check_threeband_dimer_realtime(2, 24, 64, false, true, RtQuench::Bz);
}

/// Tier 2 gate: the crystal-field quench 0.8 -> 1.0 at OCA on the
/// full-Kanamori dimer (the OCA twin of
/// `threeband_kanamori_realtime_delta_quench_nca_vs_ed`); the quench
/// leg only. Measured 1.203e-3 against the budget 5.0e-3.
#[test]
#[ignore = "heavy: three-band full-Kanamori OCA real-time dimer; run via scripts/heavy_gates.sh"]
fn threeband_kanamori_realtime_delta_quench_oca_vs_ed() {
    check_threeband_dimer_realtime(2, 24, 64, false, true, RtQuench::Delta);
}

/// Solver-selection parity: XCA order 2 on the same gates as
/// `threeband_kanamori_realtime_oca_vs_ed`. HEAVY.
#[test]
#[ignore = "heavy: three-band full-Kanamori XCA(2) real-time dimer (~80 min); run via scripts/heavy_gates.sh"]
fn threeband_kanamori_realtime_xca_oca_vs_ed() {
    check_threeband_dimer_realtime_sel(Solver::Xca, 2, 24, 64, true, true, RtQuench::J);
}
