// Project : nQIST
// File    : tests/xca_dimer/main.rs
// Purpose : XCA physics benchmark: spinless fermion dimer (single
//           impurity level coupled to one bath site) against exact
//           diagonalization, order by order
//
// Mirrors the benchmark of Kaye/Huang/Strand/Golez, SciPost Phys.
// 19, 121 (2025), Sec. V.1. `get_pp_ints` gives the same Delta to
// both spins; with U = 0 the spin sectors decouple, so the spin-up
// Green's function is that of a spinless two-level impurity (level
// EPS_D hybridizing with the bath level EPS_B), which `dimer_exact`
// diagonalizes. The bold expansion must converge order by order
// toward the exact result.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::linalg::eigh;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};
use nqist::dmft::{get_gf_verts, get_pp_ints, set_bwd_from_fwd_mat};
use nqist::hamilton::LocalHamiltonian::SingleBand;
use nqist::hilbert::{SectorClass, build};
use nqist::solver::{ImpuritySolver, Solver};

const BETA: f64 = 8.0;
const NTAU: usize = 128;
const NT: usize = 6;
const EPS_D: f64 = -1.0;
const EPS_B: f64 = 0.5;
const V_HOP: f64 = 0.4;

/// Fermionic kernel `K(tau, w) = -exp(-w tau)/(1+exp(-beta w))`.
fn k_tau(tau: f64, w: f64) -> f64 {
    -(-w * tau).exp() / (1.0 + (-BETA * w).exp())
}

/// Exact dimer Green's function `G(tau) = -<T c_d(tau) c_d^dag(0)>`
/// from the diagonalization of the four-state spin-up sector
/// `{|0>, |up>, |b>, |up b>}`.
fn dimer_exact(tau: f64) -> f64 {
    // basis: |0>, |d>=c_d^dag|0>, |b>=c_b^dag|0>, |db>
    // H = eps_d n_d + eps_b n_b + V (c_d^dag c_b + c_b^dag c_d)
    let mut h = DenseMat::zeros(4);
    let e = [0.0, EPS_D, EPS_B, EPS_D + EPS_B];
    for (i, &ei) in e.iter().enumerate() {
        h.set(i, i, Complex::new(ei, 0.0));
    }
    // the one-body hopping couples |d> <-> |b> only (states 1, 2):
    // |0> and |db> differ by two particles and stay decoupled
    h.set(1, 2, Complex::new(V_HOP, 0.0));
    h.set(2, 1, Complex::new(V_HOP, 0.0));
    let (w, v) = eigh(&h);

    // <i|c_d|j>: c_d annihilates the d-particle
    // c_d |d> = |0>, c_d |db> = -|b> (Jordan-Wigner in this basis)
    let mut cmat = DenseMat::zeros(4);
    cmat.set(0, 1, Complex::ONE);
    cmat.set(2, 3, -Complex::ONE);
    let vc = v.adjoint().mat_mul(&cmat).mat_mul(&v);

    let mut z = 0.0;
    for &ei in &w {
        z += (-BETA * ei).exp();
    }
    let mut acc = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            let m = vc.get(i, j);
            let boltz = (-BETA * w[i]).exp();
            let amp = (m * m.conj()).re;
            acc += boltz * amp * (-tau * (w[j] - w[i])).exp();
        }
    }
    -acc / z
}

/// Run the impurity solve to pseudo-particle self-consistency at the
/// given expansion order and return the Matsubara samples of the
/// local spin-up Green's function.
#[allow(clippy::needless_range_loop)]
fn solve_dimer_sel(kind: Solver, order: usize, pp_iters: usize) -> Vec<f64> {
    let hs = build(1, SectorClass::SpinResolved);
    let ham = SingleBand {
        mu: 0.0,
        u: vec![0.0; NT + 2],
        eps_up: vec![EPS_D; NT + 2],
        eps_do: vec![0.0; NT + 2],
    };
    let mut solver =
        ImpuritySolver::with_solver(NT, NTAU, BETA, 0.02, 5, kind, order, hs, ham);
    solver.solve_atomic();

    let contour = Contour::new(NT as i64, NTAU as i64, 1, 1, 0.12, BETA);
    let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut delta_cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let dtau = BETA / NTAU as f64;
    for i in 0..=NTAU {
        let t = dtau * i as f64;
        let val = V_HOP * V_HOP * k_tau(t, EPS_B);
        delta.mat.block_mut(i)[0] = Complex::new(val, 0.0);
    }
    set_bwd_from_fwd_mat(&mut delta_cc, &delta);

    let verts = get_gf_verts(&solver);
    let mut last: Vec<f64> = Vec::new();
    let t0 = std::time::Instant::now();
    for it in 0..pp_iters {
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver.pp_step(-1, &pp_ints);
        let g = solver.get_spgf_mat(&verts, &pp_ints);
        let cur: Vec<f64> = g[0].iter().map(|z| z.re).collect();
        // per-iteration progress (visible with --nocapture)
        eprintln!(
            "dimer-o{order} pp iter {it:3} (t {:>7.1?}): G(0) = {:.6}",
            t0.elapsed(),
            cur.first().copied().unwrap_or(0.0)
        );
        if !last.is_empty() {
            let mut diff = 0.0f64;
            for (a, b) in last.iter().zip(&cur) {
                diff = diff.max((a - b).abs());
            }
            if diff < 1.0e-10 {
                eprintln!("dimer-o{order} converged after {it} iterations");
                last = cur;
                break;
            }
        }
        last = cur;
    }
    last
}

/// Backward-compatible convenience wrapper: order <= 2 -> PPSC
/// (NCA/OCA), order >= 3 -> XCA.
fn solve_dimer(order: usize, pp_iters: usize) -> Vec<f64> {
    let kind = if order <= 2 {
        Solver::Ppsc
    } else {
        Solver::Xca
    };
    solve_dimer_sel(kind, order, pp_iters)
}

/// Solver-selection parity: the PPSC-like native route and the XCA
/// backbone must agree at order 1 (NCA) and order 2 (OCA) on the same
/// dimer fixture. Order 1 is fit-exact; order 2 keeps the XCA Gregory
/// warmup residual (documented at the m=2 anchors).
#[test]
#[allow(clippy::needless_range_loop)]
fn ppsc_vs_xca_selection_matches() {
    for &order in &[1usize, 2] {
        let g_p = solve_dimer_sel(Solver::Ppsc, order, 200);
        let g_x = solve_dimer_sel(Solver::Xca, order, 200);
        let dtau = BETA / NTAU as f64;
        let mut pair = 0.0f64;
        let mut ep = 0.0f64;
        let mut ex = 0.0f64;
        for i in 1..=NTAU {
            let tau = dtau * i as f64;
            let exact = dimer_exact(tau);
            pair = pair.max((g_p[i] - g_x[i]).abs());
            ep = ep.max((g_p[i] - exact).abs());
            ex = ex.max((g_x[i] - exact).abs());
        }
        println!(
            "order {order}: |Ppsc-Xca| {pair:.3e}, |Ppsc-exact| {ep:.3e}, |Xca-exact| {ex:.3e}"
        );
        let budget = if order == 1 { 1.0e-6 } else { 1.0e-2 };
        assert!(pair < budget, "order {order}: Ppsc vs XCA {pair:.3e}");
    }
}

fn main() {
    // silence dead-code warnings for the helper binaries pattern
    println!("run via cargo test --test xca_dimer");
}

#[test]
#[allow(clippy::needless_range_loop)]
fn xca_dimer_converges_to_exact_order_by_order() {
    // order-by-order convergence toward the exact dimer solution
    let mut errors = Vec::new();
    for order in 1..=4usize {
        let g = solve_dimer(order, 200);
        let dtau = BETA / NTAU as f64;
        let mut err = 0.0f64;
        for i in 1..NTAU {
            let exact = dimer_exact(dtau * i as f64);
            err = err.max((g[i] - exact).abs());
        }
        println!("order {order}: max |G_xca - G_exact| = {err:.6e}");
        for i in [1usize, 16, 32, 64, 96, NTAU - 1] {
            println!(
                "  tau {:.3}: xca {:.6} exact {:.6}",
                dtau * i as f64,
                g[i],
                dimer_exact(dtau * i as f64)
            );
        }
        errors.push(err);
    }
    // the bold expansion converges order by order toward the exact
    // solution (measured maxima: 5.83e-2, 4.39e-3, 4.74e-4, 1.29e-4)
    let budgets = [6.5e-2, 5.0e-3, 5.5e-4, 1.5e-4];
    for order in 1..errors.len() {
        assert!(
            errors[order] < errors[order - 1],
            "the error does not fall at order {}: {errors:?}",
            order + 1
        );
    }
    for (order, (&err, &budget)) in errors.iter().zip(&budgets).enumerate() {
        assert!(
            err < budget,
            "order {}: max |G_xca - G_exact| = {err:.3e} exceeds {budget:.1e}",
            order + 1
        );
    }
}
