// Project : nQIST
// File    : tests/singleband_dimer/main.rs
// Purpose : single-band Hubbard benchmark with U != 0 against exact
//           diagonalization. The impurity is coupled to two bath
//           levels (one per spin, different eps/v), so both spin
//           channels are non-trivial. Equilibrium Green's functions
//           are compared with `EdReference`, real-time propagators
//           (stationarity + U quench) with `EdEvolution`. Mirrors
//           `tests/threeband_dimer` (same bath / Dyson machinery).
//
//           This closes the last missing NCA/OCA validation cell: the
//           single-band interacting case had PPSC references only.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign};
use nqist::dmft::set_bwd_from_fwd_mat;
use nqist::ed::{BathCoupling, EdEvolution, EdReference, hamiltonian_at};
use nqist::hamilton::LocalHamiltonian;
use nqist::hamilton::LocalHamiltonian::SingleBand;
use nqist::hilbert::{HilbertSpace, SectorClass, build};
use nqist::nca::{GfVertex, Hybridization};
use nqist::observable;
use nqist::solver::{ImpuritySolver, Solver};

const BETA: f64 = 5.0;
const NTAU: usize = 96;
const NT: usize = 6;
const U_HUB: f64 = 2.0;
const EPS_UP: f64 = 0.15;
const EPS_DO: f64 = -0.10;
const EPS_B: [f64; 2] = [0.5, -0.3];
const V: [f64; 2] = [0.40, 0.35];

/// Constant single-band Hamiltonian series of length `len`.
fn mk_ham(u: f64, len: usize) -> LocalHamiltonian {
    SingleBand {
        mu: 0.0,
        u: vec![u; len],
        eps_up: vec![EPS_UP; len],
        eps_do: vec![EPS_DO; len],
    }
}

/// Two bath levels, one per spin (mode 0 = up, mode 1 = down),
/// couplings scaled by `vscale`.
fn bath(vscale: f64) -> [BathCoupling; 2] {
    [
        BathCoupling {
            imp_mode: 0,
            eps: EPS_B[0],
            v: V[0] * vscale,
        },
        BathCoupling {
            imp_mode: 1,
            eps: EPS_B[1],
            v: V[1] * vscale,
        },
    ]
}

fn k_tau(tau: f64, w: f64) -> f64 {
    -(-w * tau).exp() / (1.0 + (-BETA * w).exp())
}

/// Spin-resolved Green's-function vertices (mode 0 = up, 1 = down).
fn verts(hs: &HilbertSpace) -> [GfVertex; 2] {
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

/// Solve the single-band impurity at expansion order `order` on the
/// Matsubara axis; returns `(G_up[m], G_dn[m])`, `m = 0..=ntau`.
fn solve_singleband(
    ham: &LocalHamiltonian,
    solver_kind: Solver,
    order: usize,
    pp_iters: usize,
    vscale: f64,
    ntau: usize,
) -> (Vec<f64>, Vec<f64>) {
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

    let contour = Contour::new(NT as i64, ntau as i64, 1, 1, 0.1, BETA);
    let dtau = BETA / ntau as f64;
    let mut fwd = Vec::new();
    let mut cc = Vec::new();
    for spin in 0..2 {
        let mut d = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for m in 0..=ntau {
            let t = dtau * m as f64;
            d.mat.block_mut(m)[0] =
                Complex::new((V[spin] * vscale).powi(2) * k_tau(t, EPS_B[spin]), 0.0);
        }
        let mut c = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        set_bwd_from_fwd_mat(&mut c, &d);
        fwd.push(d);
        cc.push(c);
    }

    let vts = verts(&hs);
    let mut ints = Vec::new();
    for spin in 0..2 {
        ints.push(Hybridization {
            delta: &fwd[spin],
            op_cre_fl: hs.flavor(0, spin, true),
            op_ann_fl: hs.flavor(0, spin, false),
            fermion: true,
            backward: false,
        });
        ints.push(Hybridization {
            delta: &cc[spin],
            op_cre_fl: hs.flavor(0, spin, false),
            op_ann_fl: hs.flavor(0, spin, true),
            fermion: true,
            backward: true,
        });
    }

    let mut last = (vec![0.0; ntau + 1], vec![0.0; ntau + 1]);
    for it in 0..pp_iters {
        solver.pp_step(-1, &ints);
        let g = solver.get_spgf_mat(&vts, &ints);
        let up: Vec<f64> = g[0].iter().map(|z| z.re).collect();
        let dn: Vec<f64> = g[1].iter().map(|z| z.re).collect();
        if it > 0 {
            let diff = up
                .iter()
                .chain(dn.iter())
                .zip(last.0.iter().chain(last.1.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            if diff < 1e-10 {
                return (up, dn);
            }
        }
        last = (up, dn);
    }
    last
}

/// Max |G_solver - G_ed| over both spins and the interior Matsubara
/// points (the endpoints carry the equal-time convention).
fn dimer_errors(
    ham: &LocalHamiltonian,
    solver_kind: Solver,
    order: usize,
    vscale: f64,
) -> [f64; 2] {
    let hs = build(1, SectorClass::SpinResolved);
    let ed = EdReference::build(ham, &hs, &bath(vscale), &[], BETA);
    let (up, dn) = solve_singleband(ham, solver_kind, order, 200, vscale, NTAU);
    let dtau = BETA / NTAU as f64;
    let mut err = [0.0f64; 2];
    for m in 1..NTAU {
        let tau = dtau * m as f64;
        err[0] = err[0].max((up[m] - ed.greens_tau(0, tau)).abs());
        err[1] = err[1].max((dn[m] - ed.greens_tau(1, tau)).abs());
    }
    err
}

/// Atomic-limit cross-check: with zero hybridization the solver G(tau)
/// is the exact atomic propagator up to the Matsubara quadrature
/// error; this pins the quadrature level used by the stationarity
/// gates below.
#[test]
fn singleband_atomic_limit_crosscheck() {
    check_singleband_atomic_limit(Solver::Ppsc, 1);
}

/// `singleband_atomic_limit_crosscheck` for a solver selection and
/// order: the same assertion for the PPSC-like kernels and the XCA
/// twins.
fn check_singleband_atomic_limit(sel: Solver, order: usize) {
    let ham = mk_ham(U_HUB, NT + 2);
    let hs = build(1, SectorClass::SpinResolved);
    let ed = EdReference::build(&ham, &hs, &[], &[], BETA);
    for ntau in [NTAU, 64] {
        let (up, dn) = solve_singleband(&ham, sel, order, 200, 0.0, ntau);
        let mut w = 0.0f64;
        for m in 1..ntau {
            let tau = BETA * m as f64 / ntau as f64;
            w = w
                .max((up[m] - ed.greens_tau(0, tau)).abs())
                .max((dn[m] - ed.greens_tau(1, tau)).abs());
        }
        println!("atomic crosscheck {sel:?} order {order} ntau {ntau}: max |G-Ged| {w:.3e}");
        assert!(w < 1e-6, "atomic quadrature error too large: {w:.3e}");
    }
}

/// Solver-selection parity: XCA order 1 and order 2 on the atomic-limit
/// cross-check, same assertion as `singleband_atomic_limit_crosscheck`.
#[test]
fn singleband_atomic_limit_crosscheck_xca() {
    for order in [1usize, 2] {
        check_singleband_atomic_limit(Solver::Xca, order);
    }
}

/// Equilibrium gate: single-band NCA against the ED module's exact
/// reference (both spins hybridized, U != 0).
#[test]
fn singleband_dimer_nca_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let err = dimer_errors(&ham, Solver::Ppsc, 1, 1.0);
    println!(
        "single-band order 1: max |G-Ged| up {:+.6e} dn {:+.6e}",
        err[0], err[1]
    );
    assert!(err.iter().all(|e| *e < 4.5e-2), "NCA: {err:?}");
}

/// Equilibrium gate: single-band OCA against the same reference.
#[test]
fn singleband_dimer_oca_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    let err = dimer_errors(&ham, Solver::Ppsc, 2, 1.0);
    println!(
        "single-band order 2: max |G-Ged| up {:+.6e} dn {:+.6e}",
        err[0], err[1]
    );
    // Measured 4.09e-3 / 3.44e-3 (2.88e-4 / 2.42e-4 at V/2, i.e.
    // the error scales as V^4), one order below the NCA error above.
    assert!(err.iter().all(|e| *e < 1.0e-2), "OCA: {err:?}");
}

/// Real-time single-band bench: converged Matsubara state, then
/// (i) no-quench stationarity (TTI) and (ii) a U quench
/// 2.0 -> 2.4 against the exact unitary evolution.
fn check_singleband_dimer_realtime(
    solver_kind: Solver,
    order: usize,
    nt_rt: usize,
    ntau: usize,
    with_stationarity: bool,
    with_scaling: bool,
) {
    use std::time::Instant;

    let h_rt = 0.025;
    let kt = 5usize;
    let hs = build(1, SectorClass::SpinResolved);
    let ham_eq = mk_ham(U_HUB, nt_rt + 2);
    let mut u_q = vec![U_HUB; nt_rt + 2];
    for k in 1..u_q.len() {
        u_q[k] = U_HUB + 0.4;
    }
    let ham_q = SingleBand {
        mu: 0.0,
        u: u_q,
        eps_up: vec![EPS_UP; nt_rt + 2],
        eps_do: vec![EPS_DO; nt_rt + 2],
    };

    // static analytic single-level bath on the full contour (same
    // construction as the three-band / two-band dimer benches)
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
    let vts = verts(&hs);

    let run = |case: &str, ham: &LocalHamiltonian, vscale: f64| -> ImpuritySolver {
        let started = Instant::now();
        eprintln!("[singleband m={order} {case}] starting equilibrium, nt={nt_rt}, ntau={ntau}");
        let mut solver = ImpuritySolver::with_solver(
            nt_rt,
            ntau,
            BETA,
            h_rt,
            kt,
            solver_kind,
            order,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let zero = || ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let pairs: Vec<(ContourGreen, ContourGreen)> = (0..2)
            .map(|spin| {
                if vscale == 0.0 {
                    (zero(), zero())
                } else {
                    mk_pair(&lvl[spin], V[spin] * vscale)
                }
            })
            .collect();
        let mut pp_ints = Vec::new();
        for spin in 0..2 {
            pp_ints.push(Hybridization {
                delta: &pairs[spin].0,
                op_cre_fl: hs.flavor(0, spin, true),
                op_ann_fl: hs.flavor(0, spin, false),
                fermion: true,
                backward: false,
            });
            pp_ints.push(Hybridization {
                delta: &pairs[spin].1,
                op_cre_fl: hs.flavor(0, spin, false),
                op_ann_fl: hs.flavor(0, spin, true),
                fermion: true,
                backward: true,
            });
        }
        let mut last: Vec<f64> = Vec::new();
        for iter in 1..=200 {
            solver.pp_step(-1, &pp_ints);
            let g = solver.get_spgf_mat(&vts, &pp_ints);
            let cur: Vec<f64> = g.iter().flatten().map(|z| z.re).collect();
            let converged =
                !last.is_empty() && last.iter().zip(&cur).all(|(a, b)| (a - b).abs() < 1.0e-10);
            if iter == 1 || iter % 10 == 0 || converged {
                eprintln!(
                    "[singleband m={order} {case}] equilibrium iteration {iter}/200 finished, converged={converged}, elapsed={:.2?}",
                    started.elapsed()
                );
            }
            if converged {
                break;
            }
            last = cur;
        }
        eprintln!(
            "[singleband m={order} {case}] starting real-time propagation after {:.2?}",
            started.elapsed()
        );
        solver.set_t0();
        let ints: &[Hybridization] = if vscale == 0.0 { &[] } else { &pp_ints[..] };
        for tstp in 0..=(kt as i64) {
            solver.pp_step(tstp, ints);
            eprintln!(
                "[singleband m={order} {case}] real-time step {tstp}/{nt_rt} done, elapsed={:.2?}",
                started.elapsed()
            );
        }
        for tstp in (kt + 1) as i64..=(nt_rt as i64) {
            solver.extrapolate_timestep(tstp - 1);
            solver.pp_step(tstp, ints);
            eprintln!(
                "[singleband m={order} {case}] real-time step {tstp}/{nt_rt} done, elapsed={:.2?}",
                started.elapsed()
            );
        }
        eprintln!(
            "[singleband m={order} {case}] done in {:.2?}",
            started.elapsed()
        );
        solver
    };

    // -- leg 1: no-quench stationarity (TTI)
    if with_stationarity {
        let mut solver = run("atomic", &ham_eq, 0.0);
        solver.update_density_matrix(0);
        let obs0 = observable::update_exp_vals(&solver, 0);
        let mut drift = 0.0f64;
        for tstp in 1..=nt_rt as i64 {
            solver.update_density_matrix(tstp);
            let obs = observable::update_exp_vals(&solver, tstp);
            drift = drift
                .max((obs.n_up - obs0.n_up).abs())
                .max((obs.n_dn - obs0.n_dn).abs())
                .max((obs.docc - obs0.docc).abs())
                .max((obs.e_int - obs0.e_int).abs());
        }
        println!("realtime TTI drift [single-band, v=0]: {drift:.3e}");
        assert!(drift < 1e-8, "atomic leg must be stationary: {drift:.3e}");

        let mut solver = run("steady", &ham_eq, 1.0);
        solver.update_density_matrix(0);
        let obs0 = observable::update_exp_vals(&solver, 0);
        let mut drift = 0.0f64;
        for tstp in 1..=nt_rt as i64 {
            solver.update_density_matrix(tstp);
            let obs = observable::update_exp_vals(&solver, tstp);
            drift = drift
                .max((obs.n_up - obs0.n_up).abs())
                .max((obs.n_dn - obs0.n_dn).abs())
                .max((obs.e_int - obs0.e_int).abs());
        }
        println!("realtime TTI drift [single-band] (n_up, n_dn, e_int): {drift:.3e}");
        if order == 4 {
            // Measured 3.075e-8 (the order 3: 3.074e-8).
            assert!(
                drift < 1e-6,
                "order 4 must keep a stationary state: {drift:.3e}"
            );
        }
        // The self-energy rows at a fixed lag must not depend on the
        // step either while the state is stationary: the largest change
        // since the first regular step, per lag (ret, 0..=6) and for the
        // equal-time lesser entry, over the sectors (printed: a
        // diagnostic of the real-time kernels).
        {
            const LAGS: i64 = 6;
            let first = kt as i64 + 1;
            let mut per = vec![0.0f64; LAGS as usize + 2];
            let (mut scale, mut worst) = (0.0f64, 0.0f64);
            for sig in &solver.pp_sigma {
                for (d, slot) in per.iter_mut().enumerate() {
                    let less = d == LAGS as usize + 1;
                    let at = |n: i64| {
                        if less {
                            sig.less.raw_block_at(n, n)[0]
                        } else {
                            sig.ret.raw_block_at(n, n - d as i64)[0]
                        }
                    };
                    for n in first + 1..=nt_rt as i64 {
                        let (a, b) = (at(n), at(first));
                        *slot = slot.max((a - b).abs());
                        scale = scale.max(b.abs());
                    }
                }
            }
            for x in &per {
                worst = worst.max(*x);
            }
            let shown: Vec<String> = per.iter().map(|x| format!("{x:.2e}")).collect();
            println!(
                "realtime TTI self-energy rows at a fixed lag [single-band]: moved {worst:.3e} of {scale:.3e}; ret lags 0..=6 then the equal-time lesser entry: {}",
                shown.join(" ")
            );
        }
        // OCA runs at ntau = 64 (the Matsubara quadrature level of the
        // atomic cross-check), NCA at ntau = 96; the atomic leg and
        // the ED quench gate stay tight.
        let steady_gate = if order >= 2 { 5e-6 } else { 1e-6 };
        assert!(
            drift < steady_gate,
            "TTI stationarity broken: {drift:.3e} (gate {steady_gate:.0e})"
        );
    }

    // -- leg 2: U quench vs the exact unitary evolution, at the
    // hybridization scale `vscale` of the bath couplings (1.0: the
    // gate; 0.5: the OCA scaling leg)
    let quench_error = |vscale: f64, case: &str| -> f64 {
        let ed_start = Instant::now();
        eprintln!("[singleband m={order}] building 16-state ED quench reference");
        let h0 = hamiltonian_at(&ham_q, &hs, &bath(vscale), &[], -1);
        let h1 = hamiltonian_at(&ham_q, &hs, &bath(vscale), &[], 0);
        let ev = EdEvolution::build_quench(&h0, &h1, nt_rt, h_rt, BETA, &[0, 1]);
        eprintln!(
            "[singleband m={order}] ED reference ready in {:.2?}",
            ed_start.elapsed()
        );
        // hybridization list of the quench leg: the OCA vertex diagrams
        // of the real-time G are built from the channels (an empty list
        // silently evaluates the bare NCA closure)
        let q_pairs: Vec<(ContourGreen, ContourGreen)> = (0..2)
            .map(|spin| mk_pair(&lvl[spin], V[spin] * vscale))
            .collect();
        let mut q_ints = Vec::new();
        for spin in 0..2 {
            q_ints.push(Hybridization {
                delta: &q_pairs[spin].0,
                op_cre_fl: hs.flavor(0, spin, true),
                op_ann_fl: hs.flavor(0, spin, false),
                fermion: true,
                backward: false,
            });
            q_ints.push(Hybridization {
                delta: &q_pairs[spin].1,
                op_cre_fl: hs.flavor(0, spin, false),
                op_ann_fl: hs.flavor(0, spin, true),
                fermion: true,
                backward: true,
            });
        }
        let solver = run(case, &ham_q, vscale);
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
        for mode in [0usize, 1] {
            for (n, j) in points.clone() {
                let gf = solver.get_spgf(&vts, n as i64, &q_ints);
                eprintln!(
                    "[singleband m={order}] quench comparison point ({n},{j}) mode {mode}: G evaluated, elapsed={:.2?}",
                    ed_start.elapsed()
                );
                let g_ret = gf[mode].ret.raw_block_at(n as i64, j as i64)[0];
                let g_les = gf[mode].less.raw_block_at(j as i64, n as i64)[0];
                for (tag, a, b) in [
                    ("ret", g_ret, ev.greens_ret(mode, n, j)),
                    ("les", g_les, ev.greens_les(mode, j, n)),
                ] {
                    if (a - b).abs() > w {
                        println!(
                            "quench [singleband m={order}] worst so far: mode {mode} {tag} ({n},{j}): {:.3e}",
                            (a - b).abs()
                        );
                    }
                    w = w.max((a - b).abs());
                }
            }
        }
        w
    };
    let w = quench_error(1.0, "U quench");
    println!("realtime U-quench order {order} [single-band]: worst |G - G_ed| {w:.3e}");
    // Measured: order 1 (NCA) 6.997e-2, order 2 (OCA with its
    // one-line vertex diagrams of G) 4.767e-3 (3.599e-2 while the
    // gate passed an empty hybridization list), the orders 3 and 4 of
    // `Solver::Xca` through the chain evaluator 7.860e-4 and 5.745e-5.
    let budget = match order {
        1 => 8.0e-2,
        4 => 1.0e-3,
        _ => 1.0e-2,
    };
    assert!(
        w < budget,
        "quench error {w:.3e} exceeds the single-band budget"
    );

    // -- leg 3: hybridization scaling of the OCA quench error. OCA is
    // fourth order in the hybridization, so halving the couplings must
    // shrink the error by about 16 (NCA would only shrink by 4); the
    // gate allows a factor 8.
    if with_scaling {
        let w_half = quench_error(0.5, "U quench, V/2");
        println!(
            "realtime OCA hybridization scaling [single-band]: V {w:.3e}, V/2 {w_half:.3e}, ratio {:.3e}",
            w_half / w
        );
        assert!(
            w_half < w / 8.0,
            "OCA quench error must scale as V^4 (ratio ~1/16): V {w:.3e}, V/2 {w_half:.3e}"
        );
    }
}

/// Tier 2 gate: single-band real-time NCA (stationarity + U quench).
#[test]
fn singleband_dimer_realtime_nca_vs_ed() {
    check_singleband_dimer_realtime(Solver::Ppsc, 1, 40, NTAU, true, false);
}

/// Tier 2 gate: single-band real-time OCA (stationarity + U quench,
/// plus the V/2 hybridization-scaling leg of the quench error).
#[test]
fn singleband_dimer_realtime_oca_vs_ed() {
    check_singleband_dimer_realtime(Solver::Ppsc, 2, 24, 64, true, true);
}

/// Solver-selection parity: the XCA backbone equilibrium order 1/2
/// against the same single-band ED, same budgets.
#[test]
fn singleband_dimer_xca_nca_oca_vs_ed() {
    let ham = mk_ham(U_HUB, NT + 2);
    for (order, budget) in [(1usize, 4.5e-2), (2, 1.0e-2)] {
        let err = dimer_errors(&ham, Solver::Xca, order, 1.0);
        println!(
            "single-band XCA order {order}: max |G-Ged| up {:+.6e} dn {:+.6e}",
            err[0], err[1]
        );
        assert!(err.iter().all(|e| *e < budget), "XCA({order}): {err:?}");
    }
}

/// Solver-selection parity: XCA order 1 through the real-time XCA
/// route (`xca_rt::eval1`, tolerance-driven hybridization fit), the
/// same stationarity + U-quench gates as the native NCA gate.
#[test]
fn singleband_dimer_realtime_xca_nca_vs_ed() {
    check_singleband_dimer_realtime(Solver::Xca, 1, 40, NTAU, true, false);
}

/// Solver-selection parity: XCA order 2 through the real-time XCA
/// route (`xca_rt::eval1` + `eval2`), the same gates as the native OCA
/// gate.
#[test]
fn singleband_dimer_realtime_xca_oca_vs_ed() {
    check_singleband_dimer_realtime(Solver::Xca, 2, 24, 64, true, false);
}

/// Solver-selection parity: XCA order 3 through the real-time XCA
/// route (`xca_rt::chain`: the self-energy skeletons and the Green's
/// function loops of the order), the same stationarity + U-quench gates
/// as the native OCA gate.
#[test]
#[ignore = "release: order 3 goes through the chain evaluator at every real-time step"]
fn singleband_dimer_realtime_xca3_vs_ed() {
    check_singleband_dimer_realtime(Solver::Xca, 3, 24, 64, true, false);
}

/// Solver-selection parity: XCA order 4 through the real-time XCA
/// route (`xca_rt::chain`: 320 self-energy skeletons), the same
/// stationarity + U-quench gates as the order-3 gate. Measured on the
/// grid of the order-3 gate (24 real-time and 64 imaginary-time
/// points): the atomic-limit drift 1.8e-12, the stationarity drift
/// 3.1e-8 (the order 3: 3.1e-8), the U quench 5.7e-5 (the order 3:
/// 7.9e-4). About 17 minutes in release on six worker threads: 14 of
/// them in the two Matsubara Green's functions of the atomic-limit
/// leg (the engine falls back to its full DLR basis of 24 poles for an
/// empty hybridization), the real-time propagation about one second
/// per step.
#[test]
#[ignore = "release: order 4 goes through the chain evaluator at every real-time step, 17 min"]
fn singleband_dimer_realtime_xca4_vs_ed() {
    check_singleband_dimer_realtime(Solver::Xca, 4, 24, 64, true, false);
}

/// Real-time two-time correlators of `Solver::Xca` on the single-band
/// dimer (the bath, the grids and the U quench `2.0 -> 2.4` of
/// `check_singleband_dimer_realtime`) against the exact evolution
/// (`EdEvolution::build_quench_tracking`): the even pairs `n`, `S_z`,
/// `S_+ S_-` and `S_- S_+`, and the odd pair `c_up c_up^dag` (the
/// Green's function of the mode), read as
/// `ImpuritySolver::get_correlator_tstp` defines the components.
/// Returned, each the worst absolute deviation over the pairs:
///
/// 0. the Matsubara axis at the step 0 of the stationary state against
///    the equilibrium engine of the same solver;
/// 1. the same against the exact Lehmann correlator;
/// 2. and 3. the greater and the lesser component at the last step of
///    the stationary state (`j = 0, n/2, n-1, n`) against the exact
///    evolution without a quench;
/// 4. the equal-time entries at the steps `n/2` and `n` against those
///    of the step 0 (the state is stationary);
/// 5. the odd pair against the Green's function of the mode
///    ([`ImpuritySolver::get_spgf`]: ret, les and lmix at the last
///    step);
/// 6. the U quench: the equal-time entries at the steps `n/2` and `n`
///    against the exact evolution;
/// 7. and 8. the U quench: the greater and the lesser component at the
///    last step (`j = 0, n/2, n-1`) against the exact evolution;
/// 9. the U quench: the Matsubara axis at the step 0 (the state before
///    the quench) against the exact Lehmann correlator;
/// 10. and 11. the equal-time entries of `n` and of `S_z` at the last
///    step of the stationary state against the observables of the
///    solver (`<n^2> = n + 2 d`, `4 <S_z^2> = n - 2 d`): identities of
///    the state of the solver at every order (no internal line fits in
///    an arc of the length zero).
fn check_singleband_correlators_realtime(order: usize, nt_rt: usize, ntau: usize) -> [f64; 12] {
    use kadanoffbaym::types::GreenTimeStep;
    use nqist::xca_bridge::Operator;

    let (h_rt, kt) = (0.025, 5usize);
    let hs = build(1, SectorClass::SpinResolved);
    let ham_eq = mk_ham(U_HUB, nt_rt + 2);
    let mut u_q = vec![U_HUB; nt_rt + 2];
    for k in 1..u_q.len() {
        u_q[k] = U_HUB + 0.4;
    }
    let ham_q = SingleBand {
        mu: 0.0,
        u: u_q,
        eps_up: vec![EPS_UP; nt_rt + 2],
        eps_do: vec![EPS_DO; nt_rt + 2],
    };
    let contour = Contour::new(nt_rt as i64, ntau as i64, 1, 1, h_rt * nt_rt as f64, BETA);
    // the static analytic single-level bath of
    // `check_singleband_dimer_realtime`, on the full contour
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
    let pairs: Vec<(ContourGreen, ContourGreen)> = (0..2)
        .map(|spin| {
            let fwd = scale_green(&lvl[spin], V[spin] * V[spin]);
            let mut cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            set_bwd_from_fwd_mat(&mut cc, &fwd);
            for t in 0..=(nt_rt as i64) {
                nqist::dmft::set_bwd_from_fwd_tstp(t, &mut cc, &fwd);
            }
            (fwd, cc)
        })
        .collect();
    let mut pp_ints = Vec::new();
    for spin in 0..2 {
        pp_ints.push(Hybridization {
            delta: &pairs[spin].0,
            op_cre_fl: hs.flavor(0, spin, true),
            op_ann_fl: hs.flavor(0, spin, false),
            fermion: true,
            backward: false,
        });
        pp_ints.push(Hybridization {
            delta: &pairs[spin].1,
            op_cre_fl: hs.flavor(0, spin, false),
            op_ann_fl: hs.flavor(0, spin, true),
            fermion: true,
            backward: true,
        });
    }
    let vts = verts(&hs);
    // the solver of the order, converged on the Matsubara axis and
    // propagated to the last step
    let run = |ham: &LocalHamiltonian| -> ImpuritySolver {
        let mut solver = ImpuritySolver::with_solver(
            nt_rt,
            ntau,
            BETA,
            h_rt,
            kt,
            Solver::Xca,
            order,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let mut last: Vec<f64> = Vec::new();
        for _iter in 1..=200 {
            solver.pp_step(-1, &pp_ints);
            let g = solver.get_spgf_mat(&vts, &pp_ints);
            let cur: Vec<f64> = g.iter().flatten().map(|z| z.re).collect();
            let converged =
                !last.is_empty() && last.iter().zip(&cur).all(|(a, b)| (a - b).abs() < 1.0e-10);
            if converged {
                break;
            }
            last = cur;
        }
        solver.set_t0();
        for tstp in 0..=(kt as i64) {
            solver.pp_step(tstp, &pp_ints);
        }
        for tstp in (kt + 1) as i64..=(nt_rt as i64) {
            solver.extrapolate_timestep(tstp - 1);
            solver.pp_step(tstp, &pp_ints);
        }
        solver
    };

    let i = Complex::new(0.0, 1.0);
    let n_up = vec![(0usize, true), (0, false)];
    let n_dn = vec![(1usize, true), (1, false)];
    // the operator strings, the same for the exact evolution: `n`,
    // `S_z`, `S_+`, `S_-`, `c_up`, `c_up^dag`
    let strings: [Vec<(Complex, Vec<(usize, bool)>)>; 6] = [
        vec![(Complex::ONE, n_up.clone()), (Complex::ONE, n_dn.clone())],
        vec![
            (Complex::new(0.5, 0.0), n_up.clone()),
            (Complex::new(-0.5, 0.0), n_dn.clone()),
        ],
        vec![(Complex::ONE, vec![(0, true), (1, false)])],
        vec![(Complex::ONE, vec![(1, true), (0, false)])],
        vec![(Complex::ONE, vec![(0, false)])],
        vec![(Complex::ONE, vec![(0, true)])],
    ];
    let ops: Vec<Operator> = strings
        .iter()
        .map(|t| Operator::from_terms(&hs, t).unwrap())
        .collect();
    // the pairs (A, B): the operators at `tau` and at the time 0
    let pair_list = [(0usize, 0usize), (1, 1), (2, 3), (3, 2), (4, 5)];
    let (ops_tau, ops_0): (Vec<&Operator>, Vec<&Operator>) = (
        pair_list.iter().map(|&(a, _)| &ops[a]).collect(),
        pair_list.iter().map(|&(_, b)| &ops[b]).collect(),
    );
    // `s` of a pair: -1 for the odd pair `c c^dag`, +1 for the even ones
    let sign = |k: usize| if k == 4 { -1.0 } else { 1.0 };
    // the components of the step at `n`: `i s <A(t_n) B(t_j)>` and
    // `i <B(t_n) A(t_j)>`
    let gtr = |g: &GreenTimeStep, n: i64, j: i64| {
        g.ret.raw_block_at(n, j)[0] - g.less.raw_block_at(j, n)[0].conj()
    };
    let les = |g: &GreenTimeStep, n: i64, j: i64| g.less.raw_block_at(j, n)[0];
    // `<T A(tau_m) B(0)>` of the step 0
    let mix = |g: &GreenTimeStep, s: f64, m: usize| {
        g.lmix.raw_block_at(0, (ntau - m) as i64)[0].conj() * Complex::new(0.0, -s)
    };

    let n = nt_rt as i64;
    let dtau = BETA / ntau as f64;
    let mut err = [0.0f64; 12];

    // the stationary state
    let mut solver = run(&ham_eq);
    let steps_0 = solver
        .get_correlator_tstp(&ops_tau, &ops_0, 0, &pp_ints)
        .unwrap();
    let steps_mid = solver
        .get_correlator_tstp(&ops_tau, &ops_0, n / 2, &pp_ints)
        .unwrap();
    let steps_n = solver
        .get_correlator_tstp(&ops_tau, &ops_0, n, &pp_ints)
        .unwrap();
    // the equilibrium engine takes the pairs of one parity at a time
    let even_tau: Vec<&Operator> = [0usize, 1, 2, 3].iter().map(|&a| &ops[a]).collect();
    let even_0: Vec<&Operator> = [0usize, 1, 3, 2].iter().map(|&b| &ops[b]).collect();
    let engine_even = solver.get_correlator(&even_tau, &even_0).unwrap();
    let engine_odd = solver.get_correlator(&[&ops[4]], &[&ops[5]]).unwrap();
    let ed_eq = EdReference::build(&ham_eq, &hs, &bath(1.0), &[], BETA);
    for (k, &(a, b)) in pair_list.iter().enumerate() {
        for m in 1..ntau {
            let from_xca = mix(&steps_0[k], sign(k), m);
            let exact = ed_eq.correlator_tau(&strings[a], &strings[b], &[dtau * m as f64])[0];
            let engine = if k < 4 {
                engine_even[m][k * 4 + k]
            } else {
                engine_odd[m][0]
            };
            err[0] = err[0].max((from_xca - engine).abs());
            err[1] = err[1].max((from_xca - exact).abs());
        }
    }
    let h_eq = hamiltonian_at(&ham_eq, &hs, &bath(1.0), &[], -1);
    let ev = EdEvolution::build_quench_tracking(&h_eq, &h_eq, nt_rt, h_rt, BETA, &[0, 1], &strings);
    for (k, &(a, b)) in pair_list.iter().enumerate() {
        for j in [0i64, n / 2, n - 1, n] {
            err[2] = err[2].max(
                (gtr(&steps_n[k], n, j) - ev.correlator_gtr(a, b, n as usize, j as usize)).abs(),
            );
            err[3] = err[3].max(
                (les(&steps_n[k], n, j) - ev.correlator_les(a, b, n as usize, j as usize)).abs(),
            );
        }
        for (steps, tstp) in [(&steps_mid, n / 2), (&steps_n, n)] {
            err[4] = err[4]
                .max((gtr(&steps[k], tstp, tstp) - gtr(&steps_0[k], 0, 0)).abs())
                .max((les(&steps[k], tstp, tstp) - les(&steps_0[k], 0, 0)).abs());
        }
    }
    // the odd pair is the Green's function of the mode
    let gf = solver.get_spgf(&vts, n, &pp_ints);
    for j in 0..=n {
        err[5] = err[5]
            .max((steps_n[4].ret.raw_block_at(n, j)[0] - gf[0].ret.raw_block_at(n, j)[0]).abs())
            .max((steps_n[4].less.raw_block_at(j, n)[0] - gf[0].less.raw_block_at(j, n)[0]).abs());
    }
    for m in 0..=ntau as i64 {
        err[5] = err[5]
            .max((steps_n[4].lmix.raw_block_at(0, m)[0] - gf[0].lmix.raw_block_at(0, m)[0]).abs());
    }
    // the equal-time entries against the observables of the solver:
    // identities of the state of the solver at every order (no internal
    // line fits in an arc of the length zero)
    solver.update_density_matrix(n);
    let obs = observable::update_exp_vals(&solver, n);
    let (n_tot, docc) = (obs.n_up + obs.n_dn, obs.docc);
    err[10] = ((les(&steps_n[0], n, n) / i).re - (n_tot + 2.0 * docc)).abs();
    err[11] = (4.0 * (les(&steps_n[1], n, n) / i).re - (n_tot - 2.0 * docc)).abs();

    // the U quench
    let solver = run(&ham_q);
    let steps_0 = solver
        .get_correlator_tstp(&ops_tau, &ops_0, 0, &pp_ints)
        .unwrap();
    let steps_mid = solver
        .get_correlator_tstp(&ops_tau, &ops_0, n / 2, &pp_ints)
        .unwrap();
    let steps_n = solver
        .get_correlator_tstp(&ops_tau, &ops_0, n, &pp_ints)
        .unwrap();
    let h0 = hamiltonian_at(&ham_q, &hs, &bath(1.0), &[], -1);
    let h1 = hamiltonian_at(&ham_q, &hs, &bath(1.0), &[], 0);
    let ed_q = EdReference::build(&ham_q, &hs, &bath(1.0), &[], BETA);
    let ev = EdEvolution::build_quench_tracking(&h0, &h1, nt_rt, h_rt, BETA, &[0, 1], &strings);
    for (k, &(a, b)) in pair_list.iter().enumerate() {
        for m in 1..ntau {
            let exact = ed_q.correlator_tau(&strings[a], &strings[b], &[dtau * m as f64])[0];
            err[9] = err[9].max((mix(&steps_0[k], sign(k), m) - exact).abs());
        }
        for (steps, tstp) in [(&steps_mid, n / 2), (&steps_n, n)] {
            err[6] = err[6]
                .max(
                    (gtr(&steps[k], tstp, tstp)
                        - ev.correlator_gtr(a, b, tstp as usize, tstp as usize))
                    .abs(),
                )
                .max(
                    (les(&steps[k], tstp, tstp)
                        - ev.correlator_les(a, b, tstp as usize, tstp as usize))
                    .abs(),
                );
        }
        for j in [0i64, n / 2, n - 1] {
            err[7] = err[7].max(
                (gtr(&steps_n[k], n, j) - ev.correlator_gtr(a, b, n as usize, j as usize)).abs(),
            );
            err[8] = err[8].max(
                (les(&steps_n[k], n, j) - ev.correlator_les(a, b, n as usize, j as usize)).abs(),
            );
        }
    }
    err
}

/// The entries of the result of [`check_singleband_correlators_realtime`]
/// against the exact evolution, in the order of
/// [`CORRELATOR_EXACT`] (the Matsubara axis, the greater and the lesser
/// component of the stationary state, the U quench at equal times, its
/// greater and lesser component off them, the Matsubara axis before the
/// quench), and their budgets at the orders 1, 2 and 3. Measured:
/// `1.433e-1`, `1.033e-1`, `1.033e-1`, `1.237e-2`, `1.010e-1`,
/// `1.010e-1`, `1.433e-1`; `4.619e-2`, `1.722e-2`, `1.722e-2`,
/// `6.272e-4`, `1.720e-2`, `1.720e-2`, `4.619e-2`; `6.272e-3`,
/// `1.805e-3`, `1.805e-3`, `4.211e-5`, `1.806e-3`, `1.806e-3`,
/// `6.272e-3`.
const CORRELATOR_EXACT: [usize; 7] = [1, 2, 3, 6, 7, 8, 9];
const CORRELATOR_EXACT_BUDGET: [[f64; 7]; 3] = [
    [2.5e-1, 1.6e-1, 1.6e-1, 2.0e-2, 1.6e-1, 1.6e-1, 2.5e-1],
    [7.0e-2, 2.6e-2, 2.6e-2, 1.0e-3, 2.6e-2, 2.6e-2, 7.0e-2],
    [1.0e-2, 3.0e-3, 3.0e-3, 7.0e-5, 3.0e-3, 3.0e-3, 1.0e-2],
];

/// The entries of the result against the solver itself (the Matsubara
/// axis of the step 0 against the equilibrium engine, the equal-time
/// drift, the odd pair against the Green's function of the mode, the two
/// equal-time identities) and their budgets, the same at every order
/// (measured at the most `3.597e-7`, `1.349e-7`, `3.218e-10`,
/// `8.410e-11`).
const CORRELATOR_SELF: [usize; 5] = [0, 4, 5, 10, 11];
const CORRELATOR_SELF_BUDGET: [f64; 5] = [1.0e-5, 1.0e-6, 1.0e-8, 1.0e-8, 1.0e-8];

/// Prints the result of [`check_singleband_correlators_realtime`].
fn print_correlator_errors(order: usize, err: &[f64; 12]) {
    println!(
        "realtime correlators [single-band m={order}]: worst |C - C_ed|: Matsubara axis {:.3e}, stationary state {:.3e}, U quench {:.3e} at equal times and {:.3e} off them",
        err[1].max(err[9]),
        err[2].max(err[3]),
        err[6],
        err[7].max(err[8])
    );
    println!(
        "realtime correlators [single-band m={order}]: against the solver itself: Matsubara axis {:.3e} (equilibrium engine), equal-time drift {:.3e}, odd pair {:.3e} (Green's function), equal-time identities {:.3e}",
        err[0],
        err[4],
        err[5],
        err[10].max(err[11])
    );
}

/// Solver-selection parity: the real-time two-time correlators of XCA
/// at the orders 1 and 2 (the chain evaluator at every order) against
/// the exact evolution ([`check_singleband_correlators_realtime`]), on
/// the grid of the order-3 Green's function gate (24 real-time and 64
/// imaginary-time points). Every deviation from the exact evolution at
/// least halves from the order 1 to the order 2; the solver agrees with
/// itself at every order. Measured, the orders 1 and 2: the Matsubara
/// axis `1.433e-1` and `4.619e-2`, the stationary state `1.033e-1` and
/// `1.722e-2`, the U quench `1.237e-2` and `6.272e-4` at equal times;
/// against the solver itself at most `3.510e-7`, `1.338e-7`,
/// `3.218e-10` and `4.406e-11`. About 3 s in a release build, 34 s in
/// a debug one.
#[test]
fn singleband_dimer_realtime_correlators_vs_ed() {
    let mut previous: Option<[f64; 12]> = None;
    for order in [1usize, 2] {
        let err = check_singleband_correlators_realtime(order, 24, 64);
        print_correlator_errors(order, &err);
        for (k, budget) in CORRELATOR_EXACT
            .iter()
            .zip(CORRELATOR_EXACT_BUDGET[order - 1])
        {
            assert!(
                err[*k] < budget,
                "order {order}: entry {k} is {:.3e}, above {budget:.1e}",
                err[*k]
            );
        }
        for (k, budget) in CORRELATOR_SELF.iter().zip(CORRELATOR_SELF_BUDGET) {
            assert!(
                err[*k] < budget,
                "order {order}: entry {k} is {:.3e}, above {budget:.1e}",
                err[*k]
            );
        }
        if let Some(prev) = previous {
            for k in CORRELATOR_EXACT {
                assert!(
                    err[k] < prev[k] / 2.0,
                    "order {order}: entry {k} is {:.3e}, not below half of {:.3e}",
                    err[k],
                    prev[k]
                );
            }
        }
        previous = Some(err);
    }
}

/// The real-time two-time correlators of XCA at the order 3 (the chain
/// evaluator), the same checks at the budget of the order 3. Measured:
/// the Matsubara axis `6.272e-3`, the stationary state `1.805e-3`, the
/// U quench `4.211e-5` at equal times and `1.806e-3` off them; against
/// the solver itself `3.597e-7`, `1.349e-7`, `2.808e-10` and
/// `8.410e-11`. About 19 s in a release build.
#[test]
#[ignore = "release: the chain evaluator at every step and at every correlator step, about 19 s; registered in scripts/heavy_gates.list"]
fn singleband_dimer_realtime_xca3_correlators_vs_ed() {
    let err = check_singleband_correlators_realtime(3, 24, 64);
    print_correlator_errors(3, &err);
    for (k, budget) in CORRELATOR_EXACT.iter().zip(CORRELATOR_EXACT_BUDGET[2]) {
        assert!(
            err[*k] < budget,
            "entry {k} is {:.3e}, above {budget:.1e}",
            err[*k]
        );
    }
    for (k, budget) in CORRELATOR_SELF.iter().zip(CORRELATOR_SELF_BUDGET) {
        assert!(
            err[*k] < budget,
            "entry {k} is {:.3e}, above {budget:.1e}",
            err[*k]
        );
    }
}
