// Project : nQIST
// File    : tests/current_dimer/main.rs
// Purpose : particle and energy currents of the single-band dimer after a
//           U quench: the currents integrated over time against the exact
//           unitary evolution (ED), and against the change of the solver's
//           own density and energy.

use std::time::Instant;

use kadanoffbaym::base::MatsubaraMethod;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};
use kadanoffbaym::weights::Integrator;
use nqist::dmft::{set_bwd_from_fwd_mat, set_bwd_from_fwd_tstp};
use nqist::ed::{hamiltonian_at, impurity_hamiltonian_terms, BathCoupling, EdEvolution};
use nqist::hamilton::LocalHamiltonian;
use nqist::hamilton::LocalHamiltonian::SingleBand;
use nqist::hilbert::{build, HilbertSpace, SectorClass};
use nqist::observable::{currents, expectation_value, impurity_energy};
use nqist::ppsc::nca::{GfVertex, Hybridization};
use nqist::solver::{ImpuritySolver, Solver};

const BETA: f64 = 5.0;
const NTAU: usize = 96;
const NT_RT: usize = 200;
const H_RT: f64 = 0.02;
const KT: usize = 5;
const U0: f64 = 2.0;
const U1: f64 = 2.4;
const EPS_UP: f64 = 0.15;
const EPS_DO: f64 = -0.10;
const EPS_B: [f64; 2] = [0.5, -0.3];
const V: [f64; 2] = [0.40, 0.35];

/// Single-band Hamiltonian with the quench `U0 -> U1` at `t = 0`.
fn mk_ham() -> LocalHamiltonian {
    let mut u = vec![U1; NT_RT + 2];
    u[0] = U0;
    SingleBand {
        mu: 0.0,
        u,
        eps_up: vec![EPS_UP; NT_RT + 2],
        eps_do: vec![EPS_DO; NT_RT + 2],
    }
}

/// Two bath levels, one per spin (mode 0 = up, mode 1 = down).
fn bath() -> [BathCoupling; 2] {
    [
        BathCoupling {
            imp_mode: 0,
            eps: EPS_B[0],
            v: V[0],
        },
        BathCoupling {
            imp_mode: 1,
            eps: EPS_B[1],
            v: V[1],
        },
    ]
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

/// Noninteracting bath level of energy `eps` on the contour.
fn mk_level(contour: &Contour, eps: f64) -> ContourGreen {
    let mut g = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    let sig = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    let mut hf = TimeFunction::zeros(NT_RT, 1, 1);
    for tstp in -1..=(NT_RT as i64) {
        hf.block_mut(tstp)[0] = Complex::new(eps, 0.0);
    }
    kadanoffbaym::dyson::dyson_mat(
        &mut g,
        &sig,
        0.0,
        &hf,
        BETA,
        KT as i64,
        MatsubaraMethod::Fixpoint,
        true,
        None,
        1e-12,
    );
    kadanoffbaym::dyson::dyson_start(&mut g, 0.0, &hf, &sig, BETA, H_RT, KT as i64);
    for tstp in (KT as i64 + 1)..=(NT_RT as i64) {
        kadanoffbaym::dyson::dyson_timestep(tstp, &mut g, 0.0, &hf, &sig, BETA, H_RT, KT as i64);
    }
    g
}

/// `w` times every component of the scalar contour function `g`.
fn scaled(contour: &Contour, g: &ContourGreen, w: f64) -> ContourGreen {
    let wc = Complex::new(w, 0.0);
    let mut out = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    for n in 0..=(NT_RT as i64) {
        for j in 0..=n {
            out.ret.block_mut(out.ret.idx(n, j))[0] = g.ret.block(g.ret.idx(n, j))[0] * wc;
            out.less.block_mut(out.less.idx(j, n))[0] = g.less.block(g.less.idx(j, n))[0] * wc;
        }
        for m in 0..=(NTAU as i64) {
            out.lmix.raw_block_at_mut(n, m)[0] = g.lmix.raw_block_at(n, m)[0] * wc;
        }
    }
    for m in 0..=(NTAU as i64) {
        out.mat.block_mut(m as usize)[0] = g.mat.block(m as usize)[0] * wc;
    }
    out
}

/// `v^2` times the level, and its charge conjugate (the backward
/// channel of the pseudo-particle kernels).
fn mk_pair(contour: &Contour, lvl: &ContourGreen, v: f64) -> (ContourGreen, ContourGreen) {
    let fwd = scaled(contour, lvl, v * v);
    let mut cc = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut cc, &fwd);
    for t in 0..=(NT_RT as i64) {
        set_bwd_from_fwd_tstp(t, &mut cc, &fwd);
    }
    (fwd, cc)
}

/// The bath part of the reference Hamiltonian, `sum_b eps_b n_b` on the
/// bath sites `b` of [`bath`], numbered after the modes of `hs`.
fn bath_hamiltonian_terms(hs: &HilbertSpace) -> Vec<(Complex, Vec<(usize, bool)>)> {
    EPS_B
        .iter()
        .enumerate()
        .map(|(b, &eps)| {
            let mode = hs.nflavor() + b;
            (Complex::new(eps, 0.0), vec![(mode, true), (mode, false)])
        })
        .collect()
}

#[test]
fn currents_dimer_nca_vs_ed() {
    check_currents_vs_ed("NCA", Solver::Ppsc, 1);
}

#[test]
#[ignore = "heavy: about 3 minutes in release; registered in scripts/heavy_gates.list"]
fn currents_dimer_oca_vs_ed() {
    check_currents_vs_ed("OCA", Solver::Ppsc, 2);
}

#[test]
fn currents_dimer_xca1_vs_ed() {
    check_currents_vs_ed("XCA(1)", Solver::Xca, 1);
}

#[test]
#[ignore = "heavy: about 3 minutes in release; registered in scripts/heavy_gates.list"]
fn currents_dimer_xca2_vs_ed() {
    check_currents_vs_ed("XCA(2)", Solver::Xca, 2);
}

/// The solver `sel` at `order` on the quenched dimer: the currents of
/// [`currents`] (the particle current, the current through each channel
/// and the energy current), integrated up to several times, against the
/// changes of the density and of the particle numbers on the bath sites
/// of the exact evolution and the density of the solver itself.
fn check_currents_vs_ed(label: &str, sel: Solver, order: usize) {
    let started = Instant::now();
    let hs = build(1, SectorClass::SpinResolved);
    let ham = mk_ham();
    let contour = Contour::new(NT_RT as i64, NTAU as i64, 1, 1, H_RT * NT_RT as f64, BETA);
    let pairs: Vec<(ContourGreen, ContourGreen)> = EPS_B
        .iter()
        .zip(V)
        .map(|(&eps, v)| {
            let lvl = mk_level(&contour, eps);
            mk_pair(&contour, &lvl, v)
        })
        .collect();
    let vts = verts(&hs);
    let mut ints = Vec::new();
    for spin in 0..2 {
        ints.push(Hybridization {
            delta: &pairs[spin].0,
            op_cre_fl: hs.flavor(0, spin, true),
            op_ann_fl: hs.flavor(0, spin, false),
            fermion: true,
            backward: false,
        });
        ints.push(Hybridization {
            delta: &pairs[spin].1,
            op_cre_fl: hs.flavor(0, spin, false),
            op_ann_fl: hs.flavor(0, spin, true),
            fermion: true,
            backward: true,
        });
    }

    let mut solver = ImpuritySolver::with_solver(
        NT_RT,
        NTAU,
        BETA,
        H_RT,
        KT,
        sel,
        order,
        hs.clone(),
        ham.clone(),
    );
    solver.solve_atomic();
    let mut last: Vec<f64> = Vec::new();
    for _ in 1..=200 {
        solver.pp_step(-1, &ints);
        let g = solver.get_spgf_mat(&vts, &ints);
        let cur: Vec<f64> = g.iter().flatten().map(|z| z.re).collect();
        let converged =
            !last.is_empty() && last.iter().zip(&cur).all(|(a, b)| (a - b).abs() < 1.0e-10);
        if converged {
            break;
        }
        last = cur;
    }
    solver.set_t0();
    for tstp in 0..=(KT as i64) {
        solver.pp_step(tstp, &ints);
    }
    for tstp in (KT + 1) as i64..=(NT_RT as i64) {
        solver.extrapolate_timestep(tstp - 1);
        solver.pp_step(tstp, &ints);
    }
    let evolved = started.elapsed();

    let cur = currents(&solver, &vts, &ints, Some(&EPS_B)).expect("the currents");
    let (j_n, j_e, per) = (
        &cur.particle,
        cur.energy
            .expect("the energy current is built with the bath energies"),
        &cur.per_vertex,
    );
    let computed = started.elapsed() - evolved;

    let h0 = hamiltonian_at(&ham, &hs, &bath(), &[], -1);
    let h1 = hamiltonian_at(&ham, &hs, &bath(), &[], 0);
    let ops = [
        impurity_hamiltonian_terms(&ham, &hs, 0).remove(0),
        bath_hamiltonian_terms(&hs),
        vec![(
            Complex::ONE,
            vec![(hs.nflavor(), true), (hs.nflavor(), false)],
        )],
        vec![(
            Complex::ONE,
            vec![(hs.nflavor() + 1, true), (hs.nflavor() + 1, false)],
        )],
    ];
    let ev = EdEvolution::build_quench_tracking(&h0, &h1, NT_RT, H_RT, BETA, &[0, 1], &ops);
    let density_ed = |n: usize| (0..2).map(|m| ev.greens_les(m, n, n).im).sum::<f64>();
    let energy_ed = |n: usize| ev.expectation(0, n).re;
    let lost_ed = |n: usize| ev.expectation(1, 0).re - ev.expectation(1, n).re;
    let bath_change_ed =
        |n: usize, b: usize| ev.expectation(2 + b, n).re - ev.expectation(2 + b, 0).re;
    let density_of = |tstp: i64| {
        (0..2)
            .map(|spin| {
                expectation_value(&solver, tstp, Complex::ONE, &[(spin, true), (spin, false)])
                    .expect("density")
                    .re
            })
            .sum::<f64>()
    };
    let energy_of = |tstp: i64| impurity_energy(&solver, tstp).expect("energy");
    let integ = Integrator::new(KT as i64);
    let integral = |series: &[f64], n: usize| -> f64 {
        H_RT * (0..=n).map(|j| integ.giw.at(n, j) * series[j]).sum::<f64>()
    };
    // The particle current against ED and against the solver's own
    // density, the current through each channel against the particle
    // number its bath site loses, the energy current against the energy
    // the bath loses.
    let mut worst = [0.0f64; 4];
    for n in [KT + 1, 50, 100, NT_RT] {
        let change_n = density_ed(n) - density_ed(0);
        let own_n = density_of(n as i64) - density_of(0);
        worst[0] = worst[0].max((integral(&j_n, n) - change_n).abs());
        worst[1] = worst[1].max((integral(&j_n, n) - own_n).abs());
        worst[2] = worst[2].max(
            (0..2)
                .map(|b| (integral(&per[b], n) + bath_change_ed(n, b)).abs())
                .fold(0.0, f64::max),
        );
        worst[3] = worst[3].max((integral(&j_e, n) - lost_ed(n)).abs());
    }
    let end = NT_RT;
    println!(
        "[currents] {label}: density change {:+.6} (solver {:+.6}), bath energy lost {:+.6}, \
         impurity energy change {:+.6} (solver {:+.6}); at most {worst:?}; \
         solver {evolved:.2?}, currents {computed:.2?}",
        density_ed(end) - density_ed(0),
        density_of(end as i64) - density_of(0),
        lost_ed(end),
        energy_ed(end) - energy_ed(0),
        energy_of(end as i64) - energy_of(0),
    );
    // Measured at most, over the four solvers: 5.1e-4, 5.9e-9, 5.5e-3
    // and 4.4e-3 (the second order alone: 8.5e-5, 5.9e-9, 1.6e-4 and
    // 1.0e-4): the worst error of the series bounds the three distances
    // to ED, with room for the orders in between, and the identity
    // against the solver's own density holds to 5.9e-9 at both orders.
    const WITHIN: [f64; 4] = [2.0e-3, 1.0e-7, 2.0e-2, 2.0e-2];
    for ((what, distance), within) in [
        "the particle current against ED",
        "the particle current against the solver's density",
        "the current of a channel against its bath site",
        "the energy current against the energy the bath loses",
    ]
    .into_iter()
    .zip(worst)
    .zip(WITHIN)
    {
        assert!(distance < within, "{label}: {what}: {distance:e}");
    }
}
