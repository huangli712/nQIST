// Temporary two-band real-time density dump on a coarse grid (nt = 20, h = 0.1).
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};
use nqist::dmft::{set_bwd_from_fwd_mat, set_bwd_from_fwd_tstp};
use nqist::ed::{hamiltonian_at, BathCoupling, EdEvolution};
use nqist::hamilton::LocalHamiltonian::TwoBandKanamori;
use nqist::hilbert::{build, SectorClass};
use nqist::ppsc::nca::{GfVertex, Hybridization};
use nqist::solver::{ImpuritySolver, Solver};

const BETA: f64 = 5.0;
const NTAU: usize = 96;
const NT_RT: usize = 20;
const H_RT: f64 = 0.1;
const U_HUB: f64 = 2.0;
const CRYSTAL: f64 = 0.8;
const EPS_B1: f64 = 0.5;
const V1: f64 = 0.3;
const EPS_B2: f64 = -0.8;
const V2: f64 = 0.35;

fn quench_series(eq: f64, q: f64, len: usize) -> Vec<f64> {
    let mut v = vec![eq; len];
    for x in v.iter_mut().skip(1) {
        *x = q;
    }
    v
}

fn run(ham: &nqist::hamilton::LocalHamiltonian, order: usize) -> (Vec<f64>, Vec<f64>) {
    let hs = build(2, SectorClass::SpinResolved);
    let contour = Contour::new(NT_RT as i64, NTAU as i64, 1, 1, H_RT * NT_RT as f64, BETA);
    let mk_level = |eps: f64| -> ContourGreen {
        let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let sig = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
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
            5,
            kadanoffbaym::base::MatsubaraMethod::Fixpoint,
            true,
            None,
            1e-12,
        );
        kadanoffbaym::dyson::dyson_start(&mut g, 0.0, &hf, &sig, BETA, H_RT, 5);
        for tstp in 6..=(NT_RT as i64) {
            kadanoffbaym::dyson::dyson_timestep(tstp, &mut g, 0.0, &hf, &sig, BETA, H_RT, 5);
        }
        g
    };
    let lvl1 = mk_level(EPS_B1);
    let lvl2 = mk_level(EPS_B2);
    let scale_green = |g: &ContourGreen, w: f64| -> ContourGreen {
        let wc = Complex::new(w, 0.0);
        let mut out = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        for n in 0..=(NT_RT as i64) {
            for jj in 0..=n {
                out.ret.block_mut(out.ret.idx(n, jj))[0] = g.ret.block(g.ret.idx(n, jj))[0] * wc;
                out.less.block_mut(out.less.idx(jj, n))[0] =
                    g.less.block(g.less.idx(jj, n))[0] * wc;
            }
            for m in 0..=(NTAU as i64) {
                out.lmix.raw_block_at_mut(n, m)[0] = g.lmix.raw_block_at(n, m)[0] * wc;
            }
        }
        for m in 0..=(NTAU as i64) {
            out.mat.block_mut(m as usize)[0] = g.mat.block(m as usize)[0] * wc;
        }
        out
    };
    let mk_pair = |lvl: &ContourGreen, v: f64| -> (ContourGreen, ContourGreen) {
        let fwd = scale_green(lvl, v * v);
        let mut cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        set_bwd_from_fwd_mat(&mut cc, &fwd);
        for t in 0..=(NT_RT as i64) {
            set_bwd_from_fwd_tstp(t, &mut cc, &fwd);
        }
        (fwd, cc)
    };
    let (d1, d1c) = mk_pair(&lvl1, V1);
    let (d2, d2c) = mk_pair(&lvl2, V2);
    let c0a = hs.flavor(0, 0, false);
    let c0c = hs.flavor(0, 0, true);
    let c1a = hs.flavor(1, 0, false);
    let c1c = hs.flavor(1, 0, true);
    let pp_ints = [
        Hybridization {
            delta: &d1,
            op_cre_fl: c0c,
            op_ann_fl: c0a,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d1c,
            op_cre_fl: c0a,
            op_ann_fl: c0c,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: &d2,
            op_cre_fl: c1c,
            op_ann_fl: c1a,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &d2c,
            op_cre_fl: c1a,
            op_ann_fl: c1c,
            fermion: true,
            backward: true,
        },
    ];
    let verts = [
        GfVertex {
            op_ann_fl: c0a,
            op_cre_fl: c0c,
        },
        GfVertex {
            op_ann_fl: c1a,
            op_cre_fl: c1c,
        },
    ];
    let t0 = std::time::Instant::now();
    let mut solver = ImpuritySolver::with_solver(
        NT_RT,
        NTAU,
        BETA,
        H_RT,
        5,
        Solver::Xca,
        order,
        hs,
        ham.clone(),
    );
    solver.solve_atomic();
    let mut last = Vec::new();
    for iter in 1..=200 {
        solver.pp_step(-1, &pp_ints);
        let g = solver.get_spgf_mat(&verts, &pp_ints);
        let cur: Vec<f64> = g.iter().flatten().map(|z| z.re).collect();
        let converged =
            !last.is_empty() && last.iter().zip(&cur).all(|(a, b)| (a - b).abs() < 1.0e-10);
        if converged {
            eprintln!(
                "xca{order}: equilibrium converged in {iter} iterations at {:.2?}",
                t0.elapsed()
            );
            break;
        }
        last = cur;
    }
    solver.set_t0();
    for tstp in 0..=5i64 {
        let s = std::time::Instant::now();
        solver.pp_step(tstp, &pp_ints);
        eprintln!(
            "xca{order} startup step {tstp} done at {:.2?} (step {:.2?})",
            t0.elapsed(),
            s.elapsed()
        );
    }
    for tstp in 6..=(NT_RT as i64) {
        let s = std::time::Instant::now();
        solver.extrapolate_timestep(tstp - 1);
        solver.pp_step(tstp, &pp_ints);
        eprintln!(
            "xca{order} propagation step {tstp} done at {:.2?} (step {:.2?})",
            t0.elapsed(),
            s.elapsed()
        );
    }
    let mut n1 = Vec::new();
    let mut n2 = Vec::new();
    for n in 0..=NT_RT as i64 {
        let obs = nqist::observable::update_exp_vals_two_band(&solver, n);
        n1.push(obs.n1);
        n2.push(obs.n2);
    }
    (n1, n2)
}

fn main() {
    let hs = build(2, SectorClass::SpinResolved);
    let len = NT_RT + 2;
    let ham = TwoBandKanamori {
        mu: 0.0,
        u: vec![U_HUB; len],
        j: quench_series(0.4, 0.55, len),
        delta: vec![CRYSTAL; len],
        bz: vec![0.0; len],
    };
    let bath = [
        BathCoupling {
            imp_mode: 0,
            eps: EPS_B1,
            v: V1,
        },
        BathCoupling {
            imp_mode: 1,
            eps: EPS_B2,
            v: V2,
        },
    ];
    let h0 = hamiltonian_at(&ham, &hs, &bath, &[], -1);
    let h1 = hamiltonian_at(&ham, &hs, &bath, &[], 0);
    let ev = EdEvolution::build_quench(&h0, &h1, NT_RT, H_RT, BETA, &[0, 1, 2, 3]);

    let mut order_data = Vec::new();
    for order in 1..=3usize {
        order_data.push(run(&ham, order));
    }

    let mut ed_n1 = Vec::new();
    let mut ed_n2 = Vec::new();
    for n in 0..=NT_RT {
        ed_n1.push(ev.greens_les(0, n, n).im + ev.greens_les(2, n, n).im);
        ed_n2.push(ev.greens_les(1, n, n).im + ev.greens_les(3, n, n).im);
    }

    print!("t,ed_n1,ed_n2");
    for order in 1..=3usize {
        print!(",xca{order}_n1,xca{order}_n2");
    }
    println!();
    for n in 0..=NT_RT {
        print!("{:.6},{:.12},{:.12}", n as f64 * H_RT, ed_n1[n], ed_n2[n]);
        for (n1, n2) in &order_data {
            print!(",{:.12},{:.12}", n1[n], n2[n]);
        }
        println!();
    }
}
