// Project : nQIST
// File    : examples/j_quench_osmp/dmft_channels.rs
// Purpose : multi-channel Bethe DMFT with orbital-dependent hopping for the
//           two-band Kanamori example. The per-channel self-consistency is
//           Delta_c = t_c(t_n) t_c(t_j) G_loc[src(c)](t_n, t_j), where the
//           channel order is 2 * orbital + spin (o1up, o1dn, o2up, o2dn).
//           Equilibrium and start-window convergence check every channel.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::storage::{set_timestep_at, timestep_at};
use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};
use nqist::dmft::{
    get_gf_verts_multi, get_pp_ints_multi, set_bwd_from_fwd_mat, set_bwd_from_fwd_tstp,
    set_gloc_row,
};
use nqist::solver::ImpuritySolver;

/// Equilibrium result of the per-channel multi-band DMFT loop.
pub struct EqResult {
    pub gloc: Vec<ContourGreen>,
    pub delta: Vec<ContourGreen>,
    pub delta_cc: Vec<ContourGreen>,
    pub iterations: usize,
    pub err: f64,
    pub converged: bool,
}

/// Validate the channel arrays and the bath map.
fn check_channels(solver: &ImpuritySolver, tvecs: &[Vec<f64>], bath_map: &[usize]) {
    let nchan = 2 * solver.hs.norb;
    assert_eq!(
        tvecs.len(),
        nchan,
        "expected {nchan} hopping series (one per spin-orbital channel)"
    );
    assert_eq!(
        bath_map.len(),
        nchan,
        "bath_map must have {nchan} entries (one per spin-orbital channel)"
    );
    for c in 0..nchan {
        assert!(!tvecs[c].is_empty(), "channel {c} has an empty hopping series");
        assert!(bath_map[c] < nchan, "bath_map entry {c} out of range");
    }
}

fn mk_contour_greens(solver: &ImpuritySolver, nchan: usize) -> Vec<ContourGreen> {
    let contour = Contour::new(
        solver.nt as i64,
        solver.ntau as i64,
        1,
        1,
        solver.nt as f64 * solver.h,
        solver.beta,
    );
    (0..nchan)
        .map(|_| ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO))
        .collect()
}

/// `Delta_c(t_n, t_j) = t_c(t_n) t_c(t_j) G_loc[src](t_n, t_j)` on the
/// real branch and `t_c(t_n) t_c(0) G_loc[src](t_n, tau)` on the mixed
/// component. `tvec` follows the C++ time-array convention (`tvec[tstp + 1]`,
/// `tvec[0]` = equilibrium).
fn set_delta_row_channel(
    delta: &mut ContourGreen,
    gloc: &ContourGreen,
    n: i64,
    tvec: &[f64],
) {
    let tn = tvec[(n + 1) as usize];
    for j in 0..=n {
        let tj = tvec[(j + 1) as usize];
        let f = Complex::new(tn * tj, 0.0);
        let src = gloc.ret.block(gloc.ret.idx(n, j)).to_vec();
        for (d, sv) in delta.ret.block_mut(delta.ret.idx(n, j)).iter_mut().zip(src) {
            *d = f * sv;
        }
        let src = gloc.less.block(gloc.less.idx(j, n)).to_vec();
        for (d, sv) in delta
            .less
            .block_mut(delta.less.idx(j, n))
            .iter_mut()
            .zip(src)
        {
            *d = f * sv;
        }
    }
    let ti = Complex::new(tn * tvec[0], 0.0);
    for m in 0..=(gloc.ntau as i64) {
        let src = gloc.lmix.raw_block_at(n, m).to_vec();
        for (d, sv) in delta.lmix.raw_block_at_mut(n, m).iter_mut().zip(src) {
            *d = ti * sv;
        }
    }
}

/// Per-channel equilibrium DMFT loop: iterate `{pp_step(-1) -> spgf ->
/// per-channel mixing -> Delta_c = t_c^2 G_loc[src(c)]}` until the largest
/// distance over all channels drops below `errmax`.
pub fn run_equilibrium_channels(
    solver: &mut ImpuritySolver,
    tvecs: &[Vec<f64>],
    bath_map: &[usize],
    linear_mixing: f64,
    errmax: f64,
    itermax: usize,
    inner: usize,
    init_gloc: Option<&[Vec<Complex>]>,
) -> EqResult {
    check_channels(solver, tvecs, bath_map);
    let nchan = 2 * solver.hs.norb;
    let ntau = solver.ntau;
    let mut gloc = mk_contour_greens(solver, nchan);
    let mut delta = mk_contour_greens(solver, nchan);
    let mut delta_cc = mk_contour_greens(solver, nchan);
    let mut gtmps = mk_contour_greens(solver, nchan);

    let _atomic = solver.solve_atomic();
    let verts = get_gf_verts_multi(solver);
    let tsq: Vec<Complex> = tvecs
        .iter()
        .map(|t| Complex::new(t[0] * t[0], 0.0))
        .collect();
    if let Some(ginit) = init_gloc {
        assert_eq!(ginit.len(), nchan, "init_gloc channel count");
        for c in 0..nchan {
            assert_eq!(ginit[c].len(), ntau + 1, "init_gloc ntau count");
            for m in 0..=ntau {
                gloc[c].mat.block_mut(m)[0] = ginit[c][m];
                delta[c].mat.block_mut(m)[0] = tsq[c] * gloc[c].mat.block(m)[0];
                gtmps[c].mat.block_mut(m)[0] = ginit[c][m];
            }
            set_bwd_from_fwd_mat(&mut delta_cc[c], &delta[c]);
        }
    }
    let mut iterations = 0usize;
    let mut err = f64::INFINITY;
    let mut converged = false;
    for iter in 1..=itermax {
        iterations = iter;
        let mut dens: Option<String> = None;
        for _ in 0..inner.max(1) {
            let pp_ints = get_pp_ints_multi(&delta, &delta_cc, solver);
            dens = solver.pp_step(MATSUBARA, &pp_ints);
        }
        let pp_ints = get_pp_ints_multi(&delta, &delta_cc, solver);
        let g_new = solver.get_spgf_mat(&verts, &pp_ints);
        for c in 0..nchan {
            for m in 0..=ntau {
                let old = gloc[c].mat.block(m)[0];
                let mixed = Complex::new(linear_mixing, 0.0) * old
                    + Complex::new(1.0 - linear_mixing, 0.0) * g_new[c][m];
                gloc[c].mat.block_mut(m)[0] = mixed;
                delta[c].mat.block_mut(m)[0] =
                    tsq[c] * gloc[bath_map[c]].mat.block(m)[0];
            }
            set_bwd_from_fwd_mat(&mut delta_cc[c], &delta[c]);
        }
        let cerr: Vec<f64> = (0..nchan)
            .map(|c| gtmps[c].distance_at(&gloc[c], MATSUBARA))
            .collect();
        err = cerr.iter().copied().fold(0.0f64, f64::max);
        for c in 0..nchan {
            for m in 0..=ntau {
                let v = gloc[c].mat.block(m)[0];
                gtmps[c].mat.block_mut(m)[0] = v;
            }
        }
        if std::env::var_os("NQIST_VERBOSE").is_some() {
            let dline = dens.unwrap_or_default();
            let mid = ntau / 2;
            eprintln!(
                "eq iter {iter}: err={err:.3e} channels={cerr:?} d0={:?} d2={:?} g0={:?} g2={:?} {dline}",
                delta[0].mat.block(mid)[0],
                delta[2].mat.block(mid)[0],
                g_new[0][mid],
                g_new[2][mid]
            );
            let s10 = 1 * (solver.hs.norb + 1);
            let dim = solver.hs.sectors[s10].dim;
            let blk = &solver.pp_g[s10].mat.block(mid)[..dim * dim];
            eprintln!("  pp_g sector(1,0) dim {dim} block {blk:?}");
        }
        if err < errmax {
            converged = true;
            break;
        }
    }
    solver.update_density_matrix(MATSUBARA);
    EqResult {
        gloc,
        delta,
        delta_cc,
        iterations,
        err,
        converged,
    }
}

/// Per-channel START window (`tstp = 0..=kt`), convergence checked over every
/// channel at `kt`. Returns `(iterations, err, converged)`.
pub fn run_start_window_channels(
    solver: &mut ImpuritySolver,
    tvecs: &[Vec<f64>],
    bath_map: &[usize],
    gloc: &mut [ContourGreen],
    delta: &mut [ContourGreen],
    delta_cc: &mut [ContourGreen],
    errmax: f64,
    itermax: usize,
) -> (usize, f64, bool) {
    check_channels(solver, tvecs, bath_map);
    let nchan = gloc.len();
    assert_eq!(nchan, 2 * solver.hs.norb, "expected 2*norb channels");
    assert_eq!(delta.len(), nchan);
    assert_eq!(delta_cc.len(), nchan);
    solver.set_t0();
    let kt = solver.kt as i64;
    let verts = get_gf_verts_multi(solver);
    let mut gtmps = mk_contour_greens(solver, nchan);

    let mut iterations = 0usize;
    let mut err = f64::INFINITY;
    let mut converged = false;
    for iter in 1..=itermax {
        iterations = iter;
        let pp_ints = get_pp_ints_multi(delta, delta_cc, solver);
        solver.pp_step(kt, &pp_ints);
        for n in 0..=kt {
            let pp_ints = get_pp_ints_multi(delta, delta_cc, solver);
            let gfs = solver.get_spgf(&verts, n, &pp_ints);
            for c in 0..nchan {
                set_gloc_row(&mut gloc[c], &gfs[c]);
            }
            for c in 0..nchan {
                let src = bath_map[c];
                set_delta_row_channel(&mut delta[c], &gloc[src], n, &tvecs[c]);
                set_bwd_from_fwd_tstp(n, &mut delta_cc[c], &delta[c]);
            }
        }
        err = (0..nchan)
            .map(|c| gtmps[c].distance_at(&gloc[c], kt))
            .fold(0.0f64, f64::max);
        for c in 0..nchan {
            let ts = timestep_at(&gloc[c], kt);
            set_timestep_at(&mut gtmps[c], &ts);
        }
        if err < errmax {
            converged = true;
            break;
        }
    }
    (iterations, err, converged)
}

/// Per-channel real-time sweep: per step `extrapolate_timestep(tstp - 1)`,
/// `iter_rtime` iterations of `{pp_step -> spgf -> per-channel bath update}`,
/// then `probe(tstp, solver)` with the updated density matrix.
pub fn run_realtime_channels<F>(
    solver: &mut ImpuritySolver,
    tvecs: &[Vec<f64>],
    bath_map: &[usize],
    gloc: &mut [ContourGreen],
    delta: &mut [ContourGreen],
    delta_cc: &mut [ContourGreen],
    iter_rtime: usize,
    from: i64,
    to: i64,
    mut probe: F,
) where
    F: FnMut(i64, &ImpuritySolver),
{
    check_channels(solver, tvecs, bath_map);
    let nchan = gloc.len();
    assert_eq!(nchan, 2 * solver.hs.norb, "expected 2*norb channels");
    assert_eq!(delta.len(), nchan);
    assert_eq!(delta_cc.len(), nchan);
    let verts = get_gf_verts_multi(solver);
    for tstp in from..=to {
        solver.extrapolate_timestep(tstp - 1);
        for _ in 0..iter_rtime {
            let pp_ints = get_pp_ints_multi(delta, delta_cc, solver);
            solver.pp_step(tstp, &pp_ints);
            let gfs = solver.get_spgf(&verts, tstp, &pp_ints);
            for c in 0..nchan {
                set_gloc_row(&mut gloc[c], &gfs[c]);
            }
            for c in 0..nchan {
                let src = bath_map[c];
                set_delta_row_channel(&mut delta[c], &gloc[src], tstp, &tvecs[c]);
                set_bwd_from_fwd_tstp(tstp, &mut delta_cc[c], &delta[c]);
            }
        }
        solver.update_density_matrix(tstp);
        probe(tstp, solver);
    }
}
