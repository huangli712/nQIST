// Project : nQIST
// File    : src/dmft.rs
// Purpose : Bethe-lattice DMFT driver, equilibrium (Matsubara) stage
//           (blueprint ppsc_programs/single_band_hubbard_bethe.cpp)

use crate::io::{dens_pp_mu_line, iter_line, obs_line, start_iter_line, tstp_line};
use crate::ipt::IptSolver;
use crate::nca::{GfVertex, Hybridization, adjoint_raw};
use crate::observable::update_exp_vals;
use crate::solver::{ImpuritySolver, Solver};
use crate::xca_dlr::compress::{self, SumOfPoles};
use crate::xca_dlr::grid;
use crate::xca_dlr::solver::Solver as DlrSolver;
use kadanoffbaym::storage::{set_timestep_at, timestep_at};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, GreenTimeStep, MATSUBARA, Sign};
use kadanoffbaym::weights::Integrator;

/// Tie the tolerance of the XCA hybridization compression to the
/// convergence criterion (TRIQS/xca `hyb_tol = 0.1 * tol`): the
/// compression error must stay well below the tolerance the
/// self-consistency is judged against, otherwise it acts as noise on
/// the iteration. Order 1 (NCA) does not compress the hybridization.
fn set_xca_hyb_tolerance(solver: &mut ImpuritySolver, errmax: f64) {
    if solver.solver == Solver::Xca && solver.order >= 2 {
        solver.xca_hyb_tol = 0.1 * errmax;
    }
}

/// Bath hybridization channels of the single-band Bethe driver
/// (blueprint `get_pp_ints`: forward and backward channels for both
/// spins, assuming spin symmetry, `v* = 1` so `Delta = Gloc`).
pub fn get_pp_ints<'a>(
    delta: &'a ContourGreen,
    delta_cc: &'a ContourGreen,
    solver: &ImpuritySolver,
) -> Vec<Hybridization<'a>> {
    let hs = &solver.hs;
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    vec![
        Hybridization {
            delta,
            op_cre_fl: cuc,
            op_ann_fl: cua,
            fermion: true,
            backward: false,
        }, // spin up fwd
        Hybridization {
            delta: delta_cc,
            op_cre_fl: cua,
            op_ann_fl: cuc,
            fermion: true,
            backward: true,
        }, // spin up bwd
        Hybridization {
            delta,
            op_cre_fl: cdc,
            op_ann_fl: cda,
            fermion: true,
            backward: false,
        }, // spin dn fwd
        Hybridization {
            delta: delta_cc,
            op_cre_fl: cda,
            op_ann_fl: cdc,
            fermion: true,
            backward: true,
        }, // spin dn bwd
    ]
}

/// Single-band spin-up measurement vertex (blueprint `get_gf_verts`).
pub fn get_gf_verts(solver: &ImpuritySolver) -> Vec<GfVertex> {
    vec![GfVertex {
        op_ann_fl: solver.hs.flavor(0, 0, false),
        op_cre_fl: solver.hs.flavor(0, 0, true),
    }]
}

/// Backward channel Matsubara component from the forward one
/// (blueprint `set_bwd_from_fwd` at `t = -1`). The reference binary
/// applies the extra fermionic minus sign (the commented-out
/// "additional minus sign assuming fermionic" variant in ppsc.cpp,
/// verified against the compiled library):
/// `Delta_cc^M(tau) = - Delta^M(ntau - tau)` over `tau = 0..=ntau`.
pub fn set_bwd_from_fwd_mat(bwd: &mut ContourGreen, fwd: &ContourGreen) {
    assert_eq!(bwd.sign, fwd.sign, "set_bwd_from_fwd_mat: sign mismatch");
    let ntau = fwd.ntau;
    for m in 0..=ntau {
        let v = fwd.mat.block(ntau - m)[0];
        bwd.mat.block_mut(m)[0] = -v;
    }
}

/// Output of the equilibrium DMFT stage: the log lines in reference
/// print order, ready to diff against the C++ run.log.
#[derive(Clone, Debug, Default)]
pub struct EquilibriumLog {
    /// `pp_dens, pp_mu = ...` line of `solve_atomic`.
    pub atomic_line: String,
    /// `dens, pp_mu = ...` line per DMFT iteration.
    pub dens_lines: Vec<String>,
    /// `iter:  N err: X` per DMFT iteration.
    pub iter_lines: Vec<String>,
    pub converged: bool,
}

/// Equilibrium (Matsubara) DMFT loop of the Bethe driver: iterate
/// {update_diagrams -> pp_step(-1) -> spgf -> linear mixing into Gloc
/// -> Delta = Gloc -> Delta_cc}, convergence when the Gloc distance
/// drops below `errmax` (blueprint MATSUBARA block of the driver).
/// Returns the log plus the converged bath Green's functions
/// (Gloc, Delta, Delta_cc), ready for the start window.
pub fn run_equilibrium(
    solver: &mut ImpuritySolver,
    linear_mixing: f64,
    errmax: f64,
    itermax: usize,
) -> (EquilibriumLog, ContourGreen, ContourGreen, ContourGreen) {
    run_equilibrium_probe(
        solver,
        linear_mixing,
        errmax,
        itermax,
        |_, _, _, _, _, _| {},
    )
}

/// `run_equilibrium` with a per-iteration probe hook, called after
/// the bath update of every iteration with `(iter, solver, Gloc,
/// Delta, Delta_cc, spgf)` — the spgf is the pre-mixing NCA local
/// Green's function of that iteration (component verification
/// against the golden dump).
#[allow(clippy::type_complexity)]
pub fn run_equilibrium_probe<F>(
    solver: &mut ImpuritySolver,
    linear_mixing: f64,
    errmax: f64,
    itermax: usize,
    mut probe: F,
) -> (EquilibriumLog, ContourGreen, ContourGreen, ContourGreen)
where
    F: FnMut(usize, &ImpuritySolver, &ContourGreen, &ContourGreen, &ContourGreen, &[Vec<Complex>]),
{
    assert_eq!(
        solver.hs.norb, 1,
        "run_equilibrium*: single-band driver; use run_*_multi for norb > 1"
    );
    set_xca_hyb_tolerance(solver, errmax);
    let nt = solver.nt;
    let ntau = solver.ntau;
    let beta = solver.beta;
    let h = solver.h;
    let tmax = nt as f64 * h;

    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, tmax, beta);
    let mut gloc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut delta = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut delta_cc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut gtmp = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);

    let mut log = EquilibriumLog::default();
    log.atomic_line = solver.solve_atomic();

    let verts = get_gf_verts(solver);

    let prog = crate::progress::Progress::new("dmft eq", itermax);
    let mut converged = false;
    for iter in 1..=itermax {
        let pp_ints = get_pp_ints(&delta, &delta_cc, solver);
        if let Some(line) = solver.pp_step(MATSUBARA, &pp_ints) {
            log.dens_lines.push(line);
        }

        // -- linear mixing of the local Green's function (mat only)
        let g_new = solver.get_spgf_mat(&verts, &pp_ints);
        for m in 0..=ntau {
            let old = gloc.mat.block(m)[0];
            let mixed = Complex::new(linear_mixing, 0.0) * old
                + Complex::new(1.0 - linear_mixing, 0.0) * g_new[0][m];
            gloc.mat.block_mut(m)[0] = mixed;
        }

        // -- convergence check against the previous Gloc
        let err = gtmp.distance_at(&gloc, MATSUBARA);
        prog.step(iter, &format!("err={err:.3e}"));
        for m in 0..=ntau {
            let v = gloc.mat.block(m)[0];
            gtmp.mat.block_mut(m)[0] = v;
        }

        // -- Bethe self-consistency (v* = 1): Delta = Gloc
        for m in 0..=ntau {
            let v = gloc.mat.block(m)[0];
            delta.mat.block_mut(m)[0] = v;
        }
        set_bwd_from_fwd_mat(&mut delta_cc, &delta);

        probe(iter, solver, &gloc, &delta, &delta_cc, &g_new);

        log.iter_lines.push(iter_line(iter, err));
        if err < errmax {
            converged = true;
            break;
        }
    }

    solver.update_density_matrix(MATSUBARA);
    log.converged = converged;
    (log, gloc, delta, delta_cc)
}

// ------------------------------------------------------------------
// start window and real-time stage
// ------------------------------------------------------------------

/// Backward channel real-time components of timestep `t >= 0` from
/// the forward ones (blueprint `set_bwd_from_fwd`; the compiled
/// reference applies the OLD commented variant times an overall
/// minus, probes 5b/5c):
/// `ret_bwd(t,j) = +fwd_ret(t,j)^dag` (`j < t`),
/// `ret_bwd(t,t) = -fwd_ret(t,t)`,
/// `les_bwd(j,t) = fwd_ret(t,j) - fwd_les(j,t)^dag` (`j < t`),
/// `les_bwd(t,t) = fwd_les(t,t) - fwd_ret(t,t)^dag`,
/// `tv_bwd(t,m) = +fwd_tv(t, ntau - m)^dag`.
pub fn set_bwd_from_fwd_tstp(t: i64, bwd: &mut ContourGreen, fwd: &ContourGreen) {
    assert_eq!(bwd.sign, fwd.sign, "set_bwd_from_fwd_tstp: sign mismatch");
    let (s1, s2) = (fwd.size1, fwd.size2);
    for j in 0..t {
        // ret: +conj-transpose of the stored forward block
        let src = adjoint_raw(fwd.ret.raw_block_at(t, j), s1, s2);
        bwd.ret.raw_block_at_mut(t, j).copy_from_slice(&src);
        // les: fwd_ret(t,j) - fwd_les(j,t)^dag
        let r = fwd.ret.raw_block_at(t, j).to_vec();
        let ladj = adjoint_raw(fwd.less.raw_block_at(j, t), s1, s2);
        let blk = bwd.less.raw_block_at_mut(j, t);
        for q in 0..blk.len() {
            blk[q] = r[q] - ladj[q];
        }
    }
    // equal-time ret: -fwd_ret(t,t)
    let r = fwd.ret.raw_block_at(t, t).to_vec();
    let blk = bwd.ret.raw_block_at_mut(t, t);
    for q in 0..blk.len() {
        blk[q] = -r[q];
    }
    // equal-time les: fwd_les(t,t) - fwd_ret(t,t)^dag
    let l = fwd.less.raw_block_at(t, t).to_vec();
    let radj = adjoint_raw(&r, s1, s2);
    let blk = bwd.less.raw_block_at_mut(t, t);
    for q in 0..blk.len() {
        blk[q] = l[q] - radj[q];
    }
    // tv: +fwd_tv(t, ntau - m)^dag
    let ntau = fwd.ntau as i64;
    for m in 0..=ntau {
        let src = adjoint_raw(fwd.lmix.raw_block_at(t, ntau - m), s1, s2);
        bwd.lmix.raw_block_at_mut(t, m).copy_from_slice(&src);
    }
}

/// Write ONLY the time step `f.tstp` row of `f` into `g` (ret row,
/// less column, tv row). NESSi's `set_timestep` semantics for
/// sparsely filled timesteps: unlike KB's `set_timestep_at` this
/// does not touch the earlier rows (which carry no data in a
/// diagram-evaluated timestep and would be zeroed by a prefix
/// copy).
pub fn set_gloc_row(g: &mut ContourGreen, f: &GreenTimeStep) {
    let n = f.tstp as i64;
    for j in 0..=n {
        let src = f.ret.block(f.ret.idx(n, j)).to_vec();
        g.ret.block_mut(g.ret.idx(n, j)).copy_from_slice(&src);
        let src = f.less.block(f.less.idx(j, n)).to_vec();
        g.less.block_mut(g.less.idx(j, n)).copy_from_slice(&src);
    }
    for m in 0..=(f.ntau as i64) {
        let src = f.lmix.raw_block_at(0, m).to_vec();
        g.lmix.raw_block_at_mut(n, m).copy_from_slice(&src);
    }
}

/// Bath row from the local Green's function with a time-dependent
/// hopping: `Delta(t_n, t_j) = t(t_n) t(t_j) Gloc(t_n, t_j)` on the
/// real branch, `Delta(t_n, tau) = t(t_n) t_init Gloc(t_n, tau)` on
/// the mixed component. `tvec` follows the C++ time-array convention
/// (`tvec[tstp + 1]`, `tvec[0]` = equilibrium).
fn set_delta_row(delta: &mut ContourGreen, gloc: &ContourGreen, n: i64, tvec: &[f64]) {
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

/// START-window log: `START: iter:  N err: X` lines.
#[derive(Clone, Debug, Default)]
pub struct StartLog {
    pub start_lines: Vec<String>,
    pub converged: bool,
}

/// START window of the driver (blueprint `init_real_time` + the START
/// block): `set_t0`, then iterate {pp_step(kt) -> spgf(0..=kt) ->
/// Gloc/Delta rows -> Delta_cc} until the Gloc distance at `kt`
/// drops below `errmax`. Mutates the bath Green's functions in place.
pub fn run_start_window(
    solver: &mut ImpuritySolver,
    gloc: &mut ContourGreen,
    delta: &mut ContourGreen,
    delta_cc: &mut ContourGreen,
    errmax: f64,
    itermax: usize,
) -> StartLog {
    run_start_window_probe(
        solver,
        gloc,
        delta,
        delta_cc,
        errmax,
        itermax,
        |_, _, _, _| {},
    )
}

/// `run_start_window` with a per-iteration probe hook, called after
/// the bath update of every iteration (component verification
/// against the golden dump).
#[allow(clippy::type_complexity)]
pub fn run_start_window_probe<F>(
    solver: &mut ImpuritySolver,
    gloc: &mut ContourGreen,
    delta: &mut ContourGreen,
    delta_cc: &mut ContourGreen,
    errmax: f64,
    itermax: usize,
    mut probe: F,
) -> StartLog
where
    F: FnMut(i64, &ImpuritySolver, &ContourGreen, &ContourGreen),
{
    assert_eq!(
        solver.hs.norb, 1,
        "run_start_window*: single-band driver; use run_*_multi for norb > 1"
    );
    set_xca_hyb_tolerance(solver, errmax);
    solver.set_t0();
    let kt = solver.kt as i64;
    let verts = get_gf_verts(solver);
    let mut gtmp = ContourGreen::new(
        &Contour::new(
            solver.nt as i64,
            solver.ntau as i64,
            1,
            1,
            solver.nt as f64 * solver.h,
            solver.beta,
        ),
        Sign::Fermi,
        Complex::ZERO,
    );
    let mut log = StartLog::default();
    let prog = crate::progress::Progress::new("dmft start", itermax);
    for iter in 1..=itermax {
        let pp_ints = get_pp_ints(delta, delta_cc, solver);
        solver.pp_step(kt, &pp_ints);
        // blueprint semantics: the OCA gf reads the hybridization through
        // REFERENCES, so spgf(n) sees the Delta rows 0..n-1 already updated
        // within this loop (invisible for order 1, load-bearing for OCA)
        for n in 0..=kt {
            let pp_ints = get_pp_ints(delta, delta_cc, solver);
            let gf = solver.get_spgf(&verts, n, &pp_ints).remove(0);
            set_gloc_row(gloc, &gf);
            let ts = timestep_at(gloc, n);
            set_timestep_at(delta, &ts);
            set_bwd_from_fwd_tstp(n, delta_cc, delta);
        }
        let err = gtmp.distance_at(gloc, kt);
        prog.step(iter, &format!("err={err:.3e}"));
        let ts = timestep_at(gloc, kt);
        set_timestep_at(&mut gtmp, &ts);
        log.start_lines.push(start_iter_line(iter, err));
        // first argument is the DMFT iteration index (1-based), so
        // probes can capture per-iteration states (blueprint timing:
        // end of the iteration body, after the bath update)
        probe(iter as i64, solver, delta, delta_cc);
        if err < errmax {
            log.converged = true;
            break;
        }
    }
    log
}

/// Real-time stage of the driver (blueprint REALTIME block): per
/// timestep `extrapolate_timestep(tstp - 1)`, `iter_rtime` iterations
/// {pp_step -> spgf -> bath update}, then the local observables.
/// Returns the `tstp:  N` lines and the `obs: ...` lines. The probe
/// hook fires after the last iteration of each timestep (component
/// verification against the golden dump).
pub fn run_realtime<F>(
    solver: &mut ImpuritySolver,
    gloc: &mut ContourGreen,
    delta: &mut ContourGreen,
    delta_cc: &mut ContourGreen,
    iter_rtime: usize,
    from: i64,
    to: i64,
    mut probe: F,
) -> (Vec<String>, Vec<String>)
where
    F: FnMut(i64, &ImpuritySolver, &ContourGreen, &ContourGreen),
{
    assert_eq!(
        solver.hs.norb, 1,
        "run_realtime: single-band driver; use run_realtime_multi for norb > 1"
    );
    let verts = get_gf_verts(solver);
    let mut tstp_lines = Vec::new();
    let mut obs_lines = Vec::new();
    let prog = crate::progress::Progress::new("dmft rt", (to - from + 1).max(0) as usize);
    for tstp in from..=to {
        solver.extrapolate_timestep(tstp - 1);
        for _ in 1..=iter_rtime {
            let pp_ints = get_pp_ints(delta, delta_cc, solver);
            solver.pp_step(tstp, &pp_ints);
            let gf = solver.get_spgf(&verts, tstp, &pp_ints);
            set_gloc_row(gloc, &gf[0]);
            let ts = timestep_at(gloc, tstp);
            set_timestep_at(delta, &ts);
            set_bwd_from_fwd_tstp(tstp, delta_cc, delta);
        }
        solver.update_density_matrix(tstp);
        let obs = update_exp_vals(solver, tstp);
        probe(tstp, solver, delta, delta_cc);
        tstp_lines.push(tstp_line(tstp as usize));
        obs_lines.push(obs_line(
            tstp as usize,
            tstp as f64 * solver.h,
            obs.n_up,
            obs.n_dn,
            obs.docc,
        ));
        prog.step((tstp - from + 1) as usize, "");
    }
    (tstp_lines, obs_lines)
}

// ------------------------------------------------------------------
// IPT driver (P6, blueprint arXiv:1306.0307v2 Sec. III/V): the bare
// second-order impurity solve is explicit in G0, so each DMFT stage
// iterates {bath update from Bethe self-consistency; Weiss solve;
// sunset self-energy; impurity solve} without an inner impurity
// fixed point.
// ------------------------------------------------------------------

/// IPT equilibrium (Matsubara) DMFT loop. Returns the per-iteration
/// error log lines.
pub fn run_equilibrium_ipt(
    solver: &mut IptSolver,
    mixing: f64,
    errmax: f64,
    itermax: usize,
) -> Vec<String> {
    let mut log = Vec::new();
    for iter in 1..=itermax {
        solver.solve_g0_mat();
        solver.solve_g_mat();
        let err = solver.mix_bath_mat(mixing);
        log.push(format!("iter: {iter} err: {}", crate::io::fmt_g6(err)));
        if err < errmax {
            break;
        }
    }
    log
}

/// IPT start window (`tstp = 0..=kt`): seeded with the Matsubara
/// `t0` rows, iterate the window to self-consistency.
pub fn run_start_ipt(solver: &mut IptSolver, errmax: f64, itermax: usize) -> Vec<String> {
    kadanoffbaym::equilibrium::from_mat(&mut solver.g_up);
    kadanoffbaym::equilibrium::from_mat(&mut solver.g_dn);
    kadanoffbaym::equilibrium::from_mat(&mut solver.g0_up);
    kadanoffbaym::equilibrium::from_mat(&mut solver.g0_dn);
    let kt = solver.kt as i64;
    let mut log = Vec::new();
    for iter in 1..=itermax {
        for n in 0..=kt {
            solver.update_bath_row(n);
        }
        solver.solve_start_rows();
        let mut err = 0.0f64;
        for n in 0..=kt {
            err = err.max(solver.row_selfconsistency_error(n));
        }
        log.push(format!("iter: {iter} err: {}", crate::io::fmt_g6(err)));
        if err < errmax {
            break;
        }
    }
    log
}

/// IPT real-time sweep `from..=to`: polynomial extrapolation of the
/// impurity rows as the predictor, then `iter_rtime` DMFT
/// iterations per step, then the observation hook.
pub fn run_realtime_ipt<F>(
    solver: &mut IptSolver,
    iter_rtime: usize,
    from: i64,
    to: i64,
    mut obs: F,
) where
    F: FnMut(i64, &IptSolver),
{
    let kt = solver.kt as i64;
    let integ = Integrator::new(kt);
    for tstp in from..=to {
        // predictor: extrapolate row `tstp` of G and G0 (KB fills row
        // n + 1, hence the tstp - 1 argument); the G0 rows keep the
        // Hartree density `n0(tst)` and thus H(tst) continuous
        kadanoffbaym::math::extrapolate_timestep(tstp - 1, &mut solver.g_up, &integ);
        kadanoffbaym::math::extrapolate_timestep(tstp - 1, &mut solver.g_dn, &integ);
        kadanoffbaym::math::extrapolate_timestep(tstp - 1, &mut solver.g0_up, &integ);
        kadanoffbaym::math::extrapolate_timestep(tstp - 1, &mut solver.g0_dn, &integ);
        for _ in 0..iter_rtime {
            solver.update_bath_row(tstp);
            solver.solve_step_rows(tstp);
            if solver.row_selfconsistency_error(tstp) < 1e-7 {
                break;
            }
        }
        obs(tstp, solver);
    }
}

// ------------------------------------------------------------------
// multi-channel (two-band) driver, P7: mirrors the single-band loops
// with per spin-orbital Gloc/Delta/Delta_cc channels (blueprint
// two_band_hubbard_bethe.cpp). Channel order is the C++ Gloc order
// (o1up, o1do, o2up, o2do), i.e. channel = 2 * orb + spin. The
// hopping is a constant `t_hop` (Delta = t_hop^2 Gloc).
// ------------------------------------------------------------------

/// Eight hybridization entries of the two-band problem (4 forward +
/// 4 backward), one per spin-orbital channel.
pub fn get_pp_ints_multi<'a>(
    deltas: &'a [ContourGreen],
    deltas_cc: &'a [ContourGreen],
    solver: &ImpuritySolver,
) -> Vec<Hybridization<'a>> {
    let hs = &solver.hs;
    let norb = hs.norb;
    let mut out = Vec::with_capacity(4 * norb);
    for orb in 0..norb {
        for spin in 0..2 {
            let c = 2 * orb + spin;
            let cre = hs.flavor(orb, spin, true);
            let ann = hs.flavor(orb, spin, false);
            out.push(Hybridization {
                delta: &deltas[c],
                op_cre_fl: cre,
                op_ann_fl: ann,
                fermion: true,
                backward: false,
            });
            out.push(Hybridization {
                delta: &deltas_cc[c],
                op_cre_fl: ann,
                op_ann_fl: cre,
                fermion: true,
                backward: true,
            });
        }
    }
    out
}

/// The spin-orbital Green's-function vertices in channel order
/// (`2 * orb + spin`): two for the single-band AFM case, four for
/// the two-band case.
pub fn get_gf_verts_multi(solver: &ImpuritySolver) -> Vec<GfVertex> {
    let hs = &solver.hs;
    let mut out = Vec::with_capacity(2 * hs.norb);
    for orb in 0..hs.norb {
        for spin in 0..2 {
            out.push(GfVertex {
                op_ann_fl: hs.flavor(orb, spin, false),
                op_cre_fl: hs.flavor(orb, spin, true),
            });
        }
    }
    out
}

/// Validate a multi-band bath channel map: exactly `2 * norb`
/// entries, each a valid channel index.
fn check_bath_map(solver: &ImpuritySolver, bath_map: &[usize], nchan: usize) {
    assert_eq!(
        nchan,
        2 * solver.hs.norb,
        "multi driver: expected 2*norb bath channels"
    );
    assert_eq!(
        bath_map.len(),
        nchan,
        "bath_map must have 2*norb entries (one per spin-orbital channel)"
    );
    assert!(
        bath_map.iter().all(|&c| c < nchan),
        "bath_map index out of range (nchan = {nchan})"
    );
}

/// Two-band equilibrium (Matsubara) DMFT loop; per-channel linear
/// mixing of Gloc, convergence measured on channel 0 (blueprint
/// `distance_norm2(-1, gtmp, Gloc.o1up)`).
pub fn run_equilibrium_multi(
    solver: &mut ImpuritySolver,
    tvec: &[f64],
    // bath channel map: `delta[c] = t_hop^2 gloc[bath_map[c]]`
    // (identity for the paramagnetic case, `[1, 0]` for the AFM
    // cross Bethe self-consistency)
    bath_map: &[usize],
    linear_mixing: f64,
    errmax: f64,
    itermax: usize,
) -> (
    EquilibriumLog,
    Vec<ContourGreen>,
    Vec<ContourGreen>,
    Vec<ContourGreen>,
) {
    set_xca_hyb_tolerance(solver, errmax);
    let nt = solver.nt;
    let ntau = solver.ntau;
    let contour = Contour::new(
        nt as i64,
        ntau as i64,
        1,
        1,
        nt as f64 * solver.h,
        solver.beta,
    );
    let mk = || ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let nchan = 2 * solver.hs.norb;
    check_bath_map(solver, bath_map, nchan);
    let mut gloc = (0..nchan).map(|_| mk()).collect::<Vec<_>>();
    let mut delta = (0..nchan).map(|_| mk()).collect::<Vec<_>>();
    let mut delta_cc = (0..nchan).map(|_| mk()).collect::<Vec<_>>();
    // per-channel convergence references (a shared reference would
    // leak the cross-channel distance into the AFM error)
    let mut gtmps: Vec<ContourGreen> = (0..nchan).map(|_| mk()).collect();

    let mut log = EquilibriumLog::default();
    log.atomic_line = solver.solve_atomic();
    let verts = get_gf_verts_multi(solver);
    let tsq = Complex::new(tvec[0] * tvec[0], 0.0);

    let prog = crate::progress::Progress::new("dmft eq", itermax);
    let mut converged = false;
    for iter in 1..=itermax {
        let pp_ints = get_pp_ints_multi(&delta, &delta_cc, solver);
        if let Some(line) = solver.pp_step(MATSUBARA, &pp_ints) {
            log.dens_lines.push(line);
        }
        let g_new = solver.get_spgf_mat(&verts, &pp_ints);
        for c in 0..nchan {
            for m in 0..=ntau {
                let old = gloc[c].mat.block(m)[0];
                let mixed = Complex::new(linear_mixing, 0.0) * old
                    + Complex::new(1.0 - linear_mixing, 0.0) * g_new[c][m];
                gloc[c].mat.block_mut(m)[0] = mixed;
                delta[c].mat.block_mut(m)[0] = tsq * gloc[bath_map[c]].mat.block(m)[0];
            }
            set_bwd_from_fwd_mat(&mut delta_cc[c], &delta[c]);
        }
        // blueprint `distance_norm2(-1, gtmp, Gloc.o1up)`: the channel-0
        // distance only, the same criterion as the START window below
        // (the channels differ once Bz or delta lifts the degeneracy)
        let err = gtmps[0].distance_at(&gloc[0], MATSUBARA);
        prog.step(iter, &format!("err={err:.3e} nchan={nchan}"));
        for c in 0..nchan {
            for m in 0..=ntau {
                let v = gloc[c].mat.block(m)[0];
                gtmps[c].mat.block_mut(m)[0] = v;
            }
        }
        log.iter_lines.push(iter_line(iter, err));
        if err < errmax {
            converged = true;
            break;
        }
    }
    solver.update_density_matrix(MATSUBARA);
    log.converged = converged;
    (log, gloc, delta, delta_cc)
}

/// DLR-native equilibrium DMFT for `Solver::Xca` (single band): the
/// loop of [`run_equilibrium_multi`] with the lattice Dyson step
/// `Delta_c = t^2 Gloc[bath_map[c]]` and the linear mixing done on the DLR
/// coefficients of the Green's functions, which need no imaginary-time
/// grid and no fit of the bath (the coefficients of
/// `G(tau) = sum_k g_k K(tau, om_k)` are those of
/// `G(i nu) = sum_k g_k / (i nu - om_k)`); the bath is compressed as in
/// [`crate::solver::ImpuritySolver::pp_step`]. The impurity is solved on
/// the DLR basis of the engine; its last solution is written back into the
/// solver (propagator, self-energy, `pp_mu`, density matrix) and the
/// channel Green's functions `Gloc`, `Delta`, `Delta_cc` are returned on
/// the solver's imaginary-time grid, as [`run_equilibrium_multi`] returns
/// them, for [`run_start_window_multi`]. The grid must resolve the basis
/// of the engine, `ntau >= beta xca_w_max`.
pub fn run_equilibrium_xca_native(
    solver: &mut ImpuritySolver,
    tvec: &[f64],
    bath_map: &[usize],
    linear_mixing: f64,
    errmax: f64,
    itermax: usize,
) -> (
    EquilibriumLog,
    Vec<ContourGreen>,
    Vec<ContourGreen>,
    Vec<ContourGreen>,
) {
    assert_eq!(
        solver.solver,
        Solver::Xca,
        "run_equilibrium_xca_native: Solver::Xca"
    );
    assert_eq!(
        solver.hs.norb, 1,
        "run_equilibrium_xca_native: single-band driver"
    );
    assert!(
        solver.boson.is_none(),
        "run_equilibrium_xca_native: bosonic baths go through run_equilibrium_multi"
    );
    assert!(itermax >= 1, "itermax must be >= 1");
    let nchan = 2;
    check_bath_map(solver, bath_map, nchan);
    set_xca_hyb_tolerance(solver, errmax);
    let (nt, ntau, beta, h) = (solver.nt, solver.ntau, solver.beta, solver.h);
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mk = || ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut gloc = (0..nchan).map(|_| mk()).collect::<Vec<_>>();
    let mut delta = (0..nchan).map(|_| mk()).collect::<Vec<_>>();
    let mut delta_cc = (0..nchan).map(|_| mk()).collect::<Vec<_>>();

    let mut log = EquilibriumLog::default();
    log.atomic_line = solver.solve_atomic();
    let tsq = tvec[0] * tvec[0];

    let engine = solver.xca.as_mut().expect("Solver::Xca without its engine");
    let (ntau_engine, lambda) = (engine.ntau, engine.itops.lambda);
    if (ntau_engine as f64) < lambda {
        panic!(
            "run_equilibrium_xca_native: {ntau_engine} imaginary-time points do not resolve the DLR basis of Lambda = beta w_max = {lambda}: raise ntau to at least {} or lower xca_w_max",
            lambda.ceil() as usize
        );
    }
    if let Some(hint) = engine.level_hint() {
        eprintln!("xca: {hint}");
    }
    let (r, n) = (engine.itops.r, engine.model.fock.n);
    let dlr_poles: Vec<f64> = engine.itops.rf.iter().map(|&w| w / beta).collect();
    let compression = engine
        .hyb_tol
        .filter(|_| engine.order > 1)
        .map(|tol| (tol, 4));
    let sample_points = compression.as_ref().map(|_| {
        compress::sample_points(&grid::dlr_if(engine.itops.lambda, &engine.itops.rf), beta)
    });
    // the bath starts empty (like `run_equilibrium_multi`): one `n x n`
    // matrix of coefficients per DLR pole, diagonal in the channels
    let mut coeffs: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; n * n]; r];
    // mixed local Green's functions, coefficients `r x nchan`
    let mut g_coefs = vec![Complex::ZERO; r * nchan];
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let mut previous: Vec<Complex> = vec![Complex::ZERO; ntau + 1];
    let mut converged = false;
    let prog = crate::progress::Progress::new("dmft eq (DLR)", itermax);
    for iter in 1..=itermax {
        let full = SumOfPoles::new(dlr_poles.clone(), coeffs.clone(), n);
        let (bath_poles, bath) = match compression {
            Some((tol, steps)) => {
                match compress::compress(
                    &full,
                    &sample_points.as_ref().expect("sample points"),
                    beta,
                    tol,
                    steps,
                ) {
                    Ok(compressed) => (compressed.sop.poles, compressed.sop.residues),
                    Err(_) => (full.poles, full.residues),
                }
            }
            None => (full.poles, full.residues),
        };
        let mut dlr = DlrSolver::new(
            &engine.itops,
            &engine.model.fock,
            &engine.model.h_loc,
            &bath_poles,
            &bath,
            engine.order,
        )
        .unwrap_or_else(|e| panic!("run_equilibrium_xca_native: {e}"));
        dlr.tol = engine.tol;
        dlr.maxiter = engine.maxiter;
        dlr.normalization = engine.normalization;
        let sc = dlr
            .solve()
            .unwrap_or_else(|e| panic!("run_equilibrium_xca_native: {e}"));
        let g_tau = dlr
            .green_function(&sc)
            .unwrap_or_else(|e| panic!("run_equilibrium_xca_native: {e}"));
        engine.solution = sc;
        engine.bath = (bath_poles.clone(), bath);
        log.dens_lines
            .push(dens_pp_mu_line(engine.dens(), engine.pp_mu()));
        // the channels' Green's functions `G_cc` on the nodes, then their
        // coefficients, mixed with the previous iteration
        let mut nodes = vec![Complex::ZERO; r * nchan];
        for c in 0..nchan {
            for t in 0..r {
                nodes[t * nchan + c] = g_tau[(t * n + c) * n + c];
            }
        }
        let mut new_coefs = vec![Complex::ZERO; r * nchan];
        engine
            .itops
            .vals2coefs_columns_into(&nodes, nchan, &mut new_coefs);
        for (g, &x) in g_coefs.iter_mut().zip(&new_coefs) {
            *g = Complex::new(linear_mixing, 0.0) * *g + Complex::new(1.0 - linear_mixing, 0.0) * x;
        }
        // on the grid: Gloc, and the convergence of channel 0
        let mut row = vec![Complex::ZERO; nchan];
        let mut err = 0.0f64;
        for (m, &tau) in taus.iter().enumerate() {
            engine
                .itops
                .coefs2eval_columns_into(&g_coefs, nchan, tau, &mut row);
            for c in 0..nchan {
                gloc[c].mat.block_mut(m)[0] = row[c];
            }
            if iter > 1 {
                err = err.max((row[0] - previous[m]).abs());
            }
            previous[m] = row[0];
        }
        // Bethe self-consistency in coefficient space: Delta_c = t^2 Gloc[bath_map[c]]
        let tsq = Complex::new(tsq, 0.0);
        for k in 0..r {
            for c in 0..nchan {
                coeffs[k][c * n + c] = tsq * g_coefs[k * nchan + bath_map[c]];
            }
        }
        for c in 0..nchan {
            for m in 0..=ntau {
                delta[c].mat.block_mut(m)[0] = tsq * gloc[bath_map[c]].mat.block(m)[0];
            }
            set_bwd_from_fwd_mat(&mut delta_cc[c], &delta[c]);
        }
        prog.step(
            iter,
            &format!(
                "err={err:.3e} nchan={nchan} (DLR, {} poles)",
                bath_poles.len()
            ),
        );
        log.iter_lines.push(iter_line(iter, err));
        // the first iteration has nothing to compare with
        if iter > 1 && err < errmax {
            converged = true;
            break;
        }
    }
    let engine = solver.xca.as_mut().expect("Solver::Xca without its engine");
    engine.write_back(&mut solver.pp_g, &mut solver.pp_sigma);
    solver.pp_mu = engine.pp_mu();
    solver.update_density_matrix(MATSUBARA);
    log.converged = converged;
    (log, gloc, delta, delta_cc)
}

/// Two-band START window: `set_t0`, then iterate {pp_step(kt) ->
/// per-channel spgf(0..=kt) -> Gloc/Delta rows -> Delta_cc} until the
/// channel-0 Gloc distance at `kt` drops below `errmax`.
pub fn run_start_window_multi(
    solver: &mut ImpuritySolver,
    tvec: &[f64],
    // bath channel map: `delta[c] = t_hop^2 gloc[bath_map[c]]`
    // (identity for the paramagnetic case, `[1, 0]` for the AFM
    // cross Bethe self-consistency)
    bath_map: &[usize],
    gloc: &mut [ContourGreen],
    delta: &mut [ContourGreen],
    delta_cc: &mut [ContourGreen],
    errmax: f64,
    itermax: usize,
) -> StartLog {
    set_xca_hyb_tolerance(solver, errmax);
    solver.set_t0();
    let kt = solver.kt as i64;
    let verts = get_gf_verts_multi(solver);
    let mut gtmp = ContourGreen::new(
        &Contour::new(
            solver.nt as i64,
            solver.ntau as i64,
            1,
            1,
            solver.nt as f64 * solver.h,
            solver.beta,
        ),
        Sign::Fermi,
        Complex::ZERO,
    );
    let nchan = gloc.len();
    check_bath_map(solver, bath_map, nchan);
    let mut log = StartLog::default();
    let prog = crate::progress::Progress::new("dmft start", itermax);
    for iter in 1..=itermax {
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
                set_delta_row(&mut delta[c], &gloc[src], n, tvec);
                set_bwd_from_fwd_tstp(n, &mut delta_cc[c], &delta[c]);
            }
        }
        let err = gtmp.distance_at(&gloc[0], kt);
        prog.step(iter, &format!("err={err:.3e}"));
        let ts = timestep_at(&gloc[0], kt);
        set_timestep_at(&mut gtmp, &ts);
        log.start_lines.push(start_iter_line(iter, err));
        if err < errmax {
            log.converged = true;
            break;
        }
    }
    log
}

/// Two-band real-time sweep with the multiplet-observable table
/// (`obs: tstp t p13 puu pud pdd p04 n Q`, blueprint
/// two_band_hubbard_bethe.cpp).
pub fn run_realtime_multi<F>(
    solver: &mut ImpuritySolver,
    tvec: &[f64],
    // bath channel map: `delta[c] = t_hop^2 gloc[bath_map[c]]`
    // (identity for the paramagnetic case, `[1, 0]` for the AFM
    // cross Bethe self-consistency)
    bath_map: &[usize],
    gloc: &mut [ContourGreen],
    delta: &mut [ContourGreen],
    delta_cc: &mut [ContourGreen],
    iter_rtime: usize,
    from: i64,
    to: i64,
    mut probe: F,
) -> (Vec<String>, Vec<String>)
where
    F: FnMut(i64, &ImpuritySolver),
{
    let verts = get_gf_verts_multi(solver);
    let nchan = gloc.len();
    check_bath_map(solver, bath_map, nchan);
    let mut tstp_lines = Vec::new();
    let mut obs_lines = Vec::new();
    let prog = crate::progress::Progress::new("dmft rt", (to - from + 1).max(0) as usize);
    for tstp in from..=to {
        solver.extrapolate_timestep(tstp - 1);
        for _ in 1..=iter_rtime {
            let pp_ints = get_pp_ints_multi(delta, delta_cc, solver);
            solver.pp_step(tstp, &pp_ints);
            let gfs = solver.get_spgf(&verts, tstp, &pp_ints);
            for c in 0..nchan {
                set_gloc_row(&mut gloc[c], &gfs[c]);
            }
            for c in 0..nchan {
                let src = bath_map[c];
                set_delta_row(&mut delta[c], &gloc[src], tstp, tvec);
                set_bwd_from_fwd_tstp(tstp, &mut delta_cc[c], &delta[c]);
            }
        }
        solver.update_density_matrix(tstp);
        let line = if solver.hs.norb == 1 {
            // single-band AFM format (blueprint
            // single_band_hubbard_afm_bethe.cpp); m is printed as
            // (n_up - n_dn)/2
            let o = crate::observable::update_exp_vals(solver, tstp);
            format!(
                "obs: {} {} {} {} {} {} {}",
                tstp,
                crate::io::fmt_g6(tstp as f64 * solver.h),
                crate::io::fmt_g6(o.n_up),
                crate::io::fmt_g6(o.n_dn),
                crate::io::fmt_g6(o.docc),
                crate::io::fmt_g6(0.5 * (o.n_up - o.n_dn)),
                crate::io::fmt_g6(o.trace)
            )
        } else if solver.hs.norb == 3 {
            // three-band format: the observable set of the C++
            // update_exp_vals print (three_band_hubbard.hpp); `n` is
            // the total density n1 + n2 + n3
            let obs = crate::observable::update_exp_vals_three_band(solver, tstp);
            format!(
                "obs: {} {} {} {} {} {} {} {}",
                tstp,
                crate::io::fmt_g6(tstp as f64 * solver.h),
                crate::io::fmt_g6(obs.n1 + obs.n2 + obs.n3),
                crate::io::fmt_g6(obs.d1),
                crate::io::fmt_g6(obs.d2),
                crate::io::fmt_g6(obs.d3),
                crate::io::fmt_g6(obs.m),
                crate::io::fmt_g6(obs.q)
            )
        } else {
            let obs = crate::observable::update_exp_vals_two_band(solver, tstp);
            format!(
                "obs: {} {} {} {} {} {} {} {} {}",
                tstp,
                crate::io::fmt_g6(tstp as f64 * solver.h),
                crate::io::fmt_g6(obs.p13),
                crate::io::fmt_g6(obs.puu),
                crate::io::fmt_g6(obs.pud),
                crate::io::fmt_g6(obs.pdd),
                crate::io::fmt_g6(obs.p04),
                crate::io::fmt_g6(obs.n1 + obs.n2),
                crate::io::fmt_g6(obs.q)
            )
        };
        probe(tstp, solver);
        tstp_lines.push(tstp_line(tstp as usize));
        obs_lines.push(line);
        prog.step((tstp - from + 1) as usize, "");
    }
    (tstp_lines, obs_lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamilton::LocalHamiltonian::SingleBand;
    use crate::hilbert::{SectorClass, build};
    use crate::solver::XcaSettings;
    use crate::xca_dlr::imtime::ImTimeOps;
    use crate::xca_dlr::sectors::FockSpace;
    use crate::xca_dlr::{dmft::BetheDmft, testdata};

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

    /// The DLR-native driver against the DMFT driver of `xca_dlr`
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
            "native driver vs the xca_dlr driver ({} DMFT iterations): max |G difference| = {dev:e}",
            sol.iterations
        );
        assert!(dev <= 1e-9, "{dev:e}");
    }
}
