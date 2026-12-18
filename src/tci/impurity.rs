// Project : nQIST
// File    : src/tci/impurity.rs
// Purpose : the chains and the rings behind `Solver::Tci`: the steps of
//           the impurity solver of nQIST with the self-energy and the
//           Green's functions of the skeletons instead of its kernels.

use std::num::NonZeroUsize;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, GreenTimeStep, MATSUBARA, Sign};

use super::contour::{Path, Stored};
use super::green::Green;
use super::integrand::{Line, Operator, Pair, State};
use super::options::TciError;
use super::solver::{rows, self_energies, write_rows};
use super::weights::{StartUp, Weights};
use crate::ppsc::nca::{BosonBath, GfVertex, Hybridization};
use crate::solver::ImpuritySolver;

/// Reports an error of the integrals as the end of the step of
/// `Solver::Tci` that met it.
fn stop(error: TciError) -> ! {
    panic!("Solver::Tci: {error:?}")
}

/// The order of the solver as the chains and the rings take it.
fn order(solver: &ImpuritySolver) -> NonZeroUsize {
    NonZeroUsize::new(solver.order).expect("Solver::Tci needs the order 1 or 2")
}

/// The hybridization channels of `pp_ints` and the boson bath as the
/// lines of the chains and the rings: one line per forward fermion
/// channel and, for a bosonic bath, its free propagator with the
/// diagonal vertex blocks; the enumeration covers both directions of
/// every line.
fn lines<'a>(pp_ints: &[Hybridization<'a>], boson: Option<&'a BosonBath>) -> Vec<Line<'a>> {
    let mut out: Vec<Line<'a>> = pp_ints
        .iter()
        .filter(|h| h.fermion && !h.backward)
        .map(|h| Line {
            bath: h.delta,
            ann: Operator::Flavor(h.op_ann_fl),
            cre: Operator::Flavor(h.op_cre_fl),
            fermion: true,
        })
        .collect();
    if let Some(bath) = boson {
        out.push(Line {
            bath: &bath.d0,
            ann: Operator::Diag(&bath.blocks),
            cre: Operator::Diag(&bath.blocks),
            fermion: false,
        });
    }
    out
}

/// The propagators of `solver` as the chains and the rings read them.
fn state(solver: &ImpuritySolver) -> State<'_> {
    State {
        hs: &solver.hs,
        propagators: (0..solver.hs.ns())
            .map(|s| &solver.pp_g[s] as &dyn Stored)
            .collect(),
        path: Path::new(solver.nt, solver.ntau),
    }
}

/// The rings of the Green's functions of the vertices `verts` on the
/// `state` of `solver`, by the rule of the grid, with the rows of the
/// reference kernel over the intervals up to the window.
fn rings<'a, 'p, 'l>(
    solver: &ImpuritySolver,
    state: &'a State<'p>,
    verts: &[GfVertex],
    lines: &'a [Line<'l>],
) -> Green<'a, 'p, 'l> {
    let ntau = solver.ntau;
    Green {
        state,
        lines,
        pairs: verts
            .iter()
            .map(|v| Pair {
                ann: v.op_ann_fl,
                cre: v.op_cre_fl,
            })
            .collect(),
        weights: Weights::new(solver.kt, solver.nt.max(ntau)),
        start: StartUp::new(solver.kt),
        steps: (solver.beta / ntau as f64, solver.h),
    }
}

/// The step of the self-energy of `Solver::Tci` at `tstp`: on the
/// Matsubara axis the self-energy of every sector on every point of the
/// imaginary axis by the chains of the orders `1..=order`, the integrals
/// of Form S, written into `pp_sigma`; at a real time `tstp` the row
/// `tstp` of every sector by the rule of the grid on every stretch of
/// the real times, the rows beyond the first order. An integral that
/// fails ends the step with a panic that names the solver family.
pub(crate) fn update_sigma(solver: &mut ImpuritySolver, tstp: i64, pp_ints: &[Hybridization<'_>]) {
    let order = order(solver);
    if tstp == MATSUBARA {
        let energies = {
            let lines = lines(pp_ints, solver.boson.as_ref());
            self_energies(solver, &lines, order, &solver.tci_options).unwrap_or_else(|e| stop(e))
        };
        for (s, sector) in energies.iter().enumerate() {
            for (m, block) in sector.iter().enumerate() {
                for (z, value) in solver.pp_sigma[s]
                    .mat
                    .block_mut(m)
                    .iter_mut()
                    .zip(block.raw())
                {
                    *z = *value;
                }
            }
        }
    } else {
        let n = tstp as usize;
        let the_rows = {
            let lines = lines(pp_ints, solver.boson.as_ref());
            rows(solver, &lines, order, &solver.tci_options, n, n).unwrap_or_else(|e| stop(e))
        };
        write_rows(solver, n, the_rows);
    }
}

/// The Matsubara component of the Green's functions of the vertices
/// `verts` on the propagators of `solver`, as
/// [`ImpuritySolver::get_spgf_mat`] returns it: the rings of the orders
/// `1..=order` from the origin to every point of the imaginary axis.
pub(crate) fn green_matsubara(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    pp_ints: &[Hybridization<'_>],
) -> Vec<Vec<Complex>> {
    let lines = lines(pp_ints, solver.boson.as_ref());
    let state = state(solver);
    let rings = rings(solver, &state, verts, &lines);
    let order = order(solver);
    (0..verts.len())
        .map(|pair| {
            (0..=solver.ntau)
                .map(|m| rings.matsubara(pair, order, m).unwrap_or_else(|e| stop(e)))
                .collect()
        })
        .collect()
}

/// The Green's functions of the vertices `verts` at the real time `tstp`
/// on the propagators of `solver`, as [`ImpuritySolver::get_spgf`]
/// returns it: the rings of the orders `1..=order` by the rule of the
/// grid, the greater and the lesser component between the times
/// `0..=tstp` and the left-mixing one on every point of the imaginary
/// axis, packed as the native kernel packs them: `less(j, n) = G^<(j, n)`
/// and `ret(n, j) = G^>(n, j) + [G^<(j, n)]^dag`, the equal times
/// included.
pub(crate) fn green_time_step(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    tstp: i64,
    pp_ints: &[Hybridization<'_>],
) -> Vec<GreenTimeStep> {
    let (nt, ntau) = (solver.nt, solver.ntau);
    let contour = Contour::new(
        nt as i64,
        ntau as i64,
        1,
        1,
        nt as f64 * solver.h,
        solver.beta,
    );
    let lines = lines(pp_ints, solver.boson.as_ref());
    let state = state(solver);
    let rings = rings(solver, &state, verts, &lines);
    let order = order(solver);
    let n = tstp as usize;
    let mut out: Vec<GreenTimeStep> = verts
        .iter()
        .map(|_| GreenTimeStep::new(&contour, tstp, Sign::Fermi, Complex::ZERO))
        .collect();
    for (pair, g) in out.iter_mut().enumerate() {
        for j in 0..=n {
            let lesser = rings.lesser(pair, order, n, j).unwrap_or_else(|e| stop(e));
            let greater = rings.greater(pair, order, n, j).unwrap_or_else(|e| stop(e));
            let idx = g.less.idx(j as i64, tstp);
            g.less.block_mut(idx)[0] = lesser;
            let idx = g.ret.idx(tstp, j as i64);
            g.ret.block_mut(idx)[0] = greater + lesser.conj();
        }
        for m in 0..=ntau as i64 {
            g.lmix.raw_block_at_mut(0, m)[0] = rings
                .left(pair, order, n, m as usize)
                .unwrap_or_else(|e| stop(e));
        }
    }
    out
}
