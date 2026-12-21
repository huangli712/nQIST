// Project : nQIST
// File    : src/tci/impurity.rs
// Purpose : the chains and the rings behind `Solver::Tci`: the steps of
//           the impurity solver of nQIST with the self-energy and the
//           Green's functions of the skeletons instead of its kernels.

use std::num::NonZeroUsize;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, GreenTimeStep, MATSUBARA, Sign};

use super::contour::{Element, Path, Stored};
use super::green::Green;
use super::integrand::{Line, Operator, Pair, State};
use super::options::TciError;
use super::solver::{rows, self_energies, write_rows};
use super::weights::{StartUp, Weights};
use crate::ppsc::nca::{BosonBath, GfVertex, Hybridization};
use crate::solver::{ImpuritySolver, Solver};

/// Names an error of the integrals as the end of the step of
/// `Solver::Tci` that met it.
fn message(error: TciError) -> String {
    format!("Solver::Tci: {error}")
}

/// The order of the solver as the chains and the rings take it.
fn order(solver: &ImpuritySolver) -> NonZeroUsize {
    NonZeroUsize::new(solver.order).expect("Solver::Tci needs the order 1, 2 or 3")
}

/// A backward channel read as its forward partner: on the imaginary
/// axis `Delta(tau) = -Delta_cc(beta - tau)`, and on the real-time
/// components the inverse of `set_bwd_from_fwd_tstp`. The blocks of a
/// TCI bath line are scalar.
struct BackwardAsForward<'a> {
    bwd: &'a ContourGreen,
}

impl<'a> BackwardAsForward<'a> {
    fn new(bwd: &'a ContourGreen) -> Self {
        Self { bwd }
    }

    fn scalar(at: Element) {
        assert_eq!(
            at,
            Element::SCALAR,
            "BackwardAsForward: the blocks of a TCI bath line are scalar"
        );
    }

    fn ret(&self, t1: usize, t2: usize) -> Complex {
        let v = self.bwd.ret.raw_block_at(t1 as i64, t2 as i64)[0];
        if t1 == t2 { -v } else { v.conj() }
    }

    fn less(&self, t1: usize, t2: usize) -> Complex {
        let v = self.bwd.less.raw_block_at(t1 as i64, t2 as i64)[0];
        if t1 == t2 {
            v + self.ret(t1, t1).conj()
        } else {
            (self.ret(t2, t1) - v).conj()
        }
    }
}

impl Stored for BackwardAsForward<'_> {
    fn greater(&self, at: Element, t1: usize, t2: usize) -> Complex {
        Self::scalar(at);
        if t1 > t2 {
            self.ret(t1, t2) + self.lesser(at, t1, t2)
        } else if t1 == t2 {
            self.ret(t1, t1) + self.lesser(at, t1, t1)
        } else {
            -self.ret(t2, t1).conj() + self.lesser(at, t1, t2)
        }
    }

    fn lesser(&self, at: Element, t1: usize, t2: usize) -> Complex {
        Self::scalar(at);
        if t1 <= t2 {
            self.less(t1, t2)
        } else {
            -self.less(t2, t1).conj()
        }
    }

    fn left(&self, at: Element, t: usize, tau: usize) -> Complex {
        Self::scalar(at);
        self.bwd
            .lmix
            .raw_block_at(t as i64, (self.bwd.ntau - tau) as i64)[0]
            .conj()
    }

    fn right(&self, at: Element, tau: usize, t: usize) -> Complex {
        Self::scalar(at);
        -Complex::new(self.bwd.sign.as_i64() as f64, 0.0)
            * self.bwd.lmix.raw_block_at(t as i64, tau as i64)[0]
    }

    fn matsubara(&self, at: Element, s: usize) -> Complex {
        Self::scalar(at);
        -self.bwd.mat.block(self.bwd.ntau - s)[0]
    }

    fn exchange(&self) -> f64 {
        self.bwd.sign.as_i64() as f64
    }
}

/// The prepared lines of a TCI call, owning the wrappers of backward-only
/// channels while the lines borrow them.
struct PreparedLines<'a> {
    lines: Vec<PreparedLine<'a>>,
}

enum BathStore<'a> {
    Borrowed(&'a dyn Stored),
    Owned(Box<dyn Stored + 'a>),
}

struct PreparedLine<'a> {
    bath: BathStore<'a>,
    ann: Operator<'a>,
    cre: Operator<'a>,
    fermion: bool,
}

impl<'a> PreparedLines<'a> {
    fn as_lines(&self) -> Vec<Line<'_>> {
        self.lines
            .iter()
            .map(|line| {
                let bath: &dyn Stored = match &line.bath {
                    BathStore::Borrowed(stored) => *stored,
                    BathStore::Owned(stored) => stored.as_ref(),
                };
                Line {
                    bath,
                    ann: line.ann,
                    cre: line.cre,
                    fermion: line.fermion,
                }
            })
            .collect()
    }
}

/// The hybridization channels of `pp_ints` and the boson bath as the
/// lines of the chains and the rings, with the forward/backward
/// convention of `Solver::Xca`: bosonic `pp_ints` are rejected, backward
/// fermion channels are checked against their forward partners
/// (`Delta_cc(tau) = -Delta(beta - tau)`) and reconstructed when no
/// forward channel is present; the bosonic `d0_cc` is checked against
/// the periodic mirror of `d0`. The enumeration covers both directions
/// of every line.
fn prepare_lines<'a>(
    ntau: usize,
    pp_ints: &[Hybridization<'a>],
    boson: Option<&'a BosonBath>,
) -> Result<PreparedLines<'a>, TciError> {
    let mut forward: Vec<(usize, usize, &ContourGreen)> = Vec::new();
    let mut backward: Vec<(usize, usize, &ContourGreen)> = Vec::new();
    for h in pp_ints {
        if !h.fermion {
            return Err(TciError::BadInput(
                "a bosonic hybridization channel in pp_ints; pass the bosonic bath through set_boson_bath"
                    .to_string(),
            ));
        }
        if h.delta.ntau != ntau {
            return Err(TciError::BadInput(format!(
                "a hybridization channel on {} imaginary-time points, the solver has {ntau}",
                h.delta.ntau
            )));
        }
        if h.backward {
            backward.push((h.op_cre_fl, h.op_ann_fl, h.delta));
        } else {
            forward.push((h.op_ann_fl, h.op_cre_fl, h.delta));
        }
    }
    const BACKWARD_TOL: f64 = 1e-8;
    for &(ann, cre, bwd) in &backward {
        if let Some(&(_, _, fwd)) = forward.iter().find(|&&(a, c, _)| a == ann && c == cre) {
            let scale = (0..=ntau)
                .map(|m| fwd.mat.block(m)[0].abs())
                .fold(0.0f64, f64::max);
            let worst = (0..=ntau)
                .map(|m| (fwd.mat.block(m)[0] + bwd.mat.block(ntau - m)[0]).abs())
                .fold(0.0f64, f64::max);
            if worst > BACKWARD_TOL * scale {
                return Err(TciError::BadInput(format!(
                    "the backward channel ({ann}, {cre}) violates Delta_cc(tau) = -Delta(beta - tau) by {worst:e}"
                )));
            }
        }
    }
    if let Some(bath) = boson {
        if bath.d0.ntau != ntau || bath.d0_cc.ntau != ntau {
            return Err(TciError::BadInput(format!(
                "the bosonic propagators are on {} and {} imaginary-time points, the solver has {ntau}",
                bath.d0.ntau, bath.d0_cc.ntau
            )));
        }
        let fwd = &bath.d0;
        let bwd = &bath.d0_cc;
        let scale = (0..=ntau)
            .map(|m| fwd.mat.block(m)[0].abs())
            .fold(0.0f64, f64::max);
        let worst = (0..=ntau)
            .map(|m| (bwd.mat.block(m)[0] - fwd.mat.block(ntau - m)[0]).abs())
            .fold(0.0f64, f64::max);
        if worst > BACKWARD_TOL * scale {
            return Err(TciError::BadInput(format!(
                "the bosonic d0_cc violates d0_cc(tau) = d0(beta - tau) by {worst:e}"
            )));
        }
    }
    let mut lines = PreparedLines { lines: Vec::new() };
    for &(ann, cre, fwd) in &forward {
        lines.lines.push(PreparedLine {
            bath: BathStore::Borrowed(fwd),
            ann: Operator::Flavor(ann),
            cre: Operator::Flavor(cre),
            fermion: true,
        });
    }
    for &(ann, cre, bwd) in &backward {
        if !forward.iter().any(|&(a, c, _)| a == ann && c == cre) {
            lines.lines.push(PreparedLine {
                bath: BathStore::Owned(Box::new(BackwardAsForward::new(bwd))),
                ann: Operator::Flavor(ann),
                cre: Operator::Flavor(cre),
                fermion: true,
            });
        }
    }
    if let Some(bath) = boson {
        lines.lines.push(PreparedLine {
            bath: BathStore::Borrowed(&bath.d0),
            ann: Operator::Diag(&bath.blocks),
            cre: Operator::Diag(&bath.blocks),
            fermion: false,
        });
    }
    Ok(lines)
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
    let window = solver.tci_realtime.window.unwrap_or(solver.kt);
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
        weights: Weights::new(window, solver.nt.max(ntau)),
        start: StartUp::new(window),
        steps: (solver.beta / ntau as f64, solver.h),
    }
}

/// The step of the self-energy of `Solver::Tci` at `tstp`: on the
/// Matsubara axis the self-energy of every sector on every point of the
/// imaginary axis by the chains of the orders `1..=order`, the second
/// order by the integrals of Form S and the third along the chain over
/// the grid, written into `pp_sigma`; at a real time `tstp` the row
/// `tstp` of every sector by the rule of the grid on every stretch of
/// the real times, the rows beyond the first order. An integral that
/// fails returns an error that names the solver family.
pub(crate) fn try_update_sigma_typed(
    solver: &mut ImpuritySolver,
    tstp: i64,
    pp_ints: &[Hybridization<'_>],
) -> Result<(), TciError> {
    if tstp != MATSUBARA && tstp < 0 {
        return Err(TciError::BadInput(format!(
            "Solver::Tci: the self-energy step {tstp} is not on the real-time axis"
        )));
    }
    let order = order(solver);
    if tstp == MATSUBARA {
        let energies = {
            let prepared = prepare_lines(solver.ntau, pp_ints, solver.boson.as_ref())?;
            let lines = prepared.as_lines();
            self_energies(solver, &lines, order, &solver.tci_options)?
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
            let prepared = prepare_lines(solver.ntau, pp_ints, solver.boson.as_ref())?;
            let lines = prepared.as_lines();
            rows(solver, &lines, order, &solver.tci_options, n, n)?
        };
        write_rows(solver, n, the_rows);
    }
    Ok(())
}

/// [`try_update_sigma_typed`] with the error of the solver family
/// formatted for the string-returning solver API.
pub(crate) fn try_update_sigma(
    solver: &mut ImpuritySolver,
    tstp: i64,
    pp_ints: &[Hybridization<'_>],
) -> Result<(), String> {
    try_update_sigma_typed(solver, tstp, pp_ints).map_err(message)
}

/// The step of the self-energy of `Solver::Tci` at `tstp`, panicking on
/// an error of [`Self::try_update_sigma`].
pub(crate) fn update_sigma(solver: &mut ImpuritySolver, tstp: i64, pp_ints: &[Hybridization<'_>]) {
    try_update_sigma(solver, tstp, pp_ints).unwrap_or_else(|e| panic!("{e}"));
}

/// The Matsubara component of the Green's functions of the vertices
/// `verts` on the propagators of `solver`, as
/// [`ImpuritySolver::get_spgf_mat`] returns it: the rings of the orders
/// `1..=order` from the origin to every point of the imaginary axis.
pub(crate) fn try_green_matsubara_typed(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    pp_ints: &[Hybridization<'_>],
) -> Result<Vec<Vec<Complex>>, TciError> {
    let prepared = prepare_lines(solver.ntau, pp_ints, solver.boson.as_ref())?;
    let lines = prepared.as_lines();
    let state = state(solver);
    let rings = rings(solver, &state, verts, &lines);
    let order = order(solver);
    if order.get() < 3 {
        solver.tci_report.borrow_mut().record_grid(order.get());
    }
    (0..verts.len())
        .map(|pair| {
            (0..=solver.ntau)
                .map(|m| {
                    if order.get() >= 3 {
                        rings.matsubara_forms(
                            pair,
                            order,
                            m,
                            &solver.tci_options,
                            &solver.tci_fit,
                            &solver.tci_report,
                        )
                    } else {
                        rings.matsubara(pair, order, m)
                    }
                })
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
pub(crate) fn try_green_time_step_typed(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    tstp: i64,
    pp_ints: &[Hybridization<'_>],
) -> Result<Vec<GreenTimeStep>, TciError> {
    if tstp < 0 {
        return Err(TciError::BadInput(format!(
            "Solver::Tci: the Green's function step {tstp} is not on the real-time axis"
        )));
    }
    let (nt, ntau) = (solver.nt, solver.ntau);
    let contour = Contour::new(
        nt as i64,
        ntau as i64,
        1,
        1,
        nt as f64 * solver.h,
        solver.beta,
    );
    let prepared = prepare_lines(solver.ntau, pp_ints, solver.boson.as_ref())?;
    let lines = prepared.as_lines();
    let state = state(solver);
    let rings = rings(solver, &state, verts, &lines);
    let order = order(solver);
    let n = tstp as usize;
    if order.get() < 3 {
        solver.tci_report.borrow_mut().record_grid(order.get());
    }
    let mut out: Vec<GreenTimeStep> = verts
        .iter()
        .map(|_| GreenTimeStep::new(&contour, tstp, Sign::Fermi, Complex::ZERO))
        .collect();
    for (pair, g) in out.iter_mut().enumerate() {
        for j in 0..=n {
            let (lesser, greater) = if order.get() >= 3 {
                (
                    rings.lesser_forms(
                        pair,
                        order,
                        n,
                        j,
                        &solver.tci_options,
                        &solver.tci_fit,
                        &solver.tci_report,
                    )?,
                    rings.greater_forms(
                        pair,
                        order,
                        n,
                        j,
                        &solver.tci_options,
                        &solver.tci_fit,
                        &solver.tci_report,
                    )?,
                )
            } else {
                (
                    rings.lesser(pair, order, n, j)?,
                    rings.greater(pair, order, n, j)?,
                )
            };
            let idx = g.less.idx(j as i64, tstp);
            g.less.block_mut(idx)[0] = lesser;
            let idx = g.ret.idx(tstp, j as i64);
            g.ret.block_mut(idx)[0] = greater + lesser.conj();
        }
        for m in 0..=ntau as i64 {
            g.lmix.raw_block_at_mut(0, m)[0] = if order.get() >= 3 {
                rings.left_forms(
                    pair,
                    order,
                    n,
                    m as usize,
                    &solver.tci_options,
                    &solver.tci_fit,
                    &solver.tci_report,
                )?
            } else {
                rings.left(pair, order, n, m as usize)?
            };
        }
    }
    Ok(out)
}

/// [`try_green_time_step_typed`] with the error of the solver family
/// formatted for the string-returning solver API.
pub(crate) fn try_green_time_step(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    tstp: i64,
    pp_ints: &[Hybridization<'_>],
) -> Result<Vec<GreenTimeStep>, String> {
    try_green_time_step_typed(solver, verts, tstp, pp_ints).map_err(message)
}

/// The Green's functions of the vertices `verts` of `Solver::Tci` at
/// the real time `tstp`, panicking on an error of
/// [`Self::try_green_time_step`].
pub(crate) fn green_time_step(
    solver: &ImpuritySolver,
    verts: &[GfVertex],
    tstp: i64,
    pp_ints: &[Hybridization<'_>],
) -> Vec<GreenTimeStep> {
    try_green_time_step(solver, verts, tstp, pp_ints).unwrap_or_else(|e| panic!("{e}"))
}

impl ImpuritySolver {
    /// The step of the self-energy of `Solver::Tci` with its typed
    /// [`TciError`].
    pub fn try_update_sigma_tci(
        &mut self,
        tstp: i64,
        pp_ints: &[Hybridization<'_>],
    ) -> Result<(), TciError> {
        if self.solver != Solver::Tci {
            return Err(TciError::BadInput(
                "try_update_sigma_tci needs Solver::Tci".to_string(),
            ));
        }
        try_update_sigma_typed(self, tstp, pp_ints)
    }

    /// The Matsubara Green's functions of `Solver::Tci` with their typed
    /// [`TciError`].
    pub fn try_get_spgf_mat_tci(
        &self,
        verts: &[GfVertex],
        pp_ints: &[Hybridization<'_>],
    ) -> Result<Vec<Vec<Complex>>, TciError> {
        if self.solver != Solver::Tci {
            return Err(TciError::BadInput(
                "try_get_spgf_mat_tci needs Solver::Tci".to_string(),
            ));
        }
        try_green_matsubara_typed(self, verts, pp_ints)
    }

    /// The real-time Green's functions of `Solver::Tci` with their typed
    /// [`TciError`].
    pub fn try_get_spgf_tci(
        &self,
        verts: &[GfVertex],
        tstp: i64,
        pp_ints: &[Hybridization<'_>],
    ) -> Result<Vec<GreenTimeStep>, TciError> {
        if self.solver != Solver::Tci {
            return Err(TciError::BadInput(
                "try_get_spgf_tci needs Solver::Tci".to_string(),
            ));
        }
        try_green_time_step_typed(self, verts, tstp, pp_ints)
    }
}
