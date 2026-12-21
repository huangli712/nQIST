// Project : nQIST
// File    : src/tci/solver.rs
// Purpose : the Matsubara steps and the real-time steps of the chains on
//           the impurity solver of nQIST.

use std::num::NonZeroUsize;

use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::MATSUBARA;

use super::contour::{Path, Stored};
use super::forms::FormOptions;
use super::integrand::{Line, State};
use super::interp::Smooth;
use super::options::TciError;
use super::sigma::Sigma;
use super::weights::Weights;
use crate::solver::ImpuritySolver;

/// Why the Matsubara loop stopped before the propagators settled.
const UNSETTLED: &str = "the equilibrium loop of the chains did not settle within its iterations";

/// The self-energy of one row of a sector, as it goes into `pp_sigma`.
pub(crate) struct Row {
    /// The greater component `Sigma^>(n, j)` for `j = 0..=n`.
    greater: Vec<DenseMat>,
    /// The lesser component `Sigma^<(n, j)` for `j = 0..=n`.
    lesser: Vec<DenseMat>,
    /// The left-mixing component `Sigma^|(n, m)` for `m = 0..=ntau`.
    left: Vec<DenseMat>,
}

/// The Matsubara steps of the chains on `solver` up to the first one
/// after which the propagators change less than `tolerance`. A step is
/// the self-energy of every sector on every point of the imaginary axis
/// by the chains of the orders `1..=order`, written into `pp_sigma`, then
/// the Dyson equation, the normalization and the density matrix of nQIST.
/// `solver` starts from its atomic propagators
/// ([`ImpuritySolver::solve_atomic`]). The result is the number of steps.
///
/// # Errors
///
/// [`TciError::BadOptions`] when the propagators did not settle within
/// `max_iterations` steps, and the errors of the integrals.
pub fn equilibrate(
    solver: &mut ImpuritySolver,
    lines: &[Line<'_>],
    order: NonZeroUsize,
    options: &FormOptions,
    tolerance: f64,
    max_iterations: usize,
) -> Result<usize, TciError> {
    let sectors = solver.hs.ns();
    let mut last: Vec<f64> = Vec::new();
    for iteration in 1..=max_iterations {
        let self_energy = self_energies(solver, lines, order, options)?;
        for (s, sector) in self_energy.iter().enumerate() {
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
        solver.solve_dyson(MATSUBARA);
        solver.normalize_ppgf();
        solver.update_density_matrix(MATSUBARA);
        let now: Vec<f64> = (0..sectors)
            .flat_map(|s| solver.pp_g[s].mat.raw().iter().map(|z| z.re))
            .collect();
        if !last.is_empty()
            && last
                .iter()
                .zip(&now)
                .all(|(a, b)| (a - b).abs() < tolerance)
        {
            return Ok(iteration);
        }
        last = now;
    }
    Err(TciError::BadOptions(UNSETTLED))
}

/// The real-time steps of the chains on `solver` after [`equilibrate`]:
/// the steps of nQIST with the self-energy of every row by the chains
/// instead of its kernels. The first `kt + 1` steps are the start window,
/// where the Dyson equation of a step solves the whole window and takes
/// the self-energy of every row of it; every later step extrapolates the
/// propagators to its row first, as the steps of nQIST do. The self-energy
/// of a row is the greater, the lesser and the left-mixing component by
/// [`Sigma`], in the convention nQIST stores, the orders beyond the first
/// by the rule of the grid on every stretch of the real times: the
/// interpolation of a cube reads the rows up to half its stencil beyond
/// the last time of its stretch, rows that a step has not solved yet,
/// while the rule of the grid reads the solved rows alone.
///
/// # Errors
///
/// The errors of the integrals.
pub fn advance(
    solver: &mut ImpuritySolver,
    lines: &[Line<'_>],
    order: NonZeroUsize,
    options: &FormOptions,
) -> Result<(), TciError> {
    solver.set_t0();
    let (start, end) = (solver.kt as i64, solver.nt as i64);
    for n in 0..=start {
        let rows = rows(solver, lines, order, options, 0, start as usize)?;
        write_rows(solver, 0, rows);
        solver.solve_dyson(n);
        for done in 0..=n {
            solver.update_density_matrix(done);
        }
    }
    for n in start + 1..=end {
        solver.extrapolate_timestep(n - 1);
        let rows = rows(solver, lines, order, options, n as usize, n as usize)?;
        write_rows(solver, n as usize, rows);
        solver.solve_dyson(n);
        solver.update_density_matrix(n);
    }
    Ok(())
}

/// Writes the rows `first..` of every sector into `pp_sigma`: the greater
/// component into `ret(n, j)`, the lesser one into `less(j, n)` and the
/// left-mixing one into `lmix(n, m)`.
pub(crate) fn write_rows(solver: &mut ImpuritySolver, first: usize, rows: Vec<Vec<Row>>) {
    for (s, sector) in rows.into_iter().enumerate() {
        for (k, row) in sector.into_iter().enumerate() {
            let n = (first + k) as i64;
            let Row {
                greater,
                lesser,
                left,
            } = row;
            for (j, (above, below)) in greater.into_iter().zip(lesser).enumerate() {
                let j = j as i64;
                solver.pp_sigma[s]
                    .ret
                    .raw_block_at_mut(n, j)
                    .copy_from_slice(above.raw());
                solver.pp_sigma[s]
                    .less
                    .raw_block_at_mut(j, n)
                    .copy_from_slice(below.raw());
            }
            for (m, mixed) in left.into_iter().enumerate() {
                solver.pp_sigma[s]
                    .lmix
                    .raw_block_at_mut(n, m as i64)
                    .copy_from_slice(mixed.raw());
            }
        }
    }
}

/// The rows `first..=last` of every sector on the propagators of `solver`,
/// by [`Sigma::greater`], [`Sigma::lesser`] and [`Sigma::left`], the
/// orders beyond the first by the rule of the grid on every stretch of the
/// real times.
pub(crate) fn rows(
    solver: &ImpuritySolver,
    lines: &[Line<'_>],
    order: NonZeroUsize,
    options: &FormOptions,
    first: usize,
    last: usize,
) -> Result<Vec<Vec<Row>>, TciError> {
    let ntau = solver.ntau;
    let window = solver.tci_realtime.window.unwrap_or(solver.kt);
    // The rule of the grid on every stretch of the real times, the
    // interpolation being off the reach of a step.
    with_chains(
        solver,
        lines,
        options,
        solver.nt + 1,
        window,
        solver.tci_realtime.degree,
        |sigma| {
            (0..solver.hs.ns())
                .map(|s| {
                    (first..=last)
                        .map(|n| {
                            Ok(Row {
                                greater: (0..=n)
                                    .map(|j| sigma.greater(s, order, n, j))
                                    .collect::<Result<_, _>>()?,
                                lesser: (0..=n)
                                    .map(|j| sigma.lesser(s, order, n, j))
                                    .collect::<Result<_, _>>()?,
                                left: (0..=ntau)
                                    .map(|m| sigma.left(s, order, n, m))
                                    .collect::<Result<_, _>>()?,
                            })
                        })
                        .collect()
                })
                .collect()
        },
    )
}

/// The self-energy of every sector on every point of the imaginary axis
/// on the propagators of `solver`, as [`Sigma::matsubara`] gives it.
pub(crate) fn self_energies(
    solver: &ImpuritySolver,
    lines: &[Line<'_>],
    order: NonZeroUsize,
    options: &FormOptions,
) -> Result<Vec<Vec<DenseMat>>, TciError> {
    with_chains(solver, lines, options, 0, solver.kt, None, |sigma| {
        (0..solver.hs.ns())
            .map(|s| {
                (0..=solver.ntau)
                    .map(|m| sigma.matsubara(s, order, m))
                    .collect()
            })
            .collect()
    })
}

/// The chains of [`Sigma`] on the propagators of `solver`, read with the
/// options of the integrals, given to `use_them`.
fn with_chains<'s, 'l, T>(
    solver: &'s ImpuritySolver,
    lines: &'s [Line<'l>],
    options: &FormOptions,
    layer: usize,
    window: usize,
    degree: Option<usize>,
    use_them: impl for<'a> FnOnce(&'a Sigma<'a, 's, 'l>) -> T,
) -> T {
    let (nt, ntau) = (solver.nt, solver.ntau);
    let path = Path::new(nt, ntau);
    // The reader of degree 16 where both branches have that many steps,
    // capped by the shorter branch; the real-time options can lower it.
    let degree = degree.unwrap_or(16).min(nt).min(ntau).max(1);
    let state = State {
        hs: &solver.hs,
        propagators: (0..solver.hs.ns())
            .map(|s| &solver.pp_g[s] as &dyn Stored)
            .collect(),
        path,
    };
    let sigma = Sigma {
        state: &state,
        lines,
        reader: Smooth::new(path, degree),
        options: FormOptions {
            sites: options.sites,
            checks: options.checks,
        },
        fit: solver.tci_fit,
        steps: (solver.beta / ntau as f64, solver.h),
        // The rule of the grid of the window of the solver (or of the
        // real-time options), over every interval of the two axes,
        // without the start-up rows.
        weights: Weights::new(window, nt.max(ntau)),
        layer,
        report: std::cell::RefCell::new(super::options::TciReport::default()),
    };
    let out = use_them(&sigma);
    solver.tci_report.borrow_mut().merge(&sigma.report.into_inner());
    out
}
