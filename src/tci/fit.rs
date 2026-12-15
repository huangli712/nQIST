// Project : nQIST
// File    : src/tci/fit.rs
// Purpose : the two-site tensor cross interpolation of Núñez Fernández
//           et al. (arXiv:2407.02454, section 4.3) in reset mode: the
//           pivot lists of every bond, the cached function values, the
//           sweeps and the convergence.

use super::cross::{Found, Limits, Shape, Slice, block_rook, prr_lu};
use super::options::{PivotSearch, TciError, TciOptions, TciStats, Termination};
use super::rng::Rng;
use super::value::Value;
use std::collections::HashMap;

/// A claim of convergence is trusted when the interpolation deviates from
/// the function by at most this multiple of the tolerance on random full
/// indices: the error estimates see the slices at the pivots only.
const CERTIFIED: f64 = 20.0;

/// The number of random full indices a claim of convergence is checked
/// on.
const CHECKS: usize = 64;

/// The number of the worst checked indices proposed as global pivots when
/// a claim of convergence fails.
const PROPOSED: usize = 4;

/// Where the free indices of a slice lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Free {
    /// Two sites: the site `l - 1` on the rows, the site `l` on the
    /// columns (the two-site slice of the bond `l`).
    TwoSites,
    /// The site `l - 1` on the rows (the one-site forward slice).
    OnRows,
    /// The site `l - 1` on the columns (the one-site backward slice).
    OnColumns,
}

/// A slice whose pivots are chosen anew around the site `l` (`l` counts
/// from 1 as in the paper).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    pub l: usize,
    pub free: Free,
}

impl Layout {
    /// The bond whose two pivot lists the slice replaces.
    pub(super) fn bond(self) -> usize {
        match self.free {
            Free::TwoSites | Free::OnRows => self.l,
            Free::OnColumns => self.l - 1,
        }
    }
}

/// What one sweep achieved.
struct Progress {
    /// The largest error estimate of its bond updates.
    error: f64,
    /// Whether a bond gained a pivot.
    grew: bool,
}

impl Progress {
    fn absorb(&mut self, update: (f64, bool)) {
        self.error = self.error.max(update.0);
        self.grew = self.grew || update.1;
    }
}

/// The tensor cross interpolation of a function of several indices.
///
/// The bond `l` (`1..nsites`) joins the pivot rows `left[l]`, the
/// multi-indices of the sites `0..l`, to the pivot columns `right[l]`,
/// those of the sites `l..`. `left[0]` and `right[nsites]` hold the
/// empty index.
pub struct Fit<'a, T> {
    f: &'a dyn Fn(&[usize]) -> T,
    pub(super) dims: Vec<usize>,
    pub(super) left: Vec<Vec<Vec<usize>>>,
    pub(super) right: Vec<Vec<Vec<usize>>>,
    cache: HashMap<Vec<usize>, T>,
    evaluations: usize,
    max_abs: f64,
    pub(super) started: bool,
}

impl<'a, T: Value> Fit<'a, T> {
    /// The interpolation of `f` on the index space `dims`.
    ///
    /// # Errors
    ///
    /// [`TciError::EmptyDimension`] when there is no site or a site
    /// without index values.
    pub fn new(f: &'a dyn Fn(&[usize]) -> T, dims: &[usize]) -> Result<Self, TciError> {
        if dims.is_empty() {
            return Err(TciError::EmptyDimension { at: 0 });
        }
        if let Some(at) = dims.iter().position(|&d| d == 0) {
            return Err(TciError::EmptyDimension { at });
        }
        let nsites = dims.len();
        Ok(Fit {
            f,
            dims: dims.to_vec(),
            left: vec![Vec::new(); nsites],
            right: vec![Vec::new(); nsites + 1],
            cache: HashMap::new(),
            evaluations: 0,
            max_abs: 0.0,
            started: false,
        })
    }

    /// The local dimensions.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The number of calls of the function so far.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// The number of pivots of every bond, `0..nsites` (entry 0 unused).
    pub fn bond_ranks(&self) -> Vec<usize> {
        self.left.iter().map(Vec::len).collect()
    }

    fn largest_bond(&self) -> usize {
        self.left[1..].iter().map(Vec::len).max().unwrap_or(0)
    }

    pub(super) fn check_index(&self, index: &[usize]) -> Result<(), TciError> {
        let inside =
            index.len() == self.dims.len() && index.iter().zip(&self.dims).all(|(&i, &d)| i < d);
        if inside {
            Ok(())
        } else {
            Err(TciError::BadIndex)
        }
    }

    /// The value at `index`, from the cache or the function.
    pub(super) fn value(&mut self, index: &[usize]) -> T {
        if let Some(&v) = self.cache.get(index) {
            return v;
        }
        let v = (self.f)(index);
        self.cache.insert(index.to_vec(), v);
        self.evaluations += 1;
        self.max_abs = self.max_abs.max(v.magnitude());
        v
    }

    /// Takes `initial` as the single pivot of every bond.
    ///
    /// # Errors
    ///
    /// [`TciError::BadIndex`] for an index outside the index space and
    /// [`TciError::ZeroInitialIndex`] when the function vanishes there.
    pub fn start(&mut self, initial: &[usize]) -> Result<(), TciError> {
        self.check_index(initial)?;
        if self.value(initial).magnitude() == 0.0 {
            return Err(TciError::ZeroInitialIndex);
        }
        let nsites = self.dims.len();
        self.left[0] = vec![Vec::new()];
        for l in 1..nsites {
            self.left[l] = vec![initial[..l].to_vec()];
            self.right[l] = vec![initial[l..].to_vec()];
        }
        self.right[nsites] = vec![Vec::new()];
        self.started = true;
        Ok(())
    }

    /// `start` followed by [`Self::iterate`].
    pub fn run(
        &mut self,
        initial: &[usize],
        options: &TciOptions,
    ) -> Result<(Termination, TciStats), TciError> {
        self.start(initial)?;
        self.iterate(options)
    }

    /// Sweeps until the error estimates fall below the tolerance and no
    /// bond grows, or a limit is reached; then restores the full nesting
    /// of the pivots. A sweep that decomposes every slice counts as
    /// converged only when the interpolation is within `CERTIFIED`
    /// tolerances of the function on random full indices; otherwise the
    /// worst of them become global pivots and the sweeps go on.
    ///
    /// # Errors
    ///
    /// [`TciError::NotStarted`] before `start` and [`TciError::BadOptions`]
    /// for settings that cannot be used.
    pub fn iterate(&mut self, options: &TciOptions) -> Result<(Termination, TciStats), TciError> {
        options.validate()?;
        if !self.started {
            return Err(TciError::NotStarted);
        }
        let mut rng = Rng::new(options.seed);
        let (mut outcome, mut sweeps, mut error) = (Termination::MaxSweeps, 0, f64::INFINITY);
        while sweeps < options.max_sweeps {
            let progress = self.sweep(options, &mut rng)?;
            sweeps += 1;
            error = progress.error;
            if progress.error < options.tolerance && !progress.grew {
                // The slices at the pivots are decomposed. The claim is
                // checked away from them before it is trusted: an index
                // where the interpolation fails becomes a global pivot
                // and the sweeps go on.
                self.nest(options, &mut rng)?;
                let suspects = self.suspects(options, &mut rng)?;
                if suspects.is_empty() {
                    outcome = Termination::Converged;
                    break;
                }
                self.add_global_pivots(&suspects)?;
            }
            if progress.error >= options.tolerance && self.largest_bond() >= options.max_rank {
                outcome = Termination::RankLimit;
                break;
            }
        }
        self.nest(options, &mut rng)?;
        let stats = TciStats {
            evaluations: self.evaluations,
            sweeps,
            max_rank: self.largest_bond(),
            error,
            max_abs: self.max_abs,
        };
        Ok((outcome, stats))
    }

    /// A forward and a backward pass over the bonds.
    fn sweep(&mut self, options: &TciOptions, rng: &mut Rng) -> Result<Progress, TciError> {
        let mut progress = Progress {
            error: 0.0,
            grew: false,
        };
        let bonds = 1..self.dims.len();
        for l in bonds.clone() {
            progress.absorb(self.update(l, options, rng)?);
        }
        for l in bonds.rev() {
            progress.absorb(self.update(l, options, rng)?);
        }
        Ok(progress)
    }

    /// Chooses the pivots of the bond `l` anew; tells the error estimate
    /// and whether the bond grew.
    fn update(
        &mut self,
        l: usize,
        options: &TciOptions,
        rng: &mut Rng,
    ) -> Result<(f64, bool), TciError> {
        let before = self.left[l].len();
        let layout = Layout {
            l,
            free: Free::TwoSites,
        };
        let found = self.re_pivot(layout, options, rng)?;
        Ok((found.error, found.rows.len() > before))
    }

    /// The row and column multi-indices of a slice: its entries are the
    /// function at the concatenation of a row and a column.
    fn slice(&self, layout: Layout) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let l = layout.l;
        let mut rows = Vec::new();
        for outer in &self.left[l - 1] {
            if layout.free == Free::OnColumns {
                rows.push(outer.clone());
            } else {
                for sigma in 0..self.dims[l - 1] {
                    rows.push(outer.iter().copied().chain([sigma]).collect());
                }
            }
        }
        let (free, tail): (Option<usize>, &Vec<Vec<usize>>) = match layout.free {
            Free::TwoSites => (Some(l), &self.right[l + 1]),
            Free::OnRows => (None, &self.right[l]),
            Free::OnColumns => (Some(l - 1), &self.right[l]),
        };
        let mut cols = Vec::new();
        match free {
            Some(site) => {
                for sigma in 0..self.dims[site] {
                    for t in tail {
                        cols.push(std::iter::once(sigma).chain(t.iter().copied()).collect());
                    }
                }
            }
            None => cols = tail.clone(),
        }
        (rows, cols)
    }

    /// Decomposes the slice of `layout` and stores its pivots as the two
    /// lists of its bond.
    pub(super) fn re_pivot(
        &mut self,
        layout: Layout,
        options: &TciOptions,
        rng: &mut Rng,
    ) -> Result<Found, TciError> {
        let (rows, cols) = self.slice(layout);
        let bond = layout.bond();
        let shape = Shape {
            rows: rows.len(),
            cols: cols.len(),
        };
        let limits = Limits {
            tolerance: options.tolerance,
            max_rank: options.max_rank,
        };
        let found = match options.search {
            PivotSearch::Full => {
                let mut a = vec![T::zero(); shape.rows * shape.cols];
                for (r, row) in rows.iter().enumerate() {
                    for (c, col) in cols.iter().enumerate() {
                        let mut index = row.clone();
                        index.extend_from_slice(col);
                        a[r * shape.cols + c] = self.value(&index);
                    }
                }
                let lu = prr_lu(&a, shape, limits);
                Found {
                    rows: lu.rows,
                    cols: lu.cols,
                    error: lu.error,
                }
            }
            PivotSearch::BlockRook => {
                let start = (
                    Self::positions(&self.left[bond], &rows),
                    Self::positions(&self.right[bond], &cols),
                );
                block_rook(
                    Slice {
                        shape,
                        limits,
                        sweeps: options.rook_sweeps,
                    },
                    &mut |r, c| {
                        let mut index = rows[r].clone();
                        index.extend_from_slice(&cols[c]);
                        self.value(&index)
                    },
                    (&start.0, &start.1),
                    rng,
                )
            }
        };
        self.left[bond] = found.rows.iter().map(|&r| rows[r].clone()).collect();
        self.right[bond] = found.cols.iter().map(|&c| cols[c].clone()).collect();
        Ok(found)
    }

    /// The random full indices at which the interpolation of the moment
    /// deviates from the function by more than `CERTIFIED` tolerances,
    /// the worst `PROPOSED` of them first; the pivots must be nested.
    fn suspects(
        &mut self,
        options: &TciOptions,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<usize>>, TciError> {
        let tensor = self.to_tensor_train()?;
        let mut worst: Vec<(f64, Vec<usize>)> = Vec::new();
        for _ in 0..CHECKS {
            let index: Vec<usize> = self.dims.iter().map(|&d| rng.below(d)).collect();
            let deviation = tensor
                .evaluate(&index)
                .minus(self.value(&index))
                .magnitude();
            if deviation > CERTIFIED * options.tolerance {
                worst.push((deviation, index));
            }
        }
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(worst
            .into_iter()
            .take(PROPOSED)
            .map(|(_, index)| index)
            .collect())
    }

    /// Where the multi-indices of a pivot list occur among the rows or
    /// columns of a slice; those that do not occur are left out.
    fn positions(pivots: &[Vec<usize>], indices: &[Vec<usize>]) -> Vec<usize> {
        pivots
            .iter()
            .filter_map(|p| indices.iter().position(|i| i == p))
            .collect()
    }
}
