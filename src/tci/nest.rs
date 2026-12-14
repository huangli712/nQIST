// Project : nQIST
// File    : src/tci/nest.rs
// Purpose : the one-site sweeps that restore the full nesting of the
//           pivots, the global pivots, and the tensor train of a fit
//           (sections 4.3.5, 4.4.1 and 4.1 of arXiv:2407.02454).

use super::cross::{Limits, Shape, prr_lu};
use super::fit::{Fit, Free, Layout};
use super::lu::Lu;
use super::options::{PivotSearch, TciError, TciOptions};
use super::rng::Rng;
use super::tt::TensorTrain;
use super::value::Value;

/// A pivot smaller than this fraction of the largest entry of a pivot
/// matrix is spurious when global pivots are added.
const SPURIOUS: f64 = 1e-12;

impl<'a, T: Value> Fit<'a, T> {
    /// Restores the full nesting of the pivots: a forward, a backward and
    /// a forward one-site sweep, every slice read in full.
    pub(super) fn nest(&mut self, options: &TciOptions, rng: &mut Rng) -> Result<(), TciError> {
        let mut full = *options;
        full.search = PivotSearch::Full;
        for l in 1..self.dims.len() {
            self.re_pivot(
                Layout {
                    l,
                    free: Free::OnRows,
                },
                &full,
                rng,
            )?;
        }
        for l in (2..self.dims.len()).rev() {
            self.re_pivot(
                Layout {
                    l,
                    free: Free::OnColumns,
                },
                &full,
                rng,
            )?;
        }
        for l in 1..self.dims.len() {
            self.re_pivot(
                Layout {
                    l,
                    free: Free::OnRows,
                },
                &full,
                rng,
            )?;
        }
        Ok(())
    }

    /// Proposes full indices as pivots: the prefix and the suffix of each
    /// at every bond join its pivot lists, and a decomposition of every
    /// pivot matrix drops the spurious ones.
    ///
    /// # Errors
    ///
    /// [`TciError::NotStarted`] before `start` and [`TciError::BadIndex`]
    /// for a pivot outside the index space.
    pub fn add_global_pivots(&mut self, pivots: &[Vec<usize>]) -> Result<(), TciError> {
        for p in pivots {
            self.check_index(p)?;
        }
        if !self.started {
            return Err(TciError::NotStarted);
        }
        let nsites = self.dims.len();
        for p in pivots {
            for l in 1..nsites {
                let (prefix, suffix) = (p[..l].to_vec(), p[l..].to_vec());
                if !self.left[l].contains(&prefix) {
                    self.left[l].push(prefix);
                }
                if !self.right[l].contains(&suffix) {
                    self.right[l].push(suffix);
                }
            }
        }
        for l in 1..nsites {
            let (rows, cols) = (self.left[l].clone(), self.right[l].clone());
            let shape = Shape {
                rows: rows.len(),
                cols: cols.len(),
            };
            let mut a = vec![T::zero(); shape.rows * shape.cols];
            for (i, r) in rows.iter().enumerate() {
                for (j, c) in cols.iter().enumerate() {
                    let mut index = r.clone();
                    index.extend_from_slice(c);
                    a[i * shape.cols + j] = self.value(&index);
                }
            }
            let scale = a.iter().fold(0.0f64, |m, x| m.max(x.magnitude()));
            let lu = prr_lu(
                &a,
                shape,
                Limits {
                    tolerance: scale * SPURIOUS,
                    max_rank: shape.rows.min(shape.cols),
                },
            );
            self.left[l] = lu.rows.iter().map(|&i| rows[i].clone()).collect();
            self.right[l] = lu.cols.iter().map(|&j| cols[j].clone()).collect();
        }
        Ok(())
    }

    /// The tensor train `t_1 p_1⁻¹ t_2 p_2⁻¹ ... t_L` of the fit, with
    /// the slices `t_l` and the pivot matrices `p_l` of the paper.
    ///
    /// # Errors
    ///
    /// [`TciError::NotStarted`] before `start`, [`TciError::UnequalPivots`]
    /// for a bond whose pivot lists differ and [`TciError::SingularPivots`]
    /// for a pivot matrix without an inverse.
    pub fn to_tensor_train(&mut self) -> Result<TensorTrain<T>, TciError> {
        if !self.started {
            return Err(TciError::NotStarted);
        }
        let nsites = self.dims.len();
        for l in 1..nsites {
            if self.left[l].len() != self.right[l].len() {
                return Err(TciError::UnequalPivots { bond: l });
            }
        }
        let mut cores = Vec::with_capacity(nsites);
        for k in 0..nsites {
            let d = self.dims[k];
            let rows = self.left[k].clone();
            let cols = self.right[k + 1].clone();
            let b = cols.len();
            let mut t = vec![T::zero(); rows.len() * d * b];
            for (i, outer) in rows.iter().enumerate() {
                for sigma in 0..d {
                    for (j, col) in cols.iter().enumerate() {
                        let mut index = outer.clone();
                        index.push(sigma);
                        index.extend_from_slice(col);
                        t[(i * d + sigma) * b + j] = self.value(&index);
                    }
                }
            }
            let core = if k + 1 < nsites {
                let mut p = vec![T::zero(); b * b];
                let pivots = self.left[k + 1].clone();
                for (x, r) in pivots.iter().enumerate() {
                    for (y, c) in cols.iter().enumerate() {
                        let mut index = r.clone();
                        index.extend_from_slice(c);
                        p[x * b + y] = self.value(&index);
                    }
                }
                Lu::factor(&p, b)
                    .ok_or(TciError::SingularPivots { bond: k + 1 })?
                    .solve_left(&t, rows.len() * d)
            } else {
                t
            };
            cores.push(core);
        }
        let mut ranks = Vec::with_capacity(nsites + 1);
        ranks.push(1);
        for l in 1..nsites {
            ranks.push(self.left[l].len());
        }
        ranks.push(1);
        Ok(TensorTrain::from_checked(cores, self.dims.clone(), ranks))
    }
}
