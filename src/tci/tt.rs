// Project : nQIST
// File    : src/tci/tt.rs
// Purpose : the tensor train the cross interpolation returns: its
//           evaluation at an index and its sums with weights.

use super::value::Value;
use std::fmt::{Display, Formatter};

/// A tensor train `f(σ) = m_1[σ_1] m_2[σ_2] ... m_L[σ_L]` of matrices.
#[derive(Clone, Debug)]
pub struct TensorTrain<T> {
    /// The cores in the order of the sites, `ranks[k] × dims[k] × ranks[k + 1]`
    /// with the physical index in the middle, row-major.
    cores: Vec<Vec<T>>,
    dims: Vec<usize>,
    /// `ranks[0] = ranks[L] = 1`.
    ranks: Vec<usize>,
}

/// Why cores do not form a tensor train.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreError {
    /// The numbers of cores, dimensions and ranks do not match.
    Counts {
        cores: usize,
        dims: usize,
        ranks: usize,
    },
    /// The core of the site is not `ranks[site] × dims[site] × ranks[site + 1]`.
    Shape { site: usize },
}

impl Display for CoreError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            CoreError::Counts { cores, dims, ranks } => {
                write!(
                    f,
                    "{cores} cores, {dims} dimensions and {ranks} ranks do not form a tensor train"
                )
            }
            CoreError::Shape { site } => write!(
                f,
                "the core of site {site} does not have the shape of its bonds"
            ),
        }
    }
}

impl std::error::Error for CoreError {}

impl<T: Value> TensorTrain<T> {
    /// The tensor train of the dimensions `dims` whose every entry is
    /// zero.
    pub fn zero(dims: &[usize]) -> Self {
        let cores: Vec<Vec<T>> = dims.iter().map(|&d| vec![T::zero(); d]).collect();
        Self::from_checked(cores, dims.to_vec(), vec![1; dims.len() + 1])
    }

    /// The tensor train of cores already known to have the shape
    /// `ranks[k] × dims[k] × ranks[k + 1]`.
    pub(crate) fn from_checked(cores: Vec<Vec<T>>, dims: Vec<usize>, ranks: Vec<usize>) -> Self {
        debug_assert!(cores.len() == dims.len() && ranks.len() == dims.len() + 1);
        for k in 0..cores.len() {
            debug_assert_eq!(cores[k].len(), ranks[k] * dims[k] * ranks[k + 1]);
        }
        TensorTrain { cores, dims, ranks }
    }

    /// The tensor train of the `cores` (`core[k]` has the shape
    /// `ranks[k] × dims[k] × ranks[k + 1]`).
    ///
    /// # Errors
    ///
    /// [`CoreError`] when a core does not have the shape of its site
    /// and bonds.
    pub fn from_cores(
        cores: Vec<Vec<T>>,
        dims: Vec<usize>,
        ranks: Vec<usize>,
    ) -> Result<Self, CoreError> {
        if cores.len() != dims.len() || ranks.len() != dims.len() + 1 {
            return Err(CoreError::Counts {
                cores: cores.len(),
                dims: dims.len(),
                ranks: ranks.len(),
            });
        }
        for k in 0..cores.len() {
            if cores[k].len() != ranks[k] * dims[k] * ranks[k + 1] {
                return Err(CoreError::Shape { site: k });
            }
        }
        Ok(Self::from_checked(cores, dims, ranks))
    }

    /// The number of sites.
    pub fn nsites(&self) -> usize {
        self.dims.len()
    }

    /// The local dimensions.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The bond dimensions, `nsites + 1` of them, the outer ones 1.
    pub fn ranks(&self) -> &[usize] {
        &self.ranks
    }

    /// The largest bond dimension.
    pub fn max_rank(&self) -> usize {
        self.ranks.iter().copied().max().unwrap_or(1)
    }

    /// The number of numbers stored.
    pub fn storage(&self) -> usize {
        self.cores.iter().map(Vec::len).sum()
    }

    /// The left vectors of the bonds after the site `k`, from those
    /// before it, each physical index carrying its weight.
    fn contract(&self, k: usize, left: &[T], weight: &[T]) -> Vec<T> {
        let (r, s, d) = (self.ranks[k], self.ranks[k + 1], self.dims[k]);
        let core = &self.cores[k];
        (0..s)
            .map(|b| {
                (0..r).fold(T::zero(), |acc, a| {
                    let weighted = (0..d).fold(T::zero(), |acc, sigma| {
                        acc.plus(weight[sigma].times(core[(a * d + sigma) * s + b]))
                    });
                    acc.plus(left[a].times(weighted))
                })
            })
            .collect()
    }

    /// The entry at `index`.
    ///
    /// # Panics
    ///
    /// When `index` does not have one entry per site, inside the local
    /// dimension.
    pub fn evaluate(&self, index: &[usize]) -> T {
        let what = "TensorTrain::evaluate";
        assert_eq!(index.len(), self.nsites(), "{what}: an index per site");
        assert!(
            index.iter().zip(&self.dims).all(|(&i, &d)| i < d),
            "TensorTrain::evaluate: index {index:?} outside the dimensions {:?}",
            self.dims
        );
        let mut left = vec![T::one()];
        for (k, &sigma) in index.iter().enumerate() {
            let one_hot: Vec<T> = (0..self.dims[k])
                .map(|i| if i == sigma { T::one() } else { T::zero() })
                .collect();
            left = self.contract(k, &left, &one_hot);
        }
        left[0]
    }

    /// The sum over every index of the entry times the product of the
    /// weights `weights[k][σ_k]`.
    ///
    /// # Panics
    ///
    /// When there is not one weight vector per site of the local
    /// dimension.
    pub fn weighted_sum(&self, weights: &[Vec<T>]) -> T {
        let what = "TensorTrain::weighted_sum";
        assert_eq!(
            weights.len(),
            self.nsites(),
            "{what}: a weight vector per site"
        );
        assert!(
            weights.iter().zip(&self.dims).all(|(w, &d)| w.len() == d),
            "{what}: a weight per index value, of the local dimensions {:?}",
            self.dims
        );
        let mut left = vec![T::one()];
        for (k, weight) in weights.iter().enumerate() {
            left = self.contract(k, &left, weight);
        }
        left[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `f(i, j) = (i + 1) 2^j + (i + 2) 3^j` on 3 x 3, a bond of rank 2.
    fn example() -> TensorTrain<f64> {
        let cores = vec![
            (0..3)
                .flat_map(|i| [i as f64 + 1.0, i as f64 + 2.0])
                .collect(),
            (0..2)
                .flat_map(|b| {
                    (0..3i32).map(move |j| if b == 0 { 2f64.powi(j) } else { 3f64.powi(j) })
                })
                .collect(),
        ];
        TensorTrain::from_cores(cores, vec![3, 3], vec![1, 2, 1]).unwrap_or_else(|e| panic!("{e}"))
    }

    fn value(i: usize, j: usize) -> f64 {
        (i as f64 + 1.0) * 2f64.powi(j as i32) + (i as f64 + 2.0) * 3f64.powi(j as i32)
    }

    #[test]
    fn a_core_of_the_wrong_shape_is_rejected() {
        let cores = vec![vec![0.0; 5], vec![0.0; 6]];
        assert_eq!(
            TensorTrain::from_cores(cores, vec![3, 3], vec![1, 1, 1]).err(),
            Some(CoreError::Shape { site: 0 })
        );
        assert_eq!(
            TensorTrain::from_cores(vec![vec![0.0; 3]], vec![3, 3], vec![1, 1, 1]).err(),
            Some(CoreError::Counts {
                cores: 1,
                dims: 2,
                ranks: 3
            })
        );
    }

    #[test]
    fn a_tensor_train_evaluates_its_function() {
        let tt = example();
        assert_eq!(
            (
                tt.dims(),
                tt.ranks(),
                tt.nsites(),
                tt.storage(),
                tt.max_rank()
            ),
            (&[3, 3][..], &[1, 2, 1][..], 2, 12, 2)
        );
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(tt.evaluate(&[i, j]), value(i, j));
            }
        }
        assert_eq!(TensorTrain::<f64>::zero(&[2, 2]).evaluate(&[1, 1]), 0.0);
        assert_eq!(TensorTrain::<f64>::zero(&[2, 2]).max_rank(), 1);
    }

    #[test]
    fn a_tensor_train_sums_with_weights() {
        let tt = example();
        let sum = tt.weighted_sum(&[vec![1.0; 3], vec![1.0; 3]]);
        let mut brute = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                brute += value(i, j);
            }
        }
        assert_eq!(sum, brute);
        let weighted = tt.weighted_sum(&[vec![0.5, 1.0, 0.0], vec![1.0, 0.0, 0.0]]);
        assert_eq!(weighted, 0.5 * value(0, 0) + value(1, 0));
    }
}
