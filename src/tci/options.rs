// Project : nQIST
// File    : src/tci/options.rs
// Purpose : the options, the statistics, the termination and the errors
//           of a tensor cross interpolation.

use std::fmt::{Display, Formatter};

/// How the pivots of a two-site slice are searched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PivotSearch {
    /// Every entry of the slice is read and the pivots are the largest
    /// ones: the most stable search, for small local dimensions.
    Full,
    /// The block rook search of algorithm 1 of the paper: the slice is
    /// read along a few rows and columns, for large local dimensions
    /// and expensive functions.
    BlockRook,
}

/// The settings of an interpolation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TciOptions {
    /// The bound aimed at for `|f - f̃|`: the largest element left in a
    /// two-site slice when its decomposition stops.
    pub tolerance: f64,
    /// The largest bond dimension.
    pub max_rank: usize,
    /// The largest number of sweeps, one sweep being forward and backward.
    pub max_sweeps: usize,
    /// The pivot search of the two-site updates.
    pub search: PivotSearch,
    /// The rounds of one bond update (block rook search). From a single
    /// pivot the rank at most doubles in a round, so a search needs about
    /// `log2(rank) + 2` rounds; the default covers the rank limit of 512.
    pub rook_sweeps: usize,
    /// The seed of the random choices of the block rook search.
    pub seed: u64,
}

impl Default for TciOptions {
    fn default() -> Self {
        TciOptions {
            tolerance: 1e-8,
            max_rank: 512,
            max_sweeps: 20,
            search: PivotSearch::BlockRook,
            rook_sweeps: 12,
            seed: 1,
        }
    }
}

impl TciOptions {
    /// Whether the settings can be used.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] when a limit is zero or the tolerance is
    /// negative or not a number.
    pub fn validate(&self) -> Result<(), TciError> {
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(TciError::BadOptions(
                "the tolerance must be a finite non-negative number",
            ));
        }
        if self.max_rank == 0 {
            return Err(TciError::BadOptions("the rank limit must be positive"));
        }
        if self.max_sweeps == 0 {
            return Err(TciError::BadOptions("at least one sweep is needed"));
        }
        if self.search == PivotSearch::BlockRook && self.rook_sweeps == 0 {
            return Err(TciError::BadOptions(
                "the block rook search needs at least one rook move",
            ));
        }
        Ok(())
    }
}

/// The integration and interpolation settings of the real-time rule of
/// the grid of `Solver::Tci` ([`crate::tci::solver::rows`] and the rings
/// of [`crate::tci::green::Green`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TciRealtimeOptions {
    /// The Gregory window of the rule of the grid, kept in `1..=5` by the
    /// weights. `None` uses the `kt` of the solver. It also sets the
    /// Lagrange degree of the rings of the Green's function.
    pub window: Option<usize>,
    /// The Lagrange degree of the reader of the real-time rows of the
    /// chains between grid points. `None` uses 16, capped by the shorter
    /// branch as before; a value is capped the same way and kept at least
    /// one.
    pub degree: Option<usize>,
}

/// Why an interpolation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// Every two-site slice was decomposed below the tolerance, no bond
    /// grew in that sweep, and the interpolation deviates from the
    /// function by at most twenty tolerances on random full indices.
    Converged,
    /// The sweep limit was reached first.
    MaxSweeps,
    /// A bond reached the rank limit with an error above the tolerance.
    RankLimit,
}

/// What an interpolation cost and reached.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TciStats {
    /// The number of calls of the function.
    pub evaluations: usize,
    /// The number of sweeps.
    pub sweeps: usize,
    /// The largest bond dimension.
    pub max_rank: usize,
    /// The largest error estimate of the last sweep.
    pub error: f64,
    /// The largest modulus among the values read.
    pub max_abs: f64,
}

/// Why an interpolation cannot be built or continued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TciError {
    /// The index space has no site `at`, or a site without index values.
    EmptyDimension { at: usize },
    /// The function vanishes at the initial index; choose another one or
    /// propose global pivots.
    ZeroInitialIndex,
    /// An index has the wrong length or lies outside the index space.
    BadIndex,
    /// No initial index was chosen yet.
    NotStarted,
    /// The pivot matrix of the bond `bond` is singular.
    SingularPivots { bond: usize },
    /// The two pivot lists of the bond `bond` differ in length.
    UnequalPivots { bond: usize },
    /// A setting cannot be used.
    BadOptions(&'static str),
}

impl Display for TciError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            TciError::EmptyDimension { at } => {
                write!(
                    f,
                    "the index space has no site {at}, or a site without index values"
                )
            }
            TciError::ZeroInitialIndex => {
                write!(
                    f,
                    "the function vanishes at the initial index: choose another one or propose global pivots"
                )
            }
            TciError::BadIndex => write!(
                f,
                "an index has the wrong length or lies outside the index space"
            ),
            TciError::NotStarted => write!(f, "no initial index was chosen: call start first"),
            TciError::SingularPivots { bond } => {
                write!(f, "the pivot matrix of bond {bond} is singular")
            }
            TciError::UnequalPivots { bond } => {
                write!(f, "the two pivot lists of bond {bond} differ in length")
            }
            TciError::BadOptions(what) => write!(f, "{what}"),
        }
    }
}

impl std::error::Error for TciError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unusable_settings_are_named() {
        let invalid = |options: &TciOptions| options.validate().unwrap_err();
        assert_eq!(TciOptions::default().validate(), Ok(()));
        assert_eq!(
            invalid(&TciOptions {
                tolerance: f64::NAN,
                ..Default::default()
            }),
            TciError::BadOptions("the tolerance must be a finite non-negative number")
        );
        assert_eq!(
            invalid(&TciOptions {
                max_rank: 0,
                ..Default::default()
            }),
            TciError::BadOptions("the rank limit must be positive")
        );
        assert_eq!(
            invalid(&TciOptions {
                rook_sweeps: 0,
                ..Default::default()
            }),
            TciError::BadOptions("the block rook search needs at least one rook move")
        );
        assert_eq!(
            TciOptions {
                rook_sweeps: 0,
                search: PivotSearch::Full,
                ..Default::default()
            }
            .validate(),
            Ok(())
        );
        assert_eq!(
            invalid(&TciOptions {
                max_sweeps: 0,
                ..Default::default()
            }),
            TciError::BadOptions("at least one sweep is needed")
        );
    }
}
