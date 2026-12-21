// Project : nQIST
// File    : src/tci/mod.rs
// Purpose : the TCI impurity solver, its numerical core first: the
//           tensor cross interpolation of a function of several indices
//           (TCI2 of Núñez Fernández et al., arXiv:2407.02454) and its
//
//! The TCI impurity solver of nQIST: an impurity solver independent
//! of NCA/OCA, IPT and XCA that evaluates the skeleton diagrams of the
//! hybridization expansion with tensor cross interpolation. This module
//! first holds its numerical core, written without a dependency from the
//! algorithms of Núñez Fernández et al. (arXiv:2407.02454).
//!
//! * [`value`] - the numbers a tensor holds, `f64` or `Complex`;
//! * [`rng`] - the seeded random numbers of the pivot searches;
//! * [`contour`] - the contour as one path of grid points, and the reads
//!   of a stored two-time function in the primitive convention;
//! * [`bath`] - the hybridization of discrete bath levels in closed
//!   form, as a stored two-time function;
//! * [`integrand`] - the contour-ordered integrand of the self-energy
//!   skeletons of the hybridization expansion on a frozen state;
//! * [`sigma`] - the self-energy of those skeletons on a state of
//!   propagators, component by component;
//! * [`green`] - the Green's function of the skeleton rings on a state
//!   of propagators, anchor by anchor;
//! * [`impurity`] - the steps of the impurity solver of nQIST behind
//!   `Solver::Tci`: the chains and the rings where its kernels stand;
//! * [`solver`] - the equilibrium loop of the chains on the impurity
//!   solver of nQIST;
//! * [`interp`] - the lines of the skeletons read between the grid
//!   points, through their local Lagrange interpolation;
//! * [`coords`] - the vertices of a skeleton in the coordinates of the
//!   intervals between them, on the blocks of the contour where every
//!   vertex keeps its branch;
//! * [`cross`] - the partial rank-revealing LU decomposition and the
//!   block rook search for its pivots;
//! * [`fit`] - the two-site interpolation in reset mode: the pivot lists
//!   of every bond, the sweeps and the convergence;
//! * [`forms`] - Form S: the integral of a skeleton on the unit cube
//!   mapped smoothly onto the ordered simplex of its inner vertices;
//! * `nest` - the one-site sweeps that restore full nesting, the global
//!   pivots and the tensor train of a fit;
//! * [`tt`] - the tensor train: evaluation and weighted sums;
//! * [`options`] - options, statistics, termination and errors;
//! * [`weights`] - the Gregory weights of the rule of the grid, without
//!   the start-up rows.

pub mod bath;
pub mod contour;
pub mod coords;
pub mod cross;
pub mod fit;
pub mod forms;
pub mod green;
pub mod impurity;
pub mod integrand;
pub mod interp;
mod lu;
mod nest;
pub mod options;
pub mod rng;
pub mod sigma;
pub mod solver;
pub mod tt;
pub mod value;
pub mod weights;

pub use cross::{Found, Limits, PrrLu, Shape, Slice, block_rook, cross_residual, prr_lu};
pub use fit::Fit;
pub use options::{
    PivotSearch, TciError, TciOptions, TciRealtimeOptions, TciReport, TciRule, TciStats,
    Termination,
};
pub use rng::Rng;
pub use tt::{CoreError, TensorTrain};
pub use value::Value;

#[cfg(test)]
#[path = "../../tests/units/tci/tests.rs"]
mod tests;
