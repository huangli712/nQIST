// Project : nQIST
// File    : src/xca_dlr/mod.rs
// Purpose : equilibrium XCA on the DLR imaginary-time grid

//! Equilibrium arbitrary-crossing approximation (XCA) on the discrete
//! Lehmann representation (DLR) imaginary-time grid, mirroring the
//! equilibrium solver of TRIQS/xca (commit `35b0c59`).
//!
//! The module is an independent reimplementation of the algorithm of
//! TRIQS/xca's `BlockSparseSolver`: same equations, sign and layout
//! conventions, benchmarked against reference data generated with it in
//! `data/triqs_xca`. It calls no code of the native NCA/OCA kernels
//! ([`crate::nca`], [`crate::oca`], [`crate::solver`]) or of the
//! equidistant-grid XCA ([`crate::xca`]), and it is imaginary-time only.
//!
//! * [`grid`] selects the DLR frequencies and imaginary-time nodes.
//! * [`imtime`] is the imaginary-time basis: node values, coefficients,
//!   evaluation and time-ordered convolution.
//! * [`topology`] enumerates the connected chord diagrams and their signs.
//! * [`sectors`] holds the Fock-space block structure, the block-sparse
//!   operators (the fundamental ones and composed ones) and the atomic
//!   propagator of a Hermitian `H_loc`.
//! * [`hyb`] is the hybridization in pole form.
//! * [`backbone`] describes one sum-of-exponentials-decomposed diagram.
//! * [`compress`] compresses a hybridization to a few poles, by the
//!   algorithm adapol runs for TRIQS/xca's `fit_hybridization`.
//! * [`evaluator`] evaluates the skeleton diagrams, order by order and
//!   topology by topology: the self-energy, the single-particle Green's
//!   function and one-time correlators of arbitrary operators.
//! * [`linalg`] solves the dense complex systems of the Dyson equation.
//! * [`solver`] iterates the self-consistent pseudo-particle propagator,
//!   with the six normalization schemes of TRIQS/xca.
//! * [`spectral`] is the linear algebra of the compression: a one-sided
//!   Jacobi SVD, complex eigenvalues, the poles of a barycentric rational.
//! * [`dmft`] runs Bethe-lattice DMFT with the solver.
//! * [`analytic`] (tests only) evaluates the bare diagrams in closed form.

#[cfg(test)]
mod analytic;
pub mod backbone;
pub mod boson;
pub mod compress;
pub mod dmft;
pub mod evaluator;
pub mod grid;
pub mod hyb;
pub mod imtime;
pub mod linalg;
pub mod sectors;
pub mod solver;
pub mod spectral;
pub mod topology;

#[cfg(test)]
pub(crate) mod testdata;
