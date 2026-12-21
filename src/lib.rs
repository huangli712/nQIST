// Project : nQIST
// File    : src/lib.rs
// Purpose : crate root and module declarations
//
// Numerical results must match the PPSC/NESSi 2.0.0 reference point by point.
//!
//! nQIST
//!
//! Non-equilibrium DMFT impurity solvers (PPSC NCA/OCA, the arbitrary
//! crossing approximation XCA, IPT) and the DMFT self-consistency
//! driver, built on the `KadanoffBaym` contour Green's function crate;
//! the NCA/OCA solvers mirror the PPSC programs of NESSi 2.0.0.

#![forbid(unsafe_code)]

pub mod boson;
mod common;
mod normalization;
pub mod dmft;
pub mod ed;
pub mod hamilton;
pub mod hilbert;
pub mod io;
pub mod ipt;
pub mod linalg;
pub mod observable;
pub mod ppsc;
pub mod progress;
pub(crate) mod quad;
pub(crate) mod skeleton;
pub mod solver;
pub mod spectral;
pub mod tci;
pub mod topology;
pub mod xca;

/// Crate version as reported by `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
