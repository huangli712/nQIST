// Project : nQIST
// File    : src/ppsc/mod.rs
// Purpose : native NCA / OCA impurity solvers (the PPSC-like route)

//! The native pseudo-particle solvers of `Solver::Ppsc`: the
//! non-crossing approximation ([`nca`]) and the one-crossing
//! approximation ([`oca`]), line-by-line ports of the C++ PPSC programs
//! (the parity reference of nQIST) with their Matsubara and real-time
//! kernels. [`nca::Hybridization`] and [`nca::BosonBath`] describe a
//! bath for every solver family; `oca` builds on the diagrams of `nca`.

pub mod nca;
pub mod oca;
