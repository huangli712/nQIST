// Project : nQIST
// File    : examples/tci_atomic.rs
// Purpose : minimal Solver::Tci run at the atomic fixed point.

use kadanoffbaym::types::MATSUBARA;
use nqist::hamilton::LocalHamiltonian;
use nqist::hilbert::{SectorClass, build};
use nqist::solver::{ImpuritySolver, Solver};

fn main() {
    let (nt, ntau, beta, h, kt) = (4usize, 32usize, 5.0, 0.02, 3usize);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![3.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let mut solver =
        ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Solver::Tci, 1, hs, ham);
    println!("{}", solver.solve_atomic());
    let line = solver
        .try_pp_step(MATSUBARA, &[])
        .expect("the TCI Matsubara step");
    if let Some(text) = line {
        println!("{text}");
    }
}
