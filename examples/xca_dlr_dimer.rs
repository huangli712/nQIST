// Project : nQIST
// File    : examples/xca_dlr_dimer.rs
// Purpose : equilibrium XCA on the DLR grid: the fermion dimer of the XCA paper, order by order

//! `cargo run --release --example xca_dlr_dimer`
//!
//! Solves the fermion dimer of Sec. V.1 of the XCA paper with the
//! equilibrium XCA on the DLR grid (`nqist::xca_dlr`) at the orders
//! 1..=3 and prints the pseudo-particle chemical potential, the densities
//! and the error of the local Green's function against the exact
//! diagonalization. The input and the exact solution come from
//! `data/triqs_xca/dimer/beta2`, the reference data generated with
//! TRIQS/xca and pyed.

use kadanoffbaym::complex::Complex;
use nqist::xca_dlr::imtime::ImTimeOps;
use nqist::xca_dlr::sectors::FockSpace;
use nqist::xca_dlr::solver::{Solver, expectation};

/// A real array of the reference data: one row per line, `#` comments.
fn rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .map(|line| {
            line.split_whitespace()
                .map(|x| x.parse().expect("malformed number"))
                .collect()
        })
        .collect()
}

/// A real matrix of the reference data as a flat row-major complex vector.
fn matrix(text: &str) -> Vec<Complex> {
    rows(text)
        .iter()
        .flatten()
        .map(|&x| Complex::new(x, 0.0))
        .collect()
}

fn main() {
    let beta = 2.0;
    let real: Vec<f64> = rows(include_str!("../data/triqs_xca/dimer/beta2/H_loc.txt"))
        .iter()
        .flatten()
        .copied()
        .collect();
    let h_loc: Vec<Complex> = FockSpace::to_complex(&real);
    let dim = h_loc.len().isqrt();
    let c_mats: Vec<Vec<Complex>> = [
        include_str!("../data/triqs_xca/dimer/beta2/fundamental_0.txt"),
        include_str!("../data/triqs_xca/dimer/beta2/fundamental_1.txt"),
    ]
    .iter()
    .map(|text| matrix(text))
    .collect();
    let n = c_mats.len();
    let poles: Vec<f64> = rows(include_str!("../data/triqs_xca/dimer/beta2/hyb_poles.txt"))
        .iter()
        .map(|row| row[0])
        .collect();
    let coeffs: Vec<Vec<Complex>> =
        rows(include_str!("../data/triqs_xca/dimer/beta2/hyb_coefs.txt"))
            .iter()
            .map(|row| row.iter().map(|&x| Complex::new(x, 0.0)).collect())
            .collect();
    let exact = matrix(include_str!(
        "../data/triqs_xca/dimer/beta2/ed/G_tau_dense.txt"
    ));
    let taus: Vec<f64> = rows(include_str!("../data/triqs_xca/dimer/beta2/tau_dense.txt"))
        .iter()
        .map(|row| row[0])
        .collect();

    let fock = FockSpace::new(&h_loc, &c_mats, &[0, 0]).expect("Fock space");
    let itops = ImTimeOps::new(beta, 20.0 * beta, 1e-10);
    let occ: Vec<Vec<f64>> = (0..n).map(|a| fock.occupation(a)).collect();
    println!(
        "fermion dimer, beta = {beta}: {} DLR nodes, {} Fock states in {} blocks",
        itops.r,
        dim,
        fock.blocks.len()
    );
    println!(
        "{:>5} {:>10} {:>18} {:>18} {:>18} {:>14}",
        "order", "iterations", "eta", "<n_0>", "<n_0 n_1>", "max|G - G_ED|"
    );
    for order in 1..=3 {
        let mut solver = Solver::new(&itops, &fock, &h_loc, &poles, &coeffs, order)
            .expect("solver with the hybridization");
        let start = std::time::Instant::now();
        let solution = solver.solve().expect("self-consistent solution");
        let g_tau = solver
            .green_function(&solution)
            .expect("local Green's function");
        let number = |weight: &dyn Fn(usize) -> f64| {
            expectation(&itops, &fock, &solution.ppgf, &fock.diagonal(weight))
                .expect("expectation value")
                .re
        };
        // G on the dense grid through the DLR representation
        let n2 = n * n;
        let mut coefs = vec![Complex::ZERO; itops.r * n2];
        itops.vals2coefs_columns_into(&g_tau, n2, &mut coefs);
        let mut error = 0.0f64;
        for (t, &tau) in taus.iter().enumerate() {
            let basis = itops.basis(tau);
            for q in 0..n2 {
                let mut value = Complex::ZERO;
                for k in 0..itops.r {
                    value += basis[k] * coefs[k * n2 + q];
                }
                error = error.max((value - exact[t * n2 + q]).abs());
            }
        }
        println!(
            "{:>5} {:>10} {:>+18.12} {:>18.9} {:>18.9} {:>14.3e}   ({:.1} s)",
            order,
            solution.iterations,
            solution.eta,
            number(&|s| occ[0][s]),
            number(&|s| occ[0][s] * occ[1][s]),
            error,
            start.elapsed().as_secs_f64()
        );
    }
    println!(
        "exact diagonalization: <n_0> = 0.386926441, <n_0 n_1> = 0.011512541 (ed/summary.txt)"
    );
}
