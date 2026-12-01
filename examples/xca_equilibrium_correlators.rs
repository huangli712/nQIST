//! Equilibrium one-time correlators with `Solver::Xca`: the Hubbard atom
//! `U n_up n_dn - (U/2) N` with `U = 4` at half filling coupled to two
//! bath levels `+-1` of coupling 1 (the Hubbard case of the TRIQS/xca
//! reference data), truncated at orders 1 to 3. Printed: the default set
//! of correlators `<T A(tau) B(0)>` (`S_z S_z`, `S_+ S_-`, `n n`) of
//! [`nqist::solver::ImpuritySolver::get_default_correlators`] on the
//! imaginary-time axis.
//!
//! Usage: `cargo run --release --example xca_equilibrium_correlators`

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};

use nqist::dmft::get_pp_ints;
use nqist::hamilton::LocalHamiltonian;
use nqist::hilbert::{SectorClass, build};
use nqist::solver::{ImpuritySolver, Solver};
use nqist::xca_bridge::Operator;
use nqist::xca_dlr::grid::kernel;

const BETA: f64 = 50.0;
const NTAU: usize = 512;
const NT: usize = 4;
const H: f64 = 0.02;
const KT: usize = 5;
const U: f64 = 4.0;

fn scalar(contour: &Contour, sign: Sign, values: &[f64]) -> ContourGreen {
    let mut g = ContourGreen::new(contour, sign, Complex::ZERO);
    for (m, &v) in values.iter().enumerate() {
        g.mat.block_mut(m)[0] = Complex::new(v, 0.0);
    }
    g
}

fn main() {
    let hs = build(1, SectorClass::SpinResolved);
    // `SingleBand` is `U n_up n_dn + (eps - mu - U/2) n`: half filling is mu = 0
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![U; NT + 2],
        eps_up: vec![0.0; NT + 2],
        eps_do: vec![0.0; NT + 2],
    };
    // the hybridization Delta(tau) = sum_k v^2 K(tau, eps_k) on the grid
    let contour = Contour::new(NT as i64, NTAU as i64, 1, 1, H * NT as f64, BETA);
    let delta_of = |mirror: bool, sign: f64| {
        let values: Vec<f64> = (0..=NTAU)
            .map(|m| {
                let t = BETA * if mirror { (NTAU - m) as f64 } else { m as f64 } / NTAU as f64;
                sign * [1.0, -1.0]
                    .iter()
                    .map(|&eps| kernel(t / BETA, eps * BETA))
                    .sum::<f64>()
            })
            .collect();
        scalar(&contour, Sign::Fermi, &values)
    };
    let (delta, delta_cc) = (delta_of(false, 1.0), delta_of(true, -1.0));

    let points = [0.0, 0.25, 0.5, 0.75, 1.0];
    println!(
        "Hubbard atom U = {U} at half filling, two bath levels +-1 of coupling 1, beta = {BETA}"
    );
    for order in [1, 2, 3] {
        let mut solver = ImpuritySolver::with_solver(
            NT,
            NTAU,
            BETA,
            H,
            KT,
            Solver::Xca,
            order,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        let _ = solver.pp_step(MATSUBARA, &pp_ints);
        let correlators = solver.get_default_correlators().expect("Solver::Xca");
        println!("order {order}:");
        for (name, values) in &correlators {
            print!("  <T A(tau) B(0)> [{name}]");
            for &f in &points {
                let m = (f * NTAU as f64).round() as usize;
                print!("  tau = {:13.7}: {:+.9}", f * BETA, values[m].re);
            }
            println!();
        }
    }
    println!(
        "the operators of a correlator are built from operator strings: Operator::from_terms, Operator::spin_z, Operator::spin_flip, Operator::number, Operator::density"
    );
    let sz = Operator::spin_z(&hs).unwrap();
    println!(
        "S_z acts on {} sectors",
        sz.blocks.iter().filter(|b| b.is_some()).count()
    );
}
