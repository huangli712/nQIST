// Project : nQIST
// File    : tests/units/xca/dmft_tests.rs
// Purpose : the `tests` module of `src/xca/dmft.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::xca::hyb::Hybridization;
use crate::xca::sectors::FockSpace;
use crate::xca::solver::{Solver, expectation};
use crate::xca::testdata::{self};
use std::path::{Path, PathBuf};

#[test]
fn free_bath_is_the_bethe_lattice_hilbert_transform() {
    let (beta, d) = (10.0, 2.0);
    let itops = ImTimeOps::new(beta, 20.0 * beta, 1e-10);
    let dmft = BetheDmft::new(1.0);
    let coeffs = dmft.free_bath(&itops, 1);
    let poles: Vec<f64> = itops.rf.iter().map(|&w| w / beta).collect();
    let pi = std::f64::consts::PI;
    let mut worst = 0.0f64;
    for j in [0usize, 1, 2, 5, 10, 30, 200] {
        let nu = pi * (2 * j + 1) as f64 / beta;
        let got = pole_sum_matsubara(&coeffs, &poles, &[nu])[0][0];
        let want = Complex::new(0.0, (2.0 / (d * d)) * (nu - (nu * nu + d * d).sqrt()));
        let dev = (got - want).abs() / want.abs();
        worst = worst.max(dev);
        println!(
            "i nu = i pi (2j+1)/beta, j = {j}: Delta_free = {got:.6} (closed form {want:.6}), relative deviation {dev:.3e}"
        );
    }
    assert!(worst <= 1e-9, "the free bath deviates from the closed form");
}

/// A DMFT reference case with hopping `t = 1` and `Lambda = 20 beta`.
struct Case {
    group: &'static str,
    name: &'static str,
    beta: f64,
    /// Class of every flavour.
    classes: &'static [usize],
    /// Chemical potential (`H_loc = H_int - mu N`).
    mu: f64,
}

const SINGLE: Case = Case {
    group: "dmft_single",
    name: "beta10",
    beta: 10.0,
    classes: &[0, 1],
    mu: 3.0,
};
const TWO: Case = Case {
    group: "dmft_two",
    name: "beta5",
    beta: 5.0,
    classes: &[0, 1, 0, 1],
    mu: 3.5,
};

fn flat(dir: &Path, name: &str) -> Vec<Complex> {
    testdata::read_complex(dir, name)
        .iter()
        .flatten()
        .copied()
        .collect()
}

fn max_abs(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.abs()).fold(0.0, f64::max)
}

fn deviation(got: &[Complex], want: &[Complex]) -> f64 {
    assert_eq!(got.len(), want.len(), "number of entries");
    got.iter()
        .zip(want)
        .fold(0.0f64, |m, (a, b)| m.max((*a - *b).abs()))
}

/// Poles ascending, with their residue matrices.
fn sort_bath(poles: &[f64], residues: &[Vec<Complex>]) -> (Vec<f64>, Vec<Vec<Complex>>) {
    let mut order: Vec<usize> = (0..poles.len()).collect();
    order.sort_by(|&a, &b| poles[a].partial_cmp(&poles[b]).unwrap());
    (
        order.iter().map(|&i| poles[i]).collect(),
        order.iter().map(|&i| residues[i].clone()).collect(),
    )
}

/// The value of `key` in the `summary.txt` of a reference.
fn summary_value(dir: &Path, key: &str) -> Option<f64> {
    std::fs::read_to_string(dir.join("summary.txt"))
        .ok()?
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            if parts.next() == Some(key) {
                parts.next().and_then(|v| v.parse().ok())
            } else {
                None
            }
        })
}

/// DMFT solutions of the given orders against the reference data, with
/// the hybridization compressed when `compression` is set.
fn check_dmft(case: &Case, orders: &[usize], bound: f64, compression: Option<(f64, usize)>) {
    let dir: PathBuf = testdata::dir(case.group, case.name);
    let h_loc: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
        .iter()
        .flatten()
        .copied()
        .collect();
    let n = h_loc.len().isqrt().trailing_zeros() as usize;
    let c_mats: Vec<Vec<Complex>> = (0..n)
        .map(|a| {
            testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                .iter()
                .flatten()
                .map(|&x| Complex::new(x, 0.0))
                .collect()
        })
        .collect();
    let fock = FockSpace::new(&h_loc, &c_mats, case.classes).unwrap();
    let itops = ImTimeOps::new(case.beta, 20.0 * case.beta, 1e-10);
    let mut dmft = BetheDmft::new(1.0);
    dmft.hyb_compression = compression;
    let initial = dmft.free_bath(&itops, n);
    let poles: Vec<f64> = itops.rf.iter().map(|&w| w / case.beta).collect();
    let occ: Vec<Vec<f64>> = (0..n).map(|a| fock.occupation(a)).collect();
    let h_op = fock
        .block_diagonal_operator(
            &(0..fock.dim * fock.dim)
                .map(|q| h_loc[q])
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let nu: Vec<f64> = testdata::read_complex(&dir, "nu.txt")
        .iter()
        .map(|row| row[0].im)
        .collect();
    for &order in orders {
        let reference = dir.join(format!("sc/m{order}"));
        let mut solver = Solver::new(&itops, &fock, &h_loc, &poles, &initial, order).unwrap();
        let start = std::time::Instant::now();
        let sol = dmft
            .run(&mut solver, order, &initial, &mut |p| {
                println!(
                    "    dmft iteration {:2}: err = {:.3e}, {} ppgf iterations, eta = {:+.9}, {} bath poles{}, {:.1} s",
                    p.iteration,
                    p.err,
                    p.ppgf_iterations,
                    p.eta,
                    p.poles,
                    if p.compression_failed { " (compression failed)" } else { "" },
                    p.seconds
                );
            })
            .unwrap();
        println!(
            "[{}/{} order {order}] {} DMFT iterations (TRIQS/xca {}), final err = {:.3e} (TRIQS/xca {:.3e}), {:.0} s",
            case.group,
            case.name,
            sol.iterations,
            summary_value(&reference, "dmft_iterations").unwrap(),
            sol.err,
            summary_value(&reference, "dmft_final_err").unwrap(),
            start.elapsed().as_secs_f64()
        );
        let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
        let mut worst = 0.0f64;
        let mut report = |what: &str, dev: f64, scale: f64| {
            println!(
                "    {what}: max deviation from TRIQS/xca = {dev:.3e} (reference scale {scale:.3e})"
            );
            worst = worst.max(dev / scale.max(1e-300));
            assert!(
                dev <= bound * scale,
                "{what}: deviates from TRIQS/xca by {dev:e}"
            );
        };
        report("eta", (sol.sc.eta - eta_ref).abs(), eta_ref.abs().max(1.0));
        for (what, mine, name) in [
            (
                "pseudo-particle propagator",
                sol.sc.ppgf.assembled(&fock),
                "G_nodes.txt",
            ),
            (
                "self-energy",
                sol.sc.sigma.assembled(&fock),
                "sigma_nodes.txt",
            ),
            ("single-particle G", sol.g_tau.clone(), "G_tau_nodes.txt"),
            (
                "hybridization on the nodes",
                sol.delta_nodes.clone(),
                "delta_nodes.txt",
            ),
        ] {
            let want = flat(&reference, name);
            report(what, deviation(&mine, &want), max_abs(&want));
        }
        let mine: Vec<Complex> = pole_sum_matsubara(&sol.coeffs, &sol.poles, &nu)
            .iter()
            .flatten()
            .copied()
            .collect();
        let want = flat(&reference, "delta_iw_nodes.txt");
        report(
            "hybridization on the Matsubara nodes",
            deviation(&mine, &want),
            max_abs(&want),
        );
        let number = |a: usize| {
            expectation(&itops, &fock, &sol.sc.ppgf, &fock.diagonal(|s| occ[a][s]))
                .unwrap()
                .re
        };
        let n_total: f64 = (0..n).map(number).sum();
        let e_loc = expectation(&itops, &fock, &sol.sc.ppgf, &h_op).unwrap().re;
        let mut observables: Vec<(&str, f64)> =
            vec![("n_total", n_total), ("E_int", e_loc + case.mu * n_total)];
        for (name, a, b) in [("docc", 0usize, 1usize), ("docc_0", 0, 1), ("docc_1", 2, 3)] {
            if b < n {
                let value = expectation(
                    &itops,
                    &fock,
                    &sol.sc.ppgf,
                    &fock.diagonal(|s| occ[a][s] * occ[b][s]),
                )
                .unwrap()
                .re;
                observables.push((name, value));
            }
        }
        for (name, got) in observables {
            let Some(want) = summary_value(&reference, &format!("obs_{name}")) else {
                continue;
            };
            let dev = (got - want).abs();
            println!(
                "    observable {name}: {got:.12} (TRIQS/xca {want:.12}), deviation {dev:.3e}"
            );
            assert!(dev <= bound.max(1e-9), "observable {name}");
        }
        if compression.is_some() {
            // The bath of the final solve against the one TRIQS/xca used (the
            // full DLR basis at first order). Two compressions of two slightly
            // different DMFT trajectories are compared as the functions they
            // represent; the positions of weakly determined poles follow the
            // trajectory and are only checked for their order of magnitude.
            let want = SumOfPoles::new(
                testdata::read_real(&reference, "hyb_poles.txt")
                    .iter()
                    .map(|row| row[0])
                    .collect(),
                testdata::read_complex(&reference, "hyb_coefs.txt"),
                n,
            );
            let got = SumOfPoles::new(sol.poles.clone(), sol.coeffs.clone(), n);
            let distance = compress::l2_difference(&got, &want, case.beta);
            let (got_poles, want_poles) = (
                sort_bath(&got.poles, &got.residues).0,
                sort_bath(&want.poles, &want.residues).0,
            );
            assert_eq!(got_poles.len(), want_poles.len(), "poles of the final bath");
            let dev_poles = got_poles
                .iter()
                .zip(&want_poles)
                .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
            let scale_poles = want_poles.iter().fold(0.0f64, |m, &p| m.max(p.abs()));
            if let Some(error) = sol.compression_error {
                let tolerance = compression.unwrap().0;
                println!(
                    "    compression of the final bath: {error:.3e} (tolerance {tolerance:.0e}), {} poles",
                    got_poles.len()
                );
                assert!(error <= tolerance, "the compression missed its tolerance");
            }
            println!(
                "    final bath: largest pole difference to the one of TRIQS/xca {dev_poles:.3e} (pole scale {scale_poles:.3e})"
            );
            assert!(dev_poles <= 1e-2 * scale_poles, "poles of the final bath");
            report(
                "distance of the final bath to the one of TRIQS/xca",
                distance,
                1.0,
            );
        }
        println!(
            "    worst deviation relative to the reference scale: {worst:.3e} (bound {bound:.0e})"
        );
    }
}

/// Heavy: minutes in release mode.
#[test]
#[ignore]
fn dmft_matches_triqs_xca() {
    check_dmft(&SINGLE, &[1, 2], 1e-5, None);
    check_dmft(&TWO, &[1, 2], 1e-5, None);
}

/// Heavy: the same solutions with the hybridization compressed before
/// every impurity solve, as the reference does (13 poles instead of 36
/// for the single-band model, 9 and 11 instead of 30 for the two-band
/// model). Minutes in release mode.
#[test]
#[ignore]
fn dmft_with_compression_matches_triqs_xca() {
    check_dmft(&SINGLE, &[1, 2, 3], 1e-5, Some((1e-9, 4)));
    check_dmft(&TWO, &[1, 2], 1e-5, Some((1e-8, 12)));
}

/// Heavy: the third order of the single-band model (tens of minutes
/// in release mode).
#[test]
#[ignore]
fn dmft_third_order_matches_triqs_xca() {
    check_dmft(&SINGLE, &[3], 1e-5, None);
}

/// Heavy: the third order of the two-band model with compressed
/// hybridizations (11 poles instead of 30). Hours in release mode.
#[test]
#[ignore]
fn dmft_two_band_third_order_with_compression_matches_triqs_xca() {
    check_dmft(&TWO, &[3], 1e-5, Some((1e-8, 12)));
}

/// One impurity solve of `order` at the hybridization of the reference
/// (the converged, compressed bath of `sc/m<M>`) against the reference
/// solution obtained with the same bath.
fn check_fixed_bath(case: &Case, order: usize, bound: f64) {
    let dir: PathBuf = testdata::dir(case.group, case.name);
    let reference = dir.join(format!("sc/m{order}"));
    let h_loc: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
        .iter()
        .flatten()
        .copied()
        .collect();
    let n = h_loc.len().isqrt().trailing_zeros() as usize;
    let c_mats: Vec<Vec<Complex>> = (0..n)
        .map(|a| {
            testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                .iter()
                .flatten()
                .map(|&x| Complex::new(x, 0.0))
                .collect()
        })
        .collect();
    let fock = FockSpace::new(&h_loc, &c_mats, case.classes).unwrap();
    let itops = ImTimeOps::new(case.beta, 20.0 * case.beta, 1e-10);
    let (poles, coeffs) = testdata::read_hybridization(&reference, n);
    let nu: Vec<f64> = testdata::read_complex(&dir, "nu.txt")
        .iter()
        .map(|row| row[0].im)
        .collect();
    let occ: Vec<Vec<f64>> = (0..n).map(|a| fock.occupation(a)).collect();
    let h_op = fock
        .block_diagonal_operator(
            &(0..fock.dim * fock.dim)
                .map(|q| h_loc[q])
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let mut solver = Solver::new(&itops, &fock, &h_loc, &poles, &coeffs, order).unwrap();
    println!(
        "[{}/{} order {order}] one impurity solve at the hybridization of the reference \
         ({} poles, tol {:.0e}); TRIQS/xca stopped at diff_G = {:.3e} after {} iterations",
        case.group,
        case.name,
        poles.len(),
        solver.tol,
        summary_value(&reference, "diff_G").unwrap(),
        summary_value(&reference, "n_ppsc_iter").unwrap()
    );
    let start = Instant::now();
    let sol = solver
        .solve_with_progress(&mut |it, diff, eta| {
            println!(
                "    ppgf iteration {it:3}: max |G_new - G| = {diff:.3e}, eta = {eta:+.9}, {:.1} s",
                start.elapsed().as_secs_f64()
            );
        })
        .unwrap();
    let g_tau = solver.green_function(&sol).unwrap();
    let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
    let report = |what: &str, dev: f64, scale: f64, limit: f64| {
        println!(
            "    {what}: max deviation from TRIQS/xca = {dev:.3e} \
             (reference scale {scale:.3e}, bound {limit:.0e})"
        );
        assert!(
            dev <= limit * scale,
            "{what}: deviates from TRIQS/xca by {dev:e}"
        );
    };
    report(
        "eta",
        (sol.eta - eta_ref).abs(),
        eta_ref.abs().max(1.0),
        bound,
    );
    for (what, mine, name) in [
        (
            "pseudo-particle propagator",
            sol.ppgf.assembled(&fock),
            "G_nodes.txt",
        ),
        ("self-energy", sol.sigma.assembled(&fock), "sigma_nodes.txt"),
        ("single-particle G", g_tau.clone(), "G_tau_nodes.txt"),
    ] {
        let want = flat(&reference, name);
        report(what, deviation(&mine, &want), max_abs(&want), bound);
    }
    let flat_pole_sum = |c: &[Vec<Complex>], w: &[f64]| -> Vec<Complex> {
        pole_sum_matsubara(c, w, &nu)
            .iter()
            .flatten()
            .copied()
            .collect()
    };
    // The reference stores its bath before the compression it applies
    // internally, so the comparisons of the hybridization are limited by
    // the compression error of the reference.
    let compression_bound = bound.max(1e-5);
    let bath = Hybridization::new(&itops, &poles, &coeffs).unwrap();
    let want = flat(&reference, "delta_nodes.txt");
    report(
        "hybridization on the nodes",
        deviation(&bath.values, &want),
        max_abs(&want),
        compression_bound,
    );
    let want = flat(&reference, "delta_iw_nodes.txt");
    report(
        "hybridization on the Matsubara nodes",
        deviation(&flat_pole_sum(&coeffs, &poles), &want),
        max_abs(&want),
        compression_bound,
    );
    let n2 = n * n;
    let mut coefs = vec![Complex::ZERO; itops.r * n2];
    itops.vals2coefs_columns_into(&g_tau, n2, &mut coefs);
    let by_pole: Vec<Vec<Complex>> = (0..itops.r)
        .map(|k| (0..n2).map(|q| coefs[k * n2 + q]).collect())
        .collect();
    let dlr_poles: Vec<f64> = itops.rf.iter().map(|&w| w / case.beta).collect();
    let want = flat(&reference, "G_iw_nodes.txt");
    report(
        "single-particle G on the Matsubara nodes",
        deviation(&flat_pole_sum(&by_pole, &dlr_poles), &want),
        max_abs(&want),
        bound,
    );
    let number = |a: usize| {
        expectation(&itops, &fock, &sol.ppgf, &fock.diagonal(|s| occ[a][s]))
            .unwrap()
            .re
    };
    let n_total: f64 = (0..n).map(number).sum();
    let e_loc = expectation(&itops, &fock, &sol.ppgf, &h_op).unwrap().re;
    let mut observables: Vec<(&str, f64)> =
        vec![("n_total", n_total), ("E_int", e_loc + case.mu * n_total)];
    for (name, a, b) in [("docc", 0usize, 1usize), ("docc_0", 0, 1), ("docc_1", 2, 3)] {
        if b < n {
            let value = expectation(
                &itops,
                &fock,
                &sol.ppgf,
                &fock.diagonal(|s| occ[a][s] * occ[b][s]),
            )
            .unwrap()
            .re;
            observables.push((name, value));
        }
    }
    for (name, got) in observables {
        let Some(want) = summary_value(&reference, &format!("obs_{name}")) else {
            continue;
        };
        let dev = (got - want).abs();
        println!("    observable {name}: {got:.12} (TRIQS/xca {want:.12}), deviation {dev:.3e}");
        assert!(dev <= bound.max(1e-9), "observable {name}");
    }
}

/// Impurity solves at the hybridization of the reference (its
/// converged bath) for the orders that take seconds.
#[test]
fn fixed_bath_matches_triqs_xca() {
    check_fixed_bath(&SINGLE, 1, 1e-6);
    check_fixed_bath(&SINGLE, 2, 1e-6);
    check_fixed_bath(&TWO, 1, 1e-6);
    check_fixed_bath(&TWO, 2, 1e-6);
}

/// Heavy: the third order of the two-band model at the hybridization of
/// the reference, one impurity solve instead of the DMFT loop (tens of
/// minutes in release mode).
#[test]
#[ignore]
fn dmft_two_band_third_order_matches_triqs_xca() {
    check_fixed_bath(&TWO, 3, 1e-6);
}
