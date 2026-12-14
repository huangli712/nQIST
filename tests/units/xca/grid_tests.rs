// Project : nQIST
// File    : tests/units/xca/grid_tests.rs
// Purpose : the `tests` module of `src/xca/grid.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::xca::testdata;
use std::path::Path;

/// Reference cases of `data/triqs_xca/dlr`: (case, lambda, eps).
const CASES: [(&str, f64, f64); 4] = [
    ("beta2_lamb40_eps1e-10", 40.0, 1e-10),
    ("beta16_lamb320_eps1e-10", 320.0, 1e-10),
    ("beta8_lamb80_eps1e-06", 80.0, 1e-6),
    ("beta10_lamb60_eps1e-10", 60.0, 1e-10),
];

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m: f64, x| m.max(x.abs()))
}

/// Largest absolute deviation of `got` from `want`, and the scale of `want`.
fn deviation(got: &[f64], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "rank");
    let dev = got
        .iter()
        .zip(want)
        .fold(0.0, |m: f64, (&a, &b)| m.max((a - b).abs()));
    (dev, max_abs(want))
}

fn column(dir: &Path, name: &str) -> Vec<f64> {
    testdata::read_real(dir, name)
        .iter()
        .map(|row| row[0])
        .collect()
}

#[test]
fn pivrgs_finds_the_rank_of_a_low_rank_matrix() {
    // deterministic pseudo-random rank-5 matrix, 40 x 30
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let (m, n, rank) = (40usize, 30usize, 5usize);
    let mut u = vec![0.0; m * rank];
    let mut v = vec![0.0; rank * n];
    for x in u.iter_mut().chain(v.iter_mut()) {
        *x = rnd();
    }
    let mut a = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..rank {
                s += u[i * rank + k] * v[k * n + j];
            }
            a[i * n + j] = s;
        }
    }
    let (norms, piv) = pivrgs(&a, m, n, 1e-10);
    println!(
        "pivrgs on a {m} x {n} matrix of rank {rank}: {} pivots, residual norms^2 {:?}",
        piv.len(),
        norms
    );
    assert_eq!(piv.len(), rank, "pivrgs must select exactly the rank");
}

#[test]
fn gauss_legendre_nodes_and_weights() {
    let (x, w) = gauss_legendre(P);
    for i in 0..P {
        assert!(
            (x[i] + x[P - 1 - i]).abs() < 1e-14,
            "the nodes must be symmetric"
        );
        assert!(
            (w[i] - w[P - 1 - i]).abs() < 1e-14,
            "the weights must be symmetric"
        );
    }
    // Gauss-Legendre quadrature is exact for polynomials up to degree 2P - 1
    for degree in [0usize, 1, 20, 2 * P - 1] {
        let exact = if degree % 2 == 1 {
            0.0
        } else {
            2.0 / (degree as f64 + 1.0)
        };
        let got: f64 = x
            .iter()
            .zip(&w)
            .map(|(&xi, &wi)| wi * xi.powi(degree as i32))
            .sum();
        assert!(
            (got - exact).abs() < 1e-13,
            "degree {degree}: {got} instead of {exact}"
        );
    }
    println!(
        "gauss_legendre({P}): sum of weights - 2 = {:.3e}",
        w.iter().sum::<f64>() - 2.0
    );
}

#[test]
fn dlr_frequencies_match_cppdlr() {
    for (case, lambda, eps) in CASES {
        let want = column(&testdata::dir("dlr", case), "rfnodes.txt");
        let (got, norms) = select_rf(lambda, eps);
        let (dev, scale) = deviation(&got, &want);
        println!(
            "{case}: r = {}, max |dlr_rf - cppdlr| = {dev:.3e} (scale {scale:.3e}), \
             smallest selected residual norm^2 = {:.3e} (eps^2 = {:.3e})",
            want.len(),
            norms.last().copied().unwrap_or(0.0),
            eps * eps
        );
        assert!(
            dev <= 1e-13 * scale,
            "{case}: the frequencies differ from cppdlr by {dev:e}"
        );
    }
}

#[test]
fn dlr_times_match_cppdlr() {
    for (case, lambda, _) in CASES {
        let dir = testdata::dir("dlr", case);
        let rf = column(&dir, "rfnodes.txt");
        let want = column(&dir, "itnodes_raw.txt");
        let want_cf = testdata::read_real(&dir, "cf2it.txt");
        let (t, cf2it) = dlr_it(lambda, &rf);
        let (dev, scale) = deviation(&t, &want);
        let dev_cf = (0..rf.len())
            .flat_map(|i| (0..rf.len()).map(move |j| (i, j)))
            .fold(0.0, |m: f64, (i, j)| {
                m.max((cf2it[i * rf.len() + j] - want_cf[i][j]).abs())
            });
        println!(
            "{case}: max |dlr_it - cppdlr| = {dev:.3e} (scale {scale:.3e}), max |cf2it - cppdlr| = {dev_cf:.3e}"
        );
        assert!(
            dev <= 1e-13 * scale,
            "{case}: the time nodes differ from cppdlr by {dev:e}"
        );
        assert!(
            dev_cf <= 1e-15,
            "{case}: the node matrix differs from cppdlr by {dev_cf:e}"
        );
    }
}

#[test]
fn dlr_if_frequencies_match_cppdlr() {
    // (group, case, beta, lambda, eps, file holding the nodes i (2n+1) pi / beta)
    let cases = [
        ("dmft_single", "beta10", 10.0, 200.0, 1e-10, "nu.txt"),
        ("dmft_two", "beta5", 5.0, 100.0, 1e-10, "nu.txt"),
        ("compress", "dimer16", 16.0, 320.0, 1e-10, "Z.txt"),
        ("compress", "two_conv_m3", 5.0, 100.0, 1e-10, "Z.txt"),
        ("compress", "single_conv_m2", 10.0, 200.0, 1e-10, "Z.txt"),
    ];
    for (group, case, beta, lambda, eps, file) in cases {
        let dir = testdata::dir(group, case);
        let want: Vec<i64> = testdata::read_complex(&dir, file)
            .iter()
            .map(|row| {
                let c = row[0];
                assert_eq!(c.re, 0.0, "the nodes are purely imaginary");
                ((c.im * beta / PI - 1.0) / 2.0).round() as i64
            })
            .collect();
        let got = dlr_if(lambda, &dlr_rf(lambda, eps));
        assert_eq!(got.len(), want.len(), "{group}/{case}");
        let mismatches = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!(
            "{group}/{case}: r = {}, mismatching DLR imaginary-frequency indices: {mismatches}",
            got.len()
        );
        assert_eq!(got, want, "{group}/{case}");
    }
}
