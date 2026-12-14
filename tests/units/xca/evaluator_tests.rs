// Project : nQIST
// File    : tests/units/xca/evaluator_tests.rs
// Purpose : the `tests` module of `src/xca/evaluator.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::xca::sectors::atomic_ppgf;
use crate::xca::testdata::{self};
use std::path::{Path, PathBuf};

/// Reference cases of `data/triqs_xca`: (group, case, beta, lambda,
/// eps, class of every flavour, highest order of the bare reference
/// data).
const CASES: [(&str, &str, f64, f64, f64, &[usize], usize); 5] = [
    ("dimer", "beta16", 16.0, 320.0, 1e-10, &[0, 0], 4),
    ("eg_disc", "beta16", 16.0, 160.0, 1e-10, &[0, 1, 0, 1], 3),
    ("dimer", "beta2", 2.0, 40.0, 1e-10, &[0, 0], 5),
    ("eg_metal", "beta8", 8.0, 80.0, 1e-6, &[0, 1, 0, 1], 3),
    // a complex Hermitian H_loc and complex hybridization coefficients
    ("triangle", "beta5", 5.0, 100.0, 1e-10, &[0, 0, 0], 3),
];

type Case<'a> = (&'a str, &'a str, f64, f64, f64, &'a [usize], usize);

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

/// The largest absolute deviation of `got` from `want`, and the scale
/// of `want`.
fn deviation(got: &[Complex], want: &[Complex]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "number of entries");
    let scale = want.iter().map(|z| z.abs()).fold(0.0, f64::max);
    let dev = got
        .iter()
        .zip(want)
        .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
    (dev, scale)
}

/// Loads a reference case and runs `check` with an evaluator of its
/// atomic propagator.
fn with_setup(case: &Case, check: impl FnOnce(&Path, &FockSpace, &mut Evaluator, &Ppgf)) {
    let dir: PathBuf = testdata::dir(case.0, case.1);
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
    let fock = FockSpace::new(&h_loc, &c_mats, case.5).unwrap();
    let itops = ImTimeOps::new(case.2, case.3, case.4);
    let (g0, _) = atomic_ppgf(&fock, &h_loc, &itops);
    let (poles, coeffs) = testdata::read_hybridization(&dir, n);
    let mut ev = Evaluator::new(&itops, &fock, &poles, &coeffs).unwrap();
    check(&dir, &fock, &mut ev, &g0);
}

/// Compares every topology and the increments of the orders
/// `1..=max_order` with the bare reference data of a case. The bounds
/// are absolute, relative to the scale of the first-order
/// contribution: on the bare atomic propagator the higher-order
/// Green's function diagrams of the low-temperature reference cases
/// are of the order of the DLR noise (the one-line diagram vanishes by
/// particle-hole symmetry), and a reference of that size cannot bound
/// its own deviation.
fn check_orders(case: &Case, max_order: usize, tier: &str) {
    with_setup(case, |dir, fock, ev, g0| {
        let (scale_s, scale_g) = (
            max_abs(&flat(dir, "bare/sig_inc_m1.txt")),
            max_abs(&flat(dir, "bare/g_inc_m1.txt")),
        );
        let origin = format!("{}/{}", case.0, case.1);
        let check = |what: &str, dev: f64, scale: f64, reference: f64, bound: f64| {
            let note = if reference < 1e-6 * scale {
                " (reference at the DLR noise level)"
            } else {
                ""
            };
            println!(
                "[{tier}] {origin} {what}: max deviation from TRIQS/xca = {dev:.3e} (reference scale {reference:.3e}, first-order scale {scale:.3e}){note}"
            );
            assert!(dev <= bound, "{what}: deviates from TRIQS/xca by {dev:e}");
        };
        for order in 1..=max_order {
            for (t, topo) in connected_topologies(order).iter().enumerate() {
                let (dev_s, ref_s) = deviation(
                    &ev.self_energy_topology(g0, topo).unwrap().assembled(fock),
                    &flat(dir, &format!("bare/sigma_m{order}_topo{t}_raw.txt")),
                );
                let (dev_g, ref_g) = deviation(
                    &ev.green_function_topology(g0, topo).unwrap(),
                    &flat(dir, &format!("bare/g_m{order}_topo{t}_raw.txt")),
                );
                check(
                    &format!(
                        "order {order} topology {t} (sign {:+}) self-energy",
                        topo.sign
                    ),
                    dev_s,
                    scale_s,
                    ref_s,
                    1e-12 * scale_s,
                );
                check(
                    &format!(
                        "order {order} topology {t} (sign {:+}) Green's function",
                        topo.sign
                    ),
                    dev_g,
                    scale_g,
                    ref_g,
                    1e-10 * scale_g,
                );
            }
            let (dev_s, ref_s) = deviation(
                &ev.self_energy_order(g0, order).unwrap().assembled(fock),
                &flat(dir, &format!("bare/sig_inc_m{order}.txt")),
            );
            let (dev_g, ref_g) = deviation(
                &ev.green_function_order(g0, order).unwrap(),
                &flat(dir, &format!("bare/g_inc_m{order}.txt")),
            );
            check(
                &format!("order {order} self-energy increment"),
                dev_s,
                scale_s,
                ref_s,
                1e-12 * scale_s,
            );
            check(
                &format!("order {order} Green's function increment"),
                dev_g,
                scale_g,
                ref_g,
                1e-10 * scale_g,
            );
        }
    });
}

#[test]
fn low_orders_match_the_bare_reference() {
    check_orders(&CASES[0], 3, "default");
    check_orders(&CASES[1], 2, "default");
    check_orders(&CASES[2], 3, "default");
    check_orders(&CASES[3], 2, "default");
    check_orders(&CASES[4], 3, "default");
}

/// Heavy: the highest orders of the reference data (minutes, release
/// mode).
#[test]
#[ignore]
fn highest_orders_match_the_bare_reference() {
    for i in 0..CASES.len() {
        check_orders(&CASES[i], CASES[i].6, "heavy");
    }
}
