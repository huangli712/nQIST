// Project : nQIST
// File    : tests/units/tci/forms_tests.rs
// Purpose : the integrals of Form S: the tensor-product Gauss-Legendre
//           rule on the unit cube mapped smoothly onto the ordered
//           simplex of the inner vertices of a chain, against closed
//           forms.

use std::num::NonZeroUsize;

use super::*;
use crate::tci::contour::Branch;
use crate::tci::interp::Site;
use crate::tci::{PivotSearch, TciError, TciOptions, Termination};
use kadanoffbaym::complex::Complex;

/// The options of the default layer of these tests: twelve nodes per
/// coordinate and the relative tolerance 1e-9.
fn options() -> FormOptions {
    FormOptions {
        sites: 12,
        checks: 200,
    }
}

/// The settings of the interpolations of the same tests: the relative
/// tolerance 1e-9, the block rook search and the seed 0x5EED_0002.
fn fit() -> TciOptions {
    TciOptions {
        tolerance: 1e-9,
        search: PivotSearch::BlockRook,
        seed: 0x5EED_0002,
        ..TciOptions::default()
    }
}

/// The size of a complex number.
fn size(z: Complex) -> f64 {
    z.re.hypot(z.im)
}

/// The product of `exp(x)` over the inner vertices of `sites`.
fn exponential(sites: &[Site]) -> Complex {
    sites[1..sites.len() - 1]
        .iter()
        .map(|site| Complex::new(site.time.exp(), 0.0))
        .fold(Complex::new(1.0, 0.0), |product, factor| product * factor)
}

/// A chain across two stretches: two inner vertices on the imaginary
/// stretch `2..5` and one on the forward stretch `0..7`.
fn across() -> Chain {
    let imaginary = Stretch::new(Branch::Imaginary, 2.0, 5.0);
    let forward = Stretch::new(Branch::Forward, 0.0, 7.0);
    Chain::across(
        imaginary.site(2.0),
        (2, imaginary),
        (1, forward),
        forward.site(7.0),
    )
}

#[test]
fn the_legendre_rule_integrates_polynomials_exactly() {
    // With five nodes the rule is exact up to the degree nine; every
    // node lies inside the unit interval, in increasing order, and the
    // weights add up to one.
    let (nodes, weights) = gauss_legendre(NonZeroUsize::new(5).unwrap());
    assert_eq!(nodes.len(), 5);
    assert!(nodes.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(nodes.iter().all(|&x| 0.0 < x && x < 1.0));
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    for degree in 0..=9 {
        let integral: f64 = nodes
            .iter()
            .zip(&weights)
            .map(|(&x, &w)| w * x.powi(degree))
            .sum();
        assert!(
            (integral - 1.0 / (degree + 1) as f64).abs() < 1e-14,
            "the degree {degree}: {integral:e}"
        );
    }
}

#[test]
fn the_sites_run_along_the_chain() {
    // On the imaginary stretch `1..5` the smooth map sends the cube
    // coordinates 0.3 and 0.9 to the times 2.2 and 4.72; a chain across
    // two stretches takes its inner vertices from the stretches in turn.
    let imaginary = Stretch::new(Branch::Imaginary, 1.0, 5.0);
    let chain = Chain::along(imaginary, 2);
    let sites = chain.sites(&[0.3, 0.9]);
    assert_eq!(sites.len(), 4);
    assert!(
        sites
            .iter()
            .all(|site| matches!(site.branch, Branch::Imaginary))
    );
    assert!((sites[0].time - 1.0).abs() < 1e-12);
    assert!((sites[1].time - 2.2).abs() < 1e-12, "{}", sites[1].time);
    assert!((sites[2].time - 4.72).abs() < 1e-12, "{}", sites[2].time);
    assert!((sites[3].time - 5.0).abs() < 1e-12);
    assert!(sites.windows(2).all(|pair| pair[0].time <= pair[1].time));

    let chain = across();
    assert_eq!(chain.coordinates(), 3);
    let sites = chain.sites(&[0.5, 0.5, 0.5]);
    assert_eq!(sites.len(), 5);
    assert!(matches!(sites[0].branch, Branch::Imaginary));
    assert!(matches!(sites[1].branch, Branch::Imaginary));
    assert!(matches!(sites[3].branch, Branch::Forward));
    assert!(matches!(sites[4].branch, Branch::Forward));
    assert!((sites[1].time - 3.5).abs() < 1e-12, "{}", sites[1].time);
    assert!((sites[2].time - 4.25).abs() < 1e-12, "{}", sites[2].time);
    assert!((sites[3].time - 3.5).abs() < 1e-12, "{}", sites[3].time);
    assert!((sites[4].time - 7.0).abs() < 1e-12);
}

#[test]
fn the_weights_sum_to_the_volume_of_the_simplexes() {
    // Two inner vertices on a stretch of the length 3 and one on a
    // stretch of the length 7: the volumes of the ordered simplices,
    // 3^2 / 2! and 7, 31.5 together, whatever the number of nodes.
    let chain = across();
    for count in [3usize, 4, 7] {
        let (nodes, gauss) = gauss_legendre(NonZeroUsize::new(count).unwrap());
        let weights = chain.weights(&nodes, &gauss);
        assert_eq!(weights.len(), 3);
        let mut total = 0.0;
        for &a in &weights[0] {
            for &b in &weights[1] {
                for &c in &weights[2] {
                    total += a * b * c;
                }
            }
        }
        assert!((total - 31.5).abs() < 1e-12, "{count} nodes: {total:e}");
    }
}

#[test]
fn the_integral_of_the_unit_integrand_is_the_volume() {
    // The integrand is one everywhere: a tensor of the rank one, and
    // the integral is the volume of the ordered simplices.
    let integral = integrate(&across(), &|_| Complex::new(1.0, 0.0), &options(), &fit())
        .unwrap()
        .unwrap();
    assert!(
        matches!(integral.termination, Termination::Converged),
        "{:?}",
        integral.termination
    );
    assert!(
        integral.ranks.iter().all(|&rank| rank == 1),
        "{:?}",
        integral.ranks
    );
    assert!(
        size(integral.value - Complex::new(31.5, 0.0)) < 1e-12,
        "{}",
        integral.value
    );
}

#[test]
fn the_cube_integral_is_the_integral_on_the_simplex() {
    // A product of one and the same function of every inner vertex is
    // symmetric, so its integral over the ordered simplex of `count`
    // vertices is the `count`-th power of its integral over the
    // stretch over `count!`.
    let stretch = Stretch::new(Branch::Imaginary, 0.2, 1.7);
    let over = 1.7f64.exp() - 0.2f64.exp();
    for count in 1..=3 {
        let chain = Chain::along(stretch, count);
        let integral = integrate(&chain, &exponential, &options(), &fit())
            .unwrap()
            .unwrap();
        let factorial = (1..=count).map(|k| k as f64).product::<f64>();
        let want = over.powi(count as i32) / factorial;
        assert!(
            matches!(integral.termination, Termination::Converged),
            "{count} vertices: {:?}",
            integral.termination
        );
        assert!(
            size(integral.value - Complex::new(want, 0.0)) < 1e-7 * want,
            "{count} vertices: {} against {want}",
            integral.value
        );
        assert!(
            integral.pointwise < 1e-7 * want,
            "{count} vertices: {}",
            integral.pointwise
        );
    }
}

/// The large-grid benchmark of the Form S core: a smooth four-vertex
/// chain on 64 Gauss-Legendre nodes per coordinate at the tolerance
/// `1e-7`. Ignored as a benchmark; run with `--ignored --nocapture` to
/// read the rank, the error estimate and the evaluation count. The
/// chain orders the
/// four inner vertices in `[0, 12]`; in the gap variables the integral
/// of `exp(t_2 + t_3 + t_4 + t_5)` is the Dirichlet form of the
/// exponents `(4, 3, 2, 1, 0)`,
/// `e^48/24 - e^36/6 + e^24/4 - e^12/6 + 1/24`, and the value is
/// checked against it (the errors of the core are absolute: the
/// integrand reaches `e^48`).
#[test]
#[ignore = "benchmark: the large-grid Form S integral (64 nodes, 4 vertices) against its closed form"]
fn tci_large_grid_benchmark() {
    let stretch = Stretch::new(Branch::Imaginary, 0.0, 12.0);
    let chain = Chain::along(stretch, 4);
    let settings = FormOptions {
        sites: 64,
        checks: 200,
    };
    let fit = TciOptions {
        tolerance: 1e-7,
        search: PivotSearch::BlockRook,
        ..TciOptions::default()
    };
    let start = std::time::Instant::now();
    let integral = integrate(&chain, &exponential, &settings, &fit)
        .unwrap()
        .expect("a non-zero smooth integrand");
    let elapsed = start.elapsed();
    let e = 12.0f64.exp();
    let exact = ((e.powi(4) / 24.0 - e.powi(3) / 6.0) + e * e / 4.0) - e / 6.0 + 1.0 / 24.0;
    let relative = size(integral.value - Complex::new(exact, 0.0)) / exact;
    println!(
        "TCI large-grid benchmark: termination {:?}, ranks {:?}, error {:.3e}, pointwise {:.3e}, evaluations {}, value {:.9e}, exact {:.9e}, relative {:.3e}, {:.2} s",
        integral.termination,
        integral.ranks,
        integral.error,
        integral.pointwise,
        integral.evaluations,
        integral.value.re,
        exact,
        relative,
        elapsed.as_secs_f64()
    );
    assert!(matches!(integral.termination, Termination::Converged));
    assert!(integral.ranks.iter().all(|&r| r <= settings.sites));
    assert!(integral.evaluations > 0);
    assert!(
        relative < 1e-6,
        "the integral {} against the closed form {exact:e}: relative {relative:e}",
        integral.value
    );
}

#[test]
fn a_vanishing_integrand_has_no_integral() {
    // There is no tolerance scale to interpolate against.
    let chain = Chain::along(Stretch::new(Branch::Imaginary, 0.0, 1.0), 1);
    assert!(
        integrate(&chain, &|_| Complex::ZERO, &options(), &fit())
            .unwrap()
            .is_none()
    );
}

#[test]
fn without_nodes_there_is_no_integral() {
    let chain = Chain::along(Stretch::new(Branch::Imaginary, 0.0, 1.0), 1);
    let settings = FormOptions {
        sites: 0,
        ..options()
    };
    assert!(matches!(
        integrate(&chain, &exponential, &settings, &fit()),
        Err(TciError::EmptyDimension { at: 0 })
    ));
}
