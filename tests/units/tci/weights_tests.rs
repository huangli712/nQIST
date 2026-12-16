use super::{StartUp, Weights};
use kadanoffbaym::weights::Integrator;

#[test]
fn the_rows_are_the_ones_of_kadanoff_baym_within_the_interval() {
    // Below the window the weights are the polynomial integration through
    // the nodes of the interval, the row of its length of the integrator
    // of that window; from the window on the Gregory row of its length of
    // the window: rows whose nodes all lie within the interval, as the
    // integrator of KadanoffBaym gives them.
    let (window, longest) = (5, 9);
    let weights = Weights::new(window, longest);
    // An interval without length has no integral.
    assert_eq!(weights.at(0, 0), 0.0);
    for length in 1..=longest {
        let integrator = Integrator::new(length.min(window) as i64);
        for j in 0..=length {
            let want = if length < window {
                integrator.xiw.at(0, length, j)
            } else {
                integrator.giw.at(length, j)
            };
            assert_eq!(
                weights.at(length, j),
                want,
                "the interval of {length} steps, the node {j}"
            );
        }
    }
}

/// The highest degree up to which the weights of the interval of
/// `length` steps integrate the monomials exactly, for the step one.
fn order(weights: &Weights, length: usize) -> usize {
    let mut highest = 0;
    for k in 0..14 {
        let sum: f64 = (0..=length)
            .map(|j| weights.at(length, j) * (j as f64).powi(k as i32))
            .sum();
        let exact = (length as f64).powi((k + 1) as i32) / (k + 1) as f64;
        if (sum - exact).abs() < 1e-10 * exact.max(1.0) {
            highest = k;
        } else {
            break;
        }
    }
    highest
}

#[test]
fn the_rows_integrate_the_monomials_up_to_the_odd_of_the_shorter_of_length_and_window() {
    // Measured: every row is exact up to the degree `min(length, window)`
    // rounded up to the odd. Over an interval shorter than the window the
    // weights are the polynomial integration through its nodes: the
    // trapezoid rule over one step, Simpson's rule over two, Boole's rule
    // over four. From the window on they are the Gregory rows of the
    // window, exact up to the degree 1, 3, 3, 5 and 5 for the windows 1
    // to 5. The orders are printed.
    for (window, longest) in [(1, 6), (2, 6), (3, 7), (4, 8), (5, 9)] {
        let weights = Weights::new(window, longest);
        let orders: Vec<String> = (1..=longest)
            .map(|length| {
                let k = order(&weights, length);
                assert!(
                    k >= (length.min(window)) | 1,
                    "the window {window}, the interval of {length} steps: exact up to x^{k} only"
                );
                format!("{length}:{k}")
            })
            .collect();
        println!(
            "the window {window}, the highest exact degree by length of the interval: {}",
            orders.join(" ")
        );
    }
}

#[test]
fn a_wider_window_integrates_a_smooth_function_far_better() {
    // `e^x` on `[0, 1]` with 16 steps. Measured: `3.7e-5` for the window
    // 1, the trapezoid rule with the end correction of KadanoffBaym, and
    // `1.5e-10` for the window 5, two hundred and fifty thousand times
    // better.
    let exact = 1.0f64.exp() - 1.0;
    let error = |window: usize| {
        let weights = Weights::new(window, 16);
        let step = 1.0 / 16.0;
        let sum: f64 = (0..=16)
            .map(|j| weights.at(16, j) * (step * j as f64).exp())
            .sum();
        (sum * step - exact).abs()
    };
    let (one, five) = (error(1), error(5));
    println!(
        "e^x on [0, 1] with 16 steps: the error of the window 1 {one:.3e}, of the window 5 {five:.3e}"
    );
    assert!(one < 1e-4, "the window 1: {one:e}");
    assert!(
        five < one / 1e4,
        "the window 5: {five:e} against the window 1: {one:e}"
    );
}

/// The highest degree up to which the `weights` of the nodes `0..`
/// integrate the monomials exactly over the interval `i0..=i1`, for the
/// step one.
fn exactness(weights: &[f64], i0: usize, i1: usize) -> usize {
    let mut highest = 0;
    for k in 0..14 {
        let sum: f64 = weights
            .iter()
            .enumerate()
            .map(|(j, w)| w * (j as f64).powi(k as i32))
            .sum();
        let exact =
            ((i1 as f64).powi((k + 1) as i32) - (i0 as f64).powi((k + 1) as i32)) / (k + 1) as f64;
        if (sum - exact).abs() < 1e-10 * exact.max(1.0) {
            highest = k;
        } else {
            break;
        }
    }
    highest
}

#[test]
fn the_start_up_rows_are_the_ones_of_kadanoff_baym() {
    // Over a stretch shorter than the window the rows are the start-up rows
    // of the Gregory weights of the window, the nodes of which reach the
    // window: the rows the reference kernel of nQIST sums. The polynomial
    // is the one of the integration weights of the window.
    for window in 1..=5 {
        let start = StartUp::new(window);
        assert_eq!(start.window(), window);
        let integrator = Integrator::new(window as i64);
        for length in 1..window {
            assert_eq!(start.row(length).len(), window + 1);
            for j in 0..=window {
                assert_eq!(
                    start.row(length)[j],
                    integrator.giw.at(length, j),
                    "the window {window}, the stretch of {length} steps, the node {j}"
                );
            }
        }
        for (i0, i1) in [(0, window), (window - 1, window), (window / 2, window)] {
            assert_eq!(start.polynomial(i0, i1).len(), window + 1);
            for j in 0..=window {
                assert_eq!(
                    start.polynomial(i0, i1)[j],
                    integrator.xiw.at(i0, i1, j),
                    "the window {window}, the interval {i0}..={i1}, the node {j}"
                );
            }
        }
    }
}

#[test]
fn the_start_up_rows_integrate_the_monomials_up_to_the_window() {
    // Measured: a start-up row, whose nodes reach the window, integrates
    // the monomials exactly up to the degree of the window over its
    // stretch, as the comment of the reference kernel promises; so does
    // the polynomial over an interval no longer than the window. The
    // degrees are printed.
    for window in 1..=5 {
        let start = StartUp::new(window);
        let rows: Vec<String> = (1..window)
            .map(|length| {
                let k = exactness(start.row(length), 0, length);
                assert!(
                    k >= window,
                    "the window {window}, the stretch of {length} steps: exact up to x^{k} only"
                );
                format!("{length}:{k}")
            })
            .collect();
        let polynomials: Vec<String> = [(0, window), (window - 1, window), (window / 2, window)]
            .into_iter()
            .map(|(i0, i1)| {
                let k = exactness(&start.polynomial(i0, i1), i0, i1);
                assert!(
                    k >= window,
                    "the window {window}, the interval {i0}..={i1}: exact up to x^{k} only"
                );
                format!("{i0}-{i1}:{k}")
            })
            .collect();
        println!(
            "the window {window}, the highest exact degree: of the start-up rows by length {} and of the polynomials by interval {}",
            rows.join(" "),
            polynomials.join(" ")
        );
    }
}

#[test]
fn the_boundary_convolution_is_the_one_of_kadanoff_baym() {
    // Over a stretch shorter than the window the table of the boundary
    // convolution is the one of the integrator of KadanoffBaym, entry by
    // entry: the integral of the product of the polynomials of the window
    // through the nodes of either end of the stretch. Summed over one of
    // its nodes, an entry leaves the polynomial integration of the window
    // over the stretch of the Lagrange polynomial of the other node, the
    // weights `polynomial(0, length)`: the two tables agree with each
    // other. The largest deviation is printed.
    let mut largest = 0.0f64;
    for window in 1..=5 {
        let start = StartUp::new(window);
        let integrator = Integrator::new(window as i64);
        for length in 1..window {
            for i in 0..=window {
                for j in 0..=window {
                    assert_eq!(
                        start.boundary(length, i, j),
                        integrator.bcw.at(length, i, j),
                        "the window {window}, the stretch of {length} steps, the nodes {i} and {j}"
                    );
                }
                let over_j: f64 = (0..=window).map(|j| start.boundary(length, i, j)).sum();
                let over_i: f64 = (0..=window).map(|j| start.boundary(length, j, i)).sum();
                for sum in [over_i, over_j] {
                    let deviation = (sum - start.polynomial(0, length)[i]).abs();
                    largest = largest.max(deviation);
                    assert!(
                        deviation < 1e-12,
                        "the window {window}, the stretch of {length} steps, the node {i}: {sum:e}"
                    );
                }
            }
        }
    }
    println!("the boundary convolution against the polynomial weights: {largest:.3e}");
}
