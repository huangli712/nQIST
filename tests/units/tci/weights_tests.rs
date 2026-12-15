use super::Weights;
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
