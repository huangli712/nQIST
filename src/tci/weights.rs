// Project : nQIST
// File    : src/tci/weights.rs
// Purpose : the Gregory weights of the rule of the grid of the skeletons,
//           without the start-up rows.

use kadanoffbaym::weights::Integrator;

/// The weights of the rule of the grid of the skeletons, without the
/// start-up rows. The integral over an interval of `length` steps takes,
/// from the `window` on, the row `length` of the Gregory weights of that
/// window: a regular row, whose nodes lie within the interval; over a
/// shorter interval, the polynomial integration through the nodes of the
/// interval. Every row integrates the monomials exactly up to the smallest
/// odd degree that is at least the shorter of the length and the window,
/// as measured: the trapezoid rule over one step, Simpson's rule over
/// two, Boole's rule over four, and the Gregory rows of the windows 1 to
/// 5 up to the degrees 1, 3, 3, 5 and 5. The rows of a wider window on an
/// interval shorter than it would be its start-up rows, whose nodes
/// reach beyond the interval, where a nested integral cannot follow them.
pub struct Weights {
    /// The weights of the intervals of `0..=longest` steps:
    /// `rows[length][j]` weighs the node `j` of the interval of `length`
    /// steps.
    rows: Vec<Vec<f64>>,
}

impl Weights {
    /// The weights of the intervals of up to `longest` steps for the
    /// window `window`, kept between one step and five, the widest window
    /// of the integrator of KadanoffBaym.
    pub fn new(window: usize, longest: usize) -> Self {
        let window = window.clamp(1, 5);
        let rows = (0..=longest).map(|length| row(window, length)).collect();
        Self { rows }
    }

    /// The weight of the node `j` of the interval of `length` steps, for
    /// `j <= length <= longest`.
    pub fn at(&self, length: usize, j: usize) -> f64 {
        self.rows[length][j]
    }
}

/// The weights of the interval of `length` steps for the window `window`:
/// none for an interval without length; the polynomial integration through
/// the nodes of the interval below the window; the Gregory row of the
/// window from it on.
fn row(window: usize, length: usize) -> Vec<f64> {
    if length == 0 {
        return vec![0.0];
    }
    if length < window {
        // The polynomial integration from the first node to the last of
        // the interval, through its nodes.
        let integrator = Integrator::new(length as i64);
        return (0..=length)
            .map(|j| integrator.xiw.at(0, length, j))
            .collect();
    }
    let integrator = Integrator::new(window as i64);
    (0..=length).map(|j| integrator.giw.at(length, j)).collect()
}

#[cfg(test)]
#[path = "../../tests/units/tci/weights_tests.rs"]
mod tests;
