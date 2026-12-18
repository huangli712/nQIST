// Project : nQIST
// File    : src/tci/weights.rs
// Purpose : the Gregory weights of the rule of the grid of the skeletons,
//           without the start-up rows, and the tables of the reference
//           kernel of nQIST over the short intervals, for the rings of the
//           Green's function.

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
    /// The window, the order of the Gregory weights.
    window: usize,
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
        Self { window, rows }
    }

    /// The weight of the node `j` of the interval of `length` steps, for
    /// `j <= length <= longest`.
    pub fn at(&self, length: usize, j: usize) -> f64 {
        self.rows[length][j]
    }

    /// The window.
    pub fn window(&self) -> usize {
        self.window
    }

    /// Fills `out` with the nodes and the weights, in the units of the
    /// step, of the integral of a vertex over an interval of the grid of
    /// the length `length` from the distance `from` up to its end: over an
    /// interval of the grid at least the window long the row of the grid
    /// over its nodes; over a shorter one (or one off the grid) the
    /// interval is subdivided into `window` sub-intervals with the row of
    /// the window. Nodes of weight zero are left out.
    pub(crate) fn nodes(&self, out: &mut Vec<(f64, f64)>, length: f64, from: f64) {
        out.clear();
        let span = length - from;
        if span <= 0.0 {
            return;
        }
        let steps = span as usize;
        if span == steps as f64 && steps >= self.window {
            for i in 0..=steps {
                let weight = self.at(steps, i);
                if weight != 0.0 {
                    out.push((from + i as f64, weight));
                }
            }
        } else {
            let part = span / self.window as f64;
            for i in 0..=self.window {
                let weight = self.at(self.window, i) * part;
                if weight != 0.0 {
                    out.push((from + i as f64 * part, weight));
                }
            }
        }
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

/// The rows of the reference kernel of nQIST over the intervals up to its
/// window, for the rings whose integrals are not nested, the ones of the
/// Green's function: over a stretch shorter than the window, the start-up
/// row of the Gregory weights, whose `window + 1` nodes reach up to the
/// window; over a sub-interval no longer than the window, the polynomial
/// of the window through the first `window + 1` nodes of the array; over
/// such a stretch too, the table of the boundary convolution of the
/// window, which integrates the product of the polynomials of two
/// functions through the `window + 1` nodes of either end of the stretch.
/// [`Weights`] keeps to the nodes of the interval, as the nested integrals
/// of the chains have to; from the window on both are the same rows.
pub struct StartUp {
    /// The window, the order of the Gregory weights.
    window: usize,
    /// The start-up rows: `rows[length - 1][j]` weighs the node `j <= window`
    /// of the stretch of `length` steps, `0 < length < window`.
    rows: Vec<Vec<f64>>,
    /// The tables of the boundary convolution of the window:
    /// `convolution[(length - 1) * side * side + i * side + j]`, `side`
    /// the window plus one, weighs the node `i` against the node `j` over
    /// the stretch of `length` steps, `0 < length < window`.
    convolution: Vec<f64>,
    /// The tables of the window, for the polynomial integration weights.
    integrator: Integrator,
}

impl StartUp {
    /// The rows of the window `window`, kept between one step and five as
    /// the integrator of KadanoffBaym requires.
    pub fn new(window: usize) -> Self {
        let window = window.clamp(1, 5);
        let integrator = Integrator::new(window as i64);
        let rows = (1..window)
            .map(|length| {
                (0..=window)
                    .map(|j| integrator.giw.at(length, j))
                    .collect::<Vec<f64>>()
            })
            .collect();
        let convolution_of = &integrator.bcw;
        let convolution = (1..window)
            .flat_map(|length| {
                (0..=window)
                    .flat_map(move |i| (0..=window).map(move |j| convolution_of.at(length, i, j)))
            })
            .collect();
        Self {
            window,
            rows,
            convolution,
            integrator,
        }
    }

    /// The window.
    pub fn window(&self) -> usize {
        self.window
    }

    /// The start-up row of the stretch of `length` steps, `0 < length <
    /// window`: the weights of its `window + 1` nodes, `0..=window`.
    ///
    /// # Panics
    ///
    /// Outside `0 < length < window`.
    pub fn row(&self, length: usize) -> &[f64] {
        &self.rows[length - 1]
    }

    /// The weight of the boundary convolution over the stretch of
    /// `length` steps, `0 < length < window`: the node `i` of the first
    /// factor, a function of the distance from the end of the stretch,
    /// against the node `j` of the second, a function of the distance from
    /// its start, `i, j <= window`; the integral of the product of their
    /// polynomials of the window through the `window + 1` nodes.
    ///
    /// # Panics
    ///
    /// Outside `0 < length < window`.
    pub fn boundary(&self, length: usize, i: usize, j: usize) -> f64 {
        let side = self.window + 1;
        self.convolution[(length - 1) * side * side + i * side + j]
    }

    /// The weights of the integral over the offsets `i0..=i1` of the
    /// polynomial of the window through the nodes `0..=window`.
    pub fn polynomial(&self, i0: usize, i1: usize) -> Vec<f64> {
        (0..=self.window)
            .map(|j| self.integrator.xiw.at(i0, i1, j))
            .collect()
    }
}

#[cfg(test)]
#[path = "../../tests/units/tci/weights_tests.rs"]
mod tests;
