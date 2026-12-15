// Project : nQIST
// File    : src/tci/green.rs
// Purpose : the Green's function of the skeleton rings of the hybridization
//           expansion on a state of propagators, anchor by anchor.

use std::num::NonZeroUsize;

use kadanoffbaym::complex::Complex;

use super::contour::{Branch, Point};
use super::integrand::{Coincident, Line, Pair, Ring, State, green};
use super::options::TciError;
use super::weights::Weights;

/// The factor that turns the rings, read in the primitive convention,
/// into the Green's function nQIST stores: `1/i`.
const STORED: Complex = Complex::new(0.0, -1.0);

/// Why the rings of an order are not integrated at an anchor.
const BEYOND: &str = "the rings of the third order and beyond are not integrated at an anchor";
/// Why the rings of an order are not integrated between two real times.
const ON_THE_REAL_TIMES: &str =
    "the rings of the third order and beyond are not integrated between two real times";

/// The Green's functions of pairs of impurity operators on a state of
/// propagators, in the components nQIST stores.
pub struct Green<'a, 'p, 'l> {
    /// The state the rings are read on.
    pub state: &'a State<'p>,
    /// The hybridization lines.
    pub lines: &'a [Line<'l>],
    /// The pairs whose Green's functions are built, by the index `pair`
    /// of the methods.
    pub pairs: Vec<Pair>,
    /// The weights of the rule of the grid, without the start-up rows:
    /// the window of the solver.
    pub weights: Weights,
    /// The steps of the imaginary and of the real grid.
    pub steps: (f64, f64),
}

/// A point of the imaginary axis.
fn point(index: usize) -> Point {
    Point {
        branch: Branch::Imaginary,
        index,
    }
}

/// A point of the forward branch.
fn forward(index: usize) -> Point {
    Point {
        branch: Branch::Forward,
        index,
    }
}

/// A point of the backward branch.
fn backward(index: usize) -> Point {
    Point {
        branch: Branch::Backward,
        index,
    }
}

impl Green<'_, '_, '_> {
    /// The Matsubara component of the Green's function of the pair `pair`
    /// at the point `m` of the imaginary axis, as nQIST stores it, summed
    /// over the orders `1..=order`: the rings from the origin to `I(m)`.
    /// The first order is the closure of NCA, the product at the two
    /// points; the second one is integrated by the rule of the grid, its
    /// vertices in front of the vertex annihilation on the stretch up to
    /// `I(m)` and the ones behind it from `I(m)` to the end of the axis.
    /// Every order enters times `1/i`.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the second order.
    pub fn matsubara(
        &self,
        pair: usize,
        order: NonZeroUsize,
        m: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 2 {
            return Err(TciError::BadOptions(BEYOND));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[point(0), point(m)], Coincident::Later);
        }
        if order.get() == 2 {
            // The two vertices of the second order.
            let measure = Complex::new(self.steps.0 * self.steps.0, 0.0);
            for ring in rings(2).iter().filter(|ring| ring.vertex == pair) {
                data += self.grid(ring, m) * measure;
            }
        }
        Ok(data * STORED)
    }

    /// The nested Gregory integral of the ring at the anchor `m`, in the
    /// units of the grid: the vertices in front of the vertex annihilation
    /// run from the vertex before them up to `I(m)`, the ones behind it
    /// from `I(m)` up to the end of the axis, in the order of the ring. An
    /// interval without length contributes nothing.
    fn grid(&self, ring: &Ring<'_>, m: usize) -> Complex {
        let mut z = vec![point(0); ring.ops.len()];
        z[ring.p] = point(m);
        let end = self.state.path.ntau();
        self.level(ring, &mut z, m, end, 1, 0)
    }

    /// The position `w` of the ring on [`Self::grid`]: its vertex runs on
    /// its stretch from `previous`, the vertex before it.
    fn level(
        &self,
        ring: &Ring<'_>,
        z: &mut [Point],
        m: usize,
        end: usize,
        w: usize,
        previous: usize,
    ) -> Complex {
        if w == z.len() {
            return ring.value(self.state, z, Coincident::Later);
        }
        if w == ring.p {
            // The vertex annihilation sits at `I(m)`; the stretch behind
            // it starts there.
            return self.level(ring, z, m, end, w + 1, m);
        }
        let hi = if w < ring.p { m } else { end };
        if previous == hi {
            return Complex::ZERO;
        }
        let mut total = Complex::ZERO;
        for x in previous..=hi {
            z[w] = point(x);
            let weight = Complex::new(self.weights.at(hi - previous, x - previous), 0.0);
            total += self.level(ring, z, m, end, w + 1, x) * weight;
        }
        total
    }

    /// The greater component of the Green's function of the pair `pair`
    /// between the forward steps `j <= n`, as nQIST stores it, summed over
    /// the orders `1..=order`: the first order is the closure of NCA, the
    /// ring read at the two points with the vertex creation at `F(j)`; the
    /// second one is integrated by the rule of the grid with its vertex in
    /// front of the vertex annihilation from `F(j)` up to `F(n)`, the
    /// vertex behind it on the backward branch, on the imaginary axis or
    /// from the origin up to `F(j)`.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the second order.
    pub fn greater(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 2 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[forward(j), forward(n)], Coincident::Later);
        }
        if order.get() == 2 {
            for ring in rings(2).iter().filter(|ring| ring.vertex == pair) {
                data += self.real(ring, n, j, true);
            }
        }
        Ok(data)
    }

    /// The lesser component between the same steps, as nQIST stores it:
    /// the first order is the closure of NCA, the ring read against the
    /// contour with the vertex creation at `F(n)`; the second one is
    /// integrated by the rule of the grid with the vertex behind the
    /// vertex annihilation from `F(j)` up to `F(n)` and the vertex in
    /// front of it where [`Self::greater`] has the one behind it.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the second order.
    pub fn lesser(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 2 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[forward(n), forward(j)], Coincident::Earlier);
        }
        if order.get() == 2 {
            for ring in rings(2).iter().filter(|ring| ring.vertex == pair) {
                data += self.real(ring, n, j, false);
            }
        }
        Ok(data)
    }

    /// The second order of `ring` between the forward steps `j <= n`, as
    /// nQIST stores it: the vertex creation at `F(j)` and the vertex
    /// annihilation at `F(n)` for the greater component, the other way
    /// round for the lesser one; the vertex in front of the vertex
    /// annihilation runs from the other external vertex up to it, the one
    /// behind it on the backward branch from the origin up to the vertex
    /// annihilation, on the imaginary axis, or from the origin up to the
    /// other external vertex. The stretches carry the measures of their
    /// steps and, measured against the native kernel, the weights `1`, `i`
    /// and `-1`. The rule of the grid is the nested integral of
    /// [`Self::grid`] over these stretches, an interval without length
    /// contributing nothing.
    fn real(&self, ring: &Ring<'_>, n: usize, j: usize, greater: bool) -> Complex {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        // A ring of the lesser component at one point between its external
        // vertices is the lesser one for `Coincident::Earlier`.
        let tie = if greater || j < n {
            Coincident::Later
        } else {
            Coincident::Earlier
        };
        let value = |front: usize, behind: Point| {
            let z = if greater {
                [forward(j), forward(front), forward(n), behind]
            } else {
                [forward(n), behind, forward(j), forward(front)]
            };
            ring.value(self.state, &z, tie)
        };
        let mut total = Complex::ZERO;
        for front in j..=n {
            let outer = Complex::new(self.weights.at(n - j, front - j) * h, 0.0);
            let mut inner = Complex::ZERO;
            for x in 0..=n {
                let weight = Complex::new(self.weights.at(n, x) * h, 0.0);
                inner += weight * value(front, backward(x));
            }
            for mu in 0..=end {
                let weight = Complex::new(0.0, self.weights.at(end, mu) * dtau);
                inner += weight * value(front, point(mu));
            }
            for x in 0..=j {
                let weight = Complex::new(self.weights.at(j, x) * h, 0.0);
                inner -= weight * value(front, forward(x));
            }
            total += outer * inner;
        }
        total
    }
}
