// Project : nQIST
// File    : src/tci/green.rs
// Purpose : the Green's function of the skeleton rings of the hybridization
//           expansion on a state of propagators, anchor by anchor.

use std::num::NonZeroUsize;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::weights::Integrator;

use super::contour::{Branch, Point};
use super::integrand::{Coincident, Line, Pair, Ring, State, green};
use super::options::TciError;

/// The factor that turns the rings, read in the primitive convention,
/// into the Green's function nQIST stores: `1/i`.
const STORED: Complex = Complex::new(0.0, -1.0);

/// Why the rings of an order are not integrated at an anchor.
const BEYOND: &str = "the rings of the third order and beyond are not integrated at an anchor";
/// Why the rings of an order are not integrated between two real times.
const ON_THE_REAL_TIMES: &str =
    "the rings of the second order and beyond are not integrated between two real times";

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
    /// The Gregory weights of the grid, for the rule of the grid: those
    /// of the window of one step. The rows of a wider window reach, over
    /// its start-up rows, beyond an interval shorter than the window, and
    /// a nested integral cannot follow them there.
    pub integrator: Integrator,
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
            let weight = Complex::new(self.integrator.giw.at(hi - previous, x - previous), 0.0);
            total += self.level(ring, z, m, end, w + 1, x) * weight;
        }
        total
    }

    /// The greater component of the Green's function of the pair `pair`
    /// between the forward steps `j <= n`, as nQIST stores it: at the first
    /// order the closure of NCA, the ring read at the two points with the
    /// vertex creation at `F(j)`.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the first order.
    pub fn greater(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 1 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let rings = green(self.state.hs, &self.pairs, self.lines, 1);
        Ok(rings
            .iter()
            .filter(|ring| ring.vertex == pair)
            .map(|ring| ring.value(self.state, &[forward(j), forward(n)], Coincident::Later))
            .fold(Complex::ZERO, |sum, value| sum + value))
    }

    /// The lesser component between the same steps, as nQIST stores it:
    /// at the first order the closure of NCA, the ring read against the
    /// contour with the vertex creation at `F(n)`.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the first order.
    pub fn lesser(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 1 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let rings = green(self.state.hs, &self.pairs, self.lines, 1);
        Ok(rings
            .iter()
            .filter(|ring| ring.vertex == pair)
            .map(|ring| ring.value(self.state, &[forward(n), forward(j)], Coincident::Earlier))
            .fold(Complex::ZERO, |sum, value| sum + value))
    }
}
