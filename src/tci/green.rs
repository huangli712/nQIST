// Project : nQIST
// File    : src/tci/green.rs
// Purpose : the Green's function of the skeleton rings of the hybridization
//           expansion on a state of propagators, anchor by anchor.

use std::num::NonZeroUsize;

use kadanoffbaym::complex::Complex;

use super::contour::{Branch, Element, OnPath, Path, Point, Stored};
use super::integrand::{Coincident, Line, OnGrid, Pair, Reader, Ring, State, green};
use super::interp::{Site, Smooth, lagrange};
use super::options::TciError;
use super::weights::{StartUp, Weights};

/// The factor that turns the rings, read in the primitive convention,
/// into the Green's function nQIST stores: `1/i`.
const STORED: Complex = Complex::new(0.0, -1.0);

/// Why the rings of an order are not integrated at an anchor.
const BEYOND: &str = "the rings of the fourth order and beyond are not integrated at an anchor";
/// Why the rings of an order are not integrated between two real times.
const ON_THE_REAL_TIMES: &str =
    "the rings of the fourth order and beyond are not integrated between two real times";
/// Why the rings of an order are not integrated between a real time and
/// the imaginary axis.
const ON_THE_MIXED: &str = "the rings of the fourth order and beyond are not integrated between a real time and the imaginary axis";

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
    /// The rows of the reference kernel of nQIST over the intervals up to
    /// the window, for the stretches shorter than the window and for the
    /// outer integrals: [`Self::weights`] keeps to the nodes of the
    /// interval, these rows reach up to the window.
    pub start: StartUp,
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

/// The lines of a ring read as the native kernel of nQIST reads the
/// factors of its formula: whether the first point of a line is not
/// earlier than its second one follows the ranks the ring gives its
/// vertices in the order of their domain, whatever points they name, so
/// that a vertex beyond its stretch keeps the components it has within.
#[derive(Clone, Copy)]
struct Ranked(Path);

impl Reader for Ranked {
    type Site = (Point, u8);

    fn same(&self, a: Self::Site, b: Self::Site) -> bool {
        OnGrid::new(self.0).same(a.0, b.0)
    }

    fn later(&self, a: Self::Site, b: Self::Site) -> bool {
        a.1 > b.1
    }

    fn ordered(
        &self,
        stored: &dyn Stored,
        at: Element,
        z1: Self::Site,
        z2: Self::Site,
        later: bool,
    ) -> Complex {
        OnPath::new(stored, at, self.0).ordered(z1.0, z2.0, later)
    }
}

/// What a site is to a ring read by [`Warmed`].
#[derive(Clone, Copy, PartialEq)]
enum Tag {
    /// A point of the grid without a role.
    Plain,
    /// The anchor of the rings.
    Anchor,
    /// A vertex between the points of the grid.
    Off,
    /// A vertex of the boundary convolution, with the argument of the
    /// propagator between it and the anchor.
    Argument(usize),
    /// A real point, with the rank of its vertex in the order of the
    /// domain of the ring.
    Rank(u8),
}

/// The lines of a ring read as the reference kernel of nQIST reads the
/// factors of its kernel between a real time and the imaginary axis over
/// the short stretches: the propagator between the anchor and a vertex of
/// the short stretch off the grid by the argument the vertex carries, for
/// the boundary convolution, or through the nodes from the origin of the
/// axis, for the Matsubara kernel; the mixed line from such a vertex below
/// the anchor through the nodes from the origin too; every other line as
/// [`Smooth`] reads it.
/// Two distinct real points are ordered by their ranks ([`Tag::Rank`]), as
/// [`Ranked`] orders them.
#[derive(Clone, Copy)]
struct Warmed {
    smooth: Smooth,
    /// The time of the anchor on the imaginary axis.
    anchor: f64,
}

impl Warmed {
    /// The interpolation of the degree of the reader through the nodes
    /// from the origin of the axis at `x`.
    fn through_the_origin(&self, x: f64, value: impl Fn(usize) -> Complex) -> Complex {
        let mut sum = Complex::ZERO;
        for (i, weight) in lagrange(x, 0, self.smooth.degree()).into_iter().enumerate() {
            sum += value(i).scale(weight);
        }
        sum
    }
}

impl Reader for Warmed {
    type Site = (Site, Tag);

    fn same(&self, a: Self::Site, b: Self::Site) -> bool {
        self.smooth.same(a.0, b.0)
    }

    fn later(&self, a: Self::Site, b: Self::Site) -> bool {
        match (a.1, b.1) {
            (Tag::Rank(one), Tag::Rank(other)) if !self.smooth.same(a.0, b.0) => one > other,
            _ => self.smooth.later(a.0, b.0),
        }
    }

    fn ordered(
        &self,
        stored: &dyn Stored,
        at: Element,
        z1: Self::Site,
        z2: Self::Site,
        later: bool,
    ) -> Complex {
        let (a, b) = (z1.0, z2.0);
        let imaginary = |s: Site| s.branch == Branch::Imaginary;
        let is_anchor = |z: Self::Site| z.1 == Tag::Anchor && imaginary(z.0);
        // The propagator between the anchor and the vertex of the short
        // stretch off the grid: by the argument the vertex carries, as the
        // boundary convolution takes it, or through the nodes from the
        // origin of the axis, as the Matsubara kernel takes it.
        if imaginary(a) && imaginary(b) && is_anchor(z1) != is_anchor(z2) {
            let (vertex, other) = if is_anchor(z1) { (z2, z1) } else { (z1, z2) };
            let argument = match vertex.1 {
                Tag::Argument(argument) => Some(argument as f64),
                Tag::Off => Some((other.0.time - vertex.0.time).abs()),
                _ => None,
            };
            if let Some(argument) = argument {
                return Complex::I * self.through_the_origin(argument, |s| stored.matsubara(at, s));
            }
        }
        // The mixed line from the vertex of the short stretch below the
        // anchor: through the nodes from the origin.
        if imaginary(a) != imaginary(b) {
            let (mixed, tag, real) = if imaginary(a) {
                (a, z1.1, b)
            } else {
                (b, z2.1, a)
            };
            if tag == Tag::Off && mixed.time < self.anchor {
                return self.through_the_origin(mixed.time, |s| {
                    if imaginary(a) {
                        stored.right(at, s, real.time as usize)
                    } else {
                        stored.left(at, real.time as usize, s)
                    }
                });
            }
        }
        self.smooth.ordered(stored, at, a, b, later)
    }
}

/// The lines of a ring read as the reference kernel of nQIST reads the
/// factors of its formula from the third order on: whether the first
/// point of a line is not earlier than its second one follows the
/// positions of their points along the contour and, at one point, the
/// ranks the ring gives its vertices.
#[derive(Clone, Copy)]
struct Routed(Path);

impl Reader for Routed {
    type Site = (Point, u8);

    fn same(&self, a: Self::Site, b: Self::Site) -> bool {
        OnGrid::new(self.0).same(a.0, b.0)
    }

    fn later(&self, a: Self::Site, b: Self::Site) -> bool {
        (self.0.order(a.0), a.1) > (self.0.order(b.0), b.1)
    }

    fn ordered(
        &self,
        stored: &dyn Stored,
        at: Element,
        z1: Self::Site,
        z2: Self::Site,
        later: bool,
    ) -> Complex {
        OnPath::new(stored, at, self.0).ordered(z1.0, z2.0, later)
    }
}

/// A stretch of the route of the vertices of one side of the pin of a
/// ring, in the order of the route.
struct Stretch {
    /// The points of the stretch.
    points: Vec<Point>,
    /// The measure of a step of the stretch, the phase of the reference
    /// kernel included.
    measure: Complex,
}

/// The site of a vertex of a ring on a route: its point and its rank.
type Place = (Point, u8);

/// What evaluates a ring once the vertices of a group are placed.
type Leaf<'a> = &'a mut dyn FnMut(&mut [Place]) -> Complex;

impl Green<'_, '_, '_> {
    /// The Matsubara component of the Green's function of the pair `pair`
    /// at the point `m` of the imaginary axis, as nQIST stores it, summed
    /// over the orders `1..=order`: the rings from the origin to `I(m)`.
    /// The first order is the closure of NCA, the product at the two
    /// points; the second one is integrated by the rule of the grid, its
    /// vertices in front of the vertex annihilation on the stretch up to
    /// `I(m)` and the ones behind it from `I(m)` to the end of the axis;
    /// the third one by the rule of the grid too, over its four vertices
    /// ([`Self::routed_axis`]).
    /// Every order enters times `1/i`.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order.
    pub fn matsubara(
        &self,
        pair: usize,
        order: NonZeroUsize,
        m: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 3 {
            return Err(TciError::BadOptions(BEYOND));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[point(0), point(m)], Coincident::Later);
        }
        if order.get() >= 2 {
            // The two vertices of the second order.
            let measure = Complex::new(self.steps.0 * self.steps.0, 0.0);
            for ring in rings(2).iter().filter(|ring| ring.vertex == pair) {
                data += self.grid(ring, m) * measure;
            }
        }
        if order.get() == 3 {
            // The four vertices of the third order.
            for ring in rings(3).iter().filter(|ring| ring.vertex == pair) {
                data += self.routed_axis(ring, m);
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
    /// from the origin up to `F(j)`; over the short intervals the rows of
    /// the reference kernel of nQIST reach beyond these stretches, the
    /// ring read as that kernel reads its factors ([`Ranked`]). The third
    /// order is integrated over the nodes of its stretches with the phases
    /// of that kernel ([`Self::routed_real`]).
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order.
    pub fn greater(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 3 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[forward(j), forward(n)], Coincident::Later);
        }
        if order.get() >= 2 {
            for ring in rings(2).iter().filter(|ring| ring.vertex == pair) {
                data += self.real(ring, n, j, true);
            }
        }
        if order.get() == 3 {
            for ring in rings(3).iter().filter(|ring| ring.vertex == pair) {
                data += self.routed_real(ring, n, j, true);
            }
        }
        Ok(data)
    }

    /// The lesser component between the same steps, as nQIST stores it:
    /// the first order is the closure of NCA, the ring read against the
    /// contour with the vertex creation at `F(n)`; the second one is
    /// integrated by the rule of the grid with the vertex behind the
    /// vertex annihilation from `F(j)` up to `F(n)` and the vertex in
    /// front of it where [`Self::greater`] has the one behind it, by the
    /// rows of [`Self::greater`] over the short intervals; the third order
    /// against the contour, by [`Self::routed_real`] as the greater one.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order.
    pub fn lesser(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 3 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[forward(n), forward(j)], Coincident::Earlier);
        }
        if order.get() >= 2 {
            for ring in rings(2).iter().filter(|ring| ring.vertex == pair) {
                data += self.real(ring, n, j, false);
            }
        }
        if order.get() == 3 {
            for ring in rings(3).iter().filter(|ring| ring.vertex == pair) {
                data += self.routed_real(ring, n, j, false);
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
    /// and `-1`. The rule of the grid is the integral over the outer
    /// stretch from `j` to `n` of the ones over the three stretches behind
    /// the vertex, an interval without length contributing nothing; over a
    /// stretch shorter than the window, and over the outer stretch no
    /// longer than it, the rows of the reference kernel of nQIST, whose
    /// nodes reach up to the window ([`Self::stretch`], [`Self::outer`]).
    /// The ring is read by [`Ranked`]: a node beyond its stretch keeps the
    /// components it has within, as in the reference kernel.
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
        // The sites of the ring with the ranks of their vertices in the
        // order of their domain, by the stretch of the vertex behind: the
        // latest one on the backward branch and on the imaginary axis, the
        // earliest one on the forward stretch.
        let value = |front: usize, behind: Point| {
            let (at_j, at_front, at_n) = (forward(j), forward(front), forward(n));
            let z: [(Point, u8); 4] = match (greater, behind.branch) {
                (true, Branch::Forward) => [(at_j, 1), (at_front, 2), (at_n, 3), (behind, 0)],
                (true, _) => [(at_j, 0), (at_front, 1), (at_n, 2), (behind, 3)],
                (false, Branch::Forward) => [(at_n, 3), (behind, 0), (at_j, 1), (at_front, 2)],
                (false, _) => [(at_n, 2), (behind, 3), (at_j, 0), (at_front, 1)],
            };
            ring.read(self.state, &Ranked(self.state.path), &z, tie)
        };
        let (later, earlier) = (self.stretch(n), self.stretch(j));
        let mut total = Complex::ZERO;
        for (front, outer) in self.outer(j, n) {
            let outer = Complex::new(outer * h, 0.0);
            let mut inner = Complex::ZERO;
            for (x, weight) in &later {
                let weight = Complex::new(weight * h, 0.0);
                inner += weight * value(front, backward(*x));
            }
            for mu in 0..=end {
                let weight = Complex::new(0.0, self.weights.at(end, mu) * dtau);
                inner += weight * value(front, point(mu));
            }
            for (x, weight) in &earlier {
                let weight = Complex::new(weight * h, 0.0);
                inner -= weight * value(front, forward(*x));
            }
            total += outer * inner;
        }
        total
    }

    /// The nodes and the weights, in the units of the step, of the
    /// integral of the reference kernel of nQIST over a stretch of `length`
    /// steps: none over a stretch without length; over a stretch shorter
    /// than the window the start-up row, whose `window + 1` nodes reach up
    /// to the window; from the window on the regular row, over the nodes of
    /// the stretch.
    fn stretch(&self, length: usize) -> Vec<(usize, f64)> {
        if length == 0 {
            return Vec::new();
        }
        if length < self.start.window() {
            return self
                .start
                .row(length)
                .iter()
                .enumerate()
                .map(|(x, weight)| (x, *weight))
                .collect();
        }
        (0..=length)
            .map(|x| (x, self.weights.at(length, x)))
            .collect()
    }

    /// The nodes and the weights, in the units of the step, of the
    /// integral of the reference kernel of nQIST over the steps `j..=n` of
    /// an array: the regular row over them when they are more than the
    /// window apart; otherwise the polynomial of the window through the
    /// first `window + 1` nodes of the array, the earlier of `j` and of
    /// `window` steps before its last node, `n` or the window.
    fn outer(&self, j: usize, n: usize) -> Vec<(usize, f64)> {
        let window = self.start.window();
        if n - j > window {
            return (j..=n)
                .map(|front| (front, self.weights.at(n - j, front - j)))
                .collect();
        }
        let first = j.min(n.max(window) - window);
        self.start
            .polynomial(j - first, n - first)
            .into_iter()
            .enumerate()
            .map(|(offset, weight)| (first + offset, weight))
            .collect()
    }

    /// The left-mixing component of the Green's function of the pair `pair`
    /// between the forward step `n` and the point `I(k)` of the imaginary
    /// axis, as nQIST stores it, summed over the orders `1..=order`. The
    /// first order is the closure of NCA, the ring read at the two points.
    /// The second one is the conjugate of the rings at the mirrored point
    /// `I(ntau - k)`, integrated by the rule of the grid as [`Self::mixed`]
    /// does, over the short stretches as the reference kernel of nQIST
    /// integrates them: nQIST evaluates its kernel there and stores the
    /// conjugate. The third order follows the same rule
    /// ([`Self::routed_mixed`]).
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order.
    pub fn left(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        k: usize,
    ) -> Result<Complex, TciError> {
        if order.get() > 3 {
            return Err(TciError::BadOptions(ON_THE_MIXED));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[point(k), forward(n)], Coincident::Later);
        }
        if order.get() >= 2 {
            let m = self.state.path.ntau() - k;
            for ring in rings(2).iter().filter(|ring| ring.vertex == pair) {
                data += self.mixed(ring, n, m).conj();
            }
        }
        if order.get() == 3 {
            let m = self.state.path.ntau() - k;
            for ring in rings(3).iter().filter(|ring| ring.vertex == pair) {
                data += self.routed_mixed(ring, n, m);
            }
        }
        Ok(data)
    }

    /// The second order of `ring` between the forward step `n` and the
    /// point `I(m)`, the mirrored point of the stored one, in the units of
    /// the grid: the vertex annihilation at `I(m)` and the rings over four
    /// pairs of stretches, both vertices real, both imaginary, the vertex
    /// in front of the vertex annihilation imaginary and the one behind it
    /// real, and the other way round. A real vertex in front of the vertex
    /// annihilation sits on the backward branch together with the vertex
    /// creation, a real vertex behind it on the forward branch: so both
    /// propagators of the real times are the greater ones and the two
    /// mixed ones the right- and the left-mixing one, as in the native
    /// kernel. Measured against it, the four integrals carry the weights
    /// `1`, `1`, `i` and `-i`. Every stretch carries the rows of the rule
    /// of the grid over its nodes.
    fn plain(&self, ring: &Ring<'_>, n: usize, m: usize) -> Complex {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        // The rings at `t`, `x`, `I(m)` and `y`.
        let value = |t: Point, x: Point, y: Point| {
            ring.value(self.state, &[t, x, point(m), y], Coincident::Later)
        };
        // The points of a stretch with their weights.
        let weight = |length: usize, offset: usize, step: f64| {
            Complex::new(self.weights.at(length, offset) * step, 0.0)
        };
        let real = |branch: fn(usize) -> Point| -> Vec<(Point, Complex)> {
            (0..=n).map(|x| (branch(x), weight(n, x, h))).collect()
        };
        let low: Vec<(Point, Complex)> = (0..=m).map(|x| (point(x), weight(m, x, dtau))).collect();
        let high: Vec<(Point, Complex)> = (m..=end)
            .map(|y| (point(y), weight(end - m, y - m, dtau)))
            .collect();
        // The integral of the rings over two stretches.
        let integral = |t: Point, xs: &[(Point, Complex)], ys: &[(Point, Complex)]| {
            let mut total = Complex::ZERO;
            for (x, wx) in xs {
                for (y, wy) in ys {
                    total += *wx * *wy * value(t, *x, *y);
                }
            }
            total
        };
        integral(backward(n), &real(backward), &real(forward))
            + integral(forward(n), &low, &high)
            + Complex::I * integral(forward(n), &low, &real(forward))
            - Complex::I * integral(backward(n), &real(backward), &high)
    }

    /// The second order of `ring` between the forward step `n` and the
    /// point `I(m)`: by [`Self::plain`] where every stretch is at least the
    /// window long, by [`Self::warmed`] where one is shorter, as the
    /// reference kernel of nQIST integrates there.
    fn mixed(&self, ring: &Ring<'_>, n: usize, m: usize) -> Complex {
        let end = self.state.path.ntau();
        let window = self.start.window();
        if n >= window && m >= window && end - m >= window {
            self.plain(ring, n, m)
        } else {
            self.warmed(ring, n, m)
        }
    }

    /// The second order of `ring` between the forward step `n` and the
    /// point `I(m)` over the rings of [`Self::plain`], integrated as the
    /// reference kernel of nQIST integrates them where a stretch is shorter
    /// than the window. The real stretch carries the start-up row of its
    /// length, whose nodes reach up to the window. A short imaginary
    /// stretch carries, for the rings with both vertices imaginary,
    /// `window` sub-intervals with the row of the window, every line off
    /// the grid through its local interpolation; for the rings with one
    /// imaginary vertex, the boundary convolution of the window, the
    /// product of two functions through the `window + 1` nodes from either
    /// end of the stretch ([`StartUp::boundary`]). The lines are read by
    /// [`Warmed`].
    fn warmed(&self, ring: &Ring<'_>, n: usize, m: usize) -> Complex {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        let window = self.start.window();
        let reader = Warmed {
            smooth: Smooth::new(self.state.path, window),
            anchor: m as f64,
        };
        let site = |branch: Branch, time: f64, tag: Tag| (Site { branch, time }, tag);
        let anchor = site(Branch::Imaginary, m as f64, Tag::Anchor);
        // The rings at `t`, `x`, `I(m)` and `y` over two stretches.
        let integral = |t: (Site, Tag),
                        xs: &[((Site, Tag), Complex)],
                        ys: &[((Site, Tag), Complex)]| {
            let mut total = Complex::ZERO;
            for (x, wx) in xs {
                for (y, wy) in ys {
                    total += *wx
                        * *wy
                        * ring.read(self.state, &reader, &[t, *x, anchor, *y], Coincident::Later);
                }
            }
            total
        };
        // The real stretch: the vertex behind the vertex annihilation on
        // the forward branch and the one in front of it on the backward
        // branch, with their ranks; the external point lies between them.
        let real = |branch: Branch, rank: u8| -> Vec<((Site, Tag), Complex)> {
            self.stretch(n)
                .into_iter()
                .map(|(x, weight)| {
                    (
                        site(branch, x as f64, Tag::Rank(rank)),
                        Complex::new(weight * h, 0.0),
                    )
                })
                .collect()
        };
        let (t_forward, t_backward) = (
            site(Branch::Forward, n as f64, Tag::Rank(2)),
            site(Branch::Backward, n as f64, Tag::Rank(2)),
        );
        let (real_forward, real_backward) = (real(Branch::Forward, 1), real(Branch::Backward, 3));
        // The points of the grid of an imaginary stretch with the rows of
        // the reference kernel.
        let grid = |from: usize, length: usize| -> Vec<((Site, Tag), Complex)> {
            self.stretch(length)
                .into_iter()
                .map(|(x, weight)| {
                    (
                        site(Branch::Imaginary, (from + x) as f64, Tag::Plain),
                        Complex::new(weight * dtau, 0.0),
                    )
                })
                .collect()
        };
        // The same stretch over `window` sub-intervals.
        let off = |from: usize, length: usize| -> Vec<((Site, Tag), Complex)> {
            let part = length as f64 / window as f64;
            (0..=window)
                .map(|i| {
                    (
                        site(Branch::Imaginary, from as f64 + i as f64 * part, Tag::Off),
                        Complex::new(self.weights.at(window, i) * part * dtau, 0.0),
                    )
                })
                .collect()
        };
        // The same stretch by the boundary convolution of the window: the
        // vertex at the `window + 1` nodes of the end of the axis the
        // stretch lies against (`top`: the end of the axis), the
        // propagator to the anchor by its argument.
        let boundary = |from: usize, length: usize, top: bool| -> Vec<((Site, Tag), Complex)> {
            (0..=window)
                .flat_map(|i| {
                    (0..=window).map(move |j| {
                        let (node, argument) = if top { (end - i, j) } else { (from + j, i) };
                        (
                            site(Branch::Imaginary, node as f64, Tag::Argument(argument)),
                            Complex::new(self.start.boundary(length, i, j) * dtau, 0.0),
                        )
                    })
                })
                .collect()
        };
        // The two sides of the anchor, the stretches of the rings with
        // both vertices imaginary and the ones of the rings with a single
        // imaginary vertex.
        let (low, high) = (m, end - m);
        let mut both = [Vec::new(), Vec::new()];
        let mut single = [Vec::new(), Vec::new()];
        for (side, (from, length, top)) in
            [(0, low, false), (m, high, true)].into_iter().enumerate()
        {
            if length == 0 {
                continue;
            }
            if length < window {
                both[side] = off(from, length);
                single[side] = boundary(from, length, top);
            } else {
                both[side] = grid(from, length);
                single[side] = grid(from, length);
            }
        }
        integral(t_backward, &real_backward, &real_forward)
            + integral(t_forward, &both[0], &both[1])
            + Complex::I * integral(t_forward, &single[0], &real_forward)
            - Complex::I * integral(t_backward, &real_backward, &single[1])
    }

    /// The integral of `ring` over its vertices `w..end` along `route`
    /// from its point `prev`, by the rows of [`Self::weights`] over the
    /// nodes of every stretch, the measure of a step of the stretch with
    /// its phase at every vertex; `leaf` evaluates the ring once the
    /// vertices `w..end` are placed.
    fn walk(
        &self,
        route: &[Stretch],
        z: &mut [Place],
        w: usize,
        end: usize,
        prev: (usize, usize),
        leaf: Leaf,
    ) -> Complex {
        let mut total = Complex::ZERO;
        for s in prev.0..route.len() {
            let points = &route[s].points;
            let from = if s == prev.0 { prev.1 } else { 0 };
            for x in from..points.len() {
                let weight = self.weights.at(points.len() - 1 - from, x - from);
                if weight == 0.0 {
                    continue;
                }
                z[w] = (points[x], w as u8);
                let value = if w + 1 == end {
                    leaf(z)
                } else {
                    self.walk(route, z, w + 1, end, (s, x), leaf)
                };
                total += route[s].measure.scale(weight) * value;
            }
        }
        total
    }

    /// The rings of `ring` at `tie` over its vertices from `w` in front
    /// of `v_p`, along `before` from its point `prev`, and the ones behind
    /// it along `after`; the sites `z` carry the points of the external
    /// vertices and of the vertices before `w` already.
    #[allow(clippy::too_many_arguments)]
    fn routed(
        &self,
        ring: &Ring<'_>,
        tie: Coincident,
        before: &[Stretch],
        after: &[Stretch],
        z: &mut [Place],
        w: usize,
        prev: (usize, usize),
    ) -> Complex {
        let count = ring.ops.len();
        let p = ring.p;
        let mut read = |z: &mut [Place]| ring.read(self.state, &Routed(self.state.path), z, tie);
        let mut behind = |z: &mut [Place]| -> Complex {
            if p + 1 == count {
                return read(z);
            }
            self.walk(after, z, p + 1, count, (0, 0), &mut read)
        };
        if w == p {
            return behind(z);
        }
        self.walk(before, z, w, p, prev, &mut behind)
    }

    /// The third order of `ring` between the forward steps `j <= n`, as
    /// nQIST stores it: the greater component or, against the contour,
    /// the lesser one (`greater`); the vertex creation and the vertex
    /// annihilation at the two steps, the vertices in front of `v_p` on
    /// the stretch between them and the ones behind it around the contour,
    /// the backward branch from the step `n` down to the origin, the
    /// imaginary axis and the forward stretch up to the step `j`. Every
    /// vertex carries the measure of its step with the phase of the
    /// reference kernel: `h` on the forward branch, `-h` on the backward
    /// one and `-i dtau` on the imaginary axis. The lines are read by
    /// [`Routed`].
    fn routed_real(&self, ring: &Ring<'_>, n: usize, j: usize, greater: bool) -> Complex {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        let count = ring.ops.len();
        let p = ring.p;
        let tie = if greater || j < n {
            Coincident::Later
        } else {
            Coincident::Earlier
        };
        let mut z = vec![(forward(0), 0u8); count];
        let (first, pin) = if greater { (j, n) } else { (n, j) };
        z[0] = (forward(first), 0);
        z[p] = (forward(pin), p as u8);
        let step = Complex::new(h, 0.0);
        let short = [Stretch {
            points: (j..=n).map(forward).collect(),
            measure: step,
        }];
        let long = [
            Stretch {
                points: (0..=n).rev().map(backward).collect(),
                measure: step.scale(-1.0),
            },
            Stretch {
                points: (0..=end).map(point).collect(),
                measure: Complex::new(0.0, -dtau),
            },
            Stretch {
                points: (0..=j).map(forward).collect(),
                measure: step,
            },
        ];
        let (before, after) = if greater {
            (short.as_slice(), long.as_slice())
        } else {
            (long.as_slice(), short.as_slice())
        };
        self.routed(ring, tie, before, after, &mut z, 1, (0, 0))
    }

    /// The third order of `ring` between the forward step `n` and the
    /// point `I(m)` of the imaginary axis, in the units the rings of the
    /// left mixing are taken in ([`Self::left`] conjugates): the vertex
    /// annihilation at `I(m)`, the vertex creation at the step `n`, under
    /// the name of the backward branch when the vertex after it lies on
    /// that branch, as at the second order; the vertices in front of `v_p`
    /// on the backward branch from the step `n` down to the origin and on
    /// the imaginary axis up to `I(m)`, the ones behind it from `I(m)` up
    /// to the end of the axis and on the forward branch up to the step
    /// `n`. The phases are those of [`Self::routed_real`].
    fn routed_mixed(&self, ring: &Ring<'_>, n: usize, m: usize) -> Complex {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        let count = ring.ops.len();
        let p = ring.p;
        let mut z = vec![(forward(0), 0u8); count];
        z[p] = (point(m), p as u8);
        let step = Complex::new(h, 0.0);
        let turn = Complex::new(0.0, -dtau);
        let before = [
            Stretch {
                points: (0..=n).rev().map(backward).collect(),
                measure: step.scale(-1.0),
            },
            Stretch {
                points: (0..=m).map(point).collect(),
                measure: turn,
            },
        ];
        let after = [
            Stretch {
                points: (m..=end).map(point).collect(),
                measure: turn,
            },
            Stretch {
                points: (0..=n).map(forward).collect(),
                measure: step,
            },
        ];
        let base = |next: Point| {
            if next.branch == Branch::Backward {
                backward(n)
            } else {
                forward(n)
            }
        };
        let mut total = Complex::ZERO;
        if p == 1 {
            z[0] = (base(point(m)), 0);
            total = self.routed(ring, Coincident::Later, &before, &after, &mut z, 1, (0, 0));
        } else {
            for s in 0..before.len() {
                let points = &before[s].points;
                for x in 0..points.len() {
                    let weight = self.weights.at(points.len() - 1, x);
                    if weight == 0.0 {
                        continue;
                    }
                    z[1] = (points[x], 1);
                    z[0] = (base(points[x]), 0);
                    let value =
                        self.routed(ring, Coincident::Later, &before, &after, &mut z, 2, (s, x));
                    total += before[s].measure.scale(weight) * value;
                }
            }
        }
        total.conj()
    }

    /// The third order of `ring` from the origin of the imaginary axis up
    /// to the point `I(m)`, in the units of the rings ([`Self::matsubara`]
    /// takes `1/i`): the vertex creation at the origin, the vertex
    /// annihilation at `I(m)`, the vertices in front of `v_p` between them
    /// and the ones behind it up to the end of the axis, every vertex with
    /// the step of the axis.
    fn routed_axis(&self, ring: &Ring<'_>, m: usize) -> Complex {
        let end = self.state.path.ntau();
        let mut z = vec![(point(0), 0u8); ring.ops.len()];
        z[ring.p] = (point(m), ring.p as u8);
        let step = Complex::new(self.steps.0, 0.0);
        let before = [Stretch {
            points: (0..=m).map(point).collect(),
            measure: step,
        }];
        let after = [Stretch {
            points: (m..=end).map(point).collect(),
            measure: step,
        }];
        self.routed(ring, Coincident::Later, &before, &after, &mut z, 1, (0, 0))
    }
}
