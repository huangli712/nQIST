// Project : nQIST
// File    : src/tci/green.rs
// Purpose : the Green's function of the skeleton rings of the hybridization
//           expansion on a state of propagators, anchor by anchor.

use std::num::NonZeroUsize;
use std::cell::RefCell;

use kadanoffbaym::complex::Complex;

use super::contour::{Branch, Element, OnPath, Path, Point, Stored};
use super::forms::{Chain, FormOptions, Stretch, integrate};
use super::integrand::{
    Coincident, Flat, Line, OnGrid, Pair, Reader, Ring, State, green, later_of, multiply,
    read_block, read_line, step,
};
use super::interp::{Site, Smooth, lagrange};
use super::options::{TciError, TciOptions, TciReport};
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

/// A stretch of the route of the vertices on one side of the vertex
/// annihilation of a ring: its branch, the time of its first point along
/// the route and its length in the steps of the grid, the measure of a
/// step with the phase of the reference kernel, and whether it lies
/// behind the wrap of the contour order along the route.
#[derive(Clone, Copy)]
struct Leg {
    branch: Branch,
    first: f64,
    length: f64,
    measure: Complex,
    wrapped: bool,
}

impl Leg {
    /// The site of the stretch at the distance `x` along the route.
    fn site(&self, x: f64) -> Site {
        let time = match self.branch {
            Branch::Backward => self.first - x,
            _ => self.first + x,
        };
        Site {
            branch: self.branch,
            time,
        }
    }
}

/// The place of a vertex of a ring in the program of the third order:
/// the stretch of its route and the distance along it, in the bits of the
/// coordinate.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Place {
    leg: u8,
    bits: u64,
}

/// No place: a vertex the state does not remember.
const NO_PLACE: Place = Place {
    leg: u8::MAX,
    bits: 0,
};

/// The memory of the program along a ring of the third order: the vertex
/// where the contour order of the sites starts, the side of the vertex
/// creation (the left mixing), and the places of the vertices the later
/// factors need: the vertex before, then the first ends of the open
/// chords in their order.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Memory {
    start: u8,
    side: u8,
    places: [Place; 3],
}

/// The bits of a coordinate, zero normalized.
fn bits(x: f64) -> u64 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

/// A site of the contour.
fn site(branch: Branch, time: f64) -> Site {
    Site { branch, time }
}

/// The site of a place on the route.
fn site_of(route: &[Leg], place: Place) -> Site {
    route[place.leg as usize].site(f64::from_bits(place.bits))
}

impl Green<'_, '_, '_> {
    /// The Matsubara component of the rings by Form S: the second and
    /// higher orders are integrated on the continuous ordered simplexes
    /// with tensor cross interpolation, and their statistics are added
    /// to `report`. The grid-rule [`Self::matsubara`] stays as the fast
    /// discrete path used by the tight ring gates and supports orders up
    /// to three.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order, and the errors of
    /// the interpolation.
    pub fn matsubara_forms(
        &self,
        pair: usize,
        order: NonZeroUsize,
        m: usize,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
    ) -> Result<Complex, TciError> {
        if order.get() > 3 {
            return Err(TciError::BadOptions(BEYOND));
        }
        let rings = |level| green(self.state.hs, &self.pairs, self.lines, level);
        let mut data = Complex::ZERO;
        for ring in rings(1).iter().filter(|ring| ring.vertex == pair) {
            data += ring.value(self.state, &[point(0), point(m)], Coincident::Later);
        }
        for level in 2..=order.get() {
            for ring in rings(level).iter().filter(|ring| ring.vertex == pair) {
                data += self.matsubara_ring_forms(ring, m, options, fit, report)?;
            }
        }
        Ok(data * STORED)
    }

    /// One Matsubara ring by Form S: the vertices before the vertex
    /// annihilation on the ordered simplex `[0, m]`, the vertices after
    /// it on `[m, ntau]`, the creation at the origin and the annihilation
    /// at `I(m)`.
    fn matsubara_ring_forms(
        &self,
        ring: &Ring<'_>,
        m: usize,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
    ) -> Result<Complex, TciError> {
        let count = ring.ops.len();
        let p = ring.p;
        let end = self.state.path.ntau();
        let before = p - 1;
        let after = count - 1 - p;
        if (before > 0 && m == 0) || (after > 0 && end == m) {
            return Ok(Complex::ZERO);
        }
        let dtau = self.steps.0;
        let first = Stretch::new(Branch::Imaginary, 0.0, m as f64);
        let second = Stretch::new(Branch::Imaginary, m as f64, end as f64);
        let origin = site(Branch::Imaginary, 0.0);
        let anchor = site(Branch::Imaginary, m as f64);
        let chain = Chain {
            start: origin,
            end: anchor,
            stretches: vec![(before, first), (after, second)],
        };
        let degree = self.weights.window().max(1);
        let smooth = Smooth::new(self.state.path, degree);
        let integrand = |sites: &[Site]| -> Complex {
            let mut z = vec![origin; count];
            z[0] = sites[0];
            for j in 1..p {
                z[j] = sites[j];
            }
            z[p] = sites[count - 1];
            for j in (p + 1)..count {
                z[j] = sites[j - 1];
            }
            ring.read(self.state, &smooth, &z, Coincident::Later)
        };
        if let Some(integral) = integrate(&chain, &integrand, options, fit)? {
            report.borrow_mut().record(
                integral.termination,
                &integral.ranks,
                integral.error,
                integral.pointwise,
                integral.evaluations,
            );
            let dim = count - 2;
            Ok(integral.value * Complex::new(dtau.powi(dim as i32), 0.0))
        } else {
            Ok(Complex::ZERO)
        }
    }

    /// The nondecreasing assignments of `count` ordered vertices to
    /// the legs of a route that have positive length.
    fn route_assignments(count: usize, legs: &[Leg]) -> Vec<Vec<usize>> {
        let available: Vec<usize> = legs
            .iter()
            .enumerate()
            .filter(|(_, leg)| leg.length > 0.0)
            .map(|(i, _)| i)
            .collect();
        if count == 0 {
            return vec![Vec::new()];
        }
        if available.is_empty() {
            return Vec::new();
        }
        fn grow(
            count: usize,
            available: &[usize],
            start: usize,
            current: &mut Vec<usize>,
            out: &mut Vec<Vec<usize>>,
        ) {
            if current.len() == count {
                out.push(current.clone());
                return;
            }
            for &leg in available.iter().filter(|&&leg| leg >= start) {
                current.push(leg);
                grow(count, available, leg, current, out);
                current.pop();
            }
        }
        let mut out = Vec::new();
        grow(count, &available, 0, &mut Vec::new(), &mut out);
        out
    }

    /// The per-vertex measure of a leg in the Form S chain: a backward
    /// leg uses a negative stretch length, which already carries the
    /// orientation sign, so its measure loses the minus sign.
    fn leg_measure(leg: &Leg) -> Complex {
        if leg.branch == Branch::Backward {
            -leg.measure
        } else {
            leg.measure
        }
    }

    /// Appends the stretches of one leg assignment, grouped into
    /// maximal runs of the same leg.
    fn push_assignment_stretches(
        legs: &[Leg],
        assignment: &[usize],
        stretches: &mut Vec<(usize, Stretch)>,
    ) {
        let mut i = 0;
        while i < assignment.len() {
            let leg_index = assignment[i];
            let mut j = i + 1;
            while j < assignment.len() && assignment[j] == leg_index {
                j += 1;
            }
            let leg = &legs[leg_index];
            let hi = if leg.branch == Branch::Backward {
                leg.first - leg.length
            } else {
                leg.first + leg.length
            };
            stretches.push((j - i, Stretch::new(leg.branch, leg.first, hi)));
            i = j;
        }
    }

    /// The Form S integral of a third-order ring on the routes of the
    /// real-time and mixed components: the inner vertices before `p`
    /// run on `before`, the ones after it on `after`, each ordered along
    /// its legs. `creation` returns the site of the vertex creation for
    /// the assignment of the before vertices (the mixed component picks
    /// the branch of the creation from the side of the first vertex).
    #[allow(clippy::too_many_arguments)]
    fn routes_ring_forms(
        &self,
        ring: &Ring<'_>,
        before: &[Leg],
        after: &[Leg],
        creation: &dyn Fn(&[usize]) -> Site,
        pin: Site,
        tie: Coincident,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
        conjugate: bool,
    ) -> Result<Complex, TciError> {
        let count = ring.ops.len();
        let p = ring.p;
        let before_count = p - 1;
        let after_count = count - 1 - p;
        let degree = self.weights.window().max(1);
        let smooth = Smooth::new(self.state.path, degree);
        let before_assignments = Self::route_assignments(before_count, before);
        let after_assignments = Self::route_assignments(after_count, after);
        let mut total = Complex::ZERO;
        for before_assignment in &before_assignments {
            for after_assignment in &after_assignments {
                let mut stretches = Vec::new();
                Self::push_assignment_stretches(before, before_assignment, &mut stretches);
                Self::push_assignment_stretches(after, after_assignment, &mut stretches);
                if stretches.is_empty() {
                    continue;
                }
                let creation_site = creation(before_assignment);
                let chain = Chain {
                    start: creation_site,
                    end: pin,
                    stretches,
                };
                let integrand = |sites: &[Site]| -> Complex {
                    let mut z = vec![creation_site; count];
                    z[0] = creation_site;
                    z[p] = pin;
                    let inner = &sites[1..sites.len() - 1];
                    let mut at = 0;
                    for w in 1..count {
                        if w == p {
                            continue;
                        }
                        z[w] = inner[at];
                        at += 1;
                    }
                    ring.read(self.state, &smooth, &z, tie)
                };
                if let Some(integral) = integrate(&chain, &integrand, options, fit)? {
                    report.borrow_mut().record(
                        integral.termination,
                        &integral.ranks,
                        integral.error,
                        integral.pointwise,
                        integral.evaluations,
                    );
                    let mut measure = Complex::ONE;
                    for &leg in before_assignment {
                        measure *= Self::leg_measure(&before[leg]);
                    }
                    for &leg in after_assignment {
                        measure *= Self::leg_measure(&after[leg]);
                    }
                    total += integral.value * measure;
                }
            }
        }
        Ok(if conjugate { total.conj() } else { total })
    }

    /// The third-order real-time ring by Form S on the routes of
    /// [`Self::routed_real`].
    #[allow(clippy::too_many_arguments)]
    fn real_ring_forms(
        &self,
        ring: &Ring<'_>,
        n: usize,
        j: usize,
        greater: bool,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
    ) -> Result<Complex, TciError> {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        let step_size = Complex::new(h, 0.0);
        let turn = Complex::new(0.0, -dtau);
        let leg = |branch: Branch, first: f64, length: f64, measure: Complex, wrapped: bool| Leg {
            branch,
            first,
            length,
            measure,
            wrapped,
        };
        let short = [leg(
            Branch::Forward,
            j as f64,
            (n - j) as f64,
            step_size,
            false,
        )];
        let long = [
            leg(
                Branch::Backward,
                n as f64,
                n as f64,
                step_size.scale(-1.0),
                false,
            ),
            leg(Branch::Imaginary, 0.0, end as f64, turn, false),
            leg(Branch::Forward, 0.0, j as f64, step_size, true),
        ];
        let (before, after) = if greater {
            (short.as_slice(), long.as_slice())
        } else {
            (long.as_slice(), short.as_slice())
        };
        let (creation, pin) = if greater {
            (
                site(Branch::Forward, j as f64),
                site(Branch::Forward, n as f64),
            )
        } else {
            (
                site(Branch::Forward, n as f64),
                site(Branch::Forward, j as f64),
            )
        };
        let tie = if greater {
            Coincident::Later
        } else {
            Coincident::Earlier
        };
        self.routes_ring_forms(
            ring,
            before,
            after,
            &|_| creation,
            pin,
            tie,
            options,
            fit,
            report,
            false,
        )
    }

    /// The third-order mixed ring by Form S on the routes of
    /// [`Self::routed_mixed`], conjugated as [`Self::left`] stores it.
    fn mixed_ring_forms(
        &self,
        ring: &Ring<'_>,
        n: usize,
        m: usize,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
    ) -> Result<Complex, TciError> {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        let step_size = Complex::new(h, 0.0);
        let turn = Complex::new(0.0, -dtau);
        let leg = |branch: Branch, first: f64, length: f64, measure: Complex, wrapped: bool| Leg {
            branch,
            first,
            length,
            measure,
            wrapped,
        };
        let before = [
            leg(
                Branch::Backward,
                n as f64,
                n as f64,
                step_size.scale(-1.0),
                false,
            ),
            leg(Branch::Imaginary, 0.0, m as f64, turn, false),
        ];
        let after = [
            leg(
                Branch::Imaginary,
                m as f64,
                (end - m) as f64,
                turn,
                false,
            ),
            leg(Branch::Forward, 0.0, n as f64, step_size, true),
        ];
        let pin = site(Branch::Imaginary, m as f64);
        let p = ring.p;
        let creation = |before_assignment: &[usize]| -> Site {
            if p == 1 {
                site(Branch::Forward, n as f64)
            } else {
                let side = if before_assignment.first().copied().unwrap_or(1) == 0 {
                    0
                } else {
                    1
                };
                if side == 0 {
                    site(Branch::Backward, n as f64)
                } else {
                    site(Branch::Forward, n as f64)
                }
            }
        };
        self.routes_ring_forms(
            ring,
            &before,
            &after,
            &creation,
            pin,
            Coincident::Later,
            options,
            fit,
            report,
            true,
        )
    }

    /// The real-time rings of the third order by Form S, with the first
    /// two orders kept on the grid-rule path.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order, and the errors of
    /// the interpolation.
    pub fn greater_forms(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
    ) -> Result<Complex, TciError> {
        if order.get() <= 2 {
            return self.greater(pair, order, n, j);
        }
        if order.get() > 3 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let mut data = self.greater(pair, NonZeroUsize::new(2).unwrap(), n, j)?;
        report.borrow_mut().record_grid(2);
        for level in [3usize] {
            for ring in green(self.state.hs, &self.pairs, self.lines, level)
                .iter()
                .filter(|ring| ring.vertex == pair)
            {
                data += self.real_ring_forms(ring, n, j, true, options, fit, report)?;
            }
        }
        Ok(data)
    }

    /// The lesser rings of the third order by Form S, with the first two
    /// orders kept on the grid-rule path.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order, and the errors of
    /// the interpolation.
    pub fn lesser_forms(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
    ) -> Result<Complex, TciError> {
        if order.get() <= 2 {
            return self.lesser(pair, order, n, j);
        }
        if order.get() > 3 {
            return Err(TciError::BadOptions(ON_THE_REAL_TIMES));
        }
        let mut data = self.lesser(pair, NonZeroUsize::new(2).unwrap(), n, j)?;
        report.borrow_mut().record_grid(2);
        for level in [3usize] {
            for ring in green(self.state.hs, &self.pairs, self.lines, level)
                .iter()
                .filter(|ring| ring.vertex == pair)
            {
                data += self.real_ring_forms(ring, n, j, false, options, fit, report)?;
            }
        }
        Ok(data)
    }

    /// The mixed rings of the third order by Form S, with the first two
    /// orders kept on the grid-rule path.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order, and the errors of
    /// the interpolation.
    pub fn left_forms(
        &self,
        pair: usize,
        order: NonZeroUsize,
        n: usize,
        k: usize,
        options: &FormOptions,
        fit: &TciOptions,
        report: &RefCell<TciReport>,
    ) -> Result<Complex, TciError> {
        if order.get() <= 2 {
            return self.left(pair, order, n, k);
        }
        if order.get() > 3 {
            return Err(TciError::BadOptions(ON_THE_MIXED));
        }
        let e = self.state.path.ntau();
        let m = e - k;
        let mut data = self.left(pair, NonZeroUsize::new(2).unwrap(), n, k)?;
        report.borrow_mut().record_grid(2);
        for level in [3usize] {
            for ring in green(self.state.hs, &self.pairs, self.lines, level)
                .iter()
                .filter(|ring| ring.vertex == pair)
            {
                data += self.mixed_ring_forms(ring, n, m, options, fit, report)?;
            }
        }
        Ok(data)
    }

    /// The Matsubara component of the Green's function of the pair `pair`
    /// at the point `m` of the imaginary axis, as nQIST stores it, summed
    /// over the orders `1..=order`: the rings from the origin to `I(m)`.
    /// The first order is the closure of NCA, the product at the two
    /// points; the second one is integrated by the rule of the grid, its
    /// vertices in front of the vertex annihilation on the stretch up to
    /// `I(m)` and the ones behind it from `I(m)` to the end of the axis,
    /// the stretches shorter than the window subdivided into `window`
    /// sub-intervals with the row of the window, as the native kernel
    /// integrates its low and high sides; the third one by the rule of
    /// the third order too, over its four vertices ([`Self::routed_axis`]).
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
    /// interval without length contributes nothing; over one shorter than
    /// the window the nodes are the subdivision of the interval into
    /// `window` sub-intervals ([`Weights::nodes`]), the lines read off the
    /// grid through the interpolation of the window.
    fn grid(&self, ring: &Ring<'_>, m: usize) -> Complex {
        let mut z = vec![
            Site {
                branch: Branch::Imaginary,
                time: 0.0,
            };
            ring.ops.len()
        ];
        z[ring.p] = Site {
            branch: Branch::Imaginary,
            time: m as f64,
        };
        let smooth = Smooth::new(self.state.path, self.weights.window());
        self.level(ring, &mut z, &smooth, m, 1, 0.0)
    }

    /// The position `w` of the ring on [`Self::grid`]: its vertex runs on
    /// its stretch from `previous`, the vertex before it.
    fn level(
        &self,
        ring: &Ring<'_>,
        z: &mut [Site],
        smooth: &Smooth,
        m: usize,
        w: usize,
        previous: f64,
    ) -> Complex {
        if w == z.len() {
            return ring.read(self.state, smooth, z, Coincident::Later);
        }
        if w == ring.p {
            // The vertex annihilation sits at `I(m)`; the stretch behind
            // it starts there.
            return self.level(ring, z, smooth, m, w + 1, m as f64);
        }
        let end = self.state.path.ntau();
        let hi = if w < ring.p { m as f64 } else { end as f64 };
        if previous == hi {
            return Complex::ZERO;
        }
        let mut nodes = Vec::new();
        self.weights.nodes(&mut nodes, hi, previous);
        let mut total = Complex::ZERO;
        for &(x, weight) in &nodes {
            z[w] = Site {
                branch: Branch::Imaginary,
                time: x,
            };
            total += self.level(ring, z, smooth, m, w + 1, x) * Complex::new(weight, 0.0);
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
    /// order is integrated by the rule of the third order, its vertices in
    /// the order of the ring with the phases of that kernel
    /// ([`Self::routed_real`]).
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

    /// The third order of `ring` by a program along the ring: the
    /// vertices in the order of the ring, the operator and the propagator
    /// into the vertex, the bath line of a chord read when its second end
    /// is placed. The state remembers the first vertex behind the wrap of
    /// the contour order met so far (it fixes the reads at one point as
    /// the start of the ring does: a pair of vertices is read the other
    /// way round exactly when its second vertex is that one), the side of
    /// the vertex creation (the left mixing) and the places of the
    /// vertices the later factors still need. `base` names the vertex
    /// creation at a vertex in front of the pin and its side; `creation`
    /// names the vertex creation by its side; `constant` is the vertex
    /// creation of a ring whose pin is the first vertex, with the
    /// propagator from the pin to it taken once. The stretches carry the
    /// nodes of the rule of the third order: over an interval of the grid
    /// at least the window long the nodes of the grid, over a shorter one
    /// (or one off the grid) `window` sub-intervals with the row of the
    /// window ([`Weights::nodes`]), the lines read through the
    /// interpolation of the window off the grid.
    #[allow(clippy::too_many_arguments)]
    fn program(
        &self,
        ring: &Ring<'_>,
        before: &[Leg],
        after: &[Leg],
        pin: (Site, u8),
        pin_wrapped: bool,
        base: &dyn Fn(usize) -> (Site, u8),
        creation: &dyn Fn(u8) -> Site,
        constant: Option<Site>,
    ) -> Complex {
        use std::collections::HashMap;
        let p = ring.p;
        let count = ring.ops.len();
        assert_eq!(count, 6, "the program is written for the third order");
        assert_eq!(ring.lines.len(), 2, "two bath lines at the third order");
        let hs = self.state.hs;
        let window = self.start.window();
        let smooth = Smooth::new(self.state.path, window);
        let closing = hs.sectors[ring.gs[count - 1]].dim;
        // The chords by their first end in the order of the ring: that
        // end, the second end, and where the electron comes back and
        // leaves.
        let chords: Vec<(usize, usize, usize, usize)> = ring
            .lines
            .iter()
            .map(|chord| {
                assert!(chord.comes != chord.leaves);
                assert!((1..count).contains(&chord.comes));
                assert!((1..count).contains(&chord.leaves));
                assert!(chord.comes != p && chord.leaves != p);
                if chord.comes < chord.leaves {
                    (chord.comes, chord.leaves, chord.comes, chord.leaves)
                } else {
                    (chord.leaves, chord.comes, chord.comes, chord.leaves)
                }
            })
            .collect();
        let order: Vec<usize> = (1..p).chain(p + 1..count).collect();
        let rank = |x: usize, start: usize| (x + count - start) % count;
        // The product of the operator of the vertex creation, and of the
        // fixed step of the vertex annihilation when the pin is the first
        // vertex of the ring.
        let mut initial = ring.ops[0].raw().to_vec();
        if p == 1 {
            let first = constant.expect("a ring whose pin is the first vertex");
            let dim = hs.sectors[ring.gs[0]].dim;
            let mut block = Vec::new();
            let later = later_of(&smooth, pin.0, first, !pin_wrapped);
            read_block(
                &smooth,
                self.state.propagators[ring.gs[0]],
                dim,
                pin.0,
                first,
                later,
                &mut block,
            );
            let mut tmp = vec![Complex::ZERO; dim * closing];
            multiply(
                &mut tmp,
                Flat {
                    elements: &block,
                    cols: dim,
                },
                Flat {
                    elements: &initial,
                    cols: closing,
                },
            );
            let mut fixed = vec![Complex::ZERO; ring.ops[1].nrows() * closing];
            multiply(
                &mut fixed,
                Flat {
                    elements: ring.ops[1].raw(),
                    cols: ring.ops[1].ncols(),
                },
                Flat {
                    elements: &tmp,
                    cols: closing,
                },
            );
            initial = fixed;
        }
        let mut table: HashMap<Memory, Vec<Complex>> = HashMap::new();
        table.insert(
            Memory {
                start: 0,
                side: 0,
                places: [NO_PLACE; 3],
            },
            initial,
        );
        let mut block: Vec<Complex> = Vec::new();
        let mut stage1: Vec<Complex> = Vec::new();
        let mut stage2: Vec<Complex> = Vec::new();
        let mut scratch: Vec<Complex> = Vec::new();
        let mut points: Vec<(f64, f64)> = Vec::new();
        for (k, &w) in order.iter().enumerate() {
            let route: &[Leg] = if w < p { before } else { after };
            let previous = k > 0 && order[k - 1] + 1 == w;
            let following = order.get(k + 1) == Some(&(w + 1)) || k + 1 == order.len();
            let open: Vec<usize> = (0..chords.len())
                .filter(|&c| chords[c].0 < w && chords[c].1 >= w)
                .collect();
            let kept: Vec<usize> = (0..chords.len())
                .filter(|&c| chords[c].0 <= w && chords[c].1 > w)
                .collect();
            let closing_here: Vec<usize> =
                (0..chords.len()).filter(|&c| chords[c].1 == w).collect();
            let dim = hs.sectors[ring.gs[w - 1]].dim;
            let mut next: HashMap<Memory, Vec<Complex>> = HashMap::new();
            for (state, value) in table.iter() {
                let previous_site = previous.then(|| site_of(route, state.places[0]));
                let (start_leg, from_first) = if previous {
                    let place = state.places[0];
                    (place.leg as usize, f64::from_bits(place.bits))
                } else {
                    (0, 0.0)
                };
                let open_sites: Vec<(usize, Site)> = open
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| {
                        let a = chords[c].0;
                        let route_a: &[Leg] = if a < p { before } else { after };
                        (c, site_of(route_a, state.places[i + usize::from(previous)]))
                    })
                    .collect();
                for (leg, &current) in route.iter().enumerate().skip(start_leg) {
                    let from = if leg == start_leg { from_first } else { 0.0 };
                    self.weights.nodes(&mut points, current.length, from);
                    for &(x, weight) in points.iter() {
                        let z_w = current.site(x);
                        let place_w = Place {
                            leg: leg as u8,
                            bits: bits(x),
                        };
                        let mut start = state.start;
                        if start == 0 && current.wrapped {
                            start = w as u8;
                        }
                        if start == 0 && pin_wrapped && (w + 1 == p || w > p) {
                            start = p as u8;
                        }
                        let side = if w == 1 { base(leg).1 } else { state.side };
                        let before_site = match previous_site {
                            Some(point_of_w) => point_of_w,
                            None if w == 1 => base(leg).0,
                            None => pin.0,
                        };
                        let later =
                            later_of(&smooth, z_w, before_site, start == 0 || w != start as usize);
                        read_block(
                            &smooth,
                            self.state.propagators[ring.gs[w - 1]],
                            dim,
                            z_w,
                            before_site,
                            later,
                            &mut block,
                        );
                        step(
                            &mut stage1,
                            value,
                            &block,
                            dim,
                            &ring.ops[w],
                            closing,
                            &mut scratch,
                        );
                        let last_step = w + 1 == p;
                        if last_step {
                            let dim_p = hs.sectors[ring.gs[w]].dim;
                            let later = later_of(&smooth, pin.0, z_w, p != start as usize);
                            read_block(
                                &smooth,
                                self.state.propagators[ring.gs[w]],
                                dim_p,
                                pin.0,
                                z_w,
                                later,
                                &mut block,
                            );
                            step(
                                &mut stage2,
                                &stage1,
                                &block,
                                dim_p,
                                &ring.ops[p],
                                closing,
                                &mut scratch,
                            );
                        }
                        let final_value: &[Complex] = if last_step { &stage2 } else { &stage1 };
                        let mut scalar = current.measure.scale(weight);
                        for &c in &closing_here {
                            let chord = chords[c];
                            let other = open_sites
                                .iter()
                                .find(|&&(index, _)| index == c)
                                .expect("the chord is open")
                                .1;
                            let (a, b) = if chord.2 == w {
                                (z_w, other)
                            } else {
                                (other, z_w)
                            };
                            let flag = if start != 0 {
                                rank(chord.2, start as usize) > rank(chord.3, start as usize)
                            } else {
                                chord.2 > chord.3
                            };
                            let later = later_of(&smooth, a, b, flag);
                            scalar *= read_line(&smooth, ring.lines[c].line.bath, a, b, later);
                        }
                        let mut places = [NO_PLACE; 3];
                        let offset = usize::from(following);
                        if following {
                            places[0] = place_w;
                        }
                        for (j, &c) in kept.iter().enumerate() {
                            places[offset + j] = if chords[c].0 == w {
                                place_w
                            } else {
                                let at = open
                                    .iter()
                                    .position(|&o| o == c)
                                    .expect("the chord is open");
                                state.places[at + usize::from(previous)]
                            };
                        }
                        let entry = next
                            .entry(Memory {
                                start,
                                side,
                                places,
                            })
                            .or_insert_with(|| vec![Complex::ZERO; final_value.len()]);
                        for (dst, src) in entry.iter_mut().zip(final_value.iter()) {
                            *dst += *src * scalar;
                        }
                    }
                }
            }
            table = next;
        }
        // The closing propagator from the vertex creation to the last
        // vertex of the ring, and the trace.
        let last = *order.last().expect("the program places vertices");
        let last_route: &[Leg] = if last < p { before } else { after };
        let mut total = Complex::ZERO;
        for (state, value) in table.iter() {
            let z_last = site_of(last_route, state.places[0]);
            let z_0 = creation(state.side);
            let later = later_of(&smooth, z_0, z_last, state.start != 0);
            read_block(
                &smooth,
                self.state.propagators[ring.gs[count - 1]],
                closing,
                z_0,
                z_last,
                later,
                &mut block,
            );
            scratch.resize(closing * closing, Complex::ZERO);
            multiply(
                &mut scratch[..closing * closing],
                Flat {
                    elements: &block,
                    cols: closing,
                },
                Flat {
                    elements: value,
                    cols: closing,
                },
            );
            for i in 0..closing {
                total += scratch[i * closing + i];
            }
        }
        total * ring.prefactor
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
    /// one and `-i dtau` on the imaginary axis. The integrals follow the
    /// rule of the third order ([`Self::program`]): over the short
    /// intervals the subdivision with the interpolation of the window.
    fn routed_real(&self, ring: &Ring<'_>, n: usize, j: usize, greater: bool) -> Complex {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        let step_size = Complex::new(h, 0.0);
        let leg = |branch: Branch, first: f64, length: f64, measure: Complex, wrapped: bool| Leg {
            branch,
            first,
            length,
            measure,
            wrapped,
        };
        let short = [leg(
            Branch::Forward,
            j as f64,
            (n - j) as f64,
            step_size,
            false,
        )];
        let long = [
            leg(
                Branch::Backward,
                n as f64,
                n as f64,
                step_size.scale(-1.0),
                false,
            ),
            leg(
                Branch::Imaginary,
                0.0,
                end as f64,
                Complex::new(0.0, -dtau),
                false,
            ),
            leg(Branch::Forward, 0.0, j as f64, step_size, true),
        ];
        let (before, after) = if greater {
            (short.as_slice(), long.as_slice())
        } else {
            (long.as_slice(), short.as_slice())
        };
        let (creation, pin_site, pin_wrapped) = if greater {
            (
                site(Branch::Forward, j as f64),
                site(Branch::Forward, n as f64),
                false,
            )
        } else {
            (
                site(Branch::Forward, n as f64),
                site(Branch::Forward, j as f64),
                true,
            )
        };
        let pin = (pin_site, ring.p as u8);
        if ring.p == 1 {
            self.program(
                ring,
                before,
                after,
                pin,
                pin_wrapped,
                &|_| (creation, 0),
                &|_| creation,
                Some(creation),
            )
        } else {
            self.program(
                ring,
                before,
                after,
                pin,
                pin_wrapped,
                &|_| (creation, 0),
                &|_| creation,
                None,
            )
        }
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
    /// `n`. The rule of the third order is that of [`Self::program`], the
    /// phases those of [`Self::routed_real`].
    fn routed_mixed(&self, ring: &Ring<'_>, n: usize, m: usize) -> Complex {
        let (dtau, h) = self.steps;
        let end = self.state.path.ntau();
        let step_size = Complex::new(h, 0.0);
        let turn = Complex::new(0.0, -dtau);
        let leg = |branch: Branch, first: f64, length: f64, measure: Complex, wrapped: bool| Leg {
            branch,
            first,
            length,
            measure,
            wrapped,
        };
        let before = [
            leg(
                Branch::Backward,
                n as f64,
                n as f64,
                step_size.scale(-1.0),
                false,
            ),
            leg(Branch::Imaginary, 0.0, m as f64, turn, false),
        ];
        let after = [
            leg(Branch::Imaginary, m as f64, (end - m) as f64, turn, false),
            leg(Branch::Forward, 0.0, n as f64, step_size, true),
        ];
        let pin = (site(Branch::Imaginary, m as f64), ring.p as u8);
        let total = if ring.p == 1 {
            let creation = site(Branch::Forward, n as f64);
            self.program(
                ring,
                &before,
                &after,
                pin,
                false,
                &|_| (creation, 1),
                &|_| creation,
                Some(creation),
            )
        } else {
            let base = |leg: usize| -> (Site, u8) {
                if leg == 0 {
                    (site(Branch::Backward, n as f64), 0)
                } else {
                    (site(Branch::Forward, n as f64), 1)
                }
            };
            let creation = |side: u8| -> Site {
                if side == 0 {
                    site(Branch::Backward, n as f64)
                } else {
                    site(Branch::Forward, n as f64)
                }
            };
            self.program(ring, &before, &after, pin, false, &base, &creation, None)
        };
        total.conj()
    }

    /// The third order of `ring` from the origin of the imaginary axis up
    /// to the point `I(m)`, in the units of the rings ([`Self::matsubara`]
    /// takes `1/i`): the vertex creation at the origin, the vertex
    /// annihilation at `I(m)`, the vertices in front of `v_p` between them
    /// and the ones behind it up to the end of the axis, every vertex with
    /// the step of the axis, by [`Self::program`].
    fn routed_axis(&self, ring: &Ring<'_>, m: usize) -> Complex {
        let end = self.state.path.ntau();
        let step_size = Complex::new(self.steps.0, 0.0);
        let leg = |branch: Branch, first: f64, length: f64, measure: Complex, wrapped: bool| Leg {
            branch,
            first,
            length,
            measure,
            wrapped,
        };
        let before = [leg(Branch::Imaginary, 0.0, m as f64, step_size, false)];
        let after = [leg(
            Branch::Imaginary,
            m as f64,
            (end - m) as f64,
            step_size,
            false,
        )];
        let origin = site(Branch::Imaginary, 0.0);
        let pin = (site(Branch::Imaginary, m as f64), ring.p as u8);
        let constant = if ring.p == 1 { Some(origin) } else { None };
        self.program(
            ring,
            &before,
            &after,
            pin,
            false,
            &|_| (origin, 0),
            &|_| origin,
            constant,
        )
    }
}
