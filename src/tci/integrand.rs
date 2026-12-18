// Project : nQIST
// File    : src/tci/integrand.rs
// Purpose : the contour-ordered integrand of the skeleton diagrams of
//           the hybridization expansion on a frozen state: a hybridization
//           line read in the primitive convention, the self-energy
//           skeletons and the Green's function loops built on the shared
//           enumeration, and their value at given vertices.

//! Every factor of a skeleton is a two-time function in the primitive
//! convention of [`super::contour`], `K(z1, z2) = -i <T_C A(z1) B(z2)>`,
//! read at the points where its two operators sit. A bath line of a
//! fermion flavor joins the vertex where the electron of the flavor
//! leaves the impurity (the impurity annihilation, the bath creation
//! `f^dag`) to the vertex where it comes back (the impurity creation,
//! the bath annihilation `f`): its factor is the bath function at the
//! point of the coming back and at the point of the leaving, whatever
//! the order of the two vertices on the contour. The direction of a
//! line only enters its prefactor, where the enumeration of
//! `crate::skeleton` counts the backward fermionic lines. The native
//! solvers keep the two directions as two channels; the rules here
//! reproduce their kernels (the tests of `tests/tci_dimer`).
//!
//! A self-energy skeleton is a closed chain written in increasing
//! contour order, a Green's function skeleton a ring whose positions
//! run around the contour from the vertex creation `c^dag` to the
//! vertex annihilation `c` and on around the end of the contour back
//! to the creation; the value of a ring is the trace over the sector
//! it starts in.
//!
//! Two vertices at the same point are ordered as the component the
//! integrand belongs to continues its order into that point
//! ([`Coincident`]): the kernels of the native solvers evaluate the
//! lesser and the left-mixing components with the chain-earlier vertex
//! first, and every other component with the chain-later one.
//!
//! The value at the grid points of the contour is [`Skeleton::value`]
//! and [`Ring::value`]; [`Skeleton::read`] and [`Ring::read`] take any
//! [`Reader`] of the lines instead, one that reads between the points
//! included (`super::interp::Smooth`). Along the nested sums of the
//! rule of the grid, [`Nested`] gives the values of the chains with the
//! work behind the vertex that runs kept from one point to the next.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;

use super::contour::{Element, OnPath, Path, Point, Stored};
use super::interp::{Site, Smooth};
use crate::hilbert::HilbertSpace;
use crate::skeleton::{self, Vertex};

/// The impurity operator a line inserts at one of its ends: the
/// flavour of a fermion line, or the sector-diagonal blocks of a
/// bosonic vertex (the Holstein bath).
#[derive(Clone, Copy)]
pub enum Operator<'a> {
    /// A fermion flavour: its annihilation or creation operator.
    Flavor(usize),
    /// The diagonal blocks of a boson vertex.
    Diag(&'a [(usize, DenseMat)]),
}

/// One bath line of the TCI solver: a two-time function in the
/// primitive convention and the two impurity operators of its ends.
#[derive(Clone, Copy)]
pub struct Line<'a> {
    /// The bath function of the line,
    /// `K(z1, z2) = -i <T_C A(z1) B(z2)>`.
    pub bath: &'a dyn Stored,
    /// The operator at the end where the electron leaves the impurity
    /// (for a fermion line, the flavour of the impurity annihilation
    /// `c`); a boson line carries the diagonal vertex blocks at both
    /// ends.
    pub ann: Operator<'a>,
    /// The operator at the other end (the flavour of the impurity
    /// creation `c^dag` for a fermion line).
    pub cre: Operator<'a>,
    /// Whether the line is fermionic: a bosonic line carries no
    /// exchange sign and no statistics sign for a backward direction.
    pub fermion: bool,
}

/// The skeleton vertex of a TCI operator.
fn vertex<'a>(operator: Operator<'a>) -> Vertex<'a> {
    match operator {
        Operator::Flavor(flavor) => Vertex::Flavor(flavor),
        Operator::Diag(blocks) => Vertex::Diag(blocks),
    }
}

/// What the enumeration carries for a line of one direction.
#[derive(Clone, Copy)]
struct Directed<'a> {
    line: &'a Line<'a>,
    backward: bool,
}

/// The lines as the enumeration takes them, both directions of every
/// one: forward, the electron leaves at the chain-earlier vertex and
/// comes back at the later one; backward, the other way round.
fn directed<'a>(lines: &'a [Line<'a>]) -> Vec<skeleton::Line<'a, Directed<'a>>> {
    let mut out = Vec::with_capacity(2 * lines.len());
    for line in lines {
        out.push(skeleton::Line {
            delta: Directed {
                line,
                backward: false,
            },
            fermion: line.fermion,
            backward: false,
            ann: vertex(line.ann),
            cre: vertex(line.cre),
        });
        out.push(skeleton::Line {
            delta: Directed {
                line,
                backward: true,
            },
            fermion: line.fermion,
            backward: true,
            ann: vertex(line.cre),
            cre: vertex(line.ann),
        });
    }
    out
}

/// A bath line of a skeleton between two of its vertices.
#[derive(Clone, Copy)]
pub struct Chord<'a> {
    /// The vertex where the electron of the flavor leaves the impurity:
    /// the impurity annihilation of the line acts there.
    pub leaves: usize,
    /// The vertex where it comes back: the impurity creation of the
    /// line acts there.
    pub comes: usize,
    /// The hybridization line.
    pub line: &'a Line<'a>,
}

/// A self-energy skeleton of the TCI solver, ready to be evaluated: the
/// closed chain `v_0 --op_0--> v_1 --op_1--> ... --v_N --op_N--> v_0`
/// of `N = 2m - 1` propagators around `m` bath lines.
pub struct Skeleton<'a> {
    /// The order `m`: the number of bath lines.
    pub order: usize,
    /// The sector whose self-energy the skeleton contributes to.
    pub out: usize,
    /// The propagator sectors: the propagator of `gs[k]` carries
    /// `v_k -> v_{k+1}`, `k = 0..N - 1`.
    pub gs: Vec<usize>,
    /// The operator at `v_k`, `k = 0..=N`.
    pub ops: Vec<DenseMat>,
    /// The bath lines.
    pub lines: Vec<Chord<'a>>,
    /// `(-1)^(m-1) i^m` with the statistics signs of the enumeration:
    /// `-1` per backward fermionic line and per crossing of two
    /// fermionic lines.
    pub prefactor: Complex,
}

/// The self-energy skeletons of the order `order` on the hybridization
/// lines `lines`: every connected chord diagram, every assignment of
/// the lines to its chords and both directions of each.
pub fn self_energy<'a>(
    hs: &HilbertSpace,
    lines: &'a [Line<'a>],
    order: usize,
) -> Vec<Skeleton<'a>> {
    let both = directed(lines);
    skeleton::chains(hs, &both, order)
        .into_iter()
        .map(|chain| Skeleton {
            order: chain.order,
            out: chain.out,
            gs: chain.gs,
            ops: chain.ops,
            lines: chain
                .lines
                .iter()
                .map(|&(start, end, l)| {
                    let d = both[l].delta;
                    Chord {
                        // A backward line comes back at the chain-earlier
                        // vertex.
                        leaves: if d.backward { end } else { start },
                        comes: if d.backward { start } else { end },
                        line: d.line,
                    }
                })
                .collect(),
            prefactor: chain.prefactor,
        })
        .collect()
}

/// A frozen state on the contour: the propagators of its sectors.
pub struct State<'a> {
    /// The Fock space: the sectors of the propagators and their
    /// dimensions.
    pub hs: &'a HilbertSpace,
    /// The propagator of every sector in the primitive convention.
    pub propagators: Vec<&'a dyn Stored>,
    /// The contour.
    pub path: Path,
}

/// A way to read the lines of the skeletons at points of the contour:
/// [`OnGrid`] at the grid points, `super::interp::Smooth` between them.
pub trait Reader {
    /// A point of the contour the lines are read at.
    type Site: Copy;

    /// Whether `a` and `b` are one point of the contour.
    fn same(&self, a: Self::Site, b: Self::Site) -> bool;

    /// Whether `a` is not earlier than `b`.
    fn later(&self, a: Self::Site, b: Self::Site) -> bool;

    /// The element `at` of the two-time function `stored` at `z1` and
    /// `z2`, `z1` being not earlier than `z2` when `later`: the value of
    /// the line in the primitive convention, which
    /// [`super::contour::OnPath::ordered`] gives at the grid points.
    fn ordered(
        &self,
        stored: &dyn Stored,
        at: Element,
        z1: Self::Site,
        z2: Self::Site,
        later: bool,
    ) -> Complex;
}

/// The lines read at the grid points of a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnGrid {
    path: Path,
}

impl OnGrid {
    /// The reading of the grid points on the contour of `path`.
    pub fn new(path: Path) -> Self {
        Self { path }
    }

    /// The contour.
    pub fn path(&self) -> Path {
        self.path
    }
}

impl Reader for OnGrid {
    type Site = Point;

    fn same(&self, a: Point, b: Point) -> bool {
        self.path.canonical(a) == self.path.canonical(b)
    }

    fn later(&self, a: Point, b: Point) -> bool {
        self.path.later(a, b)
    }

    fn ordered(
        &self,
        stored: &dyn Stored,
        at: Element,
        z1: Point,
        z2: Point,
        later: bool,
    ) -> Complex {
        OnPath::new(stored, at, self.path).ordered(z1, z2, later)
    }
}

/// The order of two vertices at the same point of the contour: the one
/// the component the integrand belongs to continues into its coincident
/// vertices. The vertices of a skeleton at one point are ordered by
/// their positions in it: [`Coincident::Later`] puts the vertex of the
/// later position later in time, [`Coincident::Earlier`] the other way
/// round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coincident {
    /// The vertex of the later position first: the Matsubara, the
    /// greater and the retarded components.
    Later,
    /// The vertex of the earlier position first: the lesser and the
    /// left-mixing components.
    Earlier,
}

/// The two operators of a single-particle Green's function at the
/// external vertices of its rings: the creation `c^dag` of the flavor
/// `cre`, which opens every ring at `v_0`, and the annihilation `c` of
/// the flavor `ann` at `v_p`.
#[derive(Clone, Copy)]
pub struct Pair {
    /// The flavor of the impurity annihilation `c`.
    pub ann: usize,
    /// The flavor of the impurity creation `c^dag`.
    pub cre: usize,
}

impl skeleton::External for Pair {
    fn open(&self, hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)> {
        Vertex::Flavor(self.cre)
            .block(hs, sector)
            .map(|(s, m)| (s, m.clone()))
    }
    fn close(&self, hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)> {
        Vertex::Flavor(self.ann)
            .block(hs, sector)
            .map(|(s, m)| (s, m.clone()))
    }
    fn fermionic(&self) -> bool {
        true
    }
}

/// A Green's function skeleton of the TCI solver, ready to be
/// evaluated: the ring `v_0 --op_0--> v_1 --op_1--> ... --v_{2k-1}
/// --op_{2k-1}--> v_0` of `2k` propagators around the `k - 1` bath
/// lines of one connected chord diagram, its chord `0` the external
/// pair: the vertex creation `c^dag` at `v_0`, the vertex annihilation
/// `c` at `v_p`. The positions run around the contour: the vertices in
/// front of `v_p` lie on the arc from `z_0` to `z_p`, the ones behind
/// it on the arc from `z_p` around the end of the contour back to
/// `z_0`.
pub struct Ring<'a> {
    /// The Green's function the skeleton contributes to: the index of
    /// its pair in the list [`green`] enumerated on.
    pub vertex: usize,
    /// The order `k`: one more than the number of bath lines.
    pub order: usize,
    /// The propagator sectors: the propagator of `gs[w]` carries
    /// `v_w -> v_{w+1}`, `w = 0..2k - 1`, `v_{2k}` being `v_0`.
    pub gs: Vec<usize>,
    /// The operator at `v_w`, `w = 0..2k - 1`.
    pub ops: Vec<DenseMat>,
    /// The bath lines.
    pub lines: Vec<Chord<'a>>,
    /// The position of the vertex annihilation.
    pub p: usize,
    /// `(-1)^(k-1) i^k` with the statistics signs of the enumeration:
    /// with every factor read in the primitive convention the rings are
    /// the native closures with that sign.
    pub prefactor: Complex,
}

/// The Green's function skeletons of the order `order` of the pairs
/// `pairs` on the hybridization lines `lines`: every connected chord
/// diagram, every assignment of the lines to its chords and both
/// directions of each.
pub fn green<'a>(
    hs: &HilbertSpace,
    pairs: &[Pair],
    lines: &'a [Line<'a>],
    order: usize,
) -> Vec<Ring<'a>> {
    let both = directed(lines);
    skeleton::rings(hs, pairs, &both, order)
        .into_iter()
        .map(|ring| Ring {
            vertex: ring.vertex,
            order: ring.order,
            gs: ring.gs,
            ops: ring.ops,
            lines: ring
                .lines
                .iter()
                .map(|&(ann, cre, l)| {
                    // The enumeration puts the annihilation end of a line
                    // that runs back across `v_p` behind `v_p`: the
                    // electron leaves there and comes back in front of it.
                    let backward = both[l].delta.backward;
                    Chord {
                        leaves: if backward { cre } else { ann },
                        comes: if backward { ann } else { cre },
                        line: both[l].delta.line,
                    }
                })
                .collect(),
            p: ring.p,
            // With every factor read in the primitive convention the
            // product with the prefactor of the enumeration is the
            // Green's function with the other sign at every second order.
            prefactor: if ring.order % 2 == 0 {
                -ring.prefactor
            } else {
                ring.prefactor
            },
        })
        .collect()
}

impl Skeleton<'_> {
    /// [`Self::read`] at the grid points of the contour of the state.
    pub fn value(&self, state: &State<'_>, z: &[Point], tie: Coincident) -> DenseMat {
        self.read(state, &OnGrid::new(state.path), z, tie)
    }

    /// The contour-ordered integrand at the sites `z` in chain order
    /// (`z[k]` at `v_k`, `z[0]` the chain start), the lines read with
    /// `reader`: the prefactor, the bath factor of every line and the
    /// propagator of every segment, with the operators along the chain.
    /// Two vertices at different points are ordered as they lie on the
    /// contour, two at one point as `tie` says.
    pub fn read<R: Reader>(
        &self,
        state: &State<'_>,
        reader: &R,
        z: &[R::Site],
        tie: Coincident,
    ) -> DenseMat {
        assert_eq!(
            z.len(),
            self.ops.len(),
            "Skeleton::read: a site for every vertex of the chain"
        );
        let mut factor = self.prefactor;
        // The bath line of the first order at equal times as the NCA
        // kernel of nQIST takes it ([`equal_time`]).
        let equal = self.lines.len() == 1 && reader.same(z[0], z[1]);
        for chord in &self.lines {
            let line = bath(reader, chord, z, tie, &|w| w);
            let line = if equal {
                equal_time(reader, chord, z, tie, line)
            } else {
                line
            };
            factor *= line;
        }
        // The chain from its start: `op_0`, then the propagator and the
        // operator of every further vertex.
        let mut product = self.ops[0].clone();
        for (k, &sector) in self.gs.iter().enumerate() {
            let (a, b) = (z[k + 1], z[k]);
            let d = block(
                reader,
                state.propagators[sector],
                state.hs.sectors[sector].dim,
                a,
                b,
                order(reader, tie, a, b, k + 1, k),
            );
            product = d.mat_mul(&product);
            product = self.ops[k + 1].mat_mul(&product);
        }
        let dim = state.hs.sectors[self.out].dim;
        for row in 0..dim {
            for col in 0..dim {
                product.set(row, col, factor * product.get(row, col));
            }
        }
        product
    }
}

impl Ring<'_> {
    /// [`Self::read`] at the grid points of the contour of the state.
    pub fn value(&self, state: &State<'_>, z: &[Point], tie: Coincident) -> Complex {
        self.read(state, &OnGrid::new(state.path), z, tie)
    }

    /// The contour-ordered integrand at the sites `z` in the order of
    /// the ring (`z[w]` at `v_w`, `z[0]` the vertex creation, `z[p]` the
    /// vertex annihilation), the lines read with `reader`: the trace
    /// over its sector of the ring with its prefactor, the bath factor
    /// of every line and the propagator of every segment. Two vertices
    /// at different points are ordered as they lie on the contour, two
    /// at one point by their positions in the ring as `tie` says, the
    /// positions counted from where the contour order of the sites
    /// starts: the site that lies behind its predecessor in the ring.
    /// When the vertex creation is the earlier one of the two external
    /// vertices, as for the greater component, the propagator that
    /// closes the ring runs around the end of the contour between two
    /// vertices at one point, the long way round where every other
    /// propagator is the short one; when it is the later one, as for
    /// the lesser component, the closing propagator is the short one
    /// and the one that leaves the vertex creation runs around the end.
    /// A ring at one point between its external vertices is the
    /// greater component for [`Coincident::Later`] and the lesser one
    /// for [`Coincident::Earlier`], which counts the positions from
    /// the vertex annihilation there and orders the vertices at one
    /// point as [`Coincident::Later`] does; on the imaginary axis the
    /// Matsubara component at `0` takes [`Coincident::Later`].
    pub fn read<R: Reader>(
        &self,
        state: &State<'_>,
        reader: &R,
        z: &[R::Site],
        tie: Coincident,
    ) -> Complex {
        let n = self.ops.len();
        assert_eq!(
            z.len(),
            n,
            "Ring::read: a site for every vertex of the ring"
        );
        // Where the contour order of the sites starts, in the order of the
        // ring: at the site behind its predecessor; else at the vertex
        // creation, or at the vertex annihilation for a ring at one point
        // between its external vertices that `tie` makes the lesser
        // component. From there the vertices at one point are ordered as
        // for [`Coincident::Later`].
        let mut start = 0;
        for w in 1..n {
            if reader.later(z[w - 1], z[w]) {
                start = w;
            }
        }
        let tie = if tie == Coincident::Earlier && reader.same(z[self.p], z[0]) {
            if start == 0 {
                start = self.p;
            }
            Coincident::Later
        } else {
            tie
        };
        let rank = |w: usize| (w + n - start) % n;
        let mut factor = self.prefactor;
        for chord in &self.lines {
            factor *= bath(reader, chord, z, tie, &rank);
        }
        // The ring from the vertex creation: `op_0`, then the propagator
        // and the operator of every further vertex, up to the propagator
        // that closes the ring at `v_0`.
        let mut product = self.ops[0].clone();
        for (w, &sector) in self.gs.iter().enumerate() {
            // the position the propagator of `v_w` leads to
            let next = if w + 1 < n { w + 1 } else { 0 };
            let (a, b) = (z[next], z[w]);
            let d = block(
                reader,
                state.propagators[sector],
                state.hs.sectors[sector].dim,
                a,
                b,
                order(reader, tie, a, b, rank(next), rank(w)),
            );
            product = d.mat_mul(&product);
            if w + 1 < n {
                product = self.ops[w + 1].mat_mul(&product);
            }
        }
        let closing = state.hs.sectors[self.gs[n - 1]].dim;
        (0..closing).fold(Complex::ZERO, |sum, i| sum + factor * product.get(i, i))
    }
}

/// Whether the vertex at `a` is not earlier than the one at `b`: the
/// vertices of a skeleton at one point are ordered as `tie` says by
/// their numbers `pa` and `pb` in it, the positions for a chain and the
/// positions counted from where the contour order of the sites starts
/// for a ring.
fn order<R: Reader>(
    reader: &R,
    tie: Coincident,
    a: R::Site,
    b: R::Site,
    pa: usize,
    pb: usize,
) -> bool {
    if reader.same(a, b) {
        (tie == Coincident::Later) == (pa > pb)
    } else {
        reader.later(a, b)
    }
}

/// Whether the vertex `pa` of the chains of the rule of the grid comes
/// after the vertex `pb` ([`Nested::in_order`]): on the contour when the
/// two differ; at one point of the real axis, for the chain that runs
/// against the contour ([`Coincident::Earlier`]), as next to the point,
/// the vertices named on the backward branch after the ones named on the
/// forward branch and then in the order of the positions, the start of
/// the chain the latest of the forward branch; in the order of the
/// positions for any other pair at one point.
fn pair_later(latest_start: bool, reader: &OnGrid, z: &[Point], pa: usize, pb: usize) -> bool {
    let (a, b) = (&z[pa], &z[pb]);
    if !reader.same(*a, *b) {
        return reader.later(*a, *b);
    }
    if !latest_start
        || a.branch == super::contour::Branch::Imaginary
        || b.branch == super::contour::Branch::Imaginary
    {
        return pa > pb;
    }
    let key = |p: usize| {
        let position = if p == 0 { usize::MAX } else { p };
        (
            u8::from(z[p].branch == super::contour::Branch::Backward),
            position,
        )
    };
    key(pa) > key(pb)
}

/// The bath function of a line at the vertex where the electron comes
/// back and at the one where it leaves; `rank` numbers the vertices as
/// [`order`] takes them.
fn bath<R: Reader>(
    reader: &R,
    chord: &Chord<'_>,
    z: &[R::Site],
    tie: Coincident,
    rank: &dyn Fn(usize) -> usize,
) -> Complex {
    let (comes, leaves) = (z[chord.comes], z[chord.leaves]);
    let later = order(
        reader,
        tie,
        comes,
        leaves,
        rank(chord.comes),
        rank(chord.leaves),
    );
    reader.ordered(chord.line.bath, Element::SCALAR, comes, leaves, later)
}

/// The bath line of a chain of the first order whose two ends are at one
/// point, as the NCA kernel of nQIST takes it at equal times: the lesser
/// self-energy `-Delta^<(t, t)^dag` for the line that leaves at the start
/// of the chain and `Delta^R(t, t) - Delta^<(t, t)^dag` for the one that
/// comes back there, the retarded self-energy `Delta^<(t, t) -
/// Delta^R(t, t)^dag` and `Delta^<(t, t)`. `line` is what the components
/// give at the point, the same values for a state normalized exactly.
fn equal_time<R: Reader>(
    reader: &R,
    chord: &Chord<'_>,
    z: &[R::Site],
    tie: Coincident,
    line: Complex,
) -> Complex {
    let lesser = reader.ordered(
        chord.line.bath,
        Element::SCALAR,
        z[chord.comes],
        z[chord.leaves],
        false,
    );
    match (tie, chord.comes > chord.leaves) {
        (Coincident::Earlier, true) => -lesser.conj(),
        (Coincident::Earlier, false) => line - lesser - lesser.conj(),
        (Coincident::Later, true) => lesser - (line - lesser).conj(),
        (Coincident::Later, false) => line,
    }
}

/// The block of the propagator of a sector of dimension `dim` at the
/// sites `a` (first) and `b`, the first one not earlier when `later`.
fn block<R: Reader>(
    reader: &R,
    propagator: &dyn Stored,
    dim: usize,
    a: R::Site,
    b: R::Site,
    later: bool,
) -> DenseMat {
    let mut out = DenseMat::zeros(dim);
    for row in 0..dim {
        for col in 0..dim {
            out.set(
                row,
                col,
                reader.ordered(propagator, Element { row, col }, a, b, later),
            );
        }
    }
    out
}

/// A matrix by its row-major elements and its number of columns.
#[derive(Clone, Copy)]
pub(crate) struct Flat<'a> {
    pub(crate) elements: &'a [Complex],
    pub(crate) cols: usize,
}

/// `left · right` into `out`, element by element the operations of
/// `DenseMat::mat_mul` in its order: a zero element of the left factor
/// takes no product, as it does not there.
pub(crate) fn multiply(out: &mut [Complex], left: Flat<'_>, right: Flat<'_>) {
    let (k, m) = (left.cols, right.cols);
    let n = left.elements.len() / k;
    out[..n * m].fill(Complex::ZERO);
    if n == 1 && k == 1 && m == 1 {
        out[0] = left.elements[0] * right.elements[0];
        return;
    }
    for i in 0..n {
        for p in 0..k {
            let a = left.elements[i * k + p];
            if a == Complex::ZERO {
                continue;
            }
            for (j, b) in right.elements[p * m..(p + 1) * m].iter().enumerate() {
                out[i * m + j] += a * *b;
            }
        }
    }
}

/// Whether the point `a` is not earlier than the point `b` for a line
/// read at the sites `a` and `b`: by the contour order when they differ
/// and as `flag` says at one point.
pub(crate) fn later_of(smooth: &Smooth, a: Site, b: Site, flag: bool) -> bool {
    if smooth.same(a, b) {
        flag
    } else {
        smooth.later(a, b)
    }
}

/// The element `at` of the two-time function `stored` at the sites `a`
/// and `b`, `a` not earlier than `b` when `later`: directly at the grid
/// points, off the grid through the interpolation of `smooth`.
pub(crate) fn read_at(
    smooth: &Smooth,
    stored: &dyn Stored,
    at: Element,
    a: Site,
    b: Site,
    later: bool,
) -> Complex {
    let integral = |s: Site| s.time >= 0.0 && s.time.fract() == 0.0;
    if integral(a) && integral(b) {
        let point = |s: Site| Point {
            branch: s.branch,
            index: s.time as usize,
        };
        OnPath::new(stored, at, smooth.path()).ordered(point(a), point(b), later)
    } else {
        smooth.ordered(stored, at, a, b, later)
    }
}

/// The scalar line `stored` at the sites `a` and `b`, `a` not earlier
/// than `b` when `later`.
pub(crate) fn read_line(
    smooth: &Smooth,
    stored: &dyn Stored,
    a: Site,
    b: Site,
    later: bool,
) -> Complex {
    read_at(smooth, stored, Element::SCALAR, a, b, later)
}

/// The block of the propagator of a sector of the dimension `dim` at the
/// sites `a` (first) and `b`, the first one not earlier when `later`,
/// into `out` in row-major order.
pub(crate) fn read_block(
    smooth: &Smooth,
    propagator: &dyn Stored,
    dim: usize,
    a: Site,
    b: Site,
    later: bool,
    out: &mut Vec<Complex>,
) {
    out.clear();
    out.reserve(dim * dim);
    for row in 0..dim {
        for col in 0..dim {
            out.push(read_at(
                smooth,
                propagator,
                Element { row, col },
                a,
                b,
                later,
            ));
        }
    }
}

/// `out = op · block · value` for matrices in row-major order: `block` is
/// `block_dim` by `block_dim`, `value` has `cols` columns and as many
/// rows as `block`, `op` left-multiplies their product; `scratch` holds
/// the intermediate.
pub(crate) fn step(
    out: &mut Vec<Complex>,
    value: &[Complex],
    block: &[Complex],
    block_dim: usize,
    op: &DenseMat,
    cols: usize,
    scratch: &mut Vec<Complex>,
) {
    scratch.resize(block_dim * cols, Complex::ZERO);
    multiply(
        scratch,
        Flat {
            elements: block,
            cols: block_dim,
        },
        Flat {
            elements: value,
            cols,
        },
    );
    let rows = op.nrows();
    out.resize(rows * cols, Complex::ZERO);
    multiply(
        out,
        Flat {
            elements: op.raw(),
            cols: op.ncols(),
        },
        Flat {
            elements: scratch,
            cols,
        },
    );
}

/// What a level of [`Nested`] holds for every chain.
struct Level {
    /// The product of the operators and the segments up to the vertex
    /// of the level: the operator of the start alone at the level `0`.
    products: Vec<Vec<Complex>>,
    /// The block of the segment that leads to the vertex of the level,
    /// and that block times the product of the level before: empty at
    /// the level `0`.
    blocks: Vec<Vec<Complex>>,
    extended: Vec<Vec<Complex>>,
}

/// The chains of one sector along the nested sums of the rule of the
/// grid: at every point what [`Skeleton::value`] gives for every chain,
/// the same operations in the same order, with the work behind the
/// vertex that runs kept from one point to the next. The chains run
/// from their start, the level `0`, through their inner vertices, the
/// levels `1..`, to their end, the last level. [`Self::enter`] sets the
/// vertex of a level, the vertices of the levels before it being set:
/// it reads the segment that leads to it, extends to it the product of
/// the operators and the segments before, and takes the bath factor of
/// every line whose two ends are set from then on. [`Self::point`] sets
/// the end and gives the sum of the values of the chains in a buffer.
/// Nothing is allocated after [`Self::new`].
pub struct Nested<'a, 'p> {
    /// The state the chains are read on.
    state: &'a State<'p>,
    /// The grid points of its contour.
    grid: OnGrid,
    /// The chains, every one with as many vertices as the first.
    chains: &'a [&'a Skeleton<'a>],
    /// The levels, from the start of the chains to their end.
    levels: Vec<Level>,
    /// The bath factor of every line of every chain, [`None`] until its
    /// two ends are set.
    baths: Vec<Vec<Option<Complex>>>,
    /// The level that sets the last end of every line of every chain.
    settled: Vec<Vec<usize>>,
    /// How two vertices of the chains at one point are ordered.
    tie: Coincident,
}

impl<'a, 'p> Nested<'a, 'p> {
    /// The chains of one sector on `state`, in the order their values
    /// are added.
    pub fn new(state: &'a State<'p>, chains: &'a [&'a Skeleton<'a>]) -> Self {
        assert!(!chains.is_empty(), "Nested::new: a chain at least");
        let hs = state.hs;
        let count = chains[0].ops.len();
        let (mut products, mut blocks, mut extended) = (Vec::new(), Vec::new(), Vec::new());
        for chain in chains {
            assert_eq!(
                chain.ops.len(),
                count,
                "Nested::new: chains with as many vertices as the first"
            );
            assert_eq!(
                chain.out, chains[0].out,
                "Nested::new: chains of one sector"
            );
            assert_eq!(
                chain.ops[0].ncols(),
                hs.sectors[chain.out].dim,
                "Nested::new: the operator of the start opens onto the sector"
            );
            products.push(chain.ops[0].raw().to_vec());
            blocks.push(Vec::new());
            extended.push(Vec::new());
        }
        let mut levels = vec![Level {
            products,
            blocks,
            extended,
        }];
        for level in 1..count {
            let (mut products, mut blocks, mut extended) = (Vec::new(), Vec::new(), Vec::new());
            for chain in chains {
                let (out, rows, dim) = (
                    hs.sectors[chain.out].dim,
                    chain.ops[level].nrows(),
                    hs.sectors[chain.gs[level - 1]].dim,
                );
                products.push(vec![Complex::ZERO; rows * out]);
                blocks.push(vec![Complex::ZERO; dim * dim]);
                extended.push(vec![Complex::ZERO; dim * out]);
            }
            levels.push(Level {
                products,
                blocks,
                extended,
            });
        }
        let baths = chains
            .iter()
            .map(|chain| vec![None; chain.lines.len()])
            .collect();
        let settled = chains
            .iter()
            .map(|chain| {
                chain
                    .lines
                    .iter()
                    .map(|chord| {
                        let (first, last) =
                            (chord.comes.min(chord.leaves), chord.comes.max(chord.leaves));
                        // The end of the chains is set from the start.
                        if last < count - 1 { last } else { first }
                    })
                    .collect()
            })
            .collect();
        Self {
            state,
            grid: OnGrid::new(state.path),
            chains,
            levels,
            baths,
            settled,
            tie: Coincident::Later,
        }
    }

    /// The same sums with two vertices of the chains at one point ordered
    /// as `tie` says, [`Coincident::Later`] as constructed.
    pub fn in_order(mut self, tie: Coincident) -> Self {
        self.tie = tie;
        self
    }

    /// The vertex of the level `level` set at `z[level]`, the vertices
    /// of the levels before set too.
    pub fn enter(&mut self, level: usize, z: &[Point]) {
        let reader = self.grid;
        let latest_start = self.tie == Coincident::Earlier;
        let tie = self.tie;
        let hs = self.state.hs;
        for (k, chain) in self.chains.iter().enumerate() {
            for (l, chord) in chain.lines.iter().enumerate() {
                if self.settled[k][l] == level {
                    let (comes, leaves) = (z[chord.comes], z[chord.leaves]);
                    let mut line = reader.ordered(
                        chord.line.bath,
                        Element::SCALAR,
                        comes,
                        leaves,
                        pair_later(latest_start, &reader, z, chord.comes, chord.leaves),
                    );
                    if chain.lines.len() == 1 && reader.same(z[0], z[1]) {
                        line = equal_time(&reader, chord, z, tie, line);
                    }
                    self.baths[k][l] = Some(line);
                }
            }
            if level == 0 {
                continue;
            }
            let sector = chain.gs[level - 1];
            let (dim, a, b) = (hs.sectors[sector].dim, z[level], z[level - 1]);
            let later = pair_later(latest_start, &reader, z, level, level - 1);
            let propagator = self.state.propagators[sector];
            let (before, at) = self.levels.split_at_mut(level);
            let here = &mut at[0];
            let block = &mut here.blocks[k];
            for row in 0..dim {
                for col in 0..dim {
                    block[row * dim + col] =
                        reader.ordered(propagator, Element { row, col }, a, b, later);
                }
            }
            let out = hs.sectors[chain.out].dim;
            multiply(
                &mut here.extended[k],
                Flat {
                    elements: block.as_slice(),
                    cols: dim,
                },
                Flat {
                    elements: &before[level - 1].products[k],
                    cols: out,
                },
            );
            multiply(
                &mut here.products[k],
                Flat {
                    elements: chain.ops[level].raw(),
                    cols: chain.ops[level].ncols(),
                },
                Flat {
                    elements: &here.extended[k],
                    cols: out,
                },
            );
        }
    }

    /// The end of the chains set at the last of `z`, the inner vertices
    /// of `z` set by [`Self::enter`]: the sum of the values of the
    /// chains in `data`.
    pub fn point(&mut self, z: &[Point], data: &mut [Complex]) {
        let last = self.levels.len() - 1;
        self.enter(last, z);
        data.fill(Complex::ZERO);
        for (k, chain) in self.chains.iter().enumerate() {
            let mut factor = chain.prefactor;
            for bath in &self.baths[k] {
                factor *= bath.expect("Nested::point: the level of every line entered");
            }
            for (entry, element) in data.iter_mut().zip(&self.levels[last].products[k]) {
                *entry += factor * *element * Complex::ONE;
            }
        }
    }
}
