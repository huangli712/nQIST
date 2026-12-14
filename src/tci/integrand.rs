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

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;

use super::contour::{Element, OnPath, Path, Point, Stored};
use crate::hilbert::HilbertSpace;
use crate::skeleton::{self, Vertex};

/// One hybridization line of the TCI solver: the bath function of a
/// fermion flavor in the primitive convention and the two impurity
/// operators of the flavor.
#[derive(Clone, Copy)]
pub struct Line<'a> {
    /// The bath function of the flavor,
    /// `K(z1, z2) = -i <T_C f(z1) f^dag(z2)>`.
    pub bath: &'a dyn Stored,
    /// The flavor of the impurity annihilation `c`: with it the
    /// electron of the flavor leaves the impurity.
    pub ann: usize,
    /// The flavor of the impurity creation `c^dag`: with it the
    /// electron comes back.
    pub cre: usize,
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
            fermion: true,
            backward: false,
            ann: Vertex::Flavor(line.ann),
            cre: Vertex::Flavor(line.cre),
        });
        out.push(skeleton::Line {
            delta: Directed {
                line,
                backward: true,
            },
            fermion: true,
            backward: true,
            ann: Vertex::Flavor(line.cre),
            cre: Vertex::Flavor(line.ann),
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
    /// The contour-ordered integrand at the vertices `z` in chain order
    /// (`z[k]` at `v_k`, `z[0]` the chain start): the prefactor, the
    /// bath factor of every line and the propagator of every segment,
    /// with the operators along the chain. Two vertices at different
    /// points are ordered as they lie on the path, two at one point as
    /// `tie` says.
    pub fn value(&self, state: &State<'_>, z: &[Point], tie: Coincident) -> DenseMat {
        let path = state.path;
        assert_eq!(
            z.len(),
            self.ops.len(),
            "Skeleton::value: a point for every vertex of the chain"
        );
        let mut factor = self.prefactor;
        for chord in &self.lines {
            factor *= bath(chord, z, path, tie);
        }
        // The chain from its start: `op_0`, then the propagator and the
        // operator of every further vertex.
        let mut product = self.ops[0].clone();
        for (k, &sector) in self.gs.iter().enumerate() {
            let (a, b) = (z[k + 1], z[k]);
            let d = block(
                state.propagators[sector],
                state.hs.sectors[sector].dim,
                path,
                a,
                b,
                order(path, tie, a, b, k + 1, k),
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
    /// The contour-ordered integrand at the vertices `z` in the order of
    /// the ring (`z[w]` at `v_w`, `z[0]` the vertex creation, `z[p]` the
    /// vertex annihilation): the trace over its sector of the ring with
    /// its prefactor, the bath factor of every line and the propagator
    /// of every segment. Two vertices at different points are ordered as
    /// they lie on the path, two at one point by their positions in the
    /// ring as `tie` says. The propagator that closes the ring therefore
    /// runs around the end of the contour between two vertices at one
    /// point, the long way round where every other propagator is the
    /// short one. A ring at coincident external vertices is the greater
    /// component for [`Coincident::Later`] and the lesser one for
    /// [`Coincident::Earlier`]; on the imaginary axis the Matsubara
    /// component at `0` takes [`Coincident::Later`].
    pub fn value(&self, state: &State<'_>, z: &[Point], tie: Coincident) -> Complex {
        let path = state.path;
        let n = self.ops.len();
        assert_eq!(
            z.len(),
            n,
            "Ring::value: a point for every vertex of the ring"
        );
        let mut factor = self.prefactor;
        for chord in &self.lines {
            factor *= bath(chord, z, path, tie);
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
                state.propagators[sector],
                state.hs.sectors[sector].dim,
                path,
                a,
                b,
                order(path, tie, a, b, next, w),
            );
            product = d.mat_mul(&product);
            if w + 1 < n {
                product = self.ops[w + 1].mat_mul(&product);
            }
        }
        let closing = state.hs.sectors[self.gs[n - 1]].dim;
        (0..closing).fold(Complex::ZERO, |sum, i| {
            sum + factor * product.get(i, i)
        })
    }
}

/// Whether the vertex at `a` is not earlier than the one at `b` on
/// `path`: the vertices of a skeleton at one point are ordered as `tie`
/// says by their positions `pa` and `pb` in it.
fn order(path: Path, tie: Coincident, a: Point, b: Point, pa: usize, pb: usize) -> bool {
    if path.canonical(a) == path.canonical(b) {
        (tie == Coincident::Later) == (pa > pb)
    } else {
        path.later(a, b)
    }
}

/// The bath function of a line at the vertex where the electron comes
/// back and at the one where it leaves.
fn bath(chord: &Chord<'_>, z: &[Point], path: Path, tie: Coincident) -> Complex {
    let (comes, leaves) = (z[chord.comes], z[chord.leaves]);
    let later = order(path, tie, comes, leaves, chord.comes, chord.leaves);
    OnPath::new(chord.line.bath, Element::SCALAR, path).ordered(comes, leaves, later)
}

/// The block of the propagator of a sector of dimension `dim` at the
/// vertices `a` (first) and `b`, the first one not earlier when `later`.
fn block(
    propagator: &dyn Stored,
    dim: usize,
    path: Path,
    a: Point,
    b: Point,
    later: bool,
) -> DenseMat {
    let mut out = DenseMat::zeros(dim);
    for row in 0..dim {
        for col in 0..dim {
            let on = OnPath::new(propagator, Element { row, col }, path);
            out.set(row, col, on.ordered(a, b, later));
        }
    }
    out
}
