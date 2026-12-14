// Project : nQIST
// File    : src/tci/contour.rs
// Purpose : the Kadanoff-Baym contour as one path of grid points, and the
//           reads of a two-time function stored in the KadanoffBaym
//           components in the primitive convention
//           `K_C(z1, z2) = -i <T_C A(z1) B(z2)>`.

//! The contour runs from `0` along the forward branch to `t_max`, back
//! along the backward branch to `0`, and along the imaginary branch to
//! `-i beta`. A point of it is a branch and the index of its time on that
//! branch.
//!
//! The time ordering exchanges two fermionic operators with a minus sign
//! and two bosonic ones with a plus sign; the sign is `s` below. The
//! components KadanoffBaym stores are, in its conventions,
//!
//! * the greater one `G^>(t1, t2) = -i <A(t1) B(t2)>`,
//! * the lesser one `G^<(t1, t2) = -i s <B(t2) A(t1)>`,
//! * the left-mixing one, of a real and then an imaginary time,
//!   `L(t, tau) = -i s <B(tau) A(t)>`,
//! * the right-mixing one, of an imaginary and then a real time,
//!   `R(tau, t) = -i <A(tau) B(t)>`,
//! * the Matsubara one `-<T_tau A(tau_s) B(0)>`, without a factor `i`.
//!
//! [`OnPath`] turns them into the primitive convention on every pair of
//! branches. At equal points the first operator comes first.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{ContourGreen, LessComp, LmixComp, MatComp, PseudoGreen, RetComp};

/// A branch of the contour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Branch {
    /// From `0` to `t_max`.
    Forward,
    /// From `t_max` back to `0`.
    Backward,
    /// From `0` to `-i beta`.
    Imaginary,
}

impl Branch {
    /// Whether the times of the branch are real.
    pub fn is_real(self) -> bool {
        self != Branch::Imaginary
    }
}

/// A grid point on the contour: its branch and the index of its time
/// there, in `0..=nt` on a real branch and in `0..=ntau` on the imaginary
/// one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Point {
    pub branch: Branch,
    pub index: usize,
}

/// The contour of a grid as one path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Path {
    nt: usize,
    ntau: usize,
}

impl Path {
    /// The path of a grid with `nt` real time intervals and `ntau`
    /// imaginary ones; `nt` is zero on the imaginary axis alone.
    pub fn new(nt: usize, ntau: usize) -> Self {
        assert!(
            ntau >= 1,
            "Path::new: the imaginary axis needs at least one interval"
        );
        Self { nt, ntau }
    }

    /// The number of real time intervals.
    pub fn nt(&self) -> usize {
        self.nt
    }

    /// The number of imaginary time intervals.
    pub fn ntau(&self) -> usize {
        self.ntau
    }

    /// The number of points of the path, `2 nt + ntau + 1`.
    pub fn npoints(&self) -> usize {
        2 * self.nt + self.ntau + 1
    }

    /// The point at the position `order` of the path, `0` being the
    /// first.
    pub fn point(&self, order: usize) -> Point {
        assert!(
            order < self.npoints(),
            "Path::point: {order} is not a position on a path of {} points",
            self.npoints()
        );
        let branch = if order <= self.nt {
            Branch::Forward
        } else if order <= 2 * self.nt {
            Branch::Backward
        } else {
            Branch::Imaginary
        };
        let index = match branch {
            Branch::Forward => order,
            Branch::Backward => 2 * self.nt - order,
            Branch::Imaginary => order - 2 * self.nt,
        };
        Point { branch, index }
    }

    /// The position of a point along the path. The point two branches
    /// share has one position under both of its names: `t_max` closes
    /// the forward branch and opens the backward one, `0` closes the
    /// backward branch and opens the imaginary one.
    pub fn order(&self, point: Point) -> usize {
        let top = match point.branch {
            Branch::Forward | Branch::Backward => self.nt,
            Branch::Imaginary => self.ntau,
        };
        assert!(
            point.index <= top,
            "Path::order: {} is not an index on the {:?} branch",
            point.index,
            point.branch
        );
        match point.branch {
            Branch::Forward => point.index,
            Branch::Backward => 2 * self.nt - point.index.min(self.nt),
            Branch::Imaginary => 2 * self.nt + point.index,
        }
    }

    /// Whether `a` comes later than `b`.
    pub fn later(&self, a: Point, b: Point) -> bool {
        self.order(a) > self.order(b)
    }

    /// The name of the branch that reaches `point` first: the one
    /// [`Self::point`] gives for its position, under which the point two
    /// branches share is the same point under both of its names.
    pub fn canonical(&self, point: Point) -> Point {
        self.point(self.order(point))
    }
}

/// One element `(row, col)` of the orbital blocks of a stored function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Element {
    pub row: usize,
    pub col: usize,
}

impl Element {
    /// The element of a function with `1 x 1` blocks.
    pub const SCALAR: Self = Self { row: 0, col: 0 };
}

/// The components of one two-time function as KadanoffBaym stores them,
/// read at one element of the orbital blocks.
pub trait Stored {
    /// `G^>(t1, t2) = -i <A(t1) B(t2)>`, for any `t1` and `t2` in
    /// `0..=nt`.
    fn greater(&self, at: Element, t1: usize, t2: usize) -> Complex;
    /// `G^<(t1, t2) = -i s <B(t2) A(t1)>`, for any `t1` and `t2`.
    fn lesser(&self, at: Element, t1: usize, t2: usize) -> Complex;
    /// The left-mixing component `L(t, tau) = -i s <B(tau) A(t)>`.
    fn left(&self, at: Element, t: usize, tau: usize) -> Complex;
    /// The right-mixing component `R(tau, t) = -i <A(tau) B(t)>`.
    fn right(&self, at: Element, tau: usize, t: usize) -> Complex;
    /// `-<T_tau A(tau_s) B(0)>`, for `s` in `0..=ntau`.
    fn matsubara(&self, at: Element, s: usize) -> Complex;
    /// The sign `s` of exchanging `A` and `B`: `-1` for fermions and `1`
    /// for bosons.
    fn exchange(&self) -> f64;
}

/// The element `(row, col)` of a row-major block of `size2` columns.
fn entry(at: Element, size2: usize) -> usize {
    at.row * size2 + at.col
}

/// The element `(col, row)` of the block: that of its adjoint.
fn entry_adjoint(at: Element, size2: usize) -> usize {
    at.col * size2 + at.row
}

/// The lesser component, stored in the upper triangle.
fn read_lesser(less: &LessComp, at: Element, t1: usize, t2: usize) -> Complex {
    if t1 <= t2 {
        less.raw_block_at(t1 as i64, t2 as i64)[entry(at, less.size2)]
    } else {
        -less.raw_block_at(t2 as i64, t1 as i64)[entry_adjoint(at, less.size2)].conj()
    }
}

/// The left-mixing component.
fn read_left(lmix: &LmixComp, at: Element, t: usize, tau: usize) -> Complex {
    lmix.raw_block_at(t as i64, tau as i64)[entry(at, lmix.size2)]
}

/// The right-mixing component: the adjoint of the left-mixing one at
/// `beta - tau`, with the exchange sign.
fn read_right(lmix: &LmixComp, sign: f64, at: Element, tau: usize, t: usize) -> Complex {
    -Complex::new(sign, 0.0)
        * lmix.raw_block_at(t as i64, lmix.ntau as i64 - tau as i64)[entry_adjoint(at, lmix.size2)]
            .conj()
}

/// The Matsubara component.
fn read_matsubara(mat: &MatComp, at: Element, s: usize) -> Complex {
    mat.get(s, at.row, at.col)
}

/// The greater component of a `ContourGreen`: the retarded one in the
/// lower triangle plus the lesser one, the adjoint of the retarded one
/// out of it.
fn retarded_greater(ret: &RetComp, less: &LessComp, at: Element, t1: usize, t2: usize) -> Complex {
    if t2 < t1 {
        ret.raw_block_at(t1 as i64, t2 as i64)[entry(at, ret.size2)] + read_lesser(less, at, t1, t2)
    } else if t2 == t1 {
        ret.raw_block_at(t1 as i64, t1 as i64)[entry(at, ret.size2)]
            + less.raw_block_at(t1 as i64, t1 as i64)[entry(at, less.size2)]
    } else {
        -ret.raw_block_at(t2 as i64, t1 as i64)[entry_adjoint(at, ret.size2)].conj()
            + read_lesser(less, at, t1, t2)
    }
}

/// The greater component of a `PseudoGreen`, stored in the lower
/// triangle.
fn stored_greater(ret: &RetComp, at: Element, t1: usize, t2: usize) -> Complex {
    if t2 <= t1 {
        ret.raw_block_at(t1 as i64, t2 as i64)[entry(at, ret.size2)]
    } else {
        -ret.raw_block_at(t2 as i64, t1 as i64)[entry_adjoint(at, ret.size2)].conj()
    }
}

impl Stored for ContourGreen {
    fn greater(&self, at: Element, t1: usize, t2: usize) -> Complex {
        retarded_greater(&self.ret, &self.less, at, t1, t2)
    }

    fn lesser(&self, at: Element, t1: usize, t2: usize) -> Complex {
        read_lesser(&self.less, at, t1, t2)
    }

    fn left(&self, at: Element, t: usize, tau: usize) -> Complex {
        read_left(&self.lmix, at, t, tau)
    }

    fn right(&self, at: Element, tau: usize, t: usize) -> Complex {
        read_right(&self.lmix, self.exchange(), at, tau, t)
    }

    fn matsubara(&self, at: Element, s: usize) -> Complex {
        read_matsubara(&self.mat, at, s)
    }

    fn exchange(&self) -> f64 {
        self.sign.as_i64() as f64
    }
}

impl Stored for PseudoGreen {
    fn greater(&self, at: Element, t1: usize, t2: usize) -> Complex {
        stored_greater(&self.ret, at, t1, t2)
    }

    fn lesser(&self, at: Element, t1: usize, t2: usize) -> Complex {
        read_lesser(&self.less, at, t1, t2)
    }

    fn left(&self, at: Element, t: usize, tau: usize) -> Complex {
        read_left(&self.lmix, at, t, tau)
    }

    fn right(&self, at: Element, tau: usize, t: usize) -> Complex {
        read_right(&self.lmix, self.exchange(), at, tau, t)
    }

    fn matsubara(&self, at: Element, s: usize) -> Complex {
        read_matsubara(&self.mat, at, s)
    }

    fn exchange(&self) -> f64 {
        self.sign.as_i64() as f64
    }
}

/// One stored two-time function on the contour of a path.
#[derive(Clone, Copy)]
pub struct OnPath<'a, S: ?Sized> {
    stored: &'a S,
    at: Element,
    path: Path,
}

impl<'a, S: Stored + ?Sized> OnPath<'a, S> {
    /// The element `at` of the orbital blocks of `stored` on the
    /// contour of `path`.
    pub fn new(stored: &'a S, at: Element, path: Path) -> Self {
        Self { stored, at, path }
    }

    /// The contour the function lives on.
    pub fn path(&self) -> Path {
        self.path
    }

    /// The value at the grid points `z1` and `z2` in the primitive
    /// convention `K_C(z1, z2) = -i <T_C A(z1) B(z2)>`: the first operator
    /// comes first when `z1` is not earlier than `z2`, otherwise the
    /// second one does and the exchange sign applies.
    pub fn value(&self, z1: Point, z2: Point) -> Complex {
        let (c1, c2) = (self.path.canonical(z1), self.path.canonical(z2));
        self.ordered(c1, c2, self.path.order(c1) >= self.path.order(c2))
    }

    /// The value as [`Self::value`] for the points as named, with the
    /// order of two points of one branch given explicitly: `later` says
    /// that `z1` is not earlier than `z2`, which for two points that
    /// differ is their order on the path. At one point the primitive
    /// convention puts the first operator first; a component that
    /// continues another order into its coincident points passes it
    /// here. Unlike [`Self::value`] the point `0` stays on the branch
    /// it is named on: named on the imaginary axis, its equal-point
    /// value is the Matsubara one.
    pub fn ordered(&self, z1: Point, z2: Point, later: bool) -> Complex {
        let (at, ntau) = (self.at, self.path.ntau());
        match (z1.branch.is_real(), z2.branch.is_real()) {
            // both on the imaginary axis: the Matsubara component, of
            // the difference of the times on either side of the exchange
            (false, false) => {
                if later {
                    Complex::I * self.stored.matsubara(at, z1.index - z2.index)
                } else {
                    Complex::I.scale(self.stored.exchange())
                        * self.stored.matsubara(at, z1.index + ntau - z2.index)
                }
            }
            // the imaginary axis is later than the real one
            (false, true) => self.stored.right(at, z1.index, z2.index),
            (true, false) => self.stored.left(at, z1.index, z2.index),
            (true, true) if later => self.stored.greater(at, z1.index, z2.index),
            (true, true) => self.stored.lesser(at, z1.index, z2.index),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/units/tci/contour_tests.rs"]
mod tests;
