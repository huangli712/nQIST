// Project : nQIST
// File    : src/tci/interp.rs
// Purpose : the lines of the skeletons read between the grid points of
//           the contour, through their local Lagrange interpolation.

//! A site of the contour is a branch and a time on it, in the units of
//! the grid step: `0..=nt` on a real branch and `0..=ntau` on the
//! imaginary one. [`Smooth`] reads a stored two-time function
//! ([`super::contour::Stored`]) at two sites the way
//! [`super::contour::OnPath`] reads it at two grid points: every
//! component through its local Lagrange interpolation of one degree on
//! the grid of its own arguments. At a grid point the reading is the
//! stored value, to the last bit.
//!
//! The degree is a cost knob of an interpolation of a skeleton integrand
//! (`tests/tci_ranks`): a reader is `C(p - 1)` along the changes of its
//! stencil, and a function that is only finitely differentiable across an
//! oblique hyperplane of its coordinates needs a tensor rank that grows
//! with the number of grid points. From the degree 4 on, the integrands
//! measured there were as cheap as an analytic function.

use kadanoffbaym::complex::Complex;

use super::contour::{Branch, Element, Path, Stored};
use super::integrand::Reader;

/// A point of the contour at a time on a branch, in the units of the
/// grid step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    /// The branch of the contour.
    pub branch: Branch,
    /// The time on the branch, `0..=nt` on a real one and `0..=ntau` on
    /// the imaginary one.
    pub time: f64,
}

/// The lines read between the grid points of a contour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Smooth {
    path: Path,
    degree: usize,
}

/// The position of a site along the contour: its time on the forward
/// branch, twice the length of the real axis minus its time on the
/// backward one and that length plus its time on the imaginary one. The
/// point two branches share has one position under both of its names.
fn position(site: Site, nt: usize) -> f64 {
    let turn = 2.0 * nt as f64;
    match site.branch {
        Branch::Forward => site.time,
        Branch::Backward => turn - site.time,
        Branch::Imaginary => turn + site.time,
    }
}

/// The stencil of the degree `p` on the grid `0..=n` around `x`, with
/// `x` on the grid and `p <= n`: its first point and the weight of every
/// point of it. A point of the grid gets the weight one there and the
/// others zero.
fn stencil(x: f64, n: usize, p: usize) -> (usize, Vec<f64>) {
    let start = (x as usize).saturating_sub(p / 2).min(n - p);
    (start, lagrange(x, start, p))
}

/// The weights of the Lagrange polynomial of the degree `p` through the
/// nodes `start..=start + p` at `x`: the weight of every node. A node gets
/// the weight one there and the others zero.
///
/// With `N = prod_i (x - start - i)` the weight of the node `i` is
/// `(-1)^(p - i) N / ((x - start - i) i! (p - i)!)`: one product for all
/// of them and a fixed number of operations each, against the products
/// of `p` factors of every weight.
pub(crate) fn lagrange(x: f64, start: usize, p: usize) -> Vec<f64> {
    if let Some(node) = (0..=p).find(|&i| x == (start + i) as f64) {
        let mut weights = vec![0.0; p + 1];
        weights[node] = 1.0;
        return weights;
    }
    let whole = (0..=p).map(|i| x - (start + i) as f64).product::<f64>();
    let mut weights = Vec::with_capacity(p + 1);
    let mut below = 1.0;
    let mut above = (1..=p).map(|i| i as f64).product::<f64>();
    for i in 0..=p {
        let sign = if (p - i) % 2 == 0 { 1.0 } else { -1.0 };
        weights.push(sign * whole / ((x - (start + i) as f64) * below * above));
        below *= (i + 1) as f64;
        if i < p {
            above /= (p - i) as f64;
        }
    }
    weights
}

/// The local Lagrange interpolation of the degree `p` on `0..=n` at `x`
/// of the `value` read on the grid.
fn along(x: f64, n: usize, p: usize, value: impl Fn(usize) -> Complex) -> Complex {
    let (start, weights) = stencil(x, n, p);
    let mut sum = Complex::ZERO;
    for (i, weight) in weights.iter().enumerate() {
        sum += value(start + i).scale(*weight);
    }
    sum
}

/// The product of the local Lagrange interpolations of the degree `p` on
/// `0..=nx` and on `0..=ny` at `(x, y)` of the `value` read on their
/// grid.
fn surface(
    x: f64,
    y: f64,
    nx: usize,
    ny: usize,
    p: usize,
    value: impl Fn(usize, usize) -> Complex,
) -> Complex {
    let (start_x, weights_x) = stencil(x, nx, p);
    let (start_y, weights_y) = stencil(y, ny, p);
    let mut sum = Complex::ZERO;
    for (i, weight_x) in weights_x.iter().enumerate() {
        for (j, weight_y) in weights_y.iter().enumerate() {
            sum += value(start_x + i, start_y + j).scale(weight_x * weight_y);
        }
    }
    sum
}

impl Smooth {
    /// The reading of the degree `degree` on the contour of `path`.
    ///
    /// # Panics
    ///
    /// When the degree is zero, or larger than the number of intervals of
    /// a branch of the path.
    pub fn new(path: Path, degree: usize) -> Self {
        assert!(degree >= 1, "Smooth::new: the degree is at least one");
        let most = if path.nt() == 0 {
            path.ntau()
        } else {
            path.nt().min(path.ntau())
        };
        assert!(
            degree <= most,
            "Smooth::new: the degree {degree} leaves the {most} intervals of a branch"
        );
        Self { path, degree }
    }

    /// The contour.
    pub fn path(&self) -> Path {
        self.path
    }

    /// The degree of the interpolation.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Whether the site lies on the contour.
    fn check(&self, site: Site) {
        let (top, branch) = match site.branch {
            Branch::Forward | Branch::Backward => (self.path.nt(), "a real branch"),
            Branch::Imaginary => (self.path.ntau(), "the imaginary branch"),
        };
        assert!(
            site.time.is_finite() && 0.0 <= site.time && site.time <= top as f64,
            "Smooth: the time {} of a site is not in 0..={top} on {branch}",
            site.time
        );
    }

    /// The Matsubara component at the imaginary time `tau`, in `0..=ntau`.
    fn matsubara(&self, stored: &dyn Stored, at: Element, tau: f64) -> Complex {
        along(tau, self.path.ntau(), self.degree, |s| {
            stored.matsubara(at, s)
        })
    }

    /// The left-mixing component at the real time `t` and the imaginary
    /// time `tau`.
    fn left(&self, stored: &dyn Stored, at: Element, t: f64, tau: f64) -> Complex {
        surface(
            t,
            tau,
            self.path.nt(),
            self.path.ntau(),
            self.degree,
            |i, j| stored.left(at, i, j),
        )
    }

    /// The right-mixing component at the imaginary time `tau` and the
    /// real time `t`.
    fn right(&self, stored: &dyn Stored, at: Element, tau: f64, t: f64) -> Complex {
        surface(
            tau,
            t,
            self.path.ntau(),
            self.path.nt(),
            self.degree,
            |i, j| stored.right(at, i, j),
        )
    }

    /// The greater component at the real times `t1` and `t2`.
    fn greater(&self, stored: &dyn Stored, at: Element, t1: f64, t2: f64) -> Complex {
        surface(
            t1,
            t2,
            self.path.nt(),
            self.path.nt(),
            self.degree,
            |i, j| stored.greater(at, i, j),
        )
    }

    /// The lesser component at the real times `t1` and `t2`.
    fn lesser(&self, stored: &dyn Stored, at: Element, t1: f64, t2: f64) -> Complex {
        surface(
            t1,
            t2,
            self.path.nt(),
            self.path.nt(),
            self.degree,
            |i, j| stored.lesser(at, i, j),
        )
    }
}

impl Reader for Smooth {
    type Site = Site;

    fn same(&self, a: Site, b: Site) -> bool {
        position(a, self.path.nt()) == position(b, self.path.nt())
    }

    fn later(&self, a: Site, b: Site) -> bool {
        position(a, self.path.nt()) > position(b, self.path.nt())
    }

    fn ordered(
        &self,
        stored: &dyn Stored,
        at: Element,
        z1: Site,
        z2: Site,
        later: bool,
    ) -> Complex {
        self.check(z1);
        self.check(z2);
        match (z1.branch.is_real(), z2.branch.is_real()) {
            // both on the imaginary axis: the Matsubara component, of
            // the difference of the times on either side of the exchange
            (false, false) => {
                if later {
                    Complex::I * self.matsubara(stored, at, z1.time - z2.time)
                } else {
                    Complex::I.scale(stored.exchange())
                        * self.matsubara(stored, at, z1.time + self.path.ntau() as f64 - z2.time)
                }
            }
            // the imaginary axis is later than the real one
            (false, true) => self.right(stored, at, z1.time, z2.time),
            (true, false) => self.left(stored, at, z1.time, z2.time),
            (true, true) if later => self.greater(stored, at, z1.time, z2.time),
            (true, true) => self.lesser(stored, at, z1.time, z2.time),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/units/tci/interp_tests.rs"]
mod tests;
