// Project : nQIST
// File    : tests/units/tci/interp_tests.rs
// Purpose : the lines read between the grid points through their local
//           Lagrange interpolation

use kadanoffbaym::complex::Complex;

use super::{Site, Smooth};
use crate::tci::contour::{Branch, Element, OnPath, Path, Point, Stored};
use crate::tci::integrand::{OnGrid, Reader};
use crate::tci::interp::lagrange;

/// One fermionic level, `H = eps c^dag c`, at the inverse temperature
/// `beta` on a grid of the step `h` in real time and `dtau` in imaginary
/// time: its components in the conventions of `crate::tci::contour`, and
/// by [`ordered`] its contour-ordered value at any two sites.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Level {
    eps: f64,
    beta: f64,
    h: f64,
    dtau: f64,
}

impl Level {
    /// The Boltzmann weights of the empty and of the full level.
    fn weights(self) -> (f64, f64) {
        let decayed = (-self.beta * self.eps).exp();
        (1.0 / (1.0 + decayed), decayed / (1.0 + decayed))
    }

    /// The time of a site on its branch, as the number the propagation of
    /// the level is a function of.
    fn time(self, site: Site) -> Complex {
        match site.branch {
            Branch::Imaginary => Complex::new(0.0, -self.dtau * site.time),
            Branch::Forward | Branch::Backward => Complex::new(self.h * site.time, 0.0),
        }
    }
}

impl Stored for Level {
    fn greater(&self, _at: Element, t1: usize, t2: usize) -> Complex {
        let (empty, _) = self.weights();
        Complex::new(0.0, -empty)
            * Complex::from_polar(1.0, -self.eps * self.h * (t1 as f64 - t2 as f64))
    }

    fn lesser(&self, _at: Element, t1: usize, t2: usize) -> Complex {
        let (_, full) = self.weights();
        Complex::new(0.0, full)
            * Complex::from_polar(1.0, -self.eps * self.h * (t1 as f64 - t2 as f64))
    }

    fn left(&self, _at: Element, t: usize, tau: usize) -> Complex {
        let (empty, _) = self.weights();
        Complex::new(0.0, empty)
            * Complex::new(
                (-self.eps * (self.beta - self.dtau * tau as f64)).exp(),
                0.0,
            )
            * Complex::from_polar(1.0, -self.eps * self.h * t as f64)
    }

    fn right(&self, _at: Element, tau: usize, t: usize) -> Complex {
        let (empty, _) = self.weights();
        Complex::new(0.0, -empty)
            * Complex::new((-self.eps * self.dtau * tau as f64).exp(), 0.0)
            * Complex::from_polar(1.0, self.eps * self.h * t as f64)
    }

    fn matsubara(&self, _at: Element, s: usize) -> Complex {
        let (empty, _) = self.weights();
        Complex::new(-empty * (-self.eps * self.dtau * s as f64).exp(), 0.0)
    }

    fn exchange(&self) -> f64 {
        -1.0
    }
}

/// The contour-ordered value `-i <T_C c(z1) c^dag(z2)>` of the level at
/// the sites `z1` and `z2`, the first operator first when `later`.
fn ordered(level: Level, z1: Site, z2: Site, later: bool) -> Complex {
    let (empty, full) = level.weights();
    let (a, b) = (level.time(z1), level.time(z2));
    let propagate = Complex::from_polar(
        (level.eps * (a.im - b.im)).exp(),
        -level.eps * (a.re - b.re),
    );
    if later {
        Complex::new(0.0, -empty) * propagate
    } else {
        Complex::new(0.0, full) * propagate
    }
}

/// The site of a grid point.
fn site(point: Point) -> Site {
    Site {
        branch: point.branch,
        time: point.index as f64,
    }
}

/// The position of a site along the contour of `nt` real time intervals.
fn position(site: Site, nt: usize) -> f64 {
    match site.branch {
        Branch::Forward => site.time,
        Branch::Backward => 2.0 * nt as f64 - site.time,
        Branch::Imaginary => 2.0 * nt as f64 + site.time,
    }
}

/// The modulus of a complex number.
fn size(c: Complex) -> f64 {
    c.re.hypot(c.im)
}

/// The largest deviation of the reading of the degree `degree` on `path`
/// from the level between the grid points, over the sites of every pair
/// of branches.
fn deviation(level: Level, path: Path, degree: usize) -> f64 {
    let smooth = Smooth::new(path, degree);
    let (nt, ntau) = (path.nt(), path.ntau());
    let reals = [0.0, 3.0, 5.0];
    let imaginaries = [0.0, ntau as f64 / 2.0, ntau as f64 - 3.0];
    let offsets = [0.37, 0.61];
    let mut sites = Vec::new();
    for branch in [Branch::Forward, Branch::Backward] {
        for base in reals {
            for offset in offsets {
                sites.push(Site {
                    branch,
                    time: base + offset,
                });
            }
        }
    }
    for base in imaginaries {
        for offset in offsets {
            sites.push(Site {
                branch: Branch::Imaginary,
                time: base + offset,
            });
        }
    }
    let mut worst = 0.0f64;
    for &z1 in &sites {
        for &z2 in &sites {
            let later = position(z1, nt) > position(z2, nt);
            let read = smooth.ordered(&level, Element::SCALAR, z1, z2, later);
            worst = worst.max(size(read - ordered(level, z1, z2, later)));
        }
    }
    worst
}

#[test]
fn the_level_is_the_primitive_convention_at_the_grid_points() {
    // The reference of the other tests is anchored: read through the
    // grid adapter, the components of the level are the definition of
    // the primitive convention at every pair of grid points.
    let level = Level {
        eps: 1.5,
        beta: 5.0,
        h: 0.1,
        dtau: 5.0 / 16.0,
    };
    let path = Path::new(8, 16);
    let mut worst = 0.0f64;
    for first in 0..path.npoints() {
        for second in 0..path.npoints() {
            let (z1, z2) = (path.point(first), path.point(second));
            let read = OnPath::new(&level, Element::SCALAR, path).value(z1, z2);
            let want = ordered(level, site(z1), site(z2), first >= second);
            worst = worst.max(size(read - want));
        }
    }
    assert!(
        worst < 1e-14,
        "the level leaves its definition by {worst:e}"
    );
}

#[test]
fn the_smooth_reading_is_the_grid_reading_at_the_grid_points() {
    // A Lagrange stencil gives an exact node the weight one and the
    // others zero, so the reading between the points is the grid reading
    // at the points, to the last bit.
    let level = Level {
        eps: 1.5,
        beta: 5.0,
        h: 0.1,
        dtau: 5.0 / 16.0,
    };
    let path = Path::new(8, 16);
    let smooth = Smooth::new(path, 8);
    let mut worst = 0.0f64;
    for first in 0..path.npoints() {
        for second in 0..path.npoints() {
            let (z1, z2) = (path.point(first), path.point(second));
            let later = first >= second;
            let grid = OnPath::new(&level, Element::SCALAR, path).ordered(z1, z2, later);
            let read = smooth.ordered(&level, Element::SCALAR, site(z1), site(z2), later);
            worst = worst.max(size(grid - read));
        }
    }
    assert_eq!(worst, 0.0, "the readings differ at the grid points");
}

#[test]
fn the_smooth_reading_converges_between_the_grid_points() {
    // Between the points the reading misses the level by the error of the
    // interpolation: it falls when the imaginary step is halved and when
    // the degree rises from four to eight.
    let coarse = Level {
        eps: 1.5,
        beta: 5.0,
        h: 0.1,
        dtau: 5.0 / 16.0,
    };
    let fine = Level {
        eps: 1.5,
        beta: 5.0,
        h: 0.1,
        dtau: 5.0 / 32.0,
    };
    let at_coarse = deviation(coarse, Path::new(8, 16), 8);
    let at_fine = deviation(fine, Path::new(8, 32), 8);
    let low = deviation(coarse, Path::new(8, 16), 4);
    println!(
        "the reading of the degree 8 misses the level by {at_coarse:e} on 16 imaginary intervals, by {at_fine:e} on 32; the degree 4 misses it by {low:e} on 16"
    );
    assert!(
        at_coarse < 1e-5,
        "the degree 8 on 16 intervals: {at_coarse:e}"
    );
    assert!(
        at_fine < at_coarse / 200.0,
        "halving the imaginary step: {at_coarse:e} then {at_fine:e}"
    );
    assert!(
        low > 100.0 * at_coarse,
        "the degree 4 against the degree 8: {low:e} against {at_coarse:e}"
    );
}

#[test]
fn sites_are_ordered_along_the_contour() {
    // The contour is one path: a site comes later than another when its
    // position on it is larger, and the point two branches share is one
    // site under both of its names.
    let path = Path::new(3, 5);
    let smooth = Smooth::new(path, 3);
    let top = Site {
        branch: Branch::Forward,
        time: 3.0,
    };
    let back_top = Site {
        branch: Branch::Backward,
        time: 3.0,
    };
    let zero = Site {
        branch: Branch::Backward,
        time: 0.0,
    };
    let origin = Site {
        branch: Branch::Imaginary,
        time: 0.0,
    };
    assert!(smooth.same(top, back_top) && smooth.same(zero, origin));
    assert!(!smooth.later(top, back_top) && !smooth.later(back_top, top));
    let run = [
        Site {
            branch: Branch::Forward,
            time: 0.0,
        },
        Site {
            branch: Branch::Forward,
            time: 1.37,
        },
        top,
        Site {
            branch: Branch::Backward,
            time: 2.61,
        },
        zero,
        Site {
            branch: Branch::Imaginary,
            time: 0.5,
        },
        Site {
            branch: Branch::Imaginary,
            time: 4.9,
        },
    ];
    for pair in run.windows(2) {
        assert!(smooth.later(pair[1], pair[0]) && !smooth.same(pair[1], pair[0]));
        assert!(!smooth.later(pair[0], pair[1]));
    }
    // at the grid points the order is that of the path
    let grid = OnGrid::new(path);
    for first in 0..path.npoints() {
        for second in 0..path.npoints() {
            let (a, b) = (path.point(first), path.point(second));
            assert_eq!(smooth.later(site(a), site(b)), grid.later(a, b));
            assert_eq!(smooth.same(site(a), site(b)), grid.same(a, b));
        }
    }
    // on the imaginary axis alone
    let alone = Smooth::new(Path::new(0, 8), 8);
    let (late, early) = (
        Site {
            branch: Branch::Imaginary,
            time: 2.5,
        },
        Site {
            branch: Branch::Imaginary,
            time: 1.25,
        },
    );
    assert!(alone.later(late, early) && !alone.same(late, early));
}

#[test]
#[should_panic = "Smooth::new: the degree is at least one"]
fn a_degree_below_one_is_refused() {
    let _ = Smooth::new(Path::new(3, 5), 0);
}

#[test]
#[should_panic = "Smooth::new: the degree 6 leaves the 3 intervals of a branch"]
fn a_degree_beyond_a_branch_is_refused() {
    let _ = Smooth::new(Path::new(3, 5), 6);
}

/// The weights of `lagrange` are those of their definition, the products
/// of the Lagrange polynomial of the degree `p`: its single-product form
/// agrees with the direct products to the rounding, on the nodes and in
/// between, wherever the stencil starts, and the weights sum to one.
#[test]
fn the_lagrange_weights_are_their_definition() {
    for p in [1, 2, 3, 8, 16, 24] {
        for start in [0, 3, 17] {
            for step in 0..=4 * p {
                let x = start as f64 + step as f64 / 4.0;
                let direct: Vec<f64> = (0..=p)
                    .map(|i| {
                        (0..=p)
                            .filter(|&j| j != i)
                            .map(|j| (x - (start + j) as f64) / (i as f64 - j as f64))
                            .product()
                    })
                    .collect();
                let fast = lagrange(x, start, p);
                let scale = fast
                    .iter()
                    .chain(&direct)
                    .fold(1.0f64, |m: f64, w| m.max(w.abs()));
                let worst = fast
                    .iter()
                    .zip(&direct)
                    .map(|(a, b)| (a - b).abs() / scale)
                    .fold(0.0, f64::max);
                let sum: f64 = fast.iter().sum();
                let total: f64 = fast.iter().map(|w| w.abs()).sum();
                // Measured: at most 1.0e-15 for a weight (the degree 24)
                // and 1.5e-16 on the sum, both relative to the weights
                // (those of the degree 24 reach 2.1e4).
                assert!(
                    worst < 1.0e-13,
                    "lagrange({x}, {start}, {p}): {fast:?} against {direct:?}"
                );
                assert!(
                    (sum - 1.0).abs() < 1.0e-13 * total,
                    "lagrange({x}, {start}, {p}) sums to {sum}"
                );
            }
        }
    }
}
