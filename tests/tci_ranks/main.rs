// Project : nQIST
// File    : tests/tci_ranks/main.rs
// Purpose : the feasibility measurements of the TCI solver. The first ones
//           are calibrations on synthetic functions: how the rank of an
//           interpolation depends on where a function fails to be smooth,
//           on a coordinate face or across an oblique hyperplane of its
//           coordinates, on the order of smoothness there, and on the
//           degree of a local interpolation that reads a grid function at
//           a continuous time.

use std::time::Instant;

use nqist::tci::{Fit, TciOptions, Termination};

/// The analytic function of the calibrations: of the sum of the scaled
/// coordinates alone, with its pole outside the unit box.
fn analytic(t: f64) -> f64 {
    1.0 / (2.0 + t)
}

/// [`analytic`] up to the hyperplane `t = 0` and beyond it the Taylor
/// polynomial of the degree `k` at `0` under a factor that is flat to
/// that order there: the continuation is `k` times continuously
/// differentiable across the hyperplane.
fn blended(t: f64, k: usize) -> f64 {
    if t <= 0.0 {
        return analytic(t);
    }
    let polynomial: f64 = (0..=k)
        .map(|j| {
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            sign * t.powi(j as i32) / 2f64.powi(j as i32 + 1)
        })
        .sum();
    polynomial * (-t.powi(k as i32 + 1)).exp()
}

/// The stretch and the shift of the argument of a reader in the generic
/// case, taken from irrational numbers so that the nodes of the reader
/// never meet the points at which the integrand is sampled.
const STRETCH: f64 = std::f64::consts::FRAC_1_SQRT_2;
const SHIFT: f64 = 0.101_815_1;

/// [`analytic`] read at the continuous argument `t` through its local
/// Lagrange interpolation of the degree `p` on the grid
/// `-1 + 2 k / n`, `k = 0..=n`: the way a reader evaluates a grid
/// function between its points.
fn interpolated(t: f64, n: usize, p: usize) -> f64 {
    let point = |k: usize| -1.0 + 2.0 * k as f64 / n as f64;
    let cell = (t + 1.0) * 0.5 * n as f64;
    // the `p + 1` points around `t`, kept on the grid
    let start = (cell as usize).saturating_sub(p / 2).min(n - p);
    (0..=p)
        .map(|i| {
            let weight: f64 = (0..=p)
                .filter(|&j| j != i)
                .map(|j| (t - point(start + j)) / (point(start + i) - point(start + j)))
                .product();
            weight * analytic(point(start + i))
        })
        .sum()
}

/// The functions of the calibration, of `t`, the sum of the scaled
/// coordinates minus one, and of the first scaled coordinate `u0`.
#[derive(Clone, Copy)]
enum Kind {
    /// [`analytic`] everywhere.
    Analytic,
    /// [`analytic`] on the half of the box `u0 <= 1 / 2`, zero on the
    /// other one: a jump across a coordinate face.
    Face,
    /// [`analytic`] up to the hyperplane `t = 0`, zero beyond it: a jump
    /// across an oblique hyperplane, the zero extension of an integrand
    /// outside the configurations it is defined on.
    Step,
    /// [`analytic`] of `|t|`: a kink across the oblique hyperplane.
    Kink,
    /// [`blended`] of the degree `k`: `k` times continuously
    /// differentiable across the oblique hyperplane.
    Blend(usize),
}

impl Kind {
    fn name(self) -> String {
        match self {
            Kind::Analytic => "analytic".to_string(),
            Kind::Face => "jump across a coordinate face".to_string(),
            Kind::Step => "jump across the oblique hyperplane".to_string(),
            Kind::Kink => "kink across the oblique hyperplane".to_string(),
            Kind::Blend(k) => format!("C{k} across the oblique hyperplane"),
        }
    }

    fn value(self, t: f64, u0: f64) -> f64 {
        match self {
            Kind::Analytic => analytic(t),
            Kind::Face => {
                if u0 <= 0.5 {
                    analytic(t)
                } else {
                    0.0
                }
            }
            Kind::Step => {
                if t <= 0.0 {
                    analytic(t)
                } else {
                    0.0
                }
            }
            Kind::Kink => analytic(t.abs()),
            Kind::Blend(k) => blended(t, k),
        }
    }
}

/// What one interpolation cost and reached.
struct Measured {
    max_rank: usize,
    evaluations: usize,
    termination: Termination,
    error: f64,
    seconds: f64,
}

/// The interpolation of `function` of `sites` coordinates in `0..n`, to
/// the tolerance `1e-8` and with the bond dimension capped at `max_rank`.
fn measure(
    sites: usize,
    n: usize,
    max_rank: usize,
    function: &dyn Fn(&[usize]) -> f64,
) -> Measured {
    let dims = vec![n; sites];
    let options = TciOptions {
        tolerance: 1e-8,
        max_rank,
        ..TciOptions::default()
    };
    let mut fit = Fit::new(function, &dims).unwrap_or_else(|e| panic!("Fit::new: {e}"));
    let started = Instant::now();
    let (termination, stats) = fit
        .run(&vec![0; sites], &options)
        .unwrap_or_else(|e| panic!("Fit::run: {e}"));
    Measured {
        max_rank: stats.max_rank,
        evaluations: stats.evaluations,
        termination,
        error: stats.error,
        seconds: started.elapsed().as_secs_f64(),
    }
}

/// [`measure`] with a line of the table printed.
fn report(
    name: &str,
    sites: usize,
    n: usize,
    max_rank: usize,
    function: &dyn Fn(&[usize]) -> f64,
) -> Measured {
    let measured = measure(sites, n, max_rank, function);
    println!(
        "{name:<44} sites {sites} n {n:>3}: max rank {:>3} (cap {max_rank:>3}), {:>9} evaluations, {:?}, largest error estimate {:.1e}, {:.2} s",
        measured.max_rank,
        measured.evaluations,
        measured.termination,
        measured.error,
        measured.seconds
    );
    measured
}

/// The function `kind` of the scaled coordinates, as the interpolation
/// takes it.
fn function_of(kind: Kind, n: usize) -> impl Fn(&[usize]) -> f64 {
    move |g: &[usize]| {
        let sum: f64 = g.iter().map(|&x| x as f64 / n as f64).sum();
        kind.value(sum - 1.0, g[0] as f64 / n as f64)
    }
}

/// [`analytic`] read through [`interpolated`] of the degree `p` at the sum
/// of two scaled coordinates in `0..n`, stretched by `stretch` and shifted
/// by `shift`, with a line of the table printed:
/// the rank and the largest deviation of the reader from the analytic
/// function between the grid points.
fn report_reader(p: usize, n: usize, stretch: f64, shift: f64) -> Measured {
    let function = move |g: &[usize]| {
        let sum: f64 = g.iter().map(|&x| x as f64 / n as f64).sum();
        interpolated(stretch * (sum - 1.0) + shift, n, p)
    };
    let deviation = (0..10 * n)
        .map(|i| {
            let t = -1.0 + 2.0 * (i as f64 + 0.37) / (10 * n) as f64;
            (interpolated(t, n, p) - analytic(t)).abs()
        })
        .fold(0.0f64, f64::max);
    let cap = 128.min(n);
    let measured = measure(2, n, cap, &function);
    println!(
        "reader of the degree {p} on {n:>3} points, 2 sites, the argument stretched by {stretch:.4} and shifted by {shift:.4}: max rank {:>3} (cap {cap:>3}), {:>9} evaluations, {:?}, largest error estimate {:.1e}; the reader leaves the analytic function by {deviation:.1e}; {:.2} s",
        measured.max_rank,
        measured.evaluations,
        measured.termination,
        measured.error,
        measured.seconds
    );
    measured
}

#[test]
fn smoothness_across_an_oblique_hyperplane_sets_the_rank() {
    // The picture behind the feasibility study: the analytic function is
    // cheap, a jump across a coordinate face costs a small multiple of it
    // and does not grow with the number of grid points, a jump across an
    // oblique hyperplane costs a rank that grows with that number, and a
    // continuation across the hyperplane costs less the smoother it is.
    let kind = |k: Kind, n: usize| report(&k.name(), 2, n, 256, &function_of(k, n));
    let analytic = kind(Kind::Analytic, 64);
    let face64 = kind(Kind::Face, 64);
    let face128 = kind(Kind::Face, 128);
    let step64 = kind(Kind::Step, 64);
    let step128 = kind(Kind::Step, 128);
    let blends: Vec<Measured> = (0..=3).map(|k| kind(Kind::Blend(k), 64)).collect();
    assert!(
        analytic.max_rank < 60,
        "the analytic function: {}",
        analytic.max_rank
    );
    assert!(
        face128.max_rank <= face64.max_rank + 4,
        "a jump across a coordinate face grows with the grid: {} then {}",
        face64.max_rank,
        face128.max_rank
    );
    assert!(
        step64.max_rank > face64.max_rank,
        "the oblique jump {} is not dearer than the face jump {}",
        step64.max_rank,
        face64.max_rank
    );
    assert!(
        step128.max_rank >= step64.max_rank + 8,
        "the oblique jump does not grow with the grid: {} then {}",
        step64.max_rank,
        step128.max_rank
    );
    assert!(
        blends[1].max_rank <= blends[0].max_rank && blends[3].max_rank < blends[0].max_rank,
        "the smoother continuations are not cheaper: {:?}",
        blends.iter().map(|m| m.max_rank).collect::<Vec<_>>()
    );
}

#[test]
fn the_degree_of_a_reader_sets_the_rank_of_what_it_reads() {
    // A reader that interpolates a grid function locally is `C(p - 1)`
    // along the changes of its stencil, and those lie across oblique
    // surfaces of the coordinates of a box. Measured on 64 points at the
    // tolerance 1e-8, the argument stretched and shifted so that the
    // samples fall between the nodes of the reader: the readers of the
    // degrees 1 and 2 come out near the full rank (57 and 51) and read
    // the whole tensor, the one of the degree 3 has the rank 13 and reads
    // the whole tensor as well, and from the degree 4 on the rank is that
    // of the analytic function (5). The prediction made first, the rank
    // limit for the degrees 1 to 3, was wrong: the kinks of a reader
    // repeat at every node, and a periodic pattern of kinks needs far
    // fewer harmonics than a single kink. Sampled on the nodes and the
    // midpoints of its cells, which happens when its argument is a sum
    // of the coordinates and the two grids are aligned, the kinks vanish
    // from the samples altogether: the correction lives on every other
    // diagonal only, a rank one sign pattern. That case is the control.
    let mut aligned = Vec::new();
    let mut read = Vec::new();
    for p in [1usize, 2, 3, 4, 6, 8] {
        aligned.push(report_reader(p, 64, 1.0, 0.0).max_rank);
        read.push(report_reader(p, 64, STRETCH, SHIFT));
    }
    let ranks: Vec<usize> = read.iter().map(|m| m.max_rank).collect();
    let evaluations: Vec<usize> = read.iter().map(|m| m.evaluations).collect();
    assert!(
        aligned[..3].iter().all(|&r| r <= 12),
        "the aligned sampling does not hide the kinks: {aligned:?}"
    );
    assert!(
        ranks[0] >= 50 && ranks[1] >= 50,
        "the readers of the degrees 1 and 2 are not near the full rank: {ranks:?}"
    );
    assert!(
        evaluations[..3].iter().all(|&e| e == 64 * 64),
        "the readers of the degrees 1 to 3 do not read the whole tensor: {evaluations:?}"
    );
    assert!(
        ranks[2] <= 20,
        "the reader of the degree 3 is not cheap: {ranks:?}"
    );
    assert!(
        ranks[0] > ranks[1]
            && ranks[1] > ranks[2]
            && ranks[2] > ranks[3]
            && ranks[3..].iter().all(|&r| r <= 6),
        "the rank does not fall with the degree to that of the analytic function: {ranks:?}"
    );
}

#[test]
#[ignore = "the calibration table of the feasibility study, half a minute in release"]
fn the_calibration_table() {
    for sites in [2, 3] {
        let sizes: Vec<usize> = if sites == 2 {
            vec![32, 64, 128, 256]
        } else {
            vec![16, 32]
        };
        for n in sizes {
            // The bond dimension is capped at 64: the incompressible
            // functions would otherwise cost slices of the full rank,
            // and `RankLimit` says enough about them there.
            let cap = 64;
            for kind in [
                Kind::Analytic,
                Kind::Face,
                Kind::Step,
                Kind::Kink,
                Kind::Blend(0),
                Kind::Blend(1),
                Kind::Blend(2),
                Kind::Blend(3),
            ] {
                report(&kind.name(), sites, n, cap, &function_of(kind, n));
            }
        }
    }
}

#[test]
#[ignore = "the reader table of the feasibility study, seconds in release"]
fn the_reader_table() {
    for n in [64usize, 128, 256] {
        for p in [1usize, 2, 3, 4, 6, 8] {
            report_reader(p, n, STRETCH, SHIFT);
        }
    }
}
