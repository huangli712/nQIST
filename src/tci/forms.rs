// Project : nQIST
// File    : src/tci/forms.rs
// Purpose : Form S: the integral of a skeleton between two external
//           points of the contour, in the coordinates of the unit cube
//           mapped smoothly onto the ordered simplex of its inner
//           vertices.

use std::f64::consts::PI;
use std::num::NonZeroUsize;

use kadanoffbaym::complex::Complex;

use super::contour::Branch;
use super::interp::Site;
use super::options::{PivotSearch, TciError, TciOptions, Termination};
use super::tt::TensorTrain;
use super::{Fit, Rng};

/// The Legendre polynomial of the degree `n` at `x` and its derivative,
/// by the three-term recurrence; `n` is at least one.
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let (mut previous, mut current) = (1.0, x);
    for k in 2..=n {
        let next = ((2 * k - 1) as f64 * x * current - (k - 1) as f64 * previous) / k as f64;
        previous = current;
        current = next;
    }
    (current, n as f64 * (x * current - previous) / (x * x - 1.0))
}

/// The nodes and the weights of the Gauss-Legendre rule of `n` points on
/// the unit interval, the nodes in increasing order. Every node lies
/// inside the interval, so no node ever sits on a face of the unit cube.
pub fn gauss_legendre(n: NonZeroUsize) -> (Vec<f64>, Vec<f64>) {
    let n = n.get();
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in (0..n).rev() {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        // Newton's method on the Legendre polynomial of the degree `n`.
        for _ in 0..100 {
            let (polynomial, derivative) = legendre(n, x);
            let step = polynomial / derivative;
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let (_, derivative) = legendre(n, x);
        nodes.push(0.5 * (x + 1.0));
        weights.push(1.0 / ((1.0 - x * x) * derivative * derivative));
    }
    (nodes, weights)
}

/// A stretch of a branch of the contour between two of its times, in the
/// units of the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stretch {
    /// The branch of the stretch.
    pub branch: Branch,
    /// The time of its start.
    pub lo: f64,
    /// The time of its end, not before the start.
    pub hi: f64,
}

impl Stretch {
    /// The stretch of `branch` from `lo` to `hi`.
    pub fn new(branch: Branch, lo: f64, hi: f64) -> Self {
        Self { branch, lo, hi }
    }

    /// A site of the stretch at `time`.
    pub fn site(&self, time: f64) -> Site {
        Site {
            branch: self.branch,
            time,
        }
    }

    /// The inner vertices of the stretch for the coordinates `u` of the
    /// unit cube: the smooth map onto the ordered simplex,
    /// `x_j = lo + (hi - lo) (1 - prod_{l <= j} (1 - u_l))`.
    pub fn inner(&self, u: &[f64]) -> Vec<Site> {
        let mut product = 1.0;
        u.iter()
            .map(|&coordinate| {
                product *= 1.0 - coordinate;
                self.site(self.lo + (self.hi - self.lo) * (1.0 - product))
            })
            .collect()
    }
}

/// A chain across the contour: from its start to its end, with its inner
/// vertices on one or more stretches; the coordinates of the unit cube
/// lie on the stretches in turn, as many per stretch as the stretch takes.
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    /// The site of the first vertex.
    pub start: Site,
    /// The site of the last vertex.
    pub end: Site,
    /// The stretches of the inner vertices, each with the number of the
    /// vertices that lie on it.
    pub stretches: Vec<(usize, Stretch)>,
}

impl Chain {
    /// The chain from the start of `stretch` to its end, with `count`
    /// inner vertices on it.
    pub fn along(stretch: Stretch, count: usize) -> Self {
        Self {
            start: stretch.site(stretch.lo),
            end: stretch.site(stretch.hi),
            stretches: vec![(count, stretch)],
        }
    }

    /// The chain from `start` to `end`, with the inner vertices on two
    /// stretches: `first.0` of them on `first.1`, then `second.0` of them
    /// on `second.1`.
    pub fn across(
        start: Site,
        first: (usize, Stretch),
        second: (usize, Stretch),
        end: Site,
    ) -> Self {
        Self {
            start,
            end,
            stretches: vec![first, second],
        }
    }

    /// The number of the inner vertices, the coordinates of the cube.
    pub fn coordinates(&self) -> usize {
        self.stretches.iter().map(|&(count, _)| count).sum()
    }

    /// The sites of the vertices for the coordinates `u` of the unit
    /// cube: the start, the inner vertices, the end.
    pub fn sites(&self, u: &[f64]) -> Vec<Site> {
        let mut out = Vec::with_capacity(u.len() + 2);
        out.push(self.start);
        let mut taken = 0;
        for &(count, stretch) in &self.stretches {
            let next = (taken + count).min(u.len());
            out.extend(stretch.inner(&u[taken..next]));
            taken = next;
        }
        out.push(self.end);
        out
    }

    /// The weights of the tensor-product Gauss-Legendre rule of `nodes`
    /// and `gauss` for the smooth map of the stretches, one column per
    /// coordinate: the Jacobian of the map is a product of a factor per
    /// coordinate.
    pub fn weights(&self, nodes: &[f64], gauss: &[f64]) -> Vec<Vec<f64>> {
        let mut out = Vec::with_capacity(self.coordinates());
        for &(count, stretch) in &self.stretches {
            let length = stretch.hi - stretch.lo;
            for local in 0..count {
                out.push(
                    nodes
                        .iter()
                        .zip(gauss)
                        .map(|(node, weight)| {
                            weight * length * (1.0 - node).powi((count - 1 - local) as i32)
                        })
                        .collect(),
                );
            }
        }
        out
    }
}

/// The options of an integral on the unit cube.
pub struct FormOptions {
    /// The Gauss-Legendre nodes per coordinate.
    pub sites: usize,
    /// The tolerance of the interpolation, relative to the mean absolute
    /// value of the integrand on a sample of the cube: the scale of an
    /// integral, where a tolerance relative to the largest value would
    /// leave the bulk of a peaked integrand below the tolerance.
    pub tolerance: f64,
    /// The search for the pivots of the interpolation.
    pub search: PivotSearch,
    /// The index tuples of the random check of the interpolation, away
    /// from its pivots.
    pub checks: usize,
    /// The seed of the random numbers of the sample and of the check.
    pub seed: u64,
}

/// An integral on the unit cube and what its interpolation cost.
pub struct Integral {
    /// The value of the integral, in the units of the grid: the lengths
    /// of the stretches are in steps.
    pub value: Complex,
    /// How the interpolation ended; only [`Termination::Converged`] is a
    /// certificate.
    pub termination: Termination,
    /// The largest deviation of the interpolation from the integrand on
    /// the random check.
    pub pointwise: f64,
    /// The error estimate of the core.
    pub error: f64,
    /// The number of pivots of every bond.
    pub ranks: Vec<usize>,
    /// The number of the evaluations of the integrand.
    pub evaluations: usize,
    /// The interpolation itself, to contract with other weights.
    pub tensor: TensorTrain<Complex>,
}

/// The number of the index tuples of the sample the tolerance is scaled
/// to.
const SAMPLE: usize = 64;

/// The size of a complex number.
fn size(z: Complex) -> f64 {
    z.re.hypot(z.im)
}

/// A random index tuple: one value per coordinate, among the `sites`.
fn draw(rng: &mut Rng, coordinates: usize, sites: usize) -> Vec<usize> {
    (0..coordinates).map(|_| rng.below(sites)).collect()
}

/// The weights as the complex numbers the weighted sum of a tensor of
/// complex entries takes.
fn complex(weights: &[Vec<f64>]) -> Vec<Vec<Complex>> {
    weights
        .iter()
        .map(|column| column.iter().map(|&w| Complex::new(w, 0.0)).collect())
        .collect()
}

/// The integral of `integrand` over the inner vertices of `chain`, on
/// the unit cube with the Gauss-Legendre nodes of `options` per
/// coordinate.
///
/// Returns `None` when the integrand vanishes on the sample: there is no
/// scale to interpolate against.
///
/// # Errors
///
/// [`TciError::EmptyDimension`] without nodes, and the errors of the
/// interpolation: settings that cannot be used or a pivot matrix without
/// an inverse.
pub fn integrate(
    chain: &Chain,
    integrand: &dyn Fn(&[Site]) -> Complex,
    options: &FormOptions,
) -> Result<Option<Integral>, TciError> {
    let (nodes, gauss) =
        gauss_legendre(NonZeroUsize::new(options.sites).ok_or(TciError::EmptyDimension { at: 0 })?);
    let weights = chain.weights(&nodes, &gauss);
    let coordinates = weights.len();
    let at = |index: &[usize]| -> Complex {
        let u: Vec<f64> = index.iter().map(|&k| nodes[k]).collect();
        integrand(&chain.sites(&u))
    };
    let mut rng = Rng::new(options.seed);
    let mut total = 0.0f64;
    for _ in 0..SAMPLE {
        total += size(at(&draw(&mut rng, coordinates, options.sites)));
    }
    let scale = total / SAMPLE as f64;
    if scale < 1e-10 {
        return Ok(None);
    }
    let settings = TciOptions {
        tolerance: options.tolerance * scale,
        search: options.search,
        ..TciOptions::default()
    };
    let dimensions = vec![options.sites; coordinates];
    let mut fit = Fit::new(&at, &dimensions)?;
    let (termination, stats) = fit.run(&vec![0; coordinates], &settings)?;
    let tensor = fit.to_tensor_train()?;
    let ranks = fit.bond_ranks();
    let value = tensor.weighted_sum(&complex(&weights));
    // The core checks a convergence claim on its own count of tuples;
    // this check is the caller's and is reported with the integral.
    let mut pointwise = 0.0f64;
    for _ in 0..options.checks {
        let index = draw(&mut rng, coordinates, options.sites);
        pointwise = pointwise.max(size(tensor.evaluate(&index) - at(&index)));
    }
    Ok(Some(Integral {
        value,
        termination,
        pointwise,
        error: stats.error,
        ranks,
        evaluations: stats.evaluations,
        tensor,
    }))
}

#[cfg(test)]
#[path = "../../tests/units/tci/forms_tests.rs"]
mod tests;
