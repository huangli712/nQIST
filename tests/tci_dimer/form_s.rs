// Project : nQIST
// File    : tests/tci_dimer/form_s.rs
// Purpose : the feasibility measurement of Form S on the imaginary axis:
//           the integrand of the self-energy chains and of the loops of a
//           frozen state in the coordinates of the unit cube, mapped
//           smoothly onto the ordered simplex between two external
//           points, interpolated with the TCI core and integrated with a
//           tensor-product Gauss-Legendre rule, against the nested
//           Gregory sums of the grid.

use std::f64::consts::PI;
use std::time::Instant;

use super::fixture::{BETA, Frozen, Grid, equilibrium};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::weights::Integrator;
use nqist::solver::Solver;
use nqist::tci::contour::{Branch, Element, Point, Stored};
use nqist::tci::integrand::{
    Coincident, Line, Operator, Pair, Ring, Skeleton, State, green, self_energy,
};
use nqist::tci::interp::{Site, Smooth};
use nqist::tci::{Fit, PivotSearch, TciOptions, TensorTrain, Termination};

/// The modulus of a complex number.
fn size(z: Complex) -> f64 {
    z.re.hypot(z.im)
}

/// A complex number for the table.
fn show(z: Complex) -> String {
    format!("{}{:+}i", z.re, z.im)
}

/// A site and a grid point on the imaginary axis.
fn site(time: f64) -> Site {
    Site {
        branch: Branch::Imaginary,
        time,
    }
}

fn point(index: usize) -> Point {
    Point {
        branch: Branch::Imaginary,
        index,
    }
}

/// The Legendre polynomial of the degree `n` at `x` and its derivative,
/// by the three-term recurrence.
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
/// inside the interval.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        // Newton's method on the Legendre polynomial of the degree `n`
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

/// A seeded generator of numbers in `0..1`, for the samples of the checks.
struct Sample(u64);

impl Sample {
    fn next(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// An index tuple with one entry drawn at random per grid of `grids`.
    fn index(&mut self, grids: &[Vec<f64>]) -> Vec<usize> {
        (0..grids.len())
            .map(|k| (self.next() * grids[k].len() as f64) as usize)
            .collect()
    }
}

/// The hybridization lines of the two spins and the state of a frozen
/// run, as the integrand reads them.
fn primitive(frozen: &Frozen) -> (Vec<Line<'_>>, State<'_>) {
    let hs = &frozen.hs;
    let lines = (0..2)
        .map(|spin| Line {
            bath: &frozen.bath[spin],
            ann: Operator::Flavor(hs.flavor(0, spin, false)),
            cre: Operator::Flavor(hs.flavor(0, spin, true)),
            fermion: true,
        })
        .collect();
    let state = State {
        hs,
        propagators: (0..hs.ns())
            .map(|s| &frozen.pp_g[s] as &dyn Stored)
            .collect(),
        path: frozen.grid.path(),
    };
    (lines, state)
}

/// The inner vertices of the stretch `span` of the imaginary axis for
/// the coordinates `u` of the unit cube: the smooth map onto the ordered
/// simplex, `x_j = a + (b - a) (1 - prod_{l <= j} (1 - u_l))`.
fn inner(span: (f64, f64), u: &[f64]) -> Vec<Site> {
    let mut product = 1.0;
    u.iter()
        .map(|&coordinate| {
            product *= 1.0 - coordinate;
            site(span.0 + (span.1 - span.0) * (1.0 - product))
        })
        .collect()
}

/// The sites of a chain with its start at `span.0`, its end at `span.1`
/// and its inner vertices at the coordinates `u`.
fn chain_sites(span: (f64, f64), u: &[f64]) -> Vec<Site> {
    let mut out = Vec::with_capacity(u.len() + 2);
    out.push(site(span.0));
    out.extend(inner(span, u));
    out.push(site(span.1));
    out
}

/// The sites of a ring with its vertex creation at `span.0` and its
/// vertex annihilation at `span.1`: the vertices in front of the
/// annihilation at the first coordinates, on the stretch `span`, the
/// ones behind it at the remaining ones, on the stretch from `span.1`
/// to `end`.
fn ring_sites(ring: &Ring<'_>, span: (f64, f64), end: f64, u: &[f64]) -> Vec<Site> {
    let front = ring.p - 1;
    let mut out = vec![site(span.0); ring.ops.len()];
    out[ring.p] = site(span.1);
    for (position, vertex) in (1..ring.p).zip(inner(span, &u[..front])) {
        out[position] = vertex;
    }
    let behind = (ring.p + 1..ring.ops.len()).zip(inner((span.1, end), &u[front..]));
    for (position, vertex) in behind {
        out[position] = vertex;
    }
    out
}

/// The chains of one order that contribute to one sector, with the state
/// they are read on and the weights of the nested integral.
struct Chains<'s, 'p, 'l> {
    skeletons: &'s [Skeleton<'l>],
    sector: usize,
    state: &'s State<'p>,
    integ: &'s Integrator,
}

impl Chains<'_, '_, '_> {
    /// The order of the chains.
    fn order(&self) -> usize {
        self.skeletons[0].order
    }

    /// The chains summed at `sites`, the lines read by `reader`.
    fn read(&self, reader: &Smooth, sites: &[Site]) -> Complex {
        self.skeletons
            .iter()
            .filter(|s| s.out == self.sector)
            .map(|s| {
                s.read(self.state, reader, sites, Coincident::Later)
                    .get(0, 0)
            })
            .fold(Complex::ZERO, |sum, value| sum + value)
    }

    /// The nested Gregory integral between the chain start `a` and the
    /// chain end `b`, in the units of the grid: every inner vertex runs
    /// from its predecessor to `b`, as the native kernels integrate.
    fn nested(&self, a: usize, b: usize) -> Complex {
        let count = self.skeletons[0].ops.len();
        let mut z = vec![point(a); count];
        z[count - 1] = point(b);
        self.level(&mut z, 1, b, a)
    }

    fn level(&self, z: &mut [Point], level: usize, b: usize, previous: usize) -> Complex {
        if level + 1 == z.len() {
            return self
                .skeletons
                .iter()
                .filter(|s| s.out == self.sector)
                .map(|s| s.value(self.state, &*z, Coincident::Later).get(0, 0))
                .fold(Complex::ZERO, |sum, value| sum + value);
        }
        if previous == b {
            return Complex::ZERO;
        }
        let mut total = Complex::ZERO;
        for x in previous..=b {
            z[level] = point(x);
            let value = self.level(z, level + 1, b, x);
            total += Complex::new(self.integ.giw.at(b - previous, x - previous), 0.0) * value;
        }
        total
    }
}

/// The loops of one order, one pair and one position of the vertex
/// annihilation, with the state they are read on.
struct Loops<'s, 'p, 'l> {
    rings: &'s [&'l Ring<'l>],
    state: &'s State<'p>,
    integ: &'s Integrator,
    /// The vertex creation, the vertex annihilation and the end of the
    /// axis, as Matsubara points.
    span: (usize, usize, usize),
}

impl Loops<'_, '_, '_> {
    /// The loops summed at `sites`, the lines read by `reader`.
    fn read(&self, reader: &Smooth, sites: &[Site]) -> Complex {
        self.rings
            .iter()
            .map(|ring| ring.read(self.state, reader, sites, Coincident::Later))
            .fold(Complex::ZERO, |sum, value| sum + value)
    }

    /// The nested Gregory integral, in the units of the grid: the
    /// vertices in front of the annihilation run from `front` to the
    /// annihilation, the ones behind it from `behind` to the end of the
    /// axis; an interval without length contributes nothing.
    fn nested(&self) -> Complex {
        let (a, m, _) = self.span;
        self.rings
            .iter()
            .map(|ring| {
                let mut z = vec![point(a); ring.ops.len()];
                z[ring.p] = point(m);
                let positions: Vec<usize> = (1..ring.ops.len()).filter(|&w| w != ring.p).collect();
                self.level(ring, &mut z, &positions, 0, a, m)
            })
            .fold(Complex::ZERO, |sum, value| sum + value)
    }

    fn level(
        &self,
        ring: &Ring<'_>,
        z: &mut [Point],
        positions: &[usize],
        level: usize,
        front: usize,
        behind: usize,
    ) -> Complex {
        let (_, m, end) = self.span;
        let Some(&pos) = positions.get(level) else {
            return ring.value(self.state, &*z, Coincident::Later);
        };
        let (lo, hi) = if pos < ring.p {
            (front, m)
        } else {
            (behind, end)
        };
        if hi == lo {
            return Complex::ZERO;
        }
        let mut total = Complex::ZERO;
        for x in lo..=hi {
            z[pos] = point(x);
            let value = if pos < ring.p {
                self.level(ring, z, positions, level + 1, x, behind)
            } else {
                self.level(ring, z, positions, level + 1, front, x)
            };
            total += Complex::new(self.integ.giw.at(hi - lo, x - lo), 0.0) * value;
        }
        total
    }
}

/// An interpolation of the TCI core with what it cost.
struct Interpolated {
    tensor: TensorTrain<Complex>,
    ranks: Vec<usize>,
    evaluations: usize,
    termination: Termination,
    error: f64,
    seconds: f64,
}

/// The interpolation of `function` on the index space of one site per
/// grid of `grids`, the values of a grid being the sites of its site, to
/// the tolerance `tolerance` relative to the mean absolute value on a sample
/// of the index tuples; `None` when that sample vanishes.
fn interpolate(
    grids: &[Vec<f64>],
    function: &dyn Fn(&[usize]) -> Complex,
    search: PivotSearch,
    tolerance: f64,
) -> Option<Interpolated> {
    let dimensions: Vec<usize> = grids.iter().map(Vec::len).collect();
    let mut sample = Sample(0x9E37_79B9_7F4A_7C15);
    // The scale of the tolerance is the mean absolute value on the
    // sample, the scale of an integral: relative to the largest value, a
    // peaked function leaves its bulk below the tolerance.
    let mut total = 0.0f64;
    for _ in 0..64 {
        total += size(function(&sample.index(grids)));
    }
    let scale = total / 64.0;
    if scale < 1e-10 {
        return None;
    }
    let options = TciOptions {
        tolerance: tolerance * scale,
        search,
        ..TciOptions::default()
    };
    let mut fit = Fit::new(function, &dimensions).unwrap_or_else(|e| panic!("Fit::new: {e}"));
    let started = Instant::now();
    let (termination, stats) = fit
        .run(&vec![0; grids.len()], &options)
        .unwrap_or_else(|e| panic!("Fit::run: {e}"));
    let tensor = fit
        .to_tensor_train()
        .unwrap_or_else(|e| panic!("the tensor train of the fit: {e}"));
    Some(Interpolated {
        tensor,
        ranks: fit.bond_ranks(),
        evaluations: stats.evaluations,
        termination,
        error: stats.error,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The weights of the tensor-product Gauss-Legendre rule for the smooth
/// map of the groups of coordinates of `groups` (the count of
/// coordinates and the length of the stretch of each one) onto their
/// ordered simplices: the Jacobian of the map is a product of a factor
/// per coordinate.
fn cube_weights(nodes: &[f64], gauss: &[f64], groups: &[(usize, f64)]) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for &(count, length) in groups {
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

/// The weights as the complex numbers the weighted sum of a tensor of
/// complex entries takes.
fn complex(weights: &[Vec<f64>]) -> Vec<Vec<Complex>> {
    weights
        .iter()
        .map(|column| column.iter().map(|&w| Complex::new(w, 0.0)).collect())
        .collect()
}

/// The tensor-product rule of the `weights` applied to `function`
/// itself, by enumerating every index tuple.
fn direct(weights: &[Vec<f64>], function: &dyn Fn(&[usize]) -> Complex) -> Complex {
    fn walk(
        weights: &[Vec<f64>],
        function: &dyn Fn(&[usize]) -> Complex,
        index: &mut Vec<usize>,
        weight: f64,
    ) -> Complex {
        let Some((first, rest)) = weights.split_first() else {
            return function(index).scale(weight);
        };
        let mut total = Complex::ZERO;
        for (k, &w) in first.iter().enumerate() {
            index.push(k);
            total += walk(rest, function, index, weight * w);
            index.pop();
        }
        total
    }
    walk(weights, function, &mut Vec::new(), 1.0)
}

/// The largest deviation of the interpolation from `function` on
/// `count` index tuples drawn at random, one value per grid of `grids`.
fn deviation(
    grids: &[Vec<f64>],
    tensor: &TensorTrain<Complex>,
    function: &dyn Fn(&[usize]) -> Complex,
    count: usize,
) -> f64 {
    let mut sample = Sample(0xD1B5_4A32_D192_ED03);
    let mut worst = 0.0f64;
    for _ in 0..count {
        let index = sample.index(grids);
        let got = tensor.evaluate(&index);
        worst = worst.max(size(got - function(&index)));
    }
    worst
}

/// The interpolation of `function` once more with every entry of every
/// slice read, for a row that enumerates the rule anyway: the rank the
/// full search stops at is the numerical rank of the function on the
/// nodes, to be set against the rank the block rook search reports.
fn full_search(
    what: &str,
    grids: &[Vec<f64>],
    function: &dyn Fn(&[usize]) -> Complex,
    tolerance: f64,
) {
    match interpolate(grids, function, PivotSearch::Full, tolerance) {
        Some(full) => println!(
            "{what}, the full search: ranks {:?}, {} evaluations, {:?}, error estimate {:.1e}, {:.2} s",
            full.ranks, full.evaluations, full.termination, full.error, full.seconds
        ),
        None => println!("{what}, the full search: it vanishes on the sample"),
    }
}

/// The report of one interpolation: what it cost and how far its
/// integral is from the nested one, in the units of the grid.
fn report(
    what: &str,
    fitted: &Interpolated,
    by_tensor: Complex,
    enumerated: Option<Complex>,
    nested: Complex,
    pointwise: f64,
) {
    println!(
        "{what}: ranks {:?}, {} evaluations, {:?}, error estimate {:.1e}, {:.2} s; pointwise {:.1e}; the integral on the grid: nested {}, the tensor {}, enumerated {}, the tensor against the nested {:.1e}, the enumerated against the nested {}",
        fitted.ranks,
        fitted.evaluations,
        fitted.termination,
        fitted.error,
        fitted.seconds,
        pointwise,
        show(nested),
        show(by_tensor),
        enumerated.map_or("none".to_string(), show),
        size(by_tensor - nested),
        enumerated.map_or_else(
            || "none".to_string(),
            |z| format!("{:.1e}", size(z - nested))
        ),
    );
}

/// One line of the table: the chains on the stretch from `span.0` to
/// `span.1`, interpolated on the unit cube with `sites` Gauss-Legendre
/// nodes per coordinate.
fn chain_row(
    chains: &Chains<'_, '_, '_>,
    reader: &Smooth,
    span: (usize, usize),
    sites: usize,
    tolerance: f64,
) {
    let coordinates = chains.skeletons[0].ops.len() - 2;
    let (nodes, gauss) = gauss_legendre(sites);
    let stretch = (span.0 as f64, span.1 as f64);
    let function = |index: &[usize]| -> Complex {
        let u: Vec<f64> = index.iter().map(|&k| nodes[k]).collect();
        chains.read(reader, &chain_sites(stretch, &u))
    };
    let what = format!(
        "chains order {} sector {} stretch {}..{} with {sites} nodes, the reader of the degree {}, the tolerance {tolerance:.0e}",
        chains.order(),
        chains.sector,
        span.0,
        span.1,
        reader.degree()
    );
    let grids = vec![nodes.clone(); coordinates];
    let Some(fitted) = interpolate(&grids, &function, PivotSearch::BlockRook, tolerance) else {
        println!("{what}: the chains vanish on the sample");
        return;
    };
    let weights = cube_weights(&nodes, &gauss, &[(coordinates, (span.1 - span.0) as f64)]);
    let by_tensor = fitted.tensor.weighted_sum(&complex(&weights));
    let enumerated = (sites.pow(coordinates as u32) <= 70_000).then(|| direct(&weights, &function));
    let pointwise = deviation(&grids, &fitted.tensor, &function, 400);
    if enumerated.is_some() && coordinates > 2 {
        full_search(&what, &grids, &function, tolerance);
    }
    report(
        &what,
        &fitted,
        by_tensor,
        enumerated,
        chains.nested(span.0, span.1),
        pointwise,
    );
}

/// One line of the table: the loops on the stretch of `loops.span`,
/// interpolated on the unit cube with `sites` Gauss-Legendre nodes per
/// coordinate.
fn loop_row(loops: &Loops<'_, '_, '_>, reader: &Smooth, sites: usize, tolerance: f64) {
    let first = loops.rings[0];
    let (front, behind) = (first.p - 1, first.ops.len() - 1 - first.p);
    let coordinates = front + behind;
    let (nodes, gauss) = gauss_legendre(sites);
    let (a, m, end) = loops.span;
    let (stretch, tail) = ((a as f64, m as f64), end as f64);
    let function = |index: &[usize]| -> Complex {
        let u: Vec<f64> = index.iter().map(|&k| nodes[k]).collect();
        loops.read(reader, &ring_sites(first, stretch, tail, &u))
    };
    let what = format!(
        "loops order {} pair {} annihilation at {} stretch {}..{}..{} with {sites} nodes, the reader of the degree {}, the tolerance {tolerance:.0e}",
        first.order,
        first.vertex,
        first.p,
        a,
        m,
        end,
        reader.degree()
    );
    let grids = vec![nodes.clone(); coordinates];
    let Some(fitted) = interpolate(&grids, &function, PivotSearch::BlockRook, tolerance) else {
        println!("{what}: the loops vanish on the sample");
        return;
    };
    let groups = [(front, (m - a) as f64), (behind, (end - m) as f64)];
    let weights = cube_weights(&nodes, &gauss, &groups);
    let by_tensor = fitted.tensor.weighted_sum(&complex(&weights));
    let enumerated = (sites.pow(coordinates as u32) <= 70_000).then(|| direct(&weights, &function));
    let pointwise = deviation(&grids, &fitted.tensor, &function, 400);
    if enumerated.is_some() && coordinates > 2 {
        full_search(&what, &grids, &function, tolerance);
    }
    report(
        &what,
        &fitted,
        by_tensor,
        enumerated,
        loops.nested(),
        pointwise,
    );
}

/// The breadth of a run of the table of Form S.
struct Breadth {
    /// The numbers of imaginary intervals of the grids.
    grids: Vec<usize>,
    /// The sectors whose chains are interpolated.
    sectors: Vec<usize>,
    /// The pairs whose loops are interpolated; none for no loops.
    pairs: Vec<usize>,
    /// The nodes per coordinate for the orders 2 and 3.
    nodes: [Vec<usize>; 2],
    /// The degrees of the reader.
    degrees: Vec<usize>,
    /// The tolerances of the interpolation, relative to the largest
    /// value on the sample of the nodes.
    tolerances: Vec<f64>,
}

/// The table of Form S on the imaginary axis in the breadth `breadth`:
/// the chains of the orders 2 and 3 of every sector on the short and the
/// half stretch, and the loops of every pair on the half stretch, each
/// against the nested Gregory integral of the grid. The nested chains of
/// the orders 1 and 2 are anchored against the frozen self-energy
/// first.
fn the_table(breadth: &Breadth) {
    for &ntau in &breadth.grids {
        let grid = Grid {
            ntau,
            kt: 1,
            ..Grid::small()
        };
        let case =
            super::fixture::case("steady").unwrap_or_else(|| panic!("no case of the name steady"));
        let frozen = equilibrium(&case, &grid, Solver::Ppsc, 2);
        let (lines, state) = primitive(&frozen);
        let integ = Integrator::new(grid.kt as i64);
        let dtau = BETA / ntau as f64;
        // The nested reference is anchored first: the chains of the
        // orders 1 and 2 are the frozen self-energy.
        for m in [ntau / 16, ntau / 2] {
            let mut worst = 0.0f64;
            for sector in 0..frozen.hs.ns() {
                let mut sum = Complex::ZERO;
                for order in [1usize, 2] {
                    let skeletons = self_energy(&frozen.hs, &lines, order);
                    let chains = Chains {
                        skeletons: &skeletons,
                        sector,
                        state: &state,
                        integ: &integ,
                    };
                    sum +=
                        Complex::new(dtau.powi((2 * order - 2) as i32), 0.0) * chains.nested(0, m);
                }
                let sigma: &dyn Stored = &frozen.pp_sigma[sector];
                worst = worst.max(size(sum - Complex::I * sigma.matsubara(Element::SCALAR, m)));
            }
            println!(
                "ntau {ntau}, m {m}: the nested chains of the orders 1 and 2 against the frozen self-energy {worst:.1e}"
            );
            assert!(
                worst < 1e-11,
                "the nested chains are not the frozen self-energy at m = {m}: {worst:e}"
            );
        }
        let pairs: Vec<Pair> = (0..2)
            .map(|spin| Pair {
                ann: frozen.hs.flavor(0, spin, false),
                cre: frozen.hs.flavor(0, spin, true),
            })
            .collect();
        let stretches = [("short", ntau / 16), ("half", ntau / 2)];
        for &degree in &breadth.degrees {
            let reader = Smooth::new(state.path, degree);
            for &tolerance in &breadth.tolerances {
                for order in [2usize, 3] {
                    let sizes = &breadth.nodes[order - 2];
                    let skeletons = self_energy(&frozen.hs, &lines, order);
                    for &sector in &breadth.sectors {
                        let chains = Chains {
                            skeletons: &skeletons,
                            sector,
                            state: &state,
                            integ: &integ,
                        };
                        for &(label, b) in &stretches {
                            for &sites in sizes {
                                println!("--- ntau {ntau}, {label} stretch ---");
                                chain_row(&chains, &reader, (0, b), sites, tolerance);
                            }
                        }
                    }
                    if breadth.pairs.is_empty() {
                        continue;
                    }
                    let rings = green(&frozen.hs, &pairs, &lines, order);
                    // the loops of one position of the vertex annihilation share
                    // the coordinates of the cube
                    let mut positions: Vec<usize> = rings.iter().map(|ring| ring.p).collect();
                    positions.sort();
                    positions.dedup();
                    for &pair in &breadth.pairs {
                        for p in &positions {
                            let of: Vec<&Ring<'_>> = rings
                                .iter()
                                .filter(|ring| ring.vertex == pair && ring.p == *p)
                                .collect();
                            let loops = Loops {
                                rings: &of,
                                state: &state,
                                integ: &integ,
                                span: (0, ntau / 2, ntau),
                            };
                            for &sites in sizes {
                                println!("--- ntau {ntau}, half stretch ---");
                                loop_row(&loops, &reader, sites, tolerance);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "the feasibility table of Form S on the imaginary axis; five minutes in release"]
fn the_integrands_of_a_frozen_state_on_the_unit_cube() {
    the_table(&Breadth {
        grids: vec![64, 128],
        sectors: vec![0, 1, 2, 3],
        pairs: vec![0],
        nodes: [vec![32, 64, 128, 256], vec![16, 32]],
        degrees: vec![8],
        tolerances: vec![1e-8],
    });
}

#[test]
#[ignore = "the chains of the feasibility table of Form S against the degree of the reader and the tolerance of the interpolation; minutes in release"]
fn a_glance_at_the_integrands_on_the_unit_cube() {
    the_table(&Breadth {
        grids: vec![64],
        sectors: vec![0, 1],
        pairs: vec![],
        nodes: [vec![256], vec![16, 32]],
        degrees: vec![16],
        tolerances: vec![1e-6, 1e-8],
    });
}

/// The integral of the cube coordinates of `fitted` for every value of
/// the first grid of `grids`, the anchor: the weights contract every
/// coordinate but the first, which is read value by value. The lengths
/// of the stretches depend on the anchor and are not in the weights; the
/// caller applies them.
fn anchored_integrals(
    grids: &[Vec<f64>],
    fitted: &Interpolated,
    weights: &[Vec<f64>],
) -> Vec<Complex> {
    let count = grids[0].len();
    let weights = complex(weights);
    (0..count)
        .map(|anchor| {
            let mut site = Vec::with_capacity(grids.len());
            site.push(
                (0..count)
                    .map(|k| Complex::new(u8::from(k == anchor) as f64, 0.0))
                    .collect(),
            );
            site.extend(weights.iter().cloned());
            fitted.tensor.weighted_sum(&site)
        })
        .collect()
}

/// One line of the table with the anchor as a coordinate: the chains of
/// `chains` from the origin to every anchor of `anchors` in one
/// interpolation, the inner vertices on the Gauss-Legendre `nodes` per
/// coordinate. Where an anchor is one of the two marked grid points, the
/// integral of the tensor is set against the nested one.
fn anchored_chain_row(
    chains: &Chains<'_, '_, '_>,
    reader: &Smooth,
    anchors: &[f64],
    nodes: &[f64],
    gauss: &[f64],
    tolerance: f64,
) {
    let coordinates = chains.skeletons[0].ops.len() - 2;
    let mut grids = vec![anchors.to_vec()];
    grids.resize(coordinates + 1, nodes.to_vec());
    let function = |index: &[usize]| -> Complex {
        let u: Vec<f64> = index[1..].iter().map(|&k| nodes[k]).collect();
        chains.read(reader, &chain_sites((0.0, anchors[index[0]]), &u))
    };
    let what = format!(
        "anchored chains order {} sector {} with {} anchors, {} nodes, the reader of the degree {}, the tolerance {tolerance:.0e}",
        chains.order(),
        chains.sector,
        anchors.len(),
        nodes.len(),
        reader.degree()
    );
    let Some(fitted) = interpolate(&grids, &function, PivotSearch::BlockRook, tolerance) else {
        println!("{what}: the chains vanish on the sample");
        return;
    };
    let integrals = anchored_integrals(
        &grids,
        &fitted,
        &cube_weights(nodes, gauss, &[(coordinates, 1.0)]),
    );
    // the integral at the anchor b carries the factor b^n of the Jacobian
    let scaled = |k: usize| integrals[k].scale(anchors[k].powi(coordinates as i32));
    let ntau = chains.state.path.ntau();
    for (k, &b) in anchors.iter().enumerate() {
        if b.fract() == 0.0 && [ntau / 16, ntau / 2].contains(&(b as usize)) {
            let nested = chains.nested(0, b as usize);
            println!(
                "{what}: at the anchor {} the tensor {} against the nested {}, relative {:.1e}",
                b,
                show(scaled(k)),
                show(nested),
                size(scaled(k) - nested) / size(nested)
            );
        }
    }
    println!(
        "{what}: ranks {:?}, {} evaluations, {:?}, error estimate {:.1e}, {:.2} s; pointwise {:.1e}; the integral of the largest anchor {}",
        fitted.ranks,
        fitted.evaluations,
        fitted.termination,
        fitted.error,
        fitted.seconds,
        deviation(&grids, &fitted.tensor, &function, 400),
        show(scaled(anchors.len() - 1))
    );
}

/// One line of the table with the anchor as a coordinate: the loops of
/// `loops` with their vertex creation at the origin and their vertex
/// annihilation at every anchor of `anchors` in one interpolation, the
/// vertices in front of the annihilation on the stretch up to it and the
/// ones behind it on the stretch from it to the end of the axis. Where
/// the anchor is the one of `loops.span`, the integral of the tensor is
/// set against the nested one.
fn anchored_loop_row(
    loops: &Loops<'_, '_, '_>,
    reader: &Smooth,
    anchors: &[f64],
    nodes: &[f64],
    gauss: &[f64],
    tolerance: f64,
) {
    let first = loops.rings[0];
    let (front, behind) = (first.p - 1, first.ops.len() - 1 - first.p);
    let coordinates = front + behind;
    let (_, m, end) = loops.span;
    let mut grids = vec![anchors.to_vec()];
    grids.resize(coordinates + 1, nodes.to_vec());
    let function = |index: &[usize]| -> Complex {
        let u: Vec<f64> = index[1..].iter().map(|&k| nodes[k]).collect();
        loops.read(
            reader,
            &ring_sites(first, (0.0, anchors[index[0]]), end as f64, &u),
        )
    };
    let what = format!(
        "anchored loops order {} pair {} annihilation at {} with {} anchors, {} nodes, the reader of the degree {}, the tolerance {tolerance:.0e}",
        first.order,
        first.vertex,
        first.p,
        anchors.len(),
        nodes.len(),
        reader.degree()
    );
    let Some(fitted) = interpolate(&grids, &function, PivotSearch::BlockRook, tolerance) else {
        println!("{what}: the loops vanish on the sample");
        return;
    };
    let integrals = anchored_integrals(
        &grids,
        &fitted,
        &cube_weights(nodes, gauss, &[(front, 1.0), (behind, 1.0)]),
    );
    // the integral at the anchor b carries the lengths of the two stretches
    let scaled = |k: usize| {
        let b = anchors[k];
        integrals[k].scale(b.powi(front as i32) * (end as f64 - b).powi(behind as i32))
    };
    if let Some(k) = anchors.iter().position(|&b| b == m as f64) {
        let (by_tensor, nested) = (scaled(k), loops.nested());
        println!(
            "{what}: at the anchor {} the tensor {} against the nested {}, relative {:.1e}",
            m,
            show(by_tensor),
            show(nested),
            size(by_tensor - nested) / size(nested)
        );
    }
    println!(
        "{what}: ranks {:?}, {} evaluations, {:?}, error estimate {:.1e}, {:.2} s; pointwise {:.1e}; the integral of the largest anchor {}",
        fitted.ranks,
        fitted.evaluations,
        fitted.termination,
        fitted.error,
        fitted.seconds,
        deviation(&grids, &fitted.tensor, &function, 400),
        show(scaled(anchors.len() - 1))
    );
}

#[test]
#[ignore = "the anchor as a coordinate of Form S: every anchor of the imaginary axis in one interpolation; minutes in release"]
fn the_anchor_as_a_coordinate_of_the_unit_cube() {
    let ntau = 64usize;
    let grid = Grid {
        ntau,
        kt: 1,
        ..Grid::small()
    };
    let case =
        super::fixture::case("steady").unwrap_or_else(|| panic!("no case of the name steady"));
    let frozen = equilibrium(&case, &grid, Solver::Ppsc, 2);
    let (lines, state) = primitive(&frozen);
    let integ = Integrator::new(grid.kt as i64);
    let reader = Smooth::new(state.path, 16);
    let pairs: Vec<Pair> = (0..2)
        .map(|spin| Pair {
            ann: frozen.hs.flavor(0, spin, false),
            cre: frozen.hs.flavor(0, spin, true),
        })
        .collect();
    // The anchors are equidistant on (0, ntau]: the grid points
    // themselves when there are ntau of them.
    for count in [16usize, 64] {
        let anchors: Vec<f64> = (1..=count).map(|k| (k * ntau / count) as f64).collect();
        for order in [2usize, 3] {
            let (nodes, gauss) = gauss_legendre(if order == 2 { 64 } else { 32 });
            let skeletons = self_energy(&frozen.hs, &lines, order);
            for sector in [0usize, 1] {
                let chains = Chains {
                    skeletons: &skeletons,
                    sector,
                    state: &state,
                    integ: &integ,
                };
                anchored_chain_row(&chains, &reader, &anchors, &nodes, &gauss, 1e-6);
            }
            let rings = green(&frozen.hs, &pairs, &lines, order);
            let mut positions: Vec<usize> = rings.iter().map(|ring| ring.p).collect();
            positions.sort();
            positions.dedup();
            for p in &positions {
                let of: Vec<&Ring<'_>> = rings
                    .iter()
                    .filter(|ring| ring.vertex == 0 && ring.p == *p)
                    .collect();
                let loops = Loops {
                    rings: &of,
                    state: &state,
                    integ: &integ,
                    span: (0, ntau / 2, ntau),
                };
                anchored_loop_row(&loops, &reader, &anchors, &nodes, &gauss, 1e-6);
            }
        }
    }
}

/// A site of the forward branch at `time`, in the units of the real
/// grid.
fn forward(time: f64) -> Site {
    Site {
        branch: Branch::Forward,
        time,
    }
}

/// A point of the forward branch.
fn forward_point(index: usize) -> Point {
    Point {
        branch: Branch::Forward,
        index,
    }
}

/// The inner vertices of the stretch `span` of the forward branch for
/// the cube coordinates `u`, through the smooth map of `inner`.
fn forward_inner(span: (f64, f64), u: &[f64]) -> Vec<Site> {
    let mut product = 1.0;
    u.iter()
        .map(|&coordinate| {
            product *= 1.0 - coordinate;
            forward(span.0 + (span.1 - span.0) * (1.0 - product))
        })
        .collect()
}

/// The sites of a chain of the forward branch from `span.0` to `span.1`.
fn forward_sites(span: (f64, f64), u: &[f64]) -> Vec<Site> {
    let mut out = Vec::with_capacity(u.len() + 2);
    out.push(forward(span.0));
    out.extend(forward_inner(span, u));
    out.push(forward(span.1));
    out
}

/// The sites of a chain from the imaginary point `m` to the forward
/// point `n`: the first `split` inner vertices on the imaginary stretch
/// up to the end of the axis, the other ones on the real stretch from
/// the origin.
fn mixing_sites(m: f64, end: f64, n: f64, split: usize, u: &[f64]) -> Vec<Site> {
    let mut out = Vec::with_capacity(u.len() + 2);
    out.push(site(m));
    out.extend(inner((m, end), &u[..split]));
    out.extend(forward_inner((0.0, n), &u[split..]));
    out.push(forward(n));
    out
}

/// The chains of `chains` summed at the grid points `z`, two vertices at
/// one point taking the order of the greater component.
fn grid_chains(chains: &Chains<'_, '_, '_>, z: &[Point]) -> Complex {
    chains
        .skeletons
        .iter()
        .filter(|s| s.out == chains.sector)
        .map(|s| s.value(chains.state, z, Coincident::Later).get(0, 0))
        .fold(Complex::ZERO, |sum, value| sum + value)
}

/// The nested Gregory integral of the chains of the forward branch from
/// the step `lo` to the step `hi`: every inner vertex runs from its
/// predecessor to `hi`, in the units of the real grid.
fn forward_nested(chains: &Chains<'_, '_, '_>, lo: usize, hi: usize) -> Complex {
    let count = chains.skeletons[0].ops.len();
    let mut z = vec![forward_point(lo); count];
    z[count - 1] = forward_point(hi);
    forward_level(chains, &mut z, 1, lo, hi)
}

/// One level of `forward_nested`: the vertex `level` runs from
/// `previous` to `hi`.
fn forward_level(
    chains: &Chains<'_, '_, '_>,
    z: &mut [Point],
    level: usize,
    previous: usize,
    hi: usize,
) -> Complex {
    if level + 1 == z.len() {
        return grid_chains(chains, &*z);
    }
    if previous == hi {
        return Complex::ZERO;
    }
    let mut total = Complex::ZERO;
    for x in previous..=hi {
        z[level] = forward_point(x);
        let value = forward_level(chains, z, level + 1, x, hi);
        total += Complex::new(chains.integ.giw.at(hi - previous, x - previous), 0.0) * value;
    }
    total
}

/// The nested Gregory integral of the chains from the imaginary point
/// `m` to the forward point `n`: `split` inner vertices on the imaginary
/// stretch, each from its predecessor to the end `end` of the axis, the
/// other ones on the real stretch, each from its predecessor to `n`; in
/// the units of the two grids.
fn mixing_nested(
    chains: &Chains<'_, '_, '_>,
    m: usize,
    end: usize,
    n: usize,
    split: usize,
) -> Complex {
    let count = chains.skeletons[0].ops.len();
    let mut z = vec![point(m); count];
    z[count - 1] = forward_point(n);
    imaginary_level(chains, &mut z, 1, m, end, n, split)
}

/// One level of `mixing_nested` on the imaginary stretch; the levels
/// beyond the split are those of the real stretch.
fn imaginary_level(
    chains: &Chains<'_, '_, '_>,
    z: &mut [Point],
    level: usize,
    previous: usize,
    end: usize,
    n: usize,
    split: usize,
) -> Complex {
    if level > split {
        return forward_level(chains, z, level, 0, n);
    }
    if previous == end {
        return Complex::ZERO;
    }
    let mut total = Complex::ZERO;
    for x in previous..=end {
        z[level] = point(x);
        let value = imaginary_level(chains, z, level + 1, x, end, n, split);
        total += Complex::new(chains.integ.giw.at(end - previous, x - previous), 0.0) * value;
    }
    total
}

/// One line of the real-time table: the greater component of the chains
/// from the step `lo` to the step `hi` of the forward branch on the unit
/// cube, against the nested Gregory sum of the grid.
fn greater_row(
    chains: &Chains<'_, '_, '_>,
    reader: &Smooth,
    lo: usize,
    hi: usize,
    sites: usize,
    tolerance: f64,
) {
    let coordinates = chains.skeletons[0].ops.len() - 2;
    let (nodes, gauss) = gauss_legendre(sites);
    let grids = vec![nodes.clone(); coordinates];
    let stretch = (lo as f64, hi as f64);
    let function = |index: &[usize]| -> Complex {
        let u: Vec<f64> = index.iter().map(|&k| nodes[k]).collect();
        chains.read(reader, &forward_sites(stretch, &u))
    };
    let what = format!(
        "greater chains order {} sector {} from the step {lo} to the step {hi}, {sites} nodes, the reader of the degree {}",
        chains.order(),
        chains.sector,
        reader.degree()
    );
    let Some(fitted) = interpolate(&grids, &function, PivotSearch::BlockRook, tolerance) else {
        println!("{what}: the chains vanish on the sample");
        return;
    };
    let weights = cube_weights(&nodes, &gauss, &[(coordinates, (hi - lo) as f64)]);
    let by_tensor = fitted.tensor.weighted_sum(&complex(&weights));
    let enumerated = (sites.pow(coordinates as u32) <= 70_000).then(|| direct(&weights, &function));
    let nested = forward_nested(chains, lo, hi);
    println!(
        "{what}: ranks {:?}, {} evaluations, {:?}, {:.2} s; pointwise {:.1e}; the tensor {} against the nested {}, relative {:.1e}; the enumerated against the nested {}",
        fitted.ranks,
        fitted.evaluations,
        fitted.termination,
        fitted.seconds,
        deviation(&grids, &fitted.tensor, &function, 400),
        show(by_tensor),
        show(nested),
        size(by_tensor - nested) / size(nested),
        enumerated.map_or("none".to_string(), |z| {
            format!("{:.1e}", size(z - nested) / size(nested))
        })
    );
}

/// One line of the real-time table: the left-mixing component of the
/// chains from the imaginary point `m` to the forward point `n`, one
/// interpolation per number of inner vertices on the imaginary stretch,
/// against the nested Gregory sums of the grids.
fn mixing_row(
    chains: &Chains<'_, '_, '_>,
    reader: &Smooth,
    m: usize,
    n: usize,
    sites: usize,
    tolerance: f64,
) {
    let coordinates = chains.skeletons[0].ops.len() - 2;
    let end = chains.state.path.ntau();
    let (nodes, gauss) = gauss_legendre(sites);
    let grids = vec![nodes.clone(); coordinates];
    let (mut tensor, mut nested) = (Complex::ZERO, Complex::ZERO);
    let mut pointwise = 0.0f64;
    for split in 0..=coordinates {
        let function = |index: &[usize]| -> Complex {
            let u: Vec<f64> = index.iter().map(|&k| nodes[k]).collect();
            chains.read(
                reader,
                &mixing_sites(m as f64, end as f64, n as f64, split, &u),
            )
        };
        let Some(fitted) = interpolate(&grids, &function, PivotSearch::BlockRook, tolerance) else {
            println!(
                "the left-mixing chains of order {} sector {} vanish on the sample at the split {split}",
                chains.order(),
                chains.sector
            );
            return;
        };
        let groups = [(split, (end - m) as f64), (coordinates - split, n as f64)];
        tensor += fitted
            .tensor
            .weighted_sum(&complex(&cube_weights(&nodes, &gauss, &groups)));
        nested += mixing_nested(chains, m, end, n, split);
        pointwise = pointwise.max(deviation(&grids, &fitted.tensor, &function, 400));
        println!(
            "left-mixing chains order {} sector {} from the imaginary point {m} to the forward point {n}, {split} inner vertices on the imaginary stretch: ranks {:?}, {} evaluations, {:?}, {:.2} s",
            chains.order(),
            chains.sector,
            fitted.ranks,
            fitted.evaluations,
            fitted.termination,
            fitted.seconds
        );
    }
    println!(
        "left-mixing chains order {} sector {} from the imaginary point {m} to the forward point {n}: pointwise {pointwise:.1e}; the tensor {} against the nested {}, relative {:.1e}",
        chains.order(),
        chains.sector,
        show(tensor),
        show(nested),
        size(tensor - nested) / size(nested)
    );
}

#[test]
#[ignore = "Form S on the greater and the left-mixing component of the real-time self-energy, against the nested Gregory sums of a grid and of the grid of half its step; minutes in release"]
fn the_real_time_components_on_the_unit_cube() {
    let case =
        super::fixture::case("steady").unwrap_or_else(|| panic!("no case of the name steady"));
    // The second grid has half the step of the first one and reaches the
    // same time.
    let small = Grid::small();
    let grids = [
        Grid { kt: 1, ..small },
        Grid {
            nt: 2 * small.nt,
            h: small.h / 2.0,
            kt: 1,
            ..small
        },
        Grid {
            nt: 4 * small.nt,
            h: small.h / 4.0,
            kt: 1,
            ..small
        },
    ];
    for grid in grids {
        let frozen = super::fixture::freeze(&case, &grid, Solver::Ppsc, 2, &[]);
        let (lines, state) = primitive(&frozen);
        let integ = Integrator::new(grid.kt as i64);
        let reader = Smooth::new(state.path, 16);
        let half = grid.nt / 2;
        let skeletons = self_energy(&frozen.hs, &lines, 2);
        for sector in [0usize, 1] {
            let chains = Chains {
                skeletons: &skeletons,
                sector,
                state: &state,
                integ: &integ,
            };
            greater_row(&chains, &reader, half, grid.nt, 64, 1e-6);
            greater_row(&chains, &reader, 0, grid.nt, 64, 1e-6);
            mixing_row(&chains, &reader, grid.ntau / 2, grid.nt, 64, 1e-6);
        }
        // The third order on one sector and on the stretch from the
        // origin: every read of the real branches is a surface, so a row
        // of four coordinates costs minutes.
        let skeletons = self_energy(&frozen.hs, &lines, 3);
        let chains = Chains {
            skeletons: &skeletons,
            sector: 0,
            state: &state,
            integ: &integ,
        };
        greater_row(&chains, &reader, 0, grid.nt, 32, 1e-6);
    }
}

/// The sites of a chain of the forward branch from the step `start` to
/// the step `end` whose inner vertices lie each in its own stretch
/// `spans`, for the cube coordinates `u`.
fn box_sites(start: f64, end: f64, spans: &[(f64, f64)], u: &[f64]) -> Vec<Site> {
    let mut out = Vec::with_capacity(u.len() + 2);
    out.push(forward(start));
    out.extend(
        spans
            .iter()
            .zip(u)
            .map(|(&(lo, hi), &coordinate)| forward(lo + (hi - lo) * coordinate)),
    );
    out.push(forward(end));
    out
}

/// The nested Gregory integral of the chains on the box: every inner
/// vertex runs in its own stretch with the weights of the integrator.
fn box_nested(
    chains: &Chains<'_, '_, '_>,
    start: usize,
    end: usize,
    spans: &[(usize, usize)],
) -> Complex {
    let count = chains.skeletons[0].ops.len();
    let mut z = vec![forward_point(start); count];
    z[count - 1] = forward_point(end);
    box_level(chains, &mut z, 0, spans)
}

/// One level of `box_nested`: the inner vertex `level` runs in
/// `spans[level]`.
fn box_level(
    chains: &Chains<'_, '_, '_>,
    z: &mut [Point],
    level: usize,
    spans: &[(usize, usize)],
) -> Complex {
    if level == spans.len() {
        return grid_chains(chains, &*z);
    }
    let (lo, hi) = spans[level];
    let mut total = Complex::ZERO;
    for x in lo..=hi {
        z[level + 1] = forward_point(x);
        let value = box_level(chains, z, level + 1, spans);
        total += Complex::new(chains.integ.giw.at(hi - lo, x - lo), 0.0) * value;
    }
    total
}

/// One line of the table of the boxes away from the diagonal: the
/// greater component of the chains from the step `start` to the step
/// `end` with every inner vertex in its own stretch `spans`, on the unit
/// cube, against the nested Gregory sum of the grid.
fn box_row(
    chains: &Chains<'_, '_, '_>,
    reader: &Smooth,
    start: usize,
    end: usize,
    spans: &[(usize, usize)],
    sites: usize,
    tolerance: f64,
) {
    let (nodes, gauss) = gauss_legendre(sites);
    let grids = vec![nodes.clone(); spans.len()];
    let lengths: Vec<(usize, f64)> = spans
        .iter()
        .map(|&(lo, hi)| (1, (hi - lo) as f64))
        .collect();
    let stretches: Vec<(f64, f64)> = spans
        .iter()
        .map(|&(lo, hi)| (lo as f64, hi as f64))
        .collect();
    let function = |index: &[usize]| -> Complex {
        let u: Vec<f64> = index.iter().map(|&k| nodes[k]).collect();
        chains.read(reader, &box_sites(start as f64, end as f64, &stretches, &u))
    };
    let Some(fitted) = interpolate(&grids, &function, PivotSearch::BlockRook, tolerance) else {
        println!(
            "the chains of order {} sector {} on the box vanish on the sample",
            chains.order(),
            chains.sector
        );
        return;
    };
    let weights = cube_weights(&nodes, &gauss, &lengths);
    let by_tensor = fitted.tensor.weighted_sum(&complex(&weights));
    let nested = box_nested(chains, start, end, spans);
    println!(
        "the box {:?} in steps, chains order {} sector {}: ranks {:?}, {} evaluations of {}, {:?}, {:.2} s; pointwise {:.1e}; the tensor {} against the nested {}, relative {:.1e}",
        spans,
        chains.order(),
        chains.sector,
        fitted.ranks,
        fitted.evaluations,
        sites.pow(spans.len() as u32),
        fitted.termination,
        fitted.seconds,
        deviation(&grids, &fitted.tensor, &function, 400),
        show(by_tensor),
        show(nested),
        size(by_tensor - nested) / size(nested)
    );
}

#[test]
#[ignore = "Form S on the boxes of the real-time self-energy away from the diagonal of every pair of vertices, against the nested Gregory sums of two grids; minutes in release"]
fn the_boxes_away_from_the_diagonal() {
    let case =
        super::fixture::case("steady").unwrap_or_else(|| panic!("no case of the name steady"));
    // The second grid has half the step of the first one; the boxes are
    // the same in physical time on both.
    let small = Grid::small();
    let grids = [
        Grid {
            nt: 2 * small.nt,
            h: small.h / 2.0,
            kt: 1,
            ..small
        },
        Grid {
            nt: 4 * small.nt,
            h: small.h / 4.0,
            kt: 1,
            ..small
        },
    ];
    for grid in grids {
        let frozen = super::fixture::freeze(&case, &grid, Solver::Ppsc, 2, &[]);
        let (lines, state) = primitive(&frozen);
        let integ = Integrator::new(grid.kt as i64);
        let reader = Smooth::new(state.path, 16);
        for order in [2usize, 3] {
            let skeletons = self_energy(&frozen.hs, &lines, order);
            // In physical time: away from the ends of the chain and from
            // each other by more than the start-up band of the solver.
            let physical: &[[f64; 2]] = if order == 2 {
                &[[0.10, 0.35], [0.45, 0.70]]
            } else {
                &[[0.08, 0.18], [0.26, 0.36], [0.44, 0.54], [0.62, 0.72]]
            };
            let spans: Vec<(usize, usize)> = physical
                .iter()
                .map(|&[lo, hi]| ((lo / grid.h + 0.5) as usize, (hi / grid.h + 0.5) as usize))
                .collect();
            for sector in [0usize, 1] {
                let chains = Chains {
                    skeletons: &skeletons,
                    sector,
                    state: &state,
                    integ: &integ,
                };
                box_row(&chains, &reader, 0, grid.nt, &spans, 32, 1e-6);
            }
        }
    }
}
