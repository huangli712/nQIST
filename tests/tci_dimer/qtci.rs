// Project : nQIST
// File    : tests/tci_dimer/qtci.rs
// Purpose : the applicability of the quantics (bit-split) view of the TCI
//           on the weighted tensor of the rule of the grid: the chains of
//           the second and of the third order on the imaginary axis with
//           their anchor as a coordinate, interpolated on the physical
//           indices and on the binary modes, against the direct sums of
//           the same tensor.

use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::time::Instant;

use super::fixture::{Grid, equilibrium};
use kadanoffbaym::complex::Complex;
use nqist::solver::Solver;
use nqist::tci::contour::{Branch, Point};
use nqist::tci::integrand::{Nested, Skeleton, self_energy};
use nqist::tci::sigma::Sigma;
use nqist::tci::weights::Weights;
use nqist::tci::{Fit, PivotSearch, QuanticsGrid, TciOptions, TensorTrain, Termination, Unfolding};

/// The seconds since the experiment began, for the log lines.
fn elapsed() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// The modulus of a complex number.
fn size(z: Complex) -> f64 {
    z.re.hypot(z.im)
}

/// A point of the imaginary axis.
fn point(index: usize) -> Point {
    Point {
        branch: Branch::Imaginary,
        index,
    }
}

/// The nested summand of the rule of the grid for chains from `I(0)` to
/// `I(b)` with the inner points `x` on the imaginary axis: the value of
/// the chains at those points times the weight of every inner point, the
/// first one on the stretch from `0` to `b` and every next one on the
/// stretch from the point before it to `b`, as the nested sums of the
/// rule of the grid take them. Zero off the ordered simplex and where a
/// stretch has no length. The chains are of a sector of dimension 1. The
/// point of the contour at the offset `k` of the stretch is `site(k)`.
fn summand_on(
    nested: &mut Nested<'_, '_>,
    weights: &Weights,
    b: usize,
    x: &[usize],
    site: &dyn Fn(usize) -> Point,
) -> Complex {
    let mut previous = 0usize;
    let mut factor = 1.0f64;
    for &inner in x {
        if inner < previous || inner > b || previous == b {
            return Complex::ZERO;
        }
        factor *= weights.at(b - previous, inner - previous);
        previous = inner;
    }
    let mut z = Vec::with_capacity(x.len() + 2);
    z.push(site(0));
    z.extend(x.iter().map(|&inner| site(inner)));
    z.push(site(b));
    for level in 0..=x.len() {
        nested.enter(level, &z);
    }
    let mut data = [Complex::ZERO];
    nested.point(&z, &mut data);
    data[0] * Complex::new(factor, 0.0)
}

/// What the direct enumeration of a simplex adds up.
struct Tally {
    sum: Complex,
    visited: usize,
    largest: f64,
}

/// The sums of the summand over the ordered simplex of every anchor of
/// `listed`, by the direct enumeration of the simplex: a sum an anchor,
/// the points visited and the largest modulus of the summand met.
fn direct(
    nested: &mut Nested<'_, '_>,
    weights: &Weights,
    listed: &[usize],
    inner: usize,
    site: &dyn Fn(usize) -> Point,
) -> (Vec<Complex>, usize, f64) {
    fn walk(
        nested: &mut Nested<'_, '_>,
        weights: &Weights,
        b: usize,
        x: &mut [usize],
        level: usize,
        tally: &mut Tally,
        site: &dyn Fn(usize) -> Point,
    ) {
        let from = if level == 0 { 0 } else { x[level - 1] };
        for value in from..=b {
            x[level] = value;
            if level + 1 == x.len() {
                let term = summand_on(nested, weights, b, x, site);
                tally.sum += term;
                tally.visited += 1;
                tally.largest = tally.largest.max(size(term));
            } else {
                walk(nested, weights, b, x, level + 1, tally, site);
            }
        }
    }
    let mut sums = Vec::with_capacity(listed.len());
    let mut all = Tally {
        sum: Complex::ZERO,
        visited: 0,
        largest: 0.0,
    };
    let mut x = vec![0usize; inner];
    for &b in listed {
        let mut tally = Tally {
            sum: Complex::ZERO,
            visited: 0,
            largest: 0.0,
        };
        walk(nested, weights, b, &mut x, 0, &mut tally, site);
        all.visited += tally.visited;
        all.largest = all.largest.max(tally.largest);
        sums.push(tally.sum);
    }
    (sums, all.visited, all.largest)
}

/// The seed of the table.
const SEED: u64 = 0x5EED_000B;

/// One interpolation of `f` on the index space `dims` from the index
/// `initial` and the seed `seed`: how it ended, the calls of the
/// function, the seconds of the fit and the train.
fn interpolate_from(
    f: &dyn Fn(&[usize]) -> Complex,
    dims: &[usize],
    initial: &[usize],
    tolerance: f64,
    max_rank: usize,
    search: PivotSearch,
    seed: u64,
) -> (Termination, usize, f64, TensorTrain<Complex>) {
    let options = TciOptions {
        tolerance,
        max_rank,
        search,
        seed,
        ..Default::default()
    };
    let clock = Instant::now();
    let mut fit = Fit::new(f, dims).unwrap();
    let (termination, stats) = fit.run(initial, &options).unwrap();
    let train = fit.to_tensor_train().unwrap();
    (
        termination,
        stats.evaluations,
        clock.elapsed().as_secs_f64(),
        train,
    )
}

/// For every anchor `b` in `0..extent`, the sum of the train over the
/// `inner` points: the weights select the anchor on its sites and leave
/// the other sites at one. Without a view the anchor is the first site;
/// with one it is the first variable, whose `bits` bits the unfolding
/// spreads over the modes.
fn anchors(
    train: &TensorTrain<Complex>,
    split: Option<(&QuanticsGrid, usize, Unfolding)>,
    extent: usize,
    inner: usize,
) -> Vec<Complex> {
    let variables = inner + 1;
    let mut out = Vec::with_capacity(extent);
    for b in 0..extent {
        let weights: Vec<Vec<Complex>> = match split {
            None => {
                let mut weights = vec![vec![Complex::ONE; extent]; variables];
                weights[0] = vec![Complex::ZERO; extent];
                weights[0][b] = Complex::ONE;
                weights
            }
            Some((grid, bits, unfolding)) => grid
                .mode_dims()
                .into_iter()
                .enumerate()
                .map(|(mode, dim)| {
                    // The bit of the anchor the mode `mode` carries.
                    let bit = match unfolding {
                        // The bits of the anchor stand first, a mode each.
                        Unfolding::Grouped => (mode < bits).then_some(mode),
                        // Every mode carries a bit of every variable.
                        Unfolding::Fused => Some(mode),
                        Unfolding::Interleaved => {
                            (mode % variables == 0).then_some(mode / variables)
                        }
                    };
                    match (bit, unfolding) {
                        (Some(r), Unfolding::Fused) => (0..dim)
                            .map(|value| {
                                if value & 1 == (b >> (bits - 1 - r)) & 1 {
                                    Complex::ONE
                                } else {
                                    Complex::ZERO
                                }
                            })
                            .collect(),
                        (Some(r), _) => {
                            if (b >> (bits - 1 - r)) & 1 == 0 {
                                vec![Complex::ONE, Complex::ZERO]
                            } else {
                                vec![Complex::ZERO, Complex::ONE]
                            }
                        }
                        (None, _) => vec![Complex::ONE; dim],
                    }
                })
                .collect(),
        };
        out.push(train.weighted_sum(&weights));
    }
    out
}

/// The sum of the train over the inner points at the anchor `b`, entry
/// by entry: what the sums of `anchors` rest on.
fn entries(
    train: &TensorTrain<Complex>,
    split: Option<(&QuanticsGrid, usize, Unfolding)>,
    extent: usize,
    inner: usize,
    b: usize,
) -> Complex {
    let mut index = vec![0usize; inner + 1];
    index[0] = b;
    let mut sum = Complex::ZERO;
    for _ in 0..extent.pow(inner as u32) {
        let encoded;
        let at: &[usize] = match split {
            None => &index,
            Some((grid, _, _)) => {
                encoded = grid.encode(&index);
                &encoded
            }
        };
        sum += train.evaluate(at);
        for position in &mut index[1..] {
            *position += 1;
            if *position < extent {
                break;
            }
            *position = 0;
        }
    }
    sum
}

/// How far the sums of a method are from the direct ones: the largest
/// modulus of a difference, and the same relative to the largest direct
/// sum.
fn apart(mine: &[Complex], direct: &[Complex], top: f64) -> (f64, f64) {
    let worst = mine
        .iter()
        .zip(direct)
        .map(|(a, b)| size(*a - *b))
        .fold(0.0f64, f64::max);
    (worst, worst / top)
}

/// The direct sum at the anchor `b`, with the measure and the factor of
/// the stored component, against the cubes of the library, which the
/// engine of the XCA validated: the chains of the order `order` without
/// the orders below it, and a power of the step for every inner point,
/// two an order.
fn against<'a, 'p, 'l>(
    sigma: &Sigma<'a, 'p, 'l>,
    on_the_grid: Complex,
    b: usize,
    order: usize,
    extent: usize,
) {
    let cubes = |order: usize| {
        sigma
            .matsubara(0, NonZeroUsize::new(order).unwrap(), b)
            .unwrap()
            .get(0, 0)
    };
    let in_cubes = cubes(order) - cubes(order - 1);
    let on_the_grid = on_the_grid
        * Complex::new(sigma.steps.0.powi(2 * order as i32 - 2), 0.0)
        * Complex::new(0.0, -1.0);
    let relative = size(on_the_grid - in_cubes) / size(in_cubes);
    println!(
        "[{:.1} s] ntau = {extent}: the chains of the order {order} at the anchor {b}: the direct grid sums {on_the_grid:?} against the cubes {in_cubes:?}, relative {relative:.3e}",
        elapsed()
    );
}

/// A row of the table: one interpolation of the weighted tensor and the
/// settings it runs with.
struct Row<'a> {
    /// The function on the indices of the interpolation.
    f: &'a dyn Fn(&[usize]) -> Complex,
    /// Its name in the table.
    name: String,
    /// The bit-split view behind `f`, with the bits a variable: `None`
    /// on the physical indices.
    split: Option<(&'a QuanticsGrid, usize, Unfolding)>,
    /// The dimensions of the sites and the index to start from.
    dims: Vec<usize>,
    initial: Vec<usize>,
    tolerance: f64,
    max_rank: usize,
    search: PivotSearch,
}

impl Row<'_> {
    /// The interpolation of the row from the seed `seed`.
    fn fit(&self, seed: u64) -> (Termination, usize, f64, TensorTrain<Complex>) {
        interpolate_from(
            self.f,
            &self.dims,
            &self.initial,
            self.tolerance,
            self.max_rank,
            self.search,
            seed,
        )
    }

    /// The row over the seeds `seeds`: a fit fails when it runs out of
    /// rank or stays above the relative 1e-4.
    fn over_seeds(
        &self,
        extent: usize,
        inner: usize,
        listed: &[usize],
        sums: &[Complex],
        top: f64,
        seeds: &[u64],
    ) {
        let mut failures = 0usize;
        for &seed in seeds {
            let (termination, calls, seconds, train) = self.fit(seed);
            let all = anchors(&train, self.split, extent, inner);
            let mine: Vec<Complex> = listed.iter().map(|&b| all[b]).collect();
            let (worst, relative) = apart(&mine, sums, top);
            let failed = matches!(termination, Termination::RankLimit) || relative > 1e-4;
            failures += usize::from(failed);
            println!(
                "[{:.1} s] ntau = {extent}, {}: seed {seed}: {termination:?}, rank {}, {calls} calls, {seconds:.2} s: error {worst:.3e}, relative {relative:.3e}, {}",
                elapsed(),
                self.name,
                train.max_rank(),
                if failed { "FAILED" } else { "reached" }
            );
        }
        println!(
            "[{:.1} s] ntau = {extent}, {}: {} of {} fits failed",
            elapsed(),
            self.name,
            failures,
            seeds.len()
        );
    }

    /// Interpolates and sums over all the sites, against a direct sum:
    /// a row without an anchor as a coordinate.
    fn whole(&self, direct: Complex) {
        let (termination, calls, seconds, train) = self.fit(SEED);
        let ones: Vec<Vec<Complex>> = train
            .dims()
            .iter()
            .map(|&d| vec![Complex::ONE; d])
            .collect();
        let mine = train.weighted_sum(&ones);
        let relative = size(mine - direct) / size(direct);
        println!(
            "[{:.1} s] {}: {termination:?}, rank {}, {calls} calls, {seconds:.3} s, {} numbers: relative {relative:.3e}",
            elapsed(),
            self.name,
            train.max_rank(),
            train.storage()
        );
    }

    /// Interpolates and measures the sums of every anchor of `listed`
    /// against the direct ones; with `check`, the sums of `anchors` are
    /// held against sums of the entries of the train.
    fn run(
        &self,
        extent: usize,
        inner: usize,
        listed: &[usize],
        sums: &[Complex],
        top: f64,
        check: bool,
    ) {
        let (termination, calls, seconds, train) = self.fit(SEED);
        let clock = Instant::now();
        let all = anchors(&train, self.split, extent, inner);
        let extraction = clock.elapsed().as_secs_f64();
        // A sum of the entries costs a train evaluation a point: three
        // anchors for two inner points, one for more.
        let probes: &[usize] = if inner <= 2 {
            &[0, extent / 2, extent - 1]
        } else {
            &[extent / 2]
        };
        let by_entries = if check {
            probes
                .iter()
                .map(|&b| {
                    let brute = entries(&train, self.split, extent, inner, b);
                    size(all[b] - brute) / (1.0 + size(brute))
                })
                .fold(0.0f64, f64::max)
        } else {
            f64::NAN
        };
        let mine: Vec<Complex> = listed.iter().map(|&b| all[b]).collect();
        let (worst, relative) = apart(&mine, sums, top);
        println!(
            "[{:.1} s] ntau = {extent}, {}: {termination:?}, rank {}, {calls} calls, {seconds:.2} s, {} numbers, the sums in {extraction:.3} s: error {worst:.3e}, relative {relative:.3e}{}",
            elapsed(),
            self.name,
            train.max_rank(),
            train.storage(),
            if check {
                format!(", the sums by the entries apart by {by_entries:.1e}")
            } else {
                String::new()
            }
        );
        if check {
            assert!(
                by_entries < 1e-9,
                "{}: the sums by the entries apart by {by_entries:e}",
                self.name
            );
        }
    }
}

/// The rows of the grid `ntau` for the chains of the second order: the
/// direct sums, the plain TCI (up to 256, once: its end does not depend
/// on the tolerance) and the TCI on the binary modes in the three
/// unfoldings, with both searches where the unfoldings failed.
fn second_order(ntau: usize) {
    let case = super::named("steady");
    let small = Grid::small();
    let grid = Grid {
        nt: 16,
        ntau,
        h: small.h,
        kt: small.kt,
    };
    let clock = Instant::now();
    let frozen = equilibrium(&case, &grid, Solver::Ppsc, 2);
    println!(
        "[{:.1} s] ntau = {ntau}: the native solver of the second order in equilibrium in {:.0} ms",
        elapsed(),
        clock.elapsed().as_secs_f64() * 1.0e3
    );
    let (lines, state) = super::primitive(&frozen);
    let sigma = super::sigma_of(&lines, &state, &grid, grid.nt + 1);
    let chains = self_energy(state.hs, &lines, 2);
    let held: Vec<&Skeleton> = chains.iter().filter(|skeleton| skeleton.out == 0).collect();
    let nested = RefCell::new(Nested::new(&state, &held));
    let weights = &sigma.weights;
    let imaginary = |k: usize| point(k);
    let tensor = |index: &[usize]| -> Complex {
        summand_on(
            &mut nested.borrow_mut(),
            weights,
            index[0],
            &index[1..],
            &imaginary,
        )
    };
    let listed: Vec<usize> = (0..ntau).collect();
    let clock = Instant::now();
    let (sums, visited, largest) =
        direct(&mut nested.borrow_mut(), weights, &listed, 2, &imaginary);
    let top = sums.iter().map(|z| size(*z)).fold(0.0f64, f64::max);
    println!(
        "[{:.1} s] ntau = {ntau}: the direct sums over {visited} points in {:.2} s; the largest anchor sum {top:.3e}, the largest summand {largest:.3e}",
        elapsed(),
        clock.elapsed().as_secs_f64()
    );
    against(&sigma, sums[ntau / 2], ntau / 2, 2, ntau);
    // The sums by the entries are checked on the smallest grid alone.
    let check = ntau <= 64;
    if ntau <= 256 {
        Row {
            f: &tensor,
            name: "plain BlockRook, tolerance 1e-6".to_string(),
            split: None,
            dims: vec![ntau; 3],
            initial: vec![ntau / 2, ntau / 4, ntau / 4],
            tolerance: 1e-6 * largest,
            max_rank: 64,
            search: PivotSearch::BlockRook,
        }
        .run(ntau, 2, &listed, &sums, top, check);
    }
    let bits = ntau.ilog2() as usize;
    for unfolding in [Unfolding::Grouped, Unfolding::Interleaved, Unfolding::Fused] {
        // Beyond 128 the two unfoldings that failed are left out. The
        // full search reads a slice in full: it is affordable on the
        // binary modes, not on the fused ones of 2^nvars values.
        if unfolding != Unfolding::Fused && ntau > 128 {
            continue;
        }
        let view = QuanticsGrid::new(&[ntau; 3], &[bits; 3], unfolding).unwrap();
        let modes = view.mode_dims();
        let split = |modes: &[usize]| -> Complex {
            view.decode(modes)
                .map_or(Complex::ZERO, |physical| tensor(&physical))
        };
        for (at, eps) in [1e-6f64, 1e-8, 1e-10].into_iter().enumerate() {
            if unfolding != Unfolding::Fused && at != 0 {
                continue;
            }
            for search in [PivotSearch::BlockRook, PivotSearch::Full] {
                if unfolding == Unfolding::Fused && search == PivotSearch::Full {
                    continue;
                }
                Row {
                    f: &split,
                    name: format!(
                        "quantics {unfolding:?} {search:?} on {} sites, tolerance {eps:.0e}",
                        modes.len()
                    ),
                    split: Some((&view, bits, unfolding)),
                    dims: modes.clone(),
                    initial: view.encode(&[ntau / 2, ntau / 4, ntau / 4]),
                    tolerance: eps * largest,
                    max_rank: 128,
                    search,
                }
                .run(ntau, 2, &listed, &sums, top, check);
            }
        }
    }
    // The fused modes over seeds: a failure is not seen from one fit,
    // the table has one in twelve.
    if matches!(ntau, 64 | 256) {
        let view = QuanticsGrid::new(&[ntau; 3], &[bits; 3], Unfolding::Fused).unwrap();
        let modes = view.mode_dims();
        let split = |modes: &[usize]| -> Complex {
            view.decode(modes)
                .map_or(Complex::ZERO, |physical| tensor(&physical))
        };
        for eps in [1e-6f64, 1e-10] {
            Row {
                f: &split,
                name: format!(
                    "quantics Fused BlockRook on {} sites, tolerance {eps:.0e}, over seeds",
                    modes.len()
                ),
                split: Some((&view, bits, Unfolding::Fused)),
                dims: modes.clone(),
                initial: view.encode(&[ntau / 2, ntau / 4, ntau / 4]),
                tolerance: eps * largest,
                max_rank: 128,
                search: PivotSearch::BlockRook,
            }
            .over_seeds(ntau, 2, &listed, &sums, top, &[11, 22, 33, 44, 55]);
        }
    }
}

/// The rows of the grid `ntau` for the chains of the third order at the
/// anchors `listed`: the direct sums, the plain TCI on 64 alone, and the
/// TCI on the binary modes interleaved (up to 128) and fused.
fn third_order(ntau: usize, listed: &[usize]) {
    let case = super::named("steady");
    let small = Grid::small();
    let grid = Grid {
        nt: 16,
        ntau,
        h: small.h,
        kt: small.kt,
    };
    let clock = Instant::now();
    let frozen = equilibrium(&case, &grid, Solver::Ppsc, 2);
    println!(
        "[{:.1} s] ntau = {ntau}: the native solver of the second order in equilibrium in {:.0} ms",
        elapsed(),
        clock.elapsed().as_secs_f64() * 1.0e3
    );
    let (lines, state) = super::primitive(&frozen);
    let sigma = super::sigma_of(&lines, &state, &grid, grid.nt + 1);
    let chains = self_energy(state.hs, &lines, 3);
    let held: Vec<&Skeleton> = chains.iter().filter(|skeleton| skeleton.out == 0).collect();
    println!(
        "[{:.1} s] ntau = {ntau}: {} chains of the third order in the sector 0",
        elapsed(),
        held.len()
    );
    let nested = RefCell::new(Nested::new(&state, &held));
    let weights = &sigma.weights;
    let imaginary = |k: usize| point(k);
    let tensor = |index: &[usize]| -> Complex {
        summand_on(
            &mut nested.borrow_mut(),
            weights,
            index[0],
            &index[1..],
            &imaginary,
        )
    };
    let clock = Instant::now();
    let (sums, visited, largest) = direct(&mut nested.borrow_mut(), weights, listed, 4, &imaginary);
    let top = sums.iter().map(|z| size(*z)).fold(0.0f64, f64::max);
    println!(
        "[{:.1} s] ntau = {ntau}: the direct sums of {} anchors over {visited} points in {:.2} s; the largest anchor sum {top:.3e}, the largest summand {largest:.3e}",
        elapsed(),
        listed.len(),
        clock.elapsed().as_secs_f64()
    );
    if let Some(at) = listed.iter().position(|&b| b == ntau / 2) {
        against(&sigma, sums[at], ntau / 2, 3, ntau);
    }
    // The sums by the entries are checked on the smallest grid alone.
    let check = ntau <= 16;
    let initial = [ntau / 2, ntau / 16, ntau / 8, 3 * ntau / 16, ntau / 4];
    if ntau == 64 {
        Row {
            f: &tensor,
            name: "plain BlockRook, tolerance 1e-6".to_string(),
            split: None,
            dims: vec![ntau; 5],
            initial: initial.to_vec(),
            tolerance: 1e-6 * largest,
            max_rank: 64,
            search: PivotSearch::BlockRook,
        }
        .run(ntau, 4, listed, &sums, top, false);
    }
    let bits = ntau.ilog2() as usize;
    for unfolding in [Unfolding::Interleaved, Unfolding::Fused] {
        if unfolding == Unfolding::Interleaved && ntau > 128 {
            continue;
        }
        let view = QuanticsGrid::new(&[ntau; 5], &[bits; 5], unfolding).unwrap();
        let modes = view.mode_dims();
        let split = |modes: &[usize]| -> Complex {
            view.decode(modes)
                .map_or(Complex::ZERO, |physical| tensor(&physical))
        };
        for (at, eps) in [1e-6f64, 1e-8].into_iter().enumerate() {
            let tighter = at != 0;
            if tighter && (unfolding == Unfolding::Interleaved || ntau > 128) {
                continue;
            }
            for search in [PivotSearch::BlockRook, PivotSearch::Full] {
                if (unfolding == Unfolding::Fused || ntau > 64) && search == PivotSearch::Full {
                    continue;
                }
                Row {
                    f: &split,
                    name: format!(
                        "quantics {unfolding:?} {search:?} on {} sites, tolerance {eps:.0e}",
                        modes.len()
                    ),
                    split: Some((&view, bits, unfolding)),
                    dims: modes.clone(),
                    initial: view.encode(&initial),
                    tolerance: eps * largest,
                    max_rank: 100,
                    search,
                }
                .run(ntau, 4, listed, &sums, top, check);
            }
        }
    }
    // The rank the fused modes take at the third order: the limit at 256
    // on the grids 64 and 128.
    if ntau <= 128 {
        let view = QuanticsGrid::new(&[ntau; 5], &[bits; 5], Unfolding::Fused).unwrap();
        let modes = view.mode_dims();
        let split = |modes: &[usize]| -> Complex {
            view.decode(modes)
                .map_or(Complex::ZERO, |physical| tensor(&physical))
        };
        Row {
            f: &split,
            name: format!(
                "quantics Fused BlockRook on {} sites, tolerance 1e-6, the rank limit 256",
                modes.len()
            ),
            split: Some((&view, bits, Unfolding::Fused)),
            dims: modes.clone(),
            initial: view.encode(&initial),
            tolerance: 1e-6 * largest,
            max_rank: 256,
            search: PivotSearch::BlockRook,
        }
        .run(ntau, 4, listed, &sums, top, false);
    }
}

/// The applicability table of the bit-split view on the chains of the
/// second order, not a test of a criterion: on the frozen equilibrium
/// state of the native solver of the second order, the chains of the
/// second order that end in the sector 0 (of dimension 1) with their
/// anchor as a coordinate, on four grids and at three tolerances, by the
/// plain TCI on the physical indices and by the TCI on the binary modes
/// in the three unfoldings, against the direct sums of the same weighted
/// tensor. The direct sums are checked against the cubes of the library,
/// which the engine of the XCA validated, once on every grid, and the
/// sums of the modes against sums of the entries on the smallest grid.
#[test]
#[ignore = "the applicability table of the bit-split view: minutes"]
fn the_bit_split_view_on_the_matsubara_chains_of_the_second_order() {
    for ntau in [64usize, 128, 256, 512] {
        second_order(ntau);
    }
}

/// The applicability table of the bit-split view on the chains of the
/// third order: the chains that end in the sector 0 with four inner
/// points and their anchor as a coordinate, on the grid 16 (where the
/// sums of the modes are checked against sums of the entries), on 64 and
/// 128 for every anchor, on 256 and 512 for four anchors, by the plain
/// TCI, the interleaved and the fused modes, against the direct sums.
#[test]
#[ignore = "the applicability table of the bit-split view on the third order: tens of minutes"]
fn the_bit_split_view_on_the_matsubara_chains_of_the_third_order() {
    third_order(16, &(0..16).collect::<Vec<_>>());
    third_order(64, &(0..64).collect::<Vec<_>>());
    third_order(128, &(0..128).collect::<Vec<_>>());
    third_order(256, &[32, 64, 96, 128]);
    third_order(512, &[64, 128, 192, 256]);
}

/// The rows of the last real-time step of the chains of the second order
/// in the greater component, in the sector 0: the weighted tensor of one
/// row between `F(j)` and `F(n)`, its direct sum against the library, and
/// the plain TCI and the modes on the tensor of that one anchor, against
/// the time the direct sum takes. No anchor is a coordinate here.
fn real_time(nt: usize) {
    let case = super::named("steady");
    let small = Grid::small();
    let grid = Grid {
        nt,
        ntau: small.ntau,
        h: small.h,
        kt: small.kt,
    };
    let clock = Instant::now();
    let frozen = super::freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
    println!(
        "[{:.1} s] nt = {nt}: the native solver of the second order with its real-time steps in {:.0} ms",
        elapsed(),
        clock.elapsed().as_secs_f64() * 1.0e3
    );
    let (lines, state) = super::primitive(&frozen);
    let sigma = super::sigma_of(&lines, &state, &grid, grid.nt + 1);
    let chains = self_energy(state.hs, &lines, 2);
    let held: Vec<&Skeleton> = chains.iter().filter(|skeleton| skeleton.out == 0).collect();
    let nested = RefCell::new(Nested::new(&state, &held));
    let weights = &sigma.weights;
    for j in [0usize, nt / 2] {
        let b = nt - j;
        let site = |k: usize| Point {
            branch: Branch::Forward,
            index: j + k,
        };
        let tensor =
            |x: &[usize]| -> Complex { summand_on(&mut nested.borrow_mut(), weights, b, x, &site) };
        let clock = Instant::now();
        let (sums, visited, largest) = direct(&mut nested.borrow_mut(), weights, &[b], 2, &site);
        let seconds = clock.elapsed().as_secs_f64();
        // The stored second order of the greater component is the chain
        // integral with a minus.
        let component = |order: usize| {
            sigma
                .greater(0, NonZeroUsize::new(order).unwrap(), nt, j)
                .unwrap()
                .get(0, 0)
        };
        let in_library = -(component(2) - component(1));
        let on_the_grid = sums[0] * Complex::new(sigma.steps.1 * sigma.steps.1, 0.0);
        let relative = size(on_the_grid - in_library) / size(in_library);
        println!(
            "[{:.1} s] nt = {nt}, the row ({nt}, {j}): the direct sum over {visited} points in {:.1} us; the grid {on_the_grid:?} against the library {in_library:?}, relative {relative:.3e}; the largest summand {largest:.3e}",
            elapsed(),
            seconds * 1.0e6
        );
        Row {
            f: &tensor,
            name: format!("nt = {nt}, the row ({nt}, {j}): plain BlockRook, tolerance 1e-6"),
            split: None,
            dims: vec![b + 1; 2],
            initial: vec![b / 4, b / 2],
            tolerance: 1e-6 * largest,
            max_rank: 64,
            search: PivotSearch::BlockRook,
        }
        .whole(sums[0]);
        // The modes need a power of two: the stretch is padded with
        // points where the summand vanishes.
        let extent = (b + 1).next_power_of_two();
        let bits = extent.ilog2() as usize;
        for unfolding in [Unfolding::Interleaved, Unfolding::Fused] {
            let view = QuanticsGrid::new(&[extent; 2], &[bits; 2], unfolding).unwrap();
            let modes = view.mode_dims();
            let split = |modes: &[usize]| -> Complex {
                view.decode(modes)
                    .map_or(Complex::ZERO, |physical| tensor(&physical))
            };
            Row {
                f: &split,
                name: format!(
                    "nt = {nt}, the row ({nt}, {j}): quantics {unfolding:?} BlockRook, tolerance 1e-6"
                ),
                split: Some((&view, bits, unfolding)),
                dims: modes.clone(),
                initial: view.encode(&[b / 4, b / 2]),
                tolerance: 1e-6 * largest,
                max_rank: 128,
                search: PivotSearch::BlockRook,
            }
            .whole(sums[0]);
        }
    }
}

/// The table of the bit-split view on the real-time rows of the greater
/// component at the last step, on the grids 16 and 32: the direct sum of
/// the weighted tensor against the component the library stores, and the
/// plain TCI and the modes on the tensor of the one anchor.
#[test]
#[ignore = "the table of the bit-split view on the real-time rows: a minute"]
fn the_bit_split_view_on_the_real_time_rows_of_the_chains() {
    for nt in [16usize, 32] {
        real_time(nt);
    }
}
