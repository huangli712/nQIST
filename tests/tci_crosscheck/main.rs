// Project : nQIST
// File    : tests/tci_crosscheck/main.rs
// Purpose : cross-check of the self-written tensor cross interpolation
//           (`nqist::tci`) against tensor4all-rs, a dev-dependency used
//           here only: the same functions, grids and tolerances go through
//           both libraries and the ranks, evaluation counts and held-out
//           errors stand side by side.
//
//! Both libraries run with an absolute tolerance and the same rank limit,
//! from the index at the origin, with the full pivot search and, for the
//! real functions, with the rook pivot search. The functions of
//! tensor4all-rs are counted where they are called, so that its own
//! global pivot search is part of its count.
//! The bit-split (quantics) view is compared as well: the same functions
//! on their binary modes, in the three unfoldings both libraries offer.

use kadanoffbaym::complex::Complex;
use nqist::tci::{Fit, PivotSearch, QuanticsGrid, Rng, TciOptions, Termination, Unfolding, Value};
use num_complex::Complex64;
use std::cell::Cell;
use tensor4all_quanticstci::{
    QtciOptions, QuanticsTensorCI2, UnfoldingScheme, pointwise_index_batch,
    quanticscrossinterpolate_discrete_batch,
};
use tensor4all_simplett::prelude::*;
use tensor4all_tensorci::prelude::*;

/// The rank limit both libraries run under.
const MAX_RANK: usize = 64;

/// The real and the imaginary part of a value at one index.
type Parts = Box<dyn Fn(&[usize]) -> (f64, f64)>;

/// A real function: its name, its grid, its tolerance and the function.
type Function = (&'static str, Vec<usize>, f64, fn(&[usize]) -> f64);

/// The settings both libraries run with.
#[derive(Debug)]
struct Case {
    dims: Vec<usize>,
    tolerance: f64,
    search: PivotSearch,
    seed: u64,
}

/// What became of one interpolation.
#[derive(Debug, Clone, Copy)]
struct Comparison {
    /// The largest bond dimension.
    max_rank: usize,
    /// The calls of the function during the interpolation.
    evaluations: usize,
    /// The largest deviation from the function on the held-out sample.
    held_out: f64,
}

/// The interpolation of tensor4all-rs as the comparison sees it.
struct Reference {
    termination: TCI2Termination,
    max_rank: usize,
    evaluations: usize,
    value: Parts,
}

/// Both interpolations of one function, measured on one sample.
#[derive(Debug, Clone, Copy)]
struct Outcome {
    mine: Comparison,
    theirs: Comparison,
    /// The largest distance between the two interpolations on the sample.
    gap: f64,
}

/// The numbers the two libraries are compared in.
trait Number: Copy {
    fn parts(self) -> (f64, f64);
}

impl Number for f64 {
    fn parts(self) -> (f64, f64) {
        (self, 0.0)
    }
}

impl Number for Complex64 {
    fn parts(self) -> (f64, f64) {
        (self.re, self.im)
    }
}

impl Number for Complex {
    fn parts(self) -> (f64, f64) {
        (self.re, self.im)
    }
}

/// `count` indices drawn uniformly from the grid, none used in a fit.
fn sample(dims: &[usize], count: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|_| dims.iter().map(|&d| rng.below(d)).collect())
        .collect()
}

/// The distance of two numbers given by their parts.
fn apart(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Runs tensor4all-rs on the function of the scalar type `$ty`.
macro_rules! tensor4all {
    ($ty:ty, $f:expr, $case:expr) => {{
        let options = TCI2Options {
            tolerance: $case.tolerance,
            max_bond_dim: Some(MAX_RANK),
            pivot_search: match $case.search {
                PivotSearch::Full => PivotSearchStrategy::Full,
                PivotSearch::BlockRook => PivotSearchStrategy::Rook,
            },
            normalize_error: false,
            seed: Some($case.seed),
            ..Default::default()
        };
        let calls = Cell::new(0usize);
        let counted = |index: &MultiIndex| -> $ty {
            calls.set(calls.get() + 1);
            $f(index)
        };
        let result = crossinterpolate2::<$ty, _, fn(&[MultiIndex]) -> Vec<$ty>>(
            counted,
            None,
            $case.dims.clone(),
            vec![vec![0; $case.dims.len()]],
            options,
        )
        .unwrap_or_else(|e| panic!("tensor4all-rs: {e}"));
        let tt = result
            .tci
            .to_tensor_train()
            .unwrap_or_else(|e| panic!("tensor4all-rs: {e}"));
        let max_rank = tt.link_dims().into_iter().max().unwrap_or(0);
        let value = move |index: &[usize]| {
            tt.evaluate(index)
                .unwrap_or_else(|e| panic!("tensor4all-rs: {e}"))
                .parts()
        };
        Reference {
            termination: result.termination,
            max_rank,
            evaluations: calls.get(),
            value: Box::new(value),
        }
    }};
}

/// Interpolates with `nqist::tci` and measures both interpolations on the
/// sample.
fn run<A: Value + Number>(
    mine: &dyn Fn(&[usize]) -> A,
    truth: &dyn Fn(&[usize]) -> (f64, f64),
    case: &Case,
    held_out: &[Vec<usize>],
    reference: &Reference,
) -> (Termination, Outcome) {
    let options = TciOptions {
        tolerance: case.tolerance,
        max_rank: MAX_RANK,
        search: case.search,
        seed: case.seed,
        ..Default::default()
    };
    let mut fit = Fit::new(mine, &case.dims).unwrap_or_else(|e| panic!("{e}"));
    let (termination, stats) = fit
        .run(&vec![0; case.dims.len()], &options)
        .unwrap_or_else(|e| panic!("nqist::tci: {e}"));
    let tt = fit
        .to_tensor_train()
        .unwrap_or_else(|e| panic!("nqist::tci: {e}"));
    let mut held = [0.0f64; 2];
    let mut gap = 0.0f64;
    for index in held_out {
        let a = tt.evaluate(index).parts();
        let b = (reference.value)(index);
        held[0] = held[0].max(apart(a, truth(index)));
        held[1] = held[1].max(apart(b, truth(index)));
        gap = gap.max(apart(a, b));
    }
    let outcome = Outcome {
        mine: Comparison {
            max_rank: tt.max_rank(),
            evaluations: stats.evaluations,
            held_out: held[0],
        },
        theirs: Comparison {
            max_rank: reference.max_rank,
            evaluations: reference.evaluations,
            held_out: held[1],
        },
        gap,
    };
    (termination, outcome)
}

/// `1 / (1 + sum of the indices)`.
fn cauchy(index: &[usize]) -> f64 {
    1.0 / (1.0 + index.iter().map(|&i| i as f64).sum::<f64>())
}

/// A real Gaussian of the differences of neighbouring indices, of the
/// width of an eighth of the axis.
fn gauss(index: &[usize]) -> f64 {
    let (sigma, [i, j, k]) = (16.0, [index[0], index[1], index[2]]);
    let square = |a: usize, b: usize| (a as f64 - b as f64).powi(2);
    (-((square(i, j) + square(j, k)) / (2.0 * sigma * sigma))).exp()
}

/// The real and the imaginary part of a complex function of the index sum.
fn wave(index: &[usize]) -> (f64, f64) {
    let s = 1.0 + index.iter().map(|&i| i as f64).sum::<f64>();
    (1.0 / s, 0.5 / (s + 0.3))
}

fn show(name: &str, case: &Case, outcome: &Outcome) {
    println!(
        "{name:7} {:?} {:?} tolerance {:e}: nqist rank {} in {} calls, held out {:e}; tensor4all rank {} in {} calls, held out {:e}; apart by {:e}",
        case.dims,
        case.search,
        case.tolerance,
        outcome.mine.max_rank,
        outcome.mine.evaluations,
        outcome.mine.held_out,
        outcome.theirs.max_rank,
        outcome.theirs.evaluations,
        outcome.theirs.held_out,
        outcome.gap,
    );
}

fn accept(
    name: &str,
    case: &Case,
    terminated: Termination,
    reference: &Reference,
    outcome: &Outcome,
) {
    let tolerance = case.tolerance;
    assert_eq!(
        terminated,
        Termination::Converged,
        "nqist {name} {:?}",
        case.search
    );
    assert_eq!(
        reference.termination,
        TCI2Termination::Converged,
        "tensor4all {name}"
    );
    assert!(
        outcome.mine.held_out < 20.0 * tolerance,
        "nqist {name}: held out {:e}",
        outcome.mine.held_out
    );
    assert!(
        outcome.theirs.held_out < 20.0 * tolerance,
        "tensor4all {name}: held out {:e}",
        outcome.theirs.held_out
    );
    assert!(
        outcome.gap < 40.0 * tolerance,
        "{name}: apart by {:e}",
        outcome.gap
    );
    assert!(
        outcome.mine.max_rank <= outcome.theirs.max_rank + 2,
        "{name}: ranks {} vs {}",
        outcome.mine.max_rank,
        outcome.theirs.max_rank
    );
}

/// Both libraries reach the tolerance, and agree with each other at its
/// level, on real functions.
#[test]
fn both_libraries_reach_the_tolerance_on_the_same_real_functions() {
    // Given: three real functions, the full and the rook search.
    let cases: [Function; 3] = [
        ("cauchy", vec![16; 5], 1e-6, cauchy),
        ("cauchy", vec![48; 4], 1e-6, cauchy),
        ("gauss", vec![128; 3], 1e-8, gauss),
    ];
    for (name, dims, tolerance, f) in cases {
        for search in [PivotSearch::Full, PivotSearch::BlockRook] {
            let case = Case {
                dims: dims.clone(),
                tolerance,
                search,
                seed: 7,
            };
            let held_out = sample(&dims, 400, 11);
            // When: both libraries interpolate it.
            let reference = tensor4all!(f64, |index: &MultiIndex| f(index), case);
            let (terminated, outcome) =
                run(&f, &|index| (f(index), 0.0), &case, &held_out, &reference);
            show(name, &case, &outcome);
            // Then: both converge to within a factor 20 of the tolerance,
            // the ranks differ by at most two, and the two agree at that
            // level.
            accept(name, &case, terminated, &reference, &outcome);
        }
    }
}

/// Both libraries reach the tolerance, and agree with each other at its
/// level, on a complex function.
#[test]
fn both_libraries_reach_the_tolerance_on_the_same_complex_function() {
    // Given: a complex function on two grids.
    let grids: [(Vec<usize>, f64); 2] = [(vec![48; 4], 1e-6), (vec![32; 6], 1e-6)];
    for (dims, tolerance) in grids {
        let case = Case {
            dims: dims.clone(),
            tolerance,
            search: PivotSearch::Full,
            seed: 7,
        };
        let held_out = sample(&dims, 400, 11);
        // When: both libraries interpolate it.
        let reference = tensor4all!(
            Complex64,
            |index: &MultiIndex| {
                let (re, im) = wave(index);
                Complex64::new(re, im)
            },
            case
        );
        let (terminated, outcome) = run(
            &|index: &[usize]| {
                let (re, im) = wave(index);
                Complex::new(re, im)
            },
            &wave,
            &case,
            &held_out,
            &reference,
        );
        show("wave", &case, &outcome);
        // Then: both converge to within a factor 20 of the tolerance, the
        // ranks differ by at most two, and the two agree at that level.
        accept("wave", &case, terminated, &reference, &outcome);
    }
}

/// Runs the quantics interpolation of tensor4all-rs on a real function
/// of grid indices, in the unfolding `scheme`, under the settings of
/// `case`: the interpolation and the calls of the function.
fn quantics(
    f: fn(&[usize]) -> f64,
    dims: &[usize],
    scheme: UnfoldingScheme,
    case: &Case,
) -> (QuanticsTensorCI2<f64>, usize) {
    let calls = Cell::new(0usize);
    let counted = |index: &[usize]| {
        calls.set(calls.get() + 1);
        f(index)
    };
    let (theirs, _, _) = quanticscrossinterpolate_discrete_batch::<f64, _>(
        dims,
        pointwise_index_batch(counted),
        None,
        QtciOptions {
            tolerance: case.tolerance,
            max_bond_dim: Some(MAX_RANK),
            rng_seed: Some(case.seed),
            unfolding_scheme: scheme,
            scale_tolerance: false,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("tensor4all-rs: {e}"));
    (theirs, calls.get())
}

/// Interpolates `f` through the bit-split view of `grid` with
/// `nqist::tci`, and measures both interpolations at the grid indices of
/// the sample.
fn split(
    f: fn(&[usize]) -> f64,
    grid: &QuanticsGrid,
    case: &Case,
    held_out: &[Vec<usize>],
    theirs: &QuanticsTensorCI2<f64>,
    calls: usize,
) -> (Termination, Outcome) {
    let options = TciOptions {
        tolerance: case.tolerance,
        max_rank: MAX_RANK,
        search: case.search,
        seed: case.seed,
        ..Default::default()
    };
    let modes = grid.mode_dims();
    let mine = |modes: &[usize]| grid.decode(modes).map_or(0.0, |physical| f(&physical));
    let mut fit = Fit::new(&mine, &modes).unwrap_or_else(|e| panic!("{e}"));
    let (termination, stats) = fit
        .run(&vec![0; modes.len()], &options)
        .unwrap_or_else(|e| panic!("nqist::tci: {e}"));
    let tt = fit
        .to_tensor_train()
        .unwrap_or_else(|e| panic!("nqist::tci: {e}"));
    let mut held = [0.0f64; 2];
    let mut gap = 0.0f64;
    for index in held_out {
        let a = tt.evaluate(&grid.encode(index)).parts();
        let b = (
            theirs
                .evaluate(index)
                .unwrap_or_else(|e| panic!("tensor4all-rs: {e}")),
            0.0,
        );
        held[0] = held[0].max(apart(a, (f(index), 0.0)));
        held[1] = held[1].max(apart(b, (f(index), 0.0)));
        gap = gap.max(apart(a, b));
    }
    (
        termination,
        Outcome {
            mine: Comparison {
                max_rank: tt.max_rank(),
                evaluations: stats.evaluations,
                held_out: held[0],
            },
            theirs: Comparison {
                max_rank: theirs.rank(),
                evaluations: calls,
                held_out: held[1],
            },
            gap,
        },
    )
}

/// Through the bit-split view both libraries reach the tolerance on the
/// same functions: `nqist::tci` on the binary modes of the grid,
/// tensor4all-rs by its quantics interpolation, both read back at the
/// grid indices of a held-out sample, in the three unfoldings.
#[test]
fn both_libraries_reach_the_tolerance_through_the_bit_split_view() {
    // Given: real functions on grids of a power of two a variable, and
    // the unfoldings as both libraries name them. The Gaussian of the
    // differences of the indices takes the rank limit at 1e-8 in the
    // bit-split view, in both libraries alike (about 2e-6 at the rank
    // 64): at 1e-5 it is a case both reach.
    let cases: [Function; 3] = [
        ("cauchy", vec![16; 5], 1e-6, cauchy),
        ("cauchy", vec![64; 3], 1e-6, cauchy),
        ("gauss", vec![128; 3], 1e-5, gauss),
    ];
    let unfoldings = [
        (Unfolding::Grouped, UnfoldingScheme::Grouped, "grouped"),
        (
            Unfolding::Interleaved,
            UnfoldingScheme::Interleaved,
            "interleaved",
        ),
        (Unfolding::Fused, UnfoldingScheme::Fused, "fused"),
    ];
    for (name, dims, tolerance, f) in cases {
        let bits = dims[0].ilog2() as usize;
        for (mine, theirs, label) in unfoldings {
            let grid = QuanticsGrid::new(&dims, &vec![bits; dims.len()], mine)
                .unwrap_or_else(|e| panic!("{e}"));
            let modes = grid.mode_dims();
            let case = Case {
                dims: dims.clone(),
                tolerance,
                search: PivotSearch::Full,
                seed: 7,
            };
            let held_out = sample(&dims, 400, 11);
            // When: both libraries interpolate the function on its modes.
            let (reference, calls) = quantics(f, &dims, theirs, &case);
            let (terminated, outcome) = split(f, &grid, &case, &held_out, &reference, calls);
            println!(
                "{name:7} {label:11} modes {:?} tolerance {:e}: nqist {terminated:?} rank {} in {} calls, held out {:e}; tensor4all rank {} in {} calls, held out {:e}; apart by {:e}",
                modes,
                tolerance,
                outcome.mine.max_rank,
                outcome.mine.evaluations,
                outcome.mine.held_out,
                outcome.theirs.max_rank,
                outcome.theirs.evaluations,
                outcome.theirs.held_out,
                outcome.gap
            );
            // Then: both stand within a factor 20 of the tolerance on the
            // sample and agree with each other at that level. How the
            // interpolation of nqist ended is printed, not required: on
            // the binary modes the error estimates at the pivots see
            // little of the error.
            assert!(
                outcome.mine.held_out < 20.0 * tolerance,
                "nqist {name} {label}: held out {:e}",
                outcome.mine.held_out
            );
            assert!(
                outcome.theirs.held_out < 20.0 * tolerance,
                "tensor4all {name} {label}: held out {:e}",
                outcome.theirs.held_out
            );
            assert!(
                outcome.gap < 40.0 * tolerance,
                "{name} {label}: apart by {:e}",
                outcome.gap
            );
        }
    }
}

/// A single frequency on a uniform grid is of rank one through the
/// bit-split view, whatever the unfolding and the number of bits: a
/// check of the view and of the interpolation on a function whose
/// quantics rank is known.
#[test]
fn a_single_frequency_is_of_rank_one_through_the_bit_split_view() {
    // Given: exp(i w (t_i + t_j)) on grids of 2^bits points of step h.
    let (h, w) = (0.05, 1.7);
    for bits in [3usize, 6, 9] {
        for unfolding in [Unfolding::Grouped, Unfolding::Interleaved, Unfolding::Fused] {
            let dims = vec![1 << bits; 2];
            let grid = QuanticsGrid::new(&dims, &[bits, bits], unfolding)
                .unwrap_or_else(|e| panic!("{e}"));
            let modes = grid.mode_dims();
            let phase = |index: &[usize]| w * h * index.iter().map(|&i| i as f64).sum::<f64>();
            let f = |modes: &[usize]| Complex::from_polar(1.0, phase(&grid.decode(modes).unwrap()));
            let options = TciOptions {
                tolerance: 1e-12,
                max_rank: 4,
                search: PivotSearch::Full,
                seed: 1,
                ..Default::default()
            };
            // When: the function is interpolated on its modes.
            let mut fit = Fit::new(&f, &modes).unwrap_or_else(|e| panic!("{e}"));
            let (terminated, _) = fit
                .run(&vec![0; modes.len()], &options)
                .unwrap_or_else(|e| panic!("{e}"));
            let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
            let mut worst = 0.0f64;
            for index in sample(&dims, 1000, 3) {
                let got = tt.evaluate(&grid.encode(&index));
                let want = Complex::from_polar(1.0, phase(&index));
                worst = worst.max(apart(got.parts(), want.parts()));
            }
            println!(
                "the frequency on 2^{bits} points, {unfolding:?}: rank {}, held out {worst:e}",
                tt.max_rank()
            );
            // Then: rank one, to the roundoff.
            assert_eq!(
                terminated,
                Termination::Converged,
                "{unfolding:?}, {bits} bits"
            );
            assert_eq!(tt.max_rank(), 1, "{unfolding:?}, {bits} bits");
            assert!(
                worst < 1e-12,
                "{unfolding:?}, {bits} bits: held out {worst:e}"
            );
        }
    }
}
