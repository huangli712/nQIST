// The tests of the TCI core. Every expected value comes from the input
// of the test (an analytic function, a brute-force sum or a product of
// known factors), never from the code under test.

use super::*;
use kadanoffbaym::complex::Complex;

/// A smooth complex function of the indices, of modulus below 1.
fn smooth(indices: &[usize]) -> Complex {
    let s: f64 = indices.iter().map(|&i| (i + 1) as f64).sum();
    Complex::new(1.0 / s, 0.5 / (s + 0.3))
}

/// The product of one factor per index.
fn separable(parts: &[fn(usize) -> Complex], indices: &[usize]) -> Complex {
    parts
        .iter()
        .zip(indices)
        .fold(Complex::one(), |acc, (f, &i)| acc.times(f(i)))
}

fn bump(i: usize) -> Complex {
    Complex::new(1.0 / (1.0 + i as f64), 0.1 * i as f64 / (1.0 + i as f64))
}

fn wave(i: usize) -> Complex {
    Complex::from_polar(1.0 / (2.0 + i as f64), 0.3 * i as f64)
}

fn decay(i: usize) -> Complex {
    Complex::new((-0.2 * i as f64).exp(), 0.0)
}

/// The largest deviation of the tensor train from `f` on `count`
/// random indices.
fn held_out_error<T: Value>(tt: &TensorTrain<T>, f: &dyn Fn(&[usize]) -> T, count: usize) -> f64 {
    let mut rng = Rng::new(0x5EED_0001);
    let mut worst = 0.0f64;
    for _ in 0..count {
        let index: Vec<usize> = tt.dims().iter().map(|&d| rng.below(d)).collect();
        let deviation = tt.evaluate(&index).minus(f(&index)).magnitude();
        worst = worst.max(deviation);
    }
    worst
}

fn options(tolerance: f64) -> TciOptions {
    TciOptions {
        tolerance,
        max_rank: 64,
        max_sweeps: 20,
        search: PivotSearch::Full,
        rook_sweeps: 4,
        seed: 7,
    }
}

// ---------------------------------------------------------------- prrLU

#[test]
fn prr_lu_is_exact_on_a_matrix_of_known_rank() {
    // Given: a 7 x 5 matrix of rank 3, the product of two random factors.
    let mut rng = Rng::new(11);
    let (m, n, r) = (7usize, 5usize, 3usize);
    let left: Vec<Complex> = (0..m * r)
        .map(|_| Complex::new(rng.unit() - 0.5, rng.unit() - 0.5))
        .collect();
    let right: Vec<Complex> = (0..r * n)
        .map(|_| Complex::new(rng.unit() - 0.5, rng.unit() - 0.5))
        .collect();
    let mut a = vec![Complex::zero(); m * n];
    for i in 0..m {
        for j in 0..n {
            for k in 0..r {
                a[i * n + j] = a[i * n + j].plus(left[i * r + k].times(right[k * n + j]));
            }
        }
    }
    // When: it is decomposed far below its rank.
    let lu = prr_lu(
        &a,
        Shape { rows: m, cols: n },
        Limits {
            tolerance: 1e-13,
            max_rank: 10,
        },
    );
    // Then: three pivots reproduce it to round-off.
    assert_eq!(lu.rows.len(), 3);
    assert_eq!(lu.cols.len(), 3);
    assert!(lu.error < 1e-13, "error {}", lu.error);
    let mut worst = 0.0f64;
    for i in 0..m {
        for j in 0..n {
            let value = (0..3).fold(Complex::zero(), |acc, k| {
                acc.plus(lu.l[i * 3 + k].times(lu.d[k]).times(lu.u[k * n + j]))
            });
            worst = worst.max(value.minus(a[i * n + j]).magnitude());
        }
    }
    assert!(worst < 1e-13, "reconstruction error {worst:e}");
}

#[test]
fn prr_lu_stops_at_the_tolerance() {
    // Given: a diagonal matrix whose entries fall by a factor 1000.
    let diag = [1.0, 1e-3, 1e-6, 1e-9];
    let n = diag.len();
    let mut a = vec![0.0f64; n * n];
    for (k, &v) in diag.iter().enumerate() {
        a[k * n + k] = v;
    }
    // When: decomposed with the tolerance 1e-5.
    let lu = prr_lu(
        &a,
        Shape { rows: n, cols: n },
        Limits {
            tolerance: 1e-5,
            max_rank: n,
        },
    );
    // Then: the two entries above it are kept and the next one is the error.
    assert_eq!(lu.rows.len(), 2);
    assert!((lu.error - 1e-6).abs() < 1e-18, "error {}", lu.error);
}

#[test]
fn prr_lu_honours_the_rank_limit() {
    // Given: the identity 4 x 4, which has no small entries.
    let n = 4;
    let mut a = vec![0.0f64; n * n];
    for k in 0..n {
        a[k * n + k] = 1.0;
    }
    // When: at most two pivots are allowed.
    let lu = prr_lu(
        &a,
        Shape { rows: n, cols: n },
        Limits {
            tolerance: 1e-12,
            max_rank: 2,
        },
    );
    // Then: the error is the largest entry left out.
    assert_eq!(lu.rows.len(), 2);
    assert_eq!(lu.error, 1.0);
}

#[test]
fn a_zero_matrix_has_no_pivot() {
    // Given: the zero matrix.
    let a = vec![Complex::zero(); 6];
    // When: decomposed.
    let lu = prr_lu(
        &a,
        Shape { rows: 2, cols: 3 },
        Limits {
            tolerance: 0.0,
            max_rank: 3,
        },
    );
    // Then: nothing is kept.
    assert!(lu.rows.is_empty() && lu.cols.is_empty() && lu.error == 0.0);
}

// ---------------------------------------------------------------- block rook

#[test]
fn block_rook_reaches_the_full_search_with_fewer_samples() {
    // Given: a 1000 x 1000 matrix of rank 3, a sum of three separable
    // terms, and the tolerance 1e-10.
    let (m, n) = (1000usize, 1000usize);
    let f = |i: usize, j: usize| {
        let (x, y) = (i as f64, j as f64);
        let mut v = Complex::zero();
        for k in 0..3 {
            let (alpha, beta) = ([0.002, 0.004, 0.007][k], [0.0, 0.01, 0.02][k]);
            v = v.plus(
                Complex::from_polar((-(x + y) * alpha).exp(), beta * (x - y))
                    .scaled(1.0 / (k as f64 + 1.0)),
            );
        }
        v
    };
    let mut full = vec![Complex::zero(); m * n];
    for i in 0..m {
        for j in 0..n {
            full[i * n + j] = f(i, j);
        }
    }
    let shape = Shape { rows: m, cols: n };
    let limits = Limits {
        tolerance: 1e-10,
        max_rank: 64,
    };
    let reference = prr_lu(&full, shape, limits);
    let mut samples = 0usize;
    // When: the block rook search starts from the corner (0, 0).
    let found = block_rook(
        Slice {
            shape,
            limits,
            sweeps: 8,
        },
        &mut |i, j| {
            samples += 1;
            f(i, j)
        },
        (&[0], &[0]),
        &mut Rng::new(3),
    );
    // Then: the error estimate is below the tolerance, the true residual is
    // at round-off like the full search's, the rank is the same, and a
    // small fraction of the matrix was read.
    let residual = cross_residual(&full, shape, &found.rows, &found.cols)
        .unwrap_or_else(|| panic!("the rook pivots are singular"));
    let reference_residual = cross_residual(&full, shape, &reference.rows, &reference.cols)
        .unwrap_or_else(|| panic!("the full-search pivots are singular"));
    println!(
        "rook: rank {}, error estimate {:e}, residual {residual:e}, {samples} samples of {}; full: rank {}, residual {reference_residual:e}",
        found.rows.len(),
        found.error,
        m * n,
        reference.rows.len()
    );
    assert_eq!(reference.rows.len(), 3);
    assert_eq!(found.rows.len(), 3);
    assert!(found.error < 1e-10, "rook error estimate {}", found.error);
    assert!(residual < 1e-12, "rook residual {residual:e}");
    assert!(samples * 20 < m * n, "{samples} samples of {}", m * n);
}

// ---------------------------------------------------------------- the fit

#[test]
fn a_separable_tensor_has_rank_one_and_is_exact() {
    // Given: a product of four factors of one index each.
    let parts: &[fn(usize) -> Complex] = &[bump, wave, decay, bump];
    let f = |index: &[usize]| separable(parts, index);
    // When: interpolated on 8^4.
    let mut fit = Fit::new(&f, &[8, 8, 8, 8]).unwrap_or_else(|e| panic!("{e}"));
    let (termination, stats) = fit
        .run(&[0, 0, 0, 0], &options(1e-12))
        .unwrap_or_else(|e| panic!("{e}"));
    let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    // Then: every bond has rank one and the held-out error is at round-off.
    assert_eq!(tt.ranks(), &[1, 1, 1, 1, 1]);
    assert_eq!(termination, Termination::Converged);
    assert_eq!(stats.max_rank, 1);
    assert!(
        held_out_error(&tt, &f, 200) < 1e-12,
        "held-out {}",
        held_out_error(&tt, &f, 200)
    );
}

#[test]
fn a_sum_of_separable_tensors_has_their_number_as_its_rank() {
    // Given: the sum of three separable tensors.
    let first: &[fn(usize) -> Complex] = &[bump, bump, decay];
    let second: &[fn(usize) -> Complex] = &[wave, decay, bump];
    let third: &[fn(usize) -> Complex] = &[decay, wave, wave];
    let f = |index: &[usize]| {
        separable(first, index)
            .plus(separable(second, index))
            .plus(separable(third, index))
    };
    // When: interpolated on 12^3.
    let mut fit = Fit::new(&f, &[12, 12, 12]).unwrap_or_else(|e| panic!("{e}"));
    let (termination, stats) = fit
        .run(&[1, 1, 1], &options(1e-12))
        .unwrap_or_else(|e| panic!("{e}"));
    let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    // Then: the rank is 3 and the held-out error is at round-off.
    assert_eq!(tt.ranks(), &[1, 3, 3, 1]);
    assert_eq!(termination, Termination::Converged);
    assert_eq!(stats.max_rank, 3);
    assert!(
        held_out_error(&tt, &f, 200) < 1e-11,
        "held-out {}",
        held_out_error(&tt, &f, 200)
    );
}

#[test]
fn the_error_falls_with_the_tolerance() {
    // Given: the smooth function on 16^5.
    let dims = [16usize; 5];
    let mut previous = f64::INFINITY;
    for tolerance in [1e-3, 1e-6, 1e-9] {
        // When: interpolated at each tolerance.
        let mut fit = Fit::new(&smooth, &dims).unwrap_or_else(|e| panic!("{e}"));
        let (termination, stats) = fit
            .run(&[0, 0, 0, 0, 0], &options(tolerance))
            .unwrap_or_else(|e| panic!("{e}"));
        let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
        // Then: it converges, the held-out error is of the order of the
        // tolerance and smaller than at the looser tolerance.
        let error = held_out_error(&tt, &smooth, 400);
        assert_eq!(termination, Termination::Converged);
        assert!(
            error < 20.0 * tolerance,
            "tolerance {tolerance:e}: held-out {error:e}"
        );
        assert!(
            error < previous,
            "tolerance {tolerance:e}: held-out {error:e} vs {previous:e}"
        );
        println!(
            "tolerance {tolerance:e}: ranks {:?}, evaluations {}",
            tt.ranks(),
            stats.evaluations
        );
        previous = error;
    }
}

#[test]
fn the_block_rook_search_matches_the_full_search() {
    // Given: the smooth function on 48^4 and the tolerance 1e-6.
    let dims = [48usize; 4];
    let mut full = options(1e-6);
    full.search = PivotSearch::Full;
    let mut rook = options(1e-6);
    rook.search = PivotSearch::BlockRook;
    // When: interpolated by both searches.
    let mut a = Fit::new(&smooth, &dims).unwrap_or_else(|e| panic!("{e}"));
    let (ta, sa) = a
        .run(&[0, 0, 0, 0], &full)
        .unwrap_or_else(|e| panic!("{e}"));
    let tta = a.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    let mut b = Fit::new(&smooth, &dims).unwrap_or_else(|e| panic!("{e}"));
    let (tb, sb) = b
        .run(&[0, 0, 0, 0], &rook)
        .unwrap_or_else(|e| panic!("{e}"));
    let ttb = b.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    // Then: both converge, to held-out errors within a factor 20 of the
    // tolerance, and the rook search evaluates fewer entries.
    let (ea, eb) = (
        held_out_error(&tta, &smooth, 300),
        held_out_error(&ttb, &smooth, 300),
    );
    println!(
        "full: ranks {:?}, held-out {ea:e}, {} evaluations; rook: ranks {:?}, held-out {eb:e}, {} evaluations",
        tta.ranks(),
        sa.evaluations,
        ttb.ranks(),
        sb.evaluations
    );
    assert_eq!((ta, tb), (Termination::Converged, Termination::Converged));
    assert!(ea < 2e-5, "full held-out {ea:e}");
    assert!(eb < 2e-5, "rook held-out {eb:e}");
    assert!(
        sb.evaluations < sa.evaluations,
        "rook {} vs full {}",
        sb.evaluations,
        sa.evaluations
    );
}

#[test]
fn the_pivots_are_nested_after_the_run_whether_or_not_it_converged() {
    // Given: one run stopped by the sweep limit before it converges, on
    // 32^6, and one converged run on 12^4.
    let cases: [(Vec<usize>, usize, Termination); 2] = [
        (vec![32; 6], 1, Termination::MaxSweeps),
        (vec![12; 4], 20, Termination::Converged),
    ];
    for (dims, max_sweeps, expected) in cases {
        let mut opt = options(1e-8);
        opt.max_sweeps = max_sweeps;
        let mut fit = Fit::new(&smooth, &dims).unwrap_or_else(|e| panic!("{e}"));
        let (termination, _) = fit
            .run(&vec![0; dims.len()], &opt)
            .unwrap_or_else(|e| panic!("{e}"));
        let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
        // Then: the run ended as expected, every pivot row extends one of
        // the bond to its left, every pivot column one of the bond to its
        // right, and the interpolation is exact on the one-dimensional
        // slice of every site.
        assert_eq!(termination, expected, "dimensions {dims:?}");
        let nsites = dims.len();
        for l in 2..nsites {
            let left = &fit.left[l - 1];
            assert!(
                fit.left[l]
                    .iter()
                    .all(|i| left.iter().any(|p| p == &i[..l - 1])),
                "{dims:?}: bond {l}, rows not nested"
            );
            let right = &fit.right[l + 1];
            assert!(
                fit.right[l]
                    .iter()
                    .all(|j| right.iter().any(|c| c == &j[1..])),
                "{dims:?}: bond {l}, columns not nested"
            );
        }
        let mut worst = 0.0f64;
        for (site, &dim) in dims.iter().enumerate() {
            let rows: Vec<Vec<usize>> = if site == 0 {
                vec![Vec::new()]
            } else {
                fit.left[site].clone()
            };
            for row in &rows {
                for sigma in 0..dim {
                    for col in &fit.right[site + 1] {
                        let mut index = row.clone();
                        index.push(sigma);
                        index.extend_from_slice(col);
                        worst = worst.max(tt.evaluate(&index).minus(smooth(&index)).magnitude());
                    }
                }
            }
        }
        assert!(worst < 1e-12, "{dims:?}: slice error {worst:e}");
    }
}

#[test]
fn global_pivots_capture_a_sparse_tensor() {
    // Given: a tensor with two nonzero entries, 1/2 at (1,0,1,0) and at
    // (0,1,0,1) on {0,1}^4.
    let first = [1usize, 0, 1, 0];
    let second = [0usize, 1, 0, 1];
    let f = |index: &[usize]| match index {
        [1, 0, 1, 0] | [0, 1, 0, 1] => Complex::new(0.5, 0.0),
        _ => Complex::zero(),
    };
    // When: both entries are proposed as global pivots.
    let mut fit = Fit::new(&f, &[2, 2, 2, 2]).unwrap_or_else(|e| panic!("{e}"));
    fit.start(&first).unwrap_or_else(|e| panic!("{e}"));
    fit.add_global_pivots(&[first.to_vec(), second.to_vec()])
        .unwrap_or_else(|e| panic!("{e}"));
    let (termination, _) = fit
        .iterate(&options(1e-12))
        .unwrap_or_else(|e| panic!("{e}"));
    let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    // Then: both entries are exact and every other entry is zero.
    assert_eq!(termination, Termination::Converged);
    for index in 0..16usize {
        let index = [
            (index >> 3) & 1,
            (index >> 2) & 1,
            (index >> 1) & 1,
            index & 1,
        ];
        let deviation = tt.evaluate(&index).minus(f(&index)).magnitude();
        assert!(deviation < 1e-12, "{index:?}: deviation {deviation:e}");
    }
}

#[test]
fn a_zero_initial_index_is_an_error() {
    // Given: a function that vanishes at the origin.
    let f = |index: &[usize]| Complex::new(index[0] as f64, 0.0);
    // When: the fit starts there.
    let outcome = Fit::new(&f, &[4, 4]).and_then(|mut fit| fit.run(&[0, 0], &options(1e-8)));
    // Then: the error names the index.
    assert_eq!(outcome.unwrap_err(), TciError::ZeroInitialIndex);
}

#[test]
fn an_index_out_of_range_is_an_error() {
    // Given: a function on 4 x 4.
    let f = |_: &[usize]| Complex::one();
    // When: an initial index lies outside.
    let outcome = Fit::new(&f, &[4, 4]).and_then(|mut fit| fit.run(&[4, 0], &options(1e-8)));
    // Then: it is rejected before any evaluation.
    assert_eq!(outcome.unwrap_err(), TciError::BadIndex);
}

#[test]
fn the_rank_limit_is_reported() {
    // Given: the sum of three separable tensors, with one pivot allowed per bond.
    let first: &[fn(usize) -> Complex] = &[bump, bump, decay];
    let second: &[fn(usize) -> Complex] = &[wave, decay, bump];
    let third: &[fn(usize) -> Complex] = &[decay, wave, wave];
    let f = |index: &[usize]| {
        separable(first, index)
            .plus(separable(second, index))
            .plus(separable(third, index))
    };
    let mut limited = options(1e-12);
    limited.max_rank = 1;
    // When: interpolated.
    let mut fit = Fit::new(&f, &[8, 8, 8]).unwrap_or_else(|e| panic!("{e}"));
    let (termination, stats) = fit
        .run(&[1, 1, 1], &limited)
        .unwrap_or_else(|e| panic!("{e}"));
    // Then: the run stops at the rank limit.
    assert_eq!(termination, Termination::RankLimit);
    assert_eq!(stats.max_rank, 1);
}

#[test]
fn a_single_site_needs_no_pivot() {
    // Given: a function of one index.
    let f = |index: &[usize]| bump(index[0]);
    // When: interpolated.
    let mut fit = Fit::new(&f, &[6]).unwrap_or_else(|e| panic!("{e}"));
    let (termination, _) = fit
        .run(&[2], &options(1e-12))
        .unwrap_or_else(|e| panic!("{e}"));
    let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    // Then: the tensor train is the table of its values.
    assert_eq!(termination, Termination::Converged);
    assert_eq!(fit.evaluations(), 6);
    assert_eq!(tt.ranks(), &[1, 1]);
    for i in 0..6 {
        assert_eq!(tt.evaluate(&[i]), bump(i));
    }
}

// ---------------------------------------------------------------- the tensor train

#[test]
fn the_weighted_sum_matches_the_brute_force_sum() {
    // Given: the tensor train of the smooth function on 10^4 and a
    // weight per site.
    let dims = [10usize; 4];
    let mut fit = Fit::new(&smooth, &dims).unwrap_or_else(|e| panic!("{e}"));
    fit.run(&[0, 0, 0, 0], &options(1e-10))
        .unwrap_or_else(|e| panic!("{e}"));
    let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    let weights: Vec<Vec<Complex>> = (0..4)
        .map(|k| {
            (0..10)
                .map(|i| Complex::new((i + k + 1) as f64 / 10.0, 0.0))
                .collect()
        })
        .collect();
    // When: summed with the weights.
    let sum = tt.weighted_sum(&weights);
    // Then: it equals the brute-force sum of the function.
    let mut brute = Complex::zero();
    for a in 0..10 {
        for b in 0..10 {
            for c in 0..10 {
                for d in 0..10 {
                    let index = [a, b, c, d];
                    let w = weights
                        .iter()
                        .zip(index)
                        .fold(Complex::one(), |acc, (w, i)| acc.times(w[i]));
                    brute = brute.plus(w.times(smooth(&index)));
                }
            }
        }
    }
    // The sum adds ten thousand entries that each carry an error of a few
    // tolerances: a deviation of 1e-7 is 1e-9 of the sum.
    assert!(sum.minus(brute).magnitude() < 1e-7, "sum {sum} vs {brute}");
}

#[test]
fn a_real_function_is_interpolated_too() {
    // Given: a real function on 16^3.
    let f = |index: &[usize]| (1.0 + index.iter().sum::<usize>() as f64).recip();
    // When: interpolated.
    let mut fit = Fit::new(&f, &[16, 16, 16]).unwrap_or_else(|e| panic!("{e}"));
    fit.run(&[0, 0, 0], &options(1e-10))
        .unwrap_or_else(|e| panic!("{e}"));
    let tt = fit.to_tensor_train().unwrap_or_else(|e| panic!("{e}"));
    // Then: the held-out error is at the tolerance.
    assert!(held_out_error(&tt, &f, 300) < 1e-9);
}

// ---------------------------------------------- block rook from one pivot

#[test]
fn block_rook_settles_from_a_single_pivot_within_the_default_rounds() {
    // Given: a function of rank about 20 on 128^3, whose bond updates in
    // the reset mode all start from a single pivot, and the default
    // rounds of the block rook search.
    let dims = [128usize, 128, 128];
    let f = |index: &[usize]| {
        let (sigma, [i, j, k]) = (16.0, [index[0], index[1], index[2]]);
        let square = |a: usize, b: usize| (a as f64 - b as f64).powi(2);
        (-((square(i, j) + square(j, k)) / (2.0 * sigma * sigma))).exp()
    };
    let options = TciOptions {
        tolerance: 1e-8,
        max_rank: 64,
        search: PivotSearch::BlockRook,
        seed: 7,
        ..Default::default()
    };
    // When: the block rook search interpolates it, and so does the full
    // search.
    let mut fit = Fit::new(&f, &dims).unwrap();
    let (termination, stats) = fit
        .run(&[0, 0, 0], &options)
        .unwrap_or_else(|e| panic!("{e}"));
    let tt = fit.to_tensor_train().unwrap();
    let mut full = Fit::new(&f, &dims).unwrap();
    let (full_termination, full_stats) = full
        .run(
            &[0, 0, 0],
            &TciOptions {
                search: PivotSearch::Full,
                ..options
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
    // Then: it converges, to the tolerance on points it never read, and
    // with fewer function calls than the full search.
    let held_out = held_out_error(&tt, &f, 400);
    println!(
        "block rook: {:?}, rank {}, {} calls, held out {held_out:e}; full search: {:?}, rank {}, {} calls",
        termination,
        stats.max_rank,
        stats.evaluations,
        full_termination,
        full_stats.max_rank,
        full_stats.evaluations
    );
    assert_eq!(termination, Termination::Converged);
    assert_eq!(full_termination, Termination::Converged);
    assert!(held_out < 20.0 * options.tolerance, "held out {held_out:e}");
    assert!(
        stats.evaluations < full_stats.evaluations,
        "{} calls against {} of the full search",
        stats.evaluations,
        full_stats.evaluations
    );
}

#[test]
fn a_block_rook_search_out_of_rounds_reports_an_unbounded_error() {
    // Given: a 32 x 32 matrix of rank about 10 at the tolerance 1e-6, and
    // a search that starts without pivots.
    let (m, n) = (32usize, 32usize);
    let mut f = |i: usize, j: usize| 1.0 / (i + j + 1) as f64;
    let mut full = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            full[i * n + j] = f(i, j);
        }
    }
    let shape = Shape { rows: m, cols: n };
    let limits = Limits {
        tolerance: 1e-6,
        max_rank: 32,
    };
    // When: the search has three rounds, one too few to confirm its
    // rank, then twelve.
    let short = block_rook(
        Slice {
            shape,
            limits,
            sweeps: 3,
        },
        &mut f,
        (&[], &[]),
        &mut Rng::new(5),
    );
    let long = block_rook(
        Slice {
            shape,
            limits,
            sweeps: 12,
        },
        &mut f,
        (&[], &[]),
        &mut Rng::new(5),
    );
    // Then: the search out of rounds found pivots of the full rank with a
    // small residual on its candidates, yet could not bound its error;
    // the other settles with a residual at the tolerance.
    println!(
        "three rounds: rank {}, error {:e}; twelve rounds: rank {}, error {:e}",
        short.rows.len(),
        short.error,
        long.rows.len(),
        long.error
    );
    assert_eq!(short.rows.len(), long.rows.len());
    assert_eq!(short.error, f64::INFINITY);
    assert!(long.error <= limits.tolerance, "{:e}", long.error);
    let residual = cross_residual(&full, shape, &long.rows, &long.cols).unwrap();
    assert!(residual < 20.0 * limits.tolerance, "{residual:e}");
}

// ------------------------------------------- the check of a claim of convergence

#[test]
fn a_claim_of_convergence_is_checked_away_from_the_pivots() {
    // Given: a function that is the constant 1 along the row and the
    // column of the initial index and richer elsewhere, so that every
    // slice at the pivots of the first sweep decomposes to the rank 1.
    let n = 8usize;
    let f = |index: &[usize]| {
        Complex::new(
            1.0 + u8::from(index[0] >= 4) as f64 * index[1] as f64 * index[2] as f64,
            0.0,
        )
    };
    let dims = [n, n, n];
    let mut fit = Fit::new(&f, &dims).unwrap_or_else(|e| panic!("Fit::new: {e}"));
    // When: it runs from the origin with the default settings apart from
    // the tolerance.
    let options = TciOptions {
        tolerance: 1e-9,
        ..TciOptions::default()
    };
    let (termination, stats) = fit
        .run(&[0, 0, 0], &options)
        .unwrap_or_else(|e| panic!("Fit::run: {e}"));
    let tt = fit
        .to_tensor_train()
        .unwrap_or_else(|e| panic!("Fit::to_tensor_train: {e}"));
    // Then: it does not stop on the constant tensor; the pivots reach the
    // indices where the function is not the constant and the
    // interpolation is the function everywhere.
    assert_eq!(termination, Termination::Converged);
    assert_eq!(tt.ranks(), vec![1, 2, 2, 1]);
    assert!(stats.sweeps >= 2, "sweeps: {}", stats.sweeps);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let deviation = tt.evaluate(&[i, j, k]).minus(f(&[i, j, k])).magnitude();
                assert!(
                    deviation < 1e-8,
                    "deviation {deviation:e} at [{i}, {j}, {k}]"
                );
            }
        }
    }
}

// ------------------------------------------- the start of a search on a slice with zeros

#[test]
fn a_search_on_a_slice_with_one_nonzero_column_keeps_a_pivot() {
    // Given: a square slice of 64 that is 1 in its last column alone,
    // and a search without pivots to start from: a column drawn at
    // random vanishes 63 times out of 64.
    let n = 64usize;
    let mut entry = |_i: usize, j: usize| Complex::new(u8::from(j == n - 1) as f64, 0.0);
    let slice = Slice {
        shape: Shape { rows: n, cols: n },
        limits: Limits {
            tolerance: 1e-12,
            max_rank: n,
        },
        sweeps: 12,
    };
    // When: the block rook search runs from a fixed seed.
    let mut rng = Rng::new(1);
    let none: [usize; 0] = [];
    let found = block_rook(slice, &mut entry, (&none, &none), &mut rng);
    // Then: it does not leave the bond without pivots: the nonzero
    // column is found and the error is bounded.
    assert_eq!(found.cols, vec![n - 1], "{found:?}");
    assert!(!found.rows.is_empty(), "{found:?}");
    assert!(found.error <= 1e-12, "{:e}", found.error);
}

#[test]
fn backward_channels_and_the_xca_input_conventions_are_checked() {
    use crate::dmft::set_bwd_from_fwd_mat;
    use crate::hamilton::LocalHamiltonian;
    use crate::hilbert::{SectorClass, build};
    use crate::ppsc::nca::Hybridization;
    use crate::solver::{ImpuritySolver, Solver};
    use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};

    let (nt, ntau, beta, h) = (2usize, 8usize, 4.0f64, 0.05f64);
    let new_solver = || {
        let hs = build(1, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: vec![2.0; nt + 2],
            eps_up: vec![0.0; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        let mut solver = ImpuritySolver::with_solver(nt, ntau, beta, h, 2, Solver::Tci, 1, hs, ham);
        solver.solve_atomic();
        solver
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mut fwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=ntau {
        let tau = beta * m as f64 / ntau as f64;
        fwd.mat.block_mut(m)[0] = Complex::new(-0.1 * (-tau).exp(), 0.0);
    }
    let mut bwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut bwd, &fwd);
    let hs = build(1, SectorClass::SpinResolved);
    let ann = hs.flavor(0, 0, false);
    let cre = hs.flavor(0, 0, true);
    let forward = || Hybridization {
        delta: &fwd,
        op_cre_fl: cre,
        op_ann_fl: ann,
        fermion: true,
        backward: false,
    };
    let backward = || Hybridization {
        delta: &bwd,
        op_cre_fl: ann,
        op_ann_fl: cre,
        fermion: true,
        backward: true,
    };
    let mut s_fwd = new_solver();
    s_fwd.pp_step(MATSUBARA, &[forward()]);
    let mut s_bwd = new_solver();
    s_bwd.pp_step(MATSUBARA, &[backward()]);
    let mut s_both = new_solver();
    s_both.pp_step(MATSUBARA, &[forward(), backward()]);
    let diff = |a: &[Complex], b: &[Complex]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0f64, f64::max)
    };
    let sig_f = s_fwd.pp_sigma[0].mat.raw();
    let sig_b = s_bwd.pp_sigma[0].mat.raw();
    let sig_both = s_both.pp_sigma[0].mat.raw();
    assert!(diff(sig_f, sig_b) < 1e-12, "forward-only vs backward-only");
    assert!(diff(sig_f, sig_both) < 1e-12, "forward-only vs both");
    let message = |payload: Box<dyn std::any::Any + Send>| -> String {
        if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else {
            String::new()
        }
    };
    let mut s_bosonic = new_solver();
    let bosonic = Hybridization {
        delta: &fwd,
        op_cre_fl: cre,
        op_ann_fl: ann,
        fermion: false,
        backward: false,
    };
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        s_bosonic.pp_step(MATSUBARA, &[bosonic]);
    }))
    .unwrap_err();
    assert!(
        message(payload).contains("bosonic hybridization channel"),
        "bosonic pp_ints must be rejected"
    );
    let mut bwd_bad = bwd.clone();
    for m in 0..=ntau {
        let v = bwd_bad.mat.block(m)[0];
        bwd_bad.mat.block_mut(m)[0] = v + Complex::new(0.5, 0.0);
    }
    let mismatch = Hybridization {
        delta: &bwd_bad,
        op_cre_fl: ann,
        op_ann_fl: cre,
        fermion: true,
        backward: true,
    };
    let mut s_mismatch = new_solver();
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        s_mismatch.pp_step(MATSUBARA, &[forward(), mismatch]);
    }))
    .unwrap_err();
    assert!(
        message(payload).contains("violates Delta_cc"),
        "an inconsistent backward channel must be rejected"
    );
    let mut d0 = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
    for m in 0..=ntau {
        let tau = beta * m as f64 / ntau as f64;
        d0.mat.block_mut(m)[0] = Complex::new(0.2 * (-tau).exp() + 0.2 * (tau - beta).exp(), 0.0);
    }
    let mut d0_cc = d0.clone();
    d0_cc.mat.block_mut(0)[0] += Complex::new(0.5, 0.0);
    let mut s_d0cc = new_solver();
    s_d0cc.set_boson_bath(Some(crate::ppsc::nca::BosonBath {
        d0,
        d0_cc,
        blocks: Vec::new(),
    }));
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        s_d0cc.pp_step(MATSUBARA, &[]);
    }))
    .unwrap_err();
    assert!(
        message(payload).contains("d0_cc violates"),
        "an inconsistent bosonic d0_cc must be rejected"
    );
}

/// The `try_*` entries of `ImpuritySolver` on `Solver::Tci` return the
/// errors of its lines and rings as `Err` instead of panicking.
#[test]
fn tci_solver_errors_come_back_through_the_try_entries() {
    use crate::dmft::set_bwd_from_fwd_mat;
    use crate::hamilton::LocalHamiltonian;
    use crate::hilbert::{SectorClass, build};
    use crate::ppsc::nca::{GfVertex, Hybridization};
    use crate::solver::{ImpuritySolver, Solver};
    use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};

    let (nt, ntau, beta, h) = (2usize, 8usize, 4.0f64, 0.05f64);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mut fwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=ntau {
        let tau = beta * m as f64 / ntau as f64;
        fwd.mat.block_mut(m)[0] = Complex::new(-0.1 * (-tau).exp(), 0.0);
    }
    let mut bwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut bwd, &fwd);
    let ann = hs.flavor(0, 0, false);
    let cre = hs.flavor(0, 0, true);
    let forward = Hybridization {
        delta: &fwd,
        op_cre_fl: cre,
        op_ann_fl: ann,
        fermion: true,
        backward: false,
    };
    let bosonic = || Hybridization {
        delta: &fwd,
        op_cre_fl: cre,
        op_ann_fl: ann,
        fermion: false,
        backward: false,
    };
    let verts = [GfVertex {
        op_ann_fl: ann,
        op_cre_fl: cre,
    }];
    let mut solver =
        ImpuritySolver::with_solver(nt, ntau, beta, h, 2, Solver::Tci, 1, hs, ham);
    solver.solve_atomic();
    solver
        .try_update_sigma(MATSUBARA, &[forward])
        .expect("a valid Matsubara step through the try entry");
    let err = solver
        .try_update_sigma(MATSUBARA, &[bosonic()])
        .err()
        .expect("a bosonic pp_ints channel is refused");
    assert!(
        err.starts_with("Solver::Tci:") && err.contains("bosonic hybridization channel"),
        "{err}"
    );
    let err = solver
        .try_update_sigma(0, &[bosonic()])
        .err()
        .expect("a bosonic pp_ints channel is refused in real time");
    assert!(
        err.starts_with("Solver::Tci:") && err.contains("bosonic hybridization channel"),
        "{err}"
    );
    let err = solver
        .try_update_sigma(-2, &[])
        .err()
        .expect("a step off the contour is refused");
    assert!(err.contains("not on the real-time axis"), "{err}");
    let err = solver
        .try_get_spgf(&verts, -1, &[])
        .err()
        .expect("a negative real-time step is refused");
    assert!(err.contains("not on the real-time axis"), "{err}");
    let err = solver
        .try_get_spgf(&verts, 0, &[bosonic()])
        .err()
        .expect("a bosonic pp_ints channel is refused by the rings");
    assert!(err.contains("bosonic hybridization channel"), "{err}");
}

#[test]
fn tci_realtime_options_reach_the_rows_and_the_rings() {
    use crate::dmft::set_bwd_from_fwd_mat;
    use crate::dmft::set_bwd_from_fwd_tstp;
    use crate::hamilton::LocalHamiltonian;
    use crate::hilbert::{SectorClass, build};
    use crate::ppsc::nca::{GfVertex, Hybridization};
    use crate::solver::{ImpuritySolver, Solver};
    use crate::tci::TciRealtimeOptions;
    use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};

    let (nt, ntau, beta, h, kt) = (2usize, 16usize, 4.0f64, 0.05f64, 2usize);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, nt as f64 * h, beta);
    let mut fwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for m in 0..=ntau {
        let tau = beta * m as f64 / ntau as f64;
        fwd.mat.block_mut(m)[0] = Complex::new(-0.1 * (-tau).exp(), 0.0);
    }
    for t in 0..=nt as i64 {
        for j in 0..=t {
            fwd.ret.raw_block_at_mut(t, j)[0] =
                Complex::new(-0.1 * (-(t - j) as f64 * h).exp(), 0.0);
            fwd.less.raw_block_at_mut(j, t)[0] = Complex::new(-0.05, 0.0);
        }
        for tau in 0..=ntau as i64 {
            fwd.lmix.raw_block_at_mut(t, tau)[0] = Complex::new(-0.03, 0.0);
        }
    }
    let mut bwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    set_bwd_from_fwd_mat(&mut bwd, &fwd);
    for t in 0..=nt as i64 {
        set_bwd_from_fwd_tstp(t, &mut bwd, &fwd);
    }
    let ann = hs.flavor(0, 0, false);
    let cre = hs.flavor(0, 0, true);
    let ann_dn = hs.flavor(0, 1, false);
    let cre_dn = hs.flavor(0, 1, true);
    let ints = [
        Hybridization {
            delta: &fwd,
            op_cre_fl: cre,
            op_ann_fl: ann,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &bwd,
            op_cre_fl: ann,
            op_ann_fl: cre,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: &fwd,
            op_cre_fl: cre_dn,
            op_ann_fl: ann_dn,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &bwd,
            op_cre_fl: ann_dn,
            op_ann_fl: cre_dn,
            fermion: true,
            backward: true,
        },
    ];
    let verts = [GfVertex {
        op_ann_fl: ann,
        op_cre_fl: cre,
    }];
    let run = |opts: TciRealtimeOptions| -> Vec<Complex> {
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Solver::Tci,
            2,
            hs.clone(),
            ham.clone(),
        );
        solver.tci_realtime = opts;
        solver.solve_atomic();
        solver.pp_step(MATSUBARA, &ints).unwrap();
        solver.set_t0();
        for n in 0..=kt as i64 {
            solver.pp_step(n, &ints);
        }
        let gf = solver.get_spgf(&verts, kt as i64, &ints);
        let g = &gf[0];
        let mut values = vec![g.ret.raw_block_at(0, 0)[0], g.less.raw_block_at(0, 0)[0]];
        values.extend((0..=ntau as i64).map(|m| g.lmix.raw_block_at(0, m)[0]));
        values
    };
    let base = run(TciRealtimeOptions::default());
    assert!(base.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    let changed = run(TciRealtimeOptions {
        window: Some(1),
        degree: Some(1),
    });
    assert!(changed.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    let diff = base
        .iter()
        .zip(&changed)
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        diff > 1e-14,
        "the real-time options must reach the rows/rings: {diff:e}"
    );
}

/// The fourth order of the TCI is refused by the solver. The factor of
/// the chains is measured against the XCA engine up to the third order;
/// beyond what is measured the answer is an error, never a guess. It was
/// measured on 2026-12-19 and fell short: over fifteen steps of the
/// greater component the chains stand 0.07 percent from the engine, over
/// five and six steps 3 to 5 percent, the rule of the grid having no
/// subdivisions at the fourth order; the lesser component is a nested
/// sum over the whole contour at every vertex, a billion tuples an entry
/// on the smallest grid the XCA reference runs on.
#[test]
fn the_fourth_order_of_the_tci_is_refused() {
    use crate::hamilton::LocalHamiltonian;
    use crate::hilbert::{SectorClass, build};
    use crate::solver::{ImpuritySolver, Solver};

    let (nt, ntau, beta, h) = (1usize, 4usize, 4.0f64, 0.1f64);
    let hs = build(1, SectorClass::SpinResolved);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![2.0; nt + 2],
        eps_up: vec![0.0; nt + 2],
        eps_do: vec![0.0; nt + 2],
    };
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _ = ImpuritySolver::with_solver(nt, ntau, beta, h, 1, Solver::Tci, 4, hs, ham);
    }))
    .unwrap_err();
    let message = |payload: Box<dyn std::any::Any + Send>| -> String {
        if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else {
            String::new()
        }
    };
    assert!(
        message(payload).contains("TCI solver supports the orders 1, 2 and 3"),
        "the fourth order of the TCI must be refused"
    );
}
