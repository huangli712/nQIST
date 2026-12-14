// Project : nQIST
// File    : tests/units/xca/twotime_tests.rs
// Purpose : the `tests` module of `src/xca/twotime.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use kadanoffbaym::types::{Contour, Sign};

fn fit(data: &[Complex], rows: usize, cols: usize, support: Support, tol: f64) -> LowRank {
    let m = Masked::new(rows, cols, data, support);
    factorize(&m, tol * m.max_abs(), rows.max(cols))
}

/// A phonon bath read with the conventions of the line (`gtr = ret -
/// les^dag`, `les`, `tv`) is a smooth kernel: the free oscillator,
/// forward and backward channel, with a time-dependent coupling, is
/// a sum of two exponentials in every component, so the truncated
/// singular value decomposition recovers it at rank 2 and the line
/// reproduces the direct reads.
#[test]
fn phonon_bath_is_factorized_at_rank_two() {
    use crate::xca::{gtr_c, les_c, tv_c, vt_c};
    let (nt, ntau, beta, h, omega) = (40usize, 16usize, 5.0, 0.1, 1.0);
    let mut fwd = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, omega);
    // coupling quench 0.3 -> 0.2 for t > 2: the bath is not
    // translation invariant
    let gvec: Vec<f64> = (0..=nt + 1)
        .map(|k| if k > 21 { 0.2 } else { 0.3 })
        .collect();
    crate::boson::scale_phonon(&mut fwd, &gvec);
    let mut bwd = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, omega);
    for t in 0..=nt as i64 {
        crate::boson::set_bwd_from_fwd_boson_tstp(t, &mut bwd, &fwd);
    }
    for bath in [&fwd, &bwd] {
        let line = TwoTimeLine::new_svd(bath, nt, 1e-12, 48);
        let (ranks, res) = (line.ranks(), line.relative_residuals());
        eprintln!("phonon bath: ranks {ranks:?}, residuals {res:?}");
        assert_eq!(ranks, (2, 2, 2), "two exponentials per component");
        assert!(res.iter().all(|r| *r < 1e-12), "residuals {res:?}");
        let (mut scale, mut worst) = (0.0f64, 0.0f64);
        let mut check = |a: Complex, b: Complex| {
            scale = scale.max(b.abs());
            worst = worst.max((a - b).abs());
        };
        for i in 0..=nt as i64 {
            for j in 0..=i {
                check(line.gtr(i, j), gtr_c(bath, i, j));
                check(line.les(j, i), les_c(bath, j, i));
            }
            for m in 0..=ntau as i64 {
                check(line.tv(i, m), tv_c(bath, i, m));
                check(line.vt(m, i), vt_c(bath, m, i));
            }
        }
        let rel = worst / scale;
        eprintln!("phonon bath: line reads vs direct reads, worst rel dev {rel:.3e}");
        assert!(rel < 1e-12, "line reads deviate by {rel:.3e}");
    }
}

#[test]
fn exact_low_rank_is_recovered() {
    let n = 12usize;
    let mut data = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let d = 0.1 * (i - j) as f64;
            data[i * n + j] = Complex::new(0.7 * (-0.4 * d).exp(), 0.0)
                * (-Complex::I * 2.0 * d).exp()
                + Complex::new(0.3, 0.1) * (-Complex::I * 3.0 * d).exp();
        }
    }
    let f = fit(&data, n, n, Support::Lower, 1e-12);
    assert_eq!(f.rank(), 2, "rank of an exact rank-2 kernel");
    assert!(f.max_abs < 1e-12, "residual {}", f.max_abs);
    let mut full_data = data.clone();
    for i in 0..n {
        for j in (i + 1)..n {
            let d = 0.1 * (i as f64 - j as f64);
            full_data[i * n + j] = Complex::new(0.7 * (-0.4 * d).exp(), 0.0)
                * (-Complex::I * 2.0 * d).exp()
                + Complex::new(0.3, 0.1) * (-Complex::I * 3.0 * d).exp();
        }
    }
    let full = fit(&full_data, n, n, Support::Full, 1e-12);
    assert_eq!(full.rank(), 2, "rank of the full matrix");
    assert!(full.max_abs < 1e-12, "full residual {}", full.max_abs);
}

#[test]
fn smooth_kernel_reaches_tolerance() {
    let n = 40usize;
    let mut data = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
            let d = ti - tj;
            // non-translation-invariant smooth kernel
            data[i * n + j] = Complex::new(
                (-(d / 0.3).powi(2) - (ti + tj) / 4.0).exp(),
                (-(d / 0.5).powi(2)).exp() * (ti - tj),
            );
        }
    }
    let f = fit(&data, n, n, Support::Lower, 1e-10);
    assert!(f.max_abs <= 1e-10, "residual {}", f.max_abs);
    assert!(f.rank() < n, "rank {} of a smooth kernel", f.rank());
}

/// Two-pole time-translation invariant bath on a real-time grid.
struct Bath {
    nt: usize,
    lam: ContourGreen,
}

impl Bath {
    fn new(nt: usize, ntau: usize) -> Self {
        let (h, beta) = (0.05f64, 5.0f64);
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let mut lam = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
        let eps = [-0.3f64, 0.7];
        let v2 = [0.16f64, 0.09];
        let f: Vec<f64> = eps.iter().map(|e| 1.0 / (1.0 + (beta * e).exp())).collect();
        let ret = |tau: f64| {
            Complex::new(0.0, -1.0)
                * (0..2)
                    .map(|k| Complex::new(v2[k], 0.0) * (-Complex::I * eps[k] * tau).exp())
                    .sum::<Complex>()
        };
        for i in 0..=nt {
            for j in 0..=i {
                lam.ret.raw_block_at_mut(i as i64, j as i64)[0] = ret(h * (i - j) as f64);
                lam.less.raw_block_at_mut(j as i64, i as i64)[0] = Complex::new(0.0, 1.0)
                    * (0..2)
                        .map(|k| {
                            Complex::new(v2[k] * f[k], 0.0)
                                * (-Complex::I * eps[k] * h * (j as f64 - i as f64)).exp()
                        })
                        .sum::<Complex>();
            }
            for m in 0..=ntau {
                lam.lmix.raw_block_at_mut(i as i64, m as i64)[0] = Complex::new(0.0, 1.0)
                    * (0..2)
                        .map(|k| {
                            Complex::new(v2[k], 0.0)
                                * (-Complex::I * eps[k] * h * i as f64).exp()
                                * (-eps[k] * beta * m as f64 / ntau as f64).exp()
                        })
                        .sum::<Complex>();
            }
        }
        Bath { nt, lam }
    }
}

#[test]
fn line_reads_match_the_raw_points() {
    let b = Bath::new(20, 40);
    let n = b.nt;
    let line = TwoTimeLine::new(&b.lam, n, 1e-10, 32);
    assert_eq!(line.ranks(), (2, 2, 2), "ranks of a two-pole bath");
    assert!(line.relative_residuals().iter().all(|r| *r <= 1e-10));
    let mut worst = 0.0f64;
    for i in 0..=n as i64 {
        for j in 0..=i {
            worst = worst.max((line.gtr(i, j) - gtr_c(&b.lam, i, j)).abs());
            worst = worst.max((line.les(j, i) - les_c(&b.lam, j, i)).abs());
            worst = worst.max((line.les(i, j) - les_c(&b.lam, i, j)).abs());
        }
        for m in 0..=40 {
            worst = worst.max((line.tv(i, m) - tv_c(&b.lam, i, m)).abs());
            worst = worst.max((line.vt(m, i) - super::super::vt_c(&b.lam, m, i)).abs());
        }
    }
    assert!(worst < 1e-9, "line read deviation {worst}");
    // separable form of the conjugated mixed component
    let terms = line.vt_nterms();
    for t in 0..=n {
        for m in 0..=40i64 {
            let mut acc = Complex::ZERO;
            for q in 0..terms {
                let (profile, factor) = line.vt_term(q);
                acc += factor[t] * profile[m as usize];
            }
            assert!(
                (acc - line.vt(m, t as i64)).abs() < 1e-12,
                "vt term {t} {m}"
            );
        }
    }
}

/// A smooth channel that is not translation invariant: greater and
/// lesser `-i` times a smooth symmetric kernel (so that the
/// completed triangles are smooth and of an intermediate rank),
/// mixed `-i` times a smooth function of the two times, stored as
/// the line reads them (`gtr = ret - les^dag` in the triangle, the
/// contact `ret + les`): `ret = -0.7 i K` and `less = -0.3 i K`
/// give `gtr = -i K` and `les = -0.3 i K` everywhere.
fn smooth_channel(nt: usize, ntau: usize) -> ContourGreen {
    let (h, beta) = (0.1f64, 5.0f64);
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let mut lam = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    // a Gaussian ridge times a smooth symmetric factor: smooth, not
    // a finite sum of separable terms, of an intermediate rank
    let kernel = |ti: f64, tj: f64| (-(ti - tj).powi(2) / 0.3).exp() * (1.0 + ti * tj / 4.0);
    for i in 0..=nt {
        for j in 0..=i {
            let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
            let k = kernel(ti, tj);
            lam.ret.raw_block_at_mut(i as i64, j as i64)[0] = -Complex::I * 0.7 * k;
            lam.less.raw_block_at_mut(j as i64, i as i64)[0] = -Complex::I * 0.3 * k;
        }
        for m in 0..=ntau {
            let (ti, tau) = (0.1 * i as f64, beta * m as f64 / ntau as f64);
            lam.lmix.raw_block_at_mut(i as i64, m as i64)[0] =
                -Complex::I * (-((0.7 * ti - tau).powi(2)) / 0.5).exp() * (1.0 + ti * tau / 8.0);
        }
    }
    lam
}

/// Largest deviation of the reads of `line` from the direct reads
/// of `lam` over the window of the line, relative to the largest
/// magnitude read.
fn line_deviation(lam: &ContourGreen, line: &TwoTimeLine<'_>, n: usize) -> f64 {
    let ntau = lam.ntau as usize;
    let (mut scale, mut worst) = (0.0f64, 0.0f64);
    let mut check = |a: Complex, b: Complex| {
        scale = scale.max(b.abs());
        worst = worst.max((a - b).abs());
    };
    for i in 0..=n as i64 {
        for j in 0..=i {
            check(line.gtr(i, j), gtr_c(lam, i, j));
            check(line.les(j, i), les_c(lam, j, i));
        }
        for m in 0..=ntau as i64 {
            check(line.tv(i, m), tv_c(lam, i, m));
            check(line.vt(m, i), super::super::vt_c(lam, m, i));
        }
    }
    worst / scale
}

/// The backward channel the driver builds from a forward one
/// (`dmft::set_bwd_from_fwd_tstp`) reads through the mirror of the
/// forward line: within the tolerance of its own data, at the ranks
/// of the forward line, without a decomposition from scratch. The
/// equal-time entries are no exception when the greater component of
/// the forward channel has a real part at equal times (as the solver's
/// does, at the 1e-8 level): the mirror differs there, by twice that
/// real part, and the line reads those entries from the data.
#[test]
fn backward_line_is_the_mirror_of_the_forward_one() {
    let (nt, ntau, n, tol) = (30usize, 16usize, 20usize, 1e-10f64);
    let mut fwd = smooth_channel(nt, ntau);
    for i in 0..=nt {
        fwd.ret.raw_block_at_mut(i as i64, i as i64)[0] +=
            Complex::new(1.0e-8 * (i as f64 + 1.0), 0.0);
    }
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, 0.1 * nt as f64, 5.0);
    let mut bwd = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    for t in 0..=nt as i64 {
        crate::dmft::set_bwd_from_fwd_tstp(t, &mut bwd, &fwd);
    }
    let mut cache = LineCache::new();
    let f = cache.line(&fwd, n, tol, usize::MAX);
    let b = cache.mirror_line(&bwd, &fwd, n, tol, usize::MAX);
    eprintln!(
        "forward: ranks {:?}, rel {:?}, dev {:.3e}; backward: rel {:?}, dev {:.3e}",
        f.ranks(),
        f.relative_residuals(),
        line_deviation(&fwd, &f, n),
        b.relative_residuals(),
        line_deviation(&bwd, &b, n)
    );
    assert_eq!(cache.mirrored, 1, "the backward line is mirrored");
    assert_eq!(cache.from_scratch, 1, "only the forward line is decomposed");
    // the greater and the lesser components are swapped
    assert_eq!(b.ranks(), (f.ranks().1, f.ranks().0, f.ranks().2));
    assert!(line_deviation(&bwd, &b, n) <= tol);
    // the equal-time entries are the data themselves, on either line
    for i in 0..=n as i64 {
        assert_eq!(b.gtr(i, i), gtr_c(&bwd, i, i));
        assert_eq!(b.les(i, i), les_c(&bwd, i, i));
        assert_eq!(f.gtr(i, i), gtr_c(&fwd, i, i));
        assert_eq!(f.les(i, i), les_c(&fwd, i, i));
    }
}

/// Rewrite the real-time row `t` of the channel (its greater and
/// lesser components), as the driver's inner iterations of a step do.
fn rewrite_row(lam: &mut ContourGreen, t: usize) {
    let d = Complex::new(3.0e-3, -1.0e-3);
    for j in 0..=t {
        lam.ret.raw_block_at_mut(t as i64, j as i64)[0] += d;
        lam.less.raw_block_at_mut(j as i64, t as i64)[0] -= d;
    }
}

/// A channel whose last row is rewritten after its line was made (the
/// driver's last inner iteration of a step writes that row once more):
/// the lines that follow are completed from the kept decompositions
/// with that row aside, without a decomposition from scratch.
#[test]
fn a_rewritten_last_row_costs_no_decomposition_from_scratch() {
    let (nt, ntau, n, tol) = (30usize, 16usize, 20usize, 1e-10f64);
    let mut lam = smooth_channel(nt, ntau);
    let mut cache = LineCache::new();
    let _ = cache.line(&lam, n - 2, tol, usize::MAX);
    let _ = cache.line(&lam, n - 1, tol, usize::MAX);
    rewrite_row(&mut lam, n - 1);
    let before = cache.from_scratch;
    // the first inner iteration of the next step
    let l = cache.line(&lam, n, tol, usize::MAX);
    assert_eq!(
        cache.from_scratch, before,
        "the next window is completed from the kept one, its last row aside"
    );
    assert!(line_deviation(&lam, &l, n) <= tol);
    // the second inner iteration of that step: its row is rewritten
    rewrite_row(&mut lam, n);
    let l = cache.line(&lam, n, tol, usize::MAX);
    assert_eq!(
        cache.from_scratch, before,
        "the same window is completed from its own line, its last row aside"
    );
    assert!(line_deviation(&lam, &l, n) <= tol);
}

/// A channel whose window grows one row at a time (fewer windows
/// than the periodic rebuild): the line of every window is completed
/// from the one before it, stays within the tolerance like a
/// decomposition from scratch, and keeps a rank close to the optimal
/// one.
#[test]
fn completed_lines_track_the_lines_decomposed_from_scratch() {
    let (nt, ntau, tol) = (30usize, 16usize, 1e-10f64);
    let lam = smooth_channel(nt, ntau);
    let mut cache = LineCache::new();
    let (mut worst_rank_excess, mut worst_rel) = (0isize, 0.0f64);
    for n in 2..=nt {
        let kept = cache.line(&lam, n, tol, 64);
        let fresh = TwoTimeLine::new_svd(&lam, n, tol, 64);
        let (rk, rs) = (kept.ranks(), fresh.ranks());
        let rel = kept.relative_residuals();
        eprintln!("window {n}: ranks kept {rk:?} vs from scratch {rs:?}, rel {rel:?}");
        assert!(rel.iter().all(|r| *r <= tol), "window {n}: rel {rel:?}");
        let dev = line_deviation(&lam, &kept, n);
        assert!(dev <= tol, "window {n}: line reads deviate by {dev:.3e}");
        for (k, s) in [rk.0, rk.1, rk.2].iter().zip([rs.0, rs.1, rs.2]) {
            worst_rank_excess = worst_rank_excess.max(*k as isize - s as isize);
        }
        worst_rel = worst_rel.max(rel[0].max(rel[1]).max(rel[2]));
    }
    eprintln!("worst rank excess {worst_rank_excess}, worst rel {worst_rel:.3e}");
    assert_eq!(
        cache.from_scratch, 1,
        "only the first window is decomposed from scratch"
    );
    assert!(
        worst_rank_excess <= 2,
        "the completed lines keep at most two more terms: {worst_rank_excess}"
    );
}

/// The inner iterations of a time step rewrite the new row of the
/// bath (zero at the first one): the line of the step follows it
/// from the kept window of the step before, at the rank of the bath.
#[test]
fn cache_follows_the_inner_iterations_of_a_time_step() {
    let tol = 1e-10f64;
    let mut b = Bath::new(20, 40);
    let mut cache = LineCache::new();
    let _ = cache.line(&b.lam, 19, tol, 32);
    // first inner iteration of step 20: its row is still zero
    for j in 0..=20 {
        b.lam.ret.raw_block_at_mut(20, j)[0] = Complex::ZERO;
        b.lam.less.raw_block_at_mut(j, 20)[0] = Complex::ZERO;
    }
    for m in 0..=40 {
        b.lam.lmix.raw_block_at_mut(20, m)[0] = Complex::ZERO;
    }
    let line = cache.line(&b.lam, 20, tol, 32);
    assert_eq!(line.ranks(), (2, 2, 2), "a zero row adds no term");
    assert!(line_deviation(&b.lam, &line, 20) <= tol);
    // the bath writes the row of step 20
    let fresh = Bath::new(20, 40);
    for j in 0..=20 {
        b.lam.ret.raw_block_at_mut(20, j)[0] = fresh.lam.ret.raw_block_at(20, j)[0];
        b.lam.less.raw_block_at_mut(j, 20)[0] = fresh.lam.less.raw_block_at(j, 20)[0];
    }
    for m in 0..=40 {
        b.lam.lmix.raw_block_at_mut(20, m)[0] = fresh.lam.lmix.raw_block_at(20, m)[0];
    }
    let line = cache.line(&b.lam, 20, tol, 32);
    assert_eq!(line.ranks(), (2, 2, 2), "the rank of the two-pole bath");
    assert!(line_deviation(&b.lam, &line, 20) <= tol);
    assert_eq!(
        cache.from_scratch, 1,
        "no decomposition from scratch behind the kept window"
    );
}

/// Data rewritten under the address of a kept channel (a new DMFT
/// iteration) is never read through the kept decompositions: the
/// whole window is checked against the data at every use.
#[test]
fn cache_does_not_read_rewritten_data_through_a_kept_line() {
    let tol = 1e-10f64;
    let mut b = Bath::new(20, 40);
    let mut cache = LineCache::new();
    let _ = cache.line(&b.lam, 20, tol, 32);
    for i in 0..=20 {
        for j in 0..=i {
            for z in b.lam.ret.raw_block_at_mut(i, j) {
                *z = *z * 1.1;
            }
            for z in b.lam.less.raw_block_at_mut(j, i) {
                *z = *z * 1.1;
            }
        }
        for m in 0..=40 {
            for z in b.lam.lmix.raw_block_at_mut(i, m) {
                *z = *z * 1.1;
            }
        }
    }
    let line = cache.line(&b.lam, 20, tol, 32);
    assert!(
        line_deviation(&b.lam, &line, 20) <= tol,
        "the line follows the rewritten data"
    );
    assert_eq!(
        cache.from_scratch, 2,
        "the rewritten window is decomposed from scratch"
    );
}

/// The lines of a bath without hybridization are empty on every
/// window.
#[test]
fn zero_bath_lines_stay_empty_across_the_windows() {
    let contour = Contour::new(6, 8, 1, 1, 0.6, 5.0);
    let lam = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut cache = LineCache::new();
    for n in 1..=6 {
        let line = cache.line(&lam, n, 1e-9, 16);
        assert_eq!(line.ranks(), (0, 0, 0), "window {n}");
    }
    assert_eq!(cache.from_scratch, 1);
}

/// Cost of the completed lines against decompositions from scratch
/// on a large window.
#[test]
#[ignore = "timing diagnostic"]
fn completed_lines_against_decompositions_from_scratch_in_time() {
    let (nt, ntau, tol) = (300usize, 250usize, 1e-9f64);
    let lam = smooth_channel(nt, ntau);
    let mut cache = LineCache::new();
    let start = std::time::Instant::now();
    let mut ranks = (0, 0, 0);
    for n in 2..=nt {
        // the self-energy and the Green's functions of a step share
        // the line of its window
        ranks = cache.line(&lam, n, tol, usize::MAX).ranks();
        let _ = cache.line(&lam, n, tol, usize::MAX);
    }
    let completed = start.elapsed();
    let start = std::time::Instant::now();
    for n in (nt - 8)..=nt {
        let _ = TwoTimeLine::new_svd(&lam, n, tol, usize::MAX);
    }
    let scratch = start.elapsed() / 9;
    eprintln!(
        "window {nt}: ranks {ranks:?}; completed lines for the windows 2..={nt} (twice each): {completed:?}; one decomposition from scratch near window {nt}: {scratch:?}"
    );
    assert!(cache.from_scratch <= nt / REBUILD_EVERY + 1);
    assert!(completed < scratch * nt as u32);
}

fn fit_svd(data: &[Complex], rows: usize, cols: usize, support: Support, tol: f64) -> LowRank {
    let m = Masked::new(rows, cols, data, support);
    factorize_svd(&m, tol * m.max_abs(), rows.max(cols))
}

#[test]
fn svd_exact_low_rank_is_recovered() {
    // two real-frequency exponentials with purely imaginary
    // coefficients: the Hermitian mirror of the triangle is the same
    // two exponentials (the structure of a bath greater function)
    let n = 12usize;
    let mut data = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let d = 0.1 * (i - j) as f64;
            data[i * n + j] = Complex::new(0.0, -1.0)
                * (Complex::new(0.7, 0.0) * (-Complex::I * 2.0 * d).exp()
                    + Complex::new(0.3, 0.0) * (-Complex::I * 3.0 * d).exp());
        }
    }
    let f = fit_svd(&data, n, n, Support::Lower, 1e-12);
    assert_eq!(f.rank(), 2, "rank of an exact rank-2 kernel");
    assert!(f.max_abs < 1e-12, "residual {}", f.max_abs);
}

#[test]
fn svd_reaches_the_optimal_rank_of_a_general_separable_kernel() {
    // -i times a REAL kernel symmetric in the two times, an exact
    // rank-3 sum of separable terms that is NOT a sum of
    // exponentials in the time difference: not translation
    // invariant, and its Hermitian mirror is itself
    let n = 40usize;
    let mut data = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
            data[i * n + j] = Complex::new(
                0.0,
                -(ti.cos() * tj.cos() + 0.5 * (-0.3 * (ti + tj)).exp() * (1.0 + ti * tj / 4.0)),
            );
        }
    }
    let svd = fit_svd(&data, n, n, Support::Lower, 1e-12);
    let cross = fit(&data, n, n, Support::Lower, 1e-12);
    eprintln!(
        "general separable kernel at 1e-12: rank {} (SVD) vs {} (cross approximation)",
        svd.rank(),
        cross.rank()
    );
    assert!(svd.max_abs <= 1e-12, "residual {}", svd.max_abs);
    assert_eq!(svd.rank(), 3, "rank of an exact rank-3 kernel");
}

#[test]
fn svd_smooth_kernel_residual_is_that_of_the_returned_terms() {
    // -i times a REAL symmetric kernel that is smooth but not a
    // finite sum of separable terms, so the terms are cut at an
    // intermediate rank: the residual reported for the cut has to
    // be the residual of the returned terms themselves (recomputed
    // from them) and to meet the tolerance
    let n = 40usize;
    let mut data = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
            data[i * n + j] = -Complex::I
                * (-(ti - tj).powi(2) / 0.3 - (ti + tj) / 4.0).exp()
                * (1.0 + ti * tj / 4.0);
        }
    }
    let tol = 1e-10f64;
    let scale = data.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    let f = fit_svd(&data, n, n, Support::Lower, tol);
    assert!(
        f.rank() > 2 && f.rank() < n,
        "rank {} of a smooth kernel",
        f.rank()
    );
    assert!(f.max_abs <= tol * scale, "residual {}", f.max_abs / scale);
    let m = Masked::new(n, n, &data, Support::Lower);
    let again = m.residual(&f.a, &f.b);
    assert!(
        (again - f.max_abs).abs() <= 1e-12 * scale,
        "reported residual {} vs {} recomputed from the returned terms",
        f.max_abs / scale,
        again / scale
    );
    assert!(
        again <= tol * scale,
        "recomputed residual {}",
        again / scale
    );
}

#[test]
fn svd_converges_on_an_exactly_dependent_column() {
    // a square mixed component at the time step n = ntau, seen at the
    // first inner iteration of the step: its last row is still zero,
    // so the columns are exactly dependent. Without the rule for
    // negligible columns the Jacobi iteration never settles on it.
    let n = 12usize;
    let mut data = vec![Complex::ZERO; n * n];
    for i in 0..n - 1 {
        for j in 0..n {
            let (ti, tj) = (0.1 * i as f64, 0.1 * j as f64);
            data[i * n + j] = Complex::new(1.0, 0.1 * ti)
                * (-(ti - tj).powi(2) / 0.3 - (ti + tj) / 4.0).exp()
                * (1.0 + ti * tj / 4.0)
                + Complex::new(0.3, -0.2) * (-(ti - 2.0 * tj).powi(2) / 0.5).exp();
        }
    }
    let columns: Vec<Vec<Complex>> = (0..n)
        .map(|j| (0..n).map(|i| data[i * n + j]).collect())
        .collect();
    let (sigma, u, v) = svd_columns(columns).expect("the Jacobi iteration settles");
    let live = sigma.iter().filter(|s| **s > 0.0).count();
    assert_eq!(live, n - 1, "singular values above the rounding level");
    // A = U Sigma V^dag reproduces the data to rounding
    let mut err2 = 0.0f64;
    let mut norm2 = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut acc = Complex::ZERO;
            for k in 0..n {
                acc += u[k][i] * sigma[k] * v[k][j].conj();
            }
            err2 += (acc - data[i * n + j]).abs_sqr();
            norm2 += data[i * n + j].abs_sqr();
        }
    }
    assert!(
        err2 <= 1e-26 * norm2,
        "reconstruction error {} (squared, relative)",
        err2 / norm2
    );
}

#[test]
fn svd_wide_matrix_is_decomposed_through_its_transpose() {
    // more columns than rows (the shape of a mixed component on a
    // long Matsubara axis), an exact rank-2 kernel of complex
    // non-exponential factors
    let (rows, cols) = (5usize, 9usize);
    let mut data = vec![Complex::ZERO; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let (ti, tj) = (0.3 * i as f64, 0.2 * j as f64);
            data[i * cols + j] = Complex::new(0.7, -0.2) * (ti + 1.0) * (Complex::I * tj).exp()
                + Complex::new(-0.4, 0.5) * ti.cos() * (-tj * tj / 4.0).exp();
        }
    }
    let f = fit_svd(&data, rows, cols, Support::Full, 1e-12);
    assert_eq!(f.rank(), 2, "rank of an exact rank-2 kernel");
    assert!(f.max_abs < 1e-12, "residual {}", f.max_abs);
    // and the square case through the same factors
    let mut square = vec![Complex::ZERO; cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            let (ti, tj) = (0.1 * i as f64, 0.2 * j as f64);
            square[i * cols + j] = Complex::new(0.7, -0.2) * (ti + 1.0) * (Complex::I * tj).exp()
                + Complex::new(-0.4, 0.5) * ti.cos() * (-tj * tj / 4.0).exp();
        }
    }
    let g = fit_svd(&square, cols, cols, Support::Full, 1e-12);
    assert_eq!(g.rank(), 2, "rank of an exact rank-2 kernel (square)");
    assert!(g.max_abs < 1e-12, "residual {}", g.max_abs);
}

#[test]
fn svd_line_reads_match_the_raw_points() {
    let b = Bath::new(20, 40);
    let n = b.nt;
    let line = TwoTimeLine::new_svd(&b.lam, n, 1e-12, 32);
    assert_eq!(line.ranks(), (2, 2, 2), "ranks of a two-pole bath");
    assert!(line.relative_residuals().iter().all(|r| *r <= 1e-12));
    let mut worst = 0.0f64;
    for i in 0..=n as i64 {
        for j in 0..=i {
            worst = worst.max((line.gtr(i, j) - gtr_c(&b.lam, i, j)).abs());
            worst = worst.max((line.les(j, i) - les_c(&b.lam, j, i)).abs());
            worst = worst.max((line.les(i, j) - les_c(&b.lam, i, j)).abs());
        }
        for m in 0..=40 {
            worst = worst.max((line.tv(i, m) - tv_c(&b.lam, i, m)).abs());
            worst = worst.max((line.vt(m, i) - super::super::vt_c(&b.lam, m, i)).abs());
        }
    }
    assert!(worst < 1e-11, "line read deviation {worst}");
    // separable form of the conjugated mixed component
    let terms = line.vt_nterms();
    for t in 0..=n {
        for m in 0..=40i64 {
            let mut acc = Complex::ZERO;
            for q in 0..terms {
                let (profile, factor) = line.vt_term(q);
                acc += factor[t] * profile[m as usize];
            }
            assert!(
                (acc - line.vt(m, t as i64)).abs() < 1e-12,
                "vt term {t} {m}"
            );
        }
    }
}
