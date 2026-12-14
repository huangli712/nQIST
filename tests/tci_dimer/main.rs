// Project : nQIST
// File    : tests/tci_dimer/main.rs
// Purpose : the single-band dimer bench of the TCI solver, at the stage
//           of its scaffolding: the bath the solvers of nQIST take is
//           the closed form the TCI solver reads, and the frozen states
//           of those solvers stand against exact diagonalization, the
//           atomic limit up to the discretization.

mod fixture;

use fixture::{
    BETA, Case, Deviations, Frozen, Grid, bath, case, cases, channels, deviations, freeze,
    reference,
};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::weights::Integrator;
use nqist::hamilton::LocalHamiltonian;
use nqist::solver::Solver;
use nqist::tci::contour::{Branch, Element, OnPath, Path, Point, Stored};
use nqist::tci::integrand::{Coincident, Line, Pair, Skeleton, State, green, self_energy};

fn size(z: Complex) -> f64 {
    z.re.hypot(z.im)
}

/// Every name of a point of the contour, the two of each shared point
/// included.
fn names(path: &Path) -> Vec<Point> {
    let mut out = Vec::new();
    for branch in [Branch::Forward, Branch::Backward, Branch::Imaginary] {
        let top = if branch.is_real() {
            path.nt()
        } else {
            path.ntau()
        };
        for index in 0..=top {
            out.push(Point { branch, index });
        }
    }
    out
}

fn named(name: &str) -> Case {
    case(name).unwrap_or_else(|| panic!("no case of the name {name}"))
}

/// The largest deviation of the hybridization channels the solvers
/// take from the closed form of the bath, over both spins and every
/// name of a pair of points.
fn channel_gap(grid: &Grid, case: &Case) -> f64 {
    let path = grid.path();
    let points = names(&path);
    let closed = bath(case, grid);
    let taken = channels(grid, case);
    let mut worst = 0.0f64;
    for spin in 0..2 {
        let through = OnPath::new(&taken[spin].0, Element::SCALAR, path);
        let analytic = OnPath::new(&closed[spin], Element::SCALAR, path);
        for &z1 in &points {
            for &z2 in &points {
                worst = worst.max(size(through.value(z1, z2) - analytic.value(z1, z2)));
            }
        }
    }
    worst
}

#[test]
fn the_bath_the_solvers_take_is_the_closed_form() {
    // The channels are built through the Dyson equation, so what is
    // left is its quadrature error: it has to shrink with the step
    // (measured at h = 0.05 and h/2: 2.0e-11 and 4.2e-13 for `steady`,
    // 3.1e-11 and 6.6e-13 for `switch`, 6.3e-10 and 1.0e-11 for `two
    // bath`).
    let coarse = Grid::small();
    let fine = Grid {
        nt: 2 * coarse.nt,
        h: coarse.h / 2.0,
        ..coarse
    };
    for case in cases() {
        let at_h = channel_gap(&coarse, &case);
        let at_half = channel_gap(&fine, &case);
        println!(
            "{}: the channel the solvers take against the closed form: {at_h:e} at h, {at_half:e} at h/2",
            case.name
        );
        assert!(at_h < 1e-8, "{}: {at_h:e}", case.name);
        assert!(
            at_h == 0.0 || at_half < at_h / 4.0,
            "{}: not a quadrature error: {at_h:e} at h, {at_half:e} at h/2",
            case.name
        );
    }
}

#[test]
fn the_atomic_case_is_exact_up_to_the_discretization() {
    let atomic = named("atomic");
    let run = |grid: Grid| -> Deviations {
        let frozen = freeze(&atomic, &grid, Solver::Ppsc, 1, &grid.steps());
        let reference = reference(&atomic, &grid);
        deviations(&frozen, &reference)
    };
    // The Matsubara component carries the quadrature error of the
    // Matsubara grid alone: it shrinks with `ntau` and not with the
    // step (measured: 8.6e-7, 1.9e-8 and 3.8e-10; 1.5e-7 on the
    // real-time rows at each of the three).
    let mut previous = f64::INFINITY;
    let mut finest_matsubara = 0.0f64;
    for ntau in [64usize, 128, 256] {
        let grid = Grid {
            ntau,
            ..Grid::small()
        };
        let d = run(grid);
        println!("atomic, NCA at ntau = {ntau}, h = {}: {d:?}", grid.h);
        assert!(
            d.matsubara < 1e-5 && d.matsubara < previous / 4.0,
            "ntau = {ntau}: {d:?}"
        );
        previous = d.matsubara;
        finest_matsubara = d.matsubara;
    }
    assert!(finest_matsubara < 1e-8, "{finest_matsubara:e}");
    // The real-time rows carry the start-up error of the real-time
    // propagation: it shrinks with the step and not with `ntau`
    // (measured: 1.5e-7, 2.6e-9 and 4.2e-11; 3.8e-10 on the Matsubara
    // component at each of the three).
    let (mut previous, mut previous_drift) = (f64::INFINITY, f64::INFINITY);
    let mut finest_realtime = 0.0f64;
    for k in [1usize, 2, 4] {
        let grid = Grid {
            nt: 16 * k,
            ntau: 256,
            h: 0.05 / k as f64,
            ..Grid::small()
        };
        let d = run(grid);
        println!(
            "atomic, NCA at ntau = 256, nt = {}, h = {}: {d:?}",
            grid.nt, grid.h
        );
        assert!(
            d.realtime < 1e-5 && d.realtime < previous / 4.0,
            "h = {}: {d:?}",
            grid.h
        );
        assert!(
            d.drift < 1e-9 && d.drift < previous_drift / 4.0,
            "h = {}: {d:?}",
            grid.h
        );
        previous = d.realtime;
        previous_drift = d.drift;
        finest_realtime = d.realtime;
    }
    assert!(finest_realtime < 1e-8, "{finest_realtime:e}");
}

#[test]
fn the_dimer_cases_stand_against_the_exact_references() {
    let grid = Grid::small();
    // Measured (OCA): the Matsubara deviation 2.2e-3, 2.2e-3 and
    // 2.7e-3, the real-time one 5.1e-3, 6.4e-3 and 6.7e-3, the drift of
    // the unquenched cases 1.3e-7 and 2.8e-7.
    for name in ["steady", "switch", "two bath"] {
        let case = named(name);
        let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
        let reference = reference(&case, &grid);
        let d = deviations(&frozen, &reference);
        println!("{name}, OCA after {} iterations: {d:?}", frozen.iterations);
        assert!(d.matsubara < 1e-2, "{name}: {d:?}");
        assert!(d.realtime < 2e-2, "{name}: {d:?}");
        if case.u[0] == case.u[1] {
            assert!(d.drift < 1e-5, "{name}: {d:?}");
        }
    }
}

#[test]
fn the_coupling_switch_reaches_the_solver() {
    // The quenched couplings of `switch` change the state the solver
    // reaches: the same quench with the couplings kept gives another
    // doublon occupancy at the last step (measured with NCA: 0.0167
    // against 0.0117).
    let grid = Grid::small();
    let switch = named("switch");
    let mut kept = switch.clone();
    for levels in &mut kept.levels {
        for level in levels.iter_mut() {
            level.v_final = level.v_initial;
        }
    }
    let switched = freeze(&switch, &grid, Solver::Ppsc, 1, &[]);
    let unchanged = freeze(&kept, &grid, Solver::Ppsc, 1, &[]);
    let (a, b) = (
        switched.observables[grid.nt].docc,
        unchanged.observables[grid.nt].docc,
    );
    println!("doublon occupancy at the last step, NCA: switched {a:?}, kept {b:?}");
    assert!((a - b).abs() > 0.1 * b.abs(), "switched {a:?}, kept {b:?}");
}

#[test]
fn the_frozen_state_carries_its_inputs() {
    let grid = Grid::small();
    let case = named("two bath");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 1, &[]);
    assert_eq!(frozen.case, case);
    assert_eq!(frozen.grid, grid);
    assert!(matches!(frozen.solver, Solver::Ppsc) && frozen.order == 1);
    // the single-band impurity with spin-resolved sectors: empty, up,
    // down and doubly occupied
    assert_eq!(frozen.hs.ns(), 4);
    assert_eq!((frozen.pp_g.len(), frozen.pp_sigma.len()), (4, 4));
    assert!(frozen.pp_mu.is_finite());
    for spin in 0..2 {
        let levels: Vec<_> = frozen.bath[spin].levels().collect();
        assert_eq!(levels, case.levels[spin]);
    }
    let LocalHamiltonian::SingleBand { u, .. } = &frozen.ham else {
        panic!("the bench runs the single-band Hamiltonian");
    };
    assert_eq!(u.len(), grid.nt + 2);
    assert_eq!(frozen.matsubara.len(), 2);
    assert!(frozen.iterations >= 2);
}

/// The frozen states of `Solver::Xca` at the orders `orders` against
/// the exact references of the cases `names`: within the budgets of
/// the orders, and each order closer to the reference than the one
/// before.
fn check_xca(names: &[&str], orders: &[usize]) {
    let grid = Grid::small();
    for name in names {
        let case = named(name);
        let reference = reference(&case, &grid);
        let mut previous = f64::INFINITY;
        for &order in orders {
            let frozen = freeze(&case, &grid, Solver::Xca, order, &grid.steps());
            let d = deviations(&frozen, &reference);
            println!(
                "{name}, XCA order {order}, {} iterations: {d:?}",
                frozen.iterations
            );
            let (matsubara, realtime) = match order {
                1 => (5e-2, 1e-1),
                2 => (1e-2, 2e-2),
                _ => (1e-3, 5e-3),
            };
            assert!(
                d.matsubara < matsubara && d.realtime < realtime && d.realtime < previous / 4.0,
                "{name}, order {order}: {d:?}"
            );
            previous = d.realtime;
            if case.u[0] == case.u[1] {
                assert!(d.drift < 1e-5, "{name}, order {order}: {d:?}");
            }
        }
    }
}

#[test]
fn the_low_xca_orders_stand_against_the_exact_references() {
    // Measured (release) against ED on `steady`: the order 1 `2.3e-2`
    // and `4.0e-2`, the order 2 `2.2e-3` and `5.1e-3`; the order 2
    // agrees with the native OCA to `2e-7`.
    check_xca(&["steady"], &[1, 2]);
}

#[test]
#[ignore = "release: the chain evaluator of the order 3 at every real-time step, 10 s; registered in scripts/heavy_gates.list"]
fn the_xca_series_through_order3_stands_against_the_exact_references() {
    // Measured (release) against ED, the real-time rows: `steady`
    // `4.0e-2`, `5.1e-3`, `8.4e-4`; `switch` `5.6e-2`, `6.4e-3`,
    // `9.0e-4`.
    check_xca(&["steady", "switch"], &[1, 2, 3]);
}

/// The hybridization lines of the two spins and the state of a frozen
/// run, as the integrand reads them.
fn primitive(frozen: &Frozen) -> (Vec<Line<'_>>, State<'_>) {
    let hs = &frozen.hs;
    let lines = (0..2)
        .map(|spin| Line {
            bath: &frozen.bath[spin],
            ann: hs.flavor(0, spin, false),
            cre: hs.flavor(0, spin, true),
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

/// The self-energy of the sector `ss` in the primitive convention at
/// the chain start `z[0]` and the chain end `z[1]`: the skeletons of the
/// first order summed.
fn first_order(
    skeletons: &[Skeleton<'_>],
    ss: usize,
    state: &State<'_>,
    z: &[Point],
    tie: Coincident,
) -> Complex {
    skeletons
        .iter()
        .filter(|s| s.out == ss)
        .map(|s| s.value(state, z, tie).get(0, 0))
        .fold(Complex::ZERO, |sum, value| sum + value)
}

#[test]
fn the_first_order_integrand_is_the_native_self_energy() {
    // The first-order self-energy is a product without an integral, so
    // the value of its skeletons is the self-energy itself: on the
    // Matsubara axis and in the greater, the lesser and the left-mixing
    // component, up to the quadrature error of the channels the native
    // solver was fed (the first test of the bench). Two vertices at one
    // point take the order of their component: the lesser component at
    // equal times with the order of the greater one is off by 0.25.
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 1, &[]);
    let (lines, state) = primitive(&frozen);
    let skeletons = self_energy(&frozen.hs, &lines, 1);
    let real = |index: usize| Point {
        branch: Branch::Forward,
        index,
    };
    let imaginary = |index: usize| Point {
        branch: Branch::Imaginary,
        index,
    };
    let (mut worst, mut tied) = ([0.0f64; 4], 0.0f64);
    for ss in 0..frozen.hs.ns() {
        let sig: &dyn Stored = &frozen.pp_sigma[ss];
        for m in 0..=grid.ntau {
            let got = first_order(
                &skeletons,
                ss,
                &state,
                &[imaginary(0), imaginary(m)],
                Coincident::Later,
            );
            worst[0] = worst[0].max(size(got - Complex::I * sig.matsubara(Element::SCALAR, m)));
        }
        for n in 0..=grid.nt {
            for j in 0..=n {
                let got = first_order(
                    &skeletons,
                    ss,
                    &state,
                    &[real(j), real(n)],
                    Coincident::Later,
                );
                worst[1] = worst[1].max(size(got - sig.greater(Element::SCALAR, n, j)));
                let want = sig.lesser(Element::SCALAR, j, n);
                let got = first_order(
                    &skeletons,
                    ss,
                    &state,
                    &[real(n), real(j)],
                    Coincident::Earlier,
                );
                worst[2] = worst[2].max(size(got - want));
                if j == n {
                    let wrong = first_order(
                        &skeletons,
                        ss,
                        &state,
                        &[real(n), real(j)],
                        Coincident::Later,
                    );
                    tied = tied.max(size(wrong - want));
                }
            }
            for m in 0..=grid.ntau {
                let got = first_order(
                    &skeletons,
                    ss,
                    &state,
                    &[imaginary(m), real(n)],
                    Coincident::Earlier,
                );
                worst[3] = worst[3].max(size(got - sig.left(Element::SCALAR, n, m)));
            }
        }
    }
    println!(
        "the first-order integrand against the native self-energy: Matsubara {:.3e}, greater {:.3e}, lesser {:.3e}, left mixing {:.3e}; the lesser component at equal times with the order of the greater one {:.3e}",
        worst[0], worst[1], worst[2], worst[3], tied
    );
    for (which, worst) in ["Matsubara", "greater", "lesser", "left mixing"]
        .iter()
        .zip(worst)
    {
        assert!(worst < 1e-10, "{which}: {worst:e}");
    }
    assert!(tied > 0.1, "{tied:e}");
}

#[test]
fn the_second_order_integrand_integrates_to_the_native_self_energy() {
    // With `kt = 1` the Matsubara kernel of the native OCA is the plain
    // Gregory rule on every interval, and the weights of `Integrator`
    // are its weights: the ordered double integral of every
    // second-order skeleton is a weighted double sum of its values. In
    // the primitive convention every bath line and every propagator
    // carries an `i`, `i^(3m - 1)` at the order `m`, where the stored
    // Matsubara component has the explicit `i^(3m - 2)`: `i` times the
    // stored component equals the first order plus the second one.
    let grid = Grid {
        kt: 1,
        ..Grid::small()
    };
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &[]);
    let (lines, state) = primitive(&frozen);
    let first = self_energy(&frozen.hs, &lines, 1);
    let second = self_energy(&frozen.hs, &lines, 2);
    let integ = Integrator::new(grid.kt as i64);
    let dtau = BETA / grid.ntau as f64;
    let imaginary = |index: usize| Point {
        branch: Branch::Imaginary,
        index,
    };
    // The Gregory integral over `0..=n` in the units of the grid: the
    // sum the native kernels evaluate.
    let gregory = |v: &[Complex]| {
        let n = v.len() - 1;
        (0..=n.max(integ.k as usize)).fold(Complex::ZERO, |sum, j| {
            sum + Complex::new(integ.giw.at(n, j), 0.0) * v[j]
        })
    };
    let (mut worst, mut alone) = (0.0f64, 0.0f64);
    for ss in 0..frozen.hs.ns() {
        let sig: &dyn Stored = &frozen.pp_sigma[ss];
        for m in 0..=grid.ntau {
            let one = first_order(
                &first,
                ss,
                &state,
                &[imaginary(0), imaginary(m)],
                Coincident::Later,
            );
            let mut two = Complex::ZERO;
            // The kernel of the native OCA starts at the first interval:
            // at `0` the second order contributes nothing.
            for s in second.iter().filter(|s| s.out == ss && m > 0) {
                let mut outer = vec![Complex::ZERO; m + 1];
                for (j, slot) in outer.iter_mut().enumerate().skip(1) {
                    let inner: Vec<Complex> = (0..=j)
                        .map(|l| {
                            s.value(
                                &state,
                                &[imaginary(0), imaginary(l), imaginary(j), imaginary(m)],
                                Coincident::Later,
                            )
                            .get(0, 0)
                        })
                        .collect();
                    *slot = gregory(&inner);
                }
                two += Complex::new(dtau * dtau, 0.0) * gregory(&outer);
            }
            let want = Complex::I * sig.matsubara(Element::SCALAR, m);
            worst = worst.max(size(one + two - want));
            alone = alone.max(size(one - want));
        }
    }
    println!(
        "the second-order integrand against the native self-energy of the second-order run: {:.3e}; the first order alone {:.3e}",
        worst, alone
    );
    assert!(worst < 1e-10, "{worst:e}");
    assert!(alone > 1e-4, "{alone:e}");
}

#[test]
fn the_first_order_loop_is_the_native_green() {
    // The loop without a bath line is the closure of the native NCA
    // Green's function: its value is the Green's function of the
    // first-order run in the primitive convention on every point of the
    // grids, `i G^M` on the imaginary axis included.
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 1, &grid.steps());
    let (lines, state) = primitive(&frozen);
    let pairs: Vec<Pair> = (0..2)
        .map(|spin| Pair {
            ann: frozen.hs.flavor(0, spin, false),
            cre: frozen.hs.flavor(0, spin, true),
        })
        .collect();
    let loops = green(&frozen.hs, &pairs, &lines, 1);
    let value = |spin: usize, z: &[Point], tie: Coincident| {
        loops
            .iter()
            .filter(|ring| ring.vertex == spin)
            .map(|ring| ring.value(&state, z, tie))
            .fold(Complex::ZERO, |sum, value| sum + value)
    };
    let real = |index: usize| Point {
        branch: Branch::Forward,
        index,
    };
    let imaginary = |index: usize| Point {
        branch: Branch::Imaginary,
        index,
    };
    // the Matsubara component; the greater and the lesser one off the
    // diagonal, on it the lesser one and the anticommutator the greater
    // one obeys
    let mut worst = [0.0f64; 5];
    // the lesser component read with the order of the greater one
    let mut wrong = 0.0f64;
    for spin in 0..2 {
        for m in 0..=grid.ntau {
            let got = value(spin, &[imaginary(0), imaginary(m)], Coincident::Later);
            let want = Complex::I * Complex::new(frozen.matsubara[spin][m], 0.0);
            worst[0] = worst[0].max(size(got - want));
        }
        for k in 0..frozen.green[spin].rows() {
            let n = frozen.green[spin].step(k);
            for j in 0..n {
                let ret = frozen.green[spin].ret(k)[j];
                let less = frozen.green[spin].less(k)[j];
                // `G^>(n, j) = G^R(n, j) - G^<(j, n)^*`: the way the
                // greater component is reconstructed from the stored
                // ones off the diagonal
                let greater = ret - less.conj();
                worst[1] = worst[1].max(size(value(spin, &[real(j), real(n)], Coincident::Later) - greater));
                worst[3] = worst[3].max(size(value(spin, &[real(n), real(j)], Coincident::Later) - less));
                wrong = wrong.max(size(value(spin, &[real(j), real(n)], Coincident::Later) - less));
            }
            // on the diagonal `G^<` is the loop read with the order of the
            // lesser component and `G^> = G^< - i`, the equal-time
            // anticommutator: the sector weights of the frozen state sum
            // to one up to its normalization noise, `2e-7` here. The
            // `G^R(t, t)` the solver stores is not `-i` to that order
            // either, so the greater component is not compared with it.
            let less = frozen.green[spin].less(k)[n];
            let earlier = value(spin, &[real(n), real(n)], Coincident::Earlier);
            let later = value(spin, &[real(n), real(n)], Coincident::Later);
            worst[2] = worst[2].max(size(later - earlier + Complex::I));
            worst[4] = worst[4].max(size(earlier - less));
            wrong = wrong.max(size(earlier - frozen.green[spin].ret(k)[n] - less));
        }
    }
    println!(
        "the first-order loop against the native Green's function: Matsubara {:.3e}, greater {:.3e}, lesser {:.3e}, lesser at equal times {:.3e}, the equal-time anticommutator {:.3e}; the lesser component read with the order of the greater one {:.3e}",
        worst[0], worst[1], worst[3], worst[4], worst[2], wrong
    );
    assert!(
        worst[0] < 1e-12,
        "the first-order loop is the Matsubara component of the first-order run: {worst:?}"
    );
    assert!(
        worst[1] < 1e-11 && worst[3] < 1e-11 && worst[4] < 1e-11,
        "the first-order loop is the greater and the lesser component of the first-order run: {worst:?}"
    );
    assert!(
        worst[2] < 1e-6,
        "the equal-time anticommutator: the sector weights of the frozen state sum to one: {worst:?}"
    );
    assert!(
        wrong > 0.1,
        "the lesser component is not the loop read with the order of the greater one: {wrong:e}"
    );
}

#[test]
fn the_second_order_loop_integrates_to_the_native_green() {
    // With one integration point per interval the native kernel of the
    // one-line vertex correction is a plain Gregory double sum over the
    // rectangle `i1 in [0, m]`, `i2 in [m, nmax]` of the Matsubara
    // axis, computed for `1 <= m <= nmax - 1`. The loop of the second
    // order summed the same way is that correction: the first-order
    // loop plus it is the Green's function of the second-order run.
    let grid = Grid {
        kt: 1,
        ..Grid::small()
    };
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &[]);
    let (lines, state) = primitive(&frozen);
    let pairs: Vec<Pair> = (0..2)
        .map(|spin| Pair {
            ann: frozen.hs.flavor(0, spin, false),
            cre: frozen.hs.flavor(0, spin, true),
        })
        .collect();
    let first = green(&frozen.hs, &pairs, &lines, 1);
    let second = green(&frozen.hs, &pairs, &lines, 2);
    let (ntau, kt) = (grid.ntau, grid.kt);
    let integ = Integrator::new(kt as i64);
    let gregory = |v: &[Complex]| {
        let n = v.len() - 1;
        (0..=n.max(integ.k as usize)).fold(Complex::ZERO, |sum, j| {
            sum + Complex::new(integ.giw.at(n, j), 0.0) * v[j]
        })
    };
    let step2 = Complex::new((BETA / ntau as f64).powi(2), 0.0);
    let imaginary = |index: usize| Point {
        branch: Branch::Imaginary,
        index,
    };
    let (mut worst, mut alone, mut size2) = (0.0f64, 0.0f64, 0.0f64);
    for spin in 0..2 {
        for m in 0..=ntau {
            let one = first
                .iter()
                .filter(|ring| ring.vertex == spin)
                .map(|ring| ring.value(&state, &[imaginary(0), imaginary(m)], Coincident::Later))
                .fold(Complex::ZERO, |sum, value| sum + value);
            let mut two = Complex::ZERO;
            // the rectangle of the native kernel: the vertex in front of
            // `v_p` runs over `[0, m]`, the one behind it over `[m, nmax]`
            if m > 0 && m < ntau {
                for ring in second.iter().filter(|ring| ring.vertex == spin) {
                    let n = ring.ops.len();
                    assert_eq!(ring.p, 2, "the bath line joins the two arcs behind the external pair");
                    let before: Vec<usize> = (1..ring.p).collect();
                    let behind: Vec<usize> = (ring.p + 1..n).collect();
                    assert_eq!(
                        (n, before.as_slice(), behind.as_slice()),
                        (4, &[1usize][..], &[3usize][..]),
                        "the one-line vertex correction has one vertex on each arc"
                    );
                    let mut outer = vec![Complex::ZERO; m + 1];
                    for (i1, slot) in outer.iter_mut().enumerate() {
                        let mut inner = vec![Complex::ZERO; ntau - m + 1];
                        for (x, slot) in inner.iter_mut().enumerate() {
                            let mut z = [imaginary(0); 4];
                            z[ring.p] = imaginary(m);
                            z[before[0]] = imaginary(i1);
                            z[behind[0]] = imaginary(m + x);
                            *slot = ring.value(&state, &z, Coincident::Later);
                        }
                        *slot = gregory(&inner);
                    }
                    two += step2 * gregory(&outer);
                }
            }
            let want = Complex::I * Complex::new(frozen.matsubara[spin][m], 0.0);
            worst = worst.max(size(one + two - want));
            alone = alone.max(size(one - want));
            size2 = size2.max(size(two));
        }
    }
    println!(
        "the second-order loop against the native Green's function of the second-order run: {worst:.3e}; the first order alone {alone:.3e}, the second order alone {size2:.3e}"
    );
    assert!(
        worst < 1e-11,
        "the second-order loop integrates to the vertex correction of the native solver: {worst:e}"
    );
    assert!(
        alone > 1e-3 && size2 > 1e-3,
        "the second-order loop is not empty: alone {alone:e}, size {size2:e}"
    );
}
