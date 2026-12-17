// Project : nQIST
// File    : tests/tci_dimer/main.rs
// Purpose : the single-band dimer bench of the TCI solver, at the stage
//           of its scaffolding: the bath the solvers of nQIST take is
//           the closed form the TCI solver reads, and the frozen states
//           of those solvers stand against exact diagonalization, the
//           atomic limit up to the discretization.

mod fixture;
mod form_s;

use fixture::{
    BETA, Case, Deviations, Frozen, Grid, bath, case, cases, channels, deviations, equilibrium,
    freeze, reference,
};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::weights::Integrator;
use nqist::hamilton::LocalHamiltonian;
use nqist::solver::Solver;
use nqist::tci::contour::{Branch, Element, OnPath, Path, Point, Stored};
use nqist::tci::coords::Intervals;
use nqist::tci::integrand::{Coincident, Line, Pair, Ring, Skeleton, State, green, self_energy};
use nqist::tci::interp::{Site, Smooth};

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

/// Every tuple of `n` points out of `some`, in lexicographic order.
fn tuples(some: &[Point], n: usize) -> Vec<Vec<Point>> {
    let mut out = vec![Vec::new()];
    for _ in 0..n {
        let mut longer = Vec::new();
        for tuple in &out {
            for &point in some {
                let mut next = tuple.clone();
                next.push(point);
                longer.push(next);
            }
        }
        out = longer;
    }
    out
}

#[test]
fn the_smooth_reading_is_the_grid_value_on_a_frozen_state() {
    // Read at the grid points through its interpolation, the integrand of
    // every skeleton and of every loop of the orders 1 and 2 is the value
    // at the grid points, to the last bit, with the propagators and the
    // bath of a frozen state: the real and the imaginary branches, the
    // points the branches share under both of their names, and both
    // orders of two vertices at one point.
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &[]);
    let (lines, state) = primitive(&frozen);
    let smooth = Smooth::new(state.path, 8);
    let site = |point: Point| Site {
        branch: point.branch,
        time: point.index as f64,
    };
    let some = [
        Point {
            branch: Branch::Forward,
            index: 3,
        },
        Point {
            branch: Branch::Forward,
            index: state.path.nt(),
        },
        Point {
            branch: Branch::Backward,
            index: 7,
        },
        Point {
            branch: Branch::Backward,
            index: 0,
        },
        Point {
            branch: Branch::Imaginary,
            index: 0,
        },
        Point {
            branch: Branch::Imaginary,
            index: 40,
        },
    ];
    let pairs: Vec<Pair> = (0..2)
        .map(|spin| Pair {
            ann: frozen.hs.flavor(0, spin, false),
            cre: frozen.hs.flavor(0, spin, true),
        })
        .collect();
    let (mut chains, mut loops) = (0usize, 0usize);
    let mut worst = 0.0f64;
    for tie in [Coincident::Later, Coincident::Earlier] {
        for order in [1, 2] {
            for skeleton in self_energy(&frozen.hs, &lines, order) {
                let dim = frozen.hs.sectors[skeleton.out].dim;
                for points in tuples(&some, skeleton.ops.len()) {
                    let sites: Vec<Site> = points.iter().map(|&point| site(point)).collect();
                    let value = skeleton.value(&state, &points, tie);
                    let read = skeleton.read(&state, &smooth, &sites, tie);
                    for row in 0..dim {
                        for col in 0..dim {
                            worst = worst.max(size(value.get(row, col) - read.get(row, col)));
                        }
                    }
                    chains += 1;
                }
            }
            for ring in green(&frozen.hs, &pairs, &lines, order) {
                for points in tuples(&some, ring.ops.len()) {
                    let sites: Vec<Site> = points.iter().map(|&point| site(point)).collect();
                    let value = ring.value(&state, &points, tie);
                    let read = ring.read(&state, &smooth, &sites, tie);
                    worst = worst.max(size(value - read));
                    loops += 1;
                }
            }
        }
    }
    println!(
        "the smooth reading at the grid points of {chains} skeletons and {loops} loops leaves the grid value by {worst:e}"
    );
    assert!(
        chains > 1000 && loops > 1000,
        "too few skeletons or loops were read: {chains} and {loops}"
    );
    assert_eq!(worst, 0.0, "the readings differ at the grid points");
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
                worst[1] = worst[1].max(size(
                    value(spin, &[real(j), real(n)], Coincident::Later) - greater,
                ));
                worst[3] = worst[3].max(size(
                    value(spin, &[real(n), real(j)], Coincident::Later) - less,
                ));
                wrong = wrong.max(size(
                    value(spin, &[real(j), real(n)], Coincident::Later) - less,
                ));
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
                    assert_eq!(
                        ring.p, 2,
                        "the bath line joins the two arcs behind the external pair"
                    );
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

/// The nested Gregory integral of the loops on the imaginary axis, in
/// the units of the grid.
struct MatsubaraAxis<'s, 'a> {
    state: &'s State<'a>,
    integ: &'s Integrator,
    ntau: usize,
    /// The Matsubara point of the vertex annihilation.
    m: usize,
    /// The points of the vertices of the loop being integrated.
    z: Vec<Point>,
}

impl<'s, 'a> MatsubaraAxis<'s, 'a> {
    /// The integral of `ring`, its vertex creation at `0` and its vertex
    /// annihilation at `m`: the positions in front of `v_p` run, in the
    /// order of the positions, over `0..=m`, the ones behind it over
    /// `m..=ntau`. An interval without length contributes nothing.
    fn integral(&mut self, ring: &Ring<'_>) -> Complex {
        let n = ring.ops.len();
        self.z = vec![
            Point {
                branch: Branch::Imaginary,
                index: 0,
            };
            n
        ];
        self.z[ring.p] = Point {
            branch: Branch::Imaginary,
            index: self.m,
        };
        let positions: Vec<usize> = (1..n).filter(|&w| w != ring.p).collect();
        self.nested(ring, &positions, 0, 0, self.m)
    }

    /// The integral from the position `positions[level]` on: the ones in
    /// front of `v_p` from `front` to `m`, the ones behind it from
    /// `behind` to `ntau`.
    fn nested(
        &mut self,
        ring: &Ring<'_>,
        positions: &[usize],
        level: usize,
        front: usize,
        behind: usize,
    ) -> Complex {
        let Some(&pos) = positions.get(level) else {
            return ring.value(self.state, &self.z, Coincident::Later);
        };
        let (lo, hi) = if pos < ring.p {
            (front, self.m)
        } else {
            (behind, self.ntau)
        };
        if hi == lo {
            return Complex::ZERO;
        }
        let mut total = Complex::ZERO;
        for x in lo..=hi {
            self.z[pos] = Point {
                branch: Branch::Imaginary,
                index: x,
            };
            let value = if pos < ring.p {
                self.nested(ring, positions, level + 1, x, behind)
            } else {
                self.nested(ring, positions, level + 1, front, x)
            };
            let weight = Complex::new(self.integ.giw.at(hi - lo, x - lo), 0.0);
            total += weight * value;
        }
        total
    }
}

#[test]
fn the_loop_series_is_the_green_function_of_xca() {
    // The Green's function of a run of `Solver::Xca` is the series of the
    // loops through the order of the run, on the propagators of that
    // run: with one integration point per interval the series summed
    // with the nested Gregory rule is that Green's function, at the third
    // order too, where no native kernel is left to compare with. The two
    // sides are independent evaluations of the same skeletons, the
    // engine of XCA and the loops here. The case without interaction
    // keeps the quadrature error of the sums small, and XCA needs
    // `ntau >= beta w_max = 50` for its basis. The loops of the third
    // order take `(m + 1)^4 / 24` values per point of the axis, so a few
    // points stand for it; the endpoints are left out: the engine takes
    // another equal-time value there than the propagators do. Measured
    // (release): `2.0e-10` at the first order; `1.8e-6` at the second
    // one, `2.1e-2` without its loops and `4.3e-2` with them at the other
    // sign; `2.1e-6` at the third one, `8.9e-4` without its loops and
    // `1.8e-3` with them at the other sign.
    let grid = Grid {
        ntau: 64,
        kt: 1,
        ..Grid::small()
    };
    let points = [6usize, 14, 24, 34, 44];
    let case = named("free");
    let reference = reference(&case, &grid);
    let integ = Integrator::new(grid.kt as i64);
    let dtau = BETA / grid.ntau as f64;
    // per order of the run: the worst deviation of the series through
    // that order from the Green's function of the run
    let mut hit = [0.0f64; 3];
    // the one of the series without the loops of the order of the run
    let mut short = [0.0f64; 3];
    // the one of the series with the loops of the order of the run at
    // the other sign
    let mut wrong = [0.0f64; 3];
    for order in 1..=3 {
        let frozen = equilibrium(&case, &grid, Solver::Xca, order);
        let d = deviations(&frozen, &reference);
        println!(
            "free, XCA order {order}, {} iterations, against ED: {d:?}",
            frozen.iterations
        );
        let (lines, state) = primitive(&frozen);
        let pairs: Vec<Pair> = (0..2)
            .map(|spin| Pair {
                ann: frozen.hs.flavor(0, spin, false),
                cre: frozen.hs.flavor(0, spin, true),
            })
            .collect();
        let orders: Vec<Vec<Ring<'_>>> = (1..=order)
            .map(|k| green(&frozen.hs, &pairs, &lines, k))
            .collect();
        for spin in 0..2 {
            for m in points {
                let want = Complex::I * Complex::new(frozen.matsubara[spin][m], 0.0);
                let mut axis = MatsubaraAxis {
                    state: &state,
                    integ: &integ,
                    ntau: grid.ntau,
                    m,
                    z: Vec::new(),
                };
                let mut series = Complex::ZERO;
                for (k, loops) in orders.iter().enumerate() {
                    // the loops of the order `k + 1` have `2k` vertices
                    // to integrate over
                    let step = Complex::new(dtau.powi((2 * k) as i32), 0.0);
                    let term = loops
                        .iter()
                        .filter(|ring| ring.vertex == spin)
                        .map(|ring| step * axis.integral(ring))
                        .fold(Complex::ZERO, |sum, value| sum + value);
                    if k + 1 == order {
                        short[order - 1] = short[order - 1].max(size(series - want));
                        wrong[order - 1] = wrong[order - 1].max(size(series - term - want));
                    }
                    series += term;
                }
                hit[order - 1] = hit[order - 1].max(size(series - want));
            }
        }
        if order == 1 {
            println!(
                "free, XCA order 1: the loop series through the order against the Green's function of the run {:.3e}",
                hit[0]
            );
        } else {
            println!(
                "free, XCA order {order}: the loop series through the order against the Green's function of the run {:.3e}; without the loops of that order {:.3e}; with them at the other sign {:.3e}",
                hit[order - 1],
                short[order - 1],
                wrong[order - 1]
            );
        }
    }
    assert!(
        hit[0] < 1e-8 && hit[1] < 1e-4 && hit[2] < 1e-4,
        "the loop series is not the Green's function of the runs: {hit:?}"
    );
    assert!(
        hit[1] < short[1] / 100.0 && hit[2] < short[2] / 100.0,
        "the loops of an order bring the series to the Green's function of the run: with {hit:?}, without {short:?}"
    );
    assert!(
        wrong[1] > short[1] && wrong[2] > short[2],
        "the loops of an order at the other sign: {wrong:?} against {short:?}"
    );
}

/// The weights of the nested Gregory integral of the ordered vertices at
/// the positions `x` between the positions `a` and `b`, in the units of
/// the grid, as the nested integral of the loops applies them: every
/// vertex runs from its predecessor to `b`, and a vertex whose
/// predecessor sits at `b` has no interval and contributes nothing.
fn nested_weights(integ: &Integrator, x: &[usize], a: usize, b: usize) -> f64 {
    let (mut weight, mut previous) = (1.0f64, a);
    for &position in x {
        if previous == b {
            return 0.0;
        }
        weight *= integ.giw.at(b - previous, position - previous);
        previous = position;
    }
    weight
}

#[test]
fn the_interval_view_enumerates_the_configurations_of_the_native_sum() {
    // The inner vertices of a second-order chain on the imaginary axis
    // between `0` and `m` are the configurations of one block of the
    // interval view on that stretch of the contour. Taken through the
    // coordinates of the box and through the iteration of the block,
    // weighed with the Gregory weights of the native kernel (the test of
    // the second-order integrand), they give the double sum taken
    // directly over the ordered pairs, and with the first order the
    // self-energy of the frozen run.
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
    let measure = Complex::new((BETA / grid.ntau as f64).powi(2), 0.0);
    let path = grid.path();
    let position = |index: usize| {
        path.order(Point {
            branch: Branch::Imaginary,
            index,
        })
    };
    let imaginary = |index: usize| Point {
        branch: Branch::Imaginary,
        index,
    };
    let value = |s: &Skeleton<'_>, x1: usize, x2: usize, m: usize| {
        s.value(
            &state,
            &[imaginary(0), imaginary(x1), imaginary(x2), imaginary(m)],
            Coincident::Later,
        )
        .get(0, 0)
    };
    // the Gregory weights of the native kernel: the chain-earlier inner
    // vertex from `0` up to the chain-later one, that one from the first
    // interval up to `m`
    let weights = |x1: usize, x2: usize, m: usize| {
        Complex::new(integ.giw.at(m, x2) * integ.giw.at(x2, x1), 0.0)
    };
    let (mut worst, mut native, mut refused) = (0.0f64, 0.0f64, 0usize);
    for ss in 0..frozen.hs.ns() {
        let sig: &dyn Stored = &frozen.pp_sigma[ss];
        for m in 1..=grid.ntau {
            let skeletons: Vec<&Skeleton<'_>> = second.iter().filter(|s| s.out == ss).collect();
            let mut direct = Complex::ZERO;
            for s in &skeletons {
                for x2 in 1..=m {
                    for x1 in 0..=x2 {
                        direct += weights(x1, x2, m) * value(s, x1, x2, m);
                    }
                }
            }
            let blocks = Intervals::blocks_within(path, 2, imaginary(0), imaginary(m));
            assert_eq!(
                blocks.len(),
                1,
                "the stretch 0..={m} lies on the imaginary axis"
            );
            let block = &blocks[0];
            // through the coordinates of the box: the tuples off the
            // block have no points
            let mut through = Complex::ZERO;
            for first_coordinate in 0..block.shape()[0] {
                for second_coordinate in 0..block.shape()[1] {
                    let points = block.points(&[first_coordinate, second_coordinate]);
                    let Some(points) = points else {
                        refused += 1;
                        continue;
                    };
                    if points[1].index == 0 {
                        continue;
                    }
                    for s in &skeletons {
                        through += weights(points[0].index, points[1].index, m)
                            * value(s, points[0].index, points[1].index, m);
                    }
                }
            }
            // through the iteration of the block
            let mut iterated = Complex::ZERO;
            block.each(|at| {
                let (x1, x2) = (at[0] - position(0), at[1] - position(0));
                if x2 > 0 {
                    for s in &skeletons {
                        iterated += weights(x1, x2, m) * value(s, x1, x2, m);
                    }
                }
            });
            worst = worst
                .max(size(through - direct))
                .max(size(iterated - direct));
            let one = first_order(
                &first,
                ss,
                &state,
                &[imaginary(0), imaginary(m)],
                Coincident::Later,
            );
            native = native.max(size(
                one + measure * iterated - Complex::I * sig.matsubara(Element::SCALAR, m),
            ));
        }
    }
    println!(
        "the interval view of the second-order chains against the double sum over the ordered pairs {:.3e}, with the first order against the native self-energy {:.3e}; tuples of the boxes off their block {}",
        worst, native, refused
    );
    assert!(worst < 1e-13, "{worst:e}");
    assert!(native < 1e-10, "{native:e}");
    assert!(refused > 0);
}

#[test]
fn the_interval_view_integrates_the_loops_like_the_nested_sum() {
    // The loops of the orders 2 and 3 on the imaginary axis: the vertices
    // in front of the vertex annihilation are the configurations of one
    // block of the interval view on the stretch from `0` to `m`, the ones
    // behind it those of one block on the stretch from `m` to `ntau`.
    // Weighed with the weights of the nested Gregory integral, they give
    // that integral of every loop (the test of the loop series of XCA).
    let grid = Grid {
        nt: 2,
        ntau: 12,
        kt: 1,
        ..Grid::small()
    };
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &[]);
    let (lines, state) = primitive(&frozen);
    let hs = &frozen.hs;
    let pairs = [Pair {
        ann: hs.flavor(0, 0, false),
        cre: hs.flavor(0, 0, true),
    }];
    let integ = Integrator::new(grid.kt as i64);
    let path = grid.path();
    let position = |index: usize| {
        path.order(Point {
            branch: Branch::Imaginary,
            index,
        })
    };
    let imaginary = |index: usize| Point {
        branch: Branch::Imaginary,
        index,
    };
    let mut worst = 0.0f64;
    for order in [2, 3] {
        for ring in green(hs, &pairs, &lines, order) {
            let n = ring.ops.len();
            for m in [0, 1, 4, 6, 9, grid.ntau] {
                let front = Intervals::blocks_within(path, ring.p - 1, imaginary(0), imaginary(m));
                let behind = Intervals::blocks_within(
                    path,
                    n - 1 - ring.p,
                    imaginary(m),
                    imaginary(grid.ntau),
                );
                assert_eq!(
                    front.len(),
                    1,
                    "the stretch 0..={m} lies on the imaginary axis"
                );
                assert_eq!(
                    behind.len(),
                    1,
                    "the stretch {m}..={} lies on the imaginary axis",
                    grid.ntau
                );
                let mut z = vec![imaginary(0); n];
                z[ring.p] = imaginary(m);
                let mut flat = Complex::ZERO;
                front[0].each(|before| {
                    behind[0].each(|after| {
                        for (w, &at) in (1..ring.p).zip(before) {
                            z[w] = imaginary(at - position(0));
                        }
                        for (w, &at) in (ring.p + 1..n).zip(after) {
                            z[w] = imaginary(at - position(0));
                        }
                        let weight = nested_weights(&integ, before, position(0), position(m))
                            * nested_weights(&integ, after, position(m), position(grid.ntau));
                        flat +=
                            Complex::new(weight, 0.0) * ring.value(&state, &z, Coincident::Later);
                    });
                });
                let mut axis = MatsubaraAxis {
                    state: &state,
                    integ: &integ,
                    ntau: grid.ntau,
                    m,
                    z: Vec::new(),
                };
                worst = worst.max(size(flat - axis.integral(&ring)));
            }
        }
    }
    println!(
        "the interval view of the loops of the orders 2 and 3 against their nested integral: {:.3e}",
        worst
    );
    assert!(worst < 1e-11, "{worst:e}");
}

#[test]
fn the_matsubara_self_energy_is_the_one_of_the_xca_engine() {
    // The Matsubara self-energy of the chains on the propagators of a
    // frozen XCA state, the product of the first order and the integrals
    // of the orders 2 and 3 on the unit cube, is the self-energy the XCA
    // engine wrote back into the state, to the accuracy of both
    // discretizations. The states of the orders 1, 2 and 3 are frozen
    // separately, so every order is compared on its own propagators: the
    // first independent reference of the chains of the third order.
    let grid = Grid {
        kt: 1,
        ..Grid::small()
    };
    let case = named("steady");
    let order = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    let (mut worst, mut largest) = ([0.0f64; 3], [0.0f64; 3]);
    for level in 1..=3usize {
        let frozen = equilibrium(&case, &grid, Solver::Xca, level);
        let (lines, state) = primitive(&frozen);
        // The third order costs a four-dimensional interpolation per
        // point: three points at a looser tolerance, against every point
        // of the list at the tolerance 1e-8 for the first two orders.
        let (points, tolerance): (&[usize], f64) = if level == 3 {
            (&[1, 16, 63], 1e-4)
        } else {
            (&[1, 2, 4, 8, 16, 32, 60, 62, 63], 1e-8)
        };
        let sigma = nqist::tci::sigma::Sigma {
            state: &state,
            lines: &lines,
            reader: Smooth::new(state.path, 16),
            options: nqist::tci::forms::FormOptions {
                sites: 32,
                tolerance,
                search: nqist::tci::PivotSearch::BlockRook,
                checks: 200,
                seed: 0x5EED_0003,
            },
            steps: (BETA / grid.ntau as f64, grid.h),
            weights: nqist::tci::weights::Weights::new(grid.kt, grid.nt.max(grid.ntau)),
            layer: 4,
        };
        for s in 0..frozen.hs.ns() {
            let stored: &dyn Stored = &frozen.pp_sigma[s];
            for &m in points {
                let want = stored.matsubara(Element::SCALAR, m);
                let got = sigma.matsubara(s, order(level), m).unwrap().get(0, 0);
                largest[level - 1] = largest[level - 1].max(size(want));
                worst[level - 1] = worst[level - 1].max(size(got - want));
                if level == 3 {
                    println!(
                        "the third order, sector {s}, the point {m}: the chains {got}, the engine {want}"
                    );
                }
            }
        }
    }
    for level in 1..=3usize {
        println!(
            "the Matsubara self-energy of the order {level} against the XCA engine: {:.3e} absolute, {:.3e} relative to the largest {:.3e}",
            worst[level - 1],
            worst[level - 1] / largest[level - 1],
            largest[level - 1]
        );
    }
    // The first order is a product on the propagators of the state; the
    // other two are integrals against the quadrature of the engine, at
    // the tolerance of their interpolations.
    let limits = [1e-9, 1e-8, 1e-6];
    for level in 1..=3usize {
        let relative = worst[level - 1] / largest[level - 1];
        assert!(
            relative < limits[level - 1],
            "the order {level}: {relative:e}"
        );
    }
}

/// The self-energy on a frozen state of the dimer: the lines read through
/// the degree 16, the integrals on 64 nodes at the tolerance 1e-6, and
/// the rule of the grid within `layer` steps of the start of the real
/// axis and of the diagonal of the real times.
fn sigma_of<'a, 'p, 'l>(
    lines: &'a [Line<'l>],
    state: &'a State<'p>,
    grid: &Grid,
    layer: usize,
) -> nqist::tci::sigma::Sigma<'a, 'p, 'l> {
    nqist::tci::sigma::Sigma {
        state,
        lines,
        reader: Smooth::new(state.path, 16),
        options: nqist::tci::forms::FormOptions {
            sites: 64,
            tolerance: 1e-6,
            search: nqist::tci::PivotSearch::BlockRook,
            checks: 200,
            seed: 0x5EED_0004,
        },
        steps: (BETA / grid.ntau as f64, grid.h),
        weights: nqist::tci::weights::Weights::new(grid.kt, grid.nt.max(grid.ntau)),
        layer,
    }
}

#[test]
fn the_first_order_self_energy_is_the_native_one_on_every_component() {
    // Read through `Sigma`, the product of the first-order chains is the
    // greater, the lesser and the left-mixing component the native
    // solver of the order 1 stores, on every pair of points: to the
    // quadrature error of the channels it was fed (the first test of the
    // bench). The lesser component is the chain read against the
    // contour, two vertices at one point with the order of the lesser
    // one.
    // The state of the order 1 is frozen with the start-up window of the
    // default grid: there the product of the stored propagators is the
    // stored self-energy. With a window of one step the stored self-energy
    // leaves that product by up to 1e-4 (the first run of this test), the
    // start-up band of the solver.
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 1, &[]);
    let (lines, state) = primitive(&frozen);
    let sigma = sigma_of(&lines, &state, &grid, 4);
    let order = || std::num::NonZeroUsize::new(1).unwrap();
    let (mut greater, mut lesser, mut left) = (0.0f64, 0.0f64, 0.0f64);
    for s in 0..frozen.hs.ns() {
        let stored: &dyn Stored = &frozen.pp_sigma[s];
        for n in 0..=grid.nt {
            for j in 0..=n {
                greater = greater.max(size(
                    sigma.greater(s, order(), n, j).unwrap().get(0, 0)
                        - stored.greater(Element::SCALAR, n, j),
                ));
                lesser = lesser.max(size(
                    sigma.lesser(s, order(), n, j).unwrap().get(0, 0)
                        - stored.lesser(Element::SCALAR, j, n),
                ));
            }
            for m in 0..=grid.ntau {
                left = left.max(size(
                    sigma.left(s, order(), n, m).unwrap().get(0, 0)
                        - stored.left(Element::SCALAR, n, m),
                ));
            }
        }
    }
    println!(
        "the first-order self-energy through Sigma against the native one: the greater {greater:.3e}, the lesser {lesser:.3e}, the left mixing {left:.3e}"
    );
    assert!(
        greater < 1e-10 && lesser < 1e-10 && left < 1e-10,
        "the greater {greater:e}, the lesser {lesser:e}, the left mixing {left:e}"
    );
}

#[test]
fn the_second_order_self_energy_on_the_real_times_converges_with_the_grid() {
    // No kernel of the native real-time second order serves as the
    // reference: its start-up band keeps the propagators it stores from
    // being smooth, and the interpolation of a cube that reaches into
    // the band is not accurate. What is checked instead: on the
    // propagators of one frozen state the Form S integral away from the
    // band and the nested Gregory rule of the grid over the same
    // stretch are two discretizations of one integral, so their
    // difference shrinks by more than a factor of four when the step of
    // the grid is halved; and in the convention nQIST stores, the rule of
    // the grid is what the native solver stored to a few per cent on the fine grid.
    let case = named("steady");
    let small = Grid::small();
    let grids = [
        Grid { kt: 1, ..small },
        Grid {
            nt: 2 * small.nt,
            h: small.h / 2.0,
            kt: 1,
            ..small
        },
    ];
    let order = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    let mut gaps = Vec::new();
    let mut against_native = Vec::new();
    for grid in grids {
        let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &[]);
        let (lines, state) = primitive(&frozen);
        let far = sigma_of(&lines, &state, &grid, 4);
        let near = sigma_of(&lines, &state, &grid, grid.nt);
        let (n, m) = (grid.nt, grid.ntau / 2);
        for s in 0..frozen.hs.ns() {
            let stored: &dyn Stored = &frozen.pp_sigma[s];
            // The product of the first order is the same in every
            // discretization; the second order is what is left of it.
            let first = [
                far.greater(s, order(1), n, 0).unwrap().get(0, 0),
                far.left(s, order(1), n, m).unwrap().get(0, 0),
            ];
            let pairs = [
                (
                    "the greater component from the origin",
                    far.greater(s, order(2), n, 0).unwrap().get(0, 0),
                    near.greater(s, order(2), n, 0).unwrap().get(0, 0),
                    stored.greater(Element::SCALAR, n, 0),
                ),
                (
                    "the left-mixing component at half the axis",
                    far.left(s, order(2), n, m).unwrap().get(0, 0),
                    near.left(s, order(2), n, m).unwrap().get(0, 0),
                    stored.left(Element::SCALAR, n, m),
                ),
            ];
            for (k, (what, by_cube, on_grid, native)) in pairs.into_iter().enumerate() {
                let second = on_grid - first[k];
                let gap = size(by_cube - on_grid) / size(second);
                let native_second = native - first[k];
                let against = size(second - native_second) / size(native_second);
                println!(
                    "h = {:.4}, sector {s}, {what}: the first order {}; the second order by the cube {}, by the grid {}, as stored by the native solver {}; the cube against the grid {gap:.3e}, the grid against the native {against:.3e}",
                    grid.h,
                    first[k],
                    by_cube - first[k],
                    second,
                    native_second
                );
                gaps.push(gap);
                against_native.push(against);
            }
        }
    }
    // The first eight gaps belong to the coarse grid and the next eight
    // to the fine one, in the same order: the sectors 0 to 3, the
    // greater and the left-mixing component of each.
    for s in [0usize, 1] {
        for component in [0usize, 1] {
            let coarse = gaps[2 * s + component];
            let fine = gaps[8 + 2 * s + component];
            assert!(
                fine < coarse / 4.0,
                "sector {s}, component {component}: {fine:e} against {coarse:e}"
            );
            let against = against_native[8 + 2 * s + component];
            assert!(
                against < 0.05,
                "sector {s}, component {component} against the native solver: {against:e}"
            );
        }
    }
}

#[test]
fn the_components_nqist_stores_are_built_where_their_factors_are_measured() {
    // The factor that turns the chains of an order into the component
    // nQIST stores is measured against the native and the XCA kernels
    // up to the third order: on the Matsubara axis, and on the real
    // times by the rule of the grid and on the unit cube (the stretch of
    // sixteen steps here goes that way). Beyond what is measured the
    // answer is an error, never a guess. The third order on the unit
    // cube is not asked for here: it costs seconds per entry and has
    // its own gate.
    let grid = Grid {
        kt: 1,
        ..Grid::small()
    };
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 1, &[]);
    let (lines, state) = primitive(&frozen);
    let sigma = sigma_of(&lines, &state, &grid, 4);
    let order = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    let (n, m) = (grid.nt, grid.ntau / 2);
    assert!(sigma.matsubara(0, order(3), m).is_ok());
    assert!(sigma.lesser(0, order(2), n, 0).is_ok());
    for refused in [
        sigma.matsubara(0, order(4), m).map(|_| ()),
        sigma.greater(0, order(4), n, 0).map(|_| ()),
        sigma.left(0, order(4), n, m).map(|_| ()),
        sigma.lesser(0, order(4), n, 0).map(|_| ()),
    ] {
        assert!(
            matches!(refused, Err(nqist::tci::TciError::BadOptions(_))),
            "{refused:?}"
        );
    }
    // By the rule of the grid the third order on the real times is built.
    let on_the_grid = sigma_of(&lines, &state, &grid, grid.nt + 1);
    assert!(
        on_the_grid
            .greater(0, order(3), grid.nt, grid.nt - 1)
            .is_ok()
    );
}

#[test]
fn the_lesser_self_energy_of_the_second_order_is_the_native_one() {
    // From the second order on the stored lesser component is the chain
    // the long way round the contour, from `F(n)` through the backward
    // branch, the imaginary axis and the forward stretch up to `F(j)`:
    // the two vertices of the second order lie on either of the three
    // stretches, six ways, each with its factor. By the rule of the grid
    // the chains are the component the native solver stored, to the
    // discretization error of both, which shrinks with the step.
    let case = named("steady");
    let small = Grid::small();
    let grids = [
        Grid { kt: 1, ..small },
        Grid {
            nt: 2 * small.nt,
            h: small.h / 2.0,
            kt: 1,
            ..small
        },
    ];
    let order = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    let mut worst = Vec::new();
    for grid in grids {
        let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &[]);
        let (lines, state) = primitive(&frozen);
        let sigma = sigma_of(&lines, &state, &grid, grid.nt);
        let mut worst_here = 0.0f64;
        for s in 0..frozen.hs.ns() {
            let stored: &dyn Stored = &frozen.pp_sigma[s];
            for (j, n) in [
                (0, grid.nt),
                (grid.nt / 2, grid.nt),
                (grid.nt / 4, grid.nt / 2),
                (0, grid.nt / 2),
            ] {
                let first = sigma.lesser(s, order(1), n, j).unwrap().get(0, 0);
                let second = sigma.lesser(s, order(2), n, j).unwrap().get(0, 0) - first;
                let native = stored.lesser(Element::SCALAR, j, n) - first;
                worst_here = worst_here.max(size(second - native) / size(native));
            }
        }
        println!(
            "h = {:.4}: the lesser second order by the grid against the native one: {worst_here:.3e}",
            grid.h
        );
        worst.push(worst_here);
    }
    assert!(worst[1] < 0.01, "{worst:?}");
    assert!(worst[1] < worst[0] / 2.0, "{worst:?}");
}

/// The Green's functions of the two spins on a state, by the rule of the
/// grid.
fn green_of<'a, 'p, 'l>(
    lines: &'a [Line<'l>],
    state: &'a State<'p>,
    grid: &Grid,
) -> nqist::tci::green::Green<'a, 'p, 'l> {
    nqist::tci::green::Green {
        state,
        lines,
        pairs: (0..2)
            .map(|spin| Pair {
                ann: state.hs.flavor(0, spin, false),
                cre: state.hs.flavor(0, spin, true),
            })
            .collect(),
        // The weights of the rule of the grid, the window of the solver,
        // and the rows of the reference kernel over the short intervals.
        weights: nqist::tci::weights::Weights::new(grid.kt, grid.nt.max(grid.ntau)),
        start: nqist::tci::weights::StartUp::new(grid.kt),
        steps: (BETA / grid.ntau as f64, grid.h),
    }
}

/// The equilibrium loop of the chains at the order `order` against the
/// states of the native solver and of the XCA engine at the same order:
/// the number of its iterations, the worst deviation of its Green's
/// function on the Matsubara axis from either, and the worst distance
/// between those two states themselves.
fn relaxed(
    case: &Case,
    grid: &Grid,
    order: usize,
    options: nqist::tci::forms::FormOptions,
    tolerance: f64,
) -> (usize, f64, f64, f64) {
    let native = equilibrium(case, grid, Solver::Ppsc, order);
    let engine = equilibrium(case, grid, Solver::Xca, order);
    let baths = bath(case, grid);
    let mut run = nqist::solver::ImpuritySolver::with_solver(
        grid.nt,
        grid.ntau,
        BETA,
        grid.h,
        grid.kt,
        Solver::Ppsc,
        order,
        native.hs.clone(),
        fixture::hamiltonian(case, grid.nt),
    );
    run.solve_atomic();
    let lines: Vec<Line<'_>> = (0..2)
        .map(|spin| Line {
            bath: &baths[spin],
            ann: native.hs.flavor(0, spin, false),
            cre: native.hs.flavor(0, spin, true),
        })
        .collect();
    let order = std::num::NonZeroUsize::new(order).unwrap();
    let iterations =
        nqist::tci::solver::equilibrate(&mut run, &lines, order, &options, tolerance, 200).unwrap();
    let state = State {
        hs: &run.hs,
        propagators: (0..run.hs.ns())
            .map(|s| &run.pp_g[s] as &dyn Stored)
            .collect(),
        path: grid.path(),
    };
    let rings = green_of(&lines, &state, grid);
    let mut worst = [0.0f64; 3];
    for spin in 0..2 {
        for m in 0..=grid.ntau {
            let mine = rings.matsubara(spin, order, m).unwrap();
            let theirs = [native.matsubara[spin][m], engine.matsubara[spin][m]];
            worst[0] = worst[0].max(size(mine - Complex::new(theirs[0], 0.0)));
            worst[1] = worst[1].max(size(mine - Complex::new(theirs[1], 0.0)));
            worst[2] = worst[2].max((theirs[0] - theirs[1]).abs());
        }
    }
    (iterations, worst[0], worst[1], worst[2])
}

#[test]
fn the_rings_are_the_green_of_the_xca_engine() {
    // On the propagators of the equilibrium state of the XCA engine at
    // the order `level`, the rings of the orders up to `level`, times
    // `1/i`, are the Green's function the engine computed: the first
    // order is the closure of NCA, a product, and agrees exactly; the
    // second one is integrated by the rule of the grid and agrees to the
    // difference between that rule and the engine.
    let case = named("steady");
    let grid = Grid::small();
    let order = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    let mut worst = Vec::new();
    for level in [1usize, 2] {
        let frozen = equilibrium(&case, &grid, Solver::Xca, level);
        let (lines, state) = primitive(&frozen);
        let rings = green_of(&lines, &state, &grid);
        let mut worst_here = 0.0f64;
        for spin in 0..2 {
            for m in 0..=grid.ntau {
                let mine = rings.matsubara(spin, order(level), m).unwrap();
                worst_here =
                    worst_here.max(size(mine - Complex::new(frozen.matsubara[spin][m], 0.0)));
            }
        }
        println!(
            "the rings of the orders up to {level} against the green of the xca engine: {worst_here:.3e}"
        );
        worst.push(worst_here);
    }
    assert!(worst[0] < 1e-9, "{worst:?}");
    assert!(worst[1] < 1e-4, "{worst:?}");
}

#[test]
fn the_equilibrium_loop_of_the_chains_is_the_native_one() {
    // The Matsubara steps of the chains are the self-energy of every
    // sector on every point of the imaginary axis by the chains, then
    // the Dyson equation, the normalization and the density matrix of
    // nQIST. At the first order the self-energy is a product and the
    // steps are those of the native NCA: the loop converges to its
    // state. The XCA engine at the first order differs by its own
    // quadratures.
    let case = named("steady");
    let grid = Grid::small();
    let options = nqist::tci::forms::FormOptions {
        sites: 32,
        tolerance: 1e-8,
        search: nqist::tci::PivotSearch::BlockRook,
        checks: 200,
        seed: 0x5EED_0007,
    };
    let (iterations, native, engine, apart) = relaxed(&case, &grid, 1, options, 1e-12);
    println!(
        "the equilibrium of the chains at the first order: {iterations} iterations; against the native nca {native:.3e}, against the xca engine {engine:.3e}; the two apart {apart:.3e}"
    );
    assert!(native < 1e-9, "{native:e}");
    assert!(engine <= apart + 1e-9, "{engine:e} against {apart:e}");
}

#[test]
#[ignore = "release: the Matsubara steps of the chains at the second order on every anchor, 15 s; registered in scripts/heavy_gates.list"]
fn the_equilibrium_of_the_chains_at_the_second_order_is_the_xca_one() {
    // At the second order the self-energy is a Form S integral at every
    // anchor. The loop converges to the state of the XCA engine at the
    // second order to the tolerance of the integrals, and to the native
    // OCA to the difference of its quadratures. Measured (release): 8
    // iterations; against the native OCA `3.8e-6`, against the engine
    // `4.8e-6`, the two `9.7e-7` apart.
    let case = named("steady");
    let grid = Grid::small();
    let options = nqist::tci::forms::FormOptions {
        sites: 32,
        tolerance: 1e-6,
        search: nqist::tci::PivotSearch::BlockRook,
        checks: 200,
        seed: 0x5EED_0008,
    };
    let (iterations, native, engine, apart) = relaxed(&case, &grid, 2, options, 1e-10);
    println!(
        "the equilibrium of the chains at the second order: {iterations} iterations; against the native oca {native:.3e}, against the xca engine {engine:.3e}; the two apart {apart:.3e}"
    );
    assert!(native < 1e-5, "{native:e}");
    assert!(engine <= apart + 1e-5, "{engine:e} against {apart:e}");
}

/// The real-time steps of the chains at the order `order` against the
/// frozen state of the native solver at the same order: the worst
/// deviation of the propagators (every component of every sector), of the
/// Green's functions on the stored rows, the worst violation of the
/// equal-time anticommutator of the greater component, the worst
/// deviation of the observables, and the worst distance of the sector
/// weights of the native state from one.
fn propagated(
    case: &Case,
    grid: &Grid,
    order: usize,
    options: &nqist::tci::forms::FormOptions,
    tolerance: f64,
) -> (f64, f64, f64, f64, f64) {
    let native = freeze(case, grid, Solver::Ppsc, order, &grid.steps());
    let baths = bath(case, grid);
    let mut run = nqist::solver::ImpuritySolver::with_solver(
        grid.nt,
        grid.ntau,
        BETA,
        grid.h,
        grid.kt,
        Solver::Ppsc,
        order,
        native.hs.clone(),
        fixture::hamiltonian(case, grid.nt),
    );
    run.solve_atomic();
    let lines: Vec<Line<'_>> = (0..2)
        .map(|spin| Line {
            bath: &baths[spin],
            ann: native.hs.flavor(0, spin, false),
            cre: native.hs.flavor(0, spin, true),
        })
        .collect();
    let order = std::num::NonZeroUsize::new(order).unwrap();
    nqist::tci::solver::equilibrate(&mut run, &lines, order, options, tolerance, 200).unwrap();
    nqist::tci::solver::advance(&mut run, &lines, order, options).unwrap();
    let mut worst = [0.0f64; 5];
    for (mine, theirs) in run.pp_g.iter().zip(&native.pp_g) {
        for (a, b) in [
            (mine.ret.raw(), theirs.ret.raw()),
            (mine.less.raw(), theirs.less.raw()),
            (mine.lmix.raw(), theirs.lmix.raw()),
        ] {
            for (x, y) in a.iter().zip(b) {
                worst[0] = worst[0].max(size(*x - *y));
            }
        }
    }
    let state = State {
        hs: &run.hs,
        propagators: (0..run.hs.ns())
            .map(|s| &run.pp_g[s] as &dyn Stored)
            .collect(),
        path: grid.path(),
    };
    let rings = green_of(&lines, &state, grid);
    for (k, &n) in grid.steps().iter().enumerate() {
        for spin in 0..2 {
            for j in 0..=n {
                let greater = rings.greater(spin, order, n, j).unwrap();
                let lesser = rings.lesser(spin, order, n, j).unwrap();
                let ret = native.green[spin].ret(k)[j];
                let less = native.green[spin].less(k)[j];
                worst[1] = worst[1].max(size(lesser - less));
                if j < n {
                    // `G^>(n, j) = G^R(n, j) - G^<(j, n)^*`: the way the
                    // greater component is rebuilt from the stored ones
                    // off the diagonal.
                    worst[1] = worst[1].max(size(greater - (ret - less.conj())));
                } else {
                    // On the diagonal the greater component obeys the
                    // equal-time anticommutator; the `G^R(t, t)` the
                    // native solver stores is not `-i` to better than its
                    // normalization noise.
                    worst[2] = worst[2].max(size(greater - lesser + Complex::I));
                }
            }
        }
        // The sum of the sector weights of the native state off one: the
        // equal-time anticommutator of the greater component is violated
        // by exactly that distance, the weights of a state in real time
        // drifting from one after a quench.
        let mut weights = Complex::ZERO;
        for sector in &native.pp_g {
            let d = sector.size1;
            let sign = Complex::new(sector.sign.as_i64() as f64, 0.0);
            let equal = sector.less.raw_block_at(n as i64, n as i64);
            for i in 0..d {
                weights += Complex::I * sign * equal[i * (d + 1)];
            }
        }
        worst[4] = worst[4].max(size(weights - Complex::ONE));
        let obs = nqist::observable::update_exp_vals(&run, n as i64);
        // The observables of the frozen state are kept by step.
        let theirs = &native.observables[n];
        for (x, y) in [
            (obs.n_up, theirs.n_up),
            (obs.n_dn, theirs.n_dn),
            (obs.docc, theirs.docc),
            (obs.e_int, theirs.e_int),
        ] {
            worst[3] = worst[3].max((x - y).abs());
        }
    }
    (worst[0], worst[1], worst[2], worst[3], worst[4])
}

#[test]
fn the_real_time_steps_of_the_chains_are_the_native_ones_at_the_first_order() {
    // The real-time steps of the chains are those of nQIST with the
    // self-energy of every row by the chains instead of its kernels. At
    // the first order the self-energy and the Green's functions are
    // products and the steps are the native ones, so the state of the
    // chains is the state of the native NCA: the propagators, the
    // Green's functions and the observables, with a quench or without.
    let grid = Grid::small();
    let options = nqist::tci::forms::FormOptions {
        sites: 32,
        tolerance: 1e-8,
        search: nqist::tci::PivotSearch::BlockRook,
        checks: 200,
        seed: 0x5EED_0009,
    };
    for name in ["steady", "switch"] {
        let (propagators, greens, anticommutator, observables, drift) =
            propagated(&named(name), &grid, 1, &options, 1e-12);
        println!(
            "{name}: the propagators {propagators:.3e}, the green's functions {greens:.3e}, the equal-time anticommutator {anticommutator:.3e} against the sector weights off one by {drift:.3e}, the observables {observables:.3e}"
        );
        assert!(propagators < 1e-9, "{name}: {propagators:e}");
        assert!(greens < 1e-9, "{name}: {greens:e}");
        assert!(
            anticommutator <= drift + 1e-9,
            "{name}: the anticommutator {anticommutator:e}, the sector weights off one by {drift:e}"
        );
        assert!(observables < 1e-9, "{name}: {observables:e}");
    }
}

#[test]
#[ignore = "release: the real-time steps of the chains at the second order, 23 s; registered in scripts/heavy_gates.list"]
fn the_real_time_steps_of_the_chains_at_the_second_order_stand_against_the_references() {
    // At the second order the self-energy of a row is the greater, the
    // lesser and the left-mixing component by the rule of the grid. The
    // state of the chains is compared with the frozen state of the
    // native OCA: the propagators and the
    // observables. The Green's functions of the chains are its rings on
    // their propagators; with them the state of the chains stands against
    // the exact references next to the first-order state, the native OCA
    // and the XCA engine.
    let case = named("steady");
    let grid = Grid::small();
    let order = std::num::NonZeroUsize::new(2).unwrap();
    let options = nqist::tci::forms::FormOptions {
        sites: 32,
        tolerance: 1e-6,
        search: nqist::tci::PivotSearch::BlockRook,
        checks: 200,
        seed: 0x5EED_000A,
    };
    let native = freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
    let first_order = freeze(&case, &grid, Solver::Ppsc, 1, &grid.steps());
    let engine = freeze(&case, &grid, Solver::Xca, 2, &grid.steps());
    let reference = reference(&case, &grid);
    let baths = bath(&case, &grid);
    let mut run = nqist::solver::ImpuritySolver::with_solver(
        grid.nt,
        grid.ntau,
        BETA,
        grid.h,
        grid.kt,
        Solver::Ppsc,
        2,
        native.hs.clone(),
        fixture::hamiltonian(&case, grid.nt),
    );
    run.solve_atomic();
    let lines: Vec<Line<'_>> = (0..2)
        .map(|spin| Line {
            bath: &baths[spin],
            ann: native.hs.flavor(0, spin, false),
            cre: native.hs.flavor(0, spin, true),
        })
        .collect();
    let iterations =
        nqist::tci::solver::equilibrate(&mut run, &lines, order, &options, 1e-10, 200).unwrap();
    let clock = std::time::Instant::now();
    nqist::tci::solver::advance(&mut run, &lines, order, &options).unwrap();
    let seconds = clock.elapsed().as_secs_f32();
    // The propagators and the observables against the native OCA.
    let mut propagators = 0.0f64;
    for (mine, theirs) in run.pp_g.iter().zip(&native.pp_g) {
        for (a, b) in [
            (mine.ret.raw(), theirs.ret.raw()),
            (mine.less.raw(), theirs.less.raw()),
            (mine.lmix.raw(), theirs.lmix.raw()),
        ] {
            for (x, y) in a.iter().zip(b) {
                propagators = propagators.max(size(*x - *y));
            }
        }
    }
    let mut observables = 0.0f64;
    let mut kept = Vec::new();
    for n in 0..=grid.nt {
        let obs = nqist::observable::update_exp_vals(&run, n as i64);
        let theirs = &native.observables[n];
        for (x, y) in [
            (obs.n_up, theirs.n_up),
            (obs.n_dn, theirs.n_dn),
            (obs.docc, theirs.docc),
            (obs.e_int, theirs.e_int),
        ] {
            observables = observables.max((x - y).abs());
        }
        kept.push(fixture::Observables {
            n_up: obs.n_up,
            n_dn: obs.n_dn,
            docc: obs.docc,
            e_int: obs.e_int,
        });
    }
    // The Green's functions of the chains on the stored rows and on the
    // Matsubara axis by their rings.
    let state = State {
        hs: &run.hs,
        propagators: (0..run.hs.ns())
            .map(|s| &run.pp_g[s] as &dyn Stored)
            .collect(),
        path: grid.path(),
    };
    let rings = green_of(&lines, &state, &grid);
    let steps = grid.steps();
    let mut green = [fixture::TwoTime::new(&steps), fixture::TwoTime::new(&steps)];
    let mut rows = 0.0f64;
    for (k, &n) in steps.iter().enumerate() {
        for (spin, rows_of) in green.iter_mut().enumerate() {
            for j in 0..=n {
                // `G^R(n, j) = G^>(n, j) + G^<(j, n)^*`.
                let less = rings.lesser(spin, order, n, j).unwrap();
                let ret = rings.greater(spin, order, n, j).unwrap() + less.conj();
                rows_of.store(k, j, ret, less);
                rows = rows
                    .max(size(ret - native.green[spin].ret(k)[j]))
                    .max(size(less - native.green[spin].less(k)[j]));
            }
        }
    }
    let mut matsubara = Vec::new();
    for spin in 0..2 {
        let mut axis = Vec::new();
        for m in 0..=grid.ntau {
            axis.push(rings.matsubara(spin, order, m).unwrap().re);
        }
        matsubara.push(axis);
    }
    let frozen = Frozen {
        case: case.clone(),
        grid,
        solver: Solver::Ppsc,
        order: 2,
        iterations,
        hs: run.hs.clone(),
        ham: fixture::hamiltonian(&case, grid.nt),
        pp_mu: run.pp_mu,
        pp_g: run.pp_g.clone(),
        pp_sigma: run.pp_sigma.clone(),
        bath: bath(&case, &grid),
        matsubara,
        observables: kept,
        green,
    };
    let mine = deviations(&frozen, &reference);
    let first = deviations(&first_order, &reference);
    let theirs = deviations(&native, &reference);
    let xca = deviations(&engine, &reference);
    println!(
        "the real-time steps of the chains at the second order: {iterations} equilibrium steps, the real-time steps in {seconds:.1} s; against the native oca: the propagators {propagators:.3e}, the observables {observables:.3e}, the green's functions {rows:.3e}; against the exact references (matsubara, real time, drift): the chains {:.3e} {:.3e} {:.3e}; the native nca {:.3e} {:.3e} {:.3e}; the native oca {:.3e} {:.3e} {:.3e}; the xca engine {:.3e} {:.3e} {:.3e}",
        mine.matsubara,
        mine.realtime,
        mine.drift,
        first.matsubara,
        first.realtime,
        first.drift,
        theirs.matsubara,
        theirs.realtime,
        theirs.drift,
        xca.matsubara,
        xca.realtime,
        xca.drift
    );
    // Measured on the steady dimer: the propagators 5.5e-6, the
    // observables 4.9e-7 and the green's functions 1.086e-5 against the
    // native OCA; against the exact references the chains 2.172e-3,
    // 5.095e-3 and 5.4e-7, the native NCA 2.321e-2, 4.008e-2 and 1.1e-7,
    // the native OCA 2.172e-3, 5.095e-3 and 1.3e-7, the XCA engine
    // 2.172e-3, 5.094e-3 and 1.3e-7: the chains have the accuracy of the
    // order 2 against the exact solution.
    assert!(
        propagators < 5e-5,
        "the propagators against the native oca: {propagators:e}"
    );
    assert!(
        observables < 1e-5,
        "the observables against the native oca: {observables:e}"
    );
    assert!(
        rows < 1e-4,
        "the green's functions against the native oca: {rows:e}"
    );
    assert!(
        mine.realtime < first.realtime / 2.0,
        "the chains at the second order in real time {mine:?} against the first order {first:?}"
    );
    assert!(
        mine.realtime < 1.1 * theirs.realtime,
        "the chains at the second order in real time {mine:?} against the native oca {theirs:?}"
    );
    assert!(
        mine.matsubara < 1.01 * theirs.matsubara,
        "the chains at the second order on the imaginary axis {mine:?} against the native oca {theirs:?}"
    );
    assert!(
        mine.drift < 1e-5,
        "the drift of the observables of the chains: {mine:?}"
    );
}

#[test]
fn the_rule_of_the_grid_is_the_second_order_self_energy_on_every_row() {
    // With the adaptive window the rule of the grid gives the second-order
    // self-energy of a real-time state on every row, next to the diagonal
    // and in the start window included. The real-time steps of the chains
    // take it alone: the interpolation of a cube reads rows beyond the
    // last time of its stretch, rows a step has not solved yet.
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &[]);
    let (lines, state) = primitive(&frozen);
    // Everything by the rule of the grid.
    let sigma = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let order = std::num::NonZeroUsize::new(2).unwrap();
    let band = |distance: usize| {
        [1, 4, 8, usize::MAX]
            .iter()
            .position(|&edge| distance <= edge)
            .unwrap()
    };
    let mut worst = [[0.0f64; 4]; 3];
    let mut largest = [[0.0f64; 4]; 3];
    let mut equal = [0.0f64; 2];
    for s in 0..frozen.hs.ns() {
        let stored: &dyn Stored = &frozen.pp_sigma[s];
        for n in 0..=grid.nt {
            for j in 0..=n {
                let b = band(n - j);
                let above = stored.greater(Element::SCALAR, n, j);
                let below = stored.lesser(Element::SCALAR, j, n);
                worst[0][b] = worst[0][b].max(size(
                    sigma.greater(s, order, n, j).unwrap().get(0, 0) - above,
                ));
                worst[1][b] = worst[1][b].max(size(
                    sigma.lesser(s, order, n, j).unwrap().get(0, 0) - below,
                ));
                largest[0][b] = largest[0][b].max(size(above));
                largest[1][b] = largest[1][b].max(size(below));
                if j == n {
                    equal[0] = equal[0].max(size(
                        sigma.greater(s, order, n, j).unwrap().get(0, 0) - above,
                    ));
                    equal[1] = equal[1].max(size(
                        sigma.lesser(s, order, n, j).unwrap().get(0, 0) - below,
                    ));
                }
            }
            let b = band(n);
            for m in 0..=grid.ntau {
                let mixed = stored.left(Element::SCALAR, n, m);
                worst[2][b] =
                    worst[2][b].max(size(sigma.left(s, order, n, m).unwrap().get(0, 0) - mixed));
                largest[2][b] = largest[2][b].max(size(mixed));
            }
        }
    }
    let worst_of = |c: usize| worst[c].iter().copied().fold(0.0f64, f64::max);
    let largest_of = |c: usize| largest[c].iter().copied().fold(0.0f64, f64::max);
    println!(
        "the second-order self-energy by the rule of the grid against the native one on every row: the greater {:.3e}, the lesser {:.3e}, the left mixing {:.3e}; at equal times the greater {:.3e}, the lesser {:.3e}; the largest stored {:.3e} {:.3e} {:.3e}",
        worst_of(0),
        worst_of(1),
        worst_of(2),
        equal[0],
        equal[1],
        largest_of(0),
        largest_of(1),
        largest_of(2)
    );
    // Measured: 3.8e-7, 2.2e-7 and 1.4e-6, at equal times 4e-12 and
    // 1.1e-7. The vertices of a chain that runs against the contour, the
    // lesser self-energy, are ordered at one point of the real axis as
    // `Nested::in_order` says; in the order of their positions its entry
    // at equal times was 1.5e-4, the whole difference of the lesser one.
    assert!(worst_of(0) < 1e-5, "the greater {:e}", worst_of(0));
    assert!(worst_of(1) < 1e-5, "the lesser {:e}", worst_of(1));
    assert!(worst_of(2) < 1e-4, "the left mixing {:e}", worst_of(2));
    assert!(equal[1] < 1e-5, "the lesser at equal times {:e}", equal[1]);
}

/// The rows of the Green's function at the second order, built from the
/// rings on the state of the native solver of that order, against the rows
/// that solver stores. Away from the start-up band of the rule of the
/// grid the weights are the native regular rows and the rings are the
/// native ones; inside it the rings are integrated as the reference
/// kernel integrates them, by the start-up rows, whose nodes reach up to
/// the window, every factor read as that kernel reads it. Measured in
/// the default layer: away from the band 2.8e-12 at most, inside it the
/// steady case 1.9e-12 and 3.2e-12, the switch one 2.2e-12 and 3.6e-12
/// (by the polynomial rows of the window over the nodes of each stretch
/// alone, 9.6e-7 and 1.4e-6, 5.8e-5 and 8.6e-5).
#[test]
fn the_second_order_rings_between_two_real_times_are_the_native_rows() {
    let grid = Grid::small();
    for name in ["steady", "switch"] {
        let case = named(name);
        let native = freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
        let (lines, state) = primitive(&native);
        let rings = green_of(&lines, &state, &grid);
        let order = std::num::NonZeroUsize::new(2).unwrap();
        // Inside the band and away from it: the lesser, the greater.
        let mut worst = [[0.0f64; 2]; 2];
        for (k, &n) in grid.steps().iter().enumerate() {
            for spin in 0..2 {
                for j in 0..=n {
                    let lesser = rings.lesser(spin, order, n, j).unwrap();
                    let greater = rings.greater(spin, order, n, j).unwrap();
                    let ret = native.green[spin].ret(k)[j];
                    let less = native.green[spin].less(k)[j];
                    // Inside the band `0`, away from it `1`.
                    let band = usize::from(n - j >= grid.kt && j >= grid.kt);
                    worst[0][band] = worst[0][band].max(size(lesser - less));
                    if j < n {
                        worst[1][band] = worst[1][band].max(size(greater - (ret - less.conj())));
                    }
                }
            }
        }
        println!(
            "{name}: the lesser away from the band {:.3e}, inside it {:.3e}; the greater away from the band {:.3e}, inside it {:.3e}",
            worst[0][1], worst[0][0], worst[1][1], worst[1][0]
        );
        assert!(
            worst[0][1] < 1e-9,
            "{name}: the lesser away from the band: {:.3e}",
            worst[0][1]
        );
        assert!(
            worst[1][1] < 1e-9,
            "{name}: the greater away from the band: {:.3e}",
            worst[1][1]
        );
        assert!(
            worst[0][0] < 1e-10,
            "{name}: the lesser inside the band: {:.3e}",
            worst[0][0]
        );
        assert!(
            worst[1][0] < 1e-10,
            "{name}: the greater inside the band: {:.3e}",
            worst[1][0]
        );
    }
}

/// The junction gate: where the real times meet the imaginary axis the
/// values of the skeletons obey the identities the components nQIST
/// stores obey. The left-mixing self-energy at the origin is the
/// Matsubara one at the end of the axis, up to the exchange sign,
/// `Sigma^|(0, m) = i xi_s Sigma^M(beta - tau_m)`; the Green's function
/// at the origin is the Matsubara one at the two ends, `G^>(0, 0) =
/// i G^M(0)` and `G^<(0, 0) = -i G^M(beta)`. The identities are sharp:
/// the other end of the axis, the exchange sign left out and the other
/// order of the coincident vertices miss them by the whole size of the
/// value.
#[test]
fn the_skeleton_values_meet_the_imaginary_axis_at_the_junctions() {
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
    let (lines, state) = primitive(&frozen);
    // The rule of the grid on every stretch of the left mixing.
    let sigma = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let rings = green_of(&lines, &state, &grid);
    let order = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    // Per order: the identity, the other end of the axis, the exchange
    // sign left out; and the largest left mixing.
    let mut sigma_worst = [[0.0f64; 3]; 2];
    let mut left_largest = 0.0f64;
    for s in 0..frozen.hs.ns() {
        let sign = Complex::new(frozen.pp_g[s].sign.as_i64() as f64, 0.0);
        for m in (0..=grid.ntau).step_by(8) {
            for k in 1..=2usize {
                let left = sigma.left(s, order(k), 0, m).unwrap().get(0, 0);
                let end = sigma
                    .matsubara(s, order(k), grid.ntau - m)
                    .unwrap()
                    .get(0, 0);
                let origin = sigma.matsubara(s, order(k), m).unwrap().get(0, 0);
                let gaps = [
                    size(left - Complex::I * sign * end),
                    size(left - Complex::I * sign * origin),
                    size(left - Complex::I * end),
                ];
                for (worst, gap) in sigma_worst[k - 1].iter_mut().zip(gaps) {
                    *worst = worst.max(gap);
                }
                left_largest = left_largest.max(size(left));
            }
        }
    }
    // The Green's function at the origin: the identities and, the order
    // of the coincident vertices swapped, the lesser component against
    // the start and the greater one against the end of the axis.
    let mut green_worst = [[0.0f64; 2]; 2];
    let mut green_largest = 0.0f64;
    for spin in 0..2 {
        for k in 1..=2usize {
            let greater = rings.greater(spin, order(k), 0, 0).unwrap();
            let lesser = rings.lesser(spin, order(k), 0, 0).unwrap();
            let start = Complex::I * rings.matsubara(spin, order(k), 0).unwrap();
            let end = -Complex::I * rings.matsubara(spin, order(k), grid.ntau).unwrap();
            green_worst[k - 1][0] = green_worst[k - 1][0]
                .max(size(greater - start))
                .max(size(lesser - end));
            green_worst[k - 1][1] = green_worst[k - 1][1]
                .max(size(lesser - start))
                .max(size(greater - end));
            green_largest = green_largest.max(size(greater)).max(size(lesser));
        }
    }
    println!(
        "the junctions: the left mixing at the origin against i xi times the Matsubara component at the end of the axis {:.3e} at the order 1 and {:.3e} at the order 2, the largest {:.3e}; the other end of the axis {:.3e} / {:.3e}, the exchange sign left out {:.3e} / {:.3e}; the green's function at the origin {:.3e} / {:.3e}, the largest {:.3e}, the coincident vertices swapped {:.3e} / {:.3e}",
        sigma_worst[0][0],
        sigma_worst[1][0],
        left_largest,
        sigma_worst[0][1],
        sigma_worst[1][1],
        sigma_worst[0][2],
        sigma_worst[1][2],
        green_worst[0][0],
        green_worst[1][0],
        green_largest,
        green_worst[0][1],
        green_worst[1][1]
    );
    // Measured on the steady dimer: the left mixing 1.3e-12 at the order
    // 1, a product, and 6.1e-8 at the order 2, the rule of the grid
    // against the cube, the largest 0.248; the other end of the axis
    // 0.247 / 0.247, the exchange sign left out 0.496 / 0.496, twice the
    // value; the Green's function 1.3e-11, the largest 0.671, the
    // vertices swapped 1.000, the anticommutator.
    assert!(
        sigma_worst[0][0] < 1e-10,
        "the order 1: {:?}",
        sigma_worst[0]
    );
    assert!(
        sigma_worst[1][0] < 1e-6,
        "the order 2: {:?}",
        sigma_worst[1]
    );
    for k in 0..2 {
        assert!(
            sigma_worst[k][1] > 0.5 * left_largest && sigma_worst[k][2] > 0.5 * left_largest,
            "the order {}: the violations {:?} against the largest {left_largest:e}",
            k + 1,
            sigma_worst[k]
        );
        assert!(
            green_worst[k][0] < 1e-9,
            "the order {}: the green's function {:?}",
            k + 1,
            green_worst[k]
        );
        assert!(
            green_worst[k][1] > 0.5 * green_largest,
            "the order {}: the swapped {:?} against the largest {green_largest:e}",
            k + 1,
            green_worst[k]
        );
    }
}

/// The causal gate: a real-time step reads no row above its time. With
/// every entry the propagators store above the step `n` replaced by
/// garbage, the self-energy of the row `n` and the Green's function of
/// the row `n` are the ones of the intact state, digit for digit: the
/// rule of the grid reads the solved rows alone. The interpolation of a
/// cube takes half its stencil from the rows above the last time of its
/// stretch; on the same poisoned state its reading of a point below `n`
/// moves by the garbage, which is how the gate tells a reader that
/// reaches into the future.
#[test]
fn a_real_time_step_reads_no_row_above_its_time() {
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
    let (lines, state) = primitive(&frozen);
    let order = std::num::NonZeroUsize::new(2).unwrap();
    let n = grid.nt / 2;
    // The rule of the grid on every stretch.
    let intact = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let rings = green_of(&lines, &state, &grid);
    // The propagators with every entry above the step `n` poisoned.
    let garbage = Complex::new(1.0e3, -2.0e3);
    let mut poisoned = frozen.pp_g.clone();
    for g in &mut poisoned {
        for t in (n as i64 + 1)..=(grid.nt as i64) {
            for j in 0..=t {
                for z in g.ret.raw_block_at_mut(t, j) {
                    *z = garbage;
                }
                for z in g.less.raw_block_at_mut(j, t) {
                    *z = garbage;
                }
            }
            for m in 0..=(grid.ntau as i64) {
                for z in g.lmix.raw_block_at_mut(t, m) {
                    *z = garbage;
                }
            }
        }
    }
    let poisoned_state = State {
        hs: &frozen.hs,
        propagators: (0..frozen.hs.ns())
            .map(|s| &poisoned[s] as &dyn Stored)
            .collect(),
        path: grid.path(),
    };
    let poisoned_sigma = sigma_of(&lines, &poisoned_state, &grid, grid.nt + 1);
    let poisoned_rings = green_of(&lines, &poisoned_state, &grid);
    let mut worst = 0.0f64;
    for s in 0..frozen.hs.ns() {
        for j in 0..=n {
            worst = worst
                .max(size(
                    intact.greater(s, order, n, j).unwrap().get(0, 0)
                        - poisoned_sigma.greater(s, order, n, j).unwrap().get(0, 0),
                ))
                .max(size(
                    intact.lesser(s, order, n, j).unwrap().get(0, 0)
                        - poisoned_sigma.lesser(s, order, n, j).unwrap().get(0, 0),
                ));
        }
        for m in 0..=grid.ntau {
            worst = worst.max(size(
                intact.left(s, order, n, m).unwrap().get(0, 0)
                    - poisoned_sigma.left(s, order, n, m).unwrap().get(0, 0),
            ));
        }
    }
    for spin in 0..2 {
        for j in 0..=n {
            worst = worst
                .max(size(
                    rings.greater(spin, order, n, j).unwrap()
                        - poisoned_rings.greater(spin, order, n, j).unwrap(),
                ))
                .max(size(
                    rings.lesser(spin, order, n, j).unwrap()
                        - poisoned_rings.lesser(spin, order, n, j).unwrap(),
                ));
        }
    }
    // The violation: the reading of the degree 16 at a time below `n`
    // takes half its stencil from the rows above `n`.
    let pairs: Vec<Pair> = (0..2)
        .map(|spin| Pair {
            ann: frozen.hs.flavor(0, spin, false),
            cre: frozen.hs.flavor(0, spin, true),
        })
        .collect();
    let interpolated = |state: &State<'_>| {
        let smooth = Smooth::new(state.path, 16);
        let sites = [
            Site {
                branch: Branch::Forward,
                time: n as f64 - 0.7,
            },
            Site {
                branch: Branch::Forward,
                time: n as f64,
            },
        ];
        green(&frozen.hs, &pairs, &lines, 1)
            .iter()
            .filter(|ring| ring.vertex == 0)
            .map(|ring| ring.read(state, &smooth, &sites, Coincident::Later))
            .fold(Complex::ZERO, |sum, value| sum + value)
    };
    let moved = size(interpolated(&state) - interpolated(&poisoned_state));
    println!(
        "the causal gate: with every entry above the step {n} poisoned, the self-energy and the green's function of the row move by {worst:e}; the reading of the degree 16 at a time below it by {moved:.3e}"
    );
    // Measured on the steady dimer: the row does not move at all, the
    // reading of the degree 16 moves by 1.6e2.
    assert_eq!(worst, 0.0, "a quantity of the row {n} reads a row above it");
    assert!(
        moved > 10.0,
        "the interpolation did not read the poisoned rows: {moved:e}"
    );
}

/// The sign gate: every order of the skeletons moves the result toward
/// an independent reference on one and the same propagators, and a
/// flipped sign of the second order is rejected. On the equilibrium
/// state of the XCA engine at the second order the self-energy of the
/// chains on the Matsubara axis stands against the self-energy the
/// engine writes back and the Green's function of the rings against the
/// one of the engine; on the real-time state of the native solver of the
/// second order one row of the Green's function away from the start-up
/// band stands against the row it stores. With the second order
/// subtracted instead of added the deviations grow past the ones of the
/// first order.
#[test]
fn every_order_of_the_skeletons_moves_toward_the_independent_references() {
    let grid = Grid::small();
    let case = named("steady");
    let order = |n: usize| std::num::NonZeroUsize::new(n).unwrap();
    let twice = Complex::new(2.0, 0.0);
    // The chains and the rings on the equilibrium state of the engine.
    let engine = equilibrium(&case, &grid, Solver::Xca, 2);
    let (lines, state) = primitive(&engine);
    let sigma = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let rings = green_of(&lines, &state, &grid);
    // Per quantity: the first order, the second one, the second one
    // subtracted from the first.
    let mut sigma_worst = [0.0f64; 3];
    let mut green_worst = [0.0f64; 3];
    for s in 0..engine.hs.ns() {
        let stored: &dyn Stored = &engine.pp_sigma[s];
        for m in (0..=grid.ntau).step_by(8) {
            let one = sigma.matsubara(s, order(1), m).unwrap().get(0, 0);
            let two = sigma.matsubara(s, order(2), m).unwrap().get(0, 0);
            let reference = stored.matsubara(Element::SCALAR, m);
            let deviations = [
                one - reference,
                two - reference,
                twice * one - two - reference,
            ];
            for (worst, deviation) in sigma_worst.iter_mut().zip(deviations) {
                *worst = worst.max(size(deviation));
            }
        }
    }
    for spin in 0..2 {
        for m in 0..=grid.ntau {
            let one = rings.matsubara(spin, order(1), m).unwrap();
            let two = rings.matsubara(spin, order(2), m).unwrap();
            let reference = Complex::new(engine.matsubara[spin][m], 0.0);
            let deviations = [
                one - reference,
                two - reference,
                twice * one - two - reference,
            ];
            for (worst, deviation) in green_worst.iter_mut().zip(deviations) {
                *worst = worst.max(size(deviation));
            }
        }
    }
    // One row of the Green's function away from the start-up band on the
    // real-time state of the native solver: the greater and the lesser
    // component.
    let native = freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
    let (lines, state) = primitive(&native);
    let rings = green_of(&lines, &state, &grid);
    let steps = grid.steps();
    let (k, n) = (steps.len() - 1, grid.nt);
    let j = n / 2;
    let mut rows_worst = [0.0f64; 3];
    for spin in 0..2 {
        let less = native.green[spin].less(k)[j];
        let stored = [native.green[spin].ret(k)[j] - less.conj(), less];
        for (component, &reference) in stored.iter().enumerate() {
            let read = |level: usize| {
                if component == 0 {
                    rings.greater(spin, order(level), n, j).unwrap()
                } else {
                    rings.lesser(spin, order(level), n, j).unwrap()
                }
            };
            let (one, two) = (read(1), read(2));
            let deviations = [
                one - reference,
                two - reference,
                twice * one - two - reference,
            ];
            for (worst, deviation) in rows_worst.iter_mut().zip(deviations) {
                *worst = worst.max(size(deviation));
            }
        }
    }
    println!(
        "the signs, the first order / the second one / the second one subtracted: the self-energy {:.3e} / {:.3e} / {:.3e}, the green's function {:.3e} / {:.3e} / {:.3e}, one row between two real times {:.3e} / {:.3e} / {:.3e}",
        sigma_worst[0],
        sigma_worst[1],
        sigma_worst[2],
        green_worst[0],
        green_worst[1],
        green_worst[2],
        rows_worst[0],
        rows_worst[1],
        rows_worst[2]
    );
    // Measured on the steady dimer, the first order / the second one /
    // the second one subtracted: the self-energy 7.8e-3 / 7.2e-11 /
    // 1.6e-2, the Green's function 2.1e-2 / 3.8e-6 / 4.1e-2, one row
    // 2.0e-2 / 1.9e-12 / 3.9e-2: the second order subtracted leaves
    // twice the deviation of the first one.
    for (name, worst, limit, share) in [
        ("the self-energy", &sigma_worst, 1e-9f64, 1e-6),
        ("the green's function", &green_worst, 1e-5, 1e-3),
        ("one row between two real times", &rows_worst, 1e-10, 1e-6),
    ] {
        assert!(
            worst[1] < limit && worst[1] < share * worst[0],
            "{name}: {worst:?}"
        );
        assert!(
            worst[2] > 1.5 * worst[0],
            "{name}, the second order subtracted: {worst:?}"
        );
    }
}

/// A timing experiment, not a test of a criterion: what the rule of the
/// grid costs on the real times against the cubes, per row and for the
/// whole real-time propagation, on two grids of the same step. The rows
/// are timed on the frozen state of the native solver of the second
/// order, once by the rule of the grid (the `layer` past the last step)
/// and once through the cubes (the `layer` zero, the path `Sigma` keeps
/// for the anchors past the layer); the propagation is the one of
/// [`propagated`], with the Dyson solves and the density matrices of
/// every step timed alone on the self-energy the last pass left, so that
/// what is left of the real-time steps is the self-energy rows by the
/// rule of the grid. The same rows, the start window included, are timed
/// once more on the frozen state and counted, which gives the cost of a
/// point of the rule of the grid. Only the cost is measured: the accuracy of the
/// cubes on the real times next to the diagonal band is another matter,
/// and no library code is touched.
#[test]
#[ignore = "a timing experiment: minutes at the second grid"]
fn the_cost_of_the_rule_of_the_grid_against_the_cubes_on_the_real_times() {
    fn best_of_three<T>(mut f: impl FnMut() -> T) -> (f64, T) {
        let mut best = f64::INFINITY;
        let mut last = None;
        for _ in 0..3 {
            let clock = std::time::Instant::now();
            let value = f();
            best = best.min(clock.elapsed().as_secs_f64() * 1.0e3);
            last = Some(value);
        }
        (best, last.unwrap())
    }
    fn once<T>(f: impl FnOnce() -> T) -> (f64, T) {
        let clock = std::time::Instant::now();
        let value = f();
        (clock.elapsed().as_secs_f64() * 1.0e3, value)
    }
    fn trial<T, E>(f: impl FnOnce() -> Result<T, E>) -> (f64, Option<T>) {
        let clock = std::time::Instant::now();
        let value = f();
        (clock.elapsed().as_secs_f64() * 1.0e3, value.ok())
    }
    fn ratio(grid_ms: f64, cube_ms: f64) -> String {
        if cube_ms > 0.0 {
            format!("{:.1}", grid_ms / cube_ms)
        } else {
            "n/a".to_string()
        }
    }
    fn mark<T>(value: &Option<T>) -> &'static str {
        if value.is_none() { ", refused" } else { "" }
    }
    // The points the nested sums of the rule of the grid visit: the
    // greater component with both vertices on the stretch from `j` to
    // `n`; the lesser one over the six placements of two vertices on the
    // backward branch up to `n`, the imaginary axis and the forward
    // stretch up to `j`; the left-mixing one with `a` vertices on the
    // imaginary stretch from `m` and the others on the real stretch from
    // the origin, `a` from `0` to `2`.
    fn greater_points(n: usize, j: usize) -> usize {
        let length = n - j + 1;
        length * (length + 1) / 2
    }
    fn lesser_points(n: usize, j: usize, ntau: usize) -> usize {
        let (backward, axis, forward) = (n + 1, ntau + 1, j + 1);
        backward * (backward + 1) / 2
            + backward * axis
            + backward * forward
            + axis * (axis + 1) / 2
            + axis * forward
            + forward * (forward + 1) / 2
    }
    fn left_points(n: usize, m: usize, ntau: usize) -> usize {
        let (axis, real) = (ntau - m + 1, n + 1);
        axis * (axis + 1) / 2 + axis * real + real * (real + 1) / 2
    }
    fn step_points(n: usize, ntau: usize) -> usize {
        (0..=n)
            .map(|j| greater_points(n, j) + lesser_points(n, j, ntau))
            .sum::<usize>()
            + (0..=ntau).map(|m| left_points(n, m, ntau)).sum::<usize>()
    }
    // The self-energy of one row the way the solver computes it.
    fn rows_of(
        sigma: &nqist::tci::sigma::Sigma<'_, '_, '_>,
        s: usize,
        order: std::num::NonZeroUsize,
        n: usize,
        ntau: usize,
    ) {
        for j in 0..=n {
            std::hint::black_box(sigma.greater(s, order, n, j).unwrap());
            std::hint::black_box(sigma.lesser(s, order, n, j).unwrap());
        }
        for m in 0..=ntau {
            std::hint::black_box(sigma.left(s, order, n, m).unwrap());
        }
    }
    let case = named("steady");
    let order = std::num::NonZeroUsize::new(2).unwrap();
    let options = nqist::tci::forms::FormOptions {
        sites: 32,
        tolerance: 1e-6,
        search: nqist::tci::PivotSearch::BlockRook,
        checks: 200,
        seed: 0x5EED_000A,
    };
    let small = Grid::small();
    let mut sink = Complex::ZERO;
    for (nt, ntau) in [(16usize, 64usize), (32, 128)] {
        let grid = Grid {
            nt,
            ntau,
            h: small.h,
            kt: small.kt,
        };
        let (native_ms, frozen) = once(|| freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps()));
        let (lines, state) = primitive(&frozen);
        let on_the_grid = sigma_of(&lines, &state, &grid, grid.nt + 1);
        let in_cubes = sigma_of(&lines, &state, &grid, 0);
        println!(
            "the cost on the grid nt = {nt}, ntau = {ntau}: the native solver of the second order frozen in {native_ms:.0} ms"
        );
        for s in [0usize, 1usize] {
            for (n, j) in [
                (grid.nt, grid.nt / 2),
                (grid.nt, 0),
                (grid.nt / 2, grid.nt / 4),
            ] {
                let points = greater_points(n, j);
                let (grid_ms, value) =
                    best_of_three(|| on_the_grid.greater(s, order, n, j).unwrap());
                sink += value.get(0, 0);
                let (cube_ms, value) = trial(|| in_cubes.greater(s, order, n, j));
                sink += value.as_ref().map_or(Complex::ZERO, |v| v.get(0, 0));
                println!(
                    "the cost on the grid nt = {nt}, ntau = {ntau}: sector {s}, greater ({n}, {j}): {points} points of the rule of the grid in {grid_ms:.3} ms, the cubes in {cube_ms:.3} ms, the rule of the grid {} times as long{}",
                    ratio(grid_ms, cube_ms),
                    mark(&value)
                );
            }
            let (n, j) = (grid.nt, grid.nt / 2);
            let (grid_ms, value) = best_of_three(|| on_the_grid.lesser(s, order, n, j).unwrap());
            sink += value.get(0, 0);
            let (cube_ms, value) = trial(|| in_cubes.lesser(s, order, n, j));
            sink += value.as_ref().map_or(Complex::ZERO, |v| v.get(0, 0));
            println!(
                "the cost on the grid nt = {nt}, ntau = {ntau}: sector {s}, lesser ({n}, {j}): {} points of the rule of the grid in {grid_ms:.3} ms, the cubes in {cube_ms:.3} ms, the rule of the grid {} times as long{}",
                lesser_points(n, j, grid.ntau),
                ratio(grid_ms, cube_ms),
                mark(&value)
            );
            for m in [grid.ntau / 2, grid.ntau / 4] {
                let (grid_ms, value) = best_of_three(|| on_the_grid.left(s, order, n, m).unwrap());
                sink += value.get(0, 0);
                let (cube_ms, value) = trial(|| in_cubes.left(s, order, n, m));
                sink += value.as_ref().map_or(Complex::ZERO, |v| v.get(0, 0));
                println!(
                    "the cost on the grid nt = {nt}, ntau = {ntau}: sector {s}, left ({n}, {m}): {} points of the rule of the grid in {grid_ms:.3} ms, the cubes in {cube_ms:.3} ms, the rule of the grid {} times as long{}",
                    left_points(n, m, grid.ntau),
                    ratio(grid_ms, cube_ms),
                    mark(&value)
                );
            }
        }
        // The whole real-time propagation of the chains.
        let baths = bath(&case, &grid);
        let mut run = nqist::solver::ImpuritySolver::with_solver(
            grid.nt,
            grid.ntau,
            BETA,
            grid.h,
            grid.kt,
            Solver::Ppsc,
            2,
            frozen.hs.clone(),
            fixture::hamiltonian(&case, grid.nt),
        );
        run.solve_atomic();
        let run_lines: Vec<Line<'_>> = (0..2)
            .map(|spin| Line {
                bath: &baths[spin],
                ann: frozen.hs.flavor(0, spin, false),
                cre: frozen.hs.flavor(0, spin, true),
            })
            .collect();
        let (equilibrium_ms, _) = once(|| {
            nqist::tci::solver::equilibrate(&mut run, &run_lines, order, &options, 1e-9, 200)
                .unwrap()
        });
        let (advance_ms, _) =
            once(|| nqist::tci::solver::advance(&mut run, &run_lines, order, &options).unwrap());
        // The Dyson solves with the density matrices of every step alone,
        // solved again on the self-energy the last pass left.
        let (dyson_ms, _) = once(|| {
            for n in 1..=grid.nt {
                if n > grid.kt {
                    run.extrapolate_timestep(n as i64 - 1);
                }
                run.solve_dyson(n as i64);
                run.update_density_matrix(n as i64);
            }
        });
        // The self-energy rows of every step the way `advance` computes
        // them, the start window solving every row of the window at each
        // of its steps, on the frozen state.
        let (rows_ms, points) = once(|| {
            let mut points = 0usize;
            for s in 0..frozen.hs.ns() {
                for _ in 0..=grid.kt {
                    for r in 0..=grid.kt {
                        if s == 0 {
                            points += step_points(r, grid.ntau);
                        }
                        rows_of(&on_the_grid, s, order, r, grid.ntau);
                    }
                }
                for n in grid.kt + 1..=grid.nt {
                    if s == 0 {
                        points += step_points(n, grid.ntau);
                    }
                    rows_of(&on_the_grid, s, order, n, grid.ntau);
                }
            }
            points
        });
        println!(
            "the cost on the grid nt = {nt}, ntau = {ntau}: the equilibrium of the chains in {equilibrium_ms:.0} ms; the real-time steps in {advance_ms:.0} ms, the dyson solves with the density matrices of every step alone {dyson_ms:.0} ms, the self-energy rows by the rule of the grid the remaining {:.0} ms; the rows of every sector and every step on the frozen state in {rows_ms:.0} ms over {points} points in each sector, {:.0} ns a point",
            advance_ms - dyson_ms,
            rows_ms * 1.0e6 / points as f64
        );
    }
    println!("the cost of the rule of the grid: the sink {sink}");
}

/// The nested sums of the rule of the grid see, at every point, what
/// the value of every chain gives there: `Nested`, which keeps the work
/// behind the vertex that runs, stands for the chains bit for bit, on
/// the chains of the orders one to three and every assignment of the
/// vertices to points of the three branches, vertices at one point
/// included.
#[test]
fn the_nested_sums_see_what_the_value_of_every_chain_sees() {
    let case = named("steady");
    let grid = Grid::small();
    let frozen = freeze(&case, &grid, Solver::Ppsc, 2, &grid.steps());
    let (lines, state) = primitive(&frozen);
    let points = [
        Point {
            branch: Branch::Forward,
            index: 0,
        },
        Point {
            branch: Branch::Forward,
            index: 1,
        },
        Point {
            branch: Branch::Forward,
            index: grid.nt,
        },
        Point {
            branch: Branch::Imaginary,
            index: 0,
        },
        Point {
            branch: Branch::Imaginary,
            index: 1,
        },
        Point {
            branch: Branch::Imaginary,
            index: grid.ntau,
        },
        Point {
            branch: Branch::Backward,
            index: grid.nt,
        },
        Point {
            branch: Branch::Backward,
            index: 3,
        },
    ];
    for order in [1usize, 2, 3] {
        let chains = nqist::tci::integrand::self_energy(state.hs, &lines, order);
        for out in 0..state.hs.ns() {
            let own: Vec<_> = chains
                .iter()
                .filter(|skeleton| skeleton.out == out)
                .collect();
            if own.is_empty() {
                continue;
            }
            let size = state.hs.sectors[out].dim.pow(2);
            let count = own[0].ops.len();
            let assignments = points.len().pow(count as u32);
            let mut nested = nqist::tci::integrand::Nested::new(&state, &own);
            let mut z = vec![points[0]; count];
            let mut data = vec![Complex::ZERO; size];
            let mut want = vec![Complex::ZERO; size];
            for code in 0..assignments {
                let mut code = code;
                for site in &mut z {
                    *site = points[code % points.len()];
                    code /= points.len();
                }
                for level in 0..count - 1 {
                    nested.enter(level, &z);
                }
                nested.point(&z, &mut data);
                want.fill(Complex::ZERO);
                for skeleton in &own {
                    let value = skeleton.value(&state, &z, Coincident::Later);
                    for (entry, element) in want.iter_mut().zip(value.raw()) {
                        *entry += *element * Complex::ONE;
                    }
                }
                for (got, want) in data.iter().zip(&want) {
                    assert_eq!(
                        (got.re.to_bits(), got.im.to_bits()),
                        (want.re.to_bits(), want.im.to_bits()),
                        "the order {order}, the sector {out}, the sites {z:?}"
                    );
                }
            }
            if order == 1 {
                // The chain against the contour, the lesser self-energy:
                // its start is the latest of its vertices named on the
                // forward branch. The rule of the grid keeps the order of
                // the positions at a point of the imaginary axis and for a
                // pair named on both branches at the turning point, where
                // `value` takes `Coincident::Earlier` as the tie of the
                // positions: such pairs are left out.
                let mut against =
                    nqist::tci::integrand::Nested::new(&state, &own).in_order(Coincident::Earlier);
                let real = |branch: Branch| branch != Branch::Imaginary;
                let mut compared = 0usize;
                for code in 0..assignments {
                    let mut code = code;
                    for site in &mut z {
                        *site = points[code % points.len()];
                        code /= points.len();
                    }
                    let differs = z[0].index == z[1].index
                        && ((z[0].branch == z[1].branch && !real(z[0].branch))
                            || (real(z[0].branch)
                                && real(z[1].branch)
                                && z[0].branch != z[1].branch
                                && (z[0].index == 0 || z[0].index == grid.nt)));
                    if differs {
                        continue;
                    }
                    compared += 1;
                    against.enter(0, &z);
                    against.point(&z, &mut data);
                    want.fill(Complex::ZERO);
                    for skeleton in &own {
                        let value = skeleton.value(&state, &z, Coincident::Earlier);
                        for (entry, element) in want.iter_mut().zip(value.raw()) {
                            *entry += *element * Complex::ONE;
                        }
                    }
                    for (got, want) in data.iter().zip(&want) {
                        assert_eq!(
                            (got.re.to_bits(), got.im.to_bits()),
                            (want.re.to_bits(), want.im.to_bits()),
                            "the chain against the contour, the sector {out}, the sites {z:?}"
                        );
                    }
                }
                println!(
                    "the chain against the contour: {compared} of {assignments} assignments of the sector {out} agree bit for bit"
                );
            }
            println!(
                "the nested sums: the order {order}, the sector {out}: {} chains over {assignments} assignments, bit for bit",
                own.len()
            );
        }
    }
}

/// The left-mixing rows of the Green's function at the second order,
/// built from the rings on the state of the native solver of that order,
/// against the rows that solver stores: the second order is the
/// conjugate of the rings at the mirrored point of the imaginary axis,
/// the real vertex in front of the vertex annihilation and the vertex
/// creation on the backward branch. Away from the start-up bands of the
/// two axes the weights are the native regular rows and the rings are
/// the native ones: measured 2.0e-12 and 2.8e-12, the round-off of the
/// two summations. Inside them the rings are integrated as the reference
/// kernel integrates them, the start-up row over the real stretch, whose
/// nodes reach up to the window, `kt` sub-intervals of a short imaginary
/// stretch and the boundary convolution of the window: measured there
/// 3.2e-12 and 3.6e-12 (by the polynomial rows over the nodes of each
/// stretch alone, 3.8e-6). At the origin
/// `G^|(0, k) = -i G^M(ntau - k)` to 8.6e-12; the other sign misses the
/// identity by the whole size of the value.
#[test]
#[ignore = "release: the left-mixing rows of the Green's function at the second order at every point of the imaginary axis, 2 s; registered in scripts/heavy_gates.list"]
fn the_second_order_rings_are_the_native_left_mixing_rows() {
    let grid = Grid::small();
    // The steps of the grid, the origin in front.
    let mut steps = [0; 4];
    steps[1..].copy_from_slice(&grid.steps());
    for name in ["steady", "switch"] {
        let case = named(name);
        let native = freeze(&case, &grid, Solver::Ppsc, 2, &steps);
        let (lines, state) = primitive(&native);
        let rings = green_of(&lines, &state, &grid);
        let order = std::num::NonZeroUsize::new(2).unwrap();
        // The orders beyond the third are refused; the third order stands
        // in `the_rings_of_the_third_order_are_the_ones_of_the_xca_engine`.
        assert!(
            rings
                .left(0, std::num::NonZeroUsize::new(4).unwrap(), 0, 0)
                .is_err()
        );
        // Inside the bands and away from them; and at the origin the
        // distance of the left mixing from `-i` and from `i` times the
        // Matsubara component at the mirrored point.
        let mut worst = [0.0f64; 2];
        let mut contact = [0.0f64; 2];
        let mut largest = 0.0f64;
        for (k, &n) in steps.iter().enumerate() {
            for spin in 0..2 {
                for m in 0..=grid.ntau {
                    let left = rings.left(spin, order, n, m).unwrap();
                    let stored = native.green[spin].left(k)[m];
                    // Away from the bands: the real step and both
                    // stretches of the imaginary axis long enough.
                    let band =
                        usize::from(n >= grid.kt && m >= grid.kt && grid.ntau - m >= grid.kt);
                    worst[band] = worst[band].max(size(left - stored));
                    largest = largest.max(size(stored));
                    if n == 0 && m >= grid.kt && grid.ntau - m >= grid.kt {
                        let matsubara = rings.matsubara(spin, order, grid.ntau - m).unwrap();
                        contact[0] = contact[0].max(size(left + Complex::I * matsubara));
                        contact[1] = contact[1].max(size(left - Complex::I * matsubara));
                    }
                }
            }
        }
        println!(
            "{name}: the left mixing away from the bands {:.3e}, inside them {:.3e}, against rows of {:.3e}; at the origin against -i times the Matsubara component {:.3e}, against i times it {:.3e}",
            worst[1], worst[0], largest, contact[0], contact[1]
        );
        assert!(
            worst[1] < 1e-11,
            "{name}: the left mixing away from the bands: {:.3e}",
            worst[1]
        );
        assert!(
            worst[0] < 1e-10,
            "{name}: the left mixing inside the bands: {:.3e}",
            worst[0]
        );
        assert!(
            contact[0] < 1e-11,
            "{name}: the contact at the origin: {:.3e}",
            contact[0]
        );
        assert!(
            contact[1] > 0.1,
            "{name}: the contact at the origin with the other sign: {:.3e}",
            contact[1]
        );
    }
}

/// The largest distance of two slices of complex numbers.
fn distance_of(x: &[Complex], y: &[Complex]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(a, b)| size(*a - *b))
        .fold(0.0f64, f64::max)
}

/// The largest deviations between two frozen states of one case on one
/// grid: the propagators on every row and point, the self-energies there,
/// the rows of the Green's functions of `steps`, and the observables.
fn gaps_between(a: &Frozen, b: &Frozen, steps: &[usize]) -> [f64; 4] {
    let (nt, ntau) = (a.grid.nt as i64, a.grid.ntau as i64);
    let mut worst = [0.0f64; 4];
    let families = [(&a.pp_g, &b.pp_g), (&a.pp_sigma, &b.pp_sigma)];
    for (kind, (one, two)) in families.into_iter().enumerate() {
        for (x, y) in one.iter().zip(two) {
            for m in 0..=ntau {
                worst[kind] = worst[kind].max(distance_of(
                    x.mat.block(m as usize),
                    y.mat.block(m as usize),
                ));
            }
            for n in 0..=nt {
                for j in 0..=n {
                    worst[kind] = worst[kind]
                        .max(distance_of(
                            x.ret.raw_block_at(n, j),
                            y.ret.raw_block_at(n, j),
                        ))
                        .max(distance_of(
                            x.less.raw_block_at(j, n),
                            y.less.raw_block_at(j, n),
                        ));
                }
                for m in 0..=ntau {
                    worst[kind] = worst[kind].max(distance_of(
                        x.lmix.raw_block_at(n, m),
                        y.lmix.raw_block_at(n, m),
                    ));
                }
            }
        }
    }
    for spin in 0..2 {
        for k in 0..steps.len() {
            worst[2] = worst[2]
                .max(distance_of(a.green[spin].ret(k), b.green[spin].ret(k)))
                .max(distance_of(a.green[spin].less(k), b.green[spin].less(k)))
                .max(distance_of(a.green[spin].left(k), b.green[spin].left(k)));
        }
    }
    for (x, y) in a.observables.iter().zip(&b.observables) {
        for d in [
            x.n_up - y.n_up,
            x.n_dn - y.n_dn,
            x.docc - y.docc,
            x.e_int - y.e_int,
        ] {
            worst[3] = worst[3].max(d.abs());
        }
    }
    worst
}

const THROUGH_NQIST: [&str; 4] = [
    "the propagators",
    "the self-energies",
    "the rows of the Green's functions",
    "the observables",
];

/// The limits of gate B per quantity, above the measured deviations by a
/// factor of three at least: measured on the release build `2.5e-7`,
/// `1.4e-6`, `1.7e-7` and `2.0e-7` on the steady case, `6.4e-6`, `2.1e-5`,
/// `1.5e-5` and `2.3e-5` on the switch case (for the rows of the Green's
/// functions `3.7e-6` and `8.2e-5` before the rings took the start-up rows
/// of the reference kernel).
const WITHIN_DISCRETIZATION: [f64; 4] = [2e-5, 7e-5, 5e-5, 8e-5];

/// Gate A of the TCI family: `Solver::Tci` at the first order, driven by
/// the steps of nQIST (`pp_step`, `get_spgf`) through the equilibrium
/// loop, the start window and the real-time steps, is the native NCA: the
/// chains and the rings of the first order are the products of the
/// propagators, and the Dyson equation, the normalization and the density
/// matrix are the ones of nQIST. Measured (release): at most 2.4e-14 on
/// the four quantities, seven Matsubara steps as the native loop.
#[test]
fn the_tci_family_at_the_first_order_is_the_native_nca_through_the_steps_of_nqist() {
    let grid = Grid::small();
    let steps = grid.steps();
    for name in ["steady", "switch"] {
        let case = named(name);
        let native = freeze(&case, &grid, Solver::Ppsc, 1, &steps);
        let tci = freeze(&case, &grid, Solver::Tci, 1, &steps);
        let gap = gaps_between(&tci, &native, &steps);
        println!(
            "{name}: Solver::Tci at the first order against the native NCA: the propagators {:.3e}, the self-energies {:.3e}, the rows of the Green's functions {:.3e}, the observables {:.3e}; {} and {} iterations",
            gap[0], gap[1], gap[2], gap[3], tci.iterations, native.iterations
        );
        for (what, gap) in THROUGH_NQIST.iter().zip(gap.iter()) {
            assert!(
                *gap < 1e-12,
                "{name}: {what} of Solver::Tci against the native NCA: {:.3e}",
                gap
            );
        }
    }
}

/// Gate B of the TCI family: `Solver::Tci` at the second order, driven by
/// the steps of nQIST like gate A, is the native OCA up to the
/// discretizations: the Matsubara self-energy by the integrals of Form S
/// and the real-time rows by the rule of the grid against the native
/// kernels, with the start-up bands where the two rules differ. Measured
/// (release): the steady case 2.5e-7, 1.4e-6, 3.7e-6 and 2.0e-7, the
/// switch one 6.4e-6, 2.1e-5, 8.2e-5 and 2.3e-5 (the self-energy is
/// compared on every row); seven Matsubara steps as the native loop. The
/// bath lines at equal times are the ones of the native kernels (`equal_time`
/// for the chains of the first order, `Nested::in_order` for the others);
/// with the components at the point the self-energy stood 1.5e-4 and
/// 3.0e-4 away.
#[test]
#[ignore = "release: Solver::Tci at the second order through the equilibrium loop, the start window and the real-time steps against the native OCA, 40 s; registered in scripts/heavy_gates.list"]
fn the_tci_family_at_the_second_order_is_the_native_oca_through_the_steps_of_nqist() {
    let grid = Grid::small();
    let steps = grid.steps();
    for name in ["steady", "switch"] {
        let case = named(name);
        let native = freeze(&case, &grid, Solver::Ppsc, 2, &steps);
        let tci = freeze(&case, &grid, Solver::Tci, 2, &steps);
        let gap = gaps_between(&tci, &native, &steps);
        println!(
            "{name}: Solver::Tci at the second order against the native OCA: the propagators {:.3e}, the self-energies {:.3e}, the rows of the Green's functions {:.3e}, the observables {:.3e}; {} and {} iterations",
            gap[0], gap[1], gap[2], gap[3], tci.iterations, native.iterations
        );
        for ((what, gap), limit) in THROUGH_NQIST
            .iter()
            .zip(gap.iter())
            .zip(WITHIN_DISCRETIZATION.iter())
        {
            assert!(
                *gap < *limit,
                "{name}: {what} of Solver::Tci against the native OCA: {:.3e}",
                gap
            );
        }
    }
}

/// The grid of the DMFT quench of gate C: the small grid of the TCI dimer
/// bench, `(nt, ntau, h, kt)`.
const DMFT_GRID: (usize, usize, f64, usize) = (16, 64, 0.05, 5);

/// The state of one DMFT quench of the single-band Hubbard model on the
/// Bethe lattice at the end of its real-time stage: the interaction quench
/// `U = 3.0 -> 3.5` of the benchmark case `quench_u35` at half filling and
/// `beta = 5`, through the drivers of nQIST.
struct Dmft {
    /// The Matsubara steps of the equilibrium loop and whether it settled.
    steps: usize,
    settled: bool,
    /// The local Green's function, the hybridization and its backward
    /// channel.
    gloc: kadanoffbaym::types::ContourGreen,
    delta: kadanoffbaym::types::ContourGreen,
    delta_cc: kadanoffbaym::types::ContourGreen,
    /// The propagators per sector.
    pp_g: Vec<kadanoffbaym::types::PseudoGreen>,
    /// The observables `[n_up, n_dn, docc, e_int]` of every real-time step.
    observables: Vec<[f64; 4]>,
}

/// The DMFT quench with the solver family `solver` at the order `order`:
/// the equilibrium loop, the start window and the real-time steps of nQIST
/// (the linear mixing 0.5 and the criterion 1e-8 of the benchmark case,
/// two iterations per real-time step).
fn dmft_quench(solver: Solver, order: usize) -> Dmft {
    let (nt, ntau, h, kt) = DMFT_GRID;
    let hs = nqist::hilbert::build(1, nqist::hilbert::SectorClass::SpinResolved);
    // The interaction before and after the quench: `u[0]` is the value of
    // the equilibrium.
    let mut u = vec![3.5; nt + 2];
    u[0] = 3.0;
    let eps = vec![0.0; nt + 2];
    let mut run = nqist::solver::ImpuritySolver::with_solver(
        nt,
        ntau,
        5.0,
        h,
        kt,
        solver,
        order,
        hs,
        nqist::hamilton::LocalHamiltonian::SingleBand {
            mu: 0.0,
            u,
            eps_up: eps.clone(),
            eps_do: eps,
        },
    );
    let (log, mut gloc, mut delta, mut delta_cc) =
        nqist::dmft::run_equilibrium(&mut run, 0.5, 1e-8, 100);
    let (steps, settled) = (log.iter_lines.len(), log.converged);
    let _start =
        nqist::dmft::run_start_window(&mut run, &mut gloc, &mut delta, &mut delta_cc, 1e-8, 100);
    let mut observables = Vec::new();
    let _lines = nqist::dmft::run_realtime(
        &mut run,
        &mut gloc,
        &mut delta,
        &mut delta_cc,
        2,
        (kt + 1) as i64,
        nt as i64,
        |tstp, run, _, _| {
            let obs = nqist::observable::update_exp_vals(run, tstp);
            observables.push([obs.n_up, obs.n_dn, obs.docc, obs.e_int]);
        },
    );
    Dmft {
        steps,
        settled,
        gloc,
        delta,
        delta_cc,
        pp_g: run.pp_g.clone(),
        observables,
    }
}

/// The largest distance of two contour Green's functions on every
/// Matsubara point and on every row of the real times.
fn distance_of_greens(
    a: &kadanoffbaym::types::ContourGreen,
    b: &kadanoffbaym::types::ContourGreen,
) -> f64 {
    let (nt, ntau) = (DMFT_GRID.0 as i64, DMFT_GRID.1 as i64);
    let mut worst = 0.0f64;
    for m in 0..=ntau {
        worst = worst.max(distance_of(
            a.mat.block(m as usize),
            b.mat.block(m as usize),
        ));
    }
    for n in 0..=nt {
        for j in 0..=n {
            worst = worst
                .max(distance_of(
                    a.ret.raw_block_at(n, j),
                    b.ret.raw_block_at(n, j),
                ))
                .max(distance_of(
                    a.less.raw_block_at(j, n),
                    b.less.raw_block_at(j, n),
                ));
        }
        for m in 0..=ntau {
            worst = worst.max(distance_of(
                a.lmix.raw_block_at(n, m),
                b.lmix.raw_block_at(n, m),
            ));
        }
    }
    worst
}

/// The largest distance of the propagators of two solvers on every
/// Matsubara point and on every row of the real times.
fn distance_of_propagators(
    a: &[kadanoffbaym::types::PseudoGreen],
    b: &[kadanoffbaym::types::PseudoGreen],
) -> f64 {
    let (nt, ntau) = (DMFT_GRID.0 as i64, DMFT_GRID.1 as i64);
    let mut worst = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        for m in 0..=ntau {
            worst = worst.max(distance_of(
                x.mat.block(m as usize),
                y.mat.block(m as usize),
            ));
        }
        for n in 0..=nt {
            for j in 0..=n {
                worst = worst
                    .max(distance_of(
                        x.ret.raw_block_at(n, j),
                        y.ret.raw_block_at(n, j),
                    ))
                    .max(distance_of(
                        x.less.raw_block_at(j, n),
                        y.less.raw_block_at(j, n),
                    ));
            }
            for m in 0..=ntau {
                worst = worst.max(distance_of(
                    x.lmix.raw_block_at(n, m),
                    y.lmix.raw_block_at(n, m),
                ));
            }
        }
    }
    worst
}

/// What gate C compares, in the order of [`dmft_gap`].
const THROUGH_DMFT: [&str; 5] = [
    "Gloc",
    "Delta",
    "Delta_cc",
    "the propagators",
    "the observables",
];

/// The largest deviations between two DMFT quenches of one case, in the
/// order of [`THROUGH_DMFT`].
fn dmft_gap(a: &Dmft, b: &Dmft) -> [f64; 5] {
    let observables = a
        .observables
        .iter()
        .zip(&b.observables)
        .map(|(x, y)| {
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max);
    [
        distance_of_greens(&a.gloc, &b.gloc),
        distance_of_greens(&a.delta, &b.delta),
        distance_of_greens(&a.delta_cc, &b.delta_cc),
        distance_of_propagators(&a.pp_g, &b.pp_g),
        observables,
    ]
}

/// Gate C of the TCI family at the first order: `Solver::Tci` inside the
/// DMFT loop of nQIST (`run_equilibrium`, `run_start_window`,
/// `run_realtime`; the code of the loop untouched) is the native NCA run
/// of the same loop: the same Matsubara steps, then the local Green's
/// function, the hybridization and the observables equal to the machine
/// precision.
#[test]
fn the_tci_family_in_the_dmft_loop_of_nqist_at_the_first_order_is_the_native_nca_run() {
    let native = dmft_quench(Solver::Ppsc, 1);
    let tci = dmft_quench(Solver::Tci, 1);
    let gap = dmft_gap(&tci, &native);
    println!(
        "Solver::Tci at the first order in the DMFT loop against the native NCA run: {} and {} Matsubara steps, settled {} and {}; {}",
        tci.steps,
        native.steps,
        tci.settled,
        native.settled,
        THROUGH_DMFT
            .iter()
            .zip(gap.iter())
            .map(|(what, gap)| format!("{what} {gap:.3e}"))
            .collect::<Vec<String>>()
            .join(", ")
    );
    assert!(native.settled, "the native run did not settle");
    assert_eq!((tci.steps, tci.settled), (native.steps, native.settled));
    for (what, gap) in THROUGH_DMFT.iter().zip(gap.iter()) {
        assert!(
            *gap < 1e-12,
            "{what} of Solver::Tci against the native NCA run: {:.3e}",
            gap
        );
    }
}

/// The limits of gate C at the second order per quantity of
/// [`THROUGH_DMFT`], above the measured deviations by a factor of four at
/// least: measured on the release build `3.4e-5` for the local Green's
/// function and the two baths, the deviation the Matsubara stage leaves,
/// `5.9e-6` for the propagators and `4.9e-6` for the observables (`1.3e-4`
/// and `1.4e-4` before the rings took the rows of the reference kernel).
const WITHIN_DMFT: [f64; 5] = [1.5e-4, 1.5e-4, 1.5e-4, 3e-5, 2.5e-5];

/// Gate C of the TCI family at the second order: `Solver::Tci` inside the
/// DMFT loop of nQIST is the native OCA run of the same loop up to the
/// discretizations of the kernels; the NCA run is not its reference.
/// Measured (release): Gloc, Delta and Delta_cc 4.5e-5, 4.5e-5 and 4.7e-5,
/// the propagators 1.3e-4, the observables 1.4e-4; the NCA run 1.5e-1 away
/// in Gloc.
#[test]
#[ignore = "release: Solver::Tci at the second order through the DMFT loop of nQIST against the native OCA, 65 s; registered in scripts/heavy_gates.list"]
fn the_tci_family_in_the_dmft_loop_of_nqist_at_the_second_order_is_the_native_oca_run() {
    let native = dmft_quench(Solver::Ppsc, 2);
    let tci = dmft_quench(Solver::Tci, 2);
    let gap = dmft_gap(&tci, &native);
    let wrong = dmft_gap(&tci, &dmft_quench(Solver::Ppsc, 1));
    println!(
        "Solver::Tci at the second order in the DMFT loop against the native OCA run: {} and {} Matsubara steps, settled {} and {}; {}; against the native NCA run: {}",
        tci.steps,
        native.steps,
        tci.settled,
        native.settled,
        THROUGH_DMFT
            .iter()
            .zip(gap.iter())
            .map(|(what, gap)| format!("{what} {gap:.3e}"))
            .collect::<Vec<String>>()
            .join(", "),
        THROUGH_DMFT
            .iter()
            .zip(wrong.iter())
            .map(|(what, gap)| format!("{what} {gap:.3e}"))
            .collect::<Vec<String>>()
            .join(", ")
    );
    assert!(native.settled, "the native run did not settle");
    assert_eq!((tci.steps, tci.settled), (native.steps, native.settled));
    for ((what, gap), limit) in THROUGH_DMFT.iter().zip(gap.iter()).zip(WITHIN_DMFT.iter()) {
        assert!(
            *gap < *limit,
            "{what} of Solver::Tci against the native OCA run: {:.3e}",
            gap
        );
    }
    assert!(
        wrong[0] > 1e-2,
        "Gloc of Solver::Tci at the second order against the NCA run: {:.3e}",
        wrong[0]
    );
}

/// The self-energy of the third order by the rule of the grid against the
/// XCA engine on a frozen real-time state of the third order: the
/// third-order term of the chains (`order 3` minus `order 2` of the same
/// rule) against the third-order term the engine stores (its rows minus
/// `order 2` of the chains on the same propagators), component by
/// component and class of entries: off the start-up bands, next to the
/// diagonal or at the far end of the imaginary axis, an end in the first
/// steps, at equal times. Measured (release): the greater component
/// 3.9e-8, 3.8e-7, 3.6e-8 and 4e-12 apart of terms 1.6e-5, 2.8e-7,
/// 5.4e-5 and 0; the lesser one 6.3e-8, 6.2e-8, 2.6e-7 and 6.1e-8 of
/// 9.1e-4, 9.0e-4, 9.3e-4 and 9.0e-4; the left mixing 8.1e-8, 1.5e-7 and
/// 1.5e-7 of 2.2e-4, 5.5e-5 and 2.0e-4. The greater component next to
/// the diagonal carries no information on the third order: at the
/// distance of one step the chains give at most 4e-9 while the
/// subtraction leaves up to 3.8e-7 on the side of the engine, as large as
/// the difference of the two rules inside the band at the second order.
/// A factor of the third order off by `i`, `-1` or `-i` would stand at
/// least 1.4 times the term apart. The fourth order is still refused.
#[test]
#[ignore = "release: the third order by the rule of the grid on a frozen XCA state, 40 s; registered in scripts/heavy_gates.list"]
fn the_third_order_self_energy_by_the_rule_of_the_grid_is_the_xca_one() {
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Xca, 3, &[]);
    let (lines, state) = primitive(&frozen);
    // Everything by the rule of the grid.
    let sigma = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let (second, third, fourth) = (
        std::num::NonZeroUsize::new(2).unwrap(),
        std::num::NonZeroUsize::new(3).unwrap(),
        std::num::NonZeroUsize::new(4).unwrap(),
    );
    // The fourth order is still refused on the real times.
    for refused in [
        sigma.greater(0, fourth, 16, 10).is_err(),
        sigma.lesser(0, fourth, 16, 10).is_err(),
        sigma.left(0, fourth, 10, 32).is_err(),
    ] {
        assert!(refused, "the fourth order is built on the real times");
    }
    // The classes of entries.
    const OFF: usize = 0;
    const NEAR: usize = 1;
    const EARLY: usize = 2;
    const EQUAL: usize = 3;
    const CLASSES: [&str; 4] = [
        "off the band",
        "next to the diagonal or at the far end of the axis",
        "an end in the first steps",
        "at equal times",
    ];
    const COMPONENTS: [&str; 3] = ["the greater", "the lesser", "the left mixing"];
    // Per component and class: the limit of the distance of the two
    // third-order terms and the smallest term a class must show (0:
    // none); the left-mixing component has no entry at equal times.
    const WITHIN: [[[f64; 2]; 4]; 3] = [
        [[2e-7, 1e-5], [2e-6, 0.0], [2e-7, 1e-5], [1e-9, 0.0]],
        [[3e-7, 5e-4], [3e-7, 5e-4], [1e-6, 5e-4], [3e-7, 5e-4]],
        [[4e-7, 1e-4], [7e-7, 1e-5], [7e-7, 1e-4], [0.0, 0.0]],
    ];
    let (kt, ntau) = (grid.kt, grid.ntau);
    let on_the_real = |n: usize, j: usize| {
        if n == j {
            EQUAL
        } else if j < kt {
            EARLY
        } else if n - j < kt {
            NEAR
        } else {
            OFF
        }
    };
    let on_the_axis = |n: usize, m: usize| {
        if n < kt {
            EARLY
        } else if ntau - m < kt {
            NEAR
        } else {
            OFF
        }
    };
    // Per component and class: the largest third-order term and the
    // largest distance of the two.
    let mut seen = [[[0.0f64; 2]; 4]; 3];
    let mut see = |component: usize, class: usize, mine: Complex, theirs: Complex| {
        seen[component][class][0] = seen[component][class][0].max(size(mine));
        seen[component][class][1] = seen[component][class][1].max(size(mine - theirs));
    };
    for s in 0..frozen.hs.ns() {
        let stored: &dyn Stored = &frozen.pp_sigma[s];
        for (n, j) in [
            (16usize, 5usize),
            (16, 10),
            (10, 5),
            (16, 15),
            (16, 12),
            (16, 1),
            (16, 16),
        ] {
            let (above, chains_second, chains_third) = (
                stored.greater(Element::SCALAR, n, j),
                sigma.greater(s, second, n, j).unwrap().get(0, 0),
                sigma.greater(s, third, n, j).unwrap().get(0, 0),
            );
            let (mine, theirs) = (chains_third - chains_second, above - chains_second);
            let class = on_the_real(n, j);
            println!(
                "the greater component, the sector {s}, ({n}, {j}), the class {class}: the chains {mine}, the engine {theirs}"
            );
            see(0, class, mine, theirs);
        }
        for (n, j) in [(16usize, 10usize), (16, 15), (16, 1), (16, 16)] {
            let (below, chains_second, chains_third) = (
                stored.lesser(Element::SCALAR, j, n),
                sigma.lesser(s, second, n, j).unwrap().get(0, 0),
                sigma.lesser(s, third, n, j).unwrap().get(0, 0),
            );
            let (mine, theirs) = (chains_third - chains_second, below - chains_second);
            let class = on_the_real(n, j);
            println!(
                "the lesser component, the sector {s}, ({n}, {j}), the class {class}: the chains {mine}, the engine {theirs}"
            );
            see(1, class, mine, theirs);
        }
        for (n, m) in [
            (10usize, 32usize),
            (10, 56),
            (16, 60),
            (3, 32),
            (3, 60),
            (0, 32),
        ] {
            let (mixed, chains_second, chains_third) = (
                stored.left(Element::SCALAR, n, m),
                sigma.left(s, second, n, m).unwrap().get(0, 0),
                sigma.left(s, third, n, m).unwrap().get(0, 0),
            );
            let (mine, theirs) = (chains_third - chains_second, mixed - chains_second);
            let class = on_the_axis(n, m);
            println!(
                "the left-mixing component, the sector {s}, ({n}, {m}), the class {class}: the chains {mine}, the engine {theirs}"
            );
            see(2, class, mine, theirs);
        }
    }
    for (component, what) in COMPONENTS.into_iter().enumerate() {
        for (class, where_) in CLASSES.into_iter().enumerate() {
            // `seen` keeps the largest term first, the distance after.
            let [largest, apart] = seen[component][class];
            println!("{what} component, {where_}: {apart:.3e} apart of {largest:.3e}");
            if (component, class) == (2, EQUAL) {
                continue;
            }
            let [limit, least] = WITHIN[component][class];
            assert!(
                largest >= least,
                "{what} component, {where_}: the third-order term {largest:.3e} is below {least:.1e}"
            );
            assert!(
                apart < limit,
                "{what} component, {where_}: {apart:.3e} apart, the limit {limit:.1e}"
            );
        }
    }
}

/// The rows of the Green's function by the rings of the TCI against the
/// native kernel, on the inputs the loop hands them, from the start
/// window on. In the start window: the rows of the steps `0..=kt` after
/// the first iteration, by the body of `run_start_window`, the bath
/// advanced by the rows of the native kernel, and on the inputs its last
/// iteration leaves. In the real-time steps: after the first iteration of
/// every step, with the row of the bath still zero and the propagators
/// just solved on a zero row of the self-energy, and after the last one,
/// with the row written. The entries lie off the band, near the diagonal,
/// with an end in the first steps of the grid, or at equal times; the
/// left-mixing row stands apart. Measured on the release build: the rows
/// of the start window within 2.2e-16 of the native kernel after the
/// first iteration and within 1.1e-9 on the inputs its last iteration
/// leaves; over the steps 6 to 12 of `DMFT_GRID` the retarded and the
/// lesser entries within 3.8e-9 in every class, at equal times to 1e-16;
/// the left-mixing row within 1.9e-9, the round-off of the summations,
/// once the rings integrate the short stretches of the imaginary axis as
/// the reference kernel does (by the rows of the grid alone, 2.7e-5).
#[test]
#[ignore = "release: the rows of the Green's function of the rings at the second order against the native kernel on the inputs of the DMFT loop of nQIST, from the start window on, 3 s; registered in scripts/heavy_gates.list"]
fn the_rings_of_the_green_function_stand_with_the_native_kernel_on_the_bath_of_the_loop() {
    let (nt, ntau, h, kt) = DMFT_GRID;
    let (first, band) = ((kt + 1) as i64, kt as i64);
    let build = |solver: Solver, order: usize| -> nqist::solver::ImpuritySolver {
        let hs = nqist::hilbert::build(1, nqist::hilbert::SectorClass::SpinResolved);
        let mut u = vec![3.5; nt + 2];
        u[0] = 3.0;
        let eps = vec![0.0; nt + 2];
        nqist::solver::ImpuritySolver::with_solver(
            nt,
            ntau,
            5.0,
            h,
            kt,
            solver,
            order,
            hs,
            nqist::hamilton::LocalHamiltonian::SingleBand {
                mu: 0.0,
                u,
                eps_up: eps.clone(),
                eps_do: eps,
            },
        )
    };

    fn show(z: Complex) -> String {
        format!("({:+.6e}, {:+.6e})", z.re, z.im)
    }

    // One iteration of a real-time step of `run_realtime`.
    fn iterate(
        run: &mut nqist::solver::ImpuritySolver,
        gloc: &mut kadanoffbaym::types::ContourGreen,
        delta: &mut kadanoffbaym::types::ContourGreen,
        delta_cc: &mut kadanoffbaym::types::ContourGreen,
        tstp: i64,
    ) {
        let pp_ints = nqist::dmft::get_pp_ints(delta, delta_cc, run);
        run.pp_step(tstp, &pp_ints);
        let verts = nqist::dmft::get_gf_verts(run);
        let gf = run.get_spgf(&verts, tstp, &pp_ints);
        nqist::dmft::set_gloc_row(gloc, &gf[0]);
        let ts = kadanoffbaym::storage::timestep_at(gloc, tstp);
        kadanoffbaym::storage::set_timestep_at(delta, &ts);
        nqist::dmft::set_bwd_from_fwd_tstp(tstp, delta_cc, delta);
    }

    // The rows at `n` by the native kernel and by the rings of the TCI,
    // on the same propagators and the same bath.
    fn rows(
        n: i64,
        run: &nqist::solver::ImpuritySolver,
        delta: &kadanoffbaym::types::ContourGreen,
        delta_cc: &kadanoffbaym::types::ContourGreen,
        build: &dyn Fn(Solver, usize) -> nqist::solver::ImpuritySolver,
    ) -> [kadanoffbaym::types::GreenTimeStep; 2] {
        let mut out = Vec::new();
        for family in [Solver::Ppsc, Solver::Tci] {
            let mut solver = build(family, 2);
            solver.pp_g = run.pp_g.clone();
            let verts = nqist::dmft::get_gf_verts(&solver);
            let pp_ints = nqist::dmft::get_pp_ints(delta, delta_cc, &solver);
            out.push(solver.get_spgf(&verts, n, &pp_ints).remove(0));
        }
        [out.remove(0), out.remove(0)]
    }

    // The largest distance of two rows per class of entries, the retarded
    // and the lesser one pooled, and where it lies: off the band, near
    // the diagonal, with an end in the first steps, at equal times, and
    // of the left-mixing row.
    fn gaps(
        a: &kadanoffbaym::types::GreenTimeStep,
        b: &kadanoffbaym::types::GreenTimeStep,
        band: i64,
    ) -> ([f64; 5], [String; 5]) {
        let n = a.tstp as i64;
        let mut worst = [0.0f64; 5];
        let mut place = std::array::from_fn(|_| String::new());
        let mut see = |class: usize, kind: &str, at: i64, p: Complex, q: Complex| {
            if size(p - q) > worst[class] {
                worst[class] = size(p - q);
                place[class] = format!("{kind} at {at}: {} against {}", show(p), show(q));
            }
        };
        for j in 0..=n {
            let class = if j == n {
                3
            } else if j < band {
                2
            } else if n - j < band {
                1
            } else {
                0
            };
            let i = a.ret.idx(n, j);
            see(class, "ret", j, a.ret.block(i)[0], b.ret.block(i)[0]);
            let i = a.less.idx(j, n);
            see(class, "less", j, a.less.block(i)[0], b.less.block(i)[0]);
        }
        for m in 0..=a.ntau as i64 {
            see(
                4,
                "lmix",
                m,
                a.lmix.raw_block_at(0, m)[0],
                b.lmix.raw_block_at(0, m)[0],
            );
        }
        (worst, place)
    }

    let mut run = build(Solver::Ppsc, 2);
    let out = nqist::dmft::run_equilibrium(&mut run, 0.5, 1e-8, 100);
    let (mut gloc, mut delta, mut delta_cc) = (out.1, out.2, out.3);
    let mut held = build(Solver::Ppsc, 2);
    let (last, rounds) = (2 * kt as i64 + 2, 4);
    let (mut worst, mut place): ([f64; 5], [String; 5]) = (
        std::array::from_fn(|_| 0.0),
        std::array::from_fn(|_| String::new()),
    );
    let mut note = |what: &str,
                    a: &kadanoffbaym::types::GreenTimeStep,
                    b: &kadanoffbaym::types::GreenTimeStep| {
        let (seen, where_) = gaps(a, b, band);
        println!(
            "{what}: off the band {:.3e}; near the diagonal {:.3e}; an end in the first steps {:.3e}; at equal times {:.3e}; the left-mixing row {:.3e}",
            seen[0], seen[1], seen[2], seen[3], seen[4]
        );
        for k in 0..5 {
            if seen[k] > worst[k] {
                worst[k] = seen[k];
                place[k] = format!("{what}: {}", where_[k]);
            }
        }
    };
    // The first iteration of the start window, by the body of
    // `run_start_window`: the rows of the self-energy up to `kt` on the bath
    // of the equilibrium, then the rows of every step up to `kt` on the
    // same propagators, the bath advanced by the rows of the native kernel.
    run.set_t0();
    {
        let pp_ints = nqist::dmft::get_pp_ints(&delta, &delta_cc, &run);
        run.pp_step(band, &pp_ints);
    }
    held.pp_g = run.pp_g.clone();
    let verts = nqist::dmft::get_gf_verts(&run);
    for n in 0..=band {
        let pair = rows(n, &held, &delta, &delta_cc, &build);
        note(
            &format!("the start window, the step {n}, the first iteration"),
            &pair[0],
            &pair[1],
        );
        let gf = {
            let pp_ints = nqist::dmft::get_pp_ints(&delta, &delta_cc, &run);
            run.get_spgf(&verts, n, &pp_ints).remove(0)
        };
        nqist::dmft::set_gloc_row(&mut gloc, &gf);
        let ts = kadanoffbaym::storage::timestep_at(&gloc, n);
        kadanoffbaym::storage::set_timestep_at(&mut delta, &ts);
        nqist::dmft::set_bwd_from_fwd_tstp(n, &mut delta_cc, &delta);
    }
    let _ =
        nqist::dmft::run_start_window(&mut run, &mut gloc, &mut delta, &mut delta_cc, 1e-8, 100);
    // The rows of the steps up to `kt` on the inputs the start window
    // leaves: the propagators and the bath after its last iteration.
    held.pp_g = run.pp_g.clone();
    for n in 0..=band {
        let pair = rows(n, &held, &delta, &delta_cc, &build);
        note(
            &format!("the start window, the step {n}, after the last iteration"),
            &pair[0],
            &pair[1],
        );
    }
    run.extrapolate_timestep(first - 1);
    for step in first..=last {
        let before = (delta.clone(), delta_cc.clone());
        iterate(&mut run, &mut gloc, &mut delta, &mut delta_cc, step);
        held.pp_g = run.pp_g.clone();
        let once = rows(step, &held, &before.0, &before.1, &build);
        note(
            &format!("step {step}, the inputs of the first iteration"),
            &once[0],
            &once[1],
        );
        for _ in 1..rounds {
            iterate(&mut run, &mut gloc, &mut delta, &mut delta_cc, step);
        }
        held.pp_g = run.pp_g.clone();
        let done = rows(step, &held, &delta, &delta_cc, &build);
        note(
            &format!("step {step}, the inputs of the last iteration"),
            &done[0],
            &done[1],
        );
        run.extrapolate_timestep(step);
    }
    let names = [
        "off the band",
        "near the diagonal",
        "an end in the first steps",
        "at equal times",
        "the left-mixing row",
    ];
    for k in 0..5 {
        println!("the worst {}: {:.3e} at {}", names[k], worst[k], place[k]);
    }
    // The limits: more than twenty-five times the room for the retarded
    // and the lesser entries, five times for the left-mixing row.
    let limits = [1e-7, 1e-7, 1e-7, 1e-7, 1e-8];
    for k in 0..5 {
        assert!(
            worst[k] < limits[k],
            "{}: {:.3e} apart, the limit {:.0e} at {}",
            names[k],
            worst[k],
            limits[k],
            place[k]
        );
    }
}

/// The self-energy of the third order on the unit cube against the XCA
/// engine on a frozen real-time state of the third order, for the entries
/// whose stretch is longer than the layer of the rule of the grid: the
/// greater component between the steps 10 and 16 and the left-mixing
/// component between the step 10 and the middle of the imaginary axis,
/// in every sector. The third-order term of the chains (`order 3` minus
/// `order 2` of the same integrals) stands against the rows the engine
/// stores; the third-order term by the rule of the grid is printed next
/// to them, and the distance of the second order alone, by the cube
/// against the engine of the second order on a frozen state of the
/// second order, as the floor the third order stands on. Measured
/// (release, 32 nodes at the tolerance 1e-4): the greater component
/// 4.1e-8 apart at most of terms 2.4e-8 to 1.4e-6, the left-mixing one
/// 3.2e-8 of terms 4.5e-5 to 2.2e-4; the second order alone 4.1e-8 and
/// 2.9e-8 apart on the same entries: the distance is that of the second
/// order already, between the chains on the stored propagators and the
/// engine, not of the third. The two rules lie within 1.1e-8 of each
/// other in every entry. The same third-order terms at 64 nodes and the
/// tolerance 1e-6 lie within 5.2e-9 of these; there the distance is up
/// to 3e-9 in the sectors 1 and 2 but still 2e-8 to 4e-8 in the sectors
/// 0 and 3, and between the steps 16 and the middle of the axis the
/// left-mixing component stands 1.2e-7 apart. A factor of the third
/// order off by `i`, `-1` or `-i` would stand at least 1.4 times the
/// term apart (measured once: 2.0e-6 of a term of 1.4e-6). The fourth
/// order is refused on the unit cube too. The third order on the unit
/// cube costs from five to twenty-five seconds per entry in a release
/// build: keep this gate small.
#[test]
#[ignore = "release: the third order on the unit cube on a frozen XCA state, 130 s; registered in scripts/heavy_gates.list"]
fn the_third_order_self_energy_on_the_unit_cube_is_the_xca_one() {
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Xca, 3, &[]);
    let (lines, state) = primitive(&frozen);
    // The layer of four steps sends both entries below to the unit cube;
    // the integrals on 32 nodes at the tolerance 1e-4, the looser options
    // the Matsubara test uses at the third order.
    let mut far = sigma_of(&lines, &state, &grid, 4);
    let loose = || nqist::tci::forms::FormOptions {
        sites: 32,
        tolerance: 1e-4,
        search: nqist::tci::PivotSearch::BlockRook,
        checks: 200,
        seed: 0x5EED_0003,
    };
    far.options = loose();
    let near = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let (second, third, fourth) = (
        std::num::NonZeroUsize::new(2).unwrap(),
        std::num::NonZeroUsize::new(3).unwrap(),
        std::num::NonZeroUsize::new(4).unwrap(),
    );
    // The fourth order is refused on the unit cube too.
    for refused in [
        far.greater(0, fourth, 16, 10).is_err(),
        far.left(0, fourth, 10, 32).is_err(),
    ] {
        assert!(refused, "the fourth order is built on the unit cube");
    }
    // The second order alone, by the cube, against the engine of the
    // second order on a frozen state of the second order: the floor the
    // third order stands on.
    let second_order = freeze(&case, &grid, Solver::Xca, 2, &[]);
    let (lines_of_two, state_of_two) = primitive(&second_order);
    let mut below = sigma_of(&lines_of_two, &state_of_two, &grid, 4);
    below.options = loose();
    let mut floor = [0.0f64; 2];
    for s in 0..state_of_two.hs.ns() {
        let stored: &dyn Stored = &second_order.pp_sigma[s];
        floor[0] = floor[0].max(size(
            below.greater(s, second, 16, 10).unwrap().get(0, 0)
                - stored.greater(Element::SCALAR, 16, 10),
        ));
        floor[1] = floor[1].max(size(
            below.left(s, second, 10, 32).unwrap().get(0, 0) - stored.left(Element::SCALAR, 10, 32),
        ));
    }
    println!(
        "the second order by the cube against the engine of the second order: the greater {:.3e} apart, the left mixing {:.3e} apart",
        floor[0], floor[1]
    );
    const COMPONENTS: [&str; 2] = ["the greater", "the left mixing"];
    // Per component: the limit of the distance of the chains to the
    // engine and the smallest third-order term the largest sector must
    // show.
    const WITHIN: [[f64; 2]; 2] = [[1.5e-7, 1e-6], [1.2e-7, 1e-4]];
    // Per component: the largest third-order term and the largest
    // distance of the chains to the engine.
    let (mut largest, mut apart) = ([0.0f64; 2], [0.0f64; 2]);
    let mut see = |component: usize, mine: Complex, chains_third: Complex, stored: Complex| {
        largest[component] = largest[component].max(size(mine));
        apart[component] = apart[component].max(size(chains_third - stored));
    };
    for s in 0..frozen.hs.ns() {
        let stored: &dyn Stored = &frozen.pp_sigma[s];
        let (n, j) = (16usize, 10usize);
        let start = std::time::Instant::now();
        let chains = (
            far.greater(s, second, n, j).unwrap().get(0, 0),
            far.greater(s, third, n, j).unwrap().get(0, 0),
        );
        let by_the_grid = near.greater(s, third, n, j).unwrap().get(0, 0)
            - near.greater(s, second, n, j).unwrap().get(0, 0);
        let above = stored.greater(Element::SCALAR, n, j);
        let (mine, theirs) = (chains.1 - chains.0, above - chains.0);
        println!(
            "the greater component, the sector {s}, ({n}, {j}): by the cube {mine}, by the rule of the grid {by_the_grid}, the engine {theirs}, {:.3e} apart, in {:.1} s",
            size(chains.1 - above),
            start.elapsed().as_secs_f64()
        );
        see(0, mine, chains.1, above);
        let start = std::time::Instant::now();
        // From the step 10 into the middle of the imaginary axis.
        let (r, m) = (10usize, grid.ntau / 2);
        let chains = (
            far.left(s, second, r, m).unwrap().get(0, 0),
            far.left(s, third, r, m).unwrap().get(0, 0),
        );
        let by_the_grid = near.left(s, third, r, m).unwrap().get(0, 0)
            - near.left(s, second, r, m).unwrap().get(0, 0);
        let mixed = stored.left(Element::SCALAR, r, m);
        let (mine, theirs) = (chains.1 - chains.0, mixed - chains.0);
        println!(
            "the left-mixing component, the sector {s}, ({r}, {m}): by the cube {mine}, by the rule of the grid {by_the_grid}, the engine {theirs}, {:.3e} apart, in {:.1} s",
            size(chains.1 - mixed),
            start.elapsed().as_secs_f64()
        );
        see(1, mine, chains.1, mixed);
    }
    for (component, what) in COMPONENTS.into_iter().enumerate() {
        let [limit, least] = WITHIN[component];
        println!(
            "{what} component: {:.3e} apart of {:.3e}",
            apart[component], largest[component]
        );
        assert!(
            largest[component] >= least,
            "{what} component: the third-order term {:.3e} is below {least:.1e}",
            largest[component]
        );
        assert!(
            apart[component] < limit,
            "{what} component: {:.3e} apart, the limit {limit:.1e}",
            apart[component]
        );
    }
}

/// The rings of the third order of the Green's function by the rule of
/// the grid against the XCA engine on frozen states of the third order of
/// the dimer benchmark: on a real-time state the greater, the lesser and
/// the left-mixing component of the entries off the start-up bands, next
/// to the diagonal or at the far end of the imaginary axis, with an end
/// in the first steps and at equal times; on the equilibrium state the
/// Matsubara component off the ends of the axis and next to them. The
/// rings of the orders `1..=3` of the library stand against the rows the
/// engine stores, the term of the third order being the rings of the
/// order 3 minus the ones of the order 2 on the same propagators. Every
/// vertex of the third order lies on the nodes of its stretch with the
/// phase of the reference kernel, `h` on the forward branch, `-h` on the
/// backward one and `-i dtau` on the imaginary axis, and the library
/// orders the points of the lines along the contour. The phases matter:
/// with the ones the second order is written with, kept stretch by
/// stretch, the rings of the third order stand the term of the third
/// order away from the engine, the rings of different pins entering with
/// the wrong sign.
/// Measured (release): the greater component 3.1e-8, 2.5e-7, 8.5e-8 and
/// 0 apart of terms of the third order 2.1e-3, 7.8e-4, 2.3e-3 and 0; the
/// lesser one 1.8e-8, 6.4e-8, 1.1e-7 and 0 of 1.2e-3, 2.0e-4, 2.9e-3 and
/// 0; the left mixing 3.6e-8, 3.4e-8 and 3.4e-8 of 2.0e-3, 1.3e-3 and
/// 1.9e-3; the Matsubara component 3.3e-8 and 2.6e-8 of 2.1e-3 and
/// 9.9e-4. The components of the third order vanish at the origin, the
/// Matsubara one at the end of the imaginary axis too, and the left
/// mixing there is `-i` times the Matsubara component at the mirrored
/// point within 4.1e-9.
/// The fourth order is refused on every component.
#[test]
#[ignore = "release: the rings of the third order on frozen XCA states, about 50 s; registered in scripts/heavy_gates.list"]
fn the_rings_of_the_third_order_are_the_ones_of_the_xca_engine() {
    let grid = Grid::small();
    let case = named("steady");
    let rows = [16usize, 10, 3, 0];
    let row = |n: usize| rows.iter().position(|&r| r == n).unwrap();
    let (second, third, fourth) = (
        std::num::NonZeroUsize::new(2).unwrap(),
        std::num::NonZeroUsize::new(3).unwrap(),
        std::num::NonZeroUsize::new(4).unwrap(),
    );
    let frozen = freeze(&case, &grid, Solver::Xca, 3, &rows);
    let (lines, state) = primitive(&frozen);
    let rings = green_of(&lines, &state, &grid);
    // The fourth order is refused on every component.
    for refused in [
        rings.matsubara(0, fourth, 32).is_err(),
        rings.greater(0, fourth, 16, 10).is_err(),
        rings.lesser(0, fourth, 16, 10).is_err(),
        rings.left(0, fourth, 10, 32).is_err(),
    ] {
        assert!(refused, "the fourth order is built");
    }
    // The classes of entries.
    const OFF: usize = 0;
    const NEAR: usize = 1;
    const EARLY: usize = 2;
    const EQUAL: usize = 3;
    const CLASSES: [&str; 4] = [
        "off the band",
        "next to the diagonal or at the far end of the axis",
        "an end in the first steps",
        "at equal times",
    ];
    const COMPONENTS: [&str; 4] = [
        "the greater",
        "the lesser",
        "the left mixing",
        "the Matsubara",
    ];
    // Per component and class: the limit of the distance of the rings of
    // the library from the engine and the smallest term of the third
    // order a class must show (0: none). The left mixing has no entry at
    // equal times, the Matsubara component none in the first steps or at
    // equal times.
    const WITHIN: [[[f64; 2]; 4]; 4] = [
        [[1e-7, 1e-4], [1e-6, 1e-4], [5e-7, 1e-4], [1e-9, 0.0]],
        [[1e-7, 1e-4], [5e-7, 1e-4], [4e-7, 1e-4], [1e-9, 0.0]],
        [[2e-7, 5e-4], [2e-7, 5e-4], [2e-7, 5e-4], [0.0, 0.0]],
        [[2e-7, 5e-4], [2e-7, 5e-4], [0.0, 0.0], [0.0, 0.0]],
    ];
    let (kt, ntau) = (grid.kt, grid.ntau);
    let on_the_real = |n: usize, j: usize| {
        if n == j {
            EQUAL
        } else if j < kt {
            EARLY
        } else if n - j < kt {
            NEAR
        } else {
            OFF
        }
    };
    let on_the_axis = |n: usize, k: usize| {
        if n < kt {
            EARLY
        } else if ntau - k < kt {
            NEAR
        } else {
            OFF
        }
    };
    // Per component and class: the largest term of the third order and
    // the largest distance of the rings from the engine.
    let mut seen = [[[0.0f64; 2]; 4]; 4];
    let mut see = |component: usize, class: usize, term: Complex, apart: f64| {
        seen[component][class][0] = seen[component][class][0].max(size(term));
        seen[component][class][1] = seen[component][class][1].max(apart);
    };
    let mut report = |component: usize,
                      class: usize,
                      at: String,
                      mine: Complex,
                      second: Complex,
                      engine: Complex| {
        println!(
            "{} component, {at}: the rings {mine}, the engine {engine}, {:.3e} apart of a term of the third order {:.3e}",
            COMPONENTS[component],
            size(mine - engine),
            size(mine - second)
        );
        see(component, class, mine - second, size(mine - engine));
    };
    for s in 0..2 {
        // The second sector shows the first entry of every list.
        let shown = |first: (usize, usize), at: (usize, usize)| s == 0 || at == first;
        for (n, j) in [
            (16usize, 5usize),
            (16, 10),
            (10, 5),
            (16, 15),
            (16, 12),
            (16, 1),
            (16, 16),
        ] {
            if !shown((16, 5), (n, j)) {
                continue;
            }
            let k = row(n);
            let engine = frozen.green[s].ret(k)[j] - frozen.green[s].less(k)[j].conj();
            report(
                0,
                on_the_real(n, j),
                format!("the sector {s}, ({n}, {j})"),
                rings.greater(s, third, n, j).unwrap(),
                rings.greater(s, second, n, j).unwrap(),
                engine,
            );
        }
        for (n, j) in [(16usize, 10usize), (16, 15), (16, 1), (16, 16)] {
            if !shown((16, 10), (n, j)) {
                continue;
            }
            report(
                1,
                on_the_real(n, j),
                format!("the sector {s}, ({n}, {j})"),
                rings.lesser(s, third, n, j).unwrap(),
                rings.lesser(s, second, n, j).unwrap(),
                frozen.green[s].less(row(n))[j],
            );
        }
        for (n, k) in [
            (10usize, 32usize),
            (10, 56),
            (16, 60),
            (3, 32),
            (3, 60),
            (0, 32),
        ] {
            if !shown((10, 32), (n, k)) {
                continue;
            }
            report(
                2,
                on_the_axis(n, k),
                format!("the sector {s}, ({n}, {k})"),
                rings.left(s, third, n, k).unwrap(),
                rings.left(s, second, n, k).unwrap(),
                frozen.green[s].left(row(n))[k],
            );
        }
    }
    // The components meet at the origin at the third order: the greater
    // and the lesser one vanish there, as the Matsubara one does at the
    // origin and at the end of the axis, and the left mixing is `-i`
    // times the Matsubara component at the mirrored point.
    for s in 0..2 {
        let (greater, lesser) = (
            rings.greater(s, third, 0, 0).unwrap() - rings.greater(s, second, 0, 0).unwrap(),
            rings.lesser(s, third, 0, 0).unwrap() - rings.lesser(s, second, 0, 0).unwrap(),
        );
        let axis_at = |m: usize| {
            rings.matsubara(s, third, m).unwrap() - rings.matsubara(s, second, m).unwrap()
        };
        let (start, end) = (axis_at(0), axis_at(ntau));
        println!(
            "the junctions at the origin, the third order, the sector {s}: the greater {:.3e}, the lesser {:.3e}, the Matsubara component {:.3e} at the origin and {:.3e} at the end of the axis",
            size(greater),
            size(lesser),
            size(start),
            size(end)
        );
        for value in [size(greater), size(lesser), size(start), size(end)] {
            assert!(
                value < 1e-12,
                "the component of the third order at the origin, the sector {s}: {value:.3e}"
            );
        }
        for k in [32usize, 40] {
            let left = rings.left(s, third, 0, k).unwrap() - rings.left(s, second, 0, k).unwrap();
            let mirrored = Complex::I * axis_at(ntau - k);
            println!(
                "the junction at the origin, the third order, the sector {s}, k {k}: the left mixing {left}, -i times the Matsubara component at the mirrored point {}, {:.3e} apart",
                -mirrored,
                size(left + mirrored)
            );
            assert!(
                size(left + mirrored) < 1e-7,
                "the left mixing at the origin, the third order, the sector {s}, k {k}: {:.3e} apart",
                size(left + mirrored)
            );
        }
    }
    // The Matsubara component on the equilibrium state of the third order.
    let axis = equilibrium(&case, &grid, Solver::Xca, 3);
    let (lines, state) = primitive(&axis);
    let axis_rings = green_of(&lines, &state, &grid);
    for s in 0..2 {
        for m in [5usize, 10, 16, 32, 48, 60] {
            let class = if m < kt || ntau - m < kt { NEAR } else { OFF };
            report(
                3,
                class,
                format!("the sector {s}, m {m}"),
                axis_rings.matsubara(s, third, m).unwrap(),
                axis_rings.matsubara(s, second, m).unwrap(),
                Complex::new(axis.matsubara[s][m], 0.0),
            );
        }
    }
    for (component, what) in COMPONENTS.into_iter().enumerate() {
        for (class, where_) in CLASSES.into_iter().enumerate() {
            if (component == 2 && class == EQUAL) || (component == 3 && class >= EARLY) {
                continue;
            }
            // `seen` keeps the largest term first, the distance after.
            let [largest, apart] = seen[component][class];
            println!("{what} component, {where_}: {apart:.3e} apart of {largest:.3e}");
            let [limit, least] = WITHIN[component][class];
            assert!(
                largest >= least,
                "{what} component, {where_}: the term of the third order {largest:.3e} is below {least:.1e}"
            );
            assert!(
                apart < limit,
                "{what} component, {where_}: {apart:.3e} apart, the limit {limit:.1e}"
            );
        }
    }
}

// --- a temporary probe: the pure third order next to the diagonal and in the start window ---

/// A temporary probe (not a gate): the third-order term of the rings and
/// of the chains of the TCI against the one of the XCA engine on the same
/// propagators, next to the diagonal, at equal times and in the rows of
/// the start window. The engine's term is its row at the order 3 minus
/// its row at the orders 1 and 2, both taken on the frozen propagators:
/// the frozen rows against the rows of a fresh solver that carries the
/// propagators at the order 2. A fresh solver at the order 3 has to
/// reproduce the frozen rows first.
#[test]
#[ignore = "a temporary probe, release, about 15 min"]
fn tmp_the_pure_third_order_next_to_the_diagonal_and_in_the_window() {
    let grid = Grid::small();
    let case = named("steady");
    let every: Vec<usize> = (0..=grid.nt).collect();
    let frozen = freeze(&case, &grid, Solver::Xca, 3, &every);
    let (lines, state) = primitive(&frozen);
    let rings = green_of(&lines, &state, &grid);
    let sigma = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let (second, third) = (
        std::num::NonZeroUsize::new(2).unwrap(),
        std::num::NonZeroUsize::new(3).unwrap(),
    );
    let pairs = channels(&grid, &case);
    let ints = fixture::hybridizations(&pairs, &frozen.hs);
    let verts = fixture::vertices(&frozen.hs);
    let (nt, ntau, kt) = (grid.nt, grid.ntau, grid.kt);
    // A fresh solver of the engine at `order` on the frozen propagators.
    let engine = |order: usize| {
        let mut run = nqist::solver::ImpuritySolver::with_solver(
            nt,
            ntau,
            BETA,
            grid.h,
            kt,
            Solver::Xca,
            order,
            frozen.hs.clone(),
            fixture::hamiltonian(&case, nt),
        );
        run.pp_g = frozen.pp_g.clone();
        run.pp_mu = frozen.pp_mu;
        run
    };
    // The self-check: a fresh solver at the order 3 gives the frozen rows.
    {
        let mut same = engine(3);
        let mut worst = 0.0f64;
        for n in [nt, 10, 3, 0] {
            let gf = same.get_spgf(&verts, n as i64, &ints);
            for mode in 0..2 {
                for j in 0..=n {
                    worst = worst.max(size(
                        gf[mode].ret.raw_block_at(n as i64, j as i64)[0]
                            - frozen.green[mode].ret(n)[j],
                    ));
                    worst = worst.max(size(
                        gf[mode].less.raw_block_at(j as i64, n as i64)[0]
                            - frozen.green[mode].less(n)[j],
                    ));
                }
                for m in 0..=ntau {
                    worst = worst.max(size(
                        gf[mode].lmix.raw_block_at(0, m as i64)[0]
                            - frozen.green[mode].left(n)[m],
                    ));
                }
            }
            same.update_sigma(n as i64, &ints);
            for s in 0..frozen.hs.ns() {
                let (again, kept): (&dyn Stored, &dyn Stored) =
                    (&same.pp_sigma[s], &frozen.pp_sigma[s]);
                for j in 0..=n {
                    worst = worst.max(size(
                        again.greater(Element::SCALAR, n, j)
                            - kept.greater(Element::SCALAR, n, j),
                    ));
                    worst = worst.max(size(
                        again.lesser(Element::SCALAR, j, n)
                            - kept.lesser(Element::SCALAR, j, n),
                    ));
                }
                for m in [0usize, 1, 5, 32, 60, ntau] {
                    worst = worst.max(size(
                        again.left(Element::SCALAR, n, m) - kept.left(Element::SCALAR, n, m),
                    ));
                }
            }
        }
        println!(
            "the self-check: a fresh solver at the order 3 on the frozen propagators stands with the frozen rows of the Green's function and of the self-energy to {worst:.3e}"
        );
        assert!(
            worst < 1e-10,
            "the fresh solver misses the frozen rows: {worst:.3e}"
        );
    }
    // The rows of the orders 1 and 2 by the engine on the frozen
    // propagators, from the last step down, as the frozen rows were taken.
    let mut second_run = engine(2);
    let mut rows: Vec<(Vec<Complex>, Vec<Complex>, Vec<Complex>)> = Vec::new();
    for n in (0..=nt).rev() {
        let gf = second_run.get_spgf(&verts, n as i64, &ints);
        rows.push((
            (0..=n)
                .map(|j| gf[0].ret.raw_block_at(n as i64, j as i64)[0])
                .collect(),
            (0..=n)
                .map(|j| gf[0].less.raw_block_at(j as i64, n as i64)[0])
                .collect(),
            (0..=ntau)
                .map(|m| gf[0].lmix.raw_block_at(0, m as i64)[0])
                .collect(),
        ));
        second_run.update_sigma(n as i64, &ints);
    }
    rows.reverse();
    let kept: Vec<&dyn Stored> = frozen
        .pp_sigma
        .iter()
        .map(|p| p as &dyn Stored)
        .collect();
    let again: Vec<&dyn Stored> = second_run
        .pp_sigma
        .iter()
        .map(|p| p as &dyn Stored)
        .collect();
    // The class of an entry of the real times: off the band, next to the
    // diagonal, at equal times, an end in the first steps, a row of the
    // start window; the left mixing lies off the ends of the axis or at
    // them.
    let class = |n: usize, j: usize| {
        if n < kt {
            4
        } else if n == j {
            2
        } else if j < kt {
            3
        } else if n - j < kt {
            1
        } else {
            0
        }
    };
    // Per component (the greater, the lesser) and class: the largest
    // third-order term and the largest distance of the two; the left
    // mixing in the last two slots of the greater component.
    fn see(seen: &mut [[f64; 2]; 14], component: usize, kind: usize, mine: Complex, theirs: Complex) {
        let slot = &mut seen[7 * component + kind];
        slot[0] = slot[0].max(size(mine));
        slot[1] = slot[1].max(size(mine - theirs));
    }
    fn summary(seen: &[[f64; 2]; 14], what: &str, s: usize, n: usize) {
        let at = |a: usize, k: usize| {
            format!("{:.3e} of {:.3e}", seen[7 * a + k][1], seen[7 * a + k][0])
        };
        println!(
            "{what}, the sector {s}, the row {n}: the greater {} off the band, {} next to the diagonal, {} at equal times, {} in the first steps, {} in the window; the lesser {} off, {} next to it, {} at equal times, {} in the first steps, {} in the window; the left mixing {} off the ends of the axis, {} at them",
            at(0, 0),
            at(0, 1),
            at(0, 2),
            at(0, 3),
            at(0, 4),
            at(1, 0),
            at(1, 1),
            at(1, 2),
            at(1, 3),
            at(1, 4),
            at(0, 5),
            at(0, 6)
        );
    }
    let mut seen = [[0.0f64; 2]; 14];
    println!(
        "the rings at the start: load {}",
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    for n in [nt, 15, 14, 13, 12, 10, 6, 5, 3, 1, 0] {
        seen.fill([0.0; 2]);
        for j in (0..=n).rev() {
            let (above, below) = (
                rings.greater(0, third, n, j).unwrap() - rings.greater(0, second, n, j).unwrap(),
                rings.lesser(0, third, n, j).unwrap() - rings.lesser(0, second, n, j).unwrap(),
            );
            let (their_above, their_below) = (
                (frozen.green[0].ret(n)[j] - rows[n].0[j])
                    - (frozen.green[0].less(n)[j] - rows[n].1[j]).conj(),
                frozen.green[0].less(n)[j] - rows[n].1[j],
            );
            let kind = class(n, j);
            see(&mut seen, 0, kind, above, their_above);
            see(&mut seen, 1, kind, below, their_below);
            println!(
                "the rings, ({n}, {j}): the greater {above}, the engine {their_above}, {:.3e} apart; the lesser {below}, the engine {their_below}, {:.3e} apart",
                size(above - their_above),
                size(below - their_below)
            );
        }
        for m in [0usize, 1, 2, 4, 5, 32, 59, 60, 63, ntau] {
            let mine =
                rings.left(0, third, n, m).unwrap() - rings.left(0, second, n, m).unwrap();
            let theirs = frozen.green[0].left(n)[m] - rows[n].2[m];
            let kind = 5 + usize::from(m < kt || ntau - m < kt);
            see(&mut seen, 0, kind, mine, theirs);
            println!(
                "the rings, ({n}, {m}) on the axis: the left mixing {mine}, the engine {theirs}, {:.3e} apart",
                size(mine - theirs)
            );
        }
        summary(&seen, "the rings", 0, n);
    }
    for s in 0..frozen.hs.ns() {
        for n in [nt, 13, 12, 6, 5, 3, 1, 0] {
            seen.fill([0.0; 2]);
            for j in (n.saturating_sub(kt)..=n).rev() {
                let (above, below) = (
                    sigma.greater(s, third, n, j).unwrap().get(0, 0)
                        - sigma.greater(s, second, n, j).unwrap().get(0, 0),
                    sigma.lesser(s, third, n, j).unwrap().get(0, 0)
                        - sigma.lesser(s, second, n, j).unwrap().get(0, 0),
                );
                let (their_above, their_below) = (
                    kept[s].greater(Element::SCALAR, n, j)
                        - again[s].greater(Element::SCALAR, n, j),
                    kept[s].lesser(Element::SCALAR, j, n)
                        - again[s].lesser(Element::SCALAR, j, n),
                );
                let kind = class(n, j);
                see(&mut seen, 0, kind, above, their_above);
                see(&mut seen, 1, kind, below, their_below);
                println!(
                    "the chains, the sector {s}, ({n}, {j}): the greater {above}, the engine {their_above}, {:.3e} apart; the lesser {below}, the engine {their_below}, {:.3e} apart",
                    size(above - their_above),
                    size(below - their_below)
                );
            }
            for m in [1usize, 2, 5, 32, 60, 63] {
                let mine = sigma.left(s, third, n, m).unwrap().get(0, 0)
                    - sigma.left(s, second, n, m).unwrap().get(0, 0);
                let theirs =
                    kept[s].left(Element::SCALAR, n, m) - again[s].left(Element::SCALAR, n, m);
                let kind = 5 + usize::from(m < kt || ntau - m < kt);
                see(&mut seen, 0, kind, mine, theirs);
                println!(
                    "the chains, the sector {s}, ({n}, {m}) on the axis: the left mixing {mine}, the engine {theirs}, {:.3e} apart",
                    size(mine - theirs)
                );
            }
            summary(&seen, "the chains", s, n);
        }
    }
}

// --- a temporary probe: the cost of a row at the third order ---

/// A temporary probe (not a gate): the wall time of one row of the rings
/// and of the chains at the orders 2 and 3 on the frozen state of the step
/// 16 of the small grid (17 entries of the greater and of the lesser
/// component, 65 of the left mixing; the chains in every sector), and the
/// peak resident memory of the process.
#[test]
#[ignore = "a temporary probe, release, about 10 min"]
fn tmp_the_cost_of_a_row_at_the_third_order() {
    let grid = Grid::small();
    let case = named("steady");
    let frozen = freeze(&case, &grid, Solver::Xca, 3, &[grid.nt]);
    let (lines, state) = primitive(&frozen);
    let rings = green_of(&lines, &state, &grid);
    let sigma = sigma_of(&lines, &state, &grid, grid.nt + 1);
    let (nt, ntau) = (grid.nt, grid.ntau);
    println!(
        "the cost of a row at the start: load {}",
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    let high_water = || {
        std::fs::read_to_string("/proc/self/status")
            .unwrap_or_default()
            .lines()
            .find(|line| line.starts_with("VmHWM:"))
            .unwrap_or("VmHWM: not read")
            .to_string()
    };
    let mut total = Complex::ZERO;
    for (at, name) in [(2usize, "the order 2"), (3, "the order 3")] {
        let order = std::num::NonZeroUsize::new(at).unwrap();
        let started = std::time::Instant::now();
        for j in 0..=nt {
            total += rings.greater(0, order, nt, j).unwrap();
        }
        let greater = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        for j in 0..=nt {
            total += rings.lesser(0, order, nt, j).unwrap();
        }
        let lesser = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        for m in 0..=ntau {
            total += rings.left(0, order, nt, m).unwrap();
        }
        let left = started.elapsed().as_secs_f64();
        println!(
            "{name}, the rings, the row {nt}: the greater {} entries in {greater:.1} s, the lesser {} entries in {lesser:.1} s, the left mixing {} points in {left:.1} s; the row in {:.1} s",
            nt + 1,
            nt + 1,
            ntau + 1,
            greater + lesser + left
        );
        let started = std::time::Instant::now();
        for s in 0..state.hs.ns() {
            for j in 0..=nt {
                total += sigma.greater(s, order, nt, j).unwrap().get(0, 0);
            }
        }
        let greater = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        for s in 0..state.hs.ns() {
            for j in 0..=nt {
                total += sigma.lesser(s, order, nt, j).unwrap().get(0, 0);
            }
        }
        let lesser = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        for s in 0..state.hs.ns() {
            for m in 0..=ntau {
                total += sigma.left(s, order, nt, m).unwrap().get(0, 0);
            }
        }
        let left = started.elapsed().as_secs_f64();
        println!(
            "{name}, the chains in {} sectors, the row {nt}: the greater {} entries in {greater:.1} s, the lesser {} entries in {lesser:.1} s, the left mixing {} points in {left:.1} s; the row in {:.1} s",
            state.hs.ns(),
            state.hs.ns() * (nt + 1),
            state.hs.ns() * (nt + 1),
            state.hs.ns() * (ntau + 1),
            greater + lesser + left
        );
        println!("{name}: {}", high_water());
    }
    assert!(size(total) > 0.0);
}
