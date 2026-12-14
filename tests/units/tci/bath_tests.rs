// Project : nQIST
// File    : tests/units/tci/bath_tests.rs
// Purpose : the closed-form hybridization of discrete bath levels
//           against an oracle written from the evolution operators on
//           the contour time alone, its equal-time jump, an empty bath,
//           its rejection of a malformed grid, and the level that
//           KadanoffBaym's Dyson solver produces.

use super::*;
use crate::tci::contour::{Branch, OnPath, Path, Point};
use kadanoffbaym::base::MatsubaraMethod;
use kadanoffbaym::dyson::{dyson_mat, dyson_start, dyson_timestep};
use kadanoffbaym::types::{Contour, ContourGreen, Sign, TimeFunction};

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

/// The contour time of a point as `(t, tau)`, `z = t - i tau`.
fn when(z: Point, h: f64, dtau: f64) -> (f64, f64) {
    match z.branch {
        Branch::Imaginary => (0.0, z.index as f64 * dtau),
        _ => (z.index as f64 * h, 0.0),
    }
}

/// The hybridization of `levels` at `-i <T_C f(z1) f^dag(z2)>` from the
/// evolution operators alone: `f(z) = f e^{-i eps z}` on the contour
/// time `z = t - i tau`, the level empty with `1 - n` and occupied with
/// `n = 1 / (1 + e^{beta eps})`, the later operator first, the coupling
/// of a level at a point `v_initial` on the imaginary axis and at the
/// time `0` and `v_final` after it.
fn oracle(z1: Point, z2: Point, levels: &[Level], path: &Path, beta: f64, h: f64) -> Complex {
    let dtau = beta / path.ntau() as f64;
    let (z1, z2) = (path.canonical(z1), path.canonical(z2));
    let mut sum = Complex::ZERO;
    for level in levels {
        let coupling = |z: Point| {
            if z.branch.is_real() && z.index > 0 {
                level.v_final
            } else {
                level.v_initial
            }
        };
        let (t1, tau1) = when(z1, h, dtau);
        let (t2, tau2) = when(z2, h, dtau);
        let n = 1.0 / (1.0 + (beta * level.eps).exp());
        let amplitude = coupling(z1) * coupling(z2);
        // `-i eps (z1 - z2)` and `i eps (z2 - z1)` differ in the sign of
        // their imaginary part only: `eps (tau2 - tau1)` is real.
        let decay = (level.eps * (tau2 - tau1)).exp();
        let term = if path.order(z1) >= path.order(z2) {
            // `-i (1 - n) e^{-i eps (z1 - z2)}`
            let phase = -level.eps * (t1 - t2);
            -Complex::I.scale(amplitude * (1.0 - n)) * Complex::from_polar(decay, phase)
        } else {
            // the exchange: `+i n e^{i eps (z2 - z1)}`
            let phase = level.eps * (t2 - t1);
            Complex::I.scale(amplitude * n) * Complex::from_polar(decay, phase)
        };
        sum += term;
    }
    sum
}

fn level(eps: f64) -> Level {
    Level {
        eps,
        v_initial: 0.4,
        v_final: 0.4,
    }
}

#[test]
fn the_line_is_the_free_level_on_every_pair_of_points() {
    let (nt, ntau, beta, h) = (5, 8, 3.0, 0.07);
    let path = Path::new(nt, ntau);
    let levels = [
        Level {
            eps: 0.6,
            v_initial: 0.4,
            v_final: 0.7,
        },
        Level {
            eps: -2.5,
            v_initial: 0.25,
            v_final: 0.1,
        },
    ];
    let bath = Bath::new(levels.to_vec(), beta, h, ntau);
    let line = OnPath::new(&bath, Element::SCALAR, path);
    let points = names(&path);
    let mut worst = 0.0f64;
    for &z1 in &points {
        for &z2 in &points {
            let got = line.value(z1, z2);
            let want = oracle(z1, z2, &levels, &path, beta, h);
            worst = worst.max(size(got - want));
        }
    }
    println!("the closed form against the oracle: {worst:e}");
    assert!(
        worst < 1e-13,
        "the closed form deviates from the oracle by {worst:e}"
    );
}

#[test]
fn the_equal_time_jump_is_the_squared_coupling() {
    let (nt, ntau, beta, h) = (5, 8, 3.0, 0.07);
    let levels = [
        Level {
            eps: 0.6,
            v_initial: 0.4,
            v_final: 0.7,
        },
        Level {
            eps: -2.5,
            v_initial: 0.25,
            v_final: 0.1,
        },
    ];
    let bath = Bath::new(levels.to_vec(), beta, h, ntau);
    // `G^< - G^> = i v(t)^2` of a fermion, the coupling at the time `0`
    // being the initial one
    let initial = levels
        .iter()
        .map(|l| l.v_initial * l.v_initial)
        .sum::<f64>();
    let final_ = levels.iter().map(|l| l.v_final * l.v_final).sum::<f64>();
    for t in 0..=nt {
        let v2 = if t == 0 { initial } else { final_ };
        let jump = bath.lesser(Element::SCALAR, t, t) - bath.greater(Element::SCALAR, t, t);
        assert!(
            size(jump - Complex::I.scale(v2)) < 1e-14,
            "at t = {t}: {jump:?}"
        );
    }
    assert_eq!(bath.exchange(), -1.0);
}

#[test]
fn an_empty_bath_is_zero() {
    let bath = Bath::new(Vec::new(), 5.0, 0.1, 16);
    assert_eq!(bath.levels().count(), 0);
    for t in 0..=4 {
        assert_eq!(bath.greater(Element::SCALAR, t, 3), Complex::ZERO);
        assert_eq!(bath.lesser(Element::SCALAR, t, 3), Complex::ZERO);
        assert_eq!(bath.left(Element::SCALAR, t, 7), Complex::ZERO);
        assert_eq!(bath.right(Element::SCALAR, 7, t), Complex::ZERO);
    }
    assert_eq!(bath.matsubara(Element::SCALAR, 5), Complex::ZERO);
}

#[test]
fn the_level_kadanoff_baym_solves_reads_as_the_closed_form() {
    let (nt, ntau, beta, h, kt) = (12, 64, 5.0, 0.025, 5usize);
    let eps = 0.5;
    let path = Path::new(nt, ntau);
    // the free level through the Dyson equation, as the dimer benches
    // build their bath
    let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let sig = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let mut hf = TimeFunction::zeros(nt, 1, 1);
    for tstp in -1..=(nt as i64) {
        hf.block_mut(tstp)[0] = Complex::new(eps, 0.0);
    }
    dyson_mat(
        &mut g,
        &sig,
        0.0,
        &hf,
        beta,
        kt as i64,
        MatsubaraMethod::Fixpoint,
        true,
        None,
        1e-12,
    );
    dyson_start(&mut g, 0.0, &hf, &sig, beta, h, kt as i64);
    for tstp in (kt as i64 + 1)..=(nt as i64) {
        dyson_timestep(tstp, &mut g, 0.0, &hf, &sig, beta, h, kt as i64);
    }
    let bath = Bath::new(
        vec![Level {
            eps,
            v_initial: 1.0,
            v_final: 1.0,
        }],
        beta,
        h,
        ntau,
    );
    let solved = OnPath::new(&g, Element::SCALAR, path);
    let closed = OnPath::new(&bath, Element::SCALAR, path);
    // the worst deviation on the imaginary axis, on the start-up rows
    // of the real branches, past them, and on the mixed reads
    let mut worst = [0.0f64; 4];
    for &z1 in &names(&path) {
        for &z2 in &names(&path) {
            let gap = size(solved.value(z1, z2) - closed.value(z1, z2));
            let (c1, c2) = (path.canonical(z1), path.canonical(z2));
            let region = match (c1.branch.is_real(), c2.branch.is_real()) {
                (false, false) => 0,
                (true, true) if c1.index.max(c2.index) <= kt => 1,
                (true, true) => 2,
                _ => 3,
            };
            worst[region] = worst[region].max(gap);
        }
    }
    println!(
        "the Dyson-solved level against the closed form: imaginary axis {:.3e}, start-up rows {:.3e}, later rows {:.3e}, mixed {:.3e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    assert!(worst[0] < 1e-11, "imaginary axis: {:.3e}", worst[0]);
    // Measured: 6.9e-13, 2.6e-12, 2.4e-12, 2.4e-12.
    assert!(
        worst.iter().all(|w| *w < 1e-10),
        "the Dyson-solved level deviates from the closed form: {worst:?}"
    );
}

#[test]
#[should_panic = "at least one imaginary"]
fn a_grid_without_imaginary_interval_is_rejected() {
    let _ = Bath::new(vec![level(0.5)], 5.0, 0.1, 0);
}

#[test]
#[should_panic = "the real time step"]
fn a_non_positive_time_step_is_rejected() {
    let _ = Bath::new(vec![level(0.5)], 5.0, 0.0, 16);
}

#[test]
#[should_panic = "the inverse temperature"]
fn a_non_positive_inverse_temperature_is_rejected() {
    let _ = Bath::new(vec![level(0.5)], -1.0, 0.1, 16);
}

#[test]
#[should_panic = "finite"]
fn a_level_without_finite_data_is_rejected() {
    let _ = Bath::new(vec![level(f64::NAN)], 5.0, 0.1, 16);
}
