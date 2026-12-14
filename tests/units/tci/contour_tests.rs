// Project : nQIST
// File    : tests/units/tci/contour_tests.rs
// Purpose : the contour path, and the reads of the stored components
//           against Lehmann sums of an atom.

use super::*;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{Contour, Sign};

/// The grid of the tests: its intervals and their lengths.
const NT: usize = 6;
const NTAU: usize = 8;
const TMAX: f64 = 1.5;
const BETA: f64 = 5.0;

/// The energies of the states `0`, `up`, `down` and `updown` of an atom
/// of two orbitals that repel each other.
const ENERGIES: [f64; 4] = [0.0, 0.7, -0.4, 1.6];

/// A time on the contour.
#[derive(Clone, Copy, Debug)]
enum When {
    Real(f64),
    Imaginary(f64),
}

/// A point of the branch `branch` at the index `index`.
fn point(branch: Branch, index: usize) -> Point {
    Point { branch, index }
}

/// The time of a grid point of the tests.
fn when(z: Point) -> When {
    match z.branch {
        Branch::Imaginary => When::Imaginary(z.index as f64 * BETA / NTAU as f64),
        _ => When::Real(z.index as f64 * TMAX / NT as f64),
    }
}

/// The modulus of a complex number.
fn size(v: Complex) -> f64 {
    v.re.hypot(v.im)
}

/// An atom of four states: their energies, two operators `a` and `b` in
/// the basis of the states, and the inverse temperature.
struct Atom {
    energies: [f64; 4],
    a: [[Complex; 4]; 4],
    b: [[Complex; 4]; 4],
    beta: f64,
}

impl Atom {
    /// `<x(t1) y(t2)>` for the operators `x` and `y` in the basis of the
    /// states.
    fn correlator(
        &self,
        x: &[[Complex; 4]; 4],
        y: &[[Complex; 4]; 4],
        t1: When,
        t2: When,
    ) -> Complex {
        let partition = self
            .energies
            .iter()
            .map(|e| (-self.beta * e).exp())
            .sum::<f64>();
        let mut sum = Complex::ZERO;
        for i in 0..4 {
            let weight = (-self.beta * self.energies[i]).exp() / partition;
            for j in 0..4 {
                // the element (i, j) of an operator at a time carries
                // e^{-i e t} on the real axis and e^{-e tau} on the
                // imaginary one, e being the energy the operator adds
                let e = self.energies[j] - self.energies[i];
                let evolve = |t: When, sense: f64| match t {
                    When::Real(t) => Complex::new((sense * e * t).cos(), -(sense * e * t).sin()),
                    When::Imaginary(tau) => Complex::new((-sense * e * tau).exp(), 0.0),
                };
                sum += Complex::new(weight, 0.0)
                    * x[i][j]
                    * y[j][i]
                    * evolve(t1, 1.0)
                    * evolve(t2, -1.0);
            }
        }
        sum
    }

    /// `K_C(z1, z2) = -i <T_C A(z1) B(z2)>` at two grid points, with the
    /// exchange sign `sign`.
    fn ordered(&self, sign: f64, path: &Path, z1: Point, z2: Point) -> Complex {
        let (t1, t2) = (when(z1), when(z2));
        if path.order(z1) >= path.order(z2) {
            -Complex::I * self.correlator(&self.a, &self.b, t1, t2)
        } else {
            -Complex::I.scale(sign) * self.correlator(&self.b, &self.a, t2, t1)
        }
    }
}

/// The fermionic line `c_up`: `a` annihilates an up electron and `b`
/// creates one.
fn fermion() -> Atom {
    let (mut a, mut b) = ([[Complex::ZERO; 4]; 4], [[Complex::ZERO; 4]; 4]);
    for (empty, filled) in [(0, 1), (2, 3)] {
        a[empty][filled] = Complex::ONE;
        b[filled][empty] = Complex::ONE;
    }
    Atom {
        energies: ENERGIES,
        a,
        b,
        beta: BETA,
    }
}

/// The bosonic line of the even operators `a = c_up c_down^dag` and
/// `b = a^dag`: `a` carries `up` into `-down`.
fn boson() -> Atom {
    let (mut a, mut b) = ([[Complex::ZERO; 4]; 4], [[Complex::ZERO; 4]; 4]);
    a[2][1] = -Complex::ONE;
    b[1][2] = -Complex::ONE;
    Atom {
        energies: ENERGIES,
        a,
        b,
        beta: BETA,
    }
}

/// The contour function of the `atom` with the statistics `sign`, stored
/// as KadanoffBaym defines its components: in a `ContourGreen`, whose
/// retarded triangle holds `G^R = G^> - G^<`, and in a `PseudoGreen`,
/// whose triangle holds `G^>`.
fn store(atom: &Atom, sign: Sign) -> (ContourGreen, PseudoGreen) {
    let contour = Contour::new(NT as i64, NTAU as i64, 1, 1, TMAX, BETA);
    let mut g = ContourGreen::new(&contour, sign, Complex::ZERO);
    let mut pp = PseudoGreen::new(&contour, sign, Complex::ZERO);
    // `- i s`
    let minus = -Complex::I.scale(sign.as_i64() as f64);
    let real = |t: usize| when(point(Branch::Forward, t));
    let imaginary = |m: usize| when(point(Branch::Imaginary, m));
    let greater =
        |t1: usize, t2: usize| -Complex::I * atom.correlator(&atom.a, &atom.b, real(t1), real(t2));
    let lesser =
        |t1: usize, t2: usize| minus * atom.correlator(&atom.b, &atom.a, real(t2), real(t1));
    for t1 in 0..=NT {
        for t2 in 0..=t1 {
            g.ret.raw_block_at_mut(t1 as i64, t2 as i64)[0] = greater(t1, t2) - lesser(t1, t2);
            pp.ret.raw_block_at_mut(t1 as i64, t2 as i64)[0] = greater(t1, t2);
        }
        for t2 in t1..=NT {
            let v = lesser(t1, t2);
            g.less.raw_block_at_mut(t1 as i64, t2 as i64)[0] = v;
            pp.less.raw_block_at_mut(t1 as i64, t2 as i64)[0] = v;
        }
        for m in 0..=NTAU {
            let v = minus * atom.correlator(&atom.b, &atom.a, imaginary(m), real(t1));
            g.lmix.raw_block_at_mut(t1 as i64, m as i64)[0] = v;
            pp.lmix.raw_block_at_mut(t1 as i64, m as i64)[0] = v;
        }
    }
    for m in 0..=NTAU {
        let v = -atom.correlator(&atom.a, &atom.b, imaginary(m), When::Imaginary(0.0));
        g.mat.block_mut(m)[0] = v;
        pp.mat.block_mut(m)[0] = v;
    }
    (g, pp)
}

/// The path visits every point once, in the order of the contour.
#[test]
fn the_path_visits_every_point_once_in_the_contour_order() {
    // Given: the path of a grid with three real and four imaginary
    // intervals.
    let path = Path::new(3, 4);
    let (fwd, bwd, img) = (Branch::Forward, Branch::Backward, Branch::Imaginary);
    let expected = [
        point(fwd, 0),
        point(fwd, 1),
        point(fwd, 2),
        point(fwd, 3),
        point(bwd, 2),
        point(bwd, 1),
        point(bwd, 0),
        point(img, 1),
        point(img, 2),
        point(img, 3),
        point(img, 4),
    ];
    // Then: every point sits at its position.
    assert_eq!(path.npoints(), expected.len());
    for (order, p) in expected.iter().enumerate() {
        assert_eq!(path.point(order), *p);
        assert_eq!(path.order(*p), order);
    }
    // the points two branches share have one position: t_max and 0
    assert_eq!(path.order(point(bwd, 3)), path.order(point(fwd, 3)));
    assert_eq!(path.order(point(img, 0)), path.order(point(bwd, 0)));
    // and both names of such a point are one under the canonical name
    assert_eq!(path.canonical(point(bwd, 3)), point(fwd, 3));
    assert_eq!(path.canonical(point(img, 0)), point(bwd, 0));
    for p in &expected {
        assert_eq!(path.canonical(*p), *p);
    }
    // and later is the strict order under every name of a point
    let mut names = expected.to_vec();
    names.push(point(bwd, 3));
    names.push(point(img, 0));
    for a in &names {
        for b in &names {
            assert_eq!(path.later(*a, *b), path.order(*a) > path.order(*b));
            let same = path.order(*a) == path.order(*b);
            assert!(same || path.later(*a, *b) || path.later(*b, *a));
        }
    }
    // the imaginary axis alone is a path that starts at the origin
    let alone = Path::new(0, 4);
    assert_eq!(alone.npoints(), 5);
    assert_eq!(alone.order(point(img, 0)), 0);
    assert_eq!(alone.canonical(point(img, 0)), point(fwd, 0));
    assert_eq!(alone.point(0), point(fwd, 0));
    assert_eq!(alone.point(4), point(img, 4));
}

/// The stored components read as the primitive convention, to the
/// Lehmann sums of the atom.
#[test]
fn the_reads_reproduce_the_primitive_convention_in_the_atomic_limit() {
    // Given: the contour functions of a fermionic and of a bosonic pair
    // of operators of the atom, stored in both containers, and the same
    // functions as Lehmann sums.
    let path = Path::new(NT, NTAU);
    let lines = [
        ("fermion", fermion(), Sign::Fermi),
        ("boson", boson(), Sign::Bose),
    ];
    for (name, atom, sign) in lines {
        let (g, pp) = store(&atom, sign);
        // a check of the Lehmann sums by themselves: the greater and the
        // lesser component of the fermion line differ by the
        // anticommutator of its operators, which is one
        if matches!(sign, Sign::Fermi) {
            for t in 0..=NT {
                let gap = g.greater(Element::SCALAR, t, t) - g.lesser(Element::SCALAR, t, t);
                assert!(size(Complex::I * gap - Complex::ONE) < 1e-14);
            }
        }
        let (mine, pseudo) = (
            OnPath::new(&g, Element::SCALAR, path),
            OnPath::new(&pp, Element::SCALAR, path),
        );
        let mut rows = Vec::new();
        for o1 in 0..path.npoints() {
            for o2 in 0..path.npoints() {
                let (z1, z2) = (path.point(o1), path.point(o2));
                let want = atom.ordered(sign.as_i64() as f64, &path, z1, z2);
                let got = [
                    ("ContourGreen", mine.value(z1, z2)),
                    ("PseudoGreen", pseudo.value(z1, z2)),
                ];
                for (kind, got) in got {
                    rows.push((size(got - want), kind, z1, z2, got, want));
                }
            }
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        for row in rows.iter().take(4) {
            let (_, kind, z1, z2, got, want) = row;
            println!(
                "{name} through a {kind}: deviation {:e} at ({:?}, {}) -> ({:?}, {}): got ({}), want ({})",
                row.0, z1.branch, z1.index, z2.branch, z2.index, got, want
            );
        }
        let worst = |kind: &str| {
            rows.iter()
                .filter(|row| row.1 == kind)
                .map(|row| row.0)
                .fold(0.0f64, f64::max)
        };
        let worst = [worst("ContourGreen"), worst("PseudoGreen")];
        println!("{name}: the worst deviations from the Lehmann sums are {worst:?}");
        // Then: both containers read as the primitive convention.
        assert!(worst[0] < 1e-12 && worst[1] < 1e-12, "{name}: {worst:?}");
    }
}

/// The values agree across the joins of the branches.
#[test]
fn the_junction_identities_hold_in_the_atomic_limit() {
    // Given: the stored contour functions of both lines, read through
    // both containers.
    let path = Path::new(NT, NTAU);
    let (fwd, bwd, img) = (Branch::Forward, Branch::Backward, Branch::Imaginary);
    let (start, end, zero) = (point(fwd, 0), point(img, NTAU), point(bwd, 0));
    let (top, turn, origin) = (point(fwd, NT), point(bwd, NT), point(img, 0));
    let lines = [
        ("fermion", fermion(), Sign::Fermi),
        ("boson", boson(), Sign::Bose),
    ];
    for (name, atom, sign) in lines {
        let (g, pp) = store(&atom, sign);
        let sign = sign.as_i64() as f64;
        let containers: [(&str, &dyn Stored); 2] = [("ContourGreen", &g), ("PseudoGreen", &pp)];
        for (kind, reads) in containers {
            let line = OnPath::new(reads, Element::SCALAR, path);
            let value = |z1: Point, z2: Point| line.value(z1, z2);
            // the identities by name, with their worst violation
            let mut worst: [(&str, f64); 5] = [
                ("the start join", 0.0),
                ("both names of t_max", 0.0),
                ("the join at zero", 0.0),
                ("later than the real branches", 0.0),
                ("right mixing against Matsubara", 0.0),
            ];
            let mut note = |k: usize, gap: Complex| worst[k].1 = worst[k].1.max(size(gap));
            for o in 0..path.npoints() {
                // Where the imaginary branch ends the forward one begins:
                // K(z, 0) = s K(z, -i beta) at every point but that end,
                // where the equal-time jump of the function sits.
                if o + 1 < path.npoints() {
                    let z = path.point(o);
                    note(0, value(z, start) - Complex::new(sign, 0.0) * value(z, end));
                }
            }
            for t in 0..=NT {
                note(1, value(top, zero) - value(turn, zero));
                note(1, value(zero, top) - value(zero, turn));
                for branch in [fwd, bwd] {
                    let z = point(branch, t);
                    let twin = point(if branch == fwd { bwd } else { fwd }, t);
                    // where the backward branch ends the imaginary one
                    // begins
                    note(2, value(origin, z) - value(zero, z));
                    note(2, value(z, origin) - value(z, zero));
                    // the imaginary branch, away from the point it shares
                    // with the backward one, is later than both real ones
                    for m in 1..=NTAU {
                        let tau = point(img, m);
                        note(3, value(z, tau) - value(twin, tau));
                        note(3, value(tau, z) - value(tau, twin));
                    }
                }
            }
            for m in 0..=NTAU {
                // the right-mixing component at the time 0 is the
                // Matsubara component
                let at_zero = value(point(img, m), zero);
                note(
                    4,
                    at_zero - Complex::I * reads.matsubara(Element::SCALAR, m),
                );
            }
            for (identity, violation) in worst {
                println!("{name} through a {kind}, {identity}: {violation:e}");
            }
            let worst = worst.iter().map(|entry| entry.1).fold(0.0f64, f64::max);
            assert!(worst < 1e-12, "{name} through a {kind}: {worst:e}");
        }
    }
}

#[test]
fn the_order_of_two_points_is_given_or_taken_from_the_path() {
    use crate::tci::bath::{Bath, Level};

    let path = Path::new(NT, NTAU);
    let bath = Bath::new(
        vec![Level {
            eps: 0.6,
            v_initial: 0.4,
            v_final: 0.7,
        }],
        BETA,
        TMAX / NT as f64,
        NTAU,
    );
    let line = OnPath::new(&bath, Element::SCALAR, path);
    let mut names = Vec::new();
    for branch in [Branch::Forward, Branch::Backward, Branch::Imaginary] {
        let top = if branch.is_real() { NT } else { NTAU };
        for index in 0..=top {
            names.push(point(branch, index));
        }
    }
    // Two distinct points: the order is the one of the path, and
    // `ordered` is `value`, for every name but the imaginary one of the
    // point `0`, which `value` moves to the backward branch.
    let zero = point(Branch::Imaginary, 0);
    let mut worst = 0.0f64;
    for &z1 in &names {
        for &z2 in &names {
            if z1 == zero || z2 == zero || path.canonical(z1) == path.canonical(z2) {
                continue;
            }
            let got = line.ordered(z1, z2, path.later(z1, z2));
            worst = worst.max(size(got - line.value(z1, z2)));
        }
    }
    println!("ordered against value: {worst:e}");
    assert!(worst < 1e-15, "{worst:e}");
    // The imaginary name of the point `0` against another point: the
    // value of its real name, up to the junction identity.
    let mut worst = 0.0f64;
    for &z in &names {
        if path.canonical(z) == path.canonical(zero) {
            continue;
        }
        let got = line.ordered(zero, z, path.later(zero, z));
        worst = worst.max(size(got - line.value(zero, z)));
    }
    println!("the imaginary name of the point 0 against its real name: {worst:e}");
    assert!(worst < 1e-14, "{worst:e}");
    // One point under either order, as named: the greater and the
    // lesser component on the real branches; on the imaginary axis the
    // Matsubara component at the time `0`, and at `beta` with the
    // exchange.
    for n in 0..=NT {
        let z = point(Branch::Forward, n);
        assert_eq!(
            line.ordered(z, z, true),
            bath.greater(Element::SCALAR, n, n)
        );
        assert_eq!(
            line.ordered(z, z, false),
            bath.lesser(Element::SCALAR, n, n)
        );
    }
    for m in 0..=NTAU {
        let z = point(Branch::Imaginary, m);
        let first = Complex::I * bath.matsubara(Element::SCALAR, 0);
        let second = Complex::I.scale(bath.exchange()) * bath.matsubara(Element::SCALAR, NTAU);
        assert_eq!(line.ordered(z, z, true), first);
        assert_eq!(line.ordered(z, z, false), second);
    }
    // `value` keeps moving the point `0` to the backward branch; for a
    // function that satisfies the junction identities the two names
    // agree there.
    assert_eq!(line.value(zero, zero), bath.greater(Element::SCALAR, 0, 0));
    let joined =
        bath.greater(Element::SCALAR, 0, 0) - Complex::I * bath.matsubara(Element::SCALAR, 0);
    println!("greater(0, 0) against i mat(0): {:e}", size(joined));
    assert!(size(joined) < 1e-14);
}
