// Project : nQIST
// File    : tests/units/xca/imtime_tests.rs
// Purpose : the `tests` module of `src/xca/imtime.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::xca::grid::kernel;
use crate::xca::testdata;
use std::f64::consts::PI;
use std::path::Path;

/// `-ln(1 + exp(-w))` without overflow.
fn log_fermi(w: f64) -> f64 {
    if w >= 0.0 {
        -(1.0 + (-w).exp()).ln()
    } else {
        w - (1.0 + w.exp()).ln()
    }
}

/// Reference convolution: `int_0^x phi_a(x - y) phi_b(y) dy` with
/// `phi_w(x) = -exp(G_w - w x)`, evaluated as
/// `exp(G_a + G_b - a x) x R((b - a) x)`, `R(y) = (1 - exp(-y)) / y`
/// with `a` the smaller of the two frequencies.
fn pair_conv(x: f64, a: f64, b: f64, ga: f64, gb: f64) -> f64 {
    let lo = a.min(b);
    let y = (a.max(b) - lo) * x;
    let r = if y == 0.0 { 1.0 } else { -(-y).exp_m1() / y };
    (ga + gb - lo * x).exp() * x * r
}

/// Reference implementation of the time-ordered convolution: the
/// contraction of the tensor `conv[i][a][b]` with the coefficients.
fn convolve_tensor(ops: &ImTimeOps, fc: &[Complex], gc: &[Complex]) -> Vec<Complex> {
    let r = ops.r;
    let lg: Vec<f64> = ops.rf.iter().map(|&w| log_fermi(w)).collect();
    (0..r)
        .map(|i| {
            let x = ops.tau[i] / ops.beta;
            let mut acc = Complex::ZERO;
            for a in 0..r {
                for b in 0..r {
                    acc += fc[a]
                        * gc[b]
                        * (ops.beta * pair_conv(x, ops.rf[a], ops.rf[b], lg[a], lg[b]));
                }
            }
            acc
        })
        .collect()
}

/// Reference cases of `data/triqs_xca/dlr`: (case, beta, lambda, eps).
const CASES: [(&str, f64, f64, f64); 4] = [
    ("beta2_lamb40_eps1e-10", 2.0, 40.0, 1e-10),
    ("beta16_lamb320_eps1e-10", 16.0, 320.0, 1e-10),
    ("beta8_lamb80_eps1e-06", 8.0, 80.0, 1e-6),
    ("beta10_lamb60_eps1e-10", 10.0, 60.0, 1e-10),
];

/// Test functions of a reference case: `f1` is the basis function of
/// one DLR frequency, `f2` a sum of three basis functions of other poles.
struct TestFunctions {
    f1_index: usize,
    f2: Vec<(f64, f64)>,
}

fn test_functions(dir: &Path) -> TestFunctions {
    let n: Vec<f64> = testdata::read_real(dir, "test_functions.txt")
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect();
    TestFunctions {
        f1_index: n[0] as usize,
        f2: n[2..].chunks(2).map(|p| (p[0], p[1])).collect(),
    }
}

/// Kernel value `-exp(-w tau) / (1 + exp(-beta w))`, without overflow.
fn lehmann(beta: f64, tau: f64, w: f64) -> f64 {
    let bw = beta * w;
    if bw >= 0.0 {
        -((-w * tau).exp()) / (1.0 + (-bw).exp())
    } else {
        -((beta - tau) * w).exp() / (1.0 + bw.exp())
    }
}

/// The node values of `f1` and `f2`.
fn node_values(ops: &ImTimeOps, tf: &TestFunctions) -> (Vec<Complex>, Vec<Complex>) {
    let beta = ops.beta;
    let f1 = ops
        .tau
        .iter()
        .map(|&t| Complex::new(lehmann(beta, t, ops.rf[tf.f1_index] / beta), 0.0))
        .collect();
    let f2 = ops
        .tau
        .iter()
        .map(|&t| {
            let v: f64 = tf.f2.iter().map(|&(w, c)| c * lehmann(beta, t, w)).sum();
            Complex::new(v, 0.0)
        })
        .collect();
    (f1, f2)
}

fn column(dir: &Path, name: &str) -> Vec<Complex> {
    testdata::read_real(dir, name)
        .iter()
        .map(|row| Complex::new(row[0], 0.0))
        .collect()
}

/// Largest absolute deviation of `got` from `want`, relative to
/// `max |want|`.
fn rel_dev(got: &[Complex], want: &[Complex]) -> f64 {
    assert_eq!(got.len(), want.len(), "length");
    let scale = want.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
    got.iter()
        .zip(want)
        .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()))
        / scale
}

#[test]
fn nodes_and_basis_match_cppdlr() {
    for (case, beta, lambda, eps) in CASES {
        let dir = testdata::dir("dlr", case);
        let ops = ImTimeOps::new(beta, lambda, eps);
        let dev_tau = ops
            .tau
            .iter()
            .zip(column(&dir, "tau.txt"))
            .fold(0.0, |m: f64, (&a, b)| m.max((a - b.re).abs()));
        let got_cf: Vec<Complex> = ops
            .tau
            .iter()
            .flat_map(|&t| ops.basis(t))
            .map(|x| Complex::new(x, 0.0))
            .collect();
        let want_cf: Vec<Complex> = testdata::read_real(&dir, "cf2it.txt")
            .iter()
            .flatten()
            .map(|&x| Complex::new(x, 0.0))
            .collect();
        let dev_cf = rel_dev(&got_cf, &want_cf);
        println!(
            "{case}: r = {}, max |tau - cppdlr| = {dev_tau:.3e}, rel |basis - cf2it| = {dev_cf:.3e}",
            ops.r
        );
        assert!(
            dev_tau <= 1e-13 * beta,
            "{case}: the nodes differ from cppdlr by {dev_tau:e}"
        );
        assert!(
            dev_cf <= 1e-13,
            "{case}: the basis functions differ from cppdlr's node matrix by {dev_cf:e}"
        );
    }
}

#[test]
fn test_functions_match_cppdlr_on_the_nodes() {
    for (case, beta, lambda, eps) in CASES {
        let dir = testdata::dir("dlr", case);
        let ops = ImTimeOps::new(beta, lambda, eps);
        let (f1, f2) = node_values(&ops, &test_functions(&dir));
        let d1 = rel_dev(&f1, &column(&dir, "f1_nodes.txt"));
        let d2 = rel_dev(&f2, &column(&dir, "f2_nodes.txt"));
        println!("{case}: rel |f1 - cppdlr| = {d1:.3e}, rel |f2 - cppdlr| = {d2:.3e}");
        assert!(
            d1 <= 1e-14 && d2 <= 1e-14,
            "{case}: the test functions differ from cppdlr"
        );
    }
}

#[test]
fn coefficients_reproduce_the_node_values() {
    for (case, beta, lambda, eps) in CASES {
        let dir = testdata::dir("dlr", case);
        let ops = ImTimeOps::new(beta, lambda, eps);
        let (_, f2) = node_values(&ops, &test_functions(&dir));
        let g = ops.vals2coefs(&f2);
        let roundtrip = rel_dev(&ops.coefs2vals(&g), &f2);
        // Two coefficient vectors of one function differ only in the
        // ill-determined direction of the node matrix: their difference
        // must represent (numerical) zero.
        let dg: Vec<Complex> = g
            .iter()
            .zip(column(&dir, "f2_coefs.txt"))
            .map(|(a, b)| *a - b)
            .collect();
        let dg_fun = ops.coefs2vals(&dg);
        let f2max = f2.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
        let same_function = dg_fun.iter().fold(0.0, |m: f64, z| m.max(z.abs())) / f2max;
        let gmax = g.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
        let dgmax = dg.iter().fold(0.0, |m: f64, z| m.max(z.abs()));
        println!(
            "{case}: max |g| = {gmax:.3e}, max |g - g_cppdlr| = {dgmax:.3e}, \
             round trip rel dev {roundtrip:.3e}, rel |cf2it (g - g_cppdlr)| = {same_function:.3e}"
        );
        assert!(
            roundtrip <= 1e-13,
            "{case}: node values -> coefficients -> node values deviates by {roundtrip:e}"
        );
        assert!(
            same_function <= 1e-12,
            "{case}: the coefficients do not represent cppdlr's function ({same_function:e})"
        );
    }
}

#[test]
fn evaluation_matches_cppdlr_on_the_dense_grid() {
    for (case, beta, lambda, eps) in CASES {
        let dir = testdata::dir("dlr", case);
        let ops = ImTimeOps::new(beta, lambda, eps);
        let tf = test_functions(&dir);
        let (_, f2) = node_values(&ops, &tf);
        let g = ops.vals2coefs(&f2);
        let tau: Vec<f64> = testdata::read_real(&dir, "tau_dense.txt")
            .iter()
            .map(|row| row[0])
            .collect();
        let got: Vec<Complex> = tau.iter().map(|&t| ops.coefs2eval(&g, t)).collect();
        let exact: Vec<Complex> = tau
            .iter()
            .map(|&t| {
                let v: f64 = tf.f2.iter().map(|&(w, c)| c * lehmann(beta, t, w)).sum();
                Complex::new(v, 0.0)
            })
            .collect();
        let d_ref = rel_dev(&got, &column(&dir, "f2_dense.txt"));
        let d_exact = rel_dev(&got, &exact);
        println!(
            "{case}: rel |eval - cppdlr| = {d_ref:.3e}, rel |eval - exact| = {d_exact:.3e} ({} dense points)",
            tau.len()
        );
        assert!(
            d_ref <= 1e-13,
            "{case}: the dense-grid evaluation differs from cppdlr by {d_ref:e}"
        );
        assert!(
            d_exact <= 1e-12,
            "{case}: the representation error on the dense grid is {d_exact:e}"
        );
    }
}

#[test]
fn fast_convolution_equals_the_tensor_contraction() {
    for (case, beta, lambda, eps) in CASES {
        let ops = ImTimeOps::new(beta, lambda, eps);
        // deterministic pseudo-random coefficients
        let mut seed = 20261128u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
        };
        let mut f = vec![Complex::ZERO; ops.r];
        let mut g = vec![Complex::ZERO; ops.r];
        for k in 0..ops.r {
            f[k] = Complex::new(rnd(), rnd());
            g[k] = Complex::new(rnd(), rnd());
        }
        let fast = ops.convolve(&f, &g);
        let tensor = convolve_tensor(&ops, &f, &g);
        let scale = tensor.iter().map(|z| z.abs()).fold(0.0, f64::max);
        let dev = fast
            .iter()
            .zip(&tensor)
            .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
        println!(
            "{case}: random coefficients, r = {}: max |fast - tensor| = {dev:.3e} (scale {scale:.3e})",
            ops.r
        );
        assert!(
            dev <= 1e-9 * scale,
            "{case}: the fast convolution deviates from the tensor contraction"
        );
    }
}

#[test]
fn transposed_solve_matches_the_forward_solve() {
    // On a well-conditioned random matrix, the transposed solve of
    // A^T y = e_i returns row i of A^-1, whose entries are those of the
    // columns x = A^-1 e_j (the forward solves).
    let n = 9;
    let mut seed = 20261201u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
    };
    let mut a = vec![0.0; n * n];
    for (i, x) in a.iter_mut().enumerate() {
        *x = rnd();
        if i / n == i % n {
            *x += 6.0;
        }
    }
    let lu = Lu::new(a.clone(), n);
    let mut inverse = vec![Complex::ZERO; n * n];
    for j in 0..n {
        let mut e = vec![Complex::ZERO; n];
        e[j] = Complex::ONE;
        let mut column = vec![Complex::ZERO; n];
        lu.solve_columns_into(&e, &mut column, 1);
        for (i, &c) in column.iter().enumerate() {
            inverse[i * n + j] = c;
        }
    }
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for i in 0..n {
        let mut e = vec![Complex::ZERO; n];
        e[i] = Complex::ONE;
        let mut row = vec![Complex::ZERO; n];
        lu.solve_transposed_into(&e, &mut row);
        for j in 0..n {
            worst = worst.max((row[j] - inverse[i * n + j]).abs());
            scale = scale.max(inverse[i * n + j].abs());
        }
    }
    println!(
        "transposed against forward solves on a {n} x {n} well-conditioned matrix: max difference = {worst:.3e} (largest entry of the inverse {scale:.3e})"
    );
    assert!(worst <= 1e-12 * scale);
    // On the node matrix the inverse has entries of the order of its
    // condition number: reported, not asserted.
    for (case, beta, lambda, eps) in CASES {
        let ops = ImTimeOps::new(beta, lambda, eps);
        let mut largest = 0.0f64;
        for j in 0..ops.r {
            let mut e = vec![Complex::ZERO; ops.r];
            e[j] = Complex::ONE;
            largest = largest.max(
                ops.vals2coefs(&e)
                    .iter()
                    .fold(0.0f64, |m, z| m.max(z.abs())),
            );
        }
        println!("{case}: largest entry of the inverse node matrix = {largest:.3e}");
    }
}

#[test]
fn convolution_matrix_applied_to_node_values_equals_the_convolution() {
    for (case, beta, lambda, eps) in CASES {
        let ops = ImTimeOps::new(beta, lambda, eps);
        let (r, d) = (ops.r, 2usize);
        let mut seed = 20261201u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
        };
        let mut fc = vec![Complex::ZERO; r * d * d];
        let mut xc = vec![Complex::ZERO; r * d * d];
        for k in 0..r * d * d {
            fc[k] = Complex::new(rnd(), rnd());
            xc[k] = Complex::new(rnd(), rnd());
        }
        // node values of x (a function of the DLR space)
        let mut x = vec![Complex::ZERO; r * d * d];
        for t in 0..r {
            for q in 0..d * d {
                let mut s = Complex::ZERO;
                for k in 0..r {
                    s += ops.cf2it[t * r + k] * xc[k * d * d + q];
                }
                x[t * d * d + q] = s;
            }
        }
        let direct = {
            let mut out = vec![Complex::ZERO; r * d * d];
            ops.convolve_mat_into(&fc, &xc, d, d, d, &mut out);
            out
        };
        let n = r * d;
        let mut cmat = vec![Complex::ZERO; n * n];
        ops.convmat_mat_into(&fc, d, &mut cmat);
        let mut applied = vec![Complex::ZERO; r * d * d];
        for (t, i, k) in
            (0..r).flat_map(|t| (0..d).flat_map(move |i| (0..d).map(move |k| (t, i, k))))
        {
            let mut s = Complex::ZERO;
            for (snode, j) in (0..r).flat_map(|sn| (0..d).map(move |j| (sn, j))) {
                s += cmat[(t * d + i) * n + (snode * d + j)] * x[(snode * d + j) * d + k];
            }
            applied[(t * d + i) * d + k] = s;
        }
        let scale = direct.iter().fold(0.0f64, |m, z| m.max(z.abs()));
        let dev = direct
            .iter()
            .zip(&applied)
            .fold(0.0f64, |m, (a, b)| m.max((*a - *b).abs()));
        let largest = cmat.iter().fold(0.0f64, |m, z| m.max(z.abs()));
        println!(
            "{case}: {d} x {d} matrices, random coefficients: max |C x - (f * x)| = {dev:.3e} (scale {scale:.3e}, largest entry of C {largest:.3e})"
        );
        assert!(dev <= 1e-11 * scale.max(1e-300));
    }
}

#[test]
fn matrix_convolution_equals_the_tensor_contraction() {
    for (case, beta, lambda, eps) in CASES {
        let ops = ImTimeOps::new(beta, lambda, eps);
        let (a, n, c) = (2usize, 3usize, 2usize);
        let mut seed = 20261129u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0
        };
        let r = ops.r;
        let mut f = vec![Complex::ZERO; r * a * n];
        let mut g = vec![Complex::ZERO; r * n * c];
        for x in f.iter_mut().chain(g.iter_mut()) {
            *x = Complex::new(rnd(), rnd());
        }
        let mut out = vec![Complex::ZERO; r * a * c];
        ops.convolve_mat_into(&f, &g, a, n, c, &mut out);
        // Reference: h(t, i, j) = sum_{p, q} C_pq(tau_t) sum_m f_p[i, m] g_q[m, j]
        let lg: Vec<f64> = ops.rf.iter().map(|&w| log_fermi(w)).collect();
        let (mut dev, mut scale): (f64, f64) = (0.0, 0.0);
        for t in 0..r {
            let x = ops.tau[t] / ops.beta;
            for i in 0..a {
                for j in 0..c {
                    let mut acc = Complex::ZERO;
                    for p in 0..r {
                        for q in 0..r {
                            let mut s = Complex::ZERO;
                            for m in 0..n {
                                s += f[p * a * n + i * n + m] * g[q * n * c + m * c + j];
                            }
                            acc +=
                                s * (ops.beta * pair_conv(x, ops.rf[p], ops.rf[q], lg[p], lg[q]));
                        }
                    }
                    let got = out[(t * a + i) * c + j];
                    dev = dev.max((got - acc).abs());
                    scale = scale.max(acc.abs());
                }
            }
        }
        // a 1 x 1 matrix convolution is the scalar convolution
        let (fs, gs) = (&f[..r], &g[..r]);
        let mut out_1 = vec![Complex::ZERO; r];
        ops.convolve_mat_into(fs, gs, 1, 1, 1, &mut out_1);
        let scalar = ops.convolve(fs, gs);
        let dev_1 = out_1
            .iter()
            .zip(&scalar)
            .fold(0.0, |m: f64, (x, y)| m.max((*x - *y).abs()));
        println!(
            "{case}: {a} x {n} by {n} x {c} matrices, random coefficients: max |matrix - tensor| = {dev:.3e} (scale {scale:.3e}), |1 x 1 matrix - scalar| = {dev_1:.3e}"
        );
        assert!(
            dev <= 1e-9 * scale,
            "{case}: the matrix convolution deviates"
        );
        assert!(
            dev_1 <= 1e-9 * scale,
            "{case}: the 1 x 1 matrix convolution is not the scalar one"
        );
    }
}

#[test]
fn reflection_and_convolution_match_cppdlr() {
    for (case, beta, lambda, eps) in CASES {
        let dir = testdata::dir("dlr", case);
        let ops = ImTimeOps::new(beta, lambda, eps);
        let (f1, f2) = node_values(&ops, &test_functions(&dir));
        let (g1, g2) = (ops.vals2coefs(&f1), ops.vals2coefs(&f2));
        let d_refl = rel_dev(&ops.reflect(&f2), &column(&dir, "f2_reflect_nodes.txt"));
        let d_conv = rel_dev(
            &ops.convolve(&g1, &g2),
            &column(&dir, "conv_f1_f2_nodes.txt"),
        );
        println!(
            "{case}: rel |reflect - cppdlr| = {d_refl:.3e}, rel |convolve - cppdlr| = {d_conv:.3e}"
        );
        assert!(
            d_refl <= 1e-13,
            "{case}: the reflection differs from cppdlr by {d_refl:e}"
        );
        assert!(
            d_conv <= 1e-13,
            "{case}: the time-ordered convolution differs from cppdlr by {d_conv:e}"
        );
    }
}

/// `Delta(tau)` of the half-filled Bethe lattice of half-width 2,
/// `rho(omega) = sqrt(4 - omega^2) / (2 pi)`: Simpson's rule on
/// `omega = 2 cos(theta)`.
fn bethe_delta(beta: f64, tau: f64) -> f64 {
    let n = 20000;
    let h = PI / n as f64;
    let mut s = 0.0;
    for i in 0..=n {
        let th = i as f64 * h;
        let w = match i {
            0 | 20000 => 1.0,
            i if i % 2 == 1 => 4.0,
            _ => 2.0,
        };
        s += w * th.sin().powi(2) * kernel(tau / beta, 2.0 * th.cos() * beta);
    }
    (2.0 / PI) * s * h / 3.0
}

/// A bath of two levels, `Delta(tau) = 0.16 K(tau, 1.3) + 0.09 K(tau, -0.7)`.
fn discrete_bath(beta: f64, tau: f64) -> f64 {
    0.16 * kernel(tau / beta, 1.3 * beta) + 0.09 * kernel(tau / beta, -0.7 * beta)
}

fn taus_of_grid(beta: f64, ntau: usize) -> Vec<f64> {
    (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect()
}

/// Largest deviation of the fit from `exact` on a fine grid of
/// `2001` times, and the largest magnitude of `exact` there.
fn fit_error(itops: &ImTimeOps, ntau: usize, exact: impl Fn(f64) -> f64) -> (f64, f64) {
    let taus = taus_of_grid(itops.beta, ntau);
    let vals: Vec<Complex> = taus.iter().map(|&t| Complex::new(exact(t), 0.0)).collect();
    let g = itops.fit_coefs(&taus, &vals).unwrap();
    let (mut worst, mut scale) = (0.0f64, 0.0f64);
    for i in 0..=2000 {
        let t = itops.beta * i as f64 / 2000.0;
        let fit = itops
            .basis(t)
            .iter()
            .zip(&g)
            .fold(Complex::ZERO, |s, (&k, &c)| s + k * c);
        worst = worst.max((fit.re - exact(t)).abs());
        scale = scale.max(exact(t).abs());
    }
    (worst, scale)
}

#[test]
fn fit_reproduces_a_function_of_the_span() {
    let (beta, ntau) = (5.0, 128);
    let itops = ImTimeOps::new(beta, beta * 10.0, 1e-10);
    let mut seed = 12345u64;
    let g: Vec<f64> = (0..itops.r)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
        .collect();
    let exact = |t: f64| {
        itops
            .basis(t)
            .iter()
            .zip(&g)
            .map(|(&k, &c)| k * c)
            .sum::<f64>()
    };
    let (worst, scale) = fit_error(&itops, ntau, exact);
    eprintln!("span: r = {}, worst = {worst:e} (scale {scale:e})", itops.r);
    assert!(worst <= 1e-13, "{worst:e}");
}

#[test]
fn fit_of_sampled_hybridizations() {
    for (beta, ntau) in [
        (5.0, 128),
        (5.0, 250),
        (16.0, 250),
        (16.0, 512),
        (40.0, 400),
        (40.0, 1000),
    ] {
        let itops = ImTimeOps::new(beta, beta * 10.0, 1e-10);
        let (a, sa) = fit_error(&itops, ntau, |t| discrete_bath(beta, t));
        let (b, sb) = fit_error(&itops, ntau, |t| bethe_delta(beta, t));
        eprintln!(
            "beta = {beta}, ntau = {ntau}: r = {}, discrete {a:e} (scale {sa:e}), Bethe {b:e} (scale {sb:e})",
            itops.r
        );
        assert!(a <= 1e-9, "beta = {beta}, ntau = {ntau}: discrete {a:e}");
        assert!(b <= 1e-9, "beta = {beta}, ntau = {ntau}: Bethe {b:e}");
    }
}
