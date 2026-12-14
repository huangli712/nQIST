// Project : nQIST
// File    : tests/units/xca/solver_tests.rs
// Purpose : the `tests` module of `src/xca/solver.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::xca::grid;
use crate::xca::testdata::{self};
use crate::xca::topology::connected_topologies;
use std::path::{Path, PathBuf};

struct Inputs {
    h_loc: Vec<Complex>,
    c_mats: Vec<Vec<Complex>>,
    poles: Vec<f64>,
    coeffs: Vec<Vec<Complex>>,
}

/// `H_loc.txt`, `fundamental_a.txt`, `hyb_poles.txt` and
/// `hyb_coefs.txt` of a reference case directory.
fn load_inputs(dir: &Path) -> Inputs {
    let h_loc: Vec<Complex> = testdata::read_complex(dir, "H_loc.txt")
        .iter()
        .flatten()
        .copied()
        .collect();
    let n = h_loc.len().isqrt().trailing_zeros() as usize;
    let c_mats: Vec<Vec<Complex>> = (0..n)
        .map(|a| {
            testdata::read_real(dir, &format!("fundamental_{a}.txt"))
                .iter()
                .flatten()
                .map(|&x| Complex::new(x, 0.0))
                .collect()
        })
        .collect();
    let (poles, coeffs) = testdata::read_hybridization(dir, n);
    Inputs {
        h_loc,
        c_mats,
        poles,
        coeffs,
    }
}

fn flat(dir: &Path, name: &str) -> Vec<Complex> {
    testdata::read_complex(dir, name)
        .iter()
        .flatten()
        .copied()
        .collect()
}

/// The largest absolute deviation of `got` from `want`, and the scale
/// of `want`.
fn deviation(got: &[Complex], want: &[Complex]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "number of entries");
    let scale = want.iter().map(|z| z.abs()).fold(0.0, f64::max);
    let dev = got
        .iter()
        .zip(want)
        .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
    (dev, scale)
}

/// A block-wise propagator from full-Fock-space node values
/// `(t, i, j)`.
fn blockwise(fock: &FockSpace, r: usize, full: &[Complex]) -> Ppgf {
    let n = fock.dim;
    let mut p = Ppgf::zeros(fock, r);
    for (b, states) in fock.blocks.iter().enumerate() {
        let d = states.len();
        for t in 0..r {
            for i in 0..d {
                for j in 0..d {
                    p.blocks[b][(t * d + i) * d + j] = full[(t * n + states[i]) * n + states[j]];
                }
            }
        }
    }
    p
}

/// The DLR coefficients of block `b` of a propagator.
fn block_coefs(itops: &ImTimeOps, p: &Ppgf, b: usize) -> Vec<Complex> {
    let d = p.blocks[b].len() / itops.r;
    let d = d.isqrt();
    let mut c = vec![Complex::ZERO; itops.r * d * d];
    itops.vals2coefs_columns_into(&p.blocks[b], d * d, &mut c);
    c
}

/// `sum_k phi_k(tau) cf[k]` of a block, `d x d`.
fn evaluate(itops: &ImTimeOps, cf: &[Complex], d: usize, tau: f64) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; d * d];
    for (k, &phi) in itops.basis(tau).iter().enumerate() {
        for (o, &c) in out.iter_mut().zip(&cf[k * d * d..(k + 1) * d * d]) {
            *o = *o + phi * c;
        }
    }
    out
}

#[test]
fn dyson_solution_satisfies_the_volterra_equation() {
    let dir: PathBuf = testdata::dir("dimer", "beta16");
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 0]).unwrap();
    let itops = ImTimeOps::new(16.0, 320.0, 1e-10);
    let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
    let r = itops.r;
    let sigma = blockwise(&fock, r, &flat(&dir, "bare/sig_inc_m1.txt"));
    let g = dyson(&itops, &fock, &g0, &sigma, 0.0).unwrap();
    // TRIQS/xca solves the same equation in its first self-consistency
    // iteration
    let want = flat(&dir, "dyson/iter1.txt");
    let (dev, scale) = deviation(&g.assembled(&fock), &want);
    println!(
        "Dyson equation of the first self-consistency iteration (dimer/beta16, order 1): max |G - TRIQS/xca| = {dev:.3e} (scale {scale:.3e})"
    );
    assert!(
        dev <= 1e-9 * scale,
        "the Dyson solution deviates from TRIQS/xca by {dev:e}"
    );
    // Residual of G = G0 + K * G by a quadrature independent of the
    // DLR machinery (10-point Gauss-Legendre on 40 panels), with K, G0
    // and G taken from their DLR representations.
    let (xs, ws) = grid::gauss_legendre(10);
    for (b, states) in fock.blocks.iter().enumerate() {
        let d = states.len();
        let (g0c, sc, gc) = (
            block_coefs(&itops, &g0, b),
            block_coefs(&itops, &sigma, b),
            block_coefs(&itops, &g, b),
        );
        let mut kconv = vec![Complex::ZERO; r * d * d];
        itops.convolve_mat_into(&g0c, &sc, d, d, d, &mut kconv);
        let mut kc = vec![Complex::ZERO; r * d * d];
        itops.vals2coefs_columns_into(&kconv, d * d, &mut kc);
        let mut worst = 0.0f64;
        for t in [0.37_f64, 1.1, 2.9, 5.3, 8.1, 12.7, 15.3] {
            let panels = 40;
            let mut integ = vec![Complex::ZERO; d * d];
            for p in 0..panels {
                let (a, end) = (
                    t * p as f64 / panels as f64,
                    t * (p + 1) as f64 / panels as f64,
                );
                let (mid, half) = (0.5 * (a + end), 0.5 * (end - a));
                for (j, &x) in xs.iter().enumerate() {
                    let (s, w) = (mid + half * x, half * ws[j]);
                    let (ks, gs) = (evaluate(&itops, &kc, d, t - s), evaluate(&itops, &gc, d, s));
                    for i in 0..d {
                        for k in 0..d {
                            let mut v = Complex::ZERO;
                            for m in 0..d {
                                v += ks[i * d + m] * gs[m * d + k];
                            }
                            integ[i * d + k] = integ[i * d + k] + w * v;
                        }
                    }
                }
            }
            let (gt, g0t) = (evaluate(&itops, &gc, d, t), evaluate(&itops, &g0c, d, t));
            for q in 0..d * d {
                worst = worst.max((gt[q] - g0t[q] - integ[q]).abs());
            }
        }
        println!(
            "    block {states:?}: max |G - G0 - K * G| on a dense Gauss-Legendre quadrature = {worst:.3e}"
        );
        assert!(
            worst <= 1e-9,
            "the Dyson solution does not satisfy the Volterra equation (block {states:?}): residual {worst:e}"
        );
    }
}

#[test]
fn dyson_with_zero_self_energy_rescales_the_atomic_propagator() {
    // G = G0 + eta G0 * G has the solution G0(tau) exp(-eta tau), because
    // G0(t) G0(s) = -G0(t + s) for an atomic propagator: the running eta
    // enters the Volterra equation with the sign that makes the
    // propagator decay faster, so that the effective chemical potential
    // is eta0 - eta and the converged eta is +log(Z)/beta - eta0; the
    // normalization undoes the rescaling.
    let dir: PathBuf = testdata::dir("dimer", "beta16");
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 0]).unwrap();
    let itops = ImTimeOps::new(16.0, 320.0, 1e-10);
    let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
    let zero = Ppgf::zeros(&fock, itops.r);
    let eta = 0.3;
    let g = dyson(&itops, &fock, &g0, &zero, eta).unwrap();
    let scale = g0.max_abs();
    let mut dev = 0.0f64;
    for (b, states) in fock.blocks.iter().enumerate() {
        let d = states.len();
        for (t, &tau) in itops.tau.iter().enumerate() {
            for q in 0..d * d {
                let want = g0.blocks[b][(t * d) * d + q] * (-eta * tau).exp();
                dev = dev.max((g.blocks[b][(t * d) * d + q] - want).abs());
            }
        }
    }
    println!(
        "Dyson equation with Sigma = 0 and eta = {eta}: max |G - G0 exp(-eta tau)| = {dev:.3e} (scale {scale:.3e})"
    );
    assert!(dev <= 1e-11 * scale);
    let mut back = g.clone();
    let mut eta_back = 0.0;
    let z = normalize(&itops, &fock, &mut back, &mut eta_back).unwrap();
    let dev_back = back.max_abs_diff(&g0);
    println!(
        "normalization of that solution: Z - exp(-eta beta) = {:.3e}, max |G - G0| = {dev_back:.3e}, eta after = {eta_back:.12}",
        z - (-eta * itops.beta).exp()
    );
    // The rescaling by exp(-/+eta tau) amplifies the 1e-12 accuracy of
    // the solution by exp(eta beta) = 121.
    assert!((z - (-eta * itops.beta).exp()).abs() <= 1e-11);
    assert!(dev_back <= 1e-9 * scale);
    assert!((eta_back + eta).abs() <= 1e-10);
}

/// Reference cases: (group, case, beta, lambda, eps, class of every
/// flavour, highest order of the reference data, bound on the
/// deviations relative to the reference scale). The reference of
/// e_g/beta16 stopped at diff_G = 1.7e-7 and that of e_g/beta2 at
/// 6.4e-8, so their bounds are looser than the dimer's, as is that of
/// eg_metal/beta8: its reference (ppgf tolerance 1e-7, the full DLR
/// basis of 20 poles because the compression fails) stopped at diff_G
/// of about 5e-8. The metallic case has no exact diagonalization.
/// hubbard/beta50 (Hubbard atom at half filling with two bath levels
/// per spin, a Kramers-degenerate ground state) is the low-temperature
/// case of the normalization schemes: its self-consistent `eta` is
/// 0.7 .. 0.8, `beta eta` = 35 .. 40.
const CASES: [(&str, &str, f64, f64, f64, &[usize], usize, f64); 7] = [
    ("dimer", "beta16", 16.0, 320.0, 1e-10, &[0, 0], 4, 1e-8),
    ("dimer", "beta2", 2.0, 40.0, 1e-10, &[0, 0], 4, 1e-8),
    (
        "eg_disc",
        "beta16",
        16.0,
        160.0,
        1e-10,
        &[0, 1, 0, 1],
        2,
        1e-5,
    ),
    ("eg_disc", "beta2", 2.0, 20.0, 1e-10, &[0, 1, 0, 1], 3, 1e-6),
    ("eg_metal", "beta8", 8.0, 80.0, 1e-6, &[0, 1, 0, 1], 3, 1e-6),
    ("hubbard", "beta50", 50.0, 1000.0, 1e-10, &[0, 1], 3, 1e-8),
    // a complex Hermitian H_loc (three orbitals on a ring with flux)
    ("triangle", "beta5", 5.0, 100.0, 1e-10, &[0, 0, 0], 3, 1e-8),
];

type Case<'a> = (&'a str, &'a str, f64, f64, f64, &'a [usize], usize, f64);

/// The value of `key` in the `summary.txt` of a self-consistent
/// reference.
/// Largest entry-wise difference of two objects on the nodes.
fn ppgf_difference(a: &Ppgf, b: &Ppgf) -> f64 {
    a.blocks
        .iter()
        .zip(&b.blocks)
        .map(|(x, y)| {
            x.iter()
                .zip(y)
                .map(|(p, q)| (*p - *q).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max)
}

/// A hybridization that leaves a flavour untouched (a zero row and
/// column of its coefficient matrices): the barred operators of that
/// flavour vanish, the diagrams through them contribute nothing. The
/// Hubbard atom with only its first flavour hybridizing is the limit
/// of the atom whose second flavour hybridizes by `eps` times its bath.
#[test]
fn a_flavour_without_hybridization_is_the_limit_of_a_weak_one() -> Result<(), String> {
    let dir: PathBuf = testdata::dir("hubbard", "beta50");
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 1]).unwrap();
    let itops = ImTimeOps::new(50.0, 1000.0, 1e-10);
    let run = |eps: f64| {
        let coeffs: Vec<Vec<Complex>> = inp
            .coeffs
            .iter()
            .map(|c| vec![c[0], eps * c[1], eps * c[2], eps * c[3]])
            .collect();
        let mut solver = Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &coeffs, 2)?;
        solver.solve()
    };
    let (none, weak) = (run(0.0)?, run(1e-7)?);
    let (dev_g, dev_s) = (
        ppgf_difference(&none.ppgf, &weak.ppgf),
        ppgf_difference(&none.sigma, &weak.sigma),
    );
    eprintln!(
        "flavour 2 hybridizing by eps = 1e-7: max |G(eps) - G(0)| = {dev_g:e}, max |Sigma(eps) - Sigma(0)| = {dev_s:e}"
    );
    assert!(dev_g <= 1e-6, "{dev_g:e}");
    assert!(dev_s <= 1e-6, "{dev_s:e}");
    Ok(())
}

/// Without any hybridization the self-consistent solution is the
/// atomic propagator: zero self-energy, no shift of the level.
#[test]
fn zero_hybridization_leaves_the_atomic_propagator() -> Result<(), String> {
    let dir: PathBuf = testdata::dir("hubbard", "beta50");
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, &[0, 1]).unwrap();
    let itops = ImTimeOps::new(50.0, 1000.0, 1e-10);
    let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
    let coeffs = vec![vec![Complex::ZERO; 4]; inp.poles.len()];
    let mut solver = Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &coeffs, 2)?;
    let sc = solver.solve()?;
    let zero = Ppgf::zeros(&fock, itops.r);
    let (dev_g, dev_s) = (
        ppgf_difference(&sc.ppgf, &g0),
        ppgf_difference(&sc.sigma, &zero),
    );
    eprintln!(
        "zero hybridization: eta = {:e}, max |G - G0| = {dev_g:e}, max |Sigma| = {dev_s:e}",
        sc.eta
    );
    assert!(sc.eta.abs() <= 1e-12, "{}", sc.eta);
    assert!(dev_g <= 1e-12, "{dev_g:e}");
    assert!(dev_s == 0.0, "{dev_s:e}");
    Ok(())
}

fn summary_value(dir: &Path, key: &str) -> f64 {
    std::fs::read_to_string(dir.join("summary.txt"))
        .unwrap()
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            if parts.next() == Some(key) {
                parts.next().and_then(|v| v.parse().ok())
            } else {
                None
            }
        })
        .unwrap()
}

/// The names of the observables in `summary.txt`.
fn observable_names(dir: &Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("summary.txt"))
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("obs_"))
        .map(|rest| rest.split_whitespace().next().unwrap().to_string())
        .collect()
}

/// The Fock-diagonal weight of the observable `name`, in terms of the
/// occupation numbers `occ[a][s]` of the flavours.
fn observable_weight(name: &str, occ: &[Vec<f64>]) -> Option<Box<dyn Fn(usize) -> f64>> {
    let n = occ.len();
    let at = |a: usize| {
        occ.get(a)
            .cloned()
            .unwrap_or_else(|| vec![0.0; occ[0].len()])
    };
    let (n0, n1, n2, n3) = (at(0), at(1), at(2), at(3));
    Some(match name {
        "n0" | "n_up0" => Box::new(move |s| n0[s]),
        "n1" => Box::new(move |s| n1[s]),
        "n0n1" | "docc" | "docc_0" => Box::new(move |s| n0[s] * n1[s]),
        "docc_1" => Box::new(move |s| n2[s] * n3[s]),
        "n_up1" | "n2" => Box::new(move |s| n2[s]),
        "n1n2" => Box::new(move |s| n1[s] * n2[s]),
        "n0_n1" => Box::new(move |s| (n0[s] + n1[s]) * (n2[s] + n3[s])),
        "n_total" => {
            let occ = occ.to_vec();
            Box::new(move |s| (0..n).map(|a| occ[a][s]).sum())
        }
        _ => return None,
    })
}

/// Self-consistent solutions of the orders `first..=last` against the
/// reference data of a case and, when `with_ed`, against its exact
/// diagonalization.
fn check_self_consistent(case: &Case, first: usize, last: usize, with_ed: bool, tier: &str) {
    let (group, name, beta, lambda, eps, classes, _, bound) = *case;
    let dir: PathBuf = testdata::dir(group, name);
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, classes).unwrap();
    let itops = ImTimeOps::new(beta, lambda, eps);
    let occ: Vec<Vec<f64>> = (0..fock.n).map(|a| fock.occupation(a)).collect();
    let mut err_ed_previous = f64::INFINITY;
    for order in first..=last {
        let reference = dir.join(format!("sc/m{order}"));
        let mut solver =
            Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, order).unwrap();
        let start = std::time::Instant::now();
        let sc = solver.solve().unwrap();
        let g_tau = solver.green_function(&sc).unwrap();
        let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
        let diff_ref = summary_value(&reference, "diff_G");
        let iter_ref = summary_value(&reference, "n_ppsc_iter");
        println!(
            "[{tier}] {group}/{name} order {order}: {} iterations (TRIQS/xca {}), final max |G_new - G| = {:.3e} (TRIQS/xca {diff_ref:.3e}), eta = {:+.12} (TRIQS/xca {eta_ref:+.12}), -Tr G(beta) - 1 = {:+.1e}, {:.0} ms",
            sc.iterations,
            iter_ref,
            sc.diff,
            sc.eta,
            sc.z - 1.0,
            start.elapsed().as_millis()
        );
        for (i, (diff, eta)) in sc.history.iter().enumerate() {
            println!("    iteration {i}: max |G_new - G| = {diff:.3e}, eta = {eta:+.12}");
        }
        let mut worst = 0.0f64;
        let mut report = |what: &str, dev: f64, scale: f64| {
            println!(
                "    {what}: max deviation from TRIQS/xca = {dev:.3e} (reference scale {scale:.3e})"
            );
            worst = worst.max(dev / scale.max(1e-300));
            assert!(
                dev <= bound * scale,
                "{what}: deviates from TRIQS/xca by {dev:e}"
            );
        };
        report("eta", (sc.eta - eta_ref).abs(), eta_ref.abs().max(1.0));
        let want = flat(&reference, "G_nodes.txt");
        report(
            "pseudo-particle propagator",
            deviation(&sc.ppgf.assembled(&fock), &want).0,
            want.iter().map(|z| z.abs()).fold(0.0, f64::max),
        );
        let want = flat(&reference, "sigma_nodes.txt");
        report(
            "self-energy",
            deviation(&sc.sigma.assembled(&fock), &want).0,
            want.iter().map(|z| z.abs()).fold(0.0, f64::max),
        );
        let want = flat(&reference, "G_tau_nodes.txt");
        report(
            "single-particle G",
            deviation(&g_tau, &want).0,
            want.iter().map(|z| z.abs()).fold(0.0, f64::max),
        );
        for name in observable_names(&reference) {
            let want = summary_value(&reference, &format!("obs_{name}"));
            let weight = observable_weight(&name, &occ).unwrap();
            let got = expectation(&itops, &fock, &sc.ppgf, &fock.diagonal(weight)).unwrap();
            let dev = (got.re - want).abs();
            println!(
                "    observable {name}: {:.12} (TRIQS/xca {want:.12}), deviation {dev:.3e}",
                got.re
            );
            assert!(dev <= bound.max(1e-9), "observable {name}");
        }
        if with_ed {
            // The exact diagonalization: G on the dense grid through the
            // DLR representation. The error must fall order by order and
            // equal the error of the reference.
            let ed = dir.join("ed");
            let n2 = fock.n * fock.n;
            let mut gcoef = vec![Complex::ZERO; itops.r * n2];
            itops.vals2coefs_columns_into(&g_tau, n2, &mut gcoef);
            let g_ed = flat(&ed, "G_tau_dense.txt");
            let taus: Vec<f64> = testdata::read_real(&dir, "tau_dense.txt")
                .iter()
                .map(|row| row[0])
                .collect();
            let mut err_ed = 0.0f64;
            for (t, &tau) in taus.iter().enumerate() {
                let basis = itops.basis(tau);
                for q in 0..n2 {
                    let mut value = Complex::ZERO;
                    for k in 0..itops.r {
                        value += basis[k] * gcoef[k * n2 + q];
                    }
                    err_ed = err_ed.max((value - g_ed[t * n2 + q]).abs());
                }
            }
            let err_ref = summary_value(&ed, &format!("err_m{order}"));
            println!(
                "    max |G - G_ED| on the dense grid = {err_ed:.6e} (TRIQS/xca {err_ref:.6e})"
            );
            assert!(
                err_ed <= 1.001 * err_ref + 1e-6,
                "the error against the exact diagonalization is {err_ed:e}, the reference has {err_ref:e}"
            );
            if order > 1 {
                assert!(
                    err_ed < err_ed_previous,
                    "the error against the exact diagonalization does not fall from order {} to {order}",
                    order - 1
                );
            }
            err_ed_previous = err_ed;
            for name in observable_names(&ed) {
                let Some(weight) = observable_weight(&name, &occ) else {
                    continue;
                };
                let want = summary_value(&ed, &format!("obs_{name}"));
                let got = expectation(&itops, &fock, &sc.ppgf, &fock.diagonal(weight))
                    .unwrap()
                    .re;
                println!(
                    "    against ED: {name} = {got:.9} (ED {want:.9}), deviation {:.3e}",
                    (got - want).abs()
                );
            }
        }
        println!(
            "    worst deviation relative to the reference scale: {worst:.3e} (bound {bound:.0e})"
        );
    }
}

#[test]
fn self_consistent_solutions_match_triqs_xca() {
    for (i, last) in [3, 3, 2, 2].into_iter().enumerate() {
        check_self_consistent(&CASES[i], 1, last, true, "default");
    }
    check_self_consistent(&CASES[4], 1, 2, false, "default");
    check_self_consistent(&CASES[5], 1, 3, true, "default");
    check_self_consistent(&CASES[6], 1, 3, true, "default");
}

/// Heavy: the highest orders (minutes in debug mode, seconds in
/// release mode).
#[test]
#[ignore]
fn highest_orders_match_triqs_xca() {
    for i in [0usize, 1, 3] {
        check_self_consistent(&CASES[i], CASES[i].6, CASES[i].6, true, "heavy");
    }
    check_self_consistent(&CASES[4], 3, 3, false, "heavy");
    let mut schemes = vec![("root", Normalization::Root)];
    schemes.extend(ODE_SCHEMES);
    check_normalization(&CASES[0], &schemes, 1, 3, "heavy");
    check_normalization(&CASES[5], &ODE_SCHEMES, 2, 3, "heavy");
}

/// The normalization schemes other than 'classic' and 'root' and their
/// names in the references of TRIQS/xca (`norm/<name>/m<M>`).
const ODE_SCHEMES: [(&str, Normalization); 4] = [
    ("ode+root", Normalization::OdeRoot),
    ("ode+classic", Normalization::OdeClassic),
    ("odeG+root", Normalization::OdeGRoot),
    ("odeG+classic", Normalization::OdeGClassic),
];

/// Self-consistent solutions under the normalization schemes `schemes`
/// for the orders `first..=last` against the references of TRIQS/xca
/// under the same schemes (`norm/<name>/m<M>`).
fn check_normalization(
    case: &Case,
    schemes: &[(&str, Normalization)],
    first: usize,
    last: usize,
    tier: &str,
) {
    let (group, name, beta, lambda, eps, classes, _, bound) = *case;
    let dir: PathBuf = testdata::dir(group, name);
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, classes).unwrap();
    let itops = ImTimeOps::new(beta, lambda, eps);
    for order in first..=last {
        for (label, scheme) in schemes {
            let reference = dir.join(format!("norm/{label}/m{order}"));
            let mut solver =
                Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, order).unwrap();
            solver.normalization = *scheme;
            let start = std::time::Instant::now();
            let sc = solver
                .solve()
                .unwrap_or_else(|e| panic!("{group}/{name} {label} order {order}: {e}"));
            let g_tau = solver.green_function(&sc).unwrap();
            let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
            println!(
                "[{tier}] {group}/{name} {label} order {order}: {} iterations (TRIQS/xca {}), final max |G_new - G| = {:.3e} (TRIQS/xca {:.3e}), eta = {:+.12} (TRIQS/xca {eta_ref:+.12}), -Tr G(beta) - 1 = {:+.1e}, {:.0} ms",
                sc.iterations,
                summary_value(&reference, "n_ppsc_iter"),
                sc.diff,
                summary_value(&reference, "diff_G"),
                sc.eta,
                sc.z - 1.0,
                start.elapsed().as_millis()
            );
            let mut worst = 0.0f64;
            // without a final root finding eta keeps the relative error of the integration
            // without a final root finding a scheme keeps the relative error (1e-3) of the continuation in eta and
            // in the propagators: it is compared with a 1e-6 bound
            let scheme_bound = if matches!(
                scheme,
                Normalization::OdeClassic | Normalization::OdeGClassic
            ) {
                bound.max(1e-6)
            } else {
                bound
            };
            let (dev, scale) = ((sc.eta - eta_ref).abs(), eta_ref.abs().max(1.0));
            println!(
                "    eta: max deviation from TRIQS/xca = {dev:.3e} (reference scale {scale:.3e})"
            );
            worst = worst.max(dev / scale);
            assert!(
                dev <= scheme_bound * scale,
                "eta: deviates from TRIQS/xca by {dev:e}"
            );
            let mut report = |what: &str, dev: f64, scale: f64| {
                println!(
                    "    {what}: max deviation from TRIQS/xca = {dev:.3e} (reference scale {scale:.3e})"
                );
                worst = worst.max(dev / scale.max(1e-300));
                assert!(
                    dev <= scheme_bound * scale,
                    "{what}: deviates from TRIQS/xca by {dev:e}"
                );
            };
            let want = flat(&reference, "G_nodes.txt");
            report(
                "pseudo-particle propagator",
                deviation(&sc.ppgf.assembled(&fock), &want).0,
                want.iter().map(|z| z.abs()).fold(0.0, f64::max),
            );
            let want = flat(&reference, "sigma_nodes.txt");
            report(
                "self-energy",
                deviation(&sc.sigma.assembled(&fock), &want).0,
                want.iter().map(|z| z.abs()).fold(0.0, f64::max),
            );
            let want = flat(&reference, "G_tau_nodes.txt");
            report(
                "single-particle G",
                deviation(&g_tau, &want).0,
                want.iter().map(|z| z.abs()).fold(0.0, f64::max),
            );
            println!(
                "    worst deviation relative to the reference scale: {worst:.3e} (bound {bound:.0e})"
            );
        }
    }
}

/// 'root' on the dimer and the adiabatic schemes on the Hubbard atom at
/// order 1 against their own references of TRIQS/xca (the adiabatic
/// continuation costs about a minute per solution in debug mode, so
/// the higher orders and the dimer are in the heavy tier).
#[test]
fn normalization_schemes_match_triqs_xca() {
    check_normalization(&CASES[0], &[("root", Normalization::Root)], 1, 3, "default");
    check_normalization(&CASES[5], &ODE_SCHEMES, 1, 1, "default");
}

/// At low temperature the root of `Z_eta = 1` lies far from the atomic
/// value `eta = 0` (hubbard/beta50: `beta eta` = 35), where the solution
/// of the Dyson equation grows like `exp(beta eta)` and its trace at
/// `beta` is ill-conditioned: Halley's method started at `eta = 0`
/// fails there (in TRIQS/xca it ends at `eta = -9.2e+02` after 20
/// self-consistency iterations), the adiabatic continuation provides a
/// starting point in the basin of the root, and the 'classic' scheme
/// reaches the root through the magnitude of `Z` alone.
#[test]
fn root_finding_needs_the_adiabatic_continuation_at_low_temperature() {
    let (group, name, beta, lambda, eps, classes, ..) = CASES[5];
    let dir: PathBuf = testdata::dir(group, name);
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, classes).unwrap();
    let itops = ImTimeOps::new(beta, lambda, eps);
    let mut solver = Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, 1).unwrap();
    let mut ev = Evaluator::new(&itops, &fock, &inp.poles, &inp.coeffs).unwrap();
    let g0 = atomic_ppgf(&fock, &inp.h_loc, &itops).0;
    let sigma = ev.self_energy(&g0, 1).unwrap();
    let (z0, _, _) = solver.z_minus_one_and_derivatives(&sigma, 0.0).unwrap();
    let mut eta = 0.0;
    let failure = solver.halley(&sigma, &mut eta);
    let message = match &failure {
        Ok(()) => "converged".to_string(),
        Err(e) => e.clone(),
    };
    println!(
        "Z(eta = 0) - 1 = {z0:+.3e} for the self-energy of the atomic propagator; Halley's method started at eta = 0: {message}"
    );
    assert!(
        failure.is_err(),
        "Halley's method started at eta = 0 must fail here, it returned eta = {eta:e}"
    );
    for start in [
        solver.ode_eta(&sigma).unwrap(),
        solver.ode_g(&sigma).unwrap(),
    ] {
        let mut eta = start;
        solver.halley(&sigma, &mut eta).unwrap();
        let (z, _, _) = solver.z_minus_one_and_derivatives(&sigma, eta).unwrap();
        println!(
            "    started at the continuation {start:+.15}: Halley's method reaches eta = {eta:+.15}, Z - 1 = {z:+.1e}"
        );
        assert!(z.abs() < 1e-9, "the root of Z was not reached");
    }
    // the self-consistent iteration of order 1 against its 'classic' solution
    let reference = dir.join("sc/m1");
    let eta_ref = testdata::read_real(&reference, "eta.txt")[0][0];
    let want = flat(&reference, "G_tau_nodes.txt");
    solver.normalization = Normalization::Root;
    let failure = solver.solve();
    assert!(
        failure.is_err(),
        "'root' started at eta = 0 must fail at this temperature"
    );
    for scheme in ODE_SCHEMES {
        solver.normalization = scheme.1;
        let sc = solver.solve().unwrap();
        let (dev, scale) = deviation(&solver.green_function(&sc).unwrap(), &want);
        println!(
            "    {:?}: {} iterations, eta = {:+.12} ('classic' {eta_ref:+.12}), max |G - G_classic| = {dev:.3e}",
            scheme.1, sc.iterations, sc.eta
        );
        if matches!(scheme.1, Normalization::OdeRoot | Normalization::OdeGRoot) {
            assert!((sc.eta - eta_ref).abs() <= 1e-9);
            assert!(
                dev <= 1e-8 * scale,
                "the root of a scheme with Halley's method differs from the classic solution"
            );
        } else {
            // without the final root finding eta carries the relative error of the integration
            assert!((sc.eta - eta_ref).abs() <= 1e-3);
            assert!(dev <= 1e-4 * scale);
        }
    }
}

/// The RK23 integrator against scipy's `solve_ivp(method = 'RK23')` on
/// `y' = y cos t` from 0 to 1 with `atol = 1e-6` (`rtol = 1e-3`): 23
/// evaluations of the right-hand side (5 accepted and 2 rejected steps)
/// and `y(1) = 2.3194744277772608` (the exact value is 2.319776824715853).
#[test]
fn rk23_follows_scipy() {
    let y0 = [Complex::ONE, Complex::new(0.0, 1.0)];
    let (y, nfev) = rk23(
        &mut |t, y| Ok(vec![y[0] * t.cos(), y[1] * t.cos()]),
        &y0,
        1e-6,
    )
    .unwrap();
    let exact = 1.0f64.sin().exp();
    let err = y[0].re - exact;
    println!(
        "RK23: {nfev} evaluations, y(1) = {} + {} i, exact {exact}",
        y[0].re, y[1].im
    );
    assert_eq!(nfev, 23);
    assert!(
        (y[0].re - 2.3194744277772608).abs() <= 1e-14
            && (y[1].im - 2.3194744277772608).abs() <= 1e-14
    );
    // the accuracy is that of the relative tolerance 1e-3
    assert!(err.abs() <= 1e-3 * exact);
}

/// The spin operators of the Hubbard atom (flavours 0 = up, 1 = down)
/// as block-sparse operators: `S_z = (n_0 - n_1) / 2`, `S_+ = c^dag_0 c_1`
/// and `S_- = c^dag_1 c_0`.
fn spin_operators(inp: &Inputs, fock: &FockSpace) -> (BlockOp, BlockOp, BlockOp) {
    let dim = fock.dim;
    let (n0, n1) = (fock.occupation(0), fock.occupation(1));
    let mut sz = vec![Complex::ZERO; dim * dim];
    for s in 0..dim {
        sz[s * dim + s] = Complex::new(0.5 * (n0[s] - n1[s]), 0.0);
    }
    // c^dag_a c_b = (c_a)^T c_b in the Fock basis of the real fundamental operators
    let product = |a: usize, b: usize| -> Vec<Complex> {
        let mut out = vec![Complex::ZERO; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                for k in 0..dim {
                    out[i * dim + j] += inp.c_mats[a][k * dim + i] * inp.c_mats[b][k * dim + j];
                }
            }
        }
        out
    };
    let (sp, sm) = (product(0, 1), product(1, 0));
    (
        fock.block_sparse_operator(&sz).unwrap(),
        fock.block_sparse_operator(&sp).unwrap(),
        fock.block_sparse_operator(&sm).unwrap(),
    )
}

/// The one-time correlator of the fundamental operators is the
/// single-particle Green's function, topology by topology (the
/// consistency the test of TRIQS/xca checks).
#[test]
fn correlator_of_the_fundamental_operators_is_the_green_function() {
    let case = &CASES[0];
    let inp = load_inputs(&testdata::dir(case.0, case.1));
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, case.5).unwrap();
    let itops = ImTimeOps::new(case.2, case.3, case.4);
    let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
    let mut ev = Evaluator::new(&itops, &fock, &inp.poles, &inp.coeffs).unwrap();
    let (c, cdag): (Vec<&BlockOp>, Vec<&BlockOp>) =
        (fock.c.iter().collect(), fock.cdag.iter().collect());
    let mut worst = 0.0f64;
    for order in 1..=2 {
        for topo in connected_topologies(order) {
            let g = ev.green_function_topology(&g0, &topo).unwrap();
            let corr = ev.correlator_topology(&g0, &topo, &c, &cdag).unwrap();
            let (dev, scale) = deviation(&corr, &g);
            worst = worst.max(dev / scale);
        }
        let g = ev.green_function_order(&g0, order).unwrap();
        let corr = ev.correlator_order(&g0, order, &c, &cdag).unwrap();
        let (dev, scale) = deviation(&corr, &g);
        worst = worst.max(dev / scale);
    }
    println!(
        "correlator of (c, c^dag) against the single-particle Green's function, orders 1-2: {worst:.3e} (relative)"
    );
    assert!(
        worst <= 1e-14,
        "the correlator of the fundamental operators deviates from the Green's function by {worst:.3e}"
    );
}

/// The spin correlators `[S_z, S_+] (tau) x [S_z, S_-] (0)` of the
/// Hubbard atom: the raw value of every topology and the
/// self-consistent increments against TRIQS/xca, and `-C` against the
/// exact `<T O(tau) O(0)>`.
#[test]
fn spin_correlator_matches_triqs_xca_and_ed() {
    let case = &CASES[5];
    let dir = testdata::dir(case.0, case.1);
    let inp = load_inputs(&dir);
    let fock = FockSpace::new(&inp.h_loc, &inp.c_mats, case.5).unwrap();
    let itops = ImTimeOps::new(case.2, case.3, case.4);
    let (sz, sp, sm) = spin_operators(&inp, &fock);
    let (ops_tau, ops_0): (Vec<&BlockOp>, Vec<&BlockOp>) = (vec![&sz, &sp], vec![&sz, &sm]);
    let corr = dir.join("corr");
    let (g0, _) = atomic_ppgf(&fock, &inp.h_loc, &itops);
    let mut ev = Evaluator::new(&itops, &fock, &inp.poles, &inp.coeffs).unwrap();
    let mut worst = 0.0f64;
    for order in 1..=3 {
        for (k, topo) in connected_topologies(order).iter().enumerate() {
            let raw = ev.correlator_topology(&g0, topo, &ops_tau, &ops_0).unwrap();
            let want = flat(
                &corr.join("bare"),
                &format!("corr_m{order}_topo{k}_raw.txt"),
            );
            let (dev, scale) = deviation(&raw, &want);
            worst = worst.max(dev / scale);
        }
    }
    println!("spin correlator, bare orders 1-3 against TRIQS/xca: {worst:.3e} (relative)");
    assert!(
        worst <= 1e-12,
        "the raw spin correlator deviates from TRIQS/xca by {worst:.3e}"
    );
    // self-consistent, and against the exact diagonalization on the dense grid
    let taus: Vec<f64> = testdata::read_real(&dir, "tau_dense.txt")
        .iter()
        .map(|row| row[0])
        .collect();
    let exact = flat(&corr.join("ed"), "corr_tau_dense.txt");
    let mut err_previous = f64::INFINITY;
    for order in 1..=3 {
        let mut solver =
            Solver::new(&itops, &fock, &inp.h_loc, &inp.poles, &inp.coeffs, order).unwrap();
        let sc = solver.solve().unwrap();
        let got = solver.one_time_correlator(&sc, &ops_tau, &ops_0).unwrap();
        let want = flat(&corr.join("sc"), &format!("corr_cum_m{order}.txt"));
        let (dev, scale) = deviation(&got, &want);
        let mut cf = vec![Complex::ZERO; itops.r * 4];
        itops.vals2coefs_columns_into(&got, 4, &mut cf);
        let mut err = 0.0f64;
        for (t, &tau) in taus.iter().enumerate() {
            let basis = itops.basis(tau);
            for q in 0..4 {
                let mut value = Complex::ZERO;
                for k in 0..itops.r {
                    value += basis[k] * cf[k * 4 + q];
                }
                err = err.max((-value - exact[t * 4 + q]).abs());
            }
        }
        println!(
            "spin correlator order {order}: against TRIQS/xca {dev:.3e} (scale {scale:.3e}); max |-C - <T O O>_ED| on the dense grid = {err:.6e}"
        );
        assert!(
            dev <= 1e-8 * scale,
            "order {order}: the spin correlator deviates from TRIQS/xca by {dev:.3e}"
        );
        if order > 1 {
            assert!(
                err < err_previous,
                "the error of the spin correlator against the exact one does not fall at order {order}: {err:e} after {err_previous:e}"
            );
        }
        err_previous = err;
    }
}
