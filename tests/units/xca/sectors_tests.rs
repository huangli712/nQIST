// Project : nQIST
// File    : tests/units/xca/sectors_tests.rs
// Purpose : the `tests` module of `src/xca/sectors.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::xca::testdata;
use std::path::PathBuf;

/// Reference cases of `data/triqs_xca`:
/// (group, case, beta, lambda, eps, class of every flavour).
const CASES: [(&str, &str, f64, f64, f64, &[usize]); 3] = [
    ("dimer", "beta16", 16.0, 320.0, 1e-10, &[0, 0]),
    ("eg_disc", "beta16", 16.0, 160.0, 1e-10, &[0, 1, 0, 1]),
    // a complex Hermitian H_loc
    ("triangle", "beta5", 5.0, 100.0, 1e-10, &[0, 0, 0]),
];

type Case<'a> = (&'a str, &'a str, f64, f64, f64, &'a [usize]);

struct Inputs {
    dir: PathBuf,
    fock: FockSpace,
    h_loc: Vec<Complex>,
    itops: ImTimeOps,
}

fn load(case: &Case) -> Inputs {
    let dir = testdata::dir(case.0, case.1);
    let h_loc: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
        .iter()
        .flatten()
        .copied()
        .collect();
    let n = h_loc.len().isqrt().trailing_zeros() as usize;
    let c_mats: Vec<Vec<Complex>> = (0..n)
        .map(|a| {
            testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                .iter()
                .flatten()
                .map(|&x| Complex::new(x, 0.0))
                .collect()
        })
        .collect();
    let fock = FockSpace::new(&h_loc, &c_mats, case.5).unwrap();
    let itops = ImTimeOps::new(case.2, case.3, case.4);
    Inputs {
        dir,
        fock,
        h_loc,
        itops,
    }
}

fn matmul(a: &[Complex], b: &[Complex], n: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for k in 0..n {
            for j in 0..n {
                out[i * n + j] += a[i * n + k] * b[k * n + j];
            }
        }
    }
    out
}

fn matmul_real(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            for j in 0..n {
                out[i * n + j] += a[i * n + k] * b[k * n + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|i| (0..n).map(move |j| a[j * n + i]))
        .collect()
}

fn max_abs(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.abs()).fold(0.0, f64::max)
}

#[test]
fn hermitian_eigen_decomposes_small_matrices() {
    let a2 = [2.0, 1.0, 1.0, 2.0];
    let (e, _) = symmetric_eigen(&a2, 2);
    println!("eigenvalues of [[2, 1], [1, 2]]: {e:?}");
    assert!((e[0] - 1.0).abs() < 1e-14 && (e[1] - 3.0).abs() < 1e-14);
    // A = U diag(e) U^T and U^T U = I, also for a matrix that is not
    // diagonally dominant
    let a3 = [4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, -1.0];
    for (a, n) in [(&a2[..], 2usize), (&a3[..], 3usize)] {
        let (e, u) = symmetric_eigen(a, n);
        let mut diag = vec![0.0; n * n];
        for k in 0..n {
            diag[k * n + k] = e[k];
        }
        let ut = transpose(&u, n);
        let back = matmul_real(&matmul_real(&u, &diag, n), &ut, n);
        let ut_u = matmul_real(&ut, &u, n);
        let dev_a = back
            .iter()
            .zip(a.iter())
            .fold(0.0, |m: f64, (&x, &y)| m.max((x - y).abs()));
        let dev_u = ut_u.iter().enumerate().fold(0.0, |m: f64, (k, &x)| {
            m.max((x - if k / n == k % n { 1.0 } else { 0.0 }).abs())
        });
        println!(
            "{n} x {n} matrix: eigenvalues {e:?}, |U diag(e) U^T - A| = {dev_a:.3e}, |U^T U - I| = {dev_u:.3e}"
        );
        assert!(dev_a < 1e-13 && dev_u < 1e-13);
    }
}

#[test]
fn reference_inputs_give_canonical_operators() {
    for case in &CASES {
        let inp = load(case);
        let fock = &inp.fock;
        let dim = fock.dim;
        println!(
            "{}: n = {}, dim = {}, classes {:?}, {} blocks = {:?}",
            case.1,
            fock.n,
            dim,
            fock.classes,
            fock.blocks.len(),
            fock.blocks
        );
        // c^dag is the adjoint of c; {c_a, c^dag_b} = delta_ab; {c_a, c_b} = 0
        let (mut dev_adj, mut dev_anticomm, mut dev_nil): (f64, f64, f64) = (0.0, 0.0, 0.0);
        let sum = |x: &[Complex], y: &[Complex]| -> Vec<Complex> {
            let (xy, yx) = (matmul(x, y, dim), matmul(y, x, dim));
            xy.iter().zip(&yx).map(|(p, q)| *p + *q).collect()
        };
        for a in 0..fock.n {
            let (c, cdag) = (fock.c[a].assembled(fock), fock.cdag[a].assembled(fock));
            for i in 0..dim {
                for j in 0..dim {
                    dev_adj = dev_adj.max((cdag[i * dim + j] - c[j * dim + i].conj()).abs());
                }
            }
            for b in 0..fock.n {
                let (ca, cb) = (fock.c[a].assembled(fock), fock.c[b].assembled(fock));
                let cdb = fock.cdag[b].assembled(fock);
                let mut anticomm = sum(&ca, &cdb);
                if a == b {
                    for i in 0..dim {
                        anticomm[i * dim + i] -= Complex::ONE;
                    }
                }
                dev_anticomm = dev_anticomm.max(max_abs(&anticomm));
                dev_nil = dev_nil.max(max_abs(&sum(&ca, &cb)));
            }
        }
        // Flavours of one class share their block structure.
        let mut dev_class = 0;
        for a in 0..fock.n {
            for b in 0..fock.n {
                if fock.classes[a] == fock.classes[b] {
                    for blk in 0..fock.n_blocks() {
                        if fock.c[a].dst(blk) != fock.c[b].dst(blk)
                            || fock.cdag[a].dst(blk) != fock.cdag[b].dst(blk)
                        {
                            dev_class += 1;
                        }
                    }
                }
            }
        }
        println!(
            "  |c^dag - adjoint(c)| = {dev_adj:.3e}, |{{c_a, c^dag_b}} - delta_ab| = {dev_anticomm:.3e}, |{{c_a, c_b}}| = {dev_nil:.3e}, block-structure mismatches within classes = {dev_class}"
        );
        assert!(
            dev_adj <= 1e-14 && dev_anticomm <= 1e-14 && dev_nil <= 1e-14,
            "{}: the fundamental operators are not canonical",
            case.1
        );
        assert_eq!(
            dev_class, 0,
            "{}: flavours of one class differ in block structure",
            case.1
        );
        // the Hamiltonian is block diagonal
        let off = (0..dim)
            .flat_map(|i| (0..dim).map(move |j| (i, j)))
            .filter(|(i, j)| fock.block_of[*i] != fock.block_of[*j])
            .map(|(i, j)| inp.h_loc[i * dim + j].abs())
            .fold(0.0, f64::max);
        println!("  largest Hamiltonian element between different blocks: {off:.3e}");
        assert_eq!(off, 0.0);
        // the nodes are those of the reference case
        let want_tau: Vec<f64> = testdata::read_real(&inp.dir, "tau.txt")
            .iter()
            .map(|row| row[0])
            .collect();
        let dev_tau = inp
            .itops
            .tau
            .iter()
            .zip(&want_tau)
            .fold(0.0, |m: f64, (&a, &b)| m.max((a - b).abs()));
        println!(
            "  r = {}, max |tau - reference| = {dev_tau:.3e}",
            inp.itops.r
        );
        assert_eq!(inp.itops.r, want_tau.len(), "{}: rank", case.1);
        assert!(dev_tau <= 1e-13 * inp.itops.beta);
    }
}

/// `hermitian_eigen` on complex Hermitian matrices: `A U = U diag(e)` and
/// `U^+ U = I`, and the real path for real matrices.
#[test]
fn hermitian_eigen_decomposes_complex_matrices() {
    // a ring with flux: off-diagonal phases that do not cancel around the loop
    let (c1, c2) = (
        Complex::new(0.0, 1.0),
        Complex::new(1.0, 1.0) * std::f64::consts::FRAC_1_SQRT_2,
    );
    let ring = [
        Complex::new(3.0, 0.0),
        Complex::ONE,
        c1,
        Complex::ONE,
        Complex::new(1.0, 0.0),
        c2,
        -c1,
        c2.conj(),
        Complex::new(-2.0, 0.0),
    ];
    // 2 x 2 with a complex off-diagonal entry
    let two = [
        Complex::new(2.0, 0.0),
        c2,
        c2.conj(),
        Complex::new(2.0, 0.0),
    ];
    for (a, n, want) in [
        (&two[..], 2usize, vec![1.0, 3.0]),
        (&ring[..], 3usize, vec![]),
    ] {
        let (e, u) = hermitian_eigen(a, n);
        let diag: Vec<Complex> = (0..n * n)
            .map(|k| {
                if k / n == k % n {
                    Complex::new(e[k % n], 0.0)
                } else {
                    Complex::ZERO
                }
            })
            .collect();
        let back = matmul(&matmul(&u, &diag, n), &conjugate_transpose(&u, n), n);
        let ut_u = matmul(&conjugate_transpose(&u, n), &u, n);
        let dev_a = back
            .iter()
            .zip(a.iter())
            .fold(0.0, |m: f64, (x, y)| m.max((*x - *y).abs()));
        let dev_u = ut_u.iter().enumerate().fold(0.0, |m: f64, (k, &x)| {
            m.max(
                (x - if k / n == k % n {
                    Complex::ONE
                } else {
                    Complex::ZERO
                })
                .abs(),
            )
        });
        println!(
            "{n} x {n} Hermitian matrix: eigenvalues {e:?}, |U diag(e) U^+ - A| = {dev_a:.3e}, |U^+ U - I| = {dev_u:.3e}"
        );
        assert!(dev_a < 1e-13 && dev_u < 1e-13);
        for (got, w) in e.iter().zip(&want) {
            assert!((got - w).abs() < 1e-14, "eigenvalue {got} against {w}");
        }
    }
    // the real matrix takes the real path bit for bit
    let a3 = [4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, -1.0];
    let (e, u) = hermitian_eigen(&FockSpace::to_complex(&a3), 3);
    let (er, ur) = symmetric_eigen(&a3, 3);
    assert!(e == er && u.iter().zip(&ur).all(|(x, &y)| x.re == y && x.im == 0.0));
}

fn conjugate_transpose(a: &[Complex], n: usize) -> Vec<Complex> {
    (0..n * n).map(|k| a[(k % n) * n + k / n].conj()).collect()
}

#[test]
fn a_hamiltonian_breaking_a_class_particle_number_is_rejected() {
    // one flavour, H = sigma_x changes the particle number
    let h = [0.0, 1.0, 1.0, 0.0];
    let c = vec![vec![
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
    ]];
    let err = match FockSpace::new(&FockSpace::to_complex(&h), &c, &[0]) {
        Ok(_) => panic!("a Hamiltonian that breaks the particle number must be rejected"),
        Err(e) => e,
    };
    println!("number-non-conserving Hamiltonian rejected: {err}");
    assert!(err.contains("conserve"));
}

#[test]
fn atomic_propagator_matches_triqs_xca() {
    for case in &CASES {
        let inp = load(case);
        let (g0, atom) = atomic_ppgf(&inp.fock, &inp.h_loc, &inp.itops);
        let want: Vec<Complex> = testdata::read_complex(&inp.dir, "G0_nodes.txt")
            .iter()
            .flatten()
            .copied()
            .collect();
        let got = g0.assembled(&inp.fock);
        let scale = max_abs(&want);
        let dev = got
            .iter()
            .zip(&want)
            .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
        let eta_want = testdata::read_real(&inp.dir, "eta0.txt")[0][0];
        println!(
            "{}: e0 = {:.10}, eta0 = {:.12} (TRIQS/xca {:.12}), max |G0 - TRIQS/xca| = {dev:.3e} (scale {scale:.3e})",
            case.1, atom.e0, atom.eta0, eta_want
        );
        assert!(
            dev <= 1e-12 * scale,
            "{}: the atomic propagator deviates by {dev:e}",
            case.1
        );
        assert!(
            (atom.eta0 - eta_want).abs() <= 1e-11,
            "{}: eta0 deviates by {:e}",
            case.1,
            atom.eta0 - eta_want
        );
    }
}
