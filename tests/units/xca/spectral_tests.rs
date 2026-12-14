// Project : nQIST
// File    : tests/units/xca/spectral_tests.rs
// Purpose : the `tests` module of `src/xca/spectral.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;

/// Deterministic pseudo-random number in `[-0.5, 0.5)`.
fn rnd(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

#[test]
fn jacobi_svd_factors_a_matrix_and_solves_least_squares() {
    let (m, n) = (40usize, 7usize);
    let mut seed = 20261201u64;
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            (0..m)
                .map(|_| rnd(&mut seed) * 3.0f64.powi(-(j as i32)))
                .collect()
        })
        .collect();
    // the last column is an exact combination of three others
    for i in 0..m {
        cols[6][i] = cols[0][i] - 2.0 * cols[1][i] + 0.5 * cols[3][i];
    }
    let svd = JacobiSvd::new(cols.clone()).unwrap();
    let (mut worst_factorization, mut worst_orthogonality) = (0.0f64, 0.0f64);
    for i in 0..n {
        assert!(i == 0 || svd.sigma[i] <= svd.sigma[i - 1]);
        for j in 0..n {
            let uu: f64 = (0..m).map(|l| svd.u[i][l] * svd.u[j][l]).sum();
            let vv: f64 = (0..n).map(|l| svd.v[i][l] * svd.v[j][l]).sum();
            let delta = if i == j { 1.0 } else { 0.0 };
            worst_orthogonality = worst_orthogonality
                .max((uu - delta).abs())
                .max((vv - delta).abs());
        }
        for l in 0..m {
            for k in 0..n {
                let a: f64 = (0..n)
                    .map(|q| svd.u[q][l] * svd.sigma[q] * svd.v[q][k])
                    .sum();
                worst_factorization = worst_factorization.max((a - cols[k][l]).abs());
            }
        }
    }
    println!(
        "40 x 7 Jacobi SVD: max |U S V^T - A| = {worst_factorization:.3e}, max orthogonality defect = {worst_orthogonality:.3e}"
    );
    assert!(worst_factorization < 1e-14 && worst_orthogonality < 1e-14);
    // the smallest right singular vector is the dependency between the columns
    let v = svd.smallest_right_vector();
    let want = [1.0, -2.0, 0.0, 0.5, 0.0, 0.0, -1.0];
    let norm = want.iter().map(|x| x * x).sum::<f64>().sqrt();
    let sign = if v[0] * want[0] >= 0.0 { 1.0 } else { -1.0 };
    let dev = v
        .iter()
        .zip(want)
        .map(|(&a, w)| (a * sign - w / norm).abs())
        .fold(0.0f64, f64::max);
    println!(
        "smallest singular value {}, the dependency of the columns is recovered to {dev:.3e}",
        svd.sigma[6]
    );
    assert!(dev < 1e-12);
    // least squares on the six independent columns recovers an exact solution
    let independent: Vec<Vec<f64>> = cols[..6].to_vec();
    let x: Vec<Complex> = (0..12)
        .map(|_| Complex::new(2.0 * rnd(&mut seed), 2.0 * rnd(&mut seed)))
        .collect();
    let mut b = vec![Complex::ZERO; m * 2];
    for l in 0..m {
        for j in 0..2 {
            for k in 0..6 {
                b[l * 2 + j] += x[k * 2 + j] * independent[k][l];
            }
        }
    }
    let solved = JacobiSvd::new(independent.clone())
        .unwrap()
        .solve(&b, 2, 1e-14);
    let dev = solved
        .iter()
        .zip(&x)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!("least-squares solution of a full-rank system recovered to {dev:.3e}");
    assert!(dev < 1e-11);
    // a zero column is dropped instead of spoiling the solution
    let mut with_zero = independent;
    with_zero.push(vec![0.0; m]);
    let solved = JacobiSvd::new(with_zero).unwrap().solve(&b, 2, 1e-14);
    assert_eq!(solved[12].abs_sqr() + solved[13].abs_sqr(), 0.0);
    assert!(
        solved[..12]
            .iter()
            .zip(&x)
            .all(|(&a, &b)| (a - b).abs() < 1e-11)
    );
    assert!(JacobiSvd::new(vec![]).is_err());
    assert!(JacobiSvd::new(vec![vec![1.0], vec![1.0, 2.0]]).is_err());
}

#[test]
fn eigenvalues_of_complex_matrices() {
    // the companion matrix of (z - 1)(z - 2)...(z - 8) has the eigenvalues 1 .. 8
    let n = 8usize;
    let mut poly = vec![1.0f64];
    for k in 1..=n {
        let mut next = vec![0.0; poly.len() + 1];
        for (i, &c) in poly.iter().enumerate() {
            next[i] += c;
            next[i + 1] -= k as f64 * c;
        }
        poly = next;
    }
    let mut a = vec![Complex::ZERO; n * n];
    for i in 1..n {
        a[i * n + i - 1] = Complex::ONE;
    }
    for i in 0..n {
        a[i * n + n - 1] = Complex::new(-poly[n - i], 0.0);
    }
    let mut eig = eigenvalues(&a, n).unwrap();
    eig.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
    let dev = eig
        .iter()
        .enumerate()
        .map(|(i, &e)| (e.re - (i + 1) as f64).hypot(e.im))
        .fold(0.0f64, f64::max);
    println!("companion matrix of degree {n}: the eigenvalues 1 .. 8 are recovered to {dev:.3e}");
    assert!(dev < 1e-9);
    // a badly scaled matrix: the block [[1e-8, 1], [0, 2e-8]] and the
    // symmetric block [[1e8, 1e8], [1e8, -1e8]] (eigenvalues +-sqrt(2) 1e8)
    // under a similarity of condition number 1e12 (possible only with balancing)
    let roots = 2.0f64.sqrt() * 1e8;
    let targets = [1e-8, 2e-8, roots, -roots];
    let entries = [
        (0, 1e-8),
        (1, 1.0),
        (5, 2e-8),
        (10, 1e8),
        (11, 1e8),
        (14, 1e8),
        (15, -1e8),
    ];
    let scale = [1e6, 1e-6, 1e5, 1e-5];
    let mut a = vec![Complex::ZERO; 16];
    for &(index, value) in &entries {
        let (i, j) = (index / 4, index % 4);
        a[index] = Complex::new(value * scale[j] / scale[i], 0.0);
    }
    let eig = eigenvalues(&a, 4).unwrap();
    for &t in &targets {
        let dev = eig
            .iter()
            .map(|e| (*e - t).abs())
            .fold(f64::INFINITY, f64::min);
        println!("badly scaled 4 x 4 matrix: the eigenvalue {t:.0e} is recovered to {dev:.3e}");
        assert!(dev < 1e-6 * t.abs());
    }
    assert!(eigenvalues(&a, 3).is_err());
}

#[test]
fn arrowhead_roots_vanish_the_denominator() {
    let mut seed = 20261202u64;
    for m in 1..=6 {
        // m conjugate pairs of support points with random weights
        let (mut z, mut w) = (Vec::new(), Vec::new());
        for j in 0..m {
            let zj = Complex::new(0.3 * rnd(&mut seed), 3.0 * (j as f64 + 0.4));
            let wj = Complex::new(rnd(&mut seed), rnd(&mut seed));
            z.push(zj);
            z.push(zj.conj());
            w.push(wj);
            w.push(wj.conj());
        }
        let roots = arrowhead_roots(&z, &w).unwrap();
        assert_eq!(roots.len(), 2 * m - 1);
        let mut worst = 0.0f64;
        for &r in &roots {
            let (d, scale) = w
                .iter()
                .zip(&z)
                .fold((Complex::ZERO, 0.0f64), |(acc, s), (&wi, &zi)| {
                    (acc + wi / (r - zi), s + wi.abs() / (r - zi).abs())
                });
            worst = worst.max(d.abs() / scale.max(1e-300));
        }
        println!(
            "arrowhead with {m} conjugate pairs: max |d(root)| relative to its terms = {worst:.3e}"
        );
        assert!(worst < 1e-9);
        assert!(
            roots
                .windows(2)
                .all(|p| p[0].re < p[1].re || (p[0].re == p[1].re && p[0].im <= p[1].im))
        );
        let basis = null_basis(&w);
        assert_eq!(basis.len(), 2 * m - 1);
        for (i, v) in basis.iter().enumerate() {
            let constraint = v
                .iter()
                .zip(&w)
                .fold(Complex::ZERO, |acc, (&vi, &wi)| acc + wi * vi);
            let norm = v.iter().map(|c| c.abs_sqr()).sum::<f64>();
            assert!(constraint.abs() < 1e-14 && (norm - 1.0).abs() < 1e-14);
            for (j, u) in basis.iter().enumerate() {
                let ip = v
                    .iter()
                    .zip(u)
                    .map(|(&a, &b)| a.conj() * b)
                    .sum::<Complex>();
                assert!(ip.abs() < 1e-14 || i == j);
            }
        }
    }
    assert!(arrowhead_roots(&[], &[]).is_err());
    let (z, w) = (
        vec![Complex::ONE, Complex::I],
        vec![Complex::ONE, -Complex::ONE],
    );
    assert!(arrowhead_roots(&z, &w).is_err());
}
