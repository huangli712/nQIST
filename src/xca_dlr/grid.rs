// Project : nQIST
// File    : src/xca_dlr/grid.rs
// Purpose : DLR node selection in scaled frequency and imaginary time

//! Node selection for the discrete Lehmann representation (DLR) of the
//! fermionic imaginary-time kernel, in the dimensionless form used by
//! cppdlr: frequencies scaled by `beta`, times in `[0, 1]` or in the
//! relative format `[-1/2, 1/2]`.
//!
//! The algorithm is the one of cppdlr (`flatironinstitute/cppdlr`,
//! Apache-2.0), reimplemented from its description: composite Chebyshev
//! fine grids, a pivoted reorthogonalized Gram-Schmidt process on the
//! fine-grid kernel matrix, and a canonical orientation for node sets
//! that are degenerate under the mirror symmetry of the fine grid; the
//! imaginary-frequency nodes are selected in the same way on the fine
//! Matsubara grid. The node sets of the reference cases in
//! `data/triqs_xca/dlr` and `data/triqs_xca/compress` were
//! generated with cppdlr 1.3.0 through TRIQS/xca.

use kadanoffbaym::complex::Complex;
use std::f64::consts::PI;

/// Order `p` of the composite Chebyshev fine grids (cppdlr's empirical default).
const P: usize = 24;

/// Imaginary-time kernel `K(t, om) = -exp(-t om) / (1 + exp(-om))` for a
/// time `t` in `[0, 1]` and a frequency `om` scaled by `beta`, evaluated
/// without overflow. This is the Green's function sign convention of
/// cppdlr and TRIQS.
pub fn kernel(t: f64, om: f64) -> f64 {
    if om >= 0.0 {
        -((-t * om).exp()) / (1.0 + (-om).exp())
    } else {
        -((1.0 - t) * om).exp() / (1.0 + om.exp())
    }
}

/// The kernel in the relative time format: a negative `t` (in `[-1/2, 0)`)
/// is mirrored, `K(t, om) = K(-t, -om)`.
fn kernel_rel(t: f64, om: f64) -> f64 {
    if t >= 0.0 {
        kernel(t, om)
    } else {
        kernel(-t, -om)
    }
}

/// Numbers of panels and points of the fine grids (cppdlr `fineparams`).
struct FineParams {
    /// Frequency panels on `(0, lambda)`, doubling in width.
    npom: usize,
    /// Time panels on `(0, 1/2)`, doubling in width.
    npt: usize,
    /// Fine frequency points, `2 p npom`.
    nom: usize,
    /// Fine time points, `2 p npt`.
    nt: usize,
}

/// cppdlr's empirical fine-grid parameters for the cutoff `lambda`.
fn fine_params(lambda: f64) -> FineParams {
    assert!(lambda > 0.0, "the DLR cutoff lambda must be positive");
    let panels = (lambda.ln() / std::f64::consts::LN_2).ceil();
    let npom = panels.max(1.0) as usize;
    let npt = (panels - 2.0).max(1.0) as usize;
    FineParams {
        npom,
        npt,
        nom: 2 * P * npom,
        nt: 2 * P * npt,
    }
}

/// Chebyshev nodes of the first kind, mapped from `(-1, 1)` to `(0, 1)` and ascending.
fn chebyshev_01(n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let c = (2 * i + 1) as f64 * PI / (2 * n) as f64;
        x[n - i - 1] = c.cos();
    }
    x.iter().map(|&v| (v + 1.0) / 2.0).collect()
}

/// Legendre polynomial `P_n(x)` and its derivative, by the three-term recurrence.
fn legendre(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        return (x, 1.0);
    }
    // (p_prev2, p_prev1) = (P_{i-1}, P_i) starting from (P_0, P_1); the
    // recurrence evaluates P_{i+1} with the same operations as cppdlr.
    let (mut p_prev2, mut p_prev1) = (1.0, x);
    for i in 1..n {
        let p = ((2 * i + 1) as f64 * x * p_prev1 - i as f64 * p_prev2) / (i + 1) as f64;
        p_prev2 = p_prev1;
        p_prev1 = p;
    }
    (p_prev1, n as f64 * (x * p_prev1 - p_prev2) / (x * x - 1.0))
}

/// Gauss-Legendre nodes and weights on `[-1, 1]` (Newton iteration from
/// the Chebyshev initial guess, as in cppdlr).
pub(crate) fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n / 2 {
        let mut xi = ((2 * i + 1) as f64 * PI / (2 * n) as f64).cos();
        let mut small_steps = 0;
        for _ in 0..200 {
            let (p, dp) = legendre(n, xi);
            let dx = -p / dp;
            xi += dx;
            if dx.abs() < 1e-14 {
                small_steps += 1;
            }
            if small_steps == 3 {
                break;
            }
        }
        assert_eq!(
            small_steps, 3,
            "the Gauss-Legendre Newton iteration did not converge"
        );
        x[i] = -xi;
        x[n - i - 1] = xi;
    }
    for i in 0..n / 2 + 1 {
        let (_, dp) = legendre(n, x[i]);
        let (p, _) = legendre(n + 1, x[i]);
        w[i] = -2.0 / ((n as f64 + 1.0) * dp * p);
        w[n - i - 1] = w[i];
    }
    (x, w)
}

/// Fine frequency grid on `(-lambda, lambda)`: Chebyshev points on panels
/// doubling in width towards the origin, mirrored to the negative axis.
fn rf_fine(lambda: f64, npom: usize) -> Vec<f64> {
    let xc = chebyshev_01(P);
    let mut om = vec![0.0; 2 * P * npom];
    let mut a = 0.0;
    for i in 0..npom {
        let b = lambda / 2.0f64.powi((npom - i - 1) as i32);
        for k in 0..P {
            om[(npom + i) * P + k] = a + (b - a) * xc[k];
        }
        a = b;
    }
    for j in 0..P * npom {
        om[j] = -om[2 * P * npom - 1 - j];
    }
    om
}

/// Fine imaginary-time grid on `(0, 1/2)` in the relative format:
/// Gauss-Legendre points on panels doubling in width towards the origin,
/// mirrored to `(-1/2, 0)`, with the square roots of the quadrature
/// weights so that Euclidean dot products of the weighted kernel rows
/// approximate the `L^2` inner product over time.
fn it_fine(npt: usize) -> (Vec<f64>, Vec<f64>) {
    let (xg, wg) = gauss_legendre(P);
    let (mut t, mut w) = (vec![0.0; 2 * P * npt], vec![0.0; 2 * P * npt]);
    let mut a = 0.0;
    for i in 0..npt {
        let b = 1.0 / 2.0f64.powi((npt - i) as i32);
        for k in 0..P {
            t[i * P + k] = a + (b - a) * (xg[k] + 1.0) / 2.0;
            w[i * P + k] = (((b - a) / 2.0) * wg[k]).sqrt();
        }
        a = b;
    }
    for j in 0..P * npt {
        t[P * npt + j] = -t[P * npt - 1 - j];
        w[P * npt + j] = w[P * npt - 1 - j];
    }
    (t, w)
}

/// Row `i` of the `m x n` row-major matrix `a`.
fn row<T>(a: &[T], n: usize, i: usize) -> &[T] {
    &a[i * n..(i + 1) * n]
}

/// Scalars that the pivoted Gram-Schmidt process works on.
trait Scalar: Copy {
    /// `sum_i conj(x_i) y_i`.
    fn dotc(x: &[Self], y: &[Self]) -> Self;
    /// `sum_i |x_i|^2`.
    fn normsq(x: &[Self]) -> f64;
    /// `x_i -= y_i a`.
    fn subtract_scaled(x: &mut [Self], a: Self, y: &[Self]);
    /// `x_i /= s`.
    fn scale(x: &mut [Self], s: f64);
}

impl Scalar for f64 {
    fn dotc(x: &[f64], y: &[f64]) -> f64 {
        x.iter().zip(y).fold(0.0, |s, (&a, &b)| s + a * b)
    }
    fn normsq(x: &[f64]) -> f64 {
        Self::dotc(x, x)
    }
    fn subtract_scaled(x: &mut [f64], a: f64, y: &[f64]) {
        for (xi, &yi) in x.iter_mut().zip(y) {
            *xi -= yi * a;
        }
    }
    fn scale(x: &mut [f64], s: f64) {
        for xi in x {
            *xi /= s;
        }
    }
}

impl Scalar for Complex {
    fn dotc(x: &[Complex], y: &[Complex]) -> Complex {
        x.iter()
            .zip(y)
            .fold(Complex::ZERO, |s, (&a, &b)| s + a.conj() * b)
    }
    fn normsq(x: &[Complex]) -> f64 {
        x.iter().fold(0.0, |s, &a| s + a.abs_sqr())
    }
    fn subtract_scaled(x: &mut [Complex], a: Complex, y: &[Complex]) {
        for (xi, &yi) in x.iter_mut().zip(y) {
            *xi -= yi * a;
        }
    }
    fn scale(x: &mut [Complex], s: f64) {
        for xi in x {
            *xi = *xi / s;
        }
    }
}

/// Rank-revealing pivoted reorthogonalized Gram-Schmidt on the rows of
/// the `m x n` row-major matrix `a` (Rokhlin's `qrdgrm`, as in cppdlr),
/// real or complex.
/// Returns the squared residual norm of each selected row at the moment
/// of its selection and the selected rows in the order of selection; a
/// row whose squared residual norm has fallen to `eps^2` or below is
/// never selected.
fn pivrgs<T: Scalar>(a: &[T], m: usize, n: usize, eps: f64) -> (Vec<f64>, Vec<usize>) {
    let mut aa = a.to_vec();
    let mut norms: Vec<f64> = (0..m).map(|i| T::normsq(row(&aa, n, i))).collect();
    let mut piv: Vec<usize> = (0..m).collect();
    let (maxrnk, epssq) = (m.min(n), eps * eps);
    for j in 0..maxrnk {
        // The next pivot is the row of largest residual norm.
        let (mut jpiv, mut nrm) = (j, norms[j]);
        for k in j + 1..m {
            if norms[k] > nrm {
                jpiv = k;
                nrm = norms[k];
            }
        }
        if jpiv != j {
            for c in 0..n {
                aa.swap(j * n + c, jpiv * n + c);
            }
            norms.swap(j, jpiv);
            piv.swap(j, jpiv);
        }
        // Orthogonalize the pivot row against the previously selected rows.
        for k in 0..j {
            let d = T::dotc(row(&aa, n, k), row(&aa, n, j));
            let (previous, current) = aa.split_at_mut(j * n);
            T::subtract_scaled(&mut current[..n], d, &previous[k * n..(k + 1) * n]);
        }
        nrm = T::normsq(row(&aa, n, j));
        if nrm <= epssq {
            norms.truncate(j);
            piv.truncate(j);
            return (norms, piv);
        }
        norms[j] = nrm;
        T::scale(&mut aa[j * n..(j + 1) * n], nrm.sqrt());
        // Orthogonalize the remaining rows against the new pivot row.
        for k in j + 1..m {
            if norms[k] <= epssq {
                continue;
            }
            let d = T::dotc(row(&aa, n, j), row(&aa, n, k));
            let (previous, current) = aa.split_at_mut(k * n);
            T::subtract_scaled(&mut current[..n], d, &previous[j * n..(j + 1) * n]);
            norms[k] = T::normsq(row(&aa, n, k));
        }
    }
    norms.truncate(maxrnk);
    piv.truncate(maxrnk);
    (norms, piv)
}

/// Whether a selected index set (ascending) is to be replaced by its
/// mirror image `p -> mirror_max - p`: the selection is degenerate under
/// the mirror symmetry of the fine grid, and the lexicographically
/// smaller orientation is kept.
fn flip_to_mirror(piv: &[usize], mirror_max: usize) -> bool {
    let r = piv.len();
    for i in 0..r {
        let (a, b) = (piv[i], mirror_max - piv[r - 1 - i]);
        if a != b {
            return b < a;
        }
    }
    false
}

/// DLR frequencies (scaled by `beta`, ascending) for the cutoff `lambda`
/// and the accuracy `eps`.
pub fn dlr_rf(lambda: f64, eps: f64) -> Vec<f64> {
    select_rf(lambda, eps).0
}

/// The frequency selection of [`dlr_rf`] with the squared residual norm
/// of each selected fine-grid row (in the order of selection).
fn select_rf(lambda: f64, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let fine = fine_params(lambda);
    let om = rf_fine(lambda, fine.npom);
    let (t, w) = it_fine(fine.npt);
    // Transposed fine-grid kernel matrix, one row per fine frequency, the
    // time components weighted by the square root quadrature weights.
    let mut kt = vec![0.0; fine.nom * fine.nt];
    for i in 0..fine.nt {
        for j in 0..fine.nom {
            kt[j * fine.nt + i] = w[i] * kernel_rel(t[i], om[j]);
        }
    }
    let (norms, mut piv) = pivrgs(&kt, fine.nom, fine.nt, eps);
    piv.sort_unstable();
    let mut omega: Vec<f64> = piv.iter().map(|&p| om[p]).collect();
    if flip_to_mirror(&piv, fine.nom - 1) {
        for v in &mut omega {
            *v = -*v;
        }
        omega.reverse();
    }
    (omega, norms)
}

/// DLR imaginary-time nodes in the relative format `[-1/2, 1/2]` for the
/// DLR frequencies `rf` (scaled by `beta`), in cppdlr's order (the
/// positive times ascending, then the negative times ascending), together
/// with the coefficient-to-values matrix `cf2it[i][k] = K(t_i, rf_k)`,
/// row-major and of size `r x r`.
pub fn dlr_it(lambda: f64, rf: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let fine = fine_params(lambda);
    let (t, _) = it_fine(fine.npt);
    let (r, nt) = (rf.len(), fine.nt);
    let mut kmat = vec![0.0; nt * r];
    for i in 0..nt {
        for j in 0..r {
            kmat[i * r + j] = kernel_rel(t[i], rf[j]);
        }
    }
    // A tolerance far below machine precision selects exactly r independent time rows.
    let (_, mut piv) = pivrgs(&kmat, nt, r, 1e-100);
    assert_eq!(
        piv.len(),
        r,
        "the fine time grid must provide r independent rows"
    );
    piv.sort_unstable();
    let it: Vec<f64> = piv.iter().map(|&p| t[p]).collect();
    let mut cf2it = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            cf2it[i * r + j] = kernel_rel(it[i], rf[j]);
        }
    }
    (it, cf2it)
}

/// DLR imaginary-frequency nodes for the DLR frequencies `rf` (scaled by
/// `beta`): the odd Matsubara indices `n` of `i (2n+1) pi / beta`, in
/// cppdlr's order (ascending). The rows `n = -nmax .. nmax-1` of the fine
/// grid kernel `1 / ((2n+1) pi i - rf_k)`, `nmax = max(ceil(lambda), 20)`,
/// go through the same pivoted Gram-Schmidt process as the time nodes.
pub fn dlr_if(lambda: f64, rf: &[f64]) -> Vec<i64> {
    let (nmax, r) = (lambda.ceil().max(20.0) as usize, rf.len());
    let rows = 2 * nmax;
    let mut kmat = vec![Complex::ZERO; rows * r];
    for n in -(nmax as i64)..nmax as i64 {
        for (j, &om) in rf.iter().enumerate() {
            kmat[(nmax as i64 + n) as usize * r + j] =
                Complex::ONE / (Complex::I * ((2 * n + 1) as f64 * PI) - om);
        }
    }
    // A tolerance far below machine precision selects exactly r independent rows.
    let (_, mut piv) = pivrgs(&kmat, rows, r, 1e-100);
    assert_eq!(
        piv.len(),
        r,
        "the fine frequency grid must provide r independent rows"
    );
    piv.sort_unstable();
    if flip_to_mirror(&piv, rows - 1) {
        for p in &mut piv {
            *p = rows - 1 - *p;
        }
        piv.sort_unstable();
    }
    piv.iter().map(|&p| p as i64 - nmax as i64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xca_dlr::testdata;
    use std::path::Path;

    /// Reference cases of `data/triqs_xca/dlr`: (case, lambda, eps).
    const CASES: [(&str, f64, f64); 4] = [
        ("beta2_lamb40_eps1e-10", 40.0, 1e-10),
        ("beta16_lamb320_eps1e-10", 320.0, 1e-10),
        ("beta8_lamb80_eps1e-06", 80.0, 1e-6),
        ("beta10_lamb60_eps1e-10", 60.0, 1e-10),
    ];

    fn max_abs(v: &[f64]) -> f64 {
        v.iter().fold(0.0, |m: f64, x| m.max(x.abs()))
    }

    /// Largest absolute deviation of `got` from `want`, and the scale of `want`.
    fn deviation(got: &[f64], want: &[f64]) -> (f64, f64) {
        assert_eq!(got.len(), want.len(), "rank");
        let dev = got
            .iter()
            .zip(want)
            .fold(0.0, |m: f64, (&a, &b)| m.max((a - b).abs()));
        (dev, max_abs(want))
    }

    fn column(dir: &Path, name: &str) -> Vec<f64> {
        testdata::read_real(dir, name)
            .iter()
            .map(|row| row[0])
            .collect()
    }

    #[test]
    fn pivrgs_finds_the_rank_of_a_low_rank_matrix() {
        // deterministic pseudo-random rank-5 matrix, 40 x 30
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let (m, n, rank) = (40usize, 30usize, 5usize);
        let mut u = vec![0.0; m * rank];
        let mut v = vec![0.0; rank * n];
        for x in u.iter_mut().chain(v.iter_mut()) {
            *x = rnd();
        }
        let mut a = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for k in 0..rank {
                    s += u[i * rank + k] * v[k * n + j];
                }
                a[i * n + j] = s;
            }
        }
        let (norms, piv) = pivrgs(&a, m, n, 1e-10);
        println!(
            "pivrgs on a {m} x {n} matrix of rank {rank}: {} pivots, residual norms^2 {:?}",
            piv.len(),
            norms
        );
        assert_eq!(piv.len(), rank, "pivrgs must select exactly the rank");
    }

    #[test]
    fn gauss_legendre_nodes_and_weights() {
        let (x, w) = gauss_legendre(P);
        for i in 0..P {
            assert!(
                (x[i] + x[P - 1 - i]).abs() < 1e-14,
                "the nodes must be symmetric"
            );
            assert!(
                (w[i] - w[P - 1 - i]).abs() < 1e-14,
                "the weights must be symmetric"
            );
        }
        // Gauss-Legendre quadrature is exact for polynomials up to degree 2P - 1
        for degree in [0usize, 1, 20, 2 * P - 1] {
            let exact = if degree % 2 == 1 {
                0.0
            } else {
                2.0 / (degree as f64 + 1.0)
            };
            let got: f64 = x
                .iter()
                .zip(&w)
                .map(|(&xi, &wi)| wi * xi.powi(degree as i32))
                .sum();
            assert!(
                (got - exact).abs() < 1e-13,
                "degree {degree}: {got} instead of {exact}"
            );
        }
        println!(
            "gauss_legendre({P}): sum of weights - 2 = {:.3e}",
            w.iter().sum::<f64>() - 2.0
        );
    }

    #[test]
    fn dlr_frequencies_match_cppdlr() {
        for (case, lambda, eps) in CASES {
            let want = column(&testdata::dir("dlr", case), "rfnodes.txt");
            let (got, norms) = select_rf(lambda, eps);
            let (dev, scale) = deviation(&got, &want);
            println!(
                "{case}: r = {}, max |dlr_rf - cppdlr| = {dev:.3e} (scale {scale:.3e}), \
                 smallest selected residual norm^2 = {:.3e} (eps^2 = {:.3e})",
                want.len(),
                norms.last().copied().unwrap_or(0.0),
                eps * eps
            );
            assert!(
                dev <= 1e-13 * scale,
                "{case}: the frequencies differ from cppdlr by {dev:e}"
            );
        }
    }

    #[test]
    fn dlr_times_match_cppdlr() {
        for (case, lambda, _) in CASES {
            let dir = testdata::dir("dlr", case);
            let rf = column(&dir, "rfnodes.txt");
            let want = column(&dir, "itnodes_raw.txt");
            let want_cf = testdata::read_real(&dir, "cf2it.txt");
            let (t, cf2it) = dlr_it(lambda, &rf);
            let (dev, scale) = deviation(&t, &want);
            let dev_cf = (0..rf.len())
                .flat_map(|i| (0..rf.len()).map(move |j| (i, j)))
                .fold(0.0, |m: f64, (i, j)| {
                    m.max((cf2it[i * rf.len() + j] - want_cf[i][j]).abs())
                });
            println!(
                "{case}: max |dlr_it - cppdlr| = {dev:.3e} (scale {scale:.3e}), max |cf2it - cppdlr| = {dev_cf:.3e}"
            );
            assert!(
                dev <= 1e-13 * scale,
                "{case}: the time nodes differ from cppdlr by {dev:e}"
            );
            assert!(
                dev_cf <= 1e-15,
                "{case}: the node matrix differs from cppdlr by {dev_cf:e}"
            );
        }
    }

    #[test]
    fn dlr_if_frequencies_match_cppdlr() {
        // (group, case, beta, lambda, eps, file holding the nodes i (2n+1) pi / beta)
        let cases = [
            ("dmft_single", "beta10", 10.0, 200.0, 1e-10, "nu.txt"),
            ("dmft_two", "beta5", 5.0, 100.0, 1e-10, "nu.txt"),
            ("compress", "dimer16", 16.0, 320.0, 1e-10, "Z.txt"),
            ("compress", "two_conv_m3", 5.0, 100.0, 1e-10, "Z.txt"),
            ("compress", "single_conv_m2", 10.0, 200.0, 1e-10, "Z.txt"),
        ];
        for (group, case, beta, lambda, eps, file) in cases {
            let dir = testdata::dir(group, case);
            let want: Vec<i64> = testdata::read_complex(&dir, file)
                .iter()
                .map(|row| {
                    let c = row[0];
                    assert_eq!(c.re, 0.0, "the nodes are purely imaginary");
                    ((c.im * beta / PI - 1.0) / 2.0).round() as i64
                })
                .collect();
            let got = dlr_if(lambda, &dlr_rf(lambda, eps));
            assert_eq!(got.len(), want.len(), "{group}/{case}");
            let mismatches = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!(
                "{group}/{case}: r = {}, mismatching DLR imaginary-frequency indices: {mismatches}",
                got.len()
            );
            assert_eq!(got, want, "{group}/{case}");
        }
    }
}
