// Project : nQIST
// File    : src/xca_dlr/hyb.rs
// Purpose : hybridization function in pole form

//! The hybridization function in the pole form used by the diagram
//! evaluator, `Delta(tau) = sum_l c_l K(tau, om_l)` with `n x n`
//! coefficient matrices `c_l`, and the kernel tables the evaluator needs
//! (TRIQS/xca `hyb.cpp`).
//!
//! The flavours that the coefficients couple form classes: the barred
//! operators of the interior lines contract the coefficients within a
//! class, so the classes also fix the block structure of the Fock space.

use kadanoffbaym::complex::Complex;

use super::grid;
use super::imtime::ImTimeOps;
use super::sectors::{find, union};

/// Relative tolerance below which hybridization coefficients are treated
/// as zero when the flavours are classified (TRIQS/xca
/// `sym_set_coupling_tol`).
pub const COUPLING_TOL: f64 = 1e-12;

/// Labels `0..` of the classes of flavours that the hybridization
/// couples: two flavours are in one class iff a chain of coefficients
/// above `tol` times the largest one connects them.
pub fn flavour_classes(n: usize, coeffs: &[Vec<Complex>], tol: f64) -> Vec<usize> {
    let cmax = coeffs.iter().flatten().map(|z| z.abs()).fold(0.0, f64::max);
    let mut parent: Vec<usize> = (0..n).collect();
    for c in coeffs {
        for a in 0..n {
            for b in 0..a {
                if c[a * n + b].abs() > tol * cmax || c[b * n + a].abs() > tol * cmax {
                    union(&mut parent, a, b);
                }
            }
        }
    }
    let mut labels = vec![0; n];
    let mut roots: Vec<usize> = Vec::new();
    for a in 0..n {
        let root = find(&mut parent, a);
        match roots.iter().position(|&r| r == root) {
            Some(label) => labels[a] = label,
            None => {
                labels[a] = roots.len();
                roots.push(root);
            }
        }
    }
    labels
}

/// The hybridization function in pole form, with the kernel tables of the
/// evaluator.
pub struct Hybridization {
    /// Number of flavours.
    pub n: usize,
    /// Poles scaled by `beta`.
    pub poles: Vec<f64>,
    /// Coefficients `c_l` (`n x n`, row-major `(a, b)`), one per pole.
    pub coeffs: Vec<Vec<Complex>>,
    /// Node values `Delta(tau_t)`, `r x n x n` entries `(t, a, b)`.
    pub values: Vec<Complex>,
    /// Node values `Delta(beta - tau_t)`, `r x n x n` entries `(t, a, b)`.
    pub values_reflect: Vec<Complex>,
    /// `K(0, om_l)` and `K(0, -om_l)`.
    k_0_p: Vec<f64>,
    k_0_m: Vec<f64>,
    /// `K(tau_t, om_l)` and `K(tau_t, -om_l)`: one vector over the nodes
    /// per pole.
    k_it_p: Vec<Vec<f64>>,
    k_it_m: Vec<Vec<f64>>,
}

impl Hybridization {
    /// From the physical poles `om_l` and the coefficient matrices `c_l`
    /// (`n x n`, row-major), one per pole.
    pub fn new(
        itops: &ImTimeOps,
        poles: &[f64],
        coeffs: &[Vec<Complex>],
    ) -> Result<Hybridization, String> {
        let (r, beta) = (itops.r, itops.beta);
        let p = poles.len();
        let size = coeffs.first().map_or(0, |c| c.len());
        let n = size.isqrt();
        if coeffs.len() != p || n * n != size || coeffs.iter().any(|c| c.len() != size) {
            return Err(format!(
                "the hybridization needs one n x n coefficient matrix per pole: {} poles, {} matrices of {} entries",
                p,
                coeffs.len(),
                size
            ));
        }
        let scaled: Vec<f64> = poles.iter().map(|&w| w * beta).collect();
        let mut values = vec![Complex::ZERO; r * n * n];
        let mut values_reflect = vec![Complex::ZERO; r * n * n];
        let (mut k_0_p, mut k_0_m) = (vec![0.0; p], vec![0.0; p]);
        let (mut k_it_p, mut k_it_m) = (vec![vec![0.0; r]; p], vec![vec![0.0; r]; p]);
        for l in 0..p {
            k_0_p[l] = grid::kernel(0.0, scaled[l]);
            k_0_m[l] = grid::kernel(0.0, -scaled[l]);
            for t in 0..r {
                let x = itops.tau[t] / beta;
                k_it_p[l][t] = grid::kernel(x, scaled[l]);
                k_it_m[l][t] = grid::kernel(x, -scaled[l]);
                for ab in 0..n * n {
                    values[t * n * n + ab] += k_it_p[l][t] * coeffs[l][ab];
                }
            }
        }
        // Delta(beta - tau_t) through the DLR representation, the way
        // TRIQS/xca reflects the hybridization
        let mut column = vec![Complex::ZERO; r];
        for ab in 0..n * n {
            for t in 0..r {
                column[t] = values[t * n * n + ab];
            }
            let reflected = itops.reflect(&column);
            for t in 0..r {
                values_reflect[t * n * n + ab] = reflected[t];
            }
        }
        Ok(Hybridization {
            n,
            poles: scaled,
            coeffs: coeffs.to_vec(),
            values,
            values_reflect,
            k_0_p,
            k_0_m,
            k_it_p,
            k_it_m,
        })
    }

    /// `K(0, sign * om_l)` with `sign = +1` or `-1`.
    pub fn kernel_zero(&self, sign: i32, l: usize) -> f64 {
        if sign > 0 {
            self.k_0_p[l]
        } else {
            self.k_0_m[l]
        }
    }

    /// `K(tau_t, sign * om_l)` for every node `t`, with `sign = +1` or
    /// `-1`.
    pub fn kernel_nodes(&self, sign: i32, l: usize) -> &[f64] {
        if sign > 0 {
            &self.k_it_p[l]
        } else {
            &self.k_it_m[l]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xca_dlr::testdata;

    /// Reference cases of `data/triqs_xca`: (group, case, beta, lambda,
    /// eps, number of flavours, expected flavour classes).
    const CASES: [(&str, &str, f64, f64, f64, usize, &[usize]); 2] = [
        ("dimer", "beta16", 16.0, 320.0, 1e-10, 2, &[0, 0]),
        ("eg_disc", "beta16", 16.0, 160.0, 1e-10, 4, &[0, 1, 0, 1]),
    ];

    #[test]
    fn values_on_the_nodes_match_the_reference() {
        for (group, case, beta, lambda, eps, n, want_classes) in CASES {
            let dir = testdata::dir(group, case);
            let (poles, coeffs) = testdata::read_hybridization(&dir, n);
            let classes = flavour_classes(n, &coeffs, COUPLING_TOL);
            let itops = ImTimeOps::new(beta, lambda, eps);
            let hyb = Hybridization::new(&itops, &poles, &coeffs).unwrap();
            let want: Vec<Complex> = testdata::read_complex(&dir, "delta_nodes.txt")
                .iter()
                .flatten()
                .copied()
                .collect();
            let scale = want.iter().map(|z| z.abs()).fold(0.0, f64::max);
            let dev = hyb
                .values
                .iter()
                .zip(&want)
                .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
            println!(
                "{case}: {} poles, flavour classes {classes:?}, max |Delta - reference| = {dev:.3e} (scale {scale:.3e})",
                poles.len()
            );
            assert_eq!(classes, want_classes, "{case}: flavour classes");
            assert!(
                dev <= 1e-12 * scale,
                "{case}: the hybridization deviates by {dev:e}"
            );
        }
    }
}
