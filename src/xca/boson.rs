//! Bosonic hybridization lines (a Holstein bath): the free phonon
//! propagator in pole form
//! `D(tau) = sum_l c_l exp(-om_l tau)` on `[0, beta]`, periodic,
//! `D(beta - tau) = D(tau)`, with the kernel tables the evaluator needs
//! (the fermionic kernel tables of [`super::hyb`] without the Fermi
//! function), and the sector-diagonal vertex the lines attach to.

use kadanoffbaym::complex::Complex;

use super::imtime::ImTimeOps;
use super::sectors::{BlockOp, OpBlock};

/// One bosonic line in pole form, with its kernel tables.
#[derive(Clone, Debug, PartialEq)]
pub struct BosonLine {
    /// The poles `om_l` (scaled by `beta`).
    pub poles: Vec<f64>,
    /// The coefficients `c_l`, one per pole.
    pub coefs: Vec<f64>,
    /// `D(tau_t)` on the nodes.
    pub values: Vec<f64>,
    /// `exp(-om_l tau_t)` and `exp(+om_l tau_t)`, one vector over the
    /// nodes per pole.
    k_it_p: Vec<Vec<f64>>,
    k_it_m: Vec<Vec<f64>>,
}

impl BosonLine {
    /// From the physical poles `om_l` and the coefficients `c_l`. Every
    /// pole must lie in the DLR basis of `itops`, `|om_l| <= w_max`.
    pub fn new(itops: &ImTimeOps, poles: &[f64], coefs: &[f64]) -> Result<BosonLine, String> {
        if poles.len() != coefs.len() || poles.is_empty() {
            return Err(format!(
                "the bosonic line needs one coefficient per pole: {} poles, {} coefficients",
                poles.len(),
                coefs.len()
            ));
        }
        let (r, beta, lambda) = (itops.r, itops.beta, itops.lambda);
        let scaled: Vec<f64> = poles.iter().map(|&w| w * beta).collect();
        if let Some(w) = scaled.iter().find(|w| w.abs() > lambda) {
            return Err(format!(
                "the bosonic pole {w:e} (scaled by beta) lies outside the DLR basis of Lambda = {lambda}"
            ));
        }
        let mut values = vec![0.0; r];
        let (mut k_it_p, mut k_it_m) = (
            vec![vec![0.0; r]; poles.len()],
            vec![vec![0.0; r]; poles.len()],
        );
        for (l, &w) in scaled.iter().enumerate() {
            for t in 0..r {
                let tau = itops.tau[t];
                k_it_p[l][t] = (-w * tau / beta).exp();
                k_it_m[l][t] = (w * tau / beta).exp();
                values[t] += coefs[l] * k_it_p[l][t];
            }
        }
        Ok(BosonLine {
            poles: scaled,
            coefs: coefs.to_vec(),
            values,
            k_it_p,
            k_it_m,
        })
    }

    /// `exp(-sign * om_l tau_t)` on the nodes: the bosonic counterpart of
    /// the fermionic `kernel_nodes`.
    pub fn kernel_nodes(&self, sign: i32, l: usize) -> &[f64] {
        if sign > 0 {
            &self.k_it_p[l]
        } else {
            &self.k_it_m[l]
        }
    }

    /// The free Einstein propagator of frequency `omega` scaled by `s`:
    /// `D(tau) = s [-(n_B + 1) exp(-omega tau) - n_B exp(omega tau)]`, the
    /// Matsubara component of `crate::boson::green_from_eps_phonon`
    /// scaled by `s`.
    pub fn einstein(itops: &ImTimeOps, omega: f64, s: f64) -> Result<BosonLine, String> {
        let n_b = 1.0 / ((itops.beta * omega).exp() - 1.0);
        BosonLine::new(itops, &[omega, -omega], &[-s * (n_b + 1.0), -s * n_b])
    }

    /// The single Einstein mode behind samples `vals[i] = D(taus[i])`:
    /// `(omega, a, b)` of the least-squares fit
    /// `D(tau) = a exp(-omega tau) + b exp(omega tau)` with `omega` in
    /// `(0, w_max]` (a scan of the frequency followed by a golden-section
    /// refinement; the fit must be accurate to `1e-9` relative to the
    /// largest sample). The samples of a free phonon propagator are
    /// matched to round-off.
    pub fn fit_einstein(taus: &[f64], vals: &[f64], w_max: f64) -> Result<(f64, f64, f64), String> {
        if taus.len() != vals.len() || taus.len() < 3 {
            return Err("the Einstein fit needs at least three samples".to_string());
        }
        let scale = vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        // the linear least-squares problem in (a, b) at a fixed omega
        let fit = |omega: f64| -> (f64, f64, f64) {
            let (mut s11, mut s12, mut s22, mut r1, mut r2) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for (&t, &v) in taus.iter().zip(vals) {
                let (e1, e2) = ((-omega * t).exp(), (omega * t).exp());
                s11 += e1 * e1;
                s12 += e1 * e2;
                s22 += e2 * e2;
                r1 += e1 * v;
                r2 += e2 * v;
            }
            let det = s11 * s22 - s12 * s12;
            let (a, b) = ((s22 * r1 - s12 * r2) / det, (s11 * r2 - s12 * r1) / det);
            let residual = taus
                .iter()
                .zip(vals)
                .map(|(&t, &v)| (v - a * (-omega * t).exp() - b * (omega * t).exp()).abs())
                .fold(0.0f64, f64::max);
            (a, b, residual)
        };
        let residual = |omega: f64| fit(omega).2;
        // scan: 200 frequencies, geometric on (1e-4 w_max, w_max]
        let n = 200;
        let (lo, hi) = (1e-4 * w_max, w_max);
        let mut best = lo;
        let mut best_res = f64::INFINITY;
        for i in 0..n {
            let w = lo * (hi / lo).powf(i as f64 / (n - 1) as f64);
            let res = residual(w);
            if res < best_res {
                best_res = res;
                best = w;
            }
        }
        // golden-section refinement around the best scanned frequency
        let step = (hi / lo).powf(1.0 / (n - 1) as f64);
        let (mut a, mut b) = (best / step, (best * step).min(hi));
        let phi = 0.5 * (5.0f64.sqrt() - 1.0);
        let (mut c, mut d) = (b - phi * (b - a), a + phi * (b - a));
        let (mut rc, mut rd) = (residual(c), residual(d));
        for _ in 0..200 {
            if rc < rd {
                b = d;
                d = c;
                rd = rc;
                c = b - phi * (b - a);
                rc = residual(c);
            } else {
                a = c;
                c = d;
                rc = rd;
                d = a + phi * (b - a);
                rd = residual(d);
            }
            if (b - a).abs() < 1e-13 * b {
                break;
            }
        }
        let omega = 0.5 * (a + b);
        let (a, b, res) = fit(omega);
        if res > 1e-9 * scale {
            return Err(format!(
                "the bosonic propagator is not a single Einstein mode (fit residual {res:e} against a scale {scale:e})"
            ));
        }
        Ok((omega, a, b))
    }
}

/// One bosonic line in physical units, before the DLR basis is chosen:
/// `D(tau) = sum_l coefs[l] exp(-poles[l] tau)`. Every pole must lie
/// inside the DLR cutoff of the solver it is used with
/// ([`BosonLine::new`]).
#[derive(Clone, Debug, PartialEq)]
pub struct BosonPoleLine {
    /// The physical poles `omega_l`.
    pub poles: Vec<f64>,
    /// The coefficients `c_l`, one per pole.
    pub coefs: Vec<f64>,
}

impl BosonPoleLine {
    /// A line from its physical poles and one coefficient per pole.
    pub fn new(poles: Vec<f64>, coefs: Vec<f64>) -> Result<Self, String> {
        if poles.len() != coefs.len() || poles.is_empty() {
            return Err(format!(
                "the bosonic line needs one coefficient per pole: {} poles, {} coefficients",
                poles.len(),
                coefs.len()
            ));
        }
        if poles.iter().any(|w| !w.is_finite()) || coefs.iter().any(|c| !c.is_finite()) {
            return Err("the bosonic line has a non-finite pole or coefficient".to_string());
        }
        Ok(Self { poles, coefs })
    }
}

/// A bosonic bath: the lines (every line a channel, as the native kernels
/// count them) and the sector-diagonal vertex operator they attach to.
#[derive(Clone, Debug, PartialEq)]
pub struct BosonBath {
    /// The lines.
    pub lines: Vec<BosonLine>,
    /// The vertex.
    pub vertex: BlockOp,
}

impl BosonBath {
    /// From the lines and the vertex; the vertex must be block-diagonal
    /// on the Fock space of the calculation (checked at the first use).
    pub fn new(lines: Vec<BosonLine>, vertex: BlockOp) -> BosonBath {
        BosonBath { lines, vertex }
    }

    /// The number of poles of all the lines.
    pub fn n_poles(&self) -> usize {
        self.lines.iter().map(|l| l.poles.len()).sum()
    }

    /// The line of the pole `l` of the concatenated pole list, and the
    /// pole's index within the line.
    pub fn pole(&self, l: usize) -> (usize, usize) {
        let mut rest = l;
        for (j, line) in self.lines.iter().enumerate() {
            if rest < line.poles.len() {
                return (j, rest);
            }
            rest -= line.poles.len();
        }
        panic!("bosonic pole {l} out of range")
    }

    /// The scaled poles of all the lines.
    pub fn poles(&self) -> Vec<f64> {
        self.lines
            .iter()
            .flat_map(|l| l.poles.iter().copied())
            .collect()
    }
}

/// The block of the vertex acting on the block `src`, for the barred
/// operator of the pole `l` of the line `j`: `c_l M` (the counterpart of
/// the barred fermionic operators, which carry the pole's coefficient);
/// `None` where the coefficient or the vertex vanishes.
pub fn vertex_block(bath: &BosonBath, j: usize, l: usize, src: usize) -> Option<OpBlock> {
    let c = bath.lines[j].coefs[l];
    if c == 0.0 {
        return None;
    }
    let blk = bath.vertex.block(src)?;
    Some(OpBlock {
        dst: blk.dst,
        rows: blk.rows,
        cols: blk.cols,
        data: blk.data.iter().map(|z| Complex::new(c, 0.0) * *z).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn einstein_line_is_periodic_and_fits_back() {
        let itops = ImTimeOps::new(5.0, 50.0, 1e-10);
        let line = BosonLine::einstein(&itops, 1.0, 0.5).unwrap();
        // periodic through the pole form: D(beta - tau) = D(tau)
        for t in [0usize, itops.r / 2, itops.r - 1] {
            let tau = itops.tau[t];
            let d = |x: f64| {
                line.coefs[0] * (-line.poles[0] * x / 5.0).exp()
                    + line.coefs[1] * (-line.poles[1] * x / 5.0).exp()
            };
            assert!((d(tau) - d(5.0 - tau)).abs() < 1e-14);
            assert!((line.values[t] - d(tau)).abs() < 1e-15);
        }
        // the samples of nQIST's free phonon propagator: fitted to round-off
        let taus: Vec<f64> = (0..=250).map(|m| 5.0 * m as f64 / 250.0).collect();
        let n_b = 1.0 / (5.0f64.exp() - 1.0);
        let vals: Vec<f64> = taus
            .iter()
            .map(|&t| -0.5 * 0.09 * ((n_b + 1.0) * (-t).exp() + n_b * t.exp()))
            .collect();
        let (omega, a, b) = BosonLine::fit_einstein(&taus, &vals, 10.0).unwrap();
        eprintln!("fit: omega = {omega:.12}, a = {a:.12}, b = {b:.12}");
        assert!((omega - 1.0).abs() < 1e-9);
        assert!((a + 0.045 * (n_b + 1.0)).abs() < 1e-12);
        assert!((b + 0.045 * n_b).abs() < 1e-13);
        // a two-mode propagator is refused
        let two: Vec<f64> = taus
            .iter()
            .map(|&t| (-t).exp() + 0.3 * (-2.0 * t).exp())
            .collect();
        assert!(BosonLine::fit_einstein(&taus, &two, 10.0).is_err());
    }
}
