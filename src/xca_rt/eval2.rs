// Project : nQIST (real-time XCA)
// File    : src/xca_rt/eval2.rs
// Purpose : order-2 real-time XCA evaluator (= OCA): the ten
//           component families of the reference OCA kernel (ret,
//           vt1, les1, vt2, les2, vt3, les3..les6) with every
//           hybridization read taken from the two-time separable
//           line of the channel (`twotime::TwoTimeLine`), valid for
//           any bath. The quadrature is the one of `quad.rs`; the
//           kernel is written here independently and anchored
//           against `oca::add_sigma_tstp_oca` by the tests.
//
//           Scalar (1 x 1) blocks; multi-band sectors take the
//           matrix path (`eval2m`).

use super::quad::{conv2b_scalar, gregory_scalar, lowside_scalar};
use super::skeleton::Sigma2;
use super::twotime::TwoTimeLine;
use super::{gtr, les_pp, tv_c, tv_pp, vt_pp};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::PseudoGreen;
use kadanoffbaym::weights::Integrator;

/// Point reads of one hybridization line in the shape the order-2
/// families use (window `0..=nsamp`); provided by the two-time
/// separable line (`twotime::TwoTimeLine`).
pub(crate) trait LineRead {
    /// Greater `sgtr(a, b)`.
    fn gtr(&self, a: i64, b: i64, nsamp: usize) -> Complex;
    /// Conjugated mixed `svt(m, t)`.
    fn vt(&self, m: i64, t: i64, nsamp: usize) -> Complex;
    /// Lesser `sles(j, t)`.
    fn les(&self, j: i64, t: i64, nsamp: usize) -> Complex;
    /// Number of separable terms of the conjugated mixed component.
    fn vt_nterms(&self) -> usize;
    /// Matsubara profile `m = 0..=mmax` of term `q`.
    fn vt_profile(&self, q: usize, mmax: usize, nsamp: usize) -> Vec<Complex>;
    /// Time factor of term `q` at `t`, i.e.
    /// `svt(m, t) = sum_q vt_factor(q, t) vt_profile(q, m)`.
    fn vt_factor(&self, q: usize, t: i64) -> Complex;
}

/// Order-2 self-energy through two-time separable lines built per
/// call (`twotime::TwoTimeLine::new_svd` on the window of the
/// step), valid for any bath. Test convenience: the solver builds
/// one line per channel and calls
/// [`add_sigma_tstp_xca2_twotime_line`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_sigma_tstp_xca2_twotime(
    n: i64,
    d: &Sigma2,
    pp_g: &[PseudoGreen],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
    tol_rel: f64,
    max_rank: usize,
    pp_sigma: &mut [PseudoGreen],
) {
    let n1 = n.max(kt) as usize;
    let ls1 = TwoTimeLine::new_svd(d.lam1, n1, tol_rel, max_rank);
    let ls2 = TwoTimeLine::new_svd(d.lam2, n1, tol_rel, max_rank);
    add_sigma_tstp_xca2_twotime_line(n, d, pp_g, beta, h, kt, integ, &ls1, &ls2, pp_sigma);
}

/// [`add_sigma_tstp_xca2_twotime`] over two lines built once per
/// channel (the solver shares one line between the diagrams of a
/// delta).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_sigma_tstp_xca2_twotime_line<'a>(
    n: i64,
    d: &Sigma2,
    pp_g: &[PseudoGreen],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
    ls1: &TwoTimeLine<'a>,
    ls2: &TwoTimeLine<'a>,
    pp_sigma: &mut [PseudoGreen],
) {
    if pp_g[d.sa].size1 * pp_g[d.sb].size1 * pp_g[d.sc].size1 > 1 {
        super::eval2m::add_sigma_tstp_xca2m_lines(
            n, d, pp_g, beta, h, kt, integ, ls1, ls2, pp_sigma, !0u32,
        );
    } else {
        add_sigma_tstp_xca2_lines(n, d, pp_g, beta, h, kt, integ, ls1, ls2, pp_sigma, !0u32);
    }
}

/// Family bitmask bits (stage oracle surface).
pub(crate) const FAM_RET1: u32 = 1 << 0;
pub(crate) const FAM_VT1: u32 = 1 << 1;
pub(crate) const FAM_LES1: u32 = 1 << 2;
pub(crate) const FAM_VT2: u32 = 1 << 3;
pub(crate) const FAM_LES2: u32 = 1 << 4;
pub(crate) const FAM_VT3: u32 = 1 << 5;
pub(crate) const FAM_LES3: u32 = 1 << 6;
pub(crate) const FAM_LES4: u32 = 1 << 7;
pub(crate) const FAM_LES5: u32 = 1 << 8;
pub(crate) const FAM_LES6: u32 = 1 << 9;

/// The order-2 ten-family kernel over any pair of lines providing
/// [`LineRead`] (also the test surface: the raw-data line of the
/// reference calibration reads it directly).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_sigma_tstp_xca2_lines<L: LineRead>(
    n: i64,
    d: &Sigma2,
    pp_g: &[PseudoGreen],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
    ls1: &L,
    ls2: &L,
    pp_sigma: &mut [PseudoGreen],
    fam: u32,
) {
    debug_assert_eq!(pp_sigma[d.out].size1 * pp_sigma[d.out].size2, 1);
    let mmax = pp_sigma[d.out].ntau as i64;
    let dtau = beta / mmax as f64;
    let n1 = n.max(kt);
    let n11 = (n1 + 1) as usize;
    let ga = &pp_g[d.sa];
    let gb = &pp_g[d.sb];
    let gc = &pp_g[d.sc];
    let (op1, op2, op3, op4) = (
        d.op1.get(0, 0),
        d.op2.get(0, 0),
        d.op3.get(0, 0),
        d.op4.get(0, 0),
    );
    let pref = d.prefactor;
    let sig = d.sig;
    let hh = Complex::new(h * h, 0.0);
    let out = &mut pp_sigma[d.out];

    let mut f_ac = vec![Complex::ZERO; n11];
    let mut data_ac = vec![Complex::ZERO; n11 * n11];
    let mut data_bc = vec![Complex::ZERO; n11 * n11];
    let nm = (mmax + 1) as usize;
    let mut data2 = vec![Complex::ZERO; n11 * nm];

    if fam & 1 != 0 {
        // -- ret (1): Delta1^>(n, i2) x [Ga^>(n, i1) op2 Gb^>(i1, i2)] x
        //    Delta2^>(i1, j) op3 Gc^>(i2, j), causal-triangle conv2b per j
        let mut data_ab = vec![Complex::ZERO; n11 * n11];
        // the reads of line 1 at the fixed time n, once each
        let gtr1_n: Vec<Complex> = (0..=n1).map(|i2| ls1.gtr(n, i2, n1 as usize)).collect();
        for i1 in 0..=n1 {
            let i2max = (i1 + kt).min(n1);
            let ga_ret = gtr(ga, n, i1);
            for i2 in 0..=i2max {
                data_ab[(i1 as usize) * n11 + i2 as usize] =
                    gtr1_n[i2 as usize] * (ga_ret * op2 * gtr(gb, i1, i2));
            }
        }
        for j in (0..=n).rev() {
            let i1min = j.min(n1 - kt);
            for i1 in i1min..=n1 {
                let i2max = (i1 + kt).min(n1);
                let l2 = ls2.gtr(i1, j, n1 as usize);
                for i2 in i1min..=i2max {
                    data_ac[((i1 - i1min) as usize) * n11 + ((i2 - i1min) as usize)] =
                        l2 * (data_ab[(i1 as usize) * n11 + i2 as usize] * op3 * gtr(gc, i2, j));
                }
            }
            let conv = conv2b_scalar(
                &data_ac,
                n11,
                (j - i1min) as usize,
                (n - i1min) as usize,
                integ,
            );
            let val = pref * (-hh) * (op1 * conv * op4);
            out.ret.block_mut(out.ret.idx(n, j))[0] += val;
        }
    }
    if fam & 6 != 0 {
        // -- data_bc shared by vt (1) / les (1):
        //    Delta2^>(i2, n) x [Gb^>(i2, i1) op3 Gc^>(i1, n)], the reads
        //    of line 2 at the fixed time n once each
        let gtr2_n: Vec<Complex> = (0..=n1).map(|t2| ls2.gtr(t2, n, n1 as usize)).collect();
        for t1 in 0..=n1 {
            let t2max = (t1 + kt).min(n1);
            let gc_ret = gtr(gc, t1, n);
            for t2 in 0..=t2max {
                data_bc[(t1 as usize) * n11 + t2 as usize] =
                    gtr2_n[t2 as usize] * (gtr(gb, t2, t1) * op3 * gc_ret);
            }
        }
    }
    if fam & 2 != 0 {
        // -- vt (1): lmix(n, mmax - m) += pref * sig h^2 * conj(...)
        for m in 0..=mmax {
            for i2 in 0..=n1 {
                let i1max = (i2 + kt).min(n1);
                let lam1_vt = ls1.vt(m, i2, n1 as usize);
                for i1 in 0..=i1max {
                    data_ac[(i2 as usize) * n11 + i1 as usize] = lam1_vt
                        * (vt_pp(ga, m, i1) * op2 * data_bc[(i2 as usize) * n11 + i1 as usize]);
                }
            }
            let conv = conv2b_scalar(&data_ac, n11, 0, n as usize, integ);
            let val = pref * Complex::new(sig * h * h, 0.0) * (op1 * conv * op4).conj();
            out.lmix.block_mut(out.lmix.idx(n, mmax - m))[0] += val;
        }
    }
    if fam & 4 != 0 {
        // -- les (1): less(j, n) += pref * (-h^2) * op1 conv op4
        for j in 0..=n {
            for i2 in 0..=n1 {
                let i1max = (i2 + kt).min(n1);
                let lam1_les = ls1.les(j, i2, n1 as usize);
                for i1 in 0..=i1max {
                    data_ac[(i2 as usize) * n11 + i1 as usize] = lam1_les
                        * (les_pp(ga, j, i1) * op2 * data_bc[(i2 as usize) * n11 + i1 as usize]);
                }
            }
            let conv = conv2b_scalar(&data_ac, n11, 0, n as usize, integ);
            let val = pref * (-hh) * (op1 * conv * op4);
            out.less.block_mut(out.less.idx(j, n))[0] += val;
        }
    }
    if fam & 24 != 0 {
        // -- vt (2) / les (2): Delta2^vt(tau, t) rows over the Matsubara
        //    axis (projected basis), mixed with the Matsubara component
        //    of Ga (lowside) or its tv row (les); fills the shared
        //    preamble `data2`
        // the reference evaluates the line-2 vt factor ONCE per tau at
        // the fixed time t = n (a per-tau constant), not per t
        for tau in 0..=mmax {
            let l2 = ls2.vt(tau, n, n1 as usize);
            for t in 0..=n1 {
                data2[(t as usize) * nm + tau as usize] = l2 * (op2 * vt_pp(gb, tau, t));
            }
        }
    }
    if fam & 8 != 0 {
        for m in 0..=mmax {
            for i2 in 0..=n1 {
                let row = &data2[(i2 as usize) * nm..];
                let conv_ab = lowside_scalar(m as usize, ga.mat.raw(), row, integ);
                f_ac[i2 as usize] = ls1.vt(m, i2, n1 as usize) * (conv_ab * op3 * gtr(gc, i2, n));
            }
            let integr = gregory_scalar(n as usize, &f_ac, integ);
            let val = pref * Complex::new(-sig * dtau * h, 0.0) * (op1 * integr * op4).conj();
            out.lmix.block_mut(out.lmix.idx(n, mmax - m))[0] += val;
        }
    }
    if fam & 16 != 0 {
        for j in 0..=n {
            for i2 in 0..=n1 {
                let row = &data2[(i2 as usize) * nm..];
                let mut f_ab = vec![Complex::ZERO; nm];
                for mu in 0..=mmax {
                    f_ab[mu as usize] = tv_pp(ga, j, mu) * row[mu as usize];
                }
                let integr_ab = gregory_scalar(mmax as usize, &f_ab, integ);
                f_ac[i2 as usize] =
                    ls1.les(j, i2, n1 as usize) * (integr_ab * op3 * gtr(gc, i2, n));
            }
            let integr = gregory_scalar(n as usize, &f_ac, integ);
            let val = pref * Complex::new(0.0, -dtau * h) * (op1 * integr * op4);
            out.less.block_mut(out.less.idx(j, n))[0] += val;
        }
    }
    if fam & 32 != 0 {
        // -- vt (3): Matsubara-axis core with the vt data of line 2
        //    separated per pole (phase at t = n hoisted)
        {
            let gc_vt: Vec<Complex> = (0..=mmax).map(|tau| vt_pp(gc, tau, n)).collect();
            // the per-tau vt coefficients of line 2 of every term, once
            let profiles: Vec<Vec<Complex>> = (0..ls2.vt_nterms())
                .map(|l| ls2.vt_profile(l, mmax as usize, n1 as usize))
                .collect();
            for m in 0..=mmax {
                let mut acc = Complex::ZERO;
                for l in 0..ls2.vt_nterms() {
                    let prof = &profiles[l];
                    let core = super::quad::sigma_mat_core(
                        m as usize,
                        ga.mat.raw(),
                        gb.mat.raw(),
                        &gc_vt,
                        d.lam1.mat.raw(),
                        prof,
                        mmax as usize,
                        integ,
                        op1 * op2 * op3 * op4,
                    );
                    acc += ls2.vt_factor(l, n) * core;
                }
                let val = pref * Complex::new(0.0, -sig * dtau * dtau) * acc.conj();
                out.lmix.block_mut(out.lmix.idx(n, mmax - m))[0] += val;
            }
        }
    }
    if fam & 64 != 0 {
        // -- les (3): two-level real-time gregory with les reads of both
        //    lines
        for j in (0..=n).rev() {
            let i1max = j.max(kt);
            // the reads of line 1 at the fixed time j, once each
            let les1_j: Vec<Complex> = (0..=n1).map(|i2| ls1.les(j, i2, n1 as usize)).collect();
            for i1 in 0..=i1max {
                let mut f_bc = vec![Complex::ZERO; n11];
                for i2 in 0..=n1 {
                    f_bc[i2 as usize] =
                        les1_j[i2 as usize] * (les_pp(gb, i1, i2) * op3 * gtr(gc, i2, n));
                }
                let integr_bc = gregory_scalar(n as usize, &f_bc, integ);
                f_ac[i1 as usize] =
                    ls2.les(i1, n, n1 as usize) * (gtr(ga, j, i1) * op2 * integr_bc);
            }
            let integr = gregory_scalar(j as usize, &f_ac, integ);
            let val = pref * hh * (op1 * integr * op4);
            out.less.block_mut(out.less.idx(j, n))[0] += val;
        }
    }
    if fam & 128 != 0 {
        // -- les (4): stv reads of line 1 at fixed j (raw point values),
        //    Matsubara lowside with gb, vt of line 2 separated per pole
        for j in 0..=n {
            let mut f_bc = vec![Complex::ZERO; (mmax + 1) as usize];
            for mu in 0..=mmax {
                f_bc[mu as usize] = tv_c(d.lam1, j, mu) * (op3 * vt_pp(gc, mu, n));
            }
            let mut f_ac_m = vec![Complex::ZERO; (mmax + 1) as usize];
            for mu in 0..=mmax {
                let conv_bc = lowside_scalar(mu as usize, gb.mat.raw(), &f_bc, integ);
                f_ac_m[mu as usize] =
                    ls2.vt(mu, n, n1 as usize) * (tv_pp(ga, j, mu) * op2 * conv_bc);
            }
            let integr = gregory_scalar(mmax as usize, &f_ac_m, integ);
            let val = pref * Complex::new(0.0, dtau * dtau) * (op1 * integr * op4);
            out.less.block_mut(out.less.idx(j, n))[0] += val;
        }
    }
    if fam & 256 != 0 {
        // -- les (5): greater reads of line 1 anchored at j, les of line
        //    2 anchored at n, conv2b over [0, j]
        {
            let mut data_bc5 = vec![Complex::ZERO; n11 * n11];
            for i1 in 0..=n1 {
                let i2max = (i1 + kt).min(n1);
                let l2 = ls2.les(i1, n, n1 as usize);
                for i2 in 0..=i2max {
                    data_bc5[(i1 as usize) * n11 + i2 as usize] =
                        l2 * (gtr(gb, i1, i2) * op3 * les_pp(gc, i2, n));
                }
            }
            for j in (0..=n).rev() {
                let i1max = j.max(kt);
                // the reads of line 1 at the fixed time j, once each
                let gtr1_j: Vec<Complex> =
                    (0..=i1max).map(|i2| ls1.gtr(j, i2, n1 as usize)).collect();
                for i1 in 0..=i1max {
                    let i2max = (i1 + kt).min(i1max);
                    let ga_ret = gtr(ga, j, i1);
                    for i2 in 0..=i2max {
                        data_ac[(i1 as usize) * n11 + i2 as usize] = gtr1_j[i2 as usize]
                            * (ga_ret * op2 * data_bc5[(i1 as usize) * n11 + i2 as usize]);
                    }
                }
                let conv = conv2b_scalar(&data_ac, n11, 0, j as usize, integ);
                let val = pref * (-hh) * (op1 * conv * op4);
                out.less.block_mut(out.less.idx(j, n))[0] += val;
            }
        }
    }
    if fam & 512 != 0 {
        // -- les (6): tv of line 1 at fixed j (raw point values) times
        //    the tv/vt chain through gb/gc, les of line 2
        for j in 0..=n {
            let i1max = j.max(kt);
            for i1 in 0..=i1max {
                let mut f_bc = vec![Complex::ZERO; (mmax + 1) as usize];
                for mu in 0..=mmax {
                    f_bc[mu as usize] =
                        tv_c(d.lam1, j, mu) * (tv_pp(gb, i1, mu) * op3 * vt_pp(gc, mu, n));
                }
                let integr_bc = gregory_scalar(mmax as usize, &f_bc, integ);
                f_ac[i1 as usize] =
                    ls2.les(i1, n, n1 as usize) * (gtr(ga, j, i1) * op2 * integr_bc);
            }
            let integr = gregory_scalar(j as usize, &f_ac, integ);
            let val = pref * Complex::new(0.0, dtau * h) * (op1 * integr * op4);
            out.less.block_mut(out.less.idx(j, n))[0] += val;
        }
    }
}
