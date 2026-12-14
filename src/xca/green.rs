// Project : nQIST (real-time XCA)
// File    : src/xca/green.rs
// Purpose : Real-time single-particle Green's function of the
//           real-time XCA on a time step, orders 1 and 2: the bare
//           pseudo-particle chain around the vertex (order 1) and the
//           one-line vertex correction (order 2). The real-time
//           components of the line are read through the two-time
//           separable line, its Matsubara component directly.

use super::quad::{
    gf_mat_core, gf_mat_core_blk, highside_op_blk, lowside_op_blk, poly_integral_blk,
};
use super::skeleton::{self, Green2};
use super::twotime::{RtLine, TwoTimeLine};
use super::{gtr, gtr_blk, les_blk, les_pp, tv_blk, tv_pp, vt_pp};
use crate::hilbert::HilbertSpace;
use crate::linalg::{mat_axis, sandwich};
use crate::ppsc::nca::GfVertex;
use crate::quad::{
    gregory_blk, gregory_scalar, highside_op_scalar, lowside_op_scalar, pls_blk_into,
    poly_integral_scalar, psc_blk_into, ptv_blk_into, ptv_dir_blk,
};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{Contour, ContourGreen, GreenTimeStep, PseudoGreen, Sign};
use kadanoffbaym::weights::Integrator;

/// Real-time single-particle Green's functions per vertex at
/// `tstp = n >= 0` from the bare chains (order 1), on fresh time
/// steps: per chain `sa --ann--> sb --cre--> sa` with the prefactor
/// `i * sig_b`, `G^<(j,n) = pref tr(op1 G^<_a(j,n) op2 G^>_b(n,j))`,
/// `G^R(n,j) = pref (gtr - [G^<(j,n)]^*)` with
/// `gtr = tr(op1 G^>_a(n,j) op2 G^<_b(j,n))`, and
/// `G^tv(n,m) = pref tr(op1 G^tv_a(n,m) op2 G^vt_b(m,n))`.
pub(crate) fn bare_green_tstp(
    c: &Contour,
    n: i64,
    hs: &HilbertSpace,
    pp_g: &[PseudoGreen],
    verts: &[GfVertex],
) -> Vec<GreenTimeStep> {
    let chains = skeleton::green1(hs, verts);
    let mut out: Vec<GreenTimeStep> = verts
        .iter()
        .map(|_| GreenTimeStep::new(c, n, Sign::Fermi, Complex::ZERO))
        .collect();
    for d in &chains {
        let (ga, gb) = (&pp_g[d.sa], &pp_g[d.sb]);
        let bdim = gb.size1;
        let g = &mut out[d.vertex];
        let mut vt_b = vec![Complex::ZERO; bdim * bdim];
        let mut les_kernel = vec![Complex::ZERO; (n + 1) as usize];
        for j in 0..=n {
            let prod = d
                .op1
                .mat_mul(&les_blk(ga, j, n))
                .mat_mul(&d.op2)
                .mat_mul(&gtr_blk(gb, n, j));
            les_kernel[j as usize] = prod.trace();
            g.less.block_mut(g.less.idx(j, n))[0] += d.prefactor * les_kernel[j as usize];
        }
        for j in 0..=n {
            let prod = d
                .op1
                .mat_mul(&gtr_blk(ga, n, j))
                .mat_mul(&d.op2)
                .mat_mul(&les_blk(gb, j, n));
            let gtr_v = prod.trace();
            let idx = g.ret.idx(n, j);
            g.ret.block_mut(idx)[0] += d.prefactor * (gtr_v - les_kernel[j as usize].conj());
        }
        for m in 0..=(g.ntau as i64) {
            ptv_blk_into(gb, m, n, bdim, &mut vt_b);
            let vt_b = DenseMat::from_slice(bdim, bdim, &vt_b);
            let prod = d
                .op1
                .mat_mul(&tv_blk(ga, n, m))
                .mat_mul(&d.op2)
                .mat_mul(&vt_b);
            g.lmix.raw_block_at_mut(0, m)[0] += d.prefactor * prod.trace();
        }
    }
    out
}

/// Trace of `(m . op)` closing the chain `sd --op1--> sa`: `m` is the
/// `ddim x adim` block, `op` the `adim x ddim` operator (raw,
/// row-major).
fn trace_close(m: &[Complex], op: &[Complex], ddim: usize, adim: usize) -> Complex {
    let mut tr = Complex::ZERO;
    for r in 0..ddim {
        for q in 0..adim {
            tr += m[r * adim + q] * op[q * ddim + r];
        }
    }
    tr
}

/// Order-2 vertex correction of one skeleton through the line `lam`,
/// added onto `out`: the matrix path for multi-band sectors, the
/// scalar one for all-1x1 chains.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_green_tstp_2<L: RtLine>(
    n: i64,
    d: &Green2,
    lam: &L,
    pp_g: &[PseudoGreen],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
    out: &mut GreenTimeStep,
) {
    if pp_g[d.sa].size1 * pp_g[d.sb].size1 * pp_g[d.sc].size1 * pp_g[d.sd].size1 > 1 {
        add_green_tstp_2_matrix(n, d, lam, pp_g, beta, h, kt, integ, out);
    } else {
        add_green_tstp_2_scalar(n, d, lam, pp_g, beta, h, kt, integ, out);
    }
}

/// [`add_green_tstp_2`] with the line built from the bath component
/// of the skeleton on `0..=n` (the test route of the kernels).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_green_tstp_2_twotime(
    n: i64,
    d: &Green2,
    pp_g: &[PseudoGreen],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
    tol_rel: f64,
    max_rank: usize,
    out: &mut GreenTimeStep,
) {
    let line = TwoTimeLine::new_svd(d.lam, n as usize, tol_rel, max_rank);
    add_green_tstp_2(n, d, &line, pp_g, beta, h, kt, integ, out);
}

/// Real-time single-particle Green's functions per vertex at
/// `tstp = n >= 0` on fresh time steps: the bare chains (order 1)
/// and, for `order >= 2`, the vertex corrections of the skeletons
/// built from `sk`, each read through the line of its bath component
/// in `lines` (one per distinct component of `sk`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn green_tstp<'a>(
    c: &Contour,
    n: i64,
    hs: &HilbertSpace,
    pp_g: &[PseudoGreen],
    verts: &[GfVertex],
    order: usize,
    sk: &[skeleton::Line<'a>],
    lines: &[(&'a ContourGreen, TwoTimeLine<'a>)],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
) -> Vec<GreenTimeStep> {
    let mut out = bare_green_tstp(c, n, hs, pp_g, verts);
    if order >= 2 {
        for d in &skeleton::green2(hs, verts, sk) {
            let (_, line) = lines
                .iter()
                .find(|(delta, _)| std::ptr::eq(*delta, d.lam))
                .expect("every skeleton line has a two-time line");
            add_green_tstp_2(n, d, line, pp_g, beta, h, kt, integ, &mut out[d.vertex]);
        }
    }
    out
}

/// Order-2 vertex correction through the line, scalar path (every
/// sector one-dimensional): per component the three real-time
/// integrals and, for tv, the Matsubara-side one.
#[allow(clippy::too_many_arguments)]
fn add_green_tstp_2_scalar<L: RtLine>(
    n: i64,
    d: &Green2,
    lam: &L,
    pp_g: &[PseudoGreen],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
    out: &mut GreenTimeStep,
) {
    debug_assert_eq!(out.size1 * out.size2, 1);
    let mmax = out.ntau as i64;
    let ntau_pts = (mmax + 1) as usize;
    let n1 = n.max(kt);
    let (ga, gb, gc, gd) = (&pp_g[d.sa], &pp_g[d.sb], &pp_g[d.sc], &pp_g[d.sd]);
    let (op1, op2, op3, op4) = (
        d.op1.get(0, 0),
        d.op2.get(0, 0),
        d.op3.get(0, 0),
        d.op4.get(0, 0),
    );
    let pref = Complex::new(d.prefactor * d.rt_flip, 0.0);
    // every read of the line once (the point reads are pure): the
    // values are those of the point reads, term by term
    let width = (n1 + 1) as usize;
    let mut gtr_lam = vec![Complex::ZERO; width * width];
    let mut les_lam = vec![Complex::ZERO; width * width];
    let mut vt_lam = vec![Complex::ZERO; width * ntau_pts];
    let mut tv_lam = vec![Complex::ZERO; width * ntau_pts];
    for ia in 0..=n1 {
        for ib in 0..=n1 {
            gtr_lam[ia as usize * width + ib as usize] = lam.gtr(ia, ib);
            les_lam[ia as usize * width + ib as usize] = lam.les(ia, ib);
        }
        for mu in 0..=mmax {
            vt_lam[ia as usize * ntau_pts + mu as usize] = lam.vt(mu, ia);
            tv_lam[ia as usize * ntau_pts + mu as usize] = lam.tv(ia, mu);
        }
    }

    // -- precompute
    let mut data_a = vec![Complex::ZERO; ((n1 + 1) as usize) * ntau_pts];
    let mut data_d = vec![Complex::ZERO; ((n1 + 1) as usize) * ntau_pts];
    for i2 in 0..=n1 {
        for mu in 0..=mmax {
            data_a[(i2 as usize) * ntau_pts + mu as usize] =
                vt_lam[i2 as usize * ntau_pts + mu as usize] * vt_pp(ga, mu, n);
        }
    }
    for i1 in 0..=n1 {
        for mu in 0..=mmax {
            data_d[(i1 as usize) * ntau_pts + mu as usize] =
                tv_lam[i1 as usize * ntau_pts + mu as usize] * tv_pp(gd, n, mu);
        }
    }
    let gavt: Vec<Complex> = (0..=mmax).map(|tau| vt_pp(ga, tau, n)).collect();
    let gdtv: Vec<Complex> = (0..=mmax).map(|tau| tv_pp(gd, n, tau)).collect();

    let mut f_dc = vec![Complex::ZERO; ((n1 + 1) as usize).max(ntau_pts)];
    let mut f_da = vec![Complex::ZERO; ((n1 + 1) as usize).max(ntau_pts)];

    // -- tv component
    for m in 0..=mmax {
        for i1 in 0..=n1 {
            for i2 in 0..=n1 {
                f_dc[i2 as usize] = gtr_lam[i1 as usize * width + i2 as usize]
                    * (gtr(gd, n, i2) * op1 * tv_pp(gc, i2, m));
            }
            let integr_dc = gregory_scalar(n as usize, &f_dc, integ);
            f_da[i1 as usize] = integr_dc * op2 * vt_pp(gb, m, i1) * op3 * gtr(ga, i1, n);
        }
        let vt1 = -Complex::new(h * h, 0.0) * gregory_scalar(n as usize, &f_da, integ);
        let vt2 = Complex::new(0.0, beta / mmax as f64 * (beta / mmax as f64))
            * gf_mat_core(
                m as usize,
                &gavt,
                gb.mat.raw(),
                gc.mat.raw(),
                &gdtv,
                d.lam.mat.raw(),
                mmax as usize,
                integ,
                op1 * op2 * op3 * op4,
            );
        for i2 in 0..=n1 {
            let row = &data_a[(i2 as usize) * ntau_pts..];
            let conv_ba = lowside_op_scalar(m as usize, gb.mat.raw(), op3, row, integ);
            f_da[i2 as usize] = gtr(gd, n, i2) * op1 * tv_pp(gc, i2, m) * op2 * conv_ba;
        }
        let vt3 =
            Complex::new(h * beta / mmax as f64, 0.0) * gregory_scalar(n as usize, &f_da, integ);
        for i1 in 0..=n1 {
            let row = &data_d[(i1 as usize) * ntau_pts..];
            let conv_dc =
                highside_op_scalar(m as usize, row, op1, gc.mat.raw(), mmax as usize, integ);
            f_da[i1 as usize] = conv_dc * op2 * vt_pp(gb, m, i1) * op3 * gtr(ga, i1, n);
        }
        let vt4 =
            -Complex::new(h * beta / mmax as f64, 0.0) * gregory_scalar(n as usize, &f_da, integ);
        let total = vt2 + (vt1 + vt3 + vt4) * op4;
        out.lmix.raw_block_at_mut(0, mmax - m)[0] += pref * total.conj();
    }

    // -- les component
    let mut g_les = vec![Complex::ZERO; (n + 1) as usize];
    for j in 0..=n {
        let i2min = j.min(n1 - kt);
        for i2 in i2min..=n1 {
            for i1 in 0..=n1 {
                f_dc[i1 as usize] = gtr_lam[i1 as usize * width + i2 as usize]
                    * (les_pp(gb, j, i1) * op3 * gtr(ga, i1, n));
            }
            let les1 = -Complex::new(h, 0.0) * gregory_scalar(n as usize, &f_dc, integ);
            for mu in 0..=mmax {
                f_dc[mu as usize] = vt_lam[i2 as usize * ntau_pts + mu as usize]
                    * (tv_pp(gb, j, mu) * op3 * vt_pp(ga, mu, n));
            }
            let les2 = -Complex::new(0.0, beta / mmax as f64)
                * gregory_scalar(mmax as usize, &f_dc, integ);
            let i1max = j.max(kt);
            for i1 in 0..=i1max {
                f_dc[i1 as usize] = les_lam[i1 as usize * width + i2 as usize]
                    * (gtr(gb, j, i1) * op3 * les_pp(ga, i1, n));
            }
            let les3 = Complex::new(h, 0.0) * gregory_scalar(j as usize, &f_dc, integ);
            f_da[(i2 - i2min) as usize] =
                gtr(gd, n, i2) * op1 * gtr(gc, i2, j) * op2 * (les1 + les2 + les3);
        }
        let integr_da =
            poly_integral_scalar(&f_da, (j - i2min) as usize, (n - i2min) as usize, integ);
        g_les[j as usize] = pref * Complex::new(h, 0.0) * (integr_da * op4);
        out.less.block_mut(out.less.idx(j, n))[0] += g_les[j as usize];
    }

    // -- ret component (gtr parts + les^dag)
    for j in 0..=n {
        let i1min = j.min(n1 - kt);
        for i1 in i1min..=n1 {
            for i2 in 0..=n1 {
                f_dc[i2 as usize] = les_lam[i1 as usize * width + i2 as usize]
                    * (les_pp(gd, j, i2) * op1 * gtr(gc, i2, n));
            }
            let gtr1 = -Complex::new(h, 0.0) * gregory_scalar(n as usize, &f_dc, integ);
            for mu in 0..=mmax {
                f_dc[mu as usize] = tv_lam[i1 as usize * ntau_pts + mu as usize]
                    * (tv_pp(gd, j, mu) * op1 * vt_pp(gc, mu, n));
            }
            let gtr2 = -Complex::new(0.0, beta / mmax as f64)
                * gregory_scalar(mmax as usize, &f_dc, integ);
            let i2max = j.max(kt);
            for i2 in 0..=i2max {
                f_dc[i2 as usize] = gtr_lam[i1 as usize * width + i2 as usize]
                    * (gtr(gd, j, i2) * op1 * les_pp(gc, i2, n));
            }
            let gtr3 = Complex::new(h, 0.0) * gregory_scalar(j as usize, &f_dc, integ);
            f_da[(i1 - i1min) as usize] =
                (gtr1 + gtr2 + gtr3) * op2 * gtr(gb, n, i1) * op3 * gtr(ga, i1, j);
        }
        let integr_da =
            poly_integral_scalar(&f_da, (j - i1min) as usize, (n - i1min) as usize, integ);
        let val = pref * Complex::new(h, 0.0) * (integr_da * op4) + g_les[j as usize].conj();
        out.ret.block_mut(out.ret.idx(n, j))[0] += val;
    }
}

/// Order-2 vertex correction through the line, matrix path for
/// multi-band sectors: the outputs are traces written into the 1x1
/// vertex blocks; the hybridization insertions stay scalar.
#[allow(clippy::too_many_arguments)]
fn add_green_tstp_2_matrix<L: RtLine>(
    n: i64,
    d: &Green2,
    lam: &L,
    pp_g: &[PseudoGreen],
    beta: f64,
    h: f64,
    kt: i64,
    integ: &Integrator,
    out: &mut GreenTimeStep,
) {
    let mmax = out.ntau as i64;
    let ntau_pts = (mmax + 1) as usize;
    let n1 = n.max(kt);
    let n11 = (n1 + 1) as usize;
    let (ga, gb, gc, gd) = (&pp_g[d.sa], &pp_g[d.sb], &pp_g[d.sc], &pp_g[d.sd]);
    let (adim, bdim, cdim, ddim) = (ga.size1, gb.size1, gc.size1, gd.size1);
    let (na, nb, nc, nd) = (adim * adim, bdim * bdim, cdim * cdim, ddim * ddim);
    let (ndc, nda, nba) = (ddim * cdim, ddim * adim, bdim * adim);
    let pref = Complex::new(d.prefactor * d.rt_flip, 0.0);
    // every read of the line once (the point reads are pure): the
    // values are those of the point reads, term by term
    let width = (n1 + 1) as usize;
    let mut gtr_lam = vec![Complex::ZERO; width * width];
    let mut les_lam = vec![Complex::ZERO; width * width];
    let mut vt_lam = vec![Complex::ZERO; width * ntau_pts];
    let mut tv_lam = vec![Complex::ZERO; width * ntau_pts];
    for ia in 0..=n1 {
        for ib in 0..=n1 {
            gtr_lam[ia as usize * width + ib as usize] = lam.gtr(ia, ib);
            les_lam[ia as usize * width + ib as usize] = lam.les(ia, ib);
        }
        for mu in 0..=mmax {
            vt_lam[ia as usize * ntau_pts + mu as usize] = lam.vt(mu, ia);
            tv_lam[ia as usize * ntau_pts + mu as usize] = lam.tv(ia, mu);
        }
    }
    let (op1, op2, op3, op4) = (d.op1.raw(), d.op2.raw(), d.op3.raw(), d.op4.raw());
    let smax = na.max(nb).max(nc).max(nd).max(ndc).max(nda).max(nba);
    let mut scratch = vec![Complex::ZERO; smax];
    let mut gdb = vec![Complex::ZERO; nd];
    let mut gab = vec![Complex::ZERO; na];
    let mut gcb = vec![Complex::ZERO; nc];
    let mut gab_b = vec![Complex::ZERO; nb];
    let mut pv_a = vec![Complex::ZERO; na];
    let mut pv_b = vec![Complex::ZERO; nb];
    let mut pv_c = vec![Complex::ZERO; nc];
    let mut pv_d = vec![Complex::ZERO; nd];
    let mut t_dc = vec![Complex::ZERO; ndc];
    let mut t_db = vec![Complex::ZERO; ddim * bdim];
    let mut t_ba = vec![Complex::ZERO; nba];

    // -- precompute
    let mut data_a = vec![Complex::ZERO; n11 * ntau_pts * na];
    let mut data_d = vec![Complex::ZERO; n11 * ntau_pts * nd];
    for i2 in 0..=n1 {
        for mu in 0..=mmax {
            let s = vt_lam[i2 as usize * ntau_pts + mu as usize];
            let base = (i2 as usize) * ntau_pts * na + (mu as usize) * na;
            ptv_blk_into(ga, mu, n, adim, &mut pv_a);
            for q in 0..na {
                data_a[base + q] = s * pv_a[q];
            }
        }
    }
    for i1 in 0..=n1 {
        for mu in 0..=mmax {
            let s = tv_lam[i1 as usize * ntau_pts + mu as usize];
            let base = (i1 as usize) * ntau_pts * nd + (mu as usize) * nd;
            ptv_dir_blk(gd, n, mu, ddim, &mut pv_d);
            for q in 0..nd {
                data_d[base + q] = s * pv_d[q];
            }
        }
    }
    let mut gavt = vec![Complex::ZERO; ntau_pts * na];
    let mut gdtv = vec![Complex::ZERO; ntau_pts * nd];
    for tau in 0..=mmax {
        let t = tau as usize;
        ptv_blk_into(ga, tau, n, adim, &mut pv_a);
        gavt[t * na..(t + 1) * na].copy_from_slice(&pv_a);
        ptv_dir_blk(gd, n, tau, ddim, &mut pv_d);
        gdtv[t * nd..(t + 1) * nd].copy_from_slice(&pv_d);
    }
    let ga_axis = mat_axis(&gavt, adim, adim);
    let gb_axis = mat_axis(gb.mat.raw(), bdim, bdim);
    let gc_axis = mat_axis(gc.mat.raw(), cdim, cdim);
    let gd_axis = mat_axis(&gdtv, ddim, ddim);
    let lam_axis = mat_axis(d.lam.mat.raw(), 1, 1);
    let ops = [op1, op2, op3, op4];

    let mut f_dc = vec![Complex::ZERO; n11.max(ntau_pts) * ndc];
    let mut f_dc_ba = vec![Complex::ZERO; n11.max(ntau_pts) * nba];
    let mut f_da = vec![Complex::ZERO; n11 * nda];
    let scaled =
        |v: Vec<Complex>, c: Complex| -> Vec<Complex> { v.iter().map(|x| c * *x).collect() };

    // -- tv component
    for m in 0..=mmax {
        for i1 in 0..=n1 {
            for i2 in 0..=n1 {
                psc_blk_into(gd, n, i2, ddim, &mut gdb);
                ptv_dir_blk(gc, i2, m, cdim, &mut pv_c);
                sandwich(
                    &gdb,
                    op4,
                    &pv_c,
                    ddim,
                    ddim,
                    cdim,
                    cdim,
                    &mut t_dc,
                    &mut scratch,
                );
                let sv = gtr_lam[i1 as usize * width + i2 as usize];
                for q in 0..ndc {
                    f_dc[i2 as usize * ndc + q] = sv * t_dc[q];
                }
            }
            let integr_dc = gregory_blk(n as usize, &f_dc[..n11 * ndc], ndc, integ);
            ptv_blk_into(gb, m, i1, bdim, &mut pv_b);
            sandwich(
                &integr_dc,
                op2,
                &pv_b,
                ddim,
                cdim,
                bdim,
                bdim,
                &mut t_db,
                &mut scratch,
            );
            psc_blk_into(ga, i1, n, adim, &mut gab);
            sandwich(
                &t_db,
                op3,
                &gab,
                ddim,
                bdim,
                adim,
                adim,
                &mut f_da[i1 as usize * nda..],
                &mut scratch,
            );
        }
        let vt1 = scaled(
            gregory_blk(n as usize, &f_da[..n11 * nda], nda, integ),
            -Complex::new(h * h, 0.0),
        );
        let vt2 = Complex::new(0.0, beta / mmax as f64 * (beta / mmax as f64))
            * gf_mat_core_blk(
                m as usize,
                mmax as usize,
                &ga_axis,
                &gb_axis,
                &gc_axis,
                &gd_axis,
                &lam_axis,
                ops,
                adim,
                bdim,
                cdim,
                ddim,
                integ,
            );
        for i2 in 0..=n1 {
            let row = &data_a[i2 as usize * ntau_pts * na..];
            let conv_ba = lowside_op_blk(
                m as usize,
                gb.mat.raw(),
                op3,
                row,
                bdim,
                bdim,
                adim,
                adim,
                integ,
                &mut scratch,
            );
            psc_blk_into(gd, n, i2, ddim, &mut gdb);
            ptv_dir_blk(gc, i2, m, cdim, &mut pv_c);
            sandwich(
                &gdb,
                op4,
                &pv_c,
                ddim,
                ddim,
                cdim,
                cdim,
                &mut t_dc,
                &mut scratch,
            );
            sandwich(
                &t_dc,
                op2,
                &conv_ba,
                ddim,
                cdim,
                bdim,
                adim,
                &mut f_da[i2 as usize * nda..],
                &mut scratch,
            );
        }
        let vt3 = scaled(
            gregory_blk(n as usize, &f_da[..n11 * nda], nda, integ),
            Complex::new(h * beta / mmax as f64, 0.0),
        );
        for i1 in 0..=n1 {
            let row = &data_d[i1 as usize * ntau_pts * nd..];
            let conv_dc = highside_op_blk(
                m as usize,
                row,
                op4,
                gc.mat.raw(),
                ddim,
                ddim,
                cdim,
                cdim,
                mmax as usize,
                integ,
                &mut scratch,
            );
            ptv_blk_into(gb, m, i1, bdim, &mut pv_b);
            sandwich(
                &conv_dc,
                op2,
                &pv_b,
                ddim,
                cdim,
                bdim,
                bdim,
                &mut t_db,
                &mut scratch,
            );
            psc_blk_into(ga, i1, n, adim, &mut gab);
            sandwich(
                &t_db,
                op3,
                &gab,
                ddim,
                bdim,
                adim,
                adim,
                &mut f_da[i1 as usize * nda..],
                &mut scratch,
            );
        }
        let vt4 = scaled(
            gregory_blk(n as usize, &f_da[..n11 * nda], nda, integ),
            -Complex::new(h * beta / mmax as f64, 0.0),
        );
        let mut sum = vec![Complex::ZERO; nda];
        for q in 0..nda {
            sum[q] = vt1[q] + vt3[q] + vt4[q];
        }
        let total = vt2 + trace_close(&sum, op1, ddim, adim);
        out.lmix.raw_block_at_mut(0, mmax - m)[0] += pref * total.conj();
    }

    // -- les component
    let mut g_les = vec![Complex::ZERO; (n + 1) as usize];
    for j in 0..=n {
        let i2min = j.min(n1 - kt);
        for i2 in i2min..=n1 {
            for i1 in 0..=n1 {
                pls_blk_into(gb, j, i1, bdim, &mut gab_b);
                psc_blk_into(ga, i1, n, adim, &mut gab);
                sandwich(
                    &gab_b,
                    op3,
                    &gab,
                    bdim,
                    bdim,
                    adim,
                    adim,
                    &mut t_ba,
                    &mut scratch,
                );
                let sv = gtr_lam[i1 as usize * width + i2 as usize];
                for q in 0..nba {
                    f_dc_ba[i1 as usize * nba + q] = sv * t_ba[q];
                }
            }
            let les1 = scaled(
                gregory_blk(n as usize, &f_dc_ba[..n11 * nba], nba, integ),
                -Complex::new(h, 0.0),
            );
            for mu in 0..=mmax {
                ptv_dir_blk(gb, j, mu, bdim, &mut pv_b);
                ptv_blk_into(ga, mu, n, adim, &mut pv_a);
                sandwich(
                    &pv_b,
                    op3,
                    &pv_a,
                    bdim,
                    bdim,
                    adim,
                    adim,
                    &mut t_ba,
                    &mut scratch,
                );
                let sv = vt_lam[i2 as usize * ntau_pts + mu as usize];
                for q in 0..nba {
                    f_dc_ba[mu as usize * nba + q] = sv * t_ba[q];
                }
            }
            let les2 = scaled(
                gregory_blk(mmax as usize, &f_dc_ba[..ntau_pts * nba], nba, integ),
                -Complex::new(0.0, beta / mmax as f64),
            );
            let i1max = j.max(kt);
            for i1 in 0..=i1max {
                psc_blk_into(gb, j, i1, bdim, &mut gab_b);
                pls_blk_into(ga, i1, n, adim, &mut gab);
                sandwich(
                    &gab_b,
                    op3,
                    &gab,
                    bdim,
                    bdim,
                    adim,
                    adim,
                    &mut t_ba,
                    &mut scratch,
                );
                let sv = les_lam[i1 as usize * width + i2 as usize];
                for q in 0..nba {
                    f_dc_ba[i1 as usize * nba + q] = sv * t_ba[q];
                }
            }
            let les3 = scaled(
                gregory_blk(
                    j as usize,
                    &f_dc_ba[..(i1max as usize + 1) * nba],
                    nba,
                    integ,
                ),
                Complex::new(h, 0.0),
            );
            let mut sum_ba = vec![Complex::ZERO; nba];
            for q in 0..nba {
                sum_ba[q] = les1[q] + les2[q] + les3[q];
            }
            psc_blk_into(gd, n, i2, ddim, &mut gdb);
            psc_blk_into(gc, i2, j, cdim, &mut gcb);
            sandwich(
                &gdb,
                op4,
                &gcb,
                ddim,
                ddim,
                cdim,
                cdim,
                &mut t_dc,
                &mut scratch,
            );
            sandwich(
                &t_dc,
                op2,
                &sum_ba,
                ddim,
                cdim,
                bdim,
                adim,
                &mut f_da[(i2 - i2min) as usize * nda..],
                &mut scratch,
            );
        }
        let integr_da = poly_integral_blk(
            &f_da,
            (j - i2min) as usize,
            (n - i2min) as usize,
            nda,
            integ,
        );
        g_les[j as usize] = pref * Complex::new(h, 0.0) * trace_close(&integr_da, op1, ddim, adim);
        out.less.block_mut(out.less.idx(j, n))[0] += g_les[j as usize];
    }

    // -- ret component (gtr parts + les^dag)
    for j in 0..=n {
        let i1min = j.min(n1 - kt);
        for i1 in i1min..=n1 {
            for i2 in 0..=n1 {
                pls_blk_into(gd, j, i2, ddim, &mut gdb);
                psc_blk_into(gc, i2, n, cdim, &mut gcb);
                sandwich(
                    &gdb,
                    op4,
                    &gcb,
                    ddim,
                    ddim,
                    cdim,
                    cdim,
                    &mut t_dc,
                    &mut scratch,
                );
                let sv = les_lam[i1 as usize * width + i2 as usize];
                for q in 0..ndc {
                    f_dc[i2 as usize * ndc + q] = sv * t_dc[q];
                }
            }
            let gtr1 = scaled(
                gregory_blk(n as usize, &f_dc[..n11 * ndc], ndc, integ),
                -Complex::new(h, 0.0),
            );
            for mu in 0..=mmax {
                ptv_dir_blk(gd, j, mu, ddim, &mut pv_d);
                ptv_blk_into(gc, mu, n, cdim, &mut pv_c);
                sandwich(
                    &pv_d,
                    op4,
                    &pv_c,
                    ddim,
                    ddim,
                    cdim,
                    cdim,
                    &mut t_dc,
                    &mut scratch,
                );
                let sv = tv_lam[i1 as usize * ntau_pts + mu as usize];
                for q in 0..ndc {
                    f_dc[mu as usize * ndc + q] = sv * t_dc[q];
                }
            }
            let gtr2 = scaled(
                gregory_blk(mmax as usize, &f_dc[..ntau_pts * ndc], ndc, integ),
                -Complex::new(0.0, beta / mmax as f64),
            );
            let i2max = j.max(kt);
            for i2 in 0..=i2max {
                psc_blk_into(gd, j, i2, ddim, &mut gdb);
                pls_blk_into(gc, i2, n, cdim, &mut gcb);
                sandwich(
                    &gdb,
                    op4,
                    &gcb,
                    ddim,
                    ddim,
                    cdim,
                    cdim,
                    &mut t_dc,
                    &mut scratch,
                );
                let sv = gtr_lam[i1 as usize * width + i2 as usize];
                for q in 0..ndc {
                    f_dc[i2 as usize * ndc + q] = sv * t_dc[q];
                }
            }
            let gtr3 = scaled(
                gregory_blk(j as usize, &f_dc[..(i2max as usize + 1) * ndc], ndc, integ),
                Complex::new(h, 0.0),
            );
            let mut sum_dc = vec![Complex::ZERO; ndc];
            for q in 0..ndc {
                sum_dc[q] = gtr1[q] + gtr2[q] + gtr3[q];
            }
            psc_blk_into(gb, n, i1, bdim, &mut gab_b);
            sandwich(
                &sum_dc,
                op2,
                &gab_b,
                ddim,
                cdim,
                bdim,
                bdim,
                &mut t_db,
                &mut scratch,
            );
            psc_blk_into(ga, i1, j, adim, &mut gab);
            sandwich(
                &t_db,
                op3,
                &gab,
                ddim,
                bdim,
                adim,
                adim,
                &mut f_da[(i1 - i1min) as usize * nda..],
                &mut scratch,
            );
        }
        let integr_da = poly_integral_blk(
            &f_da,
            (j - i1min) as usize,
            (n - i1min) as usize,
            nda,
            integ,
        );
        let val = pref * Complex::new(h, 0.0) * trace_close(&integr_da, op1, ddim, adim)
            + g_les[j as usize].conj();
        out.ret.block_mut(out.ret.idx(n, j))[0] += val;
    }
}
