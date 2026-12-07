// Project : nQIST (real-time XCA)
// File    : src/xca_rt/eval1.rs
// Purpose : order-1 real-time XCA evaluator (= NCA) on the two-time
//           separable line of the hybridization channel
//           (`twotime::TwoTimeLine`), valid for any bath. The kernel
//           structure is the one of `nca::accumulate_sigma_tstp`,
//           written here independently: every volume read (greater,
//           lesser, tv) goes through the line; the equal-time contact
//           combinations keep raw point reads (separation is
//           irrelevant at a point).

use super::skeleton::Sigma1;
use super::twotime::{RtLine, TwoTimeLine};
use super::{gtr, gtr_blk, les_blk, les_c, les_pp, tv_blk, tv_pp};
use kadanoffbaym::types::PseudoGreen;

/// Order-1 self-energy through a two-time separable line built per
/// call (`twotime::TwoTimeLine::new_svd` on the window of the step),
/// valid for any bath. Test convenience: the solver builds one line
/// per channel and calls [`add_sigma_tstp_xca1_twotime_line`].
#[cfg(test)]
pub(crate) fn add_sigma_tstp_xca1_twotime(
    n: i64,
    d: &Sigma1,
    pp_g: &[PseudoGreen],
    tol_rel: f64,
    max_rank: usize,
    pp_sigma: &mut [PseudoGreen],
) {
    let line = TwoTimeLine::new_svd(d.delta, n.max(0) as usize, tol_rel, max_rank);
    add_sigma_tstp_xca1_twotime_line(n, d, pp_g, &line, pp_sigma);
}

/// [`add_sigma_tstp_xca1_twotime`] over a line built once per channel
/// (the solver shares one line between the diagrams of a delta).
pub(crate) fn add_sigma_tstp_xca1_twotime_line(
    n: i64,
    d: &Sigma1,
    pp_g: &[PseudoGreen],
    line: &TwoTimeLine<'_>,
    pp_sigma: &mut [PseudoGreen],
) {
    add_sigma_tstp_xca1_line(n, d, pp_g, line, pp_sigma);
}

/// The order-1 kernel over any line providing [`RtLine`]: the
/// volume reads (greater, lesser, tv) come from the line, the
/// equal-time contacts keep raw point reads (separation is irrelevant
/// at a point).
fn add_sigma_tstp_xca1_line<L: RtLine + ?Sized>(
    n: i64,
    d: &Sigma1,
    pp_g: &[PseudoGreen],
    line: &L,
    pp_sigma: &mut [PseudoGreen],
) {
    // multi-band sectors take the matrix path (the same dispatch
    // rule as the stock oca kernel: ANY involved block > 1x1 - a
    // dim-1 OUTPUT sector with dim-2 intermediates still needs the
    // full op1 . G . op2 sandwich, the (0,0) corner would truncate
    // it); the scalar fast path below is the all-1x1 single-band
    // production route, kept bit-identical
    if pp_g[d.sa].size1 > 1 || pp_sigma[d.out].size1 > 1 {
        add_sigma_tstp_xca1_matrix(n, d, pp_g, line, pp_sigma);
        return;
    }
    let ntau = pp_g[d.sa].ntau as i64;
    let ga = &pp_g[d.sa];
    let (op1, op2) = (d.op1.get(0, 0), d.op2.get(0, 0));
    // non-equal-time ret (greater) and lesser
    for j in 0..n {
        let l = line.gtr(n, j);
        let prod = op1 * gtr(ga, n, j) * op2;
        let add = d.prefactor * l * prod;
        let idx = pp_sigma[d.out].ret.idx(n, j);
        pp_sigma[d.out].ret.block_mut(idx)[0] += add;
        let l = line.les(j, n);
        let prod = op1 * les_pp(ga, j, n) * op2;
        let add = d.prefactor * l * prod;
        pp_sigma[d.out]
            .less
            .block_mut(pp_sigma[d.out].less.idx(j, n))[0] += add;
    }
    // mixed component
    for m in 0..=ntau {
        let l = line.tv(n, m);
        let prod = op1 * tv_pp(ga, n, m) * op2;
        let add = d.prefactor * l * prod;
        pp_sigma[d.out].lmix.raw_block_at_mut(n, m)[0] += add;
    }
    // equal-time contacts: raw point reads (lam^< - (lam^R)^dag and
    // -(lam^<)^dag), exactly as the reference
    {
        let l_nn = les_c(d.delta, n, n);
        let r_nn = d.delta.ret.raw_block_at(n, n)[0];
        let lam_et = l_nn - r_nn.conj();
        let prod = op1 * gtr(ga, n, n) * op2;
        pp_sigma[d.out].ret.block_mut(pp_sigma[d.out].ret.idx(n, n))[0] +=
            d.prefactor * lam_et * prod;
        let l = -l_nn.conj();
        let prod = op1 * les_pp(ga, n, n) * op2;
        pp_sigma[d.out]
            .less
            .block_mut(pp_sigma[d.out].less.idx(n, n))[0] += d.prefactor * l * prod;
    }
}

/// Multi-band (matrix-block) order-1 path: the SAME kernel
/// structure as `nca::accumulate_sigma_tstp` (op1 · G^sa · op2
/// sandwiches into every output entry) with every volume
/// hybridization read taken from the line -
/// the independent-implementation cross-check axis of the rt-XCA
/// campaign, now band-generic (anchored by
/// `twotime_m1_matches_nca_realtime_twoband`).
fn add_sigma_tstp_xca1_matrix<L: RtLine + ?Sized>(
    n: i64,
    d: &Sigma1,
    pp_g: &[PseudoGreen],
    line: &L,
    pp_sigma: &mut [PseudoGreen],
) {
    let dim_out = pp_sigma[d.out].size1;
    let ntau = pp_g[d.sa].ntau as i64;
    let ga = &pp_g[d.sa];
    // non-equal-time ret (greater) and lesser
    for j in 0..n {
        let l = line.gtr(n, j);
        let prod = d.op1.mat_mul(&gtr_blk(ga, n, j)).mat_mul(&d.op2);
        let idx = pp_sigma[d.out].ret.idx(n, j);
        for i in 0..dim_out {
            for k in 0..dim_out {
                pp_sigma[d.out].ret.block_mut(idx)[i * dim_out + k] +=
                    d.prefactor * l * prod.get(i, k);
            }
        }
        let l = line.les(j, n);
        let prod = d.op1.mat_mul(&les_blk(ga, j, n)).mat_mul(&d.op2);
        let idx = pp_sigma[d.out].less.idx(j, n);
        for i in 0..dim_out {
            for k in 0..dim_out {
                pp_sigma[d.out].less.block_mut(idx)[i * dim_out + k] +=
                    d.prefactor * l * prod.get(i, k);
            }
        }
    }
    // mixed component
    for m in 0..=ntau {
        let l = line.tv(n, m);
        let prod = d.op1.mat_mul(&tv_blk(ga, n, m)).mat_mul(&d.op2);
        for i in 0..dim_out {
            for k in 0..dim_out {
                pp_sigma[d.out].lmix.raw_block_at_mut(n, m)[i * dim_out + k] +=
                    d.prefactor * l * prod.get(i, k);
            }
        }
    }
    // equal-time contacts: raw point reads, exactly as the scalar
    // path and the reference (the delta data is scalar per channel)
    {
        let l_nn = les_c(d.delta, n, n);
        let r_nn = d.delta.ret.raw_block_at(n, n)[0];
        let lam_et = l_nn - r_nn.conj();
        let prod = d.op1.mat_mul(&gtr_blk(ga, n, n)).mat_mul(&d.op2);
        let idx = pp_sigma[d.out].ret.idx(n, n);
        for i in 0..dim_out {
            for k in 0..dim_out {
                pp_sigma[d.out].ret.block_mut(idx)[i * dim_out + k] +=
                    d.prefactor * lam_et * prod.get(i, k);
            }
        }
        let l = -l_nn.conj();
        let prod = d.op1.mat_mul(&les_blk(ga, n, n)).mat_mul(&d.op2);
        let idx = pp_sigma[d.out].less.idx(n, n);
        for i in 0..dim_out {
            for k in 0..dim_out {
                pp_sigma[d.out].less.block_mut(idx)[i * dim_out + k] +=
                    d.prefactor * l * prod.get(i, k);
            }
        }
    }
}
