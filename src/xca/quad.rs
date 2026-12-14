// Project : nQIST (real-time XCA)
// File    : src/xca/quad.rs
// Purpose : what the quadrature layer of the real-time XCA kernels
//           adds to the reference-family quadrature the native
//           NCA/OCA kernels share (`crate::quad`): the block-valued
//           low-side convolution, the sub-interval integral on block
//           vectors, the Matsubara low-side and high-side convolutions
//           with a sandwiched operator, the Matsubara cores of the
//           Green's function (scalar and matrix blocks) and of the
//           self-energy on matrix blocks.
//
//           The scalar integrators, the component reads of the block
//           kernels, the scalar Matsubara cores and the raw-buffer
//           matrix products were byte-identical copies of the native
//           ones until 2026-12-13 and live in `crate::quad` and
//           `crate::linalg` since. What remains here is the PPSC
//           blueprint formula operation for operation, so that the
//           calibrated numbers do not move.

use crate::linalg::{MatAxis, sandwich};
use crate::quad::{flatten, gregory_blk, gregory_scalar, poly_interpol_blk, poly_interpol_scalar};
use kadanoffbaym::complex::Complex;
use kadanoffbaym::weights::Integrator;

/// Matsubara low-side quadrature over block-valued arrays with the
/// matrix product between the factors (`d1 x d2` times `d2 x d3`).
pub(crate) fn lowside_blk(
    j: usize,
    aa: &[Complex],
    bb: &[Complex],
    d1: usize,
    d2: usize,
    d3: usize,
    _mmax: usize,
    integ: &Integrator,
    scratch: &mut Vec<Complex>,
) -> Vec<Complex> {
    let nel_a = d1 * d2;
    let nel_b = d2 * d3;
    let nelo = d1 * d3;
    let k = integ.k as usize;
    let mut out = vec![Complex::ZERO; nelo];
    let mut prod = vec![Complex::ZERO; nelo];
    let smax = nel_a.max(nel_b).max(nelo);
    if scratch.len() < smax {
        scratch.resize(smax, Complex::ZERO);
    }
    let mat2 = |a: &[Complex], b: &[Complex], o: &mut [Complex]| {
        for r in 0..d1 {
            for c in 0..d3 {
                let mut acc = Complex::ZERO;
                for q in 0..d2 {
                    acc += a[r * d2 + q] * b[q * d3 + c];
                }
                o[r * d3 + c] = acc;
            }
        }
    };
    if j > 0 && j < k {
        for l in 0..=k {
            for m in 0..=k {
                let w = integ.bcw.at(j, l, m);
                if w != 0.0 {
                    mat2(&aa[l * nel_a..], &bb[m * nel_b..], &mut prod);
                    for q in 0..nelo {
                        out[q] += Complex::new(w, 0.0) * prod[q];
                    }
                }
            }
        }
    } else if j > 0 {
        let mut f1 = vec![Complex::ZERO; (j + 1) * nelo];
        for l in 0..=j {
            mat2(&aa[(j - l) * nel_a..], &bb[l * nel_b..], &mut prod);
            f1[l * nelo..(l + 1) * nelo].copy_from_slice(&prod);
        }
        out = gregory_blk(j, &f1, nelo, integ);
    }
    out
}

// ------------------------------------------------------------------
// raw-buffer linear algebra (no allocations in the hot loops)
// ------------------------------------------------------------------

/// Start node of the `k + 1` interpolation nodes around the fractional
/// point `y` of an axis of `nmax + 1` points.
fn interp_start(y: f64, k: usize, nmax: usize) -> usize {
    ((y.floor() as i64 - k as i64 / 2).max(0) as usize).min(nmax.saturating_sub(k))
}

/// [`poly_integral_scalar`] on every element of a block vector laid
/// out per point (`nel` elements per point).
pub(crate) fn poly_integral_blk(
    v: &[Complex],
    i0: usize,
    i1: usize,
    nel: usize,
    integ: &Integrator,
) -> Vec<Complex> {
    let k = integ.k as usize;
    let mut out = vec![Complex::ZERO; nel];
    if i1 - i0 > k {
        let mut c = vec![Complex::ZERO; i1 - i0 + 1];
        for q in 0..nel {
            for (i, x) in c.iter_mut().enumerate() {
                *x = v[(i0 + i) * nel + q];
            }
            out[q] = gregory_scalar(i1 - i0, &c, integ);
        }
    } else {
        for q in 0..nel {
            let mut acc = Complex::ZERO;
            for j in 0..=k {
                let w = integ.xiw.at(i0, i1, j);
                if w != 0.0 {
                    acc += Complex::new(w, 0.0) * v[j * nel + q];
                }
            }
            out[q] = acc;
        }
    }
    out
}

/// Matrix lowside contraction with a sandwiched operator (the block
/// form of [`lowside_op_scalar`]): `aa` holds `d1 x d2` blocks, `bb`
/// holds `d3 x d4` blocks per point, `op` is `d2 x d3`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lowside_op_blk(
    j: usize,
    aa: &[Complex],
    op: &[Complex],
    bb: &[Complex],
    d1: usize,
    d2: usize,
    d3: usize,
    d4: usize,
    integ: &Integrator,
    scratch: &mut Vec<Complex>,
) -> Vec<Complex> {
    let k = integ.k as usize;
    let (nela, nelb, nelo) = (d1 * d2, d3 * d4, d1 * d4);
    let smax = nela.max(nelb).max(nelo);
    if scratch.len() < smax {
        scratch.resize(smax, Complex::ZERO);
    }
    let mut out = vec![Complex::ZERO; nelo];
    let mut prod = vec![Complex::ZERO; nelo];
    if j > 0 && j < k {
        for l in 0..=k {
            for m in 0..=k {
                let w = integ.bcw.at(j, l, m);
                if w != 0.0 {
                    sandwich(
                        &aa[l * nela..],
                        op,
                        &bb[m * nelb..],
                        d1,
                        d2,
                        d3,
                        d4,
                        &mut prod,
                        scratch,
                    );
                    for q in 0..nelo {
                        out[q] += Complex::new(w, 0.0) * prod[q];
                    }
                }
            }
        }
    } else if j > 0 {
        let mut f1 = vec![Complex::ZERO; (j + 1) * nelo];
        for l in 0..=j {
            sandwich(
                &aa[(j - l) * nela..],
                op,
                &bb[l * nelb..],
                d1,
                d2,
                d3,
                d4,
                &mut prod,
                scratch,
            );
            f1[l * nelo..(l + 1) * nelo].copy_from_slice(&prod);
        }
        out = gregory_blk(j, &f1, nelo, integ);
    }
    out
}

/// Matrix highside contraction with a sandwiched operator (the block
/// form of [`highside_op_scalar`]):
/// `c = int_j^mmax a(x - j) op b(x) dx`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn highside_op_blk(
    j: usize,
    aa: &[Complex],
    op: &[Complex],
    bb: &[Complex],
    d1: usize,
    d2: usize,
    d3: usize,
    d4: usize,
    mmax: usize,
    integ: &Integrator,
    scratch: &mut Vec<Complex>,
) -> Vec<Complex> {
    let k = integ.k as usize;
    let j1 = mmax - j;
    let (nela, nelb, nelo) = (d1 * d2, d3 * d4, d1 * d4);
    let smax = nela.max(nelb).max(nelo);
    if scratch.len() < smax {
        scratch.resize(smax, Complex::ZERO);
    }
    let mut out = vec![Complex::ZERO; nelo];
    let mut prod = vec![Complex::ZERO; nelo];
    if j1 > 0 && j1 < k {
        for l in 0..=k {
            for m in 0..=k {
                let w = integ.bcw.at(j1, l, m);
                if w != 0.0 {
                    sandwich(
                        &aa[(mmax - l) * nela..],
                        op,
                        &bb[m * nelb..],
                        d1,
                        d2,
                        d3,
                        d4,
                        &mut prod,
                        scratch,
                    );
                    for q in 0..nelo {
                        out[q] += Complex::new(w, 0.0) * prod[q];
                    }
                }
            }
        }
    } else if j1 > 0 {
        let mut f1 = vec![Complex::ZERO; (j1 + 1) * nelo];
        for l in 0..=j1 {
            sandwich(
                &aa[(mmax - (j1 - l)) * nela..],
                op,
                &bb[l * nelb..],
                d1,
                d2,
                d3,
                d4,
                &mut prod,
                scratch,
            );
            f1[l * nelo..(l + 1) * nelo].copy_from_slice(&prod);
        }
        out = gregory_blk(j1, &f1, nelo, integ);
    }
    out
}

/// Scalar core of the Green's function Matsubara integral for the
/// real-time vertex correction (the `gd` rows are fed directly):
/// `ops` times the double integral `lam(mu) (gd gc) gb ga`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gf_mat_core(
    m: usize,
    ga: &[Complex],
    gb: &[Complex],
    gc: &[Complex],
    gd: &[Complex],
    lam: &[Complex],
    mmax: usize,
    integ: &Integrator,
    ops: Complex,
) -> Complex {
    let k = integ.k as usize;
    let lam_at = |x: f64| -> Complex {
        let l = interp_start(x, k, mmax);
        poly_interpol_scalar(&lam[l..], x - l as f64, integ)
    };
    if m > 0 && m < k {
        // low-side warmup
        let dtau1 = m as f64 / k as f64;
        let mut f_da = vec![Complex::ZERO; k + 1];
        for i1 in 0..=k {
            let tau1 = i1 as f64 * dtau1;
            let mut f_dc = vec![Complex::ZERO; mmax - m + 1];
            for i2 in m..=mmax {
                let y = mmax as f64 + tau1 - i2 as f64;
                f_dc[i2 - m] = lam_at(y) * (gd[i2] * gc[i2 - m]);
            }
            let integr_dc = gregory_scalar(mmax - m, &f_dc, integ);
            let ga_i = poly_interpol_scalar(ga, tau1, integ);
            let gb_i = poly_interpol_scalar(gb, m as f64 - tau1, integ);
            f_da[i1] = integr_dc * gb_i * ga_i;
        }
        let integr_da = gregory_scalar(k, &f_da, integ);
        -integr_da * Complex::new(dtau1, 0.0) * ops
    } else if m > mmax - k && m < mmax {
        // high-side warmup
        let dtau2 = (mmax - m) as f64 / k as f64;
        let mut f_da = vec![Complex::ZERO; k + 1];
        for i2 in 0..=k {
            let tau2 = m as f64 + i2 as f64 * dtau2;
            let mut f_ba = vec![Complex::ZERO; m + 1];
            for i1 in 0..=m {
                let y = mmax as f64 + i1 as f64 - tau2;
                f_ba[i1] = lam_at(y) * (gb[m - i1] * ga[i1]);
            }
            let integr_ba = gregory_scalar(m, &f_ba, integ);
            let gc_i = poly_interpol_scalar(gc, tau2 - m as f64, integ);
            let l = interp_start(tau2, k, mmax);
            let gd_i = poly_interpol_scalar(&gd[l..], tau2 - l as f64, integ);
            f_da[i2] = gd_i * gc_i * integr_ba;
        }
        let integr_da = gregory_scalar(k, &f_da, integ);
        -integr_da * Complex::new(dtau2, 0.0) * ops
    } else if m >= k && m <= mmax - k {
        // gregory region
        let mut f_dc = vec![Complex::ZERO; mmax - m + 1];
        let mut f_da = vec![Complex::ZERO; m + 1];
        for i1 in 0..=m {
            for i2 in m..=mmax {
                f_dc[i2 - m] = lam[mmax - i2 + i1] * (gd[i2] * gc[i2 - m]);
            }
            let integr_dc = gregory_scalar(mmax - m, &f_dc, integ);
            f_da[i1] = integr_dc * gb[m - i1] * ga[i1];
        }
        let integr_da = gregory_scalar(m, &f_da, integ);
        -integr_da * ops
    } else {
        Complex::ZERO
    }
}

/// Matrix version of [`gf_mat_core`] (the `gd` blocks are fed
/// directly): the double Matsubara integral
/// `lam(mu) (gd op4 gc) op2 gb op3 ga` closed by the trace over `op1`.
/// `ga`, `gb`, `gc`, `gd` are block axes with `adim^2`, `bdim^2`,
/// `cdim^2`, `ddim^2` elements per point, `lam` a scalar axis;
/// `ops = [op1 (adim x ddim), op2 (cdim x bdim), op3 (bdim x adim),
/// op4 (ddim x cdim)]` as raw row-major blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gf_mat_core_blk(
    m: usize,
    nmax: usize,
    ga: &MatAxis,
    gb: &MatAxis,
    gc: &MatAxis,
    gd: &MatAxis,
    lam: &MatAxis,
    ops: [&[Complex]; 4],
    adim: usize,
    bdim: usize,
    cdim: usize,
    ddim: usize,
    integ: &Integrator,
) -> Complex {
    let k = integ.k as usize;
    let [op1, op2, op3, op4] = ops;
    let (nd, na) = (ddim * ddim, adim * adim);
    let (nel_dc, nel_da, nel_ba) = (ddim * cdim, ddim * adim, bdim * adim);
    let smax = (ddim * bdim)
        .max(nel_dc)
        .max(nel_da)
        .max(nel_ba)
        .max(na)
        .max(bdim * bdim)
        .max(cdim * cdim)
        .max(nd);
    let mut scratch = vec![Complex::ZERO; smax];
    let mut t1 = vec![Complex::ZERO; ddim * bdim];
    let mut t2 = vec![Complex::ZERO; nel_da];
    let mut prod = vec![Complex::ZERO; nel_dc];
    let mut prod_ba = vec![Complex::ZERO; nel_ba];
    let mut lam_i = vec![Complex::ZERO];
    let mut gb_i = vec![Complex::ZERO; bdim * bdim];
    let mut ga_i = vec![Complex::ZERO; na];
    let mut gc_i = vec![Complex::ZERO; cdim * cdim];
    let mut gd_rows = vec![Complex::ZERO; (k + 1) * nd];
    let mut gd_i = vec![Complex::ZERO; nd];
    // the trace closes the chain `sd --op1--> sa` on the `da` block
    let trace_close = |da: &[Complex]| -> Complex {
        let mut tr = Complex::ZERO;
        for r in 0..ddim {
            for q in 0..adim {
                tr += da[r * adim + q] * op1[q * ddim + r];
            }
        }
        tr
    };
    let lam_at = |y: f64, lam_i: &mut [Complex], scratch: &mut [Complex]| {
        let l = interp_start(y, k, nmax);
        let view = MatAxis {
            data: &lam.data[l..],
            d1: 1,
            d2: 1,
        };
        poly_interpol_blk(&view, y - l as f64, integ, lam_i, scratch);
    };
    if m > 0 && m < k {
        // low-side warmup
        let dtau1 = m as f64 / k as f64;
        let mut f_dc = vec![Complex::ZERO; (nmax - m + 1) * nel_dc];
        let mut f_da = vec![Complex::ZERO; (k + 1) * nel_da];
        for i1 in 0..=k {
            let tau1 = i1 as f64 * dtau1;
            for i2 in m..=nmax {
                let y = nmax as f64 + tau1 - i2 as f64;
                lam_at(y, &mut lam_i, &mut scratch);
                sandwich(
                    gd.block(i2),
                    op4,
                    gc.block(i2 - m),
                    ddim,
                    ddim,
                    cdim,
                    cdim,
                    &mut prod,
                    &mut scratch,
                );
                for q in 0..nel_dc {
                    f_dc[(i2 - m) * nel_dc + q] = lam_i[0] * prod[q];
                }
            }
            let integr_dc = gregory_blk(nmax - m, &f_dc, nel_dc, integ);
            poly_interpol_blk(gb, m as f64 - tau1, integ, &mut gb_i, &mut scratch);
            poly_interpol_blk(ga, tau1, integ, &mut ga_i, &mut scratch);
            sandwich(
                &integr_dc,
                op2,
                &gb_i,
                ddim,
                cdim,
                bdim,
                bdim,
                &mut t1,
                &mut scratch,
            );
            sandwich(
                &t1,
                op3,
                &ga_i,
                ddim,
                bdim,
                adim,
                adim,
                &mut t2,
                &mut scratch,
            );
            f_da[i1 * nel_da..(i1 + 1) * nel_da].copy_from_slice(&t2);
        }
        let total = gregory_blk(k, &f_da, nel_da, integ);
        -Complex::new(dtau1, 0.0) * trace_close(&total)
    } else if m > nmax - k && m < nmax {
        // high-side warmup
        let dtau2 = (nmax - m) as f64 / k as f64;
        let mut f_ba = vec![Complex::ZERO; (m + 1) * nel_ba];
        let mut f_da = vec![Complex::ZERO; (k + 1) * nel_da];
        for i2 in 0..=k {
            let tau2 = m as f64 + i2 as f64 * dtau2;
            for i1 in 0..=m {
                let y = nmax as f64 + i1 as f64 - tau2;
                lam_at(y, &mut lam_i, &mut scratch);
                sandwich(
                    gb.block(m - i1),
                    op3,
                    ga.block(i1),
                    bdim,
                    bdim,
                    adim,
                    adim,
                    &mut prod_ba,
                    &mut scratch,
                );
                for q in 0..nel_ba {
                    f_ba[i1 * nel_ba + q] = lam_i[0] * prod_ba[q];
                }
            }
            let integr_ba = gregory_blk(m, &f_ba, nel_ba, integ);
            poly_interpol_blk(gc, tau2 - m as f64, integ, &mut gc_i, &mut scratch);
            let l = interp_start(tau2, k, nmax);
            for i in 0..=k {
                gd_rows[i * nd..(i + 1) * nd].copy_from_slice(gd.block(l + i));
            }
            let gd_axis = MatAxis {
                data: &gd_rows,
                d1: ddim,
                d2: ddim,
            };
            poly_interpol_blk(&gd_axis, tau2 - l as f64, integ, &mut gd_i, &mut scratch);
            sandwich(
                &gd_i,
                op4,
                &gc_i,
                ddim,
                ddim,
                cdim,
                cdim,
                &mut prod,
                &mut scratch,
            );
            sandwich(
                &prod,
                op2,
                &integr_ba,
                ddim,
                cdim,
                bdim,
                adim,
                &mut t2,
                &mut scratch,
            );
            f_da[i2 * nel_da..(i2 + 1) * nel_da].copy_from_slice(&t2);
        }
        let total = gregory_blk(k, &f_da, nel_da, integ);
        -Complex::new(dtau2, 0.0) * trace_close(&total)
    } else if m >= k && m <= nmax - k {
        // gregory region
        let mut f_dc = vec![Complex::ZERO; (nmax - m + 1) * nel_dc];
        let mut f_da = vec![Complex::ZERO; (m + 1) * nel_da];
        for i1 in 0..=m {
            for i2 in m..=nmax {
                let lam_v = lam.block(nmax - i2 + i1)[0];
                sandwich(
                    gd.block(i2),
                    op4,
                    gc.block(i2 - m),
                    ddim,
                    ddim,
                    cdim,
                    cdim,
                    &mut prod,
                    &mut scratch,
                );
                for q in 0..nel_dc {
                    f_dc[(i2 - m) * nel_dc + q] = lam_v * prod[q];
                }
            }
            let integr_dc = gregory_blk(nmax - m, &f_dc, nel_dc, integ);
            sandwich(
                &integr_dc,
                op2,
                gb.block(m - i1),
                ddim,
                cdim,
                bdim,
                bdim,
                &mut t1,
                &mut scratch,
            );
            sandwich(
                &t1,
                op3,
                ga.block(i1),
                ddim,
                bdim,
                adim,
                adim,
                &mut t2,
                &mut scratch,
            );
            f_da[i1 * nel_da..(i1 + 1) * nel_da].copy_from_slice(&t2);
        }
        let total = gregory_blk(m, &f_da, nel_da, integ);
        -trace_close(&total)
    } else {
        Complex::ZERO
    }
}

/// Matrix version of [`sigma_mat_core`]: the double Matsubara integral
/// with the sandwich chain `lam1(mu) (ga(mu1) op2 gb op3 gc_vt) op1 .. op4`
/// on the sub-grid / Gregory startup scheme. The operators are the
/// row-major blocks `op1 (sdim x adim)`, `op2 (adim x bdim)`,
/// `op3 (bdim x cdim)`, `op4 (cdim x sdim)`; `gc_vt` and `lam2_vt`
/// are the already sliced mixed rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mat_core_blk(
    m: usize,
    k: usize,
    mmax: usize,
    ga_raw: &[Complex],
    gb_raw: &[Complex],
    gc_vt: &[Complex],
    lam1_raw: &[Complex],
    lam2_vt: &[Complex],
    adim: usize,
    bdim: usize,
    cdim: usize,
    sdim: usize,
    op1: &[Complex],
    op2: &[Complex],
    op3: &[Complex],
    op4: &[Complex],
    integ: &Integrator,
    scratch: &mut Vec<Complex>,
) -> Vec<Complex> {
    let nb_c = bdim * cdim;
    let na_c = adim * cdim;
    let ns = sdim * sdim;
    let mut out = vec![Complex::ZERO; ns];
    if m == 0 {
        return out;
    }
    let ga_axis = MatAxis {
        data: ga_raw,
        d1: adim,
        d2: adim,
    };
    let gb_axis = MatAxis {
        data: gb_raw,
        d1: bdim,
        d2: bdim,
    };
    let gc_axis = MatAxis {
        data: gc_vt,
        d1: cdim,
        d2: cdim,
    };
    let smax = (adim * adim)
        .max(bdim * bdim)
        .max(cdim * cdim)
        .max(nb_c)
        .max(na_c)
        .max(ns);
    if scratch.len() < smax {
        scratch.resize(smax, Complex::ZERO);
    }
    let mut gb_i = vec![Complex::ZERO; bdim * bdim];
    let mut gc_i = vec![Complex::ZERO; cdim * cdim];
    let mut ga_i = vec![Complex::ZERO; adim * adim];
    let mut f_bc = vec![vec![Complex::ZERO; nb_c]; mmax + 1];
    let mut f_ac = vec![vec![Complex::ZERO; na_c]; mmax + 1];
    let mut tmp_bc = vec![Complex::ZERO; nb_c];
    if m < k {
        let dtau1 = m as f64 / k as f64;
        for j in 1..=k {
            let tau1 = dtau1 * j as f64;
            let dtau2 = tau1 / k as f64;
            for l in 0..=k {
                let tau2 = l as f64 * dtau2;
                let lam1_i = poly_interpol_scalar(lam1_raw, m as f64 - tau2, integ);
                poly_interpol_blk(&gb_axis, tau1 - tau2, integ, &mut gb_i, scratch);
                poly_interpol_blk(&gc_axis, tau2, integ, &mut gc_i, scratch);
                sandwich(
                    &gb_i,
                    op3,
                    &gc_i,
                    bdim,
                    bdim,
                    cdim,
                    cdim,
                    &mut f_bc[l],
                    scratch,
                );
                for q in 0..nb_c {
                    f_bc[l][q] *= lam1_i;
                }
            }
            // the inner warmup quadrature carries the factor dtau2 (grid
            // refinement j/k); the outer gregory rows alone would miss it
            let mut integr_bc = gregory_blk(k, &flatten(&f_bc[..=k]), nb_c, integ);
            for q in 0..nb_c {
                integr_bc[q] *= Complex::new(dtau2, 0.0);
            }
            let lam2_i = poly_interpol_scalar(lam2_vt, tau1, integ);
            poly_interpol_blk(&ga_axis, m as f64 - tau1, integ, &mut ga_i, scratch);
            sandwich(
                &ga_i,
                op2,
                &integr_bc,
                adim,
                adim,
                bdim,
                cdim,
                &mut f_ac[j],
                scratch,
            );
            for q in 0..na_c {
                f_ac[j][q] *= lam2_i;
            }
        }
        let integr_ac = gregory_blk(k, &flatten(&f_ac[..=k]), na_c, integ);
        sandwich(
            op1, &integr_ac, op4, sdim, adim, cdim, sdim, &mut out, scratch,
        );
        for q in 0..ns {
            out[q] *= Complex::new(dtau1, 0.0);
        }
        out
    } else {
        for j in 1..=m {
            if j < k {
                let dtau2 = j as f64 / k as f64;
                let tau1 = j as f64;
                for l in 0..=k {
                    let tau2 = l as f64 * dtau2;
                    let y = m as f64 - tau2;
                    let mut i1 = (y.floor() as i64 - k as i64 / 2).max(0) as usize;
                    if i1 > mmax - k {
                        i1 = mmax - k;
                    }
                    let lam1_i = poly_interpol_scalar(&lam1_raw[i1..], y - i1 as f64, integ);
                    poly_interpol_blk(&gb_axis, tau1 - tau2, integ, &mut gb_i, scratch);
                    poly_interpol_blk(&gc_axis, tau2, integ, &mut gc_i, scratch);
                    sandwich(
                        &gb_i,
                        op3,
                        &gc_i,
                        bdim,
                        bdim,
                        cdim,
                        cdim,
                        &mut f_bc[l],
                        scratch,
                    );
                    for q in 0..nb_c {
                        f_bc[l][q] *= lam1_i;
                    }
                }
                let integr_bc = gregory_blk(k, &flatten(&f_bc[..=k]), nb_c, integ);
                for q in 0..nb_c {
                    tmp_bc[q] = Complex::new(dtau2, 0.0) * integr_bc[q];
                }
            } else {
                for l in 0..=j {
                    let lam1_i = lam1_raw[m - l];
                    let gb_blk = gb_axis.block(j - l);
                    let gc_blk = gc_axis.block(l);
                    sandwich(
                        gb_blk,
                        op3,
                        gc_blk,
                        bdim,
                        bdim,
                        cdim,
                        cdim,
                        &mut f_bc[l],
                        scratch,
                    );
                    for q in 0..nb_c {
                        f_bc[l][q] *= lam1_i;
                    }
                }
                let integr_bc = gregory_blk(j, &flatten(&f_bc[..=j]), nb_c, integ);
                tmp_bc.copy_from_slice(&integr_bc);
            }
            let lam2_i = lam2_vt[j];
            let ga_blk = ga_axis.block(m - j);
            sandwich(
                ga_blk,
                op2,
                &tmp_bc,
                adim,
                adim,
                bdim,
                cdim,
                &mut f_ac[j],
                scratch,
            );
            for q in 0..na_c {
                f_ac[j][q] *= lam2_i;
            }
        }
        let integr_ac = gregory_blk(m, &flatten(&f_ac[..=m]), na_c, integ);
        sandwich(
            op1, &integr_ac, op4, sdim, adim, cdim, sdim, &mut out, scratch,
        );
        out
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use kadanoffbaym::types::ContourGreen;

    /// Deterministic pseudo-random complex numbers in the unit square.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> Complex {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let re = ((self.0 >> 11) as f64) / (1u64 << 53) as f64;
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let im = ((self.0 >> 11) as f64) / (1u64 << 53) as f64;
            Complex::new(re, im)
        }

        fn vector(&mut self, n: usize) -> Vec<Complex> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    /// The primitives this module still owns are the PPSC blueprint
    /// formulas, operation for operation: on identical inputs they agree
    /// bit for bit with the NCA/OCA implementation the kernels were
    /// calibrated against (the reference is reached from the test only).
    /// The reference-family integrators and component reads that both
    /// families carried as byte-identical copies live in `crate::quad`
    /// since 2026-12-13 and are not compared with themselves here.
    #[test]
    fn primitives_match_the_ppsc_blueprint_bitwise() {
        use crate::ppsc::oca;
        use kadanoffbaym::linalg::DenseMat;

        let integ = Integrator::new(5);
        let mut rng = Lcg(0x9e3779b97f4a7c15);
        let checked = |same: bool, what: &str| assert!(same, "{what} differs from the blueprint");

        let (d1, d2, d3) = (2, 3, 2);
        let (ba, bb) = (rng.vector(16 * d1 * d2), rng.vector(16 * d2 * d3));
        for j in 0..=15 {
            let (mut s1, mut s2) = (Vec::new(), Vec::new());
            checked(
                lowside_blk(j, &ba, &bb, d1, d2, d3, 16, &integ, &mut s1)
                    == oca::lowside_blk(j, &ba, &bb, d1, d2, d3, 16, &integ, &mut s2),
                "lowside_blk",
            );
        }
        // the block Matsubara core: operators op1 (2 x 3), op2 (3 x 2),
        // op3 (2 x 3), op4 (3 x 2)
        let (sdim, adim, bdim, cdim) = (2, 3, 2, 3);
        let matrix = |rows: usize, cols: usize, rng: &mut Lcg| {
            DenseMat::from_slice(rows, cols, &rng.vector(rows * cols))
        };
        let (lam1g, lam2g) = (dummy(), dummy());
        let d = oca::OcaSigmaDiagram {
            out: 0,
            sa: 0,
            sb: 0,
            sc: 0,
            sig: 1.0,
            op1: matrix(sdim, adim, &mut rng),
            op2: matrix(adim, bdim, &mut rng),
            op3: matrix(bdim, cdim, &mut rng),
            op4: matrix(cdim, sdim, &mut rng),
            lam1: &lam1g,
            lam2: &lam2g,
            prefactor: Complex::ONE,
        };
        let mmax = 9;
        let (ga, gb, gc, lam1, lam2) = (
            rng.vector((mmax + 1) * adim * adim),
            rng.vector((mmax + 1) * bdim * bdim),
            rng.vector((mmax + 1) * cdim * cdim),
            rng.vector(mmax + 1),
            rng.vector(mmax + 1),
        );
        for m in 0..=mmax {
            let (mut s1, mut s2) = (Vec::new(), Vec::new());
            let mine = mat_core_blk(
                m,
                5,
                mmax,
                &ga,
                &gb,
                &gc,
                &lam1,
                &lam2,
                adim,
                bdim,
                cdim,
                sdim,
                d.op1.raw(),
                d.op2.raw(),
                d.op3.raw(),
                d.op4.raw(),
                &integ,
                &mut s1,
            );
            let reference = oca::sigma_mat_core_blk(
                m, 5, mmax, &ga, &gb, &gc, &lam1, &lam2, adim, bdim, cdim, sdim, &d, &integ,
                &mut s2,
            );
            checked(mine == reference, "mat_core_blk");
        }
    }

    fn dummy() -> ContourGreen {
        use kadanoffbaym::types::{Contour, Sign};
        ContourGreen::new(
            &Contour::new(1, 1, 1, 1, 0.1, 1.0),
            Sign::Fermi,
            Complex::ZERO,
        )
    }
}
