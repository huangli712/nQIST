// Project : nQIST
// File    : src/quad.rs
// Purpose : the reference-family quadrature of the PPSC blueprint on
//           the Gregory weights of the KadanoffBaym `Integrator`,
//           shared by the native NCA/OCA kernels (`ppsc::oca`) and
//           the real-time XCA kernels (`xca`): the scalar and block
//           integrators, the Matsubara low-side and high-side
//           convolutions, the scalar Matsubara cores, and the
//           pseudo-particle component reads of the block kernels.
//
//           Until 2026-12-13 each solver family carried its own copy
//           of these routines, byte for byte (the real-time XCA
//           kernels were written against the blueprint independently
//           and anchored to the native kernels by tests); `xca::quad`
//           keeps what differs from the native kernels.

//! The reference-family quadrature of the PPSC blueprint, shared by
//! the native NCA/OCA kernels and the real-time XCA kernels.

use crate::linalg::MatAxis;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::PseudoGreen;
use kadanoffbaym::weights::Integrator;

// ------------------------------------------------------------------
// scalar integrators and Matsubara cores
// ------------------------------------------------------------------

#[inline]
pub(crate) fn gregory_scalar(n: usize, v: &[Complex], integ: &Integrator) -> Complex {
    // blueprint gregory_sum: for n < k+1 the warmup weights row spans
    // ALL k+1 nodes (degree-k exact integration), so the sum runs to
    // max(n, k) — not n
    let k = integ.k as usize;
    let mut out = Complex::ZERO;
    for j in 0..=n.max(k) {
        let w = integ.giw.at(n, j);
        if w != 0.0 {
            out += Complex::new(w, 0.0) * v[j];
        }
    }
    out
}

/// `poly_integral` blueprint on scalars: straight sub-interval Gregory,
/// or polynomial interpolation weights over the nodes `0..=kt` when
/// the interval is short.
pub(crate) fn poly_integral_scalar(
    v: &[Complex],
    i0: usize,
    i1: usize,
    integ: &Integrator,
) -> Complex {
    let k = integ.k as usize;
    if i1 - i0 > k {
        gregory_scalar(i1 - i0, &v[i0..=i1], integ)
    } else {
        let mut out = Complex::ZERO;
        for j in 0..=k {
            let w = integ.xiw.at(i0, i1, j);
            if w != 0.0 {
                out += Complex::new(w, 0.0) * v[j];
            }
        }
        out
    }
}

/// `convolution2b` blueprint on a scalar `(i1, i2)` triangle matrix
/// (row-major, first index x second, stride n11).
pub(crate) fn conv2b_scalar(
    data: &[Complex],
    n11: usize,
    j: usize,
    nn: usize,
    integ: &Integrator,
) -> Complex {
    let k = integ.k as usize;
    let i1max = nn.max(k);
    let mut i1min = i1max - k;
    if i1min > j {
        i1min = j;
    }
    let mut f1 = vec![Complex::ZERO; i1max + 1];
    for i in i1min..j {
        let row = &data[i * n11..];
        f1[i] = -poly_integral_scalar(row, i - i1min, j - i1min, integ);
    }
    f1[j] = Complex::ZERO;
    for i in (j + 1)..=i1max {
        let row = &data[i * n11..];
        f1[i] = poly_integral_scalar(row, j - i1min, i - i1min, integ);
    }
    poly_integral_scalar(&f1, j - i1min, nn - i1min, integ)
}

/// `matsubara_convolution_lowside` blueprint (no operator):
/// `c = int_0^j a(j-x) b(x) dx`, warmup via `rcorr` (bcw).
pub(crate) fn lowside_scalar(
    j: usize,
    aa: &[Complex],
    bb: &[Complex],
    integ: &Integrator,
) -> Complex {
    let k = integ.k as usize;
    if j > 0 && j < k {
        let mut out = Complex::ZERO;
        for l in 0..=k {
            for m in 0..=k {
                let w = integ.bcw.at(j, l, m);
                if w != 0.0 {
                    out += Complex::new(w, 0.0) * (aa[l] * bb[m]);
                }
            }
        }
        out
    } else if j > 0 {
        let mut f1 = vec![Complex::ZERO; j + 1];
        for l in 0..=j {
            f1[l] = aa[j - l] * bb[l];
        }
        gregory_scalar(j, &f1, integ)
    } else {
        Complex::ZERO
    }
}

/// `matsubara_convolution_lowside_operator` blueprint: `op` between.
pub(crate) fn lowside_op_scalar(
    j: usize,
    aa: &[Complex],
    op: Complex,
    bb: &[Complex],
    integ: &Integrator,
) -> Complex {
    let k = integ.k as usize;
    if j > 0 && j < k {
        let mut out = Complex::ZERO;
        for l in 0..=k {
            for m in 0..=k {
                let w = integ.bcw.at(j, l, m);
                if w != 0.0 {
                    out += Complex::new(w, 0.0) * (aa[l] * op * bb[m]);
                }
            }
        }
        out
    } else if j > 0 {
        let mut f1 = vec![Complex::ZERO; j + 1];
        for l in 0..=j {
            f1[l] = aa[j - l] * op * bb[l];
        }
        gregory_scalar(j, &f1, integ)
    } else {
        Complex::ZERO
    }
}

/// `matsubara_convolution_highside_operator` blueprint (active lines):
/// `c = int_j^mmax a(x-j) op b(x) dx`.
pub(crate) fn highside_op_scalar(
    j: usize,
    aa: &[Complex],
    op: Complex,
    bb: &[Complex],
    mmax: usize,
    integ: &Integrator,
) -> Complex {
    let k = integ.k as usize;
    let j1 = mmax - j;
    if j1 > 0 && j1 < k {
        let mut out = Complex::ZERO;
        for l in 0..=k {
            for m in 0..=k {
                let w = integ.bcw.at(j1, l, m);
                if w != 0.0 {
                    out += Complex::new(w, 0.0) * (aa[mmax - l] * op * bb[m]);
                }
            }
        }
        out
    } else if j1 > 0 {
        let mut f1 = vec![Complex::ZERO; j1 + 1];
        for l in 0..=j1 {
            f1[l] = aa[mmax - (j1 - l)] * op * bb[l];
        }
        gregory_scalar(j1, &f1, integ)
    } else {
        Complex::ZERO
    }
}

/// Scalar polynomial interpolation at fractional grid point `x`
/// (blueprint `poly_interpol`, nodes `0..=kt` of the slice).
pub(crate) fn poly_interpol_scalar(f: &[Complex], x: f64, integ: &Integrator) -> Complex {
    let k = integ.k as usize;
    let mut sum = Complex::ZERO;
    let mut xp = 1.0;
    for l in 0..=k {
        let mut fl = Complex::ZERO;
        for i in 0..=k {
            let w = integ.piw.at(l, i);
            if w != 0.0 {
                fl += Complex::new(w, 0.0) * f[i];
            }
        }
        sum += fl * Complex::new(xp, 0.0);
        xp *= x;
    }
    sum
}

/// Scalar core of `sdiagram_mat_integral` over plain slices (grid
/// units), so the real-time `vt (3)` block can substitute the
/// `lam2^vt(., n)` and `gc^vt(., n)` arrays.
pub(crate) fn sigma_mat_core(
    m: usize,
    ga: &[Complex],
    gb: &[Complex],
    gc: &[Complex],
    lam1: &[Complex],
    lam2: &[Complex],
    mmax: usize,
    integ: &Integrator,
    ops: Complex,
) -> Complex {
    let k = integ.k as usize;
    if m == 0 {
        return Complex::ZERO;
    }
    // f_bc spans the full axis: the gregory branch fills l = 0..=j
    // (j up to m), not just the warmup nodes
    let mut f_bc = vec![Complex::ZERO; mmax + 1];
    let mut f_ac = vec![Complex::ZERO; mmax + 1];
    if m < k {
        let dtau1 = m as f64 / k as f64;
        for j in 1..=k {
            let tau1 = dtau1 * j as f64;
            let dtau2 = tau1 / k as f64;
            for l in 0..=k {
                let tau2 = l as f64 * dtau2;
                let lam1_i = poly_interpol_scalar(lam1, m as f64 - tau2, integ);
                let gb_i = poly_interpol_scalar(gb, tau1 - tau2, integ);
                let gc_i = poly_interpol_scalar(gc, tau2, integ);
                f_bc[l] = lam1_i * (gb_i * gc_i);
            }
            let mut integr_bc = gregory_scalar(k, &f_bc, integ);
            integr_bc *= Complex::new(dtau2, 0.0);
            let lam2_i = poly_interpol_scalar(lam2, tau1, integ);
            let ga_i = poly_interpol_scalar(ga, m as f64 - tau1, integ);
            f_ac[j] = lam2_i * (ga_i * integr_bc);
        }
        let integr_ac = gregory_scalar(k, &f_ac, integ);
        integr_ac * Complex::new(dtau1, 0.0) * ops
    } else {
        let mut tmp_bc;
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
                    let lam1_i = poly_interpol_scalar(&lam1[i1..], y - i1 as f64, integ);
                    let gb_i = poly_interpol_scalar(gb, tau1 - tau2, integ);
                    let gc_i = poly_interpol_scalar(gc, tau2, integ);
                    f_bc[l] = lam1_i * (gb_i * gc_i);
                }
                tmp_bc = gregory_scalar(k, &f_bc, integ);
                tmp_bc *= Complex::new(dtau2, 0.0);
            } else {
                for l in 0..=j {
                    f_bc[l] = lam1[m - l] * (gb[j - l] * gc[l]);
                }
                tmp_bc = gregory_scalar(j, &f_bc, integ);
            }
            f_ac[j] = lam2[j] * (ga[m - j] * tmp_bc);
        }
        gregory_scalar(m, &f_ac, integ) * ops
    }
}

// ------------------------------------------------------------------
// block forms and pseudo-particle component reads
// ------------------------------------------------------------------

/// Gregory quadrature over a block-valued 1-D array (`nel` elements
/// per point, `n+1` points).
pub(crate) fn gregory_blk(n: usize, v: &[Complex], nel: usize, integ: &Integrator) -> Vec<Complex> {
    // the warmup weight rows (n < k) span all k+1 nodes: the column
    // must be zero-padded to max(n, k) + 1 (blueprint
    // gregory_sum on the full zero-padded array)
    let k = integ.k as usize;
    let ntop = n.max(k);
    let mut out = vec![Complex::ZERO; nel];
    for q in 0..nel {
        let col: Vec<Complex> = (0..=ntop)
            .map(|i| {
                // zero-pad only BEYOND the slice: the warmup rows
                // (n < k+1) read all k+1 nodes, so entries the caller
                // filled past n (up to n1 = max(n, kt)) must be read,
                // matching the scalar gregory over the full array
                if i * nel + q < v.len() {
                    v[i * nel + q]
                } else {
                    Complex::ZERO
                }
            })
            .collect();
        out[q] = gregory_scalar(n, &col, integ);
    }
    out
}

/// `conv2b` quadrature over a block-valued triangular grid (layout
/// `data[i1 * n11 * nel + i2 * nel + q]`).
pub(crate) fn conv2b_blk(
    data: &[Complex],
    n11: usize,
    nel: usize,
    j: usize,
    nn: usize,
    integ: &Integrator,
) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; nel];
    for q in 0..nel {
        let col: Vec<Complex> = (0..n11 * n11).map(|ix| data[ix * nel + q]).collect();
        out[q] = conv2b_scalar(&col, n11, j, nn, integ);
    }
    out
}

/// Polynomial interpolation of the axis at the fractional grid point
/// `x` (blueprint `poly_interpol_blk`):
/// `sum_l x^l sum_i PIW[l,i] f(i)` with the nodes `0..=kt`.
pub(crate) fn poly_interpol_blk(
    f: &MatAxis,
    x: f64,
    integ: &Integrator,
    out: &mut [Complex],
    scratch: &mut [Complex],
) {
    let k = integ.k as usize;
    let nel = f.d1 * f.d2;
    for q in 0..nel {
        out[q] = Complex::ZERO;
    }
    let mut xp = 1.0;
    for l in 0..=k {
        for q in 0..nel {
            scratch[q] = Complex::ZERO;
        }
        for i in 0..=k {
            let w = integ.piw.at(l, i);
            if w != 0.0 {
                let b = f.block(i);
                for q in 0..nel {
                    scratch[q] += Complex::new(w, 0.0) * b[q];
                }
            }
        }
        for q in 0..nel {
            out[q] += Complex::new(xp, 0.0) * scratch[q];
        }
        xp *= x;
    }
}

/// Matrix pseudo ret slot (holds greater); out-of-triangle reads fall
/// back to `-[ret(j,n)]^dag` block (adjoint of the stored block).
#[inline]
pub(crate) fn psc_blk_into(pp: &PseudoGreen, n: i64, j: i64, dim: usize, out: &mut [Complex]) {
    let nel = dim * dim;
    if j <= n {
        out[..nel].copy_from_slice(pp.ret.raw_block_at(n, j));
    } else {
        let src = pp.ret.raw_block_at(j, n);
        for r in 0..dim {
            for c in 0..dim {
                out[r * dim + c] = -src[c * dim + r].conj();
            }
        }
    }
}

/// Matrix pseudo lesser with the `-[less(n,j)]^dag` fallback.
#[inline]
pub(crate) fn pls_blk_into(pp: &PseudoGreen, j: i64, n: i64, dim: usize, out: &mut [Complex]) {
    let nel = dim * dim;
    if j <= n {
        out[..nel].copy_from_slice(pp.less.raw_block_at(j, n));
    } else {
        let src = pp.less.raw_block_at(n, j);
        for r in 0..dim {
            for c in 0..dim {
                out[r * dim + c] = -src[c * dim + r].conj();
            }
        }
    }
}

/// Matrix DIRECT pseudo tv block mirroring the scalar `ptv(pp, n, m)`:
/// a plain copy of `G.lmix(n, m)`.
#[inline]
pub(crate) fn ptv_dir_blk(pp: &PseudoGreen, n: i64, m: i64, dim: usize, out: &mut [Complex]) {
    let nel = dim * dim;
    out[..nel].copy_from_slice(pp.lmix.raw_block_at(n, m));
}

/// Matrix pseudo vt view mirroring the C++ `vt_from_tv_matrix_matrix_ref`:
/// `-sig * [G.lmix(t, ntau - tau)]^dag` -- the CONJUGATE TRANSPOSE
/// (adjoint) of the stored tv block, not an element-wise conjugate
/// (identical only at dim = 1).
#[inline]
pub(crate) fn ptv_blk_into(pp: &PseudoGreen, tau: i64, t: i64, dim: usize, out: &mut [Complex]) {
    let src = pp.lmix.raw_block_at(t, pp.ntau as i64 - tau);
    let sgn = -Complex::new(pp.sign.as_i64() as f64, 0.0);
    for r in 0..dim {
        for c in 0..dim {
            out[r * dim + c] = sgn * src[c * dim + r].conj();
        }
    }
}

/// Flatten a slice of block vectors into a contiguous per-point
/// layout for the block quadrature helpers.
pub(crate) fn flatten(rows: &[Vec<Complex>]) -> Vec<Complex> {
    let nel = rows.first().map(|r| r.len()).unwrap_or(0);
    let mut out = Vec::with_capacity(rows.len() * nel);
    for r in rows {
        out.extend_from_slice(r);
    }
    out
}
