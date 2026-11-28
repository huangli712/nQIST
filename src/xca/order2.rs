// Project : nQIST
// File    : src/xca/order2.rs
// Purpose : second-order (crossing) diagrams of the XCA solver
//           evaluated directly on the raw hybridization
//
// At order 2 the connected chord topologies are the crossing
// self-energy diagram and the straddling Green's function diagram,
// the OCA diagrams. The SOE separation represents their
// hybridization lines by a fit. On a continuous Bethe bath that fit
// needs large cancelling coefficients while representing the bath on
// the grid points to the fit tolerance, and inside the diagram
// integrals every pole term carries its own quadrature error: the
// cancellation is not preserved and the result departs from the
// raw-data kernel far beyond the fit residual (two-band Bethe,
// ntau = 64, 2026-11-27: self-energy gap 1.8e-5 at a largest
// coefficient of 330, 2.3e-3 at 2.7e4, 2.2 at 1.8e7, the fit residual
// staying near 6e-6 throughout).
//
// The second order is therefore evaluated on the raw hybridization
// with the Gregory rows and the nested sub-grid startup of the
// raw-data kernel, in this module's own code: orders 1 and 2 of the
// XCA solver are exact on the grid and independent of any fit, and
// the SOE backbone serves orders >= 3, where it is the only route.
//
// The Gregory rows are summed over factor tables precomputed once per
// diagram, so the double integrals cost one matrix product per pair
// of grid times.

use crate::hilbert::HilbertSpace;
use crate::nca::GfVertex;
use crate::xca::channel::XcaChannel;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::PseudoGreen;
use kadanoffbaym::weights::Integrator;

/// A hybridization line of the second-order kernels: its values on the
/// Matsubara grid, read at grid points and interpolated over `k + 1`
/// grid nodes in the sub-grid startup.
pub(crate) struct Line {
    values: Vec<Complex>,
}

impl Line {
    /// The line of a hybridization channel on a grid with `ntau`
    /// intervals.
    pub(crate) fn of_channel(c: &XcaChannel, ntau: usize) -> Self {
        Line {
            values: (0..=ntau).map(|i| c.delta.mat.block(i)[0]).collect(),
        }
    }

    /// Value at grid point `i`.
    fn at(&self, i: usize) -> Complex {
        self.values[i]
    }

    /// The `k + 1` grid nodes the raw kernel interpolates over around
    /// the fractional point `y` of a grid with `nmax` intervals: the
    /// first node and the offset of `y` from it.
    fn window(y: f64, nmax: usize, k: usize) -> (usize, f64) {
        let mut first = (y.floor() as i64 - k as i64 / 2).max(0) as usize;
        if first > nmax - k {
            first = nmax - k;
        }
        (first, y - first as f64)
    }

    /// Polynomial interpolation over the nodes `first..=first + k` at
    /// the offset `x` (the `poly_interpol` of the raw kernel).
    fn interp(&self, first: usize, x: f64, integ: &Integrator) -> Complex {
        let k = integ.k as usize;
        let mut sum = Complex::ZERO;
        let mut xp = 1.0;
        for l in 0..=k {
            let mut fl = Complex::ZERO;
            for i in 0..=k {
                let w = integ.piw.at(l, i);
                if w != 0.0 {
                    fl += Complex::new(w, 0.0) * self.values[first + i];
                }
            }
            sum += Complex::new(xp, 0.0) * fl;
            xp *= x;
        }
        sum
    }
}

/// `poly_interpol` of a square Matsubara axis (`dim x dim` blocks)
/// over the nodes `first..=first + k` at the offset `x`.
fn block_interp(g: &PseudoGreen, first: usize, x: f64, integ: &Integrator) -> Vec<Complex> {
    let k = integ.k as usize;
    let mut out = vec![Complex::ZERO; g.size1 * g.size1];
    let mut xp = 1.0;
    for l in 0..=k {
        for i in 0..=k {
            let w = integ.piw.at(l, i);
            if w != 0.0 {
                let b = g.mat.block(first + i);
                for q in 0..out.len() {
                    out[q] += Complex::new(xp * w, 0.0) * b[q];
                }
            }
        }
        xp *= x;
    }
    out
}

/// `poly_interpol` of a square axis given by its `k + 1` node blocks.
fn nodes_interp(nodes: &[Vec<Complex>], x: f64, integ: &Integrator) -> Vec<Complex> {
    let k = integ.k as usize;
    let mut out = vec![Complex::ZERO; nodes[0].len()];
    let mut xp = 1.0;
    for l in 0..=k {
        for i in 0..=k {
            let w = integ.piw.at(l, i);
            if w != 0.0 {
                for q in 0..out.len() {
                    out[q] += Complex::new(xp * w, 0.0) * nodes[i][q];
                }
            }
        }
        xp *= x;
    }
    out
}

/// `x . y` of a flat block `x` (`p x q`) and a `DenseMat` `y` (`q x n`).
fn right_op(x: &[Complex], p: usize, q: usize, y: &DenseMat, n: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; p * n];
    for r in 0..p {
        for c in 0..n {
            let mut acc = Complex::ZERO;
            for m in 0..q {
                acc += x[r * q + m] * y.get(m, c);
            }
            out[r * n + c] = acc;
        }
    }
    out
}

/// `y . x` of a `DenseMat` `y` (`p x q`) and a flat block `x` (`q x n`).
fn left_op(y: &DenseMat, p: usize, q: usize, x: &[Complex], n: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; p * n];
    for r in 0..p {
        for c in 0..n {
            let mut acc = Complex::ZERO;
            for m in 0..q {
                acc += y.get(r, m) * x[m * n + c];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

/// `x . y` of two flat blocks (`p x q`) and (`q x n`).
fn mat_mat(x: &[Complex], p: usize, q: usize, y: &[Complex], n: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; p * n];
    for r in 0..p {
        for c in 0..n {
            let mut acc = Complex::ZERO;
            for m in 0..q {
                acc += x[r * q + m] * y[m * n + c];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

/// `sum_j w[j] v[j]` with the Gregory row `n` (`gregory_sum` of the
/// raw kernel).
fn gregory(n: usize, v: &[Vec<Complex>], integ: &Integrator) -> Vec<Complex> {
    let k = integ.k as usize;
    let mut out = vec![Complex::ZERO; v[0].len()];
    for j in 0..=n.max(k) {
        let w = integ.giw.at(n, j);
        if w != 0.0 {
            for q in 0..out.len() {
                out[q] += Complex::new(w, 0.0) * v[j][q];
            }
        }
    }
    out
}

/// One second-order self-energy diagram: the closed sector chain
/// `out --ann b--> sc --ann a--> sb --cre b--> sa --cre a--> out` with
/// the line `a` between the outer time and its inner vertex and the
/// line `b` between the first inner vertex and time zero.
pub(crate) struct CrossingDiagram<'a> {
    out: usize,
    sa: usize,
    sb: usize,
    sc: usize,
    op1: &'a DenseMat,
    op2: &'a DenseMat,
    op3: &'a DenseMat,
    op4: &'a DenseMat,
    /// `i^2 * stat_sign * (-1)` of the raw kernel.
    prefactor: Complex,
}

/// Every crossing self-energy diagram of `channels`, with the indices
/// of its two lines (`a` first, `b` second).
pub(crate) fn crossing_diagrams<'a>(
    hs: &'a HilbertSpace,
    channels: &'a [XcaChannel<'a>],
) -> Vec<(CrossingDiagram<'a>, usize, usize)> {
    let mut out = Vec::new();
    for sector in 0..hs.ns() {
        for (ia, a) in channels.iter().enumerate() {
            for (ib, b) in channels.iter().enumerate() {
                let Some((sc, op4)) = b.ann.block(hs, sector) else {
                    continue;
                };
                let Some((sb, op3)) = a.ann.block(hs, sc) else {
                    continue;
                };
                let Some((sa, op2)) = b.cre.block(hs, sb) else {
                    continue;
                };
                let Some((back, op1)) = a.cre.block(hs, sa) else {
                    continue;
                };
                if back != sector {
                    continue;
                }
                // backward-fermion factors, the fermion crossing, and
                // `i^2 * (-1) = 1`
                let mut stat = 1.0f64;
                if a.fermion && a.backward {
                    stat *= -1.0;
                }
                if b.fermion && b.backward {
                    stat *= -1.0;
                }
                if a.fermion && b.fermion {
                    stat *= -1.0;
                }
                out.push((
                    CrossingDiagram {
                        out: sector,
                        sa,
                        sb,
                        sc,
                        op1,
                        op2,
                        op3,
                        op4,
                        prefactor: Complex::new(stat, 0.0),
                    },
                    ia,
                    ib,
                ));
            }
        }
    }
    out
}

/// Reused storage of the factor tables of one diagram.
#[derive(Default)]
pub(crate) struct Workspace {
    /// `G_b(a) . op3 . G_c(b)` of one crossing diagram, `a + b <= ntau`.
    x: Vec<Complex>,
    /// `-gd_sign * G_d(i2) . op4 . G_c(d)` of one straddling diagram,
    /// `d <= i2`.
    p: Vec<Complex>,
    /// `G_b(c) . op3 . G_a(i1)` of one straddling diagram,
    /// `c + i1 <= ntau`.
    s: Vec<Complex>,
}

/// `op1 . x . op4` of a crossing diagram, `x` of shape `adim x cdim`.
fn close_chain(
    x: &[Complex],
    d: &CrossingDiagram,
    adim: usize,
    cdim: usize,
    sdim: usize,
) -> Vec<Complex> {
    left_op(
        d.op1,
        sdim,
        adim,
        &right_op(x, adim, cdim, d.op4, sdim),
        sdim,
    )
}

/// Add one crossing self-energy diagram with the lines `a` and `b`
/// into `pp_sigma[d.out].mat`: the nested integral of the raw-data
/// kernel,
/// `int_0^tau dtau1 b(tau1) G_a(tau - tau1) op2 int_0^tau1 dtau2
/// a(tau - tau2) G_b(tau1 - tau2) op3 G_c(tau2)` between `op1` and
/// `op4`, times `prefactor * dtau^2`; Gregory rows with a nested
/// sub-grid startup for the first `k` rows and the first `k`
/// intervals of every row.
#[allow(clippy::too_many_arguments)]
fn add_crossing_sigma(
    pp_g: &[PseudoGreen],
    d: &CrossingDiagram,
    a: &Line,
    b: &Line,
    ntau: usize,
    dtau: f64,
    kt: i64,
    integ: &Integrator,
    pp_sigma: &mut [PseudoGreen],
    ws: &mut Workspace,
) {
    let k = kt as usize;
    let (ga, gb, gc) = (&pp_g[d.sa], &pp_g[d.sb], &pp_g[d.sc]);
    let (adim, bdim, cdim, sdim) = (ga.size1, gb.size1, gc.size1, pp_sigma[d.out].size1);
    let (bc, ac, ss) = (bdim * cdim, adim * cdim, sdim * sdim);
    let n1 = ntau + 1;
    // G_b . op3 . G_c: the inner integrand without its line
    let kernel = |gb_l: &[Complex], gc_l: &[Complex]| {
        mat_mat(
            gb_l,
            bdim,
            bdim,
            &left_op(d.op3, bdim, cdim, gc_l, cdim),
            cdim,
        )
    };
    // the inner integrand on the grid, x[a][b] with a + b <= ntau
    ws.x.clear();
    ws.x.resize(n1 * n1 * bc, Complex::ZERO);
    for a_i in 0..=ntau {
        for b_i in 0..=ntau - a_i {
            let at = (a_i * n1 + b_i) * bc;
            let v = kernel(gb.mat.block(a_i), gc.mat.block(b_i));
            ws.x[at..at + bc].copy_from_slice(&v);
        }
    }
    let scale = d.prefactor * Complex::new(dtau * dtau, 0.0);
    let mut inner = vec![Complex::ZERO; bc];
    let mut integr_ac = vec![Complex::ZERO; ac];

    for m in 1..=ntau {
        if m < k {
            // nested startup: `k` intervals on (0, tau) for tau1 and on
            // (0, tau1) for tau2, every factor interpolated
            let dtau1 = m as f64 / k as f64;
            let mut f_ac: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; ac]; k + 1];
            for j in 1..=k {
                let tau1 = dtau1 * j as f64;
                let b_j = b.interp(0, tau1, integ);
                let dtau2 = tau1 / k as f64;
                let mut f_bc: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; bc]; k + 1];
                for l in 0..=k {
                    let tau2 = dtau2 * l as f64;
                    let a_l = a.interp(0, m as f64 - tau2, integ);
                    let gb_l = block_interp(gb, 0, tau1 - tau2, integ);
                    let gc_l = block_interp(gc, 0, tau2, integ);
                    f_bc[l] = kernel(&gb_l, &gc_l).iter().map(|v| a_l * *v).collect();
                }
                let bc_j: Vec<Complex> = gregory(k, &f_bc, integ)
                    .iter()
                    .map(|v| Complex::new(dtau2, 0.0) * *v)
                    .collect();
                let ga_j = block_interp(ga, 0, m as f64 - tau1, integ);
                f_ac[j] = mat_mat(
                    &ga_j,
                    adim,
                    adim,
                    &left_op(d.op2, adim, bdim, &bc_j, cdim),
                    cdim,
                )
                .iter()
                .map(|v| b_j * *v)
                .collect();
            }
            let integr = gregory(k, &f_ac, integ);
            let res = close_chain(&integr, d, adim, cdim, sdim);
            let blk = pp_sigma[d.out].mat.block_mut(m);
            for q in 0..ss {
                blk[q] += scale * Complex::new(dtau1, 0.0) * res[q];
            }
            continue;
        }
        integr_ac.fill(Complex::ZERO);
        for j in 1..=m {
            let w_j = integ.giw.at(m, j);
            if w_j == 0.0 {
                continue;
            }
            if j < k {
                // startup of the inner interval
                let dtau2 = j as f64 / k as f64;
                let mut f_bc: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; bc]; k + 1];
                for l in 0..=k {
                    let tau2 = dtau2 * l as f64;
                    let (first, off) = Line::window(m as f64 - tau2, ntau, k);
                    let a_l = a.interp(first, off, integ);
                    let gb_l = block_interp(gb, 0, j as f64 - tau2, integ);
                    let gc_l = block_interp(gc, 0, tau2, integ);
                    f_bc[l] = kernel(&gb_l, &gc_l).iter().map(|v| a_l * *v).collect();
                }
                for (slot, v) in inner.iter_mut().zip(gregory(k, &f_bc, integ)) {
                    *slot = Complex::new(dtau2, 0.0) * v;
                }
            } else {
                // Gregory row of the inner interval, over the table
                inner.fill(Complex::ZERO);
                for l in 0..=j {
                    let w_l = integ.giw.at(j, l);
                    if w_l == 0.0 {
                        continue;
                    }
                    let v = Complex::new(w_l, 0.0) * a.at(m - l);
                    let at = ((j - l) * n1 + l) * bc;
                    for q in 0..bc {
                        inner[q] += v * ws.x[at + q];
                    }
                }
            }
            let f = mat_mat(
                ga.mat.block(m - j),
                adim,
                adim,
                &left_op(d.op2, adim, bdim, &inner, cdim),
                cdim,
            );
            let v = Complex::new(w_j, 0.0) * b.at(j);
            for q in 0..ac {
                integr_ac[q] += v * f[q];
            }
        }
        let res = close_chain(&integr_ac, d, adim, cdim, sdim);
        let blk = pp_sigma[d.out].mat.block_mut(m);
        for q in 0..ss {
            blk[q] += scale * res[q];
        }
    }
}

/// One second-order single-particle Green's function diagram: the
/// circular chain `sa --cre hyb--> sb --ann vertex--> sc --ann hyb-->
/// sd --cre vertex--> sa`, the hybridization line straddling the
/// external times.
pub(crate) struct StraddleDiagram<'a> {
    vertex: usize,
    sa: usize,
    sb: usize,
    sc: usize,
    sd: usize,
    op1: &'a DenseMat,
    op2: &'a DenseMat,
    op3: &'a DenseMat,
    op4: &'a DenseMat,
    prefactor: f64,
    /// Statistics sign of the reflected closing propagator.
    gd_sign: f64,
}

/// Every straddling Green's function diagram of `channels` at the
/// measurement vertices `verts`, with the index of its line.
pub(crate) fn straddle_diagrams<'a>(
    hs: &'a HilbertSpace,
    channels: &'a [XcaChannel<'a>],
    verts: &[GfVertex],
) -> Vec<(StraddleDiagram<'a>, usize)> {
    let mut out = Vec::new();
    for (vi, vert) in verts.iter().enumerate() {
        for (ic, hyb) in channels.iter().enumerate() {
            for sa in 0..hs.ns() {
                let Some((sb, op3)) = hyb.cre.block(hs, sa) else {
                    continue;
                };
                let Some((sc, op2)) = hs.ops[vert.op_ann_fl].block(sb) else {
                    continue;
                };
                let Some((sd, op4)) = hyb.ann.block(hs, *sc) else {
                    continue;
                };
                let Some((back, op1)) = hs.ops[vert.op_cre_fl].block(sd) else {
                    continue;
                };
                if *back != sa {
                    continue;
                }
                let prefactor = if hyb.fermion { -1.0 } else { 1.0 };
                let gd_sign = if hyb.fermion {
                    if hyb.backward { -1.0 } else { 1.0 }
                } else {
                    hs.sectors[sd].sig.as_i64() as f64
                };
                out.push((
                    StraddleDiagram {
                        vertex: vi,
                        sa,
                        sb,
                        sc: *sc,
                        sd,
                        op1,
                        op2,
                        op3,
                        op4,
                        prefactor,
                        gd_sign,
                    },
                    ic,
                ));
            }
        }
    }
    out
}

/// Add one straddling Green's function diagram with the line `a` into
/// `out[d.vertex]`: the double integral of the raw-data kernel over
/// `tau1` in `(0, tau)` and `tau2` in `(tau, beta)`, times `prefactor
/// * dtau^2`; Gregory rows with a sub-grid startup of `k` intervals at
/// either end of the grid.
#[allow(clippy::too_many_arguments)]
fn add_straddle_gf(
    pp_g: &[PseudoGreen],
    d: &StraddleDiagram,
    a: &Line,
    ntau: usize,
    dtau: f64,
    kt: i64,
    integ: &Integrator,
    out: &mut [Vec<Complex>],
    ws: &mut Workspace,
) {
    let k = kt as usize;
    let (ga, gb, gc, gd) = (&pp_g[d.sa], &pp_g[d.sb], &pp_g[d.sc], &pp_g[d.sd]);
    let (adim, bdim, cdim, ddim) = (ga.size1, gb.size1, gc.size1, gd.size1);
    let (ba, dc, da) = (bdim * adim, ddim * cdim, ddim * adim);
    let n1 = ntau + 1;
    // -gd_sign * G_d(beta - tau2): the closing propagator in
    // reflected time
    let flip = Complex::new(-d.gd_sign, 0.0);
    let gd_flip =
        |i2: usize| -> Vec<Complex> { gd.mat.block(ntau - i2).iter().map(|v| flip * *v).collect() };
    // p[i2][d] = gd_flip(i2) . op4 . G_c(d)
    ws.p.clear();
    ws.p.resize(n1 * n1 * dc, Complex::ZERO);
    for i2 in 0..=ntau {
        let gdf = gd_flip(i2);
        for dd in 0..=i2 {
            let at = (i2 * n1 + dd) * dc;
            let v = mat_mat(
                &gdf,
                ddim,
                ddim,
                &left_op(d.op4, ddim, cdim, gc.mat.block(dd), cdim),
                cdim,
            );
            ws.p[at..at + dc].copy_from_slice(&v);
        }
    }
    // s[i1][c] = G_b(c) . op3 . G_a(i1)
    ws.s.clear();
    ws.s.resize(n1 * n1 * ba, Complex::ZERO);
    for i1 in 0..=ntau {
        for c in 0..=ntau - i1 {
            let at = (i1 * n1 + c) * ba;
            let v = mat_mat(
                gb.mat.block(c),
                bdim,
                bdim,
                &left_op(d.op3, bdim, adim, ga.mat.block(i1), adim),
                adim,
            );
            ws.s[at..at + ba].copy_from_slice(&v);
        }
    }
    let prod = |i2: usize, m: usize| -> &[Complex] {
        let at = (i2 * n1 + (i2 - m)) * dc;
        &ws.p[at..at + dc]
    };
    let side = |i1: usize, m: usize| -> &[Complex] {
        let at = (i1 * n1 + (m - i1)) * ba;
        &ws.s[at..at + ba]
    };
    // tr(x . op1) of a `ddim x adim` block
    let close = |x: &[Complex]| -> Complex {
        (0..ddim)
            .flat_map(|r| (0..adim).map(move |q| (r, q)))
            .fold(Complex::ZERO, |acc, (r, q)| {
                acc + x[r * adim + q] * d.op1.get(q, r)
            })
    };

    for m in 0..=ntau {
        let g = if m < k && m > 0 {
            // low-side startup: `k` intervals on (0, tau), Gregory
            // rows on (tau, beta)
            let dtau1 = m as f64 / k as f64;
            let mut integr_da = vec![Complex::ZERO; da];
            for i1 in 0..=k {
                let tau1 = dtau1 * i1 as f64;
                let mut integr_dc = vec![Complex::ZERO; dc];
                for i2 in m..=ntau {
                    let (first, off) = Line::window(ntau as f64 + tau1 - i2 as f64, ntau, k);
                    let lam = a.interp(first, off, integ);
                    let v = Complex::new(integ.giw.at(ntau - m, i2 - m), 0.0) * lam;
                    let x = prod(i2, m);
                    for q in 0..dc {
                        integr_dc[q] += v * x[q];
                    }
                }
                let gb_i = block_interp(gb, 0, m as f64 - tau1, integ);
                let ga_i = block_interp(ga, 0, tau1, integ);
                let t1 = mat_mat(
                    &right_op(&integr_dc, ddim, cdim, d.op2, bdim),
                    ddim,
                    bdim,
                    &gb_i,
                    bdim,
                );
                let t2 = mat_mat(
                    &right_op(&t1, ddim, bdim, d.op3, adim),
                    ddim,
                    adim,
                    &ga_i,
                    adim,
                );
                let w1 = integ.giw.at(k, i1);
                for q in 0..da {
                    integr_da[q] += Complex::new(w1, 0.0) * t2[q];
                }
            }
            Complex::new(-dtau1, 0.0) * close(&integr_da)
        } else if m > ntau - k && m < ntau {
            // high-side startup: Gregory rows on (0, tau), `k`
            // intervals on (tau, beta)
            let dtau2 = (ntau - m) as f64 / k as f64;
            let mut integr_da = vec![Complex::ZERO; da];
            for i2 in 0..=k {
                let tau2 = m as f64 + i2 as f64 * dtau2;
                let mut integr_ba = vec![Complex::ZERO; ba];
                for i1 in 0..=m {
                    let (first, off) = Line::window(ntau as f64 + i1 as f64 - tau2, ntau, k);
                    let lam = a.interp(first, off, integ);
                    let v = Complex::new(integ.giw.at(m, i1), 0.0) * lam;
                    let x = side(i1, m);
                    for q in 0..ba {
                        integr_ba[q] += v * x[q];
                    }
                }
                let gc_i = block_interp(gc, 0, tau2 - m as f64, integ);
                let (first, off) = Line::window(tau2, ntau, k);
                let nodes: Vec<Vec<Complex>> = (0..=k).map(|i| gd_flip(first + i)).collect();
                let u1 = mat_mat(
                    &nodes_interp(&nodes, off, integ),
                    ddim,
                    ddim,
                    &left_op(d.op4, ddim, cdim, &gc_i, cdim),
                    cdim,
                );
                let t2 = mat_mat(
                    &right_op(&u1, ddim, cdim, d.op2, bdim),
                    ddim,
                    bdim,
                    &integr_ba,
                    adim,
                );
                let w2 = integ.giw.at(k, i2);
                for q in 0..da {
                    integr_da[q] += Complex::new(w2, 0.0) * t2[q];
                }
            }
            Complex::new(-dtau2, 0.0) * close(&integr_da)
        } else if m >= k && m <= ntau - k {
            // Gregory rows on both intervals, over the tables
            let mut integr_da = vec![Complex::ZERO; da];
            for i1 in 0..=m {
                let mut integr_dc = vec![Complex::ZERO; dc];
                for i2 in m..=ntau {
                    let v =
                        Complex::new(integ.giw.at(ntau - m, i2 - m), 0.0) * a.at(ntau + i1 - i2);
                    let x = prod(i2, m);
                    for q in 0..dc {
                        integr_dc[q] += v * x[q];
                    }
                }
                let t2 = mat_mat(
                    &right_op(&integr_dc, ddim, cdim, d.op2, bdim),
                    ddim,
                    bdim,
                    side(i1, m),
                    adim,
                );
                let w1 = integ.giw.at(m, i1);
                for q in 0..da {
                    integr_da[q] += Complex::new(w1, 0.0) * t2[q];
                }
            }
            Complex::new(-1.0, 0.0) * close(&integr_da)
        } else {
            Complex::ZERO
        };
        out[d.vertex][m] += Complex::new(d.prefactor * dtau * dtau, 0.0) * g;
    }
}

/// The second-order self-energy of the XCA solver: every crossing
/// diagram on the raw hybridization, added into `pp_sigma`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_sigma_mat_raw(
    hs: &HilbertSpace,
    channels: &[XcaChannel],
    ntau: usize,
    dtau: f64,
    kt: i64,
    pp_g: &[PseudoGreen],
    integ: &Integrator,
    pp_sigma: &mut [PseudoGreen],
) {
    let lines: Vec<Line> = channels.iter().map(|c| Line::of_channel(c, ntau)).collect();
    let mut ws = Workspace::default();
    for (d, ia, ib) in crossing_diagrams(hs, channels) {
        add_crossing_sigma(
            pp_g, &d, &lines[ia], &lines[ib], ntau, dtau, kt, integ, pp_sigma, &mut ws,
        );
    }
}

/// The second-order single-particle Green's function of the XCA
/// solver: every straddling diagram on the raw hybridization, added
/// into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_gf_mat_raw(
    hs: &HilbertSpace,
    channels: &[XcaChannel],
    verts: &[GfVertex],
    ntau: usize,
    dtau: f64,
    kt: i64,
    pp_g: &[PseudoGreen],
    integ: &Integrator,
    out: &mut [Vec<Complex>],
) {
    let lines: Vec<Line> = channels.iter().map(|c| Line::of_channel(c, ntau)).collect();
    let mut ws = Workspace::default();
    for (d, ic) in straddle_diagrams(hs, channels, verts) {
        add_straddle_gf(pp_g, &d, &lines[ic], ntau, dtau, kt, integ, out, &mut ws);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamilton::LocalHamiltonian::{SingleBand, TwoBand};
    use crate::hilbert::{SectorClass, build};
    use crate::nca::{self, Hybridization};
    use crate::oca;
    use crate::xca::channel::channels;
    use kadanoffbaym::linalg::eigh;
    use kadanoffbaym::types::{Contour, ContourGreen, Sign};

    const BETA: f64 = 5.0;
    const KT: i64 = 5;

    /// One test system: Hilbert space, hybridization channels and
    /// atomic-limit pseudo-particle propagators on a Matsubara grid.
    struct Fx {
        hs: HilbertSpace,
        pp_ints: Vec<Hybridization<'static>>,
        pp_g: Vec<PseudoGreen>,
        ntau: usize,
    }

    /// Largest absolute difference and largest absolute value over
    /// the Matsubara blocks of two self-energies.
    fn sigma_dist_scale(a: &[PseudoGreen], b: &[PseudoGreen]) -> (f64, f64) {
        let (mut dist, mut scale) = (0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            let n2 = x.size1 * x.size1;
            for i in 0..=x.ntau {
                for q in 0..n2 {
                    let u = x.mat.block(i)[q];
                    let v = y.mat.block(i)[q];
                    dist = dist.max((u - v).abs());
                    scale = scale.max(v.abs());
                }
            }
        }
        (dist, scale)
    }

    /// Largest absolute difference and largest absolute value of two
    /// single-particle Green's functions.
    fn gf_dist_scale(a: &[Vec<Complex>], b: &[Vec<Complex>]) -> (f64, f64) {
        let (mut dist, mut scale) = (0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            for (u, v) in x.iter().zip(y) {
                dist = dist.max((*u - *v).abs());
                scale = scale.max(v.abs());
            }
        }
        (dist, scale)
    }

    /// The exact two-pole bath of the fixtures.
    fn bath(t: f64, amp: f64) -> f64 {
        let kf = |t: f64, w: f64| -(-w * t).exp() / (1.0 + (-BETA * w).exp());
        amp * kf(t, -1.2) + 0.5 * amp * kf(t, 0.8)
    }

    /// Channels and atomic-limit propagators of a Hubbard model with
    /// `norb` orbitals on the grid `ntau`: one forward and one backward
    /// channel per (orbital, spin) flavor, all on the same bath plus the
    /// perturbation `perturb(i)` of grid point `i` (mirrored onto the
    /// backward channels).
    fn fixture(norb: usize, ntau: usize, perturb: &dyn Fn(usize) -> f64) -> Fx {
        let hs = build(norb, SectorClass::SpinResolved);
        let contour = Contour::new(4, ntau as i64, 1, 1, 0.08, BETA);
        let dtau = BETA / ntau as f64;
        let amp = 0.09 + 0.03 * (norb as f64 - 1.0);
        let fwd = |i: usize| bath(dtau * i as f64, amp) + perturb(i);
        let mut deltas = Vec::new();
        let mut deltas_cc = Vec::new();
        for _ in 0..2 * norb {
            let mut d = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            let mut dc = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
            for i in 0..=ntau {
                d.mat.block_mut(i)[0] = Complex::new(fwd(i), 0.0);
                dc.mat.block_mut(i)[0] = Complex::new(-fwd(ntau - i), 0.0);
            }
            deltas.push(d);
            deltas_cc.push(dc);
        }
        let single = SingleBand {
            mu: 0.0,
            u: vec![1.5; 6],
            eps_up: vec![0.0; 6],
            eps_do: vec![0.0; 6],
        };
        let two = TwoBand {
            mu: 0.0,
            u: vec![2.0; 6],
            j: vec![0.4; 6],
            delta: vec![0.8; 6],
            bz: vec![0.0; 6],
        };
        let mut pp_g = Vec::new();
        for sec in 0..hs.ns() {
            let h0 = if norb == 1 {
                single.sector_block(&hs, sec, -1)
            } else {
                two.sector_block(&hs, sec, -1)
            };
            let dim = hs.sectors[sec].dim;
            let (evals, _) = eigh(&h0);
            let csec = Contour::new(4, ntau as i64, dim as i64, dim as i64, 0.08, BETA);
            let mut g = PseudoGreen::new(&csec, hs.sectors[sec].sig, Complex::ZERO);
            for m in 0..=ntau {
                for i in 0..dim {
                    let x = -(dtau * m as f64 * evals[i]).exp();
                    g.mat.block_mut(m)[i * dim + i] = Complex::new(x, 0.0);
                }
            }
            pp_g.push(g);
        }
        let mut pp_ints = Vec::new();
        let flavors: Vec<(usize, usize)> = (0..norb)
            .flat_map(|orb| [(orb, 0usize), (orb, 1)])
            .collect();
        for (ix, (orb, spin)) in flavors.iter().enumerate() {
            let ann = hs.flavor(*orb, *spin, false);
            let cre = hs.flavor(*orb, *spin, true);
            pp_ints.push(Hybridization {
                delta: Box::leak(Box::new(deltas[ix].clone())),
                op_cre_fl: cre,
                op_ann_fl: ann,
                fermion: true,
                backward: false,
            });
            pp_ints.push(Hybridization {
                delta: Box::leak(Box::new(deltas_cc[ix].clone())),
                op_cre_fl: ann,
                op_ann_fl: cre,
                fermion: true,
                backward: true,
            });
        }
        Fx {
            hs,
            pp_ints,
            pp_g,
            ntau,
        }
    }

    /// A perturbation of the first and last grid rows that alternates
    /// from row to row and decays away from the ends: the
    /// non-exponential structure no sum of exponentials follows.
    fn edge_oscillation(ntau: usize) -> impl Fn(usize) -> f64 {
        move |i: usize| {
            let edge = i.min(ntau - i);
            if edge < 16 {
                1.0e-2 * (-1.0f64).powi(i as i32) * (-(edge as f64) / 6.0).exp()
            } else {
                0.0
            }
        }
    }

    /// The test grids: the single-band scalar path and the two-band
    /// matrix path, the latter on the grids of the C++ references of
    /// the two- and three-band parity gates.
    const GRIDS: [(usize, usize); 3] = [(1, 96), (2, 64), (2, 40)];

    impl Fx {
        fn dtau(&self) -> f64 {
            BETA / self.ntau as f64
        }

        fn channels(&self) -> Vec<XcaChannel<'_>> {
            channels(&self.pp_ints, None)
        }

        /// Measurement vertices, one per orbital (spin up).
        fn verts(&self) -> Vec<GfVertex> {
            (0..self.hs.norb)
                .map(|orb| GfVertex {
                    op_ann_fl: self.hs.flavor(orb, 0, false),
                    op_cre_fl: self.hs.flavor(orb, 0, true),
                })
                .collect()
        }

        /// Zeroed self-energy buffers, one per sector.
        fn zero_sigma(&self) -> Vec<PseudoGreen> {
            self.hs
                .sectors
                .iter()
                .map(|s| {
                    let dim = s.dim as i64;
                    let c = Contour::new(4, self.ntau as i64, dim, dim, 0.08, BETA);
                    PseudoGreen::new(&c, s.sig, Complex::ZERO)
                })
                .collect()
        }

        /// The OCA part of the native self-energy.
        fn native_sigma(&self) -> Vec<PseudoGreen> {
            let integ = Integrator::new(KT);
            let mut out = self.zero_sigma();
            for d in oca::build_sigma_diagrams_oca(&self.hs, &self.pp_ints) {
                oca::add_sigma_mat_oca(&d, &self.pp_g, BETA, KT, &integ, &mut out);
            }
            out
        }

        /// The order-2 self-energy of the native solver, NCA + OCA.
        fn native_sigma_order2(&self) -> Vec<PseudoGreen> {
            let mut out = self.zero_sigma();
            nca::set_sigma_mat(&self.hs, &self.pp_g, &self.pp_ints, &mut out);
            let oca = self.native_sigma();
            for (g, o) in out.iter_mut().zip(&oca) {
                for i in 0..=self.ntau {
                    let add = o.mat.block(i).to_vec();
                    let blk = g.mat.block_mut(i);
                    for q in 0..blk.len() {
                        blk[q] += add[q];
                    }
                }
            }
            out
        }

        /// The OCA part of the native Green's function.
        fn native_gf(&self) -> Vec<Vec<Complex>> {
            let integ = Integrator::new(KT);
            let verts = self.verts();
            let mut out = vec![vec![Complex::ZERO; self.ntau + 1]; verts.len()];
            oca::add_gf_mat_oca(
                &self.hs,
                &self.pp_g,
                &verts,
                &self.pp_ints,
                None,
                BETA,
                KT,
                &integ,
                &mut out,
            );
            out
        }

        /// The order-2 Green's function of the native solver, NCA + OCA.
        fn native_gf_order2(&self) -> Vec<Vec<Complex>> {
            let verts = self.verts();
            let mut out = nca::gf_mat(&self.hs, &self.pp_g, &verts);
            let oca = self.native_gf();
            for (g, o) in out.iter_mut().zip(&oca) {
                for (x, y) in g.iter_mut().zip(o) {
                    *x += *y;
                }
            }
            out
        }

        /// The crossing diagrams on the raw hybridization.
        fn raw_sigma(&self) -> Vec<PseudoGreen> {
            let channels = self.channels();
            let integ = Integrator::new(KT);
            let mut out = self.zero_sigma();
            add_sigma_mat_raw(
                &self.hs,
                &channels,
                self.ntau,
                self.dtau(),
                KT,
                &self.pp_g,
                &integ,
                &mut out,
            );
            out
        }

        /// The straddling diagrams on the raw hybridization.
        fn raw_gf(&self) -> Vec<Vec<Complex>> {
            let channels = self.channels();
            let verts = self.verts();
            let integ = Integrator::new(KT);
            let mut out = vec![vec![Complex::ZERO; self.ntau + 1]; verts.len()];
            add_gf_mat_raw(
                &self.hs,
                &channels,
                &verts,
                self.ntau,
                self.dtau(),
                KT,
                &self.pp_g,
                &integ,
                &mut out,
            );
            out
        }

        /// The self-energy of the XCA solver of orders `1..=order`
        /// through the production entry point.
        fn xca_sigma(&self, order: usize) -> Vec<PseudoGreen> {
            let channels = self.channels();
            let fits = crate::xca::unused_fits(channels.len(), BETA);
            let integ = Integrator::new(KT);
            let grids = crate::xca::sigma::Grids {
                ntau: self.ntau,
                dtau: self.dtau(),
                pp_g: &self.pp_g,
            };
            let mut out = self.zero_sigma();
            crate::xca::sigma_matsubara(
                order, &self.hs, &channels, &fits, &grids, KT, &integ, &mut out,
            );
            out
        }

        /// The Green's function of the XCA solver of orders `1..=order`
        /// through the production entry point.
        fn xca_gf(&self, order: usize) -> Vec<Vec<Complex>> {
            let channels = self.channels();
            let fits = crate::xca::unused_fits(channels.len(), BETA);
            let integ = Integrator::new(KT);
            let grids = crate::xca::gf::Grids {
                ntau: self.ntau,
                dtau: self.dtau(),
                pp_g: &self.pp_g,
            };
            let verts = self.verts();
            let mut out = vec![vec![Complex::ZERO; self.ntau + 1]; verts.len()];
            crate::xca::gf_matsubara(
                order, &self.hs, &channels, &fits, &verts, &grids, KT, &integ, &mut out,
            );
            out
        }
    }

    /// The interpolation of a line over `k + 1` nodes is the Lagrange
    /// polynomial of its node values (the `poly_interpol` of the raw
    /// kernel), and its window follows the rule of the raw kernel.
    #[test]
    fn line_interpolation_reproduces_polynomials_and_windows_like_the_raw_kernel() {
        let integ = Integrator::new(KT);
        let k = KT as usize;
        let p = |x: f64| 1.0 + 2.0 * x - 0.5 * x * x + 0.25 * x.powi(3) - 0.1 * x.powi(4);
        let values: Vec<Complex> = (0..=k).map(|i| Complex::new(p(i as f64), 0.0)).collect();
        let line = Line { values };
        for x in [0.3f64, 1.7, 4.9] {
            let got = line.interp(0, x, &integ).re;
            assert!((got - p(x)).abs() < 1.0e-9, "x {x}: {got} against {}", p(x));
        }
        assert_eq!(Line::window(3.7, 20, k), (1, 2.7));
        assert_eq!(Line::window(0.2, 20, k), (0, 0.2));
        assert_eq!(Line::window(19.5, 20, k), (15, 4.5));
    }

    /// The crossing self-energy on the raw hybridization is the OCA
    /// part of the raw-data kernel, on an exact sum of exponentials and
    /// on a bath with non-exponential structure, scalar and matrix
    /// paths.
    #[test]
    fn raw_crossing_sigma_is_the_native_kernel() {
        for (norb, ntau) in GRIDS {
            for perturbed in [false, true] {
                let fx = if perturbed {
                    fixture(norb, ntau, &edge_oscillation(ntau))
                } else {
                    fixture(norb, ntau, &|_| 0.0)
                };
                let (dist, scale) = sigma_dist_scale(&fx.raw_sigma(), &fx.native_sigma());
                assert!(
                    dist <= 1.0e-12 * scale,
                    "norb {norb} ntau {ntau} perturbed {perturbed}: max deviation {dist:.3e} on scale {scale:.3e}"
                );
            }
        }
    }

    /// The straddling Green's function on the raw hybridization is the
    /// OCA part of the raw-data kernel, scalar and matrix paths.
    #[test]
    fn raw_straddle_gf_is_the_native_kernel() {
        for (norb, ntau) in GRIDS {
            for perturbed in [false, true] {
                let fx = if perturbed {
                    fixture(norb, ntau, &edge_oscillation(ntau))
                } else {
                    fixture(norb, ntau, &|_| 0.0)
                };
                let (dist, scale) = gf_dist_scale(&fx.raw_gf(), &fx.native_gf());
                assert!(
                    dist <= 1.0e-12 * scale,
                    "norb {norb} ntau {ntau} perturbed {perturbed}: max deviation {dist:.3e} on scale {scale:.3e}"
                );
            }
        }
    }

    /// Orders 1 and 2 of the XCA solver are the order-2 native solver
    /// itself, whatever the bath: the solver needs no fit for them.
    #[test]
    fn order2_of_the_xca_solver_is_the_native_order2() {
        for (norb, ntau) in GRIDS {
            let fx = fixture(norb, ntau, &edge_oscillation(ntau));
            let (dist, scale) = sigma_dist_scale(&fx.xca_sigma(2), &fx.native_sigma_order2());
            assert!(
                dist <= 1.0e-12 * scale,
                "Sigma norb {norb} ntau {ntau}: max deviation {dist:.3e} on scale {scale:.3e}"
            );
            let (dist, scale) = gf_dist_scale(&fx.xca_gf(2), &fx.native_gf_order2());
            assert!(
                dist <= 1.0e-12 * scale,
                "G norb {norb} ntau {ntau}: max deviation {dist:.3e} on scale {scale:.3e}"
            );
        }
    }

    /// With a boson bath attached (the Holstein channels) the second
    /// order on the raw hybridization is still the native kernel.
    #[test]
    fn raw_second_order_is_the_native_kernel_with_a_boson_line() {
        let ntau = 96;
        let fx = fixture(1, ntau, &|_| 0.0);
        // Holstein bath: free phonon at omega = 1, coupling g = 0.3
        let mut d0 = crate::boson::green_from_eps_phonon(4, ntau, BETA, 0.02, 1.0);
        let gvec = vec![0.3; 4 + 2];
        crate::boson::scale_phonon(&mut d0, &gvec);
        let contour = Contour::new(4, ntau as i64, 1, 1, 0.08, BETA);
        let mut d0_cc = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
        crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
        let bath = nca::BosonBath {
            d0,
            d0_cc,
            blocks: crate::boson::docc_blocks(&fx.hs),
        };
        let channels = channels(&fx.pp_ints, Some(&bath));
        assert_eq!(channels.len(), 6, "4 fermion + 2 boson channels");
        let integ = Integrator::new(KT);

        let mut got = fx.zero_sigma();
        add_sigma_mat_raw(
            &fx.hs,
            &channels,
            ntau,
            fx.dtau(),
            KT,
            &fx.pp_g,
            &integ,
            &mut got,
        );
        let native_channels = oca::channels_with_bath(&fx.pp_ints, Some(&bath));
        let mut want = fx.zero_sigma();
        for d in oca::build_sigma_diagrams_oca_channels(&fx.hs, &native_channels) {
            oca::add_sigma_mat_oca(&d, &fx.pp_g, BETA, KT, &integ, &mut want);
        }
        let (dist, scale) = sigma_dist_scale(&got, &want);
        assert!(
            dist <= 1.0e-12 * scale,
            "Sigma with a boson line: max deviation {dist:.3e} on scale {scale:.3e}"
        );

        let verts = fx.verts();
        let mut got = vec![vec![Complex::ZERO; ntau + 1]; verts.len()];
        add_gf_mat_raw(
            &fx.hs,
            &channels,
            &verts,
            ntau,
            fx.dtau(),
            KT,
            &fx.pp_g,
            &integ,
            &mut got,
        );
        let mut want = vec![vec![Complex::ZERO; ntau + 1]; verts.len()];
        oca::add_gf_mat_oca(
            &fx.hs,
            &fx.pp_g,
            &verts,
            &fx.pp_ints,
            Some(&bath),
            BETA,
            KT,
            &integ,
            &mut want,
        );
        let (dist, scale) = gf_dist_scale(&got, &want);
        assert!(
            dist <= 1.0e-12 * scale,
            "G with a boson line: max deviation {dist:.3e} on scale {scale:.3e}"
        );
    }
}
