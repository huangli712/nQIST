// Project : nQIST (real-time XCA)
// File    : tests/units/xca/recursion.rs
// Purpose : test-only reference of the general-order chain
//           evaluator: one skeleton integrated by a direct nested
//           quadrature over the contour blocks of one output entry
//           (scalar blocks).
//
//           The arc, its contour-ordered reads and the phase that
//           assembles a cut into the component are those of `arc.rs`;
//           the recursion reads the kernels point by point.
//
//           Quadrature. On the real axis every vertex is integrated
//           by `crate::quad::poly_integral_scalar`, the rule the chain
//           evaluator nests. On the Matsubara axis the
//           contour-ordered function jumps across the diagonal (`i
//           G^M(0+)` against `i xi G^M(beta)`), so no stencil may read
//           past the upper limit; the start-up of the reference
//           families is copied instead, and nothing leaves the
//           integration triangle:
//             p >= k     plain Gregory over the nodes `0..=p`
//             0 < p < k, a product `a(p-x) b(x)` (no nested
//                         integral behind the vertex and no partner
//                         of it on the axis beyond the upper limit):
//                         the boundary-convolution weights of
//                         KadanoffBaym (the warm-up rows of
//                         `crate::quad::lowside_scalar`)
//             otherwise  the fine sub-grid of the reference's fully
//                         imaginary family (`crate::quad::sigma_mat_core`):
//                         `k+1` points on `[0, p]`, every factor
//                         interpolated (degree `k`) from the coarse
//                         nodes, the warm-up Gregory row `k`
//           A read at a fractional imaginary coordinate interpolates
//           the nodes `0..=k` when the component depends on the
//           vertex's own coordinate or on its distance to a point
//           inside the first `k` steps, and the `k+1` coarse nodes
//           centred on the argument otherwise.
//
//           The nested integrals are memoized by the position of the
//           vertex and of the outer vertices the integral reads (the
//           next vertex and the far ends of the bath lines that start
//           at the vertices behind it): the same integral is asked for
//           by every position of the vertices beyond it, which would
//           otherwise make the cost grow as `n^(2N-1)` for `N`
//           internal vertices instead of `n^N`.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{ContourGreen, PseudoGreen};
use kadanoffbaym::weights::Integrator;
use std::collections::HashMap;

use super::arc::{
    Arc, Chain, Pt, Seg, arc_of, assemble, assignments, cut_phase, green_arc, read_loop_pt, read_pt,
};
use super::{gtr, gtr_c, les_c, les_pp, tv_c, tv_pp, vt_c, vt_pp};
use crate::quad::{gregory_scalar, poly_integral_scalar, poly_interpol_scalar};

use super::arc::op;
pub(crate) use super::arc::{Chain as RefSkeleton, CutValue};

/// A vertex position on the arc: a grid point or, inside the
/// imaginary block, a fractional coordinate of the start-up sub-grid
/// (grid units from the start of the block).
#[derive(Clone, Copy, Debug)]
enum Pos {
    Pt(Pt),
    Fr(f64),
}

fn seg(p: Pos) -> Seg {
    match p {
        Pos::Pt(pt) => pt.seg,
        Pos::Fr(_) => Seg::I,
    }
}

fn time(p: Pos) -> i64 {
    match p {
        Pos::Pt(pt) => pt.x,
        Pos::Fr(_) => unreachable!("a real vertex sits on a grid point"),
    }
}

/// The memo key of a position: the block and the time of a grid
/// point, the bits of a fractional coordinate.
fn key_pos(p: Pos) -> (u8, i64) {
    match p {
        Pos::Pt(pt) => (pt.seg as u8 + 1, pt.x),
        Pos::Fr(x) => (0, x.to_bits() as i64),
    }
}

/// The contour-ordered function `X(b, a)` of one propagator or bath
/// line from its stored components, the first argument being `b`
/// (`mat` is its Matsubara table). A fractional position is read by
/// interpolating the component along the imaginary axis (degree `k`).
#[allow(clippy::too_many_arguments)]
fn read<G>(
    g: &G,
    mat: &[Complex],
    ntau: i64,
    a: Pos,
    b: Pos,
    integ: &Integrator,
    f_gtr: fn(&G, i64, i64) -> Complex,
    f_vt: fn(&G, i64, i64) -> Complex,
    f_les: fn(&G, i64, i64) -> Complex,
    f_tv: fn(&G, i64, i64) -> Complex,
) -> Complex {
    if let (Pos::Pt(pa), Pos::Pt(pb)) = (a, b) {
        return read_pt(g, mat, pa, pb, f_gtr, f_vt, f_les, f_tv);
    }
    let k = integ.k as i64;
    // imaginary coordinate of a position (grid units)
    let tau = |p: Pos| match p {
        Pos::Fr(x) => x,
        Pos::Pt(pt) => {
            debug_assert_eq!(pt.seg, Seg::I);
            pt.x as f64
        }
    };
    // a component that depends on the imaginary coordinate of one
    // argument only: interpolated on the nodes `0..=k`
    let own = |p: Pos, at: &dyn Fn(i64) -> Complex| match p {
        Pos::Fr(x) => {
            let tab: Vec<Complex> = (0..=k).map(at).collect();
            poly_interpol_scalar(&tab, x, integ)
        }
        Pos::Pt(_) => unreachable!("two grid points are read directly"),
    };
    match (seg(a), seg(b)) {
        (Seg::L, Seg::I) => own(b, &|q| f_vt(g, q, time(a))),
        (Seg::I, Seg::I) => {
            // the distance of two sub-grid points may carry a rounding
            // residue of the wrong sign: `b` never precedes `a`
            let d = (tau(b) - tau(a)).max(0.0);
            debug_assert!(tau(b) - tau(a) > -1.0e-9);
            let val = if tau(b) < k as f64 {
                poly_interpol_scalar(&mat[..(k + 1) as usize], d, integ)
            } else {
                // the k + 1 coarse nodes centred on the argument
                let mut i1 = (d.floor() as i64 - k / 2).max(0);
                if i1 > ntau - k {
                    i1 = ntau - k;
                }
                poly_interpol_scalar(&mat[i1 as usize..], d - i1 as f64, integ)
            };
            Complex::I * val
        }
        (Seg::I, Seg::R) => own(a, &|q| f_tv(g, time(b), q)),
        _ => unreachable!("the chain follows the contour order"),
    }
}

/// The contour-ordered function `X(b, a)` between two positions of
/// the arc of a loop, `a` in the block `ba` and `b` in the block `bb`
/// (`sign` the statistics of `g`, `mat` its Matsubara table of `ntau`
/// intervals). A loop
/// runs around the whole contour and visits the real and the
/// imaginary branch twice: of two real points the one with the
/// smaller time comes first, whatever their branches (the pair takes
/// the greater or the lesser component); an imaginary point of the
/// block behind the wrap comes first, and the pair is read on the
/// Matsubara table at the distance complement to `beta`. The reads
/// are those of [`read`] otherwise.
#[allow(clippy::too_many_arguments)]
fn read_loop<G>(
    g: &G,
    mat: &[Complex],
    ntau: i64,
    sign: f64,
    arc: &Arc,
    ba: usize,
    a: Pos,
    bb: usize,
    b: Pos,
    integ: &Integrator,
    f_gtr: fn(&G, i64, i64) -> Complex,
    f_vt: fn(&G, i64, i64) -> Complex,
    f_les: fn(&G, i64, i64) -> Complex,
    f_tv: fn(&G, i64, i64) -> Complex,
) -> Complex {
    let k = integ.k as i64;
    if let (Pos::Pt(pa), Pos::Pt(pb)) = (a, b) {
        return read_loop_pt(
            g, mat, ntau, sign, arc, ba, pa, bb, pb, f_gtr, f_vt, f_les, f_tv,
        );
    }
    // the imaginary coordinate of a position, absolute on the axis
    let tau = |blk: usize, p: Pos| match p {
        Pos::Fr(x) => arc.pts[arc.seg_start[blk]].x as f64 + x,
        Pos::Pt(pt) => pt.x as f64,
    };
    // a component that depends on the imaginary coordinate of one
    // argument only: interpolated (degree `k`) on the `k + 1` nodes
    // from the start of its block, moved back along the axis when the
    // block is shorter than that (it ends the axis)
    let own = |blk: usize, p: Pos, at: &dyn Fn(i64) -> Complex| match p {
        Pos::Fr(x) => {
            let x0 = arc.pts[arc.seg_start[blk]].x;
            let start = if x0 + k > ntau { ntau - k } else { x0 };
            let tab: Vec<Complex> = (0..=k).map(|q| at(start + q)).collect();
            poly_interpol_scalar(&tab, (x0 as f64 + x) - start as f64, integ)
        }
        Pos::Pt(_) => unreachable!("two grid points are read directly"),
    };
    match (seg(a), seg(b)) {
        (Seg::L, Seg::I) | (Seg::R, Seg::I) => own(bb, b, &|q| f_vt(g, q, time(a))),
        (Seg::I, Seg::L) | (Seg::I, Seg::R) => own(ba, a, &|q| f_tv(g, time(b), q)),
        (Seg::I, Seg::I) => {
            // the distance of `b` from `a` around the Matsubara
            // circle: `b` lies behind `a` when the start-up stencil of
            // a block extends past the block of `b` (the extension
            // continues the function periodically) and when a line runs
            // back across the cut of a loop, at a common point too; a
            // rounding residue of the wrong sign is not a wrap
            let d = tau(bb, b) - tau(ba, a);
            let around = if ba == bb { d < -0.5 } else { ba > bb };
            let (wrap, d) = if around {
                (true, d + ntau as f64)
            } else {
                (false, d.max(0.0))
            };
            let val = if !wrap && ba == bb && tau(bb, b) < k as f64 {
                poly_interpol_scalar(&mat[..(k + 1) as usize], d, integ)
            } else {
                // the k + 1 coarse nodes centred on the argument
                let mut i1 = (d.floor() as i64 - k / 2).max(0);
                if i1 > ntau - k {
                    i1 = ntau - k;
                }
                poly_interpol_scalar(&mat[i1 as usize..], d - i1 as f64, integ)
            };
            if wrap {
                Complex::new(sign, 0.0) * Complex::I * val
            } else {
                Complex::I * val
            }
        }
        _ => unreachable!("the chain follows the contour order"),
    }
}

struct Walker<'a> {
    sk: &'a Chain<'a>,
    arc: &'a Arc,
    /// Block of every vertex `v_0..=v_N` for the cut being walked.
    seg_of: Vec<usize>,
    /// Position of every vertex; the internal ones are set by the
    /// recursion.
    pos: Vec<Pos>,
    integ: &'a Integrator,
    /// The outer vertices the integral over `v_1..=v_k` reads, per
    /// level: `v_{k+1}` and the far ends of the bath lines that start
    /// at `v_1..=v_k`.
    dep: Vec<Vec<usize>>,
    /// The ordered integrals over `v_1..=v_k` by position of `v_k` and
    /// of the outer vertices they read: the same integral is asked for
    /// by every position of the vertices beyond it.
    memo: Vec<HashMap<Vec<(u8, i64)>, Complex>>,
    /// The pinned vertex of a Green's function loop, `v_p`: it sits at
    /// a fixed point and the chain restarts behind it; `None` for a
    /// self-energy skeleton.
    pin: Option<usize>,
    /// The block the first stretch of the chain ends in.
    pcut: usize,
}

impl<'a> Walker<'a> {
    fn read_pp(&self, g: &'a PseudoGreen, ba: usize, a: Pos, bb: usize, b: Pos) -> Complex {
        if self.pin.is_none() {
            return read(
                g,
                g.mat.raw(),
                g.ntau as i64,
                a,
                b,
                self.integ,
                gtr,
                vt_pp,
                les_pp,
                tv_pp,
            );
        }
        read_loop(
            g,
            g.mat.raw(),
            g.ntau as i64,
            g.sign.as_i64() as f64,
            self.arc,
            ba,
            a,
            bb,
            b,
            self.integ,
            gtr,
            vt_pp,
            les_pp,
            tv_pp,
        )
    }

    fn read_c(&self, g: &'a ContourGreen, ba: usize, a: Pos, bb: usize, b: Pos) -> Complex {
        if self.pin.is_none() {
            return read(
                g,
                g.mat.raw(),
                g.ntau as i64,
                a,
                b,
                self.integ,
                gtr_c,
                vt_c,
                les_c,
                tv_c,
            );
        }
        read_loop(
            g,
            g.mat.raw(),
            g.ntau as i64,
            g.sign.as_i64() as f64,
            self.arc,
            ba,
            a,
            bb,
            b,
            self.integ,
            gtr_c,
            vt_c,
            les_c,
            tv_c,
        )
    }

    /// The block of `v_k`.
    fn blk(&self, k: usize) -> usize {
        self.seg_of[k]
    }

    /// The block of `v_k` seen as the later end of a read: the pinned
    /// vertex closes the first stretch of the chain.
    fn blk_to(&self, k: usize) -> usize {
        if Some(k) == self.pin {
            self.pcut
        } else {
            self.seg_of[k]
        }
    }

    /// Whether `v_k` sits at a fixed point: the base, the pinned
    /// vertex or the top.
    fn is_pin(&self, k: usize) -> bool {
        k == 0 || Some(k) == self.pin || k == self.sk.gs.len()
    }

    /// The fixed vertex the stretch of `v_k` starts from.
    fn base(&self, k: usize) -> usize {
        self.pin.filter(|p| *p < k).unwrap_or(0)
    }

    /// The factors completed once `v_k` sits on `x`: its operator, the
    /// propagator to `v_{k+1}` (and the one from the base of its
    /// stretch when `v_k` is the first vertex behind it) and the bath
    /// lines that join it to another vertex. With `skip_join` the
    /// factors that join `v_k` to `v_{k+1}` are left out: the product
    /// form of the Matsubara start-up takes them separately.
    fn factors(&self, k: usize, x: Pos, skip_join: bool) -> Complex {
        let b = self.base(k);
        let mut v = op(self.sk, k);
        if !skip_join {
            v *= self.read_pp(
                self.sk.gs[k],
                self.blk(k),
                x,
                self.blk_to(k + 1),
                self.pos[k + 1],
            );
        }
        if k == b + 1 {
            v *= self.read_pp(self.sk.gs[b], self.blk(b), self.pos[b], self.blk(k), x);
        }
        for &(s, e, d) in &self.sk.lines {
            if s < e || self.is_pin(e) {
                // the line runs forward in the chain, or ends on a
                // fixed vertex: its factor sits at the start
                if s == k && !(skip_join && e == k + 1) {
                    v *= self.read_c(d, self.blk(k), x, self.blk_to(e), self.pos[e]);
                }
                // a line that starts at a fixed vertex rides on its own end
                if s < e && self.is_pin(s) && e == k {
                    v *= self.read_c(d, self.blk(s), self.pos[s], self.blk_to(e), x);
                }
            } else if e == k {
                // the line runs back across the cut of a loop: its
                // factor sits at the end and reads the start
                v *= self.read_c(d, self.blk(s), self.pos[s], self.blk(k), x);
            }
        }
        v
    }

    /// The ordered integral over `v_1..=v_{k-1}` (grid units) behind
    /// `v_k` sitting on `x`: up to `x` itself when `v_{k-1}` shares
    /// its block, over the whole block of `v_{k-1}` otherwise. Behind
    /// the pinned vertex of a loop lies the first stretch of the
    /// chain, integrated up to the pinned point inside the vertices of
    /// the second stretch placed so far.
    fn inner(&mut self, k: usize, x: Pos) -> Complex {
        if k == self.base(k) + 1 {
            if let Some(p) = self.pin.filter(|p| *p + 1 == k && *p >= 2) {
                let last = self.arc.pts[self.arc.seg_end[self.blk(p - 1)]];
                return self.phi(p - 1, Pos::Pt(last));
            }
            return Complex::ONE;
        }
        let sp = self.seg_of[k - 1];
        let up = if sp == self.seg_of[k] {
            x
        } else {
            Pos::Pt(self.arc.pts[self.arc.seg_end[sp]])
        };
        self.phi(k - 1, up)
    }

    /// The integrand of the `v_k` integral at `x`.
    fn integrand(&mut self, k: usize, x: Pos) -> Complex {
        self.pos[k] = x;
        self.factors(k, x, false) * self.inner(k, x)
    }

    /// The ordered integral over `v_1..=v_k` (grid units), with `v_k`
    /// running from the start of its block up to `x`.
    fn phi(&mut self, k: usize, x: Pos) -> Complex {
        let mut key = Vec::with_capacity(self.dep[k].len() + 1);
        key.push(key_pos(x));
        for &e in &self.dep[k] {
            key.push(key_pos(self.pos[e]));
        }
        if let Some(v) = self.memo[k].get(&key) {
            return *v;
        }
        let v = match x {
            Pos::Pt(pt) if pt.seg != Seg::I => *self.walk_real(k, pt).last().unwrap(),
            _ => self.imag(k, x),
        };
        self.memo[k].insert(key, v);
        v
    }

    /// The ordered integrals over `v_1..=v_k` (grid units) up to
    /// every grid point of the real block of `v_k`, from its start up
    /// to `hi`.
    fn walk_real(&mut self, k: usize, hi: Pt) -> Vec<Complex> {
        let s = self.seg_of[k];
        let start = self.arc.seg_start[s];
        let send = self.arc.seg_end[s];
        let hi = start + (hi.x - self.arc.pts[start].x).unsigned_abs() as usize;
        let kk = self.integ.k as usize;
        // the short-interval stencils read the k nodes past the
        // interval: the integrand is filled up to there
        let ext = (hi + kk).min(send);
        let len = (ext + 1 - start).max(kk + 1);
        let mut arr = vec![Complex::ZERO; len];
        for p in start..=ext {
            arr[p - start] = self.integrand(k, Pos::Pt(self.arc.pts[p]));
        }
        (start..=hi)
            .map(|p| poly_integral_scalar(&arr, 0, p - start, self.integ))
            .collect()
    }

    /// The ordered integral over `v_1..=v_k` (grid units) inside the
    /// imaginary block, with `v_k` running from the start of the block
    /// up to `x`: the grid units from the start of the block for a
    /// fractional position of the start-up sub-grid, the absolute
    /// coordinate of a grid point.
    fn imag(&mut self, k: usize, x: Pos) -> Complex {
        let s = self.seg_of[k];
        let start = self.arc.seg_start[s];
        let kk = self.integ.k as usize;
        // the upper limit counts from the start of the block
        let x0 = self.arc.pts[start].x;
        let p = match x {
            Pos::Fr(y) => y,
            Pos::Pt(pt) => (pt.x - x0) as f64,
        };
        if p == 0.0 {
            return Complex::ZERO;
        }
        if p >= kk as f64 {
            // plain Gregory over the coarse nodes `0..=p`
            let mut f = vec![Complex::ZERO; p as usize + 1];
            for (q, slot) in f.iter_mut().enumerate() {
                *slot = self.integrand(k, Pos::Pt(self.arc.pts[start + q]));
            }
            return gregory_scalar(p as usize, &f, self.integ);
        }
        // the product form `a(p-x) b(x)`: no nested integral behind
        // `v_k` and no partner of `v_k` on the axis beyond the upper
        // limit (such a factor would be read past the diagonal), and
        // `v_{k+1}` in the block of `v_k`: the propagator to it is a
        // function of the distance to the upper limit then. A vertex
        // of a later block makes the upper limit the end of the block;
        // when that lies inside the start-up rows the propagator to it
        // is not of this form, and the sub-grid below is used. The `k`
        // nodes from the start of the block must lie on the axis: a
        // block that ends the axis and is shorter than that takes the
        // sub-grid below as well.
        let nested = k > self.base(k) + 1 && self.seg_of[k - 1] == s;
        let far = (k + 2..=self.sk.gs.len()).any(|e| seg(self.pos[e]) == Seg::I);
        let on_axis = x0 + kk as i64 <= self.sk.gs[0].ntau as i64;
        if !nested && !far && p.fract() == 0.0 && self.blk_to(k + 1) == s && on_axis {
            // product form `a(p - x) b(x)`: the boundary-convolution
            // weights of KadanoffBaym
            let grid = |x: i64| {
                Pos::Pt(Pt {
                    seg: Seg::I,
                    x: x0 + x,
                })
            };
            let mut b = vec![Complex::ZERO; kk + 1];
            for (m, slot) in b.iter_mut().enumerate() {
                self.pos[k] = grid(m as i64);
                let at_m = grid(m as i64);
                *slot = self.factors(k, at_m, true) * self.inner(k, at_m);
            }
            let mut out = Complex::ZERO;
            for l in 0..=kk {
                let mut a = self.read_pp(self.sk.gs[k], s, grid(0), s, grid(l as i64));
                for &(s2, e, d) in &self.sk.lines {
                    if s2 == k && e == k + 1 {
                        a *= self.read_c(d, s, grid(0), s, grid(l as i64));
                    }
                }
                for m in 0..=kk {
                    let w = self.integ.bcw.at(p as usize, l, m);
                    if w != 0.0 {
                        out += Complex::new(w, 0.0) * (a * b[m]);
                    }
                }
            }
            return out;
        }
        // the fine sub-grid: k + 1 points on `[0, p]`
        let step = p / kk as f64;
        let mut f = vec![Complex::ZERO; kk + 1];
        for (l, slot) in f.iter_mut().enumerate() {
            *slot = self.integrand(k, Pos::Fr(l as f64 * step));
        }
        gregory_scalar(kk, &f, self.integ) * Complex::new(step, 0.0)
    }
}

/// The direct arc of one output entry of the skeleton, cut by cut
/// (`only` keeps a single block assignment of the internal vertices).
fn cuts(sk: &Chain, arc: &Arc, integ: &Integrator, only: Option<[usize; 3]>) -> Vec<CutValue> {
    let n = sk.gs.len();
    let mut out = Vec::new();
    if n == 1 {
        if only.is_some_and(|c| c != [0; 3]) {
            return out;
        }
        // order 1: no internal vertex
        let (a, b) = (Pos::Pt(arc.pts[0]), Pos::Pt(arc.pts[arc.pts.len() - 1]));
        let mut v = op(sk, 0)
            * op(sk, 1)
            * read(
                sk.gs[0],
                sk.gs[0].mat.raw(),
                sk.gs[0].ntau as i64,
                a,
                b,
                integ,
                gtr,
                vt_pp,
                les_pp,
                tv_pp,
            );
        for &(_, _, d) in &sk.lines {
            v *= read(
                d,
                d.mat.raw(),
                d.ntau as i64,
                a,
                b,
                integ,
                gtr_c,
                vt_c,
                les_c,
                tv_c,
            );
        }
        out.push(CutValue {
            cut: [0; 3],
            value: v,
        });
        return out;
    }
    // the block counts of the arc, each in the slot of its block
    let three = |cut: &[usize]| {
        let mut out = [0usize; 3];
        for (b, &c) in cut.iter().enumerate() {
            out[b] = c;
        }
        out
    };
    let keep = |cut: &[usize]| only.map_or(true, |c| three(cut) == c);
    walk(sk, arc, None, integ, &keep)
        .into_iter()
        .map(|(cut, value)| CutValue {
            cut: three(&cut),
            value,
        })
        .collect()
}

/// One skeleton on one arc, cut by cut: the block counts of every
/// block and the ordered integral (grid units, no phase, no measure).
/// `pin` is the pinned vertex of a Green's function loop with the
/// block the first stretch of the chain ends in: the vertices before
/// it lie in the blocks up to that one, the vertices behind it in the
/// later ones. `keep` selects the cuts.
fn walk(
    sk: &Chain,
    arc: &Arc,
    pin: Option<(usize, usize)>,
    integ: &Integrator,
    keep: &dyn Fn(&[usize]) -> bool,
) -> Vec<(Vec<usize>, Complex)> {
    let n = sk.gs.len();
    let nseg = arc.n_blocks();
    let (pin, pb) = pin.map_or((None, nseg - 1), |(p, b)| (Some(p), b));
    // the integrated vertices before the pinned one, `v_1..=v_a`, and
    // the ones behind it
    let na = pin.map_or(n - 1, |p| p - 1);
    let nb = pin.map_or(0, |p| n - 1 - p);
    let mut out = Vec::new();
    for idx_a in assignments(na, pb + 1) {
        for idx_b in assignments(nb, nseg - 1 - pb) {
            // the block of every integrated vertex: the first stretch
            // from the first block on, the second one behind the block
            // the pinned vertex closes
            let blocks: Vec<usize> = idx_a
                .iter()
                .copied()
                .chain(idx_b.iter().map(|&b| pb + 1 + b))
                .collect();
            let mut cut = vec![0usize; nseg];
            for &b in &blocks {
                cut[b] += 1;
            }
            if !keep(&cut) {
                continue;
            }
            let at = |b: usize| Pos::Pt(arc.pts[arc.seg_start[b]]);
            let mut seg_of = vec![0usize; n + 1];
            let mut pos = vec![Pos::Pt(arc.pts[0]); n + 1];
            let first = pin.map_or(1, |p| p + 1);
            for (k, &b) in (1..=na).zip(&blocks[..na]) {
                seg_of[k] = b;
                pos[k] = at(b);
            }
            for (k, &b) in (first..n).zip(&blocks[na..]) {
                seg_of[k] = b;
                pos[k] = at(b);
            }
            if let Some(p) = pin {
                // the pinned vertex: the last point of the first
                // stretch, seen from behind as the first one of the second
                seg_of[p] = pb + 1;
                pos[p] = at(pb + 1);
            }
            // the top is the last point of the arc
            seg_of[n] = nseg - 1;
            pos[n] = Pos::Pt(arc.pts[arc.pts.len() - 1]);
            // the outer vertices every level reads
            let mut dep = vec![Vec::new(); n + 1];
            for k in 1..n {
                if Some(k) == pin {
                    continue;
                }
                let mut d = vec![k + 1];
                for &(s, e, _) in &sk.lines {
                    let (lo, hi) = if s < e { (s, e) } else { (e, s) };
                    if lo <= k && hi > k && !d.contains(&hi) {
                        d.push(hi);
                    }
                }
                d.sort_unstable();
                dep[k] = d;
            }
            let mut walker = Walker {
                sk,
                arc,
                seg_of,
                pos,
                integ,
                dep,
                memo: vec![HashMap::new(); n + 1],
                pin,
                pcut: pb,
            };
            let mut value = op(sk, 0) * op(sk, n);
            if let Some(p) = pin {
                value *= op(sk, p);
                // a stretch without an integrated vertex: its
                // propagator is read directly
                if p == 1 {
                    value *= walker.read_pp(sk.gs[0], 0, walker.pos[0], pb + 1, walker.pos[1]);
                }
                if p == n - 1 {
                    value *= walker.read_pp(
                        sk.gs[n - 1],
                        pb + 1,
                        walker.pos[p],
                        nseg - 1,
                        walker.pos[n],
                    );
                }
            }
            // the outermost vertex runs to the end of its own block (the
            // top, or the pinned vertex when it shares it)
            let outer = match pin {
                Some(p) if p == n - 1 => p - 1,
                _ => n - 1,
            };
            if outer >= 1 {
                let hi = Pos::Pt(arc.pts[arc.seg_end[walker.seg_of[outer]]]);
                value *= walker.phi(outer, hi);
            }
            out.push((cut, value));
        }
    }
    out
}

/// One entry of a Green's function loop of the skeleton `sk`, whose
/// vertex annihilation is `v_p`, cut by cut: the block counts and the
/// ordered integral (grid units, no measure, no phase). The arguments
/// are those of [`green_arc`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn green_cuts(
    sk: &Chain,
    p: usize,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    integ: &Integrator,
) -> Vec<(Vec<usize>, Complex)> {
    let (arc, pb) = green_arc(which, n, j, ntau);
    walk(sk, &arc, Some((p, pb)), integ, &|_| true)
}

/// One entry of a Green's function skeleton: `sk.phase` times, per
/// cut, the measures of its blocks and the contour phase of the
/// self-energy skeletons ([`cut_phase`]). The arguments are those of
/// [`green_arc`]; `h` and `dtau` the time steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn green_entry(
    sk: &Chain,
    p: usize,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    h: f64,
    dtau: f64,
    integ: &Integrator,
) -> Complex {
    let (arc, _) = green_arc(which, n, j, ntau);
    green_cuts(sk, p, which, n, j, ntau, integ)
        .into_iter()
        .map(|(cut, raw)| {
            let (mut nl, mut ni, mut nr) = (0usize, 0, 0);
            for (b, &c) in cut.iter().enumerate() {
                match arc.pts[arc.seg_start[b]].seg {
                    Seg::L => nl += c,
                    Seg::I => ni += c,
                    Seg::R => nr += c,
                }
            }
            let mut meas = Complex::ONE;
            for _ in 0..nl + nr {
                meas *= Complex::new(h, 0.0);
            }
            for _ in 0..ni {
                meas *= Complex::new(dtau, 0.0);
            }
            sk.phase * meas * cut_phase(nl, ni) * raw
        })
        .sum()
}

/// One output entry of a scalar skeleton, cut by cut: `which` is
/// `"ret"`, `"les"` or `"lmix"`, with the arguments of the accessors
/// (`n` and `j` for ret, `j` and `n` for les, `n` and `m` for lmix).
#[allow(clippy::too_many_arguments)]
pub(crate) fn entry_cuts(
    sk: &Chain,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    h: f64,
    dtau: f64,
    xi: f64,
    integ: &Integrator,
) -> Vec<CutValue> {
    let arc = arc_of(which, n, j, ntau);
    cuts(sk, &arc, integ, None)
        .into_iter()
        .map(|c| {
            let value = assemble(sk, which, c.cut, xi, h, dtau, c.value);
            CutValue { cut: c.cut, value }
        })
        .collect()
}

/// The contribution of one block assignment of the internal vertices
/// to the output entry (zero when its counts `(nl, ni, nr)` do not add
/// up to their number); the arguments are those of [`entry_cuts`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn entry_cut(
    sk: &Chain,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    h: f64,
    dtau: f64,
    xi: f64,
    integ: &Integrator,
    cut: [usize; 3],
) -> Complex {
    let arc = arc_of(which, n, j, ntau);
    cuts(sk, &arc, integ, Some(cut))
        .into_iter()
        .map(|c| assemble(sk, which, c.cut, xi, h, dtau, c.value))
        .sum()
}
