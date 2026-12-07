// Project : nQIST (real-time XCA)
// File    : src/xca_rt/recursion.rs
// Purpose : test-only reference of the general-order chain
//           evaluator: one self-energy skeleton integrated by a
//           direct nested quadrature over the contour blocks of one
//           output entry (scalar blocks).
//
//           A pair crossing the cycle reads the swapped product (the
//           lesser, resp. the left-mixing component); a pair of two
//           imaginary points reads `i` times the Matsubara component
//           at their distance (KadanoffBaym order C1 < C2 < C3).
//
//           The arc runs from the second argument of the self-energy
//           to its first one, `xc(a, b)` is the contour-ordered
//           function with its first argument at `b`, the point further
//           along the arc:
//             (L, L)  G^>(t_b, t_a)          (L, I)  G^lceil(tau_b, t_a)
//             (L, R)  G^<(t_b, t_a)          (I, R)  G^rangle(t_b, tau_a)
//             (I, I)  i G^M(tau_b - tau_a)
//           The lmix slot is the right-mixing arc of `tau_m`,
//           `m = ntau - M`, conjugated at the end
//           (`G^rangle(t, tau) = -xi G^rangle(t, beta - tau)^*`).
//
//           Phases, relative to the base factor
//           `(-1)^(m-1) i^m stat topo.sign` and the measures h (real
//           vertex) and dtau (imaginary vertex), calibrated on the ten
//           order-2 families of `eval2` (the lmix ones on its order-1
//           family as well):
//             ret                 1
//             les (nl, ni, nr)    (-1)^nr i^ni
//             lmix (nl, ni)       (-1)^m i^(ni (ni + 1) / 2)
//
//           Quadrature: every vertex is integrated over its
//           sub-interval with `quad::poly_integral_scalar` (the same
//           rule the chain evaluator nests), so the two agree to
//           round-off.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::types::{ContourGreen, PseudoGreen};
use kadanoffbaym::weights::Integrator;

use super::quad::poly_integral_scalar;
use super::{gtr, gtr_c, les_c, les_pp, tv_c, tv_pp, vt_c, vt_pp};

/// Contour block of a vertex, in the order the chain visits them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Seg {
    /// C2: real times descending toward 0.
    L,
    /// C3: imaginary times ascending.
    I,
    /// C1: real times ascending from 0.
    R,
}

/// A vertex position on the arc.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Pt {
    pub seg: Seg,
    pub x: i64,
}

/// The grid points of the internal vertices of one output entry, in
/// chain order and contiguous per block: the base sits on `pts[0]`,
/// the top on the last point.
#[derive(Clone, Debug)]
pub(crate) struct Arc {
    pub pts: Vec<Pt>,
    pub seg_start: Vec<usize>,
    pub seg_end: Vec<usize>,
}

impl Arc {
    fn build(blocks: Vec<(Seg, i64, i64)>) -> Self {
        let mut pts = Vec::new();
        let mut seg_start = Vec::new();
        let mut seg_end = Vec::new();
        for (seg, a, b) in blocks {
            seg_start.push(pts.len());
            let step = if a <= b { 1 } else { -1 };
            let mut x = a;
            loop {
                pts.push(Pt { seg, x });
                if x == b {
                    break;
                }
                x += step;
            }
            seg_end.push(pts.len() - 1);
        }
        Arc {
            pts,
            seg_start,
            seg_end,
        }
    }

    /// `ret(n, j)`: the ascending real segment `j..=n`.
    pub(crate) fn ret(n: i64, j: i64) -> Self {
        Arc::build(vec![(Seg::R, j, n)])
    }

    /// `les(j, n)`: C2 descending `n..=0`, C3 `0..=ntau`, C1 `0..=j`.
    pub(crate) fn les(n: i64, j: i64, ntau: i64) -> Self {
        Arc::build(vec![(Seg::L, n, 0), (Seg::I, 0, ntau), (Seg::R, 0, j)])
    }

    /// The direct arc of `lmix(n, m)`: C2 descending `n..=0`, C3
    /// ascending `0..=m`.
    pub(crate) fn lmix(n: i64, m: i64) -> Self {
        Arc::build(vec![(Seg::L, n, 0), (Seg::I, 0, m)])
    }
}

/// A general-order self-energy skeleton in scalar blocks.
pub(crate) struct RefSkeleton<'a> {
    /// `gs[k]` propagates `v_k -> v_{k+1}`; `gs.len() = 2m - 1`.
    pub gs: Vec<&'a PseudoGreen>,
    /// Bath lines `(start, end, delta)`: the annihilation end `start`
    /// is the chain-earlier vertex, `0 <= start < end <= 2m - 1`.
    pub lines: Vec<(usize, usize, &'a ContourGreen)>,
    /// Operator at `v_k`, `k = 0..=2m - 1`.
    pub ops: Vec<Complex>,
    /// `i^m stat topo.sign` (the order-1 skeleton carries `i stat`,
    /// the order-2 one `i^2 stat` times the crossing sign).
    pub phase: Complex,
}

/// `i` to the power `p`.
pub(crate) fn ipow(p: usize) -> Complex {
    const P: [Complex; 4] = [
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 1.0),
        Complex::new(-1.0, 0.0),
        Complex::new(0.0, -1.0),
    ];
    P[p % 4]
}

/// The phase of one les cut `(nl, ni, nr)`.
pub(crate) fn les_phase(_nl: usize, ni: usize, nr: usize) -> Complex {
    ipow(ni) * Complex::new(if nr % 2 == 0 { 1.0 } else { -1.0 }, 0.0)
}

/// The phase of one lmix cut `(nl, ni)` of the direct arc, relative
/// to the base factor: the direct arc carries `-i^m stat topo.sign`
/// at both calibrated orders.
pub(crate) fn lmix_phase(m: usize, _nl: usize, ni: usize) -> Complex {
    let mut v = ipow(ni * (ni + 1) / 2);
    if m % 2 == 1 {
        v = -v;
    }
    v
}

fn xc_pp(g: &PseudoGreen, a: Pt, b: Pt) -> Complex {
    match (a.seg, b.seg) {
        (Seg::R, Seg::R) | (Seg::L, Seg::L) => gtr(g, b.x, a.x),
        (Seg::L, Seg::I) => vt_pp(g, b.x, a.x),
        (Seg::L, Seg::R) => les_pp(g, b.x, a.x),
        (Seg::I, Seg::I) => {
            let d = b.x - a.x;
            if d >= 0 {
                Complex::I * g.mat.raw()[d as usize]
            } else {
                // two reversed points, read by the start-up stencils
                // beyond the diagonal: the analytic continuation
                Complex::I
                    * Complex::new(g.sign.as_i64() as f64, 0.0)
                    * g.mat.raw()[(g.ntau as i64 + d) as usize]
            }
        }
        (Seg::I, Seg::R) => tv_pp(g, b.x, a.x),
        _ => unreachable!("the chain follows the contour order"),
    }
}

fn xc_c(g: &ContourGreen, a: Pt, b: Pt) -> Complex {
    match (a.seg, b.seg) {
        (Seg::R, Seg::R) | (Seg::L, Seg::L) => gtr_c(g, b.x, a.x),
        (Seg::L, Seg::I) => vt_c(g, b.x, a.x),
        (Seg::L, Seg::R) => les_c(g, b.x, a.x),
        (Seg::I, Seg::I) => {
            let d = b.x - a.x;
            if d >= 0 {
                Complex::I * g.mat.raw()[d as usize]
            } else {
                // two reversed points, read by the start-up stencils
                // beyond the diagonal: the analytic continuation
                Complex::I
                    * Complex::new(g.sign.as_i64() as f64, 0.0)
                    * g.mat.raw()[(g.ntau as i64 + d) as usize]
            }
        }
        (Seg::I, Seg::R) => tv_c(g, b.x, a.x),
        _ => unreachable!("the chain follows the contour order"),
    }
}

struct Walker<'a> {
    sk: &'a RefSkeleton<'a>,
    arc: &'a Arc,
    /// Block of every vertex `v_0..=v_N` for the cut being walked.
    seg_of: Vec<usize>,
    /// Flat position of every vertex; the internal ones are set by
    /// the recursion.
    pos: Vec<usize>,
    integ: &'a Integrator,
}

impl<'a> Walker<'a> {
    /// The factors completed once `v_k` sits on the flat point `p`:
    /// its operator, the propagator to `v_{k+1}` (and the one from
    /// the base when `v_1` is fixed) and the bath lines that start at
    /// `v_k` or join the base to `v_k`.
    fn complete(&self, k: usize, p: usize) -> Complex {
        let pt = self.arc.pts[p];
        let mut v = self.sk.ops[k] * xc_pp(self.sk.gs[k], pt, self.arc.pts[self.pos[k + 1]]);
        if k == 1 {
            v *= xc_pp(self.sk.gs[0], self.arc.pts[0], pt);
        }
        for &(s, e, d) in &self.sk.lines {
            if s == k {
                v *= xc_c(d, pt, self.arc.pts[self.pos[e]]);
            }
            if s == 0 && e == k {
                v *= xc_c(d, self.arc.pts[0], pt);
            }
        }
        v
    }

    /// The ordered integral over `v_1..=v_k` as a function of the
    /// upper limit, for every point `p` of the block of `v_k` up to
    /// `hi` (`start..=hi`, grid units).
    fn walk(&mut self, k: usize, hi: usize) -> Vec<Complex> {
        let s = self.seg_of[k];
        let start = self.arc.seg_start[s];
        let send = self.arc.seg_end[s];
        let kk = self.integ.k as usize;
        // the short-interval stencils read the k nodes past the
        // interval and k + 1 nodes in total: zero-pad the integrand
        let ext = (hi + kk).min(send);
        let len = (ext + 1 - start).max(kk + 1);
        let mut arr = vec![Complex::ZERO; len];
        for p in start..=ext {
            self.pos[k] = p;
            let inner = if k == 1 {
                Complex::ONE
            } else {
                let sp = self.seg_of[k - 1];
                let up = if sp == s { p } else { self.arc.seg_end[sp] };
                *self.walk(k - 1, up).last().unwrap()
            };
            arr[p - start] = self.complete(k, p) * inner;
        }
        (start..=hi)
            .map(|p| poly_integral_scalar(&arr, 0, p - start, self.integ))
            .collect()
    }
}

/// One cut with its value: the block counts `(nl, ni, nr)` of the
/// internal vertices and the ordered integral of the cut (grid
/// units, no phase, no measure).
pub(crate) struct CutValue {
    pub cut: [usize; 3],
    pub value: Complex,
}

/// The direct arc of one output entry of the skeleton, cut by cut.
/// The value of a cut carries neither the phase nor the measures;
/// `entry` assembles them.
fn cuts(sk: &RefSkeleton, arc: &Arc, integ: &Integrator) -> Vec<CutValue> {
    let n = sk.gs.len();
    let nseg = arc.seg_start.len();
    let mut out = Vec::new();
    if n == 1 {
        // order 1: no internal vertex
        let mut v = sk.ops[0] * sk.ops[1] * xc_pp(sk.gs[0], arc.pts[0], arc.pts[arc.pts.len() - 1]);
        for &(_, _, d) in &sk.lines {
            v *= xc_c(d, arc.pts[0], arc.pts[arc.pts.len() - 1]);
        }
        out.push(CutValue {
            cut: [0; 3],
            value: v,
        });
        return out;
    }
    // the blocks of v_1..v_{N-1}: non-decreasing along the chain
    let nint = n - 1;
    let mut seg_of = vec![0usize; n + 1];
    seg_of[n] = nseg - 1;
    let mut idx = vec![0usize; nint];
    loop {
        let mut walker = Walker {
            sk,
            arc,
            seg_of: seg_of.clone(),
            pos: vec![0; n + 1],
            integ,
        };
        for k in 1..=nint {
            walker.seg_of[k] = idx[k - 1];
            walker.pos[k] = arc.seg_start[idx[k - 1]];
        }
        walker.pos[n] = arc.pts.len() - 1;
        // the outermost vertex runs to the end of its own block (the
        // top when it shares it)
        let top = arc.seg_end[idx[nint - 1]];
        let value = sk.ops[0] * sk.ops[n] * *walker.walk(nint, top).last().unwrap();
        let mut cut = [0usize; 3];
        for &s in &idx {
            cut[s] += 1;
        }
        out.push(CutValue { cut, value });
        // next non-decreasing tuple over the blocks
        let mut k = nint;
        while k > 0 && idx[k - 1] == nseg - 1 {
            k -= 1;
        }
        if k == 0 {
            break;
        }
        let nxt = idx[k - 1] + 1;
        for q in k - 1..nint {
            idx[q] = nxt;
        }
    }
    out
}

/// One output entry of a scalar skeleton: `which` is `"ret"`,
/// `"les"` or `"lmix"`, with the arguments of the accessors (`n` and
/// `j` for ret, `j` and `n` for les, `n` and `m` for lmix).
#[allow(clippy::too_many_arguments)]
pub(crate) fn entry(
    sk: &RefSkeleton,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    h: f64,
    dtau: f64,
    xi: f64,
    integ: &Integrator,
) -> Complex {
    let vals = entry_cuts(sk, which, n, j, ntau, h, dtau, xi, integ);
    vals.iter().map(|c| c.value).sum()
}

/// [`entry`] cut by cut.
#[allow(clippy::too_many_arguments)]
pub(crate) fn entry_cuts(
    sk: &RefSkeleton,
    which: &str,
    n: i64,
    j: i64,
    ntau: i64,
    h: f64,
    dtau: f64,
    xi: f64,
    integ: &Integrator,
) -> Vec<CutValue> {
    let arc = match which {
        "ret" => Arc::ret(n, j),
        "les" => Arc::les(n, j, ntau),
        "lmix" => Arc::lmix(n, j),
        _ => unreachable!("unknown component"),
    };
    let nint = sk.gs.len() - 1;
    cuts(sk, &arc, integ)
        .into_iter()
        .map(|c| {
            let (nl, ni, nr) = (c.cut[0], c.cut[1], c.cut[2]);
            let mut meas = Complex::ONE;
            for _ in 0..nl + nr {
                meas *= Complex::new(h, 0.0);
            }
            for _ in 0..ni {
                meas *= Complex::new(dtau, 0.0);
            }
            let _ = nint;
            // the base factor of the order: the order-1 families carry
            // `pref`, the order-2 ones `-pref` (ret / les) resp. `-pref`
            // on the direct arc of lmix
            let m = sk.gs.len() / 2 + 1;
            let mut value = sk.phase * meas * c.value;
            if m % 2 == 0 {
                value = -value;
            }
            if which == "les" {
                value *= les_phase(nl, ni, nr);
            } else if which == "lmix" {
                value *= lmix_phase(m, nl, ni);
                value = -Complex::new(xi, 0.0) * value.conj();
            }
            CutValue { cut: c.cut, value }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arcs_have_the_reference_shapes() {
        let r = Arc::ret(7, 3);
        assert_eq!(r.pts.len(), 5);
        assert_eq!((r.pts[0].seg, r.pts[0].x), (Seg::R, 3));
        assert_eq!((r.pts[4].seg, r.pts[4].x), (Seg::R, 7));
        let l = Arc::les(4, 2, 10);
        assert_eq!(l.seg_start, vec![0, 5, 16]);
        assert_eq!(l.seg_end, vec![4, 15, 18]);
        assert_eq!((l.pts[0].seg, l.pts[0].x), (Seg::L, 4));
        assert_eq!((l.pts[5].seg, l.pts[5].x), (Seg::I, 0));
        assert_eq!((l.pts[15].seg, l.pts[15].x), (Seg::I, 10));
        assert_eq!((l.pts[16].seg, l.pts[16].x), (Seg::R, 0));
        assert_eq!((l.pts[18].seg, l.pts[18].x), (Seg::R, 2));
        let m = Arc::lmix(3, 6);
        assert_eq!(m.pts.len(), 4 + 7);
        assert_eq!((m.pts[10].seg, m.pts[10].x), (Seg::I, 6));
    }

    #[test]
    fn phases_follow_the_calibrated_tables() {
        assert_eq!(ipow(0), Complex::new(1.0, 0.0));
        assert_eq!(ipow(1), Complex::I);
        assert_eq!(ipow(2), Complex::new(-1.0, 0.0));
        assert_eq!(ipow(3), -Complex::I);
        assert_eq!(ipow(7), -Complex::I);
        // les: (-1)^nr i^ni
        assert_eq!(les_phase(2, 0, 0), Complex::new(1.0, 0.0));
        assert_eq!(les_phase(1, 1, 0), Complex::I);
        assert_eq!(les_phase(1, 0, 1), Complex::new(-1.0, 0.0));
        assert_eq!(les_phase(0, 2, 0), Complex::new(-1.0, 0.0));
        assert_eq!(les_phase(0, 0, 2), Complex::new(1.0, 0.0));
        assert_eq!(les_phase(0, 1, 1), -Complex::I);
        // lmix direct arc: (-1)^m i^(ni (ni + 1) / 2)
        assert_eq!(lmix_phase(2, 2, 0), Complex::new(1.0, 0.0));
        assert_eq!(lmix_phase(2, 1, 1), Complex::I);
        assert_eq!(lmix_phase(2, 0, 2), -Complex::I);
        assert_eq!(lmix_phase(1, 0, 0), Complex::new(-1.0, 0.0));
    }
}
