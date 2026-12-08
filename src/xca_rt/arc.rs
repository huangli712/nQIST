// Project : nQIST (real-time XCA)
// File    : src/xca_rt/arc.rs
// Purpose : the contour arc of one output entry of a scalar skeleton:
//           its blocks and grid points, the contour-ordered reads on
//           it, the cuts of the internal vertices over the blocks, the
//           integration weights of the blocks and the phase that
//           assembles a cut into the component.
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
//           Phases. With `P` the ordered product of the reads (grid
//           units, no measure) and the base factor
//           `pref = (-1)^(m-1) i^m stat topo.sign` carried by the
//           skeleton, every component follows one rule, calibrated on
//           the ten order-2 families of `eval2`:
//             value = pref (-1)^(m-1) (-1)^nl (-i)^ni h^(nl+nr) dtau^ni P
//             ret, les   the value
//             lmix        -xi conj(value)
//           where `nl`, `ni`, `nr` count the internal vertices of the
//           cut on C2, C3 and C1: the reads carry the `i` of the
//           Matsubara component, the rule the contour measures.
//
//           The arc is shared by the reference recursion
//           (`recursion.rs`, tests) and the chain evaluator
//           (`chain.rs`).

use kadanoffbaym::complex::Complex;
use std::collections::HashMap;
use std::rc::Rc;

use super::quad::poly_integral_scalar;
use kadanoffbaym::types::{ContourGreen, PseudoGreen};
use kadanoffbaym::weights::Integrator;

/// Contour block of a vertex, in the order the chain visits them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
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

/// The grid points of the vertices of one output entry, in chain order
/// and contiguous per block: the base sits on `pts[0]`, the top on the
/// last point.
#[derive(Clone, Debug)]
pub(crate) struct Arc {
    pub pts: Vec<Pt>,
    pub seg_start: Vec<usize>,
    pub seg_end: Vec<usize>,
}

impl Arc {
    /// The arc of the blocks `(segment, first, last)`, in the order
    /// the chain visits them.
    pub(crate) fn build(blocks: Vec<(Seg, i64, i64)>) -> Self {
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

    /// The right-mixing arc of `lmix(n, m)`: C2 descending `n..=0`,
    /// C3 ascending `0..=m`.
    pub(crate) fn lmix(n: i64, m: i64) -> Self {
        Arc::build(vec![(Seg::L, n, 0), (Seg::I, 0, m)])
    }

    /// Number of blocks.
    pub(crate) fn n_blocks(&self) -> usize {
        self.seg_start.len()
    }

    /// Number of grid points of block `b`.
    pub(crate) fn n_points(&self, b: usize) -> usize {
        self.seg_end[b] + 1 - self.seg_start[b]
    }

    /// Block of the flat index `f`.
    pub(crate) fn block_of_flat(&self, f: usize) -> usize {
        (0..self.seg_start.len())
            .find(|&b| f <= self.seg_end[b])
            .unwrap_or(self.seg_start.len() - 1)
    }

    /// The block of `full` that every block of `self` restricts: the
    /// blocks of `self` are those of `full` in order, some left out.
    pub(crate) fn sub_arc_blocks(&self, full: &Arc) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.n_blocks());
        let mut next = 0;
        for b in 0..self.n_blocks() {
            let seg = self.pts[self.seg_start[b]].seg;
            let hit = (next..full.n_blocks())
                .find(|&f| full.pts[full.seg_start[f]].seg == seg)
                .expect("the entry arc is not a restriction of the fitted arc");
            out.push(hit);
            next = hit + 1;
        }
        out
    }

    /// The offset of the point `f` (a flat index) of the block `b` of
    /// `self` inside the block `kb` of `full`.
    pub(crate) fn offset_in(&self, b: usize, f: usize, full: &Arc, kb: usize) -> usize {
        debug_assert!(self.block_of_flat(f) == b);
        (self.pts[f].x - full.pts[full.seg_start[kb]].x).unsigned_abs() as usize
    }
}

/// The arc of one output entry: `which` is `"ret"` (arguments `n`, `j`),
/// `"les"` (`j`, `n`) or `"lmix"` (`n`, `m`), on the Matsubara grid
/// `ntau`.
pub(crate) fn arc_of(which: &str, n: i64, j: i64, ntau: i64) -> Arc {
    match which {
        "ret" => Arc::ret(n, j),
        "les" => Arc::les(n, j, ntau),
        "lmix" => Arc::lmix(n, j),
        _ => unreachable!("unknown component"),
    }
}

/// The contour-ordered function `X(b, a)` of one propagator or bath
/// line at two grid points, from its stored components (`mat` is its
/// Matsubara table).
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_pt<G>(
    g: &G,
    mat: &[Complex],
    a: Pt,
    b: Pt,
    f_gtr: fn(&G, i64, i64) -> Complex,
    f_vt: fn(&G, i64, i64) -> Complex,
    f_les: fn(&G, i64, i64) -> Complex,
    f_tv: fn(&G, i64, i64) -> Complex,
) -> Complex {
    match (a.seg, b.seg) {
        (Seg::R, Seg::R) | (Seg::L, Seg::L) => f_gtr(g, b.x, a.x),
        (Seg::L, Seg::I) => f_vt(g, b.x, a.x),
        (Seg::L, Seg::R) => f_les(g, b.x, a.x),
        (Seg::I, Seg::I) => Complex::I * mat[(b.x - a.x) as usize],
        (Seg::I, Seg::R) => f_tv(g, b.x, a.x),
        _ => unreachable!("the chain follows the contour order"),
    }
}

/// The contour-ordered function `X(b, a)` between two grid points of
/// the arc of a loop, `a` in the block `ba` and `b` in the block `bb`
/// (`mat` the Matsubara table of `g` on `0..=ntau`, `sign` its
/// statistics). A loop runs around the whole contour and visits the
/// real and the imaginary branch twice: of two real points that share
/// one stretch of the real axis the pair takes the greater component,
/// across a cut of the loop that lies on the axis and at a common time
/// as well, and also where the start-up stencil of a block puts `b`
/// before `a` (the component is continued there, as in the reads of
/// the self-energy); when `b` lies on an earlier stretch, `a` is behind
/// the cut of the loop and the pair takes the lesser component, at a
/// common time too. An imaginary point of the block
/// behind the wrap comes first, and the pair is read on the Matsubara
/// table at the distance complement to `beta`. The reads are those of
/// [`read_pt`] otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_loop_pt<G>(
    g: &G,
    mat: &[Complex],
    ntau: i64,
    sign: f64,
    arc: &Arc,
    ba: usize,
    a: Pt,
    bb: usize,
    b: Pt,
    f_gtr: fn(&G, i64, i64) -> Complex,
    f_vt: fn(&G, i64, i64) -> Complex,
    f_les: fn(&G, i64, i64) -> Complex,
    f_tv: fn(&G, i64, i64) -> Complex,
) -> Complex {
    // whether the blocks from `ba` to `bb` along the chain, through the
    // cut of the arc, all lie on the real axis: `a` and `b` share one
    // stretch of it then
    let same_stretch = |ba: usize, bb: usize| {
        let nseg = arc.seg_start.len();
        let mut b = ba;
        loop {
            if arc.pts[arc.seg_start[b]].seg != Seg::R {
                return false;
            }
            if b == bb {
                return true;
            }
            b = (b + 1) % nseg;
        }
    };
    let real = |f: fn(&G, i64, i64) -> Complex| f(g, b.x, a.x);
    match (a.seg, b.seg) {
        (Seg::L, Seg::L) | (Seg::R, Seg::L) => real(f_gtr),
        // on one stretch of the real axis the pair takes the greater
        // component also when the start-up stencil of a block puts
        // `b` before `a`: the function is continued there, as the
        // fitted kernels of the chain evaluator and the reads of the
        // self-energy are
        (Seg::R, Seg::R) => real(if same_stretch(ba, bb) { f_gtr } else { f_les }),
        (Seg::L, Seg::R) => real(f_les),
        (Seg::L, Seg::I) | (Seg::R, Seg::I) => real(f_vt),
        (Seg::I, Seg::L) | (Seg::I, Seg::R) => real(f_tv),
        (Seg::I, Seg::I) => {
            // the distance of `b` from `a` around the Matsubara circle:
            // `b` lies behind `a` when the start-up stencil of a block
            // extends past the block of `b`, and a line that runs back
            // across the cut of a loop reads through `beta`, at a common
            // point too
            let d = b.x - a.x;
            let around = if ba == bb { d < 0 } else { ba > bb };
            if around {
                Complex::new(sign, 0.0) * Complex::I * mat[(d + ntau) as usize]
            } else {
                Complex::I * mat[d as usize]
            }
        }
    }
}

/// The arc of one entry of a Green's function loop and the block its
/// first stretch ends in. The chain starts at the vertex creation
/// `v_0`; the vertex annihilation `v_p` is pinned. `which` is `"gtr"`
/// (the greater component, arguments `n` and `j`: `v_0` on C1 at
/// `j`), `"les"` (the lesser one, `n` and `j`: `v_0` on C2 at `n`) or
/// `"lmix"` (the right-mixing one, `n` and `m`: `v_0` on C2 at `n`),
/// on the Matsubara grid `ntau`.
// The entry arc of the reference recursion only: the chain evaluator
// builds its own, with the short blocks completed
// (`chain::green_entry_cuts`).
#[cfg(test)]
pub(crate) fn green_arc(which: &str, n: i64, j: i64, ntau: i64) -> (Arc, usize) {
    match which {
        "gtr" => (
            Arc::build(vec![
                (Seg::R, j, n),
                (Seg::L, n, 0),
                (Seg::I, 0, ntau),
                (Seg::R, 0, j),
            ]),
            0,
        ),
        "les" => (
            Arc::build(vec![
                (Seg::L, n, 0),
                (Seg::I, 0, ntau),
                (Seg::R, 0, j),
                (Seg::R, j, n),
            ]),
            2,
        ),
        "lmix" => (
            Arc::build(vec![
                (Seg::L, n, 0),
                (Seg::I, 0, j),
                (Seg::I, j, ntau),
                (Seg::R, 0, n),
            ]),
            1,
        ),
        _ => unreachable!("unknown component"),
    }
}

/// [`green_arc`] with every block at its full length: the arc the
/// chain evaluator fits the kernels of the loops of one component on,
/// the entry arcs being its restrictions block by block.
pub(crate) fn green_full(which: &str, nt: i64, ntau: i64) -> (Arc, usize) {
    match which {
        "gtr" => (
            Arc::build(vec![
                (Seg::R, 0, nt),
                (Seg::L, nt, 0),
                (Seg::I, 0, ntau),
                (Seg::R, 0, nt),
            ]),
            0,
        ),
        "les" => (
            Arc::build(vec![
                (Seg::L, nt, 0),
                (Seg::I, 0, ntau),
                (Seg::R, 0, nt),
                (Seg::R, 0, nt),
            ]),
            2,
        ),
        "lmix" => (
            Arc::build(vec![
                (Seg::L, nt, 0),
                (Seg::I, 0, ntau),
                (Seg::I, 0, ntau),
                (Seg::R, 0, nt),
            ]),
            1,
        ),
        _ => unreachable!("unknown component"),
    }
}

/// A general-order skeleton in scalar blocks.
pub(crate) struct Chain<'a> {
    /// The order `m`: the number of bath lines.
    pub order: usize,
    /// `gs[k]` propagates `v_k -> v_{k+1}`: `2m - 1` propagators and
    /// `2m - 2` internal vertices for a self-energy skeleton, `2m + 2`
    /// propagators and `2m` internal vertices for a Green-function one.
    pub gs: Vec<&'a PseudoGreen>,
    /// Bath lines `(start, end, delta)`: the annihilation end `start`
    /// is the chain-earlier vertex, `0 <= start < end <= gs.len()`. A
    /// Green's function loop may run a line back across the cut
    /// between its two external points: `start > end` then.
    pub lines: Vec<(usize, usize, &'a ContourGreen)>,
    /// Operator at `v_k`, `k = 0..=gs.len()`.
    pub ops: Vec<Complex>,
    /// `(-1)^(m-1) i^m stat topo.sign` (the order-1 skeleton carries
    /// `i stat`, the order-2 one `i^2 stat` times the crossing sign).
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

/// The phase of one cut relative to the base factor
/// `(-1)^(m-1) pref` and the measures: the contour measure of its
/// blocks, `(-1)^nl (-i)^ni`.
pub(crate) fn cut_phase(nl: usize, ni: usize) -> Complex {
    let v = ipow(ni);
    if (nl + ni) % 2 == 1 { -v } else { v }
}

/// One cut with its value: the block counts `(nl, ni, nr)` of the
/// internal vertices and the ordered integral of the cut (grid units,
/// no phase, no measure).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CutValue {
    pub cut: [usize; 3],
    pub value: Complex,
}

/// The contribution of one cut to the output entry: the base factor,
/// the measures of its blocks and its contour phase, conjugated to
/// the left-mixing component for the lmix slot (`h` and `dtau` the
/// time steps, `xi` the statistics sign of the output sector).
pub(crate) fn assemble(
    sk: &Chain,
    which: &str,
    cut: [usize; 3],
    xi: f64,
    h: f64,
    dtau: f64,
    value: Complex,
) -> Complex {
    let (nl, ni, nr) = (cut[0], cut[1], cut[2]);
    let mut meas = Complex::ONE;
    for _ in 0..nl + nr {
        meas *= Complex::new(h, 0.0);
    }
    for _ in 0..ni {
        meas *= Complex::new(dtau, 0.0);
    }
    let mut value = sk.phase * meas * cut_phase(nl, ni) * value;
    if sk.order % 2 == 0 {
        value = -value;
    }
    if which == "lmix" {
        value = -Complex::new(xi, 0.0) * value.conj();
    }
    value
}

/// All block assignments of `nint` internal vertices over `nseg`
/// blocks, non-decreasing along the chain, the last vertex innermost.
pub(crate) fn assignments(nint: usize, nseg: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut idx = vec![0usize; nint];
    loop {
        out.push(idx.clone());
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

/// The block counts `(nl, ni, nr)` of an assignment of the internal
/// vertices (the ret arc has one block: every count lands in its
/// first slot).
pub(crate) fn cut_of(idx: &[usize]) -> [usize; 3] {
    let mut cut = [0usize; 3];
    for &s in idx {
        cut[s] += 1;
    }
    cut
}

/// The integration weights of the blocks of an arc: `w[b][p][q]` is
/// the weight of the point `q` of block `b` in the integral over the
/// points `0..=p` of the block (grid units). They are those of `quad::poly_integral_scalar` from the start of
/// the block: the full Gregory rows, the polynomial stencils of the
/// first `k` rows (which read the `k + 1` points from the start of
/// the block).
#[derive(Clone)]
pub(crate) struct Weights<'a> {
    pub w: Vec<&'a Vec<Vec<f64>>>,
    /// The order of the integrator and its Gregory row of `k`
    /// intervals: the fine sub-grid of the start-up rows of the
    /// imaginary blocks (`chain::integrate`), which read no point
    /// outside their interval.
    pub k: usize,
    pub greg_k: Vec<f64>,
}

/// The integration weights of the blocks by kind and number of
/// points, computed once per kind and length and shared by every
/// entry of a step (`h` and `dtau` the time steps of the real and the
/// Matsubara axis).
#[derive(Clone)]
pub(crate) struct WeightCache {
    h: f64,
    dtau: f64,
    table: HashMap<(Seg, usize), Rc<Vec<Vec<f64>>>>,
}

impl WeightCache {
    pub(crate) fn new(h: f64, dtau: f64) -> WeightCache {
        WeightCache {
            h,
            dtau,
            table: HashMap::new(),
        }
    }

    /// The time steps of the two axes.
    pub(crate) fn steps(&self) -> (f64, f64) {
        (self.h, self.dtau)
    }

    /// The weights of a block, computed and stored.
    fn insert(&mut self, seg: Seg, np: usize, integ: &Integrator) {
        let kk = integ.k as usize;
        let len = np.max(kk + 1);
        let mut wb = vec![vec![0.0; np]; np];
        for q in 0..np {
            let mut e = vec![Complex::ZERO; len];
            e[q] = Complex::ONE;
            for p in 0..np {
                wb[p][q] = poly_integral_scalar(&e, 0, p, integ).re;
            }
        }
        self.table.insert((seg, np), Rc::new(wb));
    }

    /// The weights of the blocks of `arc`.
    pub(crate) fn weights(&mut self, arc: &Arc, integ: &Integrator) -> Weights<'_> {
        let kind = |b: usize| (arc.pts[arc.seg_start[b]].seg, arc.n_points(b));
        for b in 0..arc.n_blocks() {
            if !self.table.contains_key(&kind(b)) {
                let (seg, np) = kind(b);
                self.insert(seg, np, integ);
            }
        }
        let w = (0..arc.n_blocks())
            .map(|b| Rc::as_ref(self.table.get(&kind(b)).unwrap()))
            .collect();
        let k = integ.k as usize;
        Weights {
            w,
            k,
            greg_k: (0..=k).map(|l| integ.giw.at(k, l)).collect(),
        }
    }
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
        assert_eq!((l.n_blocks(), l.n_points(1)), (3, 11));
        assert_eq!((l.block_of_flat(9), 9 - l.seg_start[1]), (1, 4));
        let m = Arc::lmix(3, 6);
        assert_eq!(m.pts.len(), 4 + 7);
        assert_eq!((m.pts[10].seg, m.pts[10].x), (Seg::I, 6));
    }

    #[test]
    fn the_cut_phase_is_the_contour_measure() {
        assert_eq!(ipow(0), Complex::new(1.0, 0.0));
        assert_eq!(ipow(1), Complex::I);
        assert_eq!(ipow(2), Complex::new(-1.0, 0.0));
        assert_eq!(ipow(3), -Complex::I);
        assert_eq!(ipow(7), -Complex::I);
        // (-1)^nl (-i)^ni
        assert_eq!(cut_phase(0, 0), Complex::new(1.0, 0.0));
        assert_eq!(cut_phase(1, 0), Complex::new(-1.0, 0.0));
        assert_eq!(cut_phase(2, 0), Complex::new(1.0, 0.0));
        assert_eq!(cut_phase(0, 1), -Complex::I);
        assert_eq!(cut_phase(1, 1), Complex::I);
        assert_eq!(cut_phase(0, 2), Complex::new(-1.0, 0.0));
        assert_eq!(cut_phase(0, 3), Complex::I);
        assert_eq!(cut_phase(2, 3), Complex::I);
    }

    /// The ten order-2 families of `eval2`, assembled by the one rule
    /// from the bare reads, carry the factors of the reference kernel.
    #[test]
    fn the_order2_families_carry_the_reference_factors() {
        let sk = Chain {
            order: 2,
            gs: Vec::new(),
            lines: Vec::new(),
            ops: Vec::new(),
            phase: Complex::new(1.0, 0.0),
        };
        let xi = -1.0;
        // (component, cut, Matsubara pairs of its chain, factor of the
        // reference family relative to `pref`)
        let fams: [(&str, [usize; 3], usize, Complex); 10] = [
            ("ret", [2, 0, 0], 0, Complex::new(-1.0, 0.0)),
            ("les", [2, 0, 0], 0, Complex::new(-1.0, 0.0)),
            ("les", [1, 1, 0], 0, -Complex::I),
            ("les", [1, 0, 1], 0, Complex::new(1.0, 0.0)),
            ("les", [0, 2, 0], 1, Complex::I),
            ("les", [0, 0, 2], 0, Complex::new(-1.0, 0.0)),
            ("les", [0, 1, 1], 0, Complex::I),
            ("lmix", [2, 0, 0], 0, Complex::new(xi, 0.0)),
            ("lmix", [1, 1, 0], 1, Complex::new(-xi, 0.0)),
            ("lmix", [0, 2, 0], 3, Complex::new(0.0, -xi)),
        ];
        // the bare reads (no measure, no `i`); the chain brings one
        // `i` per Matsubara pair
        let q = Complex::new(0.7, -0.2);
        for (which, cut, pairs, factor) in fams {
            let got = assemble(&sk, which, cut, xi, 1.0, 1.0, ipow(pairs) * q);
            let want = if which == "lmix" {
                factor * q.conj()
            } else {
                factor * q
            };
            assert_eq!(got, want, "{which} {cut:?}");
        }
    }

    /// The assignments run over every non-decreasing tuple once, the
    /// last vertex innermost.
    #[test]
    fn assignments_are_the_non_decreasing_tuples() {
        let a = assignments(2, 3);
        assert_eq!(
            a,
            vec![
                vec![0, 0],
                vec![0, 1],
                vec![0, 2],
                vec![1, 1],
                vec![1, 2],
                vec![2, 2]
            ]
        );
        assert_eq!(assignments(0, 3), vec![vec![]]);
        assert_eq!(cut_of(&[1, 1, 0]), [1, 2, 0]);
        assert_eq!(cut_of(&[0, 0]), [2, 0, 0]);
    }

    /// The weights are those of the nested quadrature from the start
    /// of the block: the full Gregory rows and the polynomial stencils
    /// of the first rows.
    #[test]
    fn weights_reproduce_the_nested_quadrature() {
        let integ = Integrator::new(5);
        let arc = Arc::les(4, 3, 7);
        let mut cache = WeightCache::new(0.25, 0.5);
        assert_eq!(cache.steps(), (0.25, 0.5));
        let w = cache.weights(&arc, &integ);
        for b in 0..3 {
            let np = arc.n_points(b);
            let len = np.max(6);
            for q in 0..np {
                let mut e = vec![Complex::ZERO; len];
                e[q] = Complex::ONE;
                for p in 0..np {
                    let want = poly_integral_scalar(&e, 0, p, &integ).re;
                    assert_eq!(w.w[b][p][q], want, "block {b}, p {p}, q {q}");
                }
            }
        }
        // a block of the same kind and length shares its table
        let first: *const Vec<Vec<f64>> = w.w[1];
        drop(w);
        let again = cache.weights(&Arc::les(4, 3, 7), &integ);
        assert!(std::ptr::eq(first, again.w[1]));
        assert_eq!(cache.table.len(), 3);
    }

    /// Every entry arc is a restriction of the arc the kernels are
    /// fitted on, block by block: the blocks of the self-energy arcs
    /// leave blocks of `Arc::les` out, the blocks of a loop take the
    /// second block of its repeated branch; the offsets count from the
    /// first point of the fitted block, on the descending branch too.
    #[test]
    fn the_entry_arcs_restrict_the_fitted_ones() {
        let sigma = Arc::les(8, 8, 16);
        let cases = [
            (Arc::ret(8, 3), vec![2]),
            (Arc::les(6, 4, 16), vec![0, 1, 2]),
            (Arc::lmix(6, 5), vec![0, 1]),
        ];
        for (entry, want) in cases {
            assert_eq!(entry.sub_arc_blocks(&sigma), want);
        }
        for which in ["gtr", "les", "lmix"] {
            let (full, pb) = green_full(which, 8, 16);
            let (entry, pb_entry) = green_arc(which, 6, 2, 16);
            assert_eq!(pb, pb_entry, "{which}");
            let kb = entry.sub_arc_blocks(&full);
            assert_eq!(kb, vec![0, 1, 2, 3], "{which}");
            assert_eq!(full.n_blocks(), 4);
            for b in 0..4 {
                assert_eq!(
                    full.pts[full.seg_start[kb[b]]].seg, entry.pts[entry.seg_start[b]].seg,
                    "{which} block {b}"
                );
            }
        }
        let (full, _) = green_full("les", 8, 16);
        let (entry, _) = green_arc("les", 6, 2, 16);
        let kb = entry.sub_arc_blocks(&full);
        // block 0 is L: 6..=0, its first point lies at the offset 8 - 6
        assert_eq!(entry.offset_in(0, entry.seg_start[0], &full, kb[0]), 2);
        assert_eq!(entry.offset_in(0, entry.seg_end[0], &full, kb[0]), 8);
        // block 3 is R: 2..=6
        assert_eq!(entry.offset_in(3, entry.seg_start[3], &full, kb[3]), 2);
        assert_eq!(entry.offset_in(3, entry.seg_end[3], &full, kb[3]), 6);
    }
}
