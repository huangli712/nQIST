// Project : nQIST (real-time XCA)
// File    : src/xca/skeleton.rs
// Purpose : the skeleton enumeration of the real-time XCA: the
//           hybridization lines with the operator pair each one
//           connects, and the closed sector chains of the self-energy
//           and of the single-particle Green's function, with their
//           statistical prefactors.
//
//           A self-energy skeleton of order m is a closed chain of 2m
//           vertices on the impurity Fock space: every hybridization
//           line joins two vertices through its annihilation and its
//           creation operator, and the pseudo-particle propagator runs
//           along the chain between consecutive vertices. Orders 1 and
//           2 are enumerated as the two closed chains they are;
//           [`sigma_m`] walks every order over the connected chord
//           topologies and reproduces them. [`green_k`] does the same
//           for the Green's function, whose skeletons are the chord
//           diagrams with their chord 0 opened into the correlator.
//
//           Statistics (Eckstein-Werner PRB 82, 115155): a backward
//           fermionic line carries a factor -1, two crossed fermionic
//           lines one more; the prefactor of a self-energy skeleton of
//           order m carries i^m.

use crate::hilbert::HilbertSpace;
use crate::ppsc::nca::{BosonBath, GfVertex, Hybridization};
use crate::xca::topology::crossing as crosses;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::{ContourGreen, PseudoGreen};

/// The operator a line inserts at a vertex: a fermion flavour or a
/// sector-diagonal boson vertex (the Holstein bath).
#[derive(Clone, Copy)]
pub(crate) enum Vertex<'a> {
    Flavor(usize),
    Diag(&'a [(usize, DenseMat)]),
}

impl<'a> Vertex<'a> {
    /// The block of the operator acting on `sector`: the destination
    /// sector and the matrix.
    pub(crate) fn block(
        &self,
        hs: &'a HilbertSpace,
        sector: usize,
    ) -> Option<(usize, &'a DenseMat)> {
        match self {
            Vertex::Flavor(f) => hs.ops[*f].block(sector).map(|(s, m)| (*s, m)),
            Vertex::Diag(list) => list
                .iter()
                .find(|(s, _)| *s == sector)
                .map(|(s, m)| (*s, m)),
        }
    }
}

/// A hybridization line: its bath function, its statistics and
/// direction, and the operators at its two ends.
#[derive(Clone, Copy)]
pub(crate) struct Line<'a> {
    pub delta: &'a ContourGreen,
    pub fermion: bool,
    pub backward: bool,
    pub ann: Vertex<'a>,
    pub cre: Vertex<'a>,
}

/// The fermion lines of `pp_ints` followed by the boson lines of the
/// bath (forward first, then backward).
pub(crate) fn lines<'a>(
    pp_ints: &[Hybridization<'a>],
    bath: Option<&'a BosonBath>,
) -> Vec<Line<'a>> {
    let mut out: Vec<Line> = pp_ints
        .iter()
        .map(|h| Line {
            delta: h.delta,
            fermion: h.fermion,
            backward: h.backward,
            ann: Vertex::Flavor(h.op_ann_fl),
            cre: Vertex::Flavor(h.op_cre_fl),
        })
        .collect();
    if let Some(b) = bath {
        for (delta, backward) in [(&b.d0, false), (&b.d0_cc, true)] {
            out.push(Line {
                delta,
                fermion: false,
                backward,
                ann: Vertex::Diag(&b.blocks),
                cre: Vertex::Diag(&b.blocks),
            });
        }
    }
    out
}

/// The order-1 self-energy skeleton: the sector chain
/// `ss --ann--> sa --cre--> ss` around one line, with the propagator
/// of `sa` and the prefactor `i * stat`.
pub(crate) struct Sigma1<'a> {
    /// Self-energy sector `ss` this skeleton contributes to.
    pub out: usize,
    /// The adjacent propagator sector `sa`.
    pub sa: usize,
    pub delta: &'a ContourGreen,
    /// The creation operator closing the chain (`sa -> ss`).
    pub op1: DenseMat,
    /// The annihilation operator opening it (`ss -> sa`).
    pub op2: DenseMat,
    pub prefactor: Complex,
}

/// All order-1 self-energy skeletons: sector loop outer, line loop
/// inner.
pub(crate) fn sigma1<'a>(hs: &HilbertSpace, lines: &[Line<'a>]) -> Vec<Sigma1<'a>> {
    let mut out = Vec::new();
    for ss in 0..hs.ns() {
        for line in lines {
            let Some((sa, op2)) = line.ann.block(hs, ss) else {
                continue;
            };
            let Some((back, op1)) = line.cre.block(hs, sa) else {
                continue;
            };
            if back != ss {
                continue;
            }
            let stat = if line.fermion && line.backward {
                -1.0
            } else {
                1.0
            };
            out.push(Sigma1 {
                out: ss,
                sa,
                delta: line.delta,
                op1: op1.clone(),
                op2: op2.clone(),
                prefactor: Complex::I * Complex::new(stat, 0.0),
            });
        }
    }
    out
}

/// The order-2 self-energy skeleton: the closed chain
/// `ss --ann(2)--> sc --ann(1)--> sb --cre(2)--> sa --cre(1)--> ss`
/// around the lines 1 and 2, with the propagators of `sa`, `sb`, `sc`.
pub(crate) struct Sigma2<'a> {
    /// Self-energy sector `ss` this skeleton contributes to.
    pub out: usize,
    pub sa: usize,
    pub sb: usize,
    pub sc: usize,
    /// Statistics sign of the self-energy sector.
    pub sig: f64,
    pub op1: DenseMat,
    pub op2: DenseMat,
    pub op3: DenseMat,
    pub op4: DenseMat,
    pub lam1: &'a ContourGreen,
    pub lam2: &'a ContourGreen,
    /// `-i^2 stat`: the statistics sign of both lines and the crossing
    /// of two fermionic lines, times `i^2` and the overall -1 of the
    /// order-2 dispatch.
    pub prefactor: Complex,
}

/// All order-2 self-energy skeletons: sector loop outer, the pair of
/// lines (`1` then `2`) inner.
pub(crate) fn sigma2<'a>(hs: &HilbertSpace, lines: &[Line<'a>]) -> Vec<Sigma2<'a>> {
    let mut out = Vec::new();
    for ss in 0..hs.ns() {
        for int1 in lines {
            for int2 in lines {
                let Some((sc, op4)) = int2.ann.block(hs, ss) else {
                    continue;
                };
                let Some((sb, op3)) = int1.ann.block(hs, sc) else {
                    continue;
                };
                let Some((sa, op2)) = int2.cre.block(hs, sb) else {
                    continue;
                };
                let Some((back, op1)) = int1.cre.block(hs, sa) else {
                    continue;
                };
                if back != ss {
                    continue;
                }
                let mut stat = 1.0f64;
                if int1.fermion && int1.backward {
                    stat *= -1.0;
                }
                if int2.fermion && int2.backward {
                    stat *= -1.0;
                }
                if int1.fermion && int2.fermion {
                    stat *= -1.0;
                }
                out.push(Sigma2 {
                    out: ss,
                    sa,
                    sb,
                    sc,
                    sig: hs.sectors[ss].sig.as_i64() as f64,
                    op1: op1.clone(),
                    op2: op2.clone(),
                    op3: op3.clone(),
                    op4: op4.clone(),
                    lam1: int1.delta,
                    lam2: int2.delta,
                    prefactor: Complex::I * Complex::I * Complex::new(stat * -1.0, 0.0),
                });
            }
        }
    }
    out
}

/// A self-energy skeleton of any order: the closed chain
/// `v_0 --op_0--> v_1 --op_1--> ... --v_N --op_N--> v_0` of `N = 2m - 1`
/// propagators around the `m` bath lines of one connected chord
/// diagram.
pub(crate) struct SigmaM<'a> {
    /// The order `m`: the number of bath lines.
    pub order: usize,
    /// Self-energy sector `ss` this skeleton contributes to.
    pub out: usize,
    /// Statistics sign of the self-energy sector.
    pub sig: f64,
    /// Propagator sectors: `pp_g[gs[k]]` propagates `v_k -> v_{k+1}`,
    /// `k = 0..N - 1`.
    pub gs: Vec<usize>,
    /// Operator at `v_k`, `k = 0..=N`.
    pub ops: Vec<DenseMat>,
    /// Bath lines `(start, end, delta)`: the annihilation end `start`
    /// is the chain-earlier vertex, `0 <= start < end <= N`.
    pub lines: Vec<(usize, usize, &'a ContourGreen)>,
    /// `(-1)^(m-1) i^m` times the statistics signs: `-1` per backward
    /// fermionic line and per crossing of two fermionic lines.
    pub prefactor: Complex,
}

/// All self-energy skeletons of the order `m >= 1`: sector loop,
/// topology loop, assignment of the bath lines to the chords (chord 0
/// innermost). The operator at a vertex is the annihilation one of its
/// chord at the chain-earlier end and the creation one at the later;
/// the chain must return to the sector it started from. Orders 1 and 2
/// reproduce [`sigma1`] and [`sigma2`].
pub(crate) fn sigma_m<'a>(hs: &HilbertSpace, lines: &[Line<'a>], m: usize) -> Vec<SigmaM<'a>> {
    let mut out = Vec::new();
    if lines.is_empty() {
        return out;
    }
    let nv = 2 * m;
    // `(-1)^(m-1) i^m = -(-i)^m`
    let mut base = -Complex::ONE;
    for _ in 0..m {
        base *= -Complex::I;
    }
    for ss in 0..hs.ns() {
        for topo in crate::xca::topology::connected_topologies(m) {
            // the chord at every vertex and whether the vertex is its end
            let mut chord = vec![0usize; nv];
            let mut is_end = vec![false; nv];
            for (l, &(a, b)) in topo.pairs.iter().enumerate() {
                chord[a] = l;
                chord[b] = l;
                is_end[b] = true;
            }
            let mut assign = vec![0usize; m];
            loop {
                // the statistics signs of the assignment
                let mut stat = 1.0f64;
                for (l, &i) in assign.iter().enumerate() {
                    if lines[i].fermion && lines[i].backward {
                        stat *= -1.0;
                    }
                    for (l2, &i2) in assign.iter().enumerate().skip(l + 1) {
                        if lines[i].fermion
                            && lines[i2].fermion
                            && crosses(
                                topo.pairs[l].0,
                                topo.pairs[l].1,
                                topo.pairs[l2].0,
                                topo.pairs[l2].1,
                            )
                        {
                            stat *= -1.0;
                        }
                    }
                }
                // walk the closed chain
                let mut sec = ss;
                let mut ops = Vec::with_capacity(nv);
                let mut gs = Vec::with_capacity(nv - 1);
                for v in 0..nv {
                    let line = &lines[assign[chord[v]]];
                    let vert = if is_end[v] { line.cre } else { line.ann };
                    let Some((dst, op)) = vert.block(hs, sec) else {
                        break;
                    };
                    ops.push(op.clone());
                    if v < nv - 1 {
                        gs.push(dst);
                    }
                    sec = dst;
                }
                if ops.len() == nv && sec == ss {
                    out.push(SigmaM {
                        order: m,
                        out: ss,
                        sig: hs.sectors[ss].sig.as_i64() as f64,
                        gs,
                        ops,
                        lines: topo
                            .pairs
                            .iter()
                            .enumerate()
                            .map(|(l, &(a, b))| (a, b, lines[assign[l]].delta))
                            .collect(),
                        prefactor: base * Complex::new(stat, 0.0),
                    });
                }
                // next assignment
                let mut l = 0;
                while l < m && assign[l] + 1 == lines.len() {
                    assign[l] = 0;
                    l += 1;
                }
                if l == m {
                    break;
                }
                assign[l] += 1;
            }
        }
    }
    out
}

/// The order-1 skeleton of the single-particle Green's function: the
/// bare chain `sa --ann--> sb --cre--> sa` around a vertex, with the
/// propagators of `sa` and `sb` and the prefactor `i * sig_b`.
pub(crate) struct Green1 {
    pub vertex: usize,
    pub sa: usize,
    pub sb: usize,
    pub op1: DenseMat,
    pub op2: DenseMat,
    pub prefactor: Complex,
}

/// All order-1 Green's function skeletons: vertex loop outer, `sa`
/// loop inner.
pub(crate) fn green1(hs: &HilbertSpace, verts: &[GfVertex]) -> Vec<Green1> {
    let mut out = Vec::new();
    for (vertex, v) in verts.iter().enumerate() {
        for sa in 0..hs.ns() {
            let Some((sb, op1)) = Vertex::Flavor(v.op_ann_fl).block(hs, sa) else {
                continue;
            };
            let Some((back, op2)) = Vertex::Flavor(v.op_cre_fl).block(hs, sb) else {
                continue;
            };
            if back != sa {
                continue;
            }
            let sig_b = hs.sectors[sb].sig.as_i64() as f64;
            out.push(Green1 {
                vertex,
                sa,
                sb,
                op1: op1.clone(),
                op2: op2.clone(),
                prefactor: Complex::I * Complex::new(sig_b, 0.0),
            });
        }
    }
    out
}

/// The order-2 skeleton of the single-particle Green's function: the
/// vertex correction with one line,
/// `sa --cre(line)--> sb --ann(vertex)--> sc --ann(line)--> sd --cre(vertex)--> sa`.
pub(crate) struct Green2<'a> {
    pub vertex: usize,
    pub sa: usize,
    pub sb: usize,
    pub sc: usize,
    pub sd: usize,
    pub op1: DenseMat,
    pub op2: DenseMat,
    pub op3: DenseMat,
    pub op4: DenseMat,
    pub lam: &'a ContourGreen,
    /// `-1`, the factor `i^2` of the order, for a fermionic and for a
    /// bosonic line alike.
    pub prefactor: f64,
    /// Pairing sign of the line, for the tests only (the cross-check
    /// against the reference descriptor; the kernels read the derived
    /// [`Self::rt_flip`]). For a fermion line it is the channel
    /// direction (+1 forward, -1 backward): the two orderings of a line
    /// straddling the vertex carry the bath factors
    /// `Delta(beta - tau)` and `-Delta(tau)`, which enter with the same
    /// physical sign, so the flip follows the channel and not the
    /// particle-number parity of `sd`. A boson line has no pairing
    /// sign: `+1`. (The native OCA enumeration keeps the sector sign
    /// `xi_sd` of a boson line here too; its real-time kernels see the
    /// same factor `prefactor * rt_flip = -sig_sd` since 2026-12-13,
    /// with the prefactor `xi_sd` and the flip `-1`.)
    #[cfg(test)]
    pub gd_sign: f64,
    /// Real-time statistics factor of the skeleton: the real-time
    /// component formulas follow the sector-parity sign, so every
    /// skeleton carries `gd_sign * sig_sd`, the line fermionic or
    /// bosonic. With the prefactor that is `i^2 stat xi_sd`, the
    /// prefactor of the loops of every order ([`green_k`]): a bosonic
    /// loop closing in an even sector is not the negative of its
    /// odd-sector twin. Until 2026-12-12 a bosonic line had `1` here
    /// and the prefactor `+1`, the rule the native OCA enumeration
    /// shared until 2026-12-13; the exact evolution decided the rule
    /// on the two-band atom with the phonon on the total density
    /// (`tests/holstein_dimer`).
    pub rt_flip: f64,
}

/// All order-2 Green's function skeletons: vertex loop, line loop,
/// `sa` loop.
pub(crate) fn green2<'a>(
    hs: &HilbertSpace,
    verts: &[GfVertex],
    lines: &[Line<'a>],
) -> Vec<Green2<'a>> {
    let mut out = Vec::new();
    for (vi, vert) in verts.iter().enumerate() {
        for hyb in lines {
            for sa in 0..hs.ns() {
                let Some((sb, op3)) = hyb.cre.block(hs, sa) else {
                    continue;
                };
                let Some((sc, op2)) = Vertex::Flavor(vert.op_ann_fl).block(hs, sb) else {
                    continue;
                };
                let Some((sd, op4)) = hyb.ann.block(hs, sc) else {
                    continue;
                };
                let Some((back, op1)) = Vertex::Flavor(vert.op_cre_fl).block(hs, sd) else {
                    continue;
                };
                if back != sa {
                    continue;
                }
                let sig_sd = hs.sectors[sd].sig.as_i64() as f64;
                // i^2 for every line; the pairing sign is that of a
                // backward fermionic line and of no bosonic line, and
                // the statistics sign of the closing sector comes on
                // top for a line of either statistics (the pairing
                // sign alone is kept for the cross-check against the
                // reference descriptor)
                let prefactor = -1.0;
                let gd_sign = if hyb.fermion && hyb.backward {
                    -1.0
                } else {
                    1.0
                };
                let skel = Green2 {
                    vertex: vi,
                    sa,
                    sb,
                    sc,
                    sd,
                    op1: op1.clone(),
                    op2: op2.clone(),
                    op3: op3.clone(),
                    op4: op4.clone(),
                    lam: hyb.delta,
                    prefactor,
                    #[cfg(test)]
                    gd_sign,
                    rt_flip: gd_sign * sig_sd,
                };
                out.push(skel);
            }
        }
    }
    out
}

/// A single-particle Green's function skeleton of any order: the
/// closed loop of `2k` operators around the `k - 1` bath lines of one
/// connected chord diagram whose chord 0 is the correlator itself. The
/// vertex creation `v_0` opens the chain at the ring position 0, the
/// vertex annihilation `v_p` sits at the other end of chord 0; the
/// ring positions in between lie on the first arc of the loop, the
/// ones behind `v_p` on the second.
pub(crate) struct GreenK<'a> {
    /// The Green's function vertex this skeleton contributes to.
    pub vertex: usize,
    /// The order `k`: the number of chords, one more than the number
    /// of bath lines.
    pub order: usize,
    /// Propagator sectors: `pp_g[gs[j]]` propagates `v_j -> v_{j+1}`,
    /// `j = 0..2k - 1`; `v_{2k}` closes the loop at `v_0`.
    pub gs: Vec<usize>,
    /// Operator at `v_j`, `j = 0..2k - 1` (the closing vertex has none).
    pub ops: Vec<DenseMat>,
    /// Bath lines `(start, end, delta)` by chain index: the
    /// annihilation end `start` is the end of its chord that comes
    /// first around the ring from `v_p`, across the cut. It lies
    /// behind `v_p` when the line runs back across the cut, in front
    /// of it otherwise.
    pub lines: Vec<(usize, usize, &'a ContourGreen)>,
    /// The vertex annihilation `v_p`.
    pub p: usize,
    /// `i^k` times the statistics signs: the sign of the sector the
    /// loop closes in, `-1` per backward fermionic line and per
    /// crossing of two fermionic lines. A bosonic line carries no
    /// sign of its own: the closing sector's sign is `+1` or `-1` by
    /// the parity of its particle number and cancels the statistics
    /// sign of the closing read exactly once; a further factor per
    /// bosonic line turned loops with an odd number of bosonic lines
    /// in an even sector (every loop with three bosonic lines) into
    /// the negative of their value against `xca::evaluator`.
    pub prefactor: Complex,
}

impl<'a> GreenK<'a> {
    /// The skeleton as a chain, its propagators taken from `pp_g`. The
    /// closing vertex carries the identity on the sector the loop
    /// started from: the value of a loop is the trace over it.
    pub(crate) fn chain(&self, pp_g: &'a [PseudoGreen]) -> super::arc::Chain<'a> {
        let mut ops = self.ops.clone();
        // the loop returns to the sector in front of `v_0`
        debug_assert_eq!(
            self.ops.last().map(|o| o.nrows()),
            Some(self.ops[0].ncols()),
            "a Green's function loop returns to the sector it started from"
        );
        ops.push(DenseMat::identity(self.ops[0].ncols()));
        super::arc::Chain {
            order: self.order - 1,
            gs: self.gs.iter().map(|&s| &pp_g[s]).collect(),
            lines: self.lines.clone(),
            ops,
            phase: self.prefactor,
        }
    }
}

/// The operators at the two external points of a loop ([`loops`]): the
/// one at `v_0`, which opens the ring, and the one at the vertex
/// annihilation `v_p`.
pub(crate) trait External {
    /// The block of the operator at `v_0` acting on the sector the ring
    /// starts in: the sector it maps onto and the matrix.
    fn open(&self, hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)>;
    /// The block of the operator at `v_p` acting on the sector in front
    /// of `v_p`.
    fn close(&self, hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)>;
    /// Whether the two operators are fermionic (of odd fermion parity).
    /// An odd pair is the fermionic external line of a Green's function
    /// loop: the pairing sign of the loop counts it. An even pair (a
    /// density, a spin) is no fermionic line of the ring (TRIQS/xca
    /// `get_parity` of a bosonic correlator, the rule of
    /// `xca::Evaluator`): against the Green's function loop of the
    /// same lines its prefactor takes one factor `-1` per fermionic line
    /// that crosses the chord `v_0 -- v_p` and an overall `-1`.
    fn fermionic(&self) -> bool;
}

impl External for GfVertex {
    fn open(&self, hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)> {
        Vertex::Flavor(self.op_cre_fl)
            .block(hs, sector)
            .map(|(s, m)| (s, m.clone()))
    }
    fn close(&self, hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)> {
        Vertex::Flavor(self.op_ann_fl)
            .block(hs, sector)
            .map(|(s, m)| (s, m.clone()))
    }
    fn fermionic(&self) -> bool {
        true
    }
}

/// A pair of operators of a two-time correlator: `op_0` sits at `v_0`
/// (it opens the ring), `op_tau` at `v_p`. The operators of a pair must
/// share one fermion parity ([`correlator_vertex`]).
pub(crate) struct CorrelatorVertex<'a> {
    pub op_0: &'a crate::xca::bridge::Operator,
    pub op_tau: &'a crate::xca::bridge::Operator,
    pub fermionic: bool,
}

impl External for CorrelatorVertex<'_> {
    fn open(&self, _hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)> {
        self.op_0.blocks[sector].clone()
    }
    fn close(&self, _hs: &HilbertSpace, sector: usize) -> Option<(usize, DenseMat)> {
        self.op_tau.blocks[sector].clone()
    }
    fn fermionic(&self) -> bool {
        self.fermionic
    }
}

/// The pair `(op_0, op_tau)` of a two-time correlator. Both operators
/// must have one fermion parity each, the same one (TRIQS/xca
/// `correlator_statistics`; a ring with one odd and one even operator
/// never returns to the sector it started from). An operator without
/// blocks counts as even.
pub(crate) fn correlator_vertex<'a>(
    hs: &HilbertSpace,
    op_0: &'a crate::xca::bridge::Operator,
    op_tau: &'a crate::xca::bridge::Operator,
) -> Result<CorrelatorVertex<'a>, String> {
    let parity = |op: &crate::xca::bridge::Operator| -> Result<bool, String> {
        let mut common: Option<bool> = None;
        for (src, blk) in op.blocks.iter().enumerate() {
            if let Some((dst, _)) = blk {
                let odd = |s: usize| hs.sectors[s].npart.iter().sum::<usize>() & 1 == 1;
                if common.is_some_and(|c| c != (odd(src) ^ odd(*dst))) {
                    return Err(format!(
                        "correlator: an operator has blocks of both fermion parities (source sector {src})"
                    ));
                }
                common = Some(odd(src) ^ odd(*dst));
            }
        }
        Ok(common.unwrap_or(false))
    };
    let (p0, ptau) = (parity(op_0)?, parity(op_tau)?);
    if p0 != ptau {
        return Err("correlator: the operators must share one fermion parity".to_string());
    }
    Ok(CorrelatorVertex {
        op_0,
        op_tau,
        fermionic: p0,
    })
}

/// All Green's function skeletons of the order `k >= 1`: vertex loop,
/// topology loop, assignment of the bath lines to the chords. The
/// operator at a ring position is the annihilation one of its chord at
/// the end that comes first around the ring from the vertex
/// annihilation (across the cut), the creation one at the other; the
/// ring must return to the sector the vertex creation started from.
/// Orders 1 and 2 reproduce [`green1`] and [`green2`]. Fermion and
/// boson lines alike at every order.
pub(crate) fn green_k<'a>(
    hs: &HilbertSpace,
    verts: &[GfVertex],
    lines: &[Line<'a>],
    k: usize,
) -> Result<Vec<GreenK<'a>>, String> {
    Ok(loops(hs, verts, lines, k))
}

/// The loops of the order `k >= 1` of the two-time correlators
/// `<T A(tau) B(0)>`, one Green's function vertex per pair of `verts`
/// ([`correlator_vertex`]): [`green_k`] with the operators of the pair
/// in place of the vertex creation at `v_0` and of the vertex
/// annihilation at `v_p`.
pub(crate) fn correlator_k<'a>(
    hs: &HilbertSpace,
    verts: &[CorrelatorVertex<'a>],
    lines: &[Line<'a>],
    k: usize,
) -> Vec<GreenK<'a>> {
    loops(hs, verts, lines, k)
}

/// The skeletons of [`green_k`] and [`correlator_k`]: every ring of an
/// external pair, a topology and an assignment of the bath lines that
/// closes.
fn loops<'a, E: External>(
    hs: &HilbertSpace,
    exts: &[E],
    lines: &[Line<'a>],
    k: usize,
) -> Vec<GreenK<'a>> {
    let mut out = Vec::new();
    if k == 0 || (k > 1 && lines.is_empty()) {
        return out;
    }
    let m = k - 1;
    let nv = 2 * k;
    // `i^k`
    let mut base = Complex::ONE;
    for _ in 0..k {
        base *= Complex::I;
    }
    for (vertex, ext) in exts.iter().enumerate() {
        for topo in crate::xca::topology::connected_topologies(k) {
            let vct0 = topo.pairs[0].1;
            // the chord at every ring position, whether the position is
            // its annihilation end, and where the two ends of every
            // chord lie
            let (mut chord, mut is_ann) = (vec![0usize; nv], vec![false; nv]);
            let (mut ann_at, mut cre_at) = (vec![0usize; m], vec![0usize; m]);
            for (l, &(a, b)) in topo.pairs.iter().enumerate().skip(1) {
                // a chord with one end on each side of `v_p` runs back
                // across the cut
                let (ann, cre) = if a < vct0 && b > vct0 { (b, a) } else { (a, b) };
                chord[ann] = l - 1;
                chord[cre] = l - 1;
                is_ann[ann] = true;
                ann_at[l - 1] = ann;
                cre_at[l - 1] = cre;
            }
            let mut assign = vec![0usize; m];
            loop {
                // the statistics signs of the assignment and whether an
                // odd number of fermionic lines crosses the chord
                // `v_0 -- v_p` of the external pair
                let (mut stat, mut crossing) = (1.0f64, false);
                for (l, &i) in assign.iter().enumerate() {
                    if lines[i].fermion && lines[i].backward {
                        stat *= -1.0;
                    }
                    let (a, b) = topo.pairs[l + 1];
                    if lines[i].fermion && a < vct0 && b > vct0 {
                        crossing = !crossing;
                    }
                    for (l2, &i2) in assign.iter().enumerate().skip(l + 1) {
                        if lines[i].fermion && lines[i2].fermion {
                            let (c, d) = topo.pairs[l2 + 1];
                            if crosses(a, b, c, d) {
                                stat *= -1.0;
                            }
                        }
                    }
                }
                // walk the ring: the vertex creation opens it
                for sd in 0..hs.ns() {
                    let Some((first, op)) = ext.open(hs, sd) else {
                        continue;
                    };
                    let mut ops = vec![op];
                    let mut gs = vec![first];
                    let mut sec = first;
                    let mut closed = true;
                    for w in 1..nv {
                        let next = if w == vct0 {
                            ext.close(hs, sec)
                        } else {
                            let line = &lines[assign[chord[w]]];
                            if is_ann[w] {
                                line.ann.block(hs, sec).map(|(s, m)| (s, m.clone()))
                            } else {
                                line.cre.block(hs, sec).map(|(s, m)| (s, m.clone()))
                            }
                        };
                        let Some((dst, op)) = next else {
                            closed = false;
                            break;
                        };
                        ops.push(op);
                        if w < nv - 1 {
                            gs.push(dst);
                        }
                        sec = dst;
                    }
                    if closed && sec == sd {
                        let sig = hs.sectors[sd].sig.as_i64() as f64;
                        let parity = if ext.fermionic() || crossing {
                            1.0
                        } else {
                            -1.0
                        };
                        let prefactor = base * Complex::new(stat * sig * parity, 0.0);
                        gs.push(sd);
                        out.push(GreenK {
                            vertex,
                            order: k,
                            gs,
                            ops,
                            lines: (0..m)
                                .map(|l| (ann_at[l], cre_at[l], lines[assign[l]].delta))
                                .collect(),
                            p: vct0,
                            prefactor,
                        });
                    }
                }
                // next assignment
                let mut l = 0;
                while l < m && assign[l] + 1 == lines.len() {
                    assign[l] = 0;
                    l += 1;
                }
                if l == m {
                    break;
                }
                assign[l] += 1;
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "../../tests/units/xca/skeleton_tests.rs"]
mod tests;
