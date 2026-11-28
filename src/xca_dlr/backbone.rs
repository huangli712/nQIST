// Project : nQIST
// File    : src/xca_dlr/backbone.rs
// Purpose : SOE-decomposed skeleton diagrams (backbones)

//! A "backbone" is one sum-of-exponentials-decomposed skeleton diagram of
//! a given topology, fixed by integer choices (TRIQS/xca `backbone.cpp`):
//! the directions of the hybridization lines, the pole index of every
//! interior line and the flavour index on its two vertices.
//!
//! The `2m` vertices lie on the contour ring `0 .. 2m-1`; line `i` joins
//! the vertices `topology[i]`. For the self-energy, line 0 touches vertex
//! 0: it is the "special" line, kept on the nodes as a pointwise factor.
//! Every other line `i >= 1` is separated by step 4(a)/(b) of the
//! reference into vertex kernels `K^+/-` and a prefactor of inverse
//! powers of `K^+/-_l(0)`.

use super::topology::Topology;

/// One SOE-decomposed skeleton diagram.
#[derive(Clone, Debug)]
pub struct Backbone {
    /// Order: the number of hybridization lines.
    pub m: usize,
    /// Whether this is a single-particle Green's function diagram, with
    /// no hybridization line at vertex 0.
    pub correlator: bool,
    /// The two vertices of every line, `(lower, upper)`.
    pub topology: Vec<(usize, usize)>,
    /// Direction of every line: 1 forward, 0 backward, -1 none (the
    /// absent line at vertex 0 of a correlator).
    pub fb: Vec<i32>,
    /// Pole index of every interior line `x` (line `x + 1`).
    pub pole_inds: Vec<usize>,
    /// Flavour index at every vertex; `None` at vertex 0 and at the
    /// vertex connected to it.
    pub orb: Vec<Option<usize>>,
    /// Whether the operator at every vertex is barred (on the reflected
    /// segment).
    pub bar: Vec<bool>,
    /// Whether the operator at every vertex is a creation operator.
    pub dag: Vec<bool>,
    /// Sign of the vertex kernel `K^+/-` at every vertex: +1, -1, or 0
    /// for none.
    pub ksign: Vec<i32>,
    /// The interior line whose pole belongs to the vertex kernel and the
    /// barred operator at every vertex.
    pub hyb_ind: Vec<usize>,
    /// `K^+/-` on the edges: `edges[e * (m - 1) + x]` is the sign of the
    /// kernel of interior line `x` on the edge `e` (between the vertices
    /// `e` and `e + 1`), 0 for none.
    pub edges: Vec<i32>,
    /// Sign of the prefactor.
    pub prefactor_sign: i32,
    /// Sign of `K^+/-_l(0)` in the prefactor for every interior line.
    pub prefactor_ksign: Vec<i32>,
    /// Exponent of `K^+/-_l(0)` in the prefactor for every interior line.
    pub prefactor_kexp: Vec<usize>,
}

impl Backbone {
    /// For the topology, whose line 0 must touch vertex 0.
    pub fn new(topology: &Topology, correlator: bool) -> Result<Backbone, String> {
        let m = topology.pairs.len();
        if m == 0 || topology.pairs.iter().any(|&(lo, hi)| lo >= hi) || topology.pairs[0].0 != 0 {
            return Err(
                "the topology must have its line 0 at vertex 0 and pairs (lower, upper) with lower < upper"
                    .to_string(),
            );
        }
        let nv = 2 * m;
        Ok(Backbone {
            m,
            correlator,
            topology: topology.pairs.clone(),
            fb: vec![-1; m],
            pole_inds: vec![0; m - 1],
            orb: vec![None; nv],
            bar: vec![false; nv],
            dag: vec![false; nv],
            ksign: vec![0; nv],
            hyb_ind: vec![0; nv],
            edges: vec![0; (nv - 1) * (m - 1)],
            prefactor_sign: 1,
            prefactor_ksign: vec![0; m - 1],
            prefactor_kexp: vec![0; m - 1],
        })
    }

    /// The number of backbones with `n` flavours and `np` poles:
    /// `2^(m or m-1) n^(m-1) np^(m-1)`.
    pub fn n_backbones(&self, n: usize, np: usize) -> usize {
        let interior = self.m - 1;
        let directions = if self.correlator { interior } else { self.m };
        (1usize << directions) * n.pow(interior as u32) * np.pow(interior as u32)
    }

    /// Selects the backbone number `f_ix` with the little-endian digits
    /// `f_ix = o_ix + n^(m-1) p_ix + (n P)^(m-1) fb_ix`: the flavour,
    /// pole and direction indices.
    pub fn set_flat_index(&mut self, f_ix: usize, n: usize, poles: &[f64]) {
        let interior = self.m - 1;
        let o_max = n.pow(interior as u32);
        let p_max = poles.len().pow(interior as u32);
        let o_ix = f_ix % o_max;
        let rest = f_ix / o_max;
        let p_ix = rest % p_max;
        let fb_ix = rest / p_max;
        self.set_directions(fb_ix);
        self.set_pole_inds(p_ix, poles);
        self.set_orb_inds(o_ix, n);
    }

    /// The directions from the binary number `fb_ix` (little-endian over
    /// the lines; a correlator has no digit for line 0) and the operator
    /// flags that follow from them.
    fn set_directions(&mut self, fb_ix: usize) {
        let m = self.m;
        let vct0 = self.topology[0].1;
        for i in 0..(if self.correlator { m - 1 } else { m }) {
            let digit = if self.correlator { i + 1 } else { i };
            self.fb[digit] = ((fb_ix >> i) & 1) as i32;
        }
        self.bar[0] = false;
        self.bar[vct0] = false;
        if self.correlator {
            // creation operator on vertex 0, annihilation on the vertex
            // connected to it
            self.fb[0] = -1;
            self.dag[0] = true;
            self.dag[vct0] = false;
        } else if self.fb[0] == 1 {
            // forward special line: annihilation on vertex 0, creation on
            // the vertex connected to it
            self.dag[0] = false;
            self.dag[vct0] = true;
        } else {
            self.dag[0] = true;
            self.dag[vct0] = false;
        }
        for i in 1..m {
            let (lo, hi) = self.topology[i];
            self.bar[lo] = false;
            self.bar[hi] = true;
            let forward = self.fb[i] == 1;
            self.dag[lo] = !forward;
            self.dag[hi] = forward;
        }
    }

    /// The pole indices from the little-endian number `p_ix` over the
    /// interior lines, and the vertex kernels, edge kernels and
    /// prefactor that follow from them and the directions (step 4(a)/(b)
    /// of the reference, with the poles scaled by `beta`).
    fn set_pole_inds(&mut self, p_ix: usize, poles: &[f64]) {
        let m = self.m;
        self.pole_inds.fill(0);
        self.ksign.fill(0);
        self.hyb_ind.fill(0);
        self.edges.fill(0);
        self.prefactor_sign = 1;
        self.prefactor_ksign.fill(0);
        self.prefactor_kexp.fill(0);
        let mut rest = p_ix;
        for x in 0..m - 1 {
            self.pole_inds[x] = rest % poles.len();
            rest /= poles.len();
        }
        for i in 1..m {
            let x = i - 1;
            let (lo, hi) = self.topology[i];
            let pole = poles[self.pole_inds[x]];
            if self.fb[i] == 1 {
                if pole <= 0.0 {
                    // K^- F at the lower vertex, K^+ Fbar^dag at the upper
                    // vertex; divide by K^-(0)
                    self.hyb_ind[lo] = x;
                    self.ksign[lo] = -1;
                    self.hyb_ind[hi] = x;
                    self.ksign[hi] = 1;
                    self.prefactor_ksign[x] = -1;
                    self.prefactor_kexp[x] = 1;
                } else {
                    // Fbar at the upper vertex, K^+ on every edge in
                    // between; divide by (K^+(0))^(#edges - 1)
                    self.hyb_ind[hi] = x;
                    for e in lo..hi {
                        self.edges[e * (m - 1) + x] = 1;
                    }
                    self.prefactor_ksign[x] = 1;
                    self.prefactor_kexp[x] = hi - lo - 1;
                }
            } else {
                self.prefactor_sign *= -1;
                if pole >= 0.0 {
                    // K^+ F^dag at the lower vertex, K^- Fbar at the upper
                    // vertex; divide by K^+(0)
                    self.hyb_ind[lo] = x;
                    self.ksign[lo] = 1;
                    self.hyb_ind[hi] = x;
                    self.ksign[hi] = -1;
                    self.prefactor_ksign[x] = 1;
                    self.prefactor_kexp[x] = 1;
                } else {
                    // Fbar at the upper vertex, K^- on every edge in
                    // between; divide by (K^-(0))^(#edges - 1)
                    self.hyb_ind[hi] = x;
                    for e in lo..hi {
                        self.edges[e * (m - 1) + x] = -1;
                    }
                    self.prefactor_ksign[x] = -1;
                    self.prefactor_kexp[x] = hi - lo - 1;
                }
            }
        }
    }

    /// The flavour indices from the little-endian number `o_ix` over the
    /// interior lines; both vertices of a line carry the same index.
    fn set_orb_inds(&mut self, o_ix: usize, n: usize) {
        self.orb.fill(None);
        let mut rest = o_ix;
        for i in 1..self.m {
            let (lo, hi) = self.topology[i];
            self.orb[lo] = Some(rest % n);
            self.orb[hi] = self.orb[lo];
            rest /= n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xca_dlr::topology::connected_topologies;

    #[test]
    fn flat_indices_decode_into_the_reference_rules() {
        // order 2: lines (0, 2) and (1, 3), two flavours, poles -1.5 and +0.5
        let topo = &connected_topologies(2)[0];
        assert_eq!(topo.pairs, vec![(0, 2), (1, 3)]);
        let (n, poles) = (2usize, &[-1.5, 0.5][..]);
        let mut bb = Backbone::new(topo, false).unwrap();
        assert_eq!(bb.n_backbones(n, poles.len()), 16);
        // f_ix = o_ix + n p_ix + n P fb_ix
        for f_ix in 0..16 {
            bb.set_flat_index(f_ix, n, poles);
            let (o, p, fb) = (f_ix % 2, (f_ix / 2) % 2, f_ix / 4);
            assert_eq!(bb.orb, vec![None, Some(o), None, Some(o)], "f_ix {f_ix}");
            assert_eq!(bb.pole_inds, vec![p], "f_ix {f_ix}");
            assert_eq!(
                (bb.fb[0], bb.fb[1]),
                (((fb & 1) as i32), ((fb >> 1) & 1) as i32),
                "f_ix {f_ix}"
            );
            assert_eq!((bb.bar[1], bb.bar[3]), (false, true), "f_ix {f_ix}");
        }
        // o = 0, p = 0, fb = 0: both lines backward, pole < 0: step 4(b)
        bb.set_flat_index(0, n, poles);
        assert_eq!(
            (bb.dag[0], bb.dag[2], bb.dag[1], bb.dag[3]),
            (true, false, true, false)
        );
        assert_eq!(bb.ksign, vec![0, 0, 0, 0]);
        assert_eq!(bb.hyb_ind, vec![0, 0, 0, 0]);
        assert_eq!(bb.edges, vec![0, -1, -1]);
        assert_eq!(
            (
                bb.prefactor_sign,
                bb.prefactor_ksign.clone(),
                bb.prefactor_kexp.clone()
            ),
            (-1, vec![-1], vec![1])
        );
        // o = 1, p = 1, fb = 0: backward interior line, pole > 0: step 4(a)
        bb.set_flat_index(3, n, poles);
        assert_eq!(
            (bb.hyb_ind[1], bb.ksign[1], bb.hyb_ind[3], bb.ksign[3]),
            (0, 1, 0, -1)
        );
        assert_eq!(bb.edges, vec![0, 0, 0]);
        assert_eq!(
            (
                bb.prefactor_sign,
                bb.prefactor_ksign.clone(),
                bb.prefactor_kexp.clone()
            ),
            (-1, vec![1], vec![1])
        );
        // o = 0, p = 0, fb = 3: both lines forward, pole < 0: step 4(a)
        bb.set_flat_index(12, n, poles);
        assert_eq!(
            (bb.dag[0], bb.dag[2], bb.dag[1], bb.dag[3]),
            (false, true, false, true)
        );
        assert_eq!(
            (bb.hyb_ind[1], bb.ksign[1], bb.hyb_ind[3], bb.ksign[3]),
            (0, -1, 0, 1)
        );
        assert_eq!(
            (
                bb.prefactor_sign,
                bb.prefactor_ksign.clone(),
                bb.prefactor_kexp.clone()
            ),
            (1, vec![-1], vec![1])
        );
        // o = 1, p = 1, fb = 3: forward interior line, pole > 0: step 4(b)
        bb.set_flat_index(15, n, poles);
        assert_eq!((bb.hyb_ind[3], bb.ksign[3]), (0, 0));
        assert_eq!(bb.edges, vec![0, 1, 1]);
        assert_eq!(
            (
                bb.prefactor_sign,
                bb.prefactor_ksign.clone(),
                bb.prefactor_kexp.clone()
            ),
            (1, vec![1], vec![1])
        );
        println!(
            "order-2 backbone: 16 flat indices decoded, steps 4(a) and 4(b) set as in TRIQS/xca"
        );
    }

    #[test]
    fn correlator_backbones_have_no_line_at_vertex_zero() {
        let topo = &connected_topologies(3)[0];
        let (n, poles) = (3usize, &[-1.0, 2.0][..]);
        let sigma = Backbone::new(topo, false).unwrap();
        let mut corr = Backbone::new(topo, true).unwrap();
        assert_eq!(sigma.n_backbones(n, poles.len()), 8 * 9 * 4);
        assert_eq!(corr.n_backbones(n, poles.len()), 4 * 9 * 4);
        corr.set_flat_index(corr.n_backbones(n, poles.len()) - 1, n, poles);
        assert_eq!(corr.fb, vec![-1, 1, 1]);
        assert_eq!((corr.dag[0], corr.orb[0]), (true, None));
        assert_eq!(
            corr.orb[corr.topology[0].1], None,
            "the vertex connected to 0 carries no flavour"
        );
        // every vertex other than 0 and its partner has a flavour
        let vct0 = corr.topology[0].1;
        assert!(
            (0..6)
                .filter(|&v| v != 0 && v != vct0)
                .all(|v| corr.orb[v].is_some())
        );
    }
}
