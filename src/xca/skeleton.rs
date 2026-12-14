// Project : nQIST (real-time XCA)
// File    : src/xca/skeleton.rs
// Purpose : the XCA side of the skeletons enumerated by
//           `crate::skeleton`: the arc chain of a Green's function
//           loop and the two-time correlator pairs.

use crate::hilbert::HilbertSpace;
use crate::skeleton::{External, GreenK, Line};
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::PseudoGreen;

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

/// The loops of the order `k >= 1` of the two-time correlators
/// `<T A(tau) B(0)>`, one Green's function vertex per pair of `verts`
/// ([`correlator_vertex`]): `crate::skeleton::green_k` with the operators of the pair
/// in place of the vertex creation at `v_0` and of the vertex
/// annihilation at `v_p`.
pub(crate) fn correlator_k<'a>(
    hs: &HilbertSpace,
    verts: &[CorrelatorVertex<'a>],
    lines: &[Line<'a>],
    k: usize,
) -> Vec<GreenK<'a>> {
    crate::skeleton::loops(hs, verts, lines, k)
}
