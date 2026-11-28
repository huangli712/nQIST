// Project : nQIST
// File    : src/xca/channel.rs
// Purpose : The hybridization channel view of the XCA kernels. XCA
//           shares the solver input types (`nqist::nca::{Hybridization,
//           BosonBath}`) with the NCA/OCA modules but none of their
//           kernels, diagram builders or enumerators.

use crate::hilbert::HilbertSpace;
use crate::nca::{BosonBath, Hybridization};
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::ContourGreen;

/// Vertex source of an XCA channel: a fermion c-operator flavor or a
/// sector-diagonal boson vertex (the Holstein bath).
pub(crate) enum XcaVertex<'a> {
    Flavor(usize),
    Diag(&'a [(usize, DenseMat)]),
}

/// A hybridization channel view for the XCA loops: statistics,
/// direction, propagator, and the two vertex sources.
pub(crate) struct XcaChannel<'a> {
    pub delta: &'a ContourGreen,
    pub fermion: bool,
    pub backward: bool,
    pub ann: XcaVertex<'a>,
    pub cre: XcaVertex<'a>,
}

impl XcaVertex<'_> {
    /// Block the source inserts from sector `sector`: its target sector
    /// and operator block, `None` when the source has no block there.
    pub(crate) fn block<'x>(
        &'x self,
        hs: &'x HilbertSpace,
        sector: usize,
    ) -> Option<(usize, &'x DenseMat)> {
        match self {
            XcaVertex::Flavor(f) => hs.ops[*f].block(sector).map(|(s, m)| (*s, m)),
            XcaVertex::Diag(list) => list
                .iter()
                .find(|(s, _)| *s == sector)
                .map(|(s, m)| (*s, m)),
        }
    }
}

/// The hybridization channels of the XCA kernels: the fermion lines of
/// `hybs` in order (the earlier endpoint of a line annihilates with
/// `op_ann_fl`, the later one creates with `op_cre_fl`), followed by
/// the forward and backward boson lines of the optional bath (its
/// diagonal vertex acts as both insertions).
pub(crate) fn channels<'a>(
    hybs: &[Hybridization<'a>],
    bath: Option<&'a BosonBath>,
) -> Vec<XcaChannel<'a>> {
    let mut list: Vec<XcaChannel<'a>> = hybs
        .iter()
        .map(|h| XcaChannel {
            delta: h.delta,
            fermion: h.fermion,
            backward: h.backward,
            ann: XcaVertex::Flavor(h.op_ann_fl),
            cre: XcaVertex::Flavor(h.op_cre_fl),
        })
        .collect();
    if let Some(b) = bath {
        for (delta, backward) in [(&b.d0, false), (&b.d0_cc, true)] {
            list.push(XcaChannel {
                delta,
                fermion: false,
                backward,
                ann: XcaVertex::Diag(&b.blocks),
                cre: XcaVertex::Diag(&b.blocks),
            });
        }
    }
    list
}

#[cfg(test)]
mod tests {
    use super::XcaVertex;
    use crate::hilbert::{HilbertSpace, SectorClass, build};
    use crate::nca::{BosonBath, Hybridization};
    use kadanoffbaym::complex::Complex;
    use kadanoffbaym::types::{Contour, ContourGreen, Sign};

    const BETA: f64 = 5.0;

    /// A one-orbital Hilbert space with a forward and a backward
    /// hybridization line.
    struct Lines {
        hs: HilbertSpace,
        delta: ContourGreen,
        delta_cc: ContourGreen,
    }

    impl Lines {
        fn new() -> Self {
            let contour = Contour::new(4, 16, 1, 1, 0.08, BETA);
            Lines {
                hs: build(1, SectorClass::SpinResolved),
                delta: ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO),
                delta_cc: ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO),
            }
        }

        fn hybs(&self) -> Vec<Hybridization<'_>> {
            vec![
                Hybridization {
                    delta: &self.delta,
                    op_cre_fl: self.hs.flavor(0, 0, true),
                    op_ann_fl: self.hs.flavor(0, 0, false),
                    fermion: true,
                    backward: false,
                },
                Hybridization {
                    delta: &self.delta_cc,
                    op_cre_fl: self.hs.flavor(0, 0, false),
                    op_ann_fl: self.hs.flavor(0, 0, true),
                    fermion: true,
                    backward: true,
                },
            ]
        }
    }

    /// A bath with one Einstein phonon coupled through the docc vertex.
    fn bath(hs: &HilbertSpace) -> BosonBath {
        let d0 = crate::boson::green_from_eps_phonon(4, 16, BETA, 0.08, 1.0);
        let contour = Contour::new(4, 16, 1, 1, 0.08, BETA);
        let mut d0_cc = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
        crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
        BosonBath {
            d0,
            d0_cc,
            blocks: crate::boson::docc_blocks(hs),
        }
    }

    #[test]
    fn fermion_lines_keep_their_fields_and_vertex_flavors() {
        // Given: one forward and one backward fermion line, no boson bath
        let lines = Lines::new();
        let hybs = lines.hybs();
        // When: the channels are enumerated
        let got = super::channels(&hybs, None);
        // Then: one channel per line, in order, with the line's fields
        assert_eq!(got.len(), 2);
        for (c, h) in got.iter().zip(&hybs) {
            assert!(std::ptr::eq(c.delta, h.delta));
            assert_eq!(c.fermion, h.fermion);
            assert_eq!(c.backward, h.backward);
            assert!(matches!(c.ann, XcaVertex::Flavor(f) if f == h.op_ann_fl));
            assert!(matches!(c.cre, XcaVertex::Flavor(f) if f == h.op_cre_fl));
        }
        assert!(!got[0].backward);
        assert!(got[1].backward);
    }

    #[test]
    fn boson_lines_follow_the_fermion_lines() {
        // Given: the fermion lines and a bath with one diagonal vertex
        let lines = Lines::new();
        let hybs = lines.hybs();
        let bath = bath(&lines.hs);
        // When: the channels are enumerated with the bath
        let got = super::channels(&hybs, Some(&bath));
        // Then: two boson lines after the fermion lines, forward first,
        // the diagonal vertex acting as both insertions
        assert_eq!(got.len(), 4);
        let (fwd, bwd) = (&got[2], &got[3]);
        assert!(std::ptr::eq(fwd.delta, &bath.d0));
        assert!(!fwd.backward);
        assert!(std::ptr::eq(bwd.delta, &bath.d0_cc));
        assert!(bwd.backward);
        for c in [fwd, bwd] {
            assert!(!c.fermion);
            let (XcaVertex::Diag(a), XcaVertex::Diag(b)) = (&c.ann, &c.cre) else {
                panic!("boson line must insert through the diagonal vertex");
            };
            assert!(a.as_ptr() == bath.blocks.as_ptr() && a.len() == bath.blocks.len());
            assert!(b.as_ptr() == bath.blocks.as_ptr() && b.len() == bath.blocks.len());
        }
    }

    #[test]
    fn vertex_block_reads_flavor_operator_and_diagonal_list() {
        // Given: the creation flavor of orbital 0 and the docc blocks
        let lines = Lines::new();
        let cre = lines.hs.flavor(0, 0, true);
        let blocks = crate::boson::docc_blocks(&lines.hs);
        // Then: the flavor source returns the Hilbert-space block
        let flavor = XcaVertex::Flavor(cre);
        for s in 0..lines.hs.ns() {
            let want = lines.hs.ops[cre].block(s).map(|(t, _)| *t);
            assert_eq!(flavor.block(&lines.hs, s).map(|(t, _)| t), want);
        }
        // and the diagonal source returns the block listed for its
        // sector, none for a sector without a block
        let diag = XcaVertex::Diag(&blocks);
        let (s0, _) = blocks[0];
        let got = diag.block(&lines.hs, s0).map(|(_, b)| b);
        assert!(got.is_some_and(|b| std::ptr::eq(b, &blocks[0].1)));
        let absent = (0..lines.hs.ns()).find(|s| blocks.iter().all(|(t, _)| t != s));
        assert!(absent.is_none_or(|s| diag.block(&lines.hs, s).is_none()));
    }
}
