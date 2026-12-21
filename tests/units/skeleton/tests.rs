// Project : nQIST
// File    : tests/units/xca/skeleton_tests.rs
// Purpose : the `tests` module of `src/xca/skeleton.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hilbert::{SectorClass, build};
use crate::xca::skeleton::{correlator_k, correlator_vertex};
use kadanoffbaym::types::{Contour, Sign};

fn bath(ntau: i64, beta: f64) -> (ContourGreen, ContourGreen) {
    let contour = Contour::new(4, ntau, 1, 1, 0.08, beta);
    (
        ContourGreen::new(&contour, Sign::Bose, Complex::ZERO),
        ContourGreen::new(&contour, Sign::Bose, Complex::ZERO),
    )
}

/// `norb` orbitals, each coupled to a forward and a backward
/// fermion line, plus one inter-orbital line for `norb >= 2`.
fn channels<'a>(
    hs: &HilbertSpace,
    norb: usize,
    d: &'a ContourGreen,
    dcc: &'a ContourGreen,
) -> Vec<Hybridization<'a>> {
    let mut out = Vec::new();
    for orb in 0..norb {
        for spin in 0..2 {
            let (c, cd) = (hs.flavor(orb, spin, false), hs.flavor(orb, spin, true));
            out.push(Hybridization {
                delta: d,
                op_cre_fl: cd,
                op_ann_fl: c,
                fermion: true,
                backward: false,
            });
            out.push(Hybridization {
                delta: dcc,
                op_cre_fl: c,
                op_ann_fl: cd,
                fermion: true,
                backward: true,
            });
        }
    }
    if norb >= 2 {
        out.push(Hybridization {
            delta: d,
            op_cre_fl: hs.flavor(1, 0, true),
            op_ann_fl: hs.flavor(0, 0, false),
            fermion: true,
            backward: false,
        });
    }
    out
}

fn same_block(a: &DenseMat, b: &DenseMat) -> bool {
    a.raw() == b.raw()
}

#[test]
fn order_1_skeletons_match_the_nca_enumeration() {
    for norb in [1, 2] {
        let hs = build(norb, SectorClass::SpinResolved);
        let (d, dcc) = bath(8, 5.0);
        let (d2, dcc2) = bath(8, 5.0);
        let pp_ints = channels(&hs, norb, &d, &dcc);
        let boson = BosonBath {
            d0: d2,
            d0_cc: dcc2,
            blocks: crate::boson::docc_blocks(&hs),
        };
        for with_bath in [false, true] {
            let mine = sigma1(&hs, &lines(&pp_ints, with_bath.then_some(&boson)));
            let reference: Vec<_> = crate::ppsc::nca::build_sigma_diagrams(&hs, &pp_ints)
                .into_iter()
                .map(|s| (s.out, s.sa, s.delta as *const _, s.op1, s.op2, s.prefactor))
                .collect();
            let mine: Vec<_> = mine
                .into_iter()
                .map(|s| (s.out, s.sa, s.delta as *const _, s.op1, s.op2, s.prefactor))
                .collect();
            let boson_per_sector = |ss: usize| {
                2 * usize::from(with_bath) * boson.blocks.iter().filter(|(s, _)| *s == ss).count()
            };
            assert_eq!(
                mine.len(),
                reference.len() + (0..hs.ns()).map(boson_per_sector).sum::<usize>(),
                "norb={norb} bath={with_bath}"
            );
            // per sector: the fermion skeletons in the reference order,
            // then the boson pair (forward, backward) per vertex block
            for ss in 0..hs.ns() {
                let mine_ss: Vec<_> = mine.iter().filter(|s| s.0 == ss).collect();
                let reference_ss: Vec<_> = reference.iter().filter(|s| s.0 == ss).collect();
                let nf = reference_ss.len();
                assert_eq!(mine_ss.len(), nf + boson_per_sector(ss));
                for (a, b) in mine_ss[..nf].iter().zip(&reference_ss) {
                    assert_eq!(a.1, b.1);
                    assert!(std::ptr::eq(a.2, b.2), "bath function");
                    assert!(
                        same_block(&a.3, &b.3) && same_block(&a.4, &b.4),
                        "operators"
                    );
                    assert_eq!(a.5, b.5, "prefactor");
                }
                if with_bath {
                    for e in &mine_ss[nf..] {
                        assert_eq!(e.1, ss);
                        assert_eq!(e.5, Complex::I);
                    }
                }
            }
        }
    }
}

#[test]
fn order_2_skeletons_match_the_oca_enumeration() {
    for norb in [1, 2] {
        let hs = build(norb, SectorClass::SpinResolved);
        let (d, dcc) = bath(8, 5.0);
        let (d2, dcc2) = bath(8, 5.0);
        let pp_ints = channels(&hs, norb, &d, &dcc);
        let boson = BosonBath {
            d0: d2,
            d0_cc: dcc2,
            blocks: crate::boson::docc_blocks(&hs),
        };
        for with_bath in [false, true] {
            let lines = lines(&pp_ints, with_bath.then_some(&boson));
            let mine: Vec<_> = sigma2(&hs, &lines)
                .into_iter()
                .map(|s| {
                    (
                        s.out,
                        s.sa,
                        s.sb,
                        s.sc,
                        s.sig,
                        s.lam1 as *const _,
                        s.lam2 as *const _,
                        s.op1,
                        s.op2,
                        s.op3,
                        s.op4,
                        s.prefactor,
                    )
                })
                .collect();
            let oca_lines =
                crate::ppsc::oca::channels_with_bath(&pp_ints, with_bath.then_some(&boson));
            let reference: Vec<_> =
                crate::ppsc::oca::build_sigma_diagrams_oca_channels(&hs, &oca_lines)
                    .into_iter()
                    .map(|s| {
                        (
                            s.out,
                            s.sa,
                            s.sb,
                            s.sc,
                            s.sig,
                            s.lam1 as *const _,
                            s.lam2 as *const _,
                            s.op1,
                            s.op2,
                            s.op3,
                            s.op4,
                            s.prefactor,
                        )
                    })
                    .collect();
            assert_eq!(mine.len(), reference.len(), "norb={norb} bath={with_bath}");
            for (a, b) in mine.iter().zip(&reference) {
                assert_eq!(
                    (a.0, a.1, a.2, a.3, a.4),
                    (b.0, b.1, b.2, b.3, b.4),
                    "sectors"
                );
                assert!(
                    std::ptr::eq(a.5, b.5) && std::ptr::eq(a.6, b.6),
                    "bath functions"
                );
                assert!(
                    same_block(&a.7, &b.7)
                        && same_block(&a.8, &b.8)
                        && same_block(&a.9, &b.9)
                        && same_block(&a.10, &b.10),
                    "operators"
                );
                assert_eq!(a.11, b.11, "prefactor");
            }
        }
    }
}

/// [`sigma_m`] reproduces the order-1 and order-2 enumerations,
/// entry by entry and in their order.
#[test]
fn general_order_skeletons_reproduce_orders_1_and_2() {
    for norb in [1, 2] {
        let hs = build(norb, SectorClass::SpinResolved);
        let (d, dcc) = bath(8, 5.0);
        let (d2, dcc2) = bath(8, 5.0);
        let pp_ints = channels(&hs, norb, &d, &dcc);
        let boson = BosonBath {
            d0: d2,
            d0_cc: dcc2,
            blocks: crate::boson::docc_blocks(&hs),
        };
        for with_bath in [false, true] {
            let lines = lines(&pp_ints, with_bath.then_some(&boson));
            let reference: Vec<_> = sigma1(&hs, &lines)
                .iter()
                .map(|s| {
                    (
                        s.out,
                        s.sa,
                        s.delta as *const _,
                        s.op1.raw().to_vec(),
                        s.op2.raw().to_vec(),
                        s.prefactor,
                    )
                })
                .collect();
            let mine: Vec<_> = sigma_m(&hs, &lines, 1)
                .iter()
                .map(|s| {
                    (
                        s.out,
                        s.gs[0],
                        s.lines[0].2 as *const _,
                        s.ops[1].raw().to_vec(),
                        s.ops[0].raw().to_vec(),
                        s.prefactor,
                    )
                })
                .collect();
            assert_eq!(mine, reference, "norb={norb} bath={with_bath} order 1");
            let reference: Vec<_> = sigma2(&hs, &lines)
                .iter()
                .map(|s| {
                    (
                        s.out,
                        s.sc,
                        s.sb,
                        s.sa,
                        s.lam2 as *const _,
                        s.lam1 as *const _,
                        s.op4.raw().to_vec(),
                        s.op3.raw().to_vec(),
                        s.op2.raw().to_vec(),
                        s.op1.raw().to_vec(),
                        s.prefactor,
                    )
                })
                .collect();
            let mine: Vec<_> = sigma_m(&hs, &lines, 2)
                .iter()
                .map(|s| {
                    (
                        s.out,
                        s.gs[0],
                        s.gs[1],
                        s.gs[2],
                        s.lines[0].2 as *const _,
                        s.lines[1].2 as *const _,
                        s.ops[0].raw().to_vec(),
                        s.ops[1].raw().to_vec(),
                        s.ops[2].raw().to_vec(),
                        s.ops[3].raw().to_vec(),
                        s.prefactor,
                    )
                })
                .collect();
            assert_eq!(mine, reference, "norb={norb} bath={with_bath} order 2");
        }
    }
}

/// Every vertex of an order-3 skeleton is the end of exactly one
/// of its three lines.
#[test]
fn order_3_skeletons_are_closed_chains() {
    let hs = build(1, SectorClass::SpinResolved);
    let (d, dcc) = bath(8, 5.0);
    let lines = lines(&channels(&hs, 1, &d, &dcc), None);
    let sks = sigma_m(&hs, &lines, 3);
    assert!(!sks.is_empty(), "no order-3 skeleton closes");
    for sk in &sks {
        assert_eq!((sk.order, sk.ops.len(), sk.gs.len()), (3, 6, 5));
        let mut ends = vec![0usize; 6];
        assert_eq!(sk.lines.len(), 3);
        for &(a, b, _) in &sk.lines {
            assert!(a < b && b <= 5);
            ends[a] += 1;
            ends[b] += 1;
        }
        assert_eq!(ends, vec![1; 6]);
        assert_eq!(sk.prefactor.abs(), 1.0);
    }
}

#[test]
fn green_skeletons_match_the_nca_and_oca_enumerations() {
    for norb in [1, 2] {
        let hs = build(norb, SectorClass::SpinResolved);
        let (d, dcc) = bath(8, 5.0);
        let (d2, dcc2) = bath(8, 5.0);
        let pp_ints = channels(&hs, norb, &d, &dcc);
        let boson = BosonBath {
            d0: d2,
            d0_cc: dcc2,
            blocks: crate::boson::docc_blocks(&hs),
        };
        let verts: Vec<GfVertex> = (0..norb)
            .flat_map(|orb| {
                [0, 1].map(|spin| GfVertex {
                    op_ann_fl: hs.flavor(orb, spin, false),
                    op_cre_fl: hs.flavor(orb, spin, true),
                })
            })
            .collect();

        let mine: Vec<_> = green1(&hs, &verts)
            .into_iter()
            .map(|g| (g.vertex, g.sa, g.sb, g.op1, g.op2, g.prefactor))
            .collect();
        let reference: Vec<_> = crate::ppsc::nca::build_gf_diagrams(&hs, &verts)
            .into_iter()
            .map(|g| (g.vertex, g.sa, g.sb, g.op1, g.op2, g.prefactor))
            .collect();
        assert_eq!(mine.len(), reference.len(), "norb={norb}");
        for (a, b) in mine.iter().zip(&reference) {
            assert_eq!((a.0, a.1, a.2), (b.0, b.1, b.2));
            assert!(same_block(&a.3, &b.3) && same_block(&a.4, &b.4));
            assert_eq!(a.5, b.5);
        }

        for with_bath in [false, true] {
            let lines = lines(&pp_ints, with_bath.then_some(&boson));
            let mine: Vec<_> = green2(&hs, &verts, &lines)
                .into_iter()
                .map(|g| {
                    let line = lines
                        .iter()
                        .find(|l| std::ptr::eq(l.delta, g.lam))
                        .expect("the line of the skeleton");
                    (
                        g.vertex,
                        g.sa,
                        g.sb,
                        g.sc,
                        g.sd,
                        g.lam as *const _,
                        g.op1,
                        g.op2,
                        g.op3,
                        g.op4,
                        g.prefactor,
                        g.gd_sign,
                        g.rt_flip,
                        line.fermion,
                    )
                })
                .collect();
            let oca_lines =
                crate::ppsc::oca::channels_with_bath(&pp_ints, with_bath.then_some(&boson));
            let reference: Vec<_> =
                crate::ppsc::oca::build_gf_diagrams_oca_channels(&hs, &verts, &oca_lines)
                    .into_iter()
                    .map(|g| {
                        (
                            g.vertex,
                            g.sa,
                            g.sb,
                            g.sc,
                            g.sd,
                            g.lam as *const _,
                            g.op1,
                            g.op2,
                            g.op3,
                            g.op4,
                            g.prefactor,
                            g.gd_sign,
                            g.rt_flip,
                        )
                    })
                    .collect();
            assert_eq!(mine.len(), reference.len(), "norb={norb} bath={with_bath}");
            for (a, b) in mine.iter().zip(&reference) {
                assert_eq!((a.0, a.1, a.2, a.3, a.4), (b.0, b.1, b.2, b.3, b.4));
                assert!(std::ptr::eq(a.5, b.5), "bath function");
                assert!(
                    same_block(&a.6, &b.6)
                        && same_block(&a.7, &b.7)
                        && same_block(&a.8, &b.8)
                        && same_block(&a.9, &b.9)
                );
                if a.13 {
                    assert_eq!((a.10, a.11, a.12), (b.10, b.11, b.12));
                } else {
                    // a bosonic line: both descriptors give the real-time
                    // kernels `prefactor * rt_flip = -sig_sd`, the sign of
                    // the closing sector riding on `rt_flip` here and on
                    // the prefactor in the native enumeration (which
                    // factors its Matsubara kernel with the sector sign
                    // twice, `prefactor = gd_sign = sig_sd`)
                    let xi = b.11;
                    assert!((xi * xi - 1.0).abs() < 1e-15, "the sector sign");
                    assert_eq!((b.10, b.12), (xi, -1.0), "the native bosonic descriptor");
                    assert_eq!((a.10, a.11, a.12), (-1.0, 1.0, xi));
                    assert_eq!(a.10 * a.12, b.10 * b.12, "the real-time factor");
                }
            }
        }
    }
}

/// `correlator_k` with the operators of a Green's function vertex
/// (`c^dag` at `v_0`, `c` at `v_p`) is `green_k`: the same
/// skeletons at every order, the prefactors included.
#[test]
fn correlator_k_reproduces_green_k_for_an_odd_pair() {
    for norb in [1, 2] {
        let hs = build(norb, SectorClass::SpinResolved);
        let (d, dcc) = bath(8, 5.0);
        let pp_ints = channels(&hs, norb, &d, &dcc);
        let lines = lines(&pp_ints, None);
        let mode = 0;
        let cre =
            crate::xca::bridge::Operator::from_terms(&hs, &[(Complex::ONE, vec![(mode, true)])])
                .unwrap();
        let ann =
            crate::xca::bridge::Operator::from_terms(&hs, &[(Complex::ONE, vec![(mode, false)])])
                .unwrap();
        let pairs = [correlator_vertex(&hs, &cre, &ann).unwrap()];
        assert!(pairs[0].fermionic);
        let verts = [GfVertex {
            op_ann_fl: hs.flavor(0, 0, false),
            op_cre_fl: hs.flavor(0, 0, true),
        }];
        for k in 1..=3 {
            let g = green_k(&hs, &verts, &lines, k).unwrap();
            let c = correlator_k(&hs, &pairs, &lines, k);
            assert!(!g.is_empty(), "the order {k} has loops");
            assert_eq!(c.len(), g.len(), "norb {norb}, the order {k}");
            for (r, s) in c.iter().zip(&g) {
                assert_eq!(
                    (&r.gs, r.vertex, r.order, r.p),
                    (&s.gs, s.vertex, s.order, s.p)
                );
                assert_eq!(r.lines.len(), s.lines.len());
                for (a, b) in r.lines.iter().zip(&s.lines) {
                    assert!(a.0 == b.0 && a.1 == b.1 && std::ptr::eq(a.2, b.2));
                }
                assert_eq!(r.ops.len(), s.ops.len());
                for (a, b) in r.ops.iter().zip(&s.ops) {
                    assert!(same_block(a, b));
                }
                assert_eq!(r.prefactor, s.prefactor);
            }
        }
    }
}

/// An even pair (a spin, a density) is no fermionic line of the
/// ring: its loops stay in the sector they start from, `op_0` at
/// `v_0` and `op_tau` at `v_p`, and carry `i^k stat xi_sd` times
/// `-1` per fermionic line that crosses the chord `v_0 -- v_p` and
/// an overall `-1`; `stat` is counted on the lines of the loop
/// alone. The density pair has loops with an odd and with an even
/// number of those lines at the order 3.
#[test]
fn correlator_k_gives_an_even_pair_the_pairing_sign_of_its_lines() {
    let hs = build(1, SectorClass::SpinResolved);
    let (d, dcc) = bath(8, 5.0);
    let pp_ints = channels(&hs, 1, &d, &dcc);
    let lines = lines(&pp_ints, None);
    let sz = crate::xca::bridge::Operator::spin_z(&hs).unwrap();
    let n = crate::xca::bridge::Operator::density(&hs).unwrap();
    let both = [(&sz, &n), (&n, &n)];
    for (i, (op_0, op_tau)) in both.into_iter().enumerate() {
        let pairs = [correlator_vertex(&hs, op_0, op_tau).unwrap()];
        assert!(!pairs[0].fermionic);
        for k in 1..=3 {
            let c = correlator_k(&hs, &pairs, &lines, k);
            assert!(!c.is_empty(), "pair {i}, the order {k} has loops");
            let mut base = Complex::ONE;
            for _ in 0..k {
                base *= Complex::I;
            }
            let (mut even, mut odd) = (0usize, 0usize);
            for r in &c {
                let sd = *r.gs.last().unwrap();
                assert_eq!(r.gs[0], sd, "the even operator at `v_0` keeps the sector");
                assert_eq!(r.ops.len(), 2 * k);
                assert!(same_block(&r.ops[0], &op_0.blocks[sd].as_ref().unwrap().1));
                // the operator at `v_p` acts on the sector in front of it
                let front = r.gs[r.p - 1];
                assert!(same_block(
                    &r.ops[r.p],
                    &op_tau.blocks[front].as_ref().unwrap().1
                ));
                // the statistics signs of the lines of the loop: the
                // backward fermionic lines and the crossings
                let mut stat = 1.0f64;
                let mut crossing = false;
                for (l, &(a, b, dl)) in r.lines.iter().enumerate() {
                    if std::ptr::eq(dl, &dcc) {
                        stat *= -1.0;
                    }
                    if (a < r.p) != (b < r.p) {
                        crossing = !crossing;
                    }
                    let (a, b) = (a.min(b), a.max(b));
                    for &(c2, d2, _) in r.lines.iter().skip(l + 1) {
                        if crosses(a, b, c2.min(d2), c2.max(d2)) {
                            stat *= -1.0;
                        }
                    }
                }
                if crossing {
                    odd += 1;
                } else {
                    even += 1;
                }
                let sig = hs.sectors[sd].sig.as_i64() as f64;
                let parity = if crossing { 1.0 } else { -1.0 };
                assert_eq!(r.prefactor, base * Complex::new(stat * sig * parity, 0.0));
            }
            if i == 1 && k == 3 {
                assert!(
                    even > 0 && odd > 0,
                    "the density pair: {even} loops without and {odd} with an odd number of lines crossing the chord"
                );
            }
        }
    }
}

/// The dedicated sign gate for an even pair with bosonic lines: at the
/// third order every loop carrying both fermionic and bosonic lines
/// keeps the fermionic-only statistics sign, the bosonic lines carry no
/// backward minus and do not toggle the crossing parity.
#[test]
fn even_pair_with_bosonic_lines_keeps_the_fermionic_sign_rule() {
    let hs = build(1, SectorClass::SpinResolved);
    let (d, dcc) = bath(8, 5.0);
    let (d0, d0_cc) = bath(8, 5.0);
    let pp_ints = channels(&hs, 1, &d, &dcc);
    let boson = BosonBath {
        d0,
        d0_cc,
        blocks: crate::boson::docc_blocks(&hs),
    };
    let lines = lines(&pp_ints, Some(&boson));
    let n = crate::xca::bridge::Operator::density(&hs).unwrap();
    let pairs = [correlator_vertex(&hs, &n, &n).unwrap()];
    assert!(!pairs[0].fermionic);
    let k = 3usize;
    let loops = correlator_k(&hs, &pairs, &lines, k);
    assert!(!loops.is_empty());
    let base = Complex::I * Complex::I * Complex::I;
    let mut mixed_boson_fermion = 0usize;
    let mut bosonic_only = 0usize;
    for r in &loops {
        let mut stat = 1.0f64;
        let mut crossing = false;
        let mut has_fermion = false;
        let mut has_boson = false;
        for (i, &(a, b, delta)) in r.lines.iter().enumerate() {
            let line = lines
                .iter()
                .find(|line| std::ptr::eq(line.delta, delta))
                .expect("the line of the loop");
            if line.fermion {
                has_fermion = true;
                if line.backward {
                    stat *= -1.0;
                }
                if (a < r.p) != (b < r.p) {
                    crossing = !crossing;
                }
                let (a, b) = (a.min(b), a.max(b));
                for &(c, d, delta2) in r.lines.iter().skip(i + 1) {
                    let other = lines
                        .iter()
                        .find(|line| std::ptr::eq(line.delta, delta2))
                        .expect("the line of the loop");
                    if other.fermion && crosses(a, b, c.min(d), c.max(d)) {
                        stat *= -1.0;
                    }
                }
            } else {
                has_boson = true;
            }
        }
        if has_boson && has_fermion {
            mixed_boson_fermion += 1;
        }
        if has_boson && !has_fermion {
            bosonic_only += 1;
        }
        let sd = *r.gs.last().unwrap();
        let sig = hs.sectors[sd].sig.as_i64() as f64;
        let parity = if crossing { 1.0 } else { -1.0 };
        assert_eq!(
            r.prefactor,
            base * Complex::new(stat * sig * parity, 0.0),
            "the even-pair sign with bosonic lines"
        );
    }
    assert!(mixed_boson_fermion > 0, "no loop mixes bosonic and fermionic lines");
    assert!(bosonic_only > 0, "no loop has bosonic lines alone");
}

/// The operators of a pair must have one fermion parity each, the
/// same one; an operator without blocks counts as even.
#[test]
fn correlator_vertex_requires_one_fermion_parity() {
    let hs = build(1, SectorClass::SpinResolved);
    let mode = 0;
    let c = crate::xca::bridge::Operator::from_terms(&hs, &[(Complex::ONE, vec![(mode, false)])])
        .unwrap();
    let n = crate::xca::bridge::Operator::density(&hs).unwrap();
    assert_eq!(
        correlator_vertex(&hs, &n, &c).err().unwrap(),
        "correlator: the operators must share one fermion parity"
    );
    assert!(
        correlator_vertex(&hs, &c, &c).unwrap().fermionic,
        "a pair of odd operators"
    );
    // one odd block among even ones
    let s = (0..hs.ns()).find(|&s| c.blocks[s].is_some()).unwrap();
    let mut mixed = n.clone();
    mixed.blocks[s] = c.blocks[s].clone();
    assert!(
        correlator_vertex(&hs, &mixed, &n)
            .err()
            .unwrap()
            .contains("both fermion parities")
    );
    let empty = crate::xca::bridge::Operator {
        blocks: vec![None; hs.ns()],
    };
    assert!(!correlator_vertex(&hs, &empty, &n).unwrap().fermionic);
}
