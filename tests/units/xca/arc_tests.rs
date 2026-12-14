// Project : nQIST
// File    : tests/units/xca/arc_tests.rs
// Purpose : the `tests` module of `src/xca/arc.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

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
