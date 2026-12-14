// Project : nQIST
// File    : tests/units/ppsc/nca_tests.rs
// Purpose : the `tests` module of `src/ppsc/nca.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hilbert::{SectorClass, build};
use kadanoffbaym::types::{Contour, Sign};

/// 1x1 fermionic contour Green's function filled with a known
/// Matsubara profile `mat(m) = c * exp(-dtau * m * x)`.
fn filled_delta(ntau: usize, beta: f64, c: f64, x: f64) -> ContourGreen {
    let contour = Contour::new(4, ntau as i64, 1, 1, 0.08, beta);
    let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
    let dtau = beta / ntau as f64;
    for m in 0..=ntau {
        let v = c * (-dtau * m as f64 * x).exp();
        g.mat.block_mut(m)[0] = Complex::new(v, 0.0);
    }
    g
}

#[test]
fn single_band_sigma_diagram_structure() {
    // benchmark sector layout: 0=(0,0) B, 1=(0,1) F, 2=(1,0) F, 3=(1,1) B
    let hs = build(1, SectorClass::SpinResolved);
    let delta = filled_delta(8, 5.0, 1.0, 1.0);
    let delta_cc = filled_delta(8, 5.0, 2.0, 1.0);
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    let pp_ints = [
        Hybridization {
            delta: &delta,
            op_cre_fl: cuc,
            op_ann_fl: cua,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &delta_cc,
            op_cre_fl: cua,
            op_ann_fl: cuc,
            fermion: true,
            backward: true,
        },
        Hybridization {
            delta: &delta,
            op_cre_fl: cdc,
            op_ann_fl: cda,
            fermion: true,
            backward: false,
        },
        Hybridization {
            delta: &delta_cc,
            op_cre_fl: cda,
            op_ann_fl: cdc,
            fermion: true,
            backward: true,
        },
    ];
    let diagrams = build_sigma_diagrams(&hs, &pp_ints);
    // all eight diagrams of the single-band case, in build order
    // (ss major, channel minor): fwd-up (2,0),(3,1); bwd-up
    // (0,2),(1,3); fwd-dn (1,0),(3,2); bwd-dn (0,1),(2,3)
    let pairs: Vec<(usize, usize)> = diagrams.iter().map(|d| (d.out, d.sa)).collect();
    assert_eq!(
        pairs,
        vec![
            (0, 2),
            (0, 1),
            (1, 3),
            (1, 0),
            (2, 0),
            (2, 3),
            (3, 1),
            (3, 2)
        ]
    );
    // prefactors: fwd +i, bwd -i (fermion && backward); the bwd
    // channels are the delta_cc ones: (0,2),(0,1),(1,3),(2,3)
    for d in &diagrams {
        let is_bwd = matches!((d.out, d.sa), (0, 2) | (0, 1) | (1, 3) | (2, 3));
        assert_eq!(
            d.prefactor,
            if is_bwd { -Complex::I } else { Complex::I },
            "out = {} sa = {}",
            d.out,
            d.sa
        );
    }
    // all operator blocks are 1x1 with element +-1
    for d in &diagrams {
        let z = d.op1.get(0, 0);
        assert!(z == Complex::ONE || z == -Complex::ONE);
    }
}

#[test]
fn sigma_mat_pointwise_product() {
    // Sigma^M(m) = prefactor * i * Delta^M(m) * (op1 G_a^M(m) op2):
    // with unit operator blocks and G_a = -exp(-tau (E - mu)),
    // sector 2 (fwd, prefactor i) gets Sigma = i*i*Delta*G_a = -Delta*G_a
    let hs = build(1, SectorClass::SpinResolved);
    let ntau = 8;
    let beta = 5.0;
    let delta = filled_delta(ntau, beta, 0.3, 0.7);
    let contour = Contour::new(4, ntau as i64, 1, 1, 0.08, beta);
    let mut pp_g = Vec::new();
    let mut pp_sigma = Vec::new();
    for s in 0..4 {
        pp_g.push(PseudoGreen::new(&contour, hs.sectors[s].sig, Complex::ZERO));
        pp_sigma.push(PseudoGreen::new(&contour, hs.sectors[s].sig, Complex::ZERO));
    }
    let e = -1.5;
    let mu = -1.6387400224070612;
    let dtau = beta / ntau as f64;
    for m in 0..=ntau {
        let g = -(dtau * m as f64 * (e - mu)).exp();
        pp_g[0].mat.block_mut(m)[0] = Complex::new(g, 0.0);
    }
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let pp_ints = [Hybridization {
        delta: &delta,
        op_cre_fl: cuc,
        op_ann_fl: cua,
        fermion: true,
        backward: false,
    }];
    set_sigma_mat(&hs, &pp_g, &pp_ints, &mut pp_sigma);
    // only sectors 2 and 3 receive contributions from the fwd up channel
    for m in 0..=ntau {
        let want = -(delta.mat.block(m)[0] * pp_g[0].mat.block(m)[0]);
        assert!(
            (pp_sigma[2].mat.block(m)[0] - want).abs() < 1e-15,
            "m = {m}"
        );
        assert_eq!(pp_sigma[0].mat.block(m)[0], Complex::ZERO);
    }
}

#[test]
fn gf_mat_two_diagrams_sum() {
    // benchmark up vertex: diagrams (sa=2, sb=0) and (sa=3, sb=1);
    // kernel per diagram: prefactor * i * sig_b * tr(op1 G_a(m) op2 G_b(N-m))
    // with unit ops: tr = G_a(m) * G_b(N-m); sig_b = +1 for sb=0,
    // -1 for sb=1; prefactor = i*sig_b -> net per diagram -G_a*G_b
    let hs = build(1, SectorClass::SpinResolved);
    let ntau = 8;
    let beta = 5.0;
    let contour = Contour::new(4, ntau as i64, 1, 1, 0.08, beta);
    let mut pp_g = Vec::new();
    for s in 0..4 {
        pp_g.push(PseudoGreen::new(&contour, hs.sectors[s].sig, Complex::ZERO));
    }
    let (e0, e1, e2, e3) = (0.0, -1.5, -1.5, 0.0);
    let mu = -1.6387400224070612;
    let dtau = beta / ntau as f64;
    for m in 0..=ntau {
        let boltz = |e: f64| -(dtau * m as f64 * (e - mu)).exp();
        pp_g[0].mat.block_mut(m)[0] = Complex::new(boltz(e0), 0.0);
        pp_g[1].mat.block_mut(m)[0] = Complex::new(boltz(e1), 0.0);
        pp_g[2].mat.block_mut(m)[0] = Complex::new(boltz(e2), 0.0);
        pp_g[3].mat.block_mut(m)[0] = Complex::new(boltz(e3), 0.0);
    }
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let verts = [GfVertex {
        op_ann_fl: cua,
        op_cre_fl: cuc,
    }];
    let out = gf_mat(&hs, &pp_g, &verts);
    assert_eq!(out.len(), 1);
    for m in 0..=ntau {
        let g = |s: usize| pp_g[s].mat.block(m)[0];
        let gb = |s: usize, mm: usize| pp_g[s].mat.block(ntau - mm)[0];
        // net -[G_2(m) G_0(N-m) + G_3(m) G_1(N-m)]
        let want = -(g(2) * gb(0, m) + g(3) * gb(1, m));
        assert!((out[0][m] - want).abs() < 1e-14, "m = {m}");
    }
}
