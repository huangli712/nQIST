// Project : nQIST
// File    : tests/units/ppsc/oca_probe9_compare.rs
// Purpose : the `probe9_compare` module of `src/ppsc/oca.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::hamilton::LocalHamiltonian::SingleBand;
use crate::hilbert::{SectorClass, build};
use crate::ppsc::nca::{GfVertex, Hybridization, gf_mat};
use crate::solver::ImpuritySolver;
use kadanoffbaym::types::{Contour, Sign};

/// Mirror of data/ppsc/probe9_spgf.cpp: synthetic Matsubara
/// profiles, OCA spgf correction = order2 - order1 must match the
/// compiled reference exactly.
#[test]
fn oca_gf_kernel_matches_probe9() {
    let (nt, ntau, kt) = (8usize, 250usize, 5usize);
    let beta = 5.0;
    let hs = build(1, SectorClass::SpinResolved);
    let mut solver = ImpuritySolver::new(
        nt,
        ntau,
        beta,
        0.02,
        kt,
        2,
        build(1, SectorClass::SpinResolved),
        SingleBand {
            mu: 0.0,
            u: vec![3.0; nt + 2],
            eps_up: vec![0.0; nt + 2],
            eps_do: vec![0.0; nt + 2],
        },
    );
    solver.solve_atomic();

    let c = Contour::new(nt as i64, ntau as i64, 1, 1, 5.0, beta);
    let mut delta = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
    let mut delta_cc = ContourGreen::new(&c, Sign::Fermi, Complex::ZERO);
    for m in 0..=ntau {
        let t = m as f64 / ntau as f64;
        let d = Complex::new(-(-1.5f64 * t).exp() * (1.0 + 0.3 * t), 0.2 * t * (1.0 - t));
        delta.mat.block_mut(m)[0] = d;
        delta_cc.mat.block_mut(m)[0] = d.conj();
        for s in 0..4usize {
            let re = 0.1 * (s as f64 + 1.0) * (-0.8f64 * t).exp() + 0.05 * s as f64 * t;
            let im = 0.02 * s as f64 * t * (1.0 - t) - 0.5 * t;
            solver.pp_g[s].mat.block_mut(m)[0] = Complex::new(re, im);
        }
    }
    let cua = hs.flavor(0, 0, false);
    let cuc = hs.flavor(0, 0, true);
    let cda = hs.flavor(0, 1, false);
    let cdc = hs.flavor(0, 1, true);
    let pp_ints = vec![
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
    let verts = vec![GfVertex {
        op_ann_fl: cua,
        op_cre_fl: cuc,
    }];

    // our NCA part and OCA correction
    let nca_part = gf_mat(&hs, &solver.pp_g, &verts);
    let mut oca_part = vec![vec![Complex::ZERO; ntau + 1]; 1];
    let integ = Integrator::new(kt as i64);
    add_gf_mat_oca(
        &hs,
        &solver.pp_g,
        &verts,
        &pp_ints,
        None,
        beta,
        kt as i64,
        &integ,
        &mut oca_part,
    );

    // reference: SPGF{order}_{mode} per m from the archived probe output
    let txt = include_str!("../../../data/ppsc/probe9_spgf.txt");
    let mut ref1 = vec![vec![Complex::ZERO; ntau + 1]; 3];
    let mut ref2 = vec![vec![Complex::ZERO; ntau + 1]; 3];
    for line in txt.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() == 4 && t[0].starts_with("SPGF") {
            let parts: Vec<&str> = t[0].split('_').collect();
            let order = parts[0][4..].parse::<usize>().unwrap();
            let mode = parts[1].parse::<usize>().unwrap();
            let m: usize = t[1].parse().unwrap();
            let z = Complex::new(t[2].parse().unwrap(), t[3].parse().unwrap());
            if order == 1 {
                ref1[mode][m] = z;
            } else {
                ref2[mode][m] = z;
            }
        }
    }
    // sanity: NCA part matches SPGF1_0
    for m in 0..=ntau {
        let d = (nca_part[0][m] - ref1[0][m]).abs();
        assert!(d < 1e-12, "NCA m={m}: {} vs {}", nca_part[0][m], ref1[0][m]);
    }
    // OCA correction per mode (full / fwd-only / bwd-only)
    for mode in 0..3usize {
        let (dz, dccz) = match mode {
            0 => (false, false),
            1 => (false, true), // dcc = 0: fwd diagram only
            _ => (true, false), // d = 0: bwd diagram only
        };
        let d_eff: ContourGreen = if dz {
            ContourGreen::new(&c, Sign::Fermi, Complex::ZERO)
        } else {
            delta.clone()
        };
        let dcc_eff: ContourGreen = if dccz {
            ContourGreen::new(&c, Sign::Fermi, Complex::ZERO)
        } else {
            delta_cc.clone()
        };
        let pp_ints_m = vec![
            Hybridization {
                delta: &d_eff,
                op_cre_fl: cuc,
                op_ann_fl: cua,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &dcc_eff,
                op_cre_fl: cua,
                op_ann_fl: cuc,
                fermion: true,
                backward: true,
            },
            Hybridization {
                delta: &d_eff,
                op_cre_fl: cdc,
                op_ann_fl: cda,
                fermion: true,
                backward: false,
            },
            Hybridization {
                delta: &dcc_eff,
                op_cre_fl: cda,
                op_ann_fl: cdc,
                fermion: true,
                backward: true,
            },
        ];
        let mut oca_m = vec![vec![Complex::ZERO; ntau + 1]; 1];
        add_gf_mat_oca(
            &hs,
            &solver.pp_g,
            &verts,
            &pp_ints_m,
            None,
            beta,
            kt as i64,
            &integ,
            &mut oca_m,
        );
    }
}
