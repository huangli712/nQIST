// Project : nQIST
// File    : tests/units/hilbert/tests.rs
// Purpose : the `tests` module of `src/hilbert.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;

fn re(z: Complex) -> f64 {
    z.re
}

#[test]
fn single_band_spin_resolved_sectors() {
    // blueprint single_band_fermi_diag: init(1, 2, spin_conservation = true)
    let hs = build(1, SectorClass::SpinResolved);
    assert_eq!(hs.ns(), 4);
    assert_eq!(hs.nh(), 4);
    let dims: Vec<usize> = hs.sectors.iter().map(|s| s.dim).collect();
    let sigs: Vec<Sign> = hs.sectors.iter().map(|s| s.sig).collect();
    let nparts: Vec<Vec<usize>> = hs.sectors.iter().map(|s| s.npart.clone()).collect();
    let states: Vec<Vec<u64>> = hs.sectors.iter().map(|s| s.states.clone()).collect();
    // sector = N_up*2 + N_dn; up = bit 0, dn = bit 1
    assert_eq!(dims, vec![1, 1, 1, 1]);
    assert_eq!(sigs, vec![Sign::Bose, Sign::Fermi, Sign::Fermi, Sign::Bose]);
    assert_eq!(nparts, vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]);
    assert_eq!(states, vec![vec![0], vec![2], vec![1], vec![3]]);
    assert_eq!(hs.sector_of, vec![0, 2, 1, 3]);
    assert_eq!(hs.ninv, vec![0, 0, 0, 0]);
}

#[test]
fn single_band_particle_number_sectors() {
    let hs = build(1, SectorClass::ParticleNumber);
    assert_eq!(hs.ns(), 3);
    let dims: Vec<usize> = hs.sectors.iter().map(|s| s.dim).collect();
    let sigs: Vec<Sign> = hs.sectors.iter().map(|s| s.sig).collect();
    assert_eq!(dims, vec![1, 2, 1]);
    assert_eq!(sigs, vec![Sign::Bose, Sign::Fermi, Sign::Bose]);
    assert_eq!(hs.sectors[1].states, vec![1, 2]);
    assert_eq!(hs.sector_of, vec![0, 1, 1, 2]);
    assert_eq!(hs.ninv, vec![0, 0, 1, 0]);
}

#[test]
fn single_band_c_op_matrix_elements() {
    let hs = build(1, SectorClass::SpinResolved);
    let cua = &hs.ops[hs.flavor(0, 0, false)]; // c_up
    let cuc = &hs.ops[hs.flavor(0, 0, true)]; // cdag_up
    let cda = &hs.ops[hs.flavor(0, 1, false)]; // c_dn
    let cdc = &hs.ops[hs.flavor(0, 1, true)]; // cdag_dn

    // c_up: (1,0)->(0,0) and (1,1)->(0,1), both signs +1
    let (t, m) = cua.block(2).unwrap();
    assert_eq!(*t, 0);
    assert_eq!(re(m.get(0, 0)), 1.0);
    let (t, m) = cua.block(3).unwrap();
    assert_eq!(*t, 1);
    assert_eq!(re(m.get(0, 0)), 1.0);
    // c_up annihilates the empty and dn-only sectors
    assert!(cua.block(0).is_none());
    assert!(cua.block(1).is_none());

    // c_dn: (0,1)->(0,0) sign +1; (1,1)->(1,0) sign -1 (bit 0 set)
    let (t, m) = cda.block(1).unwrap();
    assert_eq!(*t, 0);
    assert_eq!(re(m.get(0, 0)), 1.0);
    let (t, m) = cda.block(3).unwrap();
    assert_eq!(*t, 2);
    assert_eq!(re(m.get(0, 0)), -1.0);
    assert!(cda.block(0).is_none());
    assert!(cda.block(2).is_none());

    // cdag_up from dn-only sector: (0,1)->(1,1), sign +1
    // (no occupied bits below bit 0)
    let (t, m) = cuc.block(1).unwrap();
    assert_eq!(*t, 3);
    assert_eq!(re(m.get(0, 0)), 1.0);
    // cdag_dn from up-only sector: (1,0)->(1,1), sign -1 (bit 0 set)
    let (t, m) = cdc.block(2).unwrap();
    assert_eq!(*t, 3);
    assert_eq!(re(m.get(0, 0)), -1.0);
}

#[test]
fn cdag_is_adjoint_of_c() {
    // global check over both classes and several norb
    for (norb, class) in [
        (1, SectorClass::SpinResolved),
        (1, SectorClass::ParticleNumber),
        (2, SectorClass::SpinResolved),
        (2, SectorClass::ParticleNumber),
        (3, SectorClass::SpinResolved),
    ] {
        let hs = build(norb, class);
        let nflavor = norb * SPIN_DEG;
        for f in 0..nflavor {
            let c = &hs.ops[f];
            let cdag = &hs.ops[f + nflavor];
            for s in 0..hs.ns() {
                if let Some((t, m)) = c.block(s) {
                    // cdag must map t back to s with the adjoint block
                    let (s2, madj) = cdag.block(*t).expect("cdag block exists");
                    assert_eq!(*s2, s, "norb={norb} class={class:?} f={f} s={s}");
                    // element-wise comparison with the adjoint block
                    for i in 0..m.nrows() {
                        for j in 0..m.ncols() {
                            let diff = (m.get(i, j) - madj.get(j, i).conj()).abs();
                            assert!(diff < 1e-15, "block mismatch f={f} s={s}: {diff}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn two_band_spin_resolved_sectors() {
    // 16 Fock states, 9 sectors labeled by (N_up, N_dn);
    // sector = N_up*3 + N_dn
    let hs = build(2, SectorClass::SpinResolved);
    assert_eq!(hs.ns(), 9);
    assert_eq!(hs.nh(), 16);
    let dims: Vec<usize> = hs.sectors.iter().map(|s| s.dim).collect();
    assert_eq!(dims, vec![1, 2, 1, 2, 4, 2, 1, 2, 1]);
    let sigs: Vec<Sign> = hs.sectors.iter().map(|s| s.sig).collect();
    assert_eq!(
        sigs,
        vec![
            Sign::Bose,
            Sign::Fermi,
            Sign::Bose,
            Sign::Fermi,
            Sign::Bose,
            Sign::Fermi,
            Sign::Bose,
            Sign::Fermi,
            Sign::Bose
        ]
    );
    // the (1,1) sector holds the four inter-orbital/intra-orbital
    // singly-doubly occupied states: A+A-, A+B-, B+A-, B+B-
    // (bits: A=0, B=1 per spin; up block low, dn block high)
    assert_eq!(hs.sectors[4].states, vec![5, 6, 9, 10]);
    // quantum numbers of sector 5 = (N_up, N_dn) = (1, 2)
    assert_eq!(hs.sectors[5].npart, vec![1, 2]);
    // all 16 states classified exactly once
    let total: usize = hs.sectors.iter().map(|s| s.dim).sum();
    assert_eq!(total, 16);
}

#[test]
fn two_band_c_op_block() {
    let hs = build(2, SectorClass::SpinResolved);
    // c_{B,up} (orb = 1, spin = 0, bit 1) on the (1,1) sector 4:
    // states [5, 6, 9, 10]; acts on 6 (=B+A-) -> 4 (=A-) and
    // 10 (=B+A-) -> 8 (=A-), both signs +1 (bit 0 empty);
    // target sector 1 (N_up=0, N_dn=1) with states [4, 8]
    let cbua = &hs.ops[hs.flavor(1, 0, false)];
    let (t, m) = cbua.block(4).unwrap();
    assert_eq!(*t, 1);
    assert_eq!((m.nrows(), m.ncols()), (2, 4));
    assert_eq!(re(m.get(0, 1)), 1.0); // 6 -> 4 (row ninv[4]=0)
    assert_eq!(re(m.get(1, 3)), 1.0); // 10 -> 8 (row ninv[8]=1)
    // c annihilates A+A- (5) and A+B- (9): no bit 1
    assert_eq!(re(m.get(0, 0)), 0.0);
    assert_eq!(re(m.get(0, 2)), 0.0);
    assert_eq!(re(m.get(1, 0)), 0.0);
    assert_eq!(re(m.get(1, 2)), 0.0);
    // c_{A,dn} (bit 2) on state 5 (A+A-, bits 0,2): sign = (-1)^1 = -1
    let cada = &hs.ops[hs.flavor(0, 1, false)];
    let (t, m) = cada.block(4).unwrap();
    assert_eq!(*t, 3); // (N_up, N_dn) = (1, 0)
    assert_eq!(re(m.get(0, 0)), -1.0);
}

#[test]
fn spinless_and_sun_flavor_spaces_build() {
    let spinless = build_spinless(1);
    assert_eq!(spinless.spin_deg, 1);
    assert_eq!(spinless.nflavor(), 1);
    assert_eq!(spinless.nh(), 2);
    assert_eq!(spinless.ns(), 2);
    assert_eq!(spinless.ops.len(), 2);
    assert_eq!(spinless.flavor(0, 0, false), 0);
    assert_eq!(spinless.flavor(0, 0, true), 1);
    assert_eq!(spinless.sectors[0].states, vec![0]);
    assert_eq!(spinless.sectors[1].states, vec![1]);

    let sun = build_sun(1, 3);
    assert_eq!(sun.spin_deg, 3);
    assert_eq!(sun.nflavor(), 3);
    assert_eq!(sun.nh(), 8);
    assert_eq!(sun.ns(), 8);
    assert_eq!(sun.ops.len(), 6);
    for state in 1usize..8 {
        let sector = sun.sector_of[state];
        assert_eq!(sun.sectors[sector].states, vec![state as u64]);
        assert_eq!(sun.sectors[sector].npart.iter().sum::<usize>(), state.count_ones() as usize);
    }
    for spin in 0..3 {
        assert_eq!(sun.flavor(0, spin, false), spin);
        assert_eq!(sun.flavor(0, spin, true), spin + 3);
    }
}
