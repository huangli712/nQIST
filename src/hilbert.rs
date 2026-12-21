// Project : nQIST
// File    : src/hilbert.rs
// Purpose : Fock-space Hilbert space engine: sectors, c/cdag operators
//           (blueprint ppsc/hilbert_spaces/hilbert_space_base.hpp)

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::Sign;

/// Default spin degeneracy of the fermionic impurity problems.
pub const SPIN_DEG: usize = 2;

/// Sector classification strategy (which quantum numbers are
/// conserved). Blueprint `hilbert_space_base::init(norb, 2,
/// spin_conservation)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectorClass {
    /// Sectors labeled by the total particle number N only
    /// (`spin_conservation = false`; one sector per N).
    ParticleNumber,
    /// Sectors labeled by (N_spin0, N_spin1) — needed for
    /// density-density interactions; the single-band probe
    /// (`single_band_fermi_diag`) and the two-band Kanamori case use
    /// this class. Sector index = N_spin0 * (norb + 1) + N_spin1.
    SpinResolved,
}

/// One symmetry sector of the Fock space.
#[derive(Clone, Debug, PartialEq)]
pub struct Sector {
    /// Sector dimension (`ssdim`).
    pub dim: usize,
    /// Statistics sign: even fermion number -> Bose (+1), odd -> Fermi
    /// (-1), from the sector particle count.
    pub sig: Sign,
    /// Conserved quantum numbers: `[N]` for `ParticleNumber`,
    /// `[N_spin0, N_spin1]` for `SpinResolved`.
    pub npart: Vec<usize>,
    /// Ordered Fock bitstates of this sector (`nstock`), ascending.
    pub states: Vec<u64>,
}

/// Sparse annihilation (or creation) operator for one flavor:
/// per source sector a dense block mapping into exactly one target
/// sector (blueprint `ppsc::operators::Operator`: `to_sector_[s]`,
/// `M_[s]`).
#[derive(Clone, Debug)]
pub struct COp {
    /// For each source sector s: (target sector, block matrix of shape
    /// dim(target) x dim(s)), or `None` where the operator vanishes.
    pub blocks: Vec<Option<(usize, DenseMat)>>,
}

impl COp {
    /// Block acting on source sector s, if any.
    pub fn block(&self, s: usize) -> Option<&(usize, DenseMat)> {
        self.blocks[s].as_ref()
    }
}

/// A classified Fock space with c/cdag operators.
#[derive(Clone, Debug)]
pub struct HilbertSpace {
    /// Number of orbitals (spin+orbital quantum numbers per spin).
    pub norb: usize,
    /// Number of spin/flavor copies per orbital (2 for spin-1/2;
    /// 1 for spinless; N for SU(N)).
    pub spin_deg: usize,
    /// Symmetry sectors.
    pub sectors: Vec<Sector>,
    /// `2 * norb * spin_deg` operators: annihilation flavors first
    /// (spin-major, orbital-minor), then creation flavors
    /// (blueprint flavor(orb, spin, dag) = dag*norb*2 + spin*norb + orb).
    pub ops: Vec<COp>,
    /// Fock state -> index within its sector (`ninv`).
    pub ninv: Vec<usize>,
    /// Fock state -> sector number (`sector_`).
    pub sector_of: Vec<usize>,
}

impl HilbertSpace {
    /// Flavor index of the annihilation (`cre = false`) or creation
    /// (`cre = true`) operator for (orb, spin).
    pub fn flavor(&self, orb: usize, spin: usize, cre: bool) -> usize {
        assert!(orb < self.norb, "flavor: orb out of range");
        assert!(spin < self.spin_deg, "flavor: spin out of range");
        (cre as usize) * self.norb * self.spin_deg + spin * self.norb + orb
    }

    /// Number of fermionic flavors `norb * spin_deg`.
    pub fn nflavor(&self) -> usize {
        self.norb * self.spin_deg
    }

    /// Number of sectors.
    pub fn ns(&self) -> usize {
        self.sectors.len()
    }

    /// Total Fock-space dimension `2^(norb * spin_deg)`.
    pub fn nh(&self) -> usize {
        1usize << self.nflavor()
    }
}

/// Bit position of (orb, spin): blueprint convention
/// `bit = spin * norb + orb` (equals `2*orb + spin` only for
/// `norb = 1`).
fn bit_pos(norb: usize, orb: usize, spin: usize) -> usize {
    spin * norb + orb
}

/// Apply c or cdag for (orb, spin) to the Fock state `psi`:
/// returns `(target_state, sign)` with `sign = 0` when the operator
/// annihilates the state (blueprint `hilbert_space_base::c`/`cdag`,
/// Jordan-Wigner sign from the occupied bits below the flavor bit).
fn apply_op(norb: usize, orb: usize, spin: usize, cre: bool, psi: u64) -> (u64, i32) {
    let b = bit_pos(norb, orb, spin);
    let bit = (psi >> b) & 1;
    if (cre && bit == 0) || (!cre && bit == 1) {
        let target = if cre { psi | (1 << b) } else { psi & !(1 << b) };
        // parity of occupied flavors ordered before b
        let below = (psi & ((1 << b) - 1)).count_ones();
        let sign = if below % 2 == 1 { -1 } else { 1 };
        (target, sign)
    } else {
        (psi, 0)
    }
}

/// Build the spin-1/2 Fock space `2^(2*norb)` classified into sectors
/// and construct all c/cdag operator blocks (blueprint `init`).
pub fn build(norb: usize, class: SectorClass) -> HilbertSpace {
    build_spin(norb, SPIN_DEG, class)
}

/// Build a spinless fermionic Fock space (`spin_deg = 1`, one flavor
/// per orbital).
pub fn build_spinless(norb: usize) -> HilbertSpace {
    build_spin(norb, 1, SectorClass::ParticleNumber)
}

/// Build an SU(N)-symmetric Fock space (`spin_deg = n`, sectors
/// resolved by the particle number of every flavor class).
pub fn build_sun(norb: usize, n: usize) -> HilbertSpace {
    build_spin(norb, n, SectorClass::SpinResolved)
}

/// Build a Fock space with `spin_deg` flavors per orbital. The
/// `ParticleNumber` class works for every `spin_deg`; `SpinResolved`
/// labels sectors by the occupation of every flavor class (for
/// `spin_deg = 2` this is the usual `(N_spin0, N_spin1)` layout).
pub fn build_spin(norb: usize, spin_deg: usize, class: SectorClass) -> HilbertSpace {
    assert!(norb >= 1, "hilbert::build: norb must be >= 1");
    assert!(spin_deg >= 1, "hilbert::build: spin_deg must be >= 1");
    let nflavor = norb * spin_deg;
    assert!(nflavor <= 62, "hilbert::build: too many flavors for the u64 Fock basis");
    let nh = 1usize << nflavor;
    let ns = match class {
        SectorClass::ParticleNumber => nflavor + 1,
        SectorClass::SpinResolved => (norb + 1).checked_pow(spin_deg as u32).expect(
            "hilbert::build: the SpinResolved sector count overflows usize",
        ),
    };

    let mut sectors: Vec<Sector> = Vec::new();
    let mut ninv = vec![0usize; nh];
    let mut sector_of = vec![0usize; nh];

    // classify all states (blueprint init_states: ascending psi, so the
    // states of each sector end up ascending)
    for _ in 0..ns {
        sectors.push(Sector {
            dim: 0,
            sig: Sign::Bose,
            npart: Vec::new(),
            states: Vec::new(),
        });
    }
    for psi in 0..nh {
        // per-spin occupation counts
        let mut nspin = vec![0usize; spin_deg];
        for (spin, count) in nspin.iter_mut().enumerate() {
            let bits = (psi >> (spin * norb)) & ((1usize << norb) - 1);
            *count = bits.count_ones() as usize;
        }
        let np: usize = nspin.iter().sum();
        let sector = match class {
            SectorClass::ParticleNumber => np,
            SectorClass::SpinResolved => {
                let mut index = 0usize;
                for &count in &nspin {
                    index = index * (norb + 1) + count;
                }
                index
            }
        };
        ninv[psi] = sectors[sector].dim;
        sector_of[psi] = sector;
        sectors[sector].dim += 1;
        sectors[sector].states.push(psi as u64);
        sectors[sector].sig = if np % 2 == 0 { Sign::Bose } else { Sign::Fermi };
        sectors[sector].npart = match class {
            SectorClass::ParticleNumber => vec![np],
            SectorClass::SpinResolved => nspin.clone(),
        };
    }

    // c and cdag operators (blueprint init_c_cdag / set_operator_matrix_{c,cdag})
    let nf = norb * spin_deg * 2;
    let mut ops = Vec::with_capacity(nf);
    for cre in [false, true] {
        for spin in 0..spin_deg {
            for orb in 0..norb {
                ops.push(build_cop(norb, &sectors, &ninv, &sector_of, orb, spin, cre));
            }
        }
    }

    HilbertSpace {
        norb,
        spin_deg,
        sectors,
        ops,
        ninv,
        sector_of,
    }
}

/// Assemble the blocks of one operator (blueprint
/// `set_operator_matrix_c`/`set_operator_matrix_cdag`).
fn build_cop(
    norb: usize,
    sectors: &[Sector],
    ninv: &[usize],
    sector_of: &[usize],
    orb: usize,
    spin: usize,
    cre: bool,
) -> COp {
    let ns = sectors.len();
    let mut blocks: Vec<Option<(usize, DenseMat)>> = Vec::with_capacity(ns);
    for s in 0..ns {
        // target sector: the first state on which the operator acts
        let mut target: Option<usize> = None;
        for &psi in &sectors[s].states {
            let (tstate, sign) = apply_op(norb, orb, spin, cre, psi as u64);
            if sign != 0 {
                target = Some(sector_of[tstate as usize]);
                break;
            }
        }
        let Some(ts) = target else {
            blocks.push(None);
            continue;
        };
        let mut m = DenseMat::zeros_shape(sectors[ts].dim, sectors[s].dim);
        for (j, &psi) in sectors[s].states.iter().enumerate() {
            let (tstate, sign) = apply_op(norb, orb, spin, cre, psi as u64);
            if sign != 0 {
                let i = ninv[tstate as usize];
                let old = m.get(i, j);
                m.set(i, j, old + Complex::new(sign as f64, 0.0));
            }
        }
        blocks.push(Some((ts, m)));
    }
    COp { blocks }
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/units/hilbert/tests.rs"]
mod tests;
