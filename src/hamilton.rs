// Project : nQIST
// File    : src/hamilton.rs
// Purpose : sector-blocked local Hamiltonians with time-dependent
//           parameters (blueprints ppsc/hamiltonians/{single_band,
//           two_band}_hubbard.hpp)

use crate::hilbert::HilbertSpace;
use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;

/// One off-diagonal Hamiltonian term: `coeff` times the ordered
/// operator product `ops`, applied right-to-left; `(mode, true)` is
/// a creation operator, mode convention `spin * norb + orb`. This is
/// the single declaration layer shared by the solver-side compiler
/// (`sector_block` operator chains) and the ED-side compiler (full
/// Fock-space string application) - the two meet at the Tier 0a
/// per-element equality gate. Hermitian conjugates must be supplied
/// explicitly.
#[derive(Clone, Debug)]
pub struct OpTerm {
    pub coeff: Complex,
    pub ops: Vec<(usize, bool)>,
}

/// One term of a general local Hamiltonian
/// ([`LocalHamiltonian::Terms`]): `coeff[tstp + 1]` times the ordered
/// operator product `ops`, applied right-to-left, with the mode
/// convention of [`OpTerm`] (`(mode, true)` is a creation operator,
/// `mode = spin * norb + orb`). The coefficients follow the PPSC time
/// convention of the fixed models (index `tstp + 1`, length
/// `nt + 2`) and may be complex; Hermitian conjugates must be
/// supplied explicitly.
#[derive(Clone, Debug)]
pub struct Term {
    pub coeff: Vec<Complex>,
    pub ops: Vec<(usize, bool)>,
}

/// Local impurity Hamiltonian: the density-density models are diagonal
/// in the Fock basis, the full-Kanamori variants add off-diagonal
/// spin-flip / pair-hopping terms, and [`LocalHamiltonian::Terms`] is
/// the general operator-string form. The time-dependent parameter arrays follow the PPSC
/// convention: index `tstp + 1` (so index 0 is the
/// equilibrium/Matsubara value, `U[0]` is `U0`), each of length
/// `nt + 2`.
#[derive(Clone, Debug)]
pub enum LocalHamiltonian {
    /// Single-band Hubbard in the particle-hole symmetric form
    /// `H = U(t) n_up n_dn + (eps_up(t) - mu - U(t)/2) n_up
    ///      + (eps_do(t) - mu - U(t)/2) n_dn`
    /// (requires `norb = 1`).
    SingleBand {
        /// Chemical potential.
        mu: f64,
        /// `U(tstp + 1)`.
        u: Vec<f64>,
        /// `eps_up(tstp + 1)`.
        eps_up: Vec<f64>,
        /// `eps_do(tstp + 1)`.
        eps_do: Vec<f64>,
    },
    /// Two-band Kanamori density-density Hamiltonian
    /// `H = Bz(t) m + 0.5 delta(t) (n1 - n2) - mu n
    ///      - 0.5 (3U - 5J) n + U (n1u n1d + n2u n2d)
    ///      + (U - 2J) n1 n2 - J (n1u n2u + n1d n2d)`
    /// with the magnetization `m = n1u - n1d + n2u - n2d` and the
    /// half-filling shift `0.5 (3U - 5J) n` (requires `norb = 2`).
    /// Effective pair interactions: same orbital `U`, inter-orbital
    /// opposite spin `U - 2J`, inter-orbital parallel spin `U - 3J`.
    TwoBand {
        /// Chemical potential.
        mu: f64,
        /// `U(tstp + 1)`.
        u: Vec<f64>,
        /// `J(tstp + 1)` (Hund's coupling).
        j: Vec<f64>,
        /// Level splitting `delta(tstp + 1)`.
        delta: Vec<f64>,
        /// Magnetic field `Bz(tstp + 1)`.
        bz: Vec<f64>,
    },
    /// Full rotationally-invariant two-band Kanamori Hamiltonian:
    /// the density-density part of [`LocalHamiltonian::TwoBand`]
    /// plus the spin-flip and pair-hopping strings of
    /// [`kanamori_offdiag_terms`] (same parameter meaning and
    /// `tstp + 1` time convention; requires `norb = 2` and
    /// `SpinResolved` sectors, which the off-diagonal strings
    /// preserve). Validated for NCA/OCA, the ED reference, and the
    /// two-band real-time XCA(3) dimer gate (`tests/xca_twoband_dimer`).
    /// Pass to the ED module without extra `terms` (the off-diagonal
    /// part is already inside `sector_block`).
    TwoBandKanamori {
        /// Chemical potential.
        mu: f64,
        /// `U(tstp + 1)`.
        u: Vec<f64>,
        /// `J(tstp + 1)` (Hund's coupling).
        j: Vec<f64>,
        /// Level splitting `delta(tstp + 1)`.
        delta: Vec<f64>,
        /// Magnetic field `Bz(tstp + 1)`.
        bz: Vec<f64>,
    },
    /// Three-band Kanamori density-density Hamiltonian (blueprint
    /// `three_band_hubbard.hpp`):
    /// `H = Bz(t) m + 0.5 delta(t) (n1 - n2 - n3) - mu n
    ///      - 0.5 (5U - 10J) n + U (n1u n1d + n2u n2d + n3u n3d)
    ///      + (U - 2J) (n1 n2 + n1 n3 + n2 n3)
    ///      - J (n1u n2u + n1d n2d + n1u n3u + n1d n3d + n2u n3u + n2d n3d)`
    /// with the magnetization `m = n1u - n1d + n2u - n2d + n3u - n3d`
    /// and the half-filling shift `0.5 (5U - 10J) n` ("one up, two
    /// down" crystal-field splitting; requires `norb = 3`).
    ThreeBand {
        /// Chemical potential.
        mu: f64,
        /// `U(tstp + 1)`.
        u: Vec<f64>,
        /// `J(tstp + 1)` (Hund's coupling).
        j: Vec<f64>,
        /// Level splitting `delta(tstp + 1)`.
        delta: Vec<f64>,
        /// Magnetic field `Bz(tstp + 1)`.
        bz: Vec<f64>,
    },
    /// Full rotationally-invariant three-band Kanamori Hamiltonian:
    /// the density-density part of [`LocalHamiltonian::ThreeBand`]
    /// plus the spin-flip and pair-hopping strings of
    /// [`kanamori_offdiag_terms_norb`] for every orbital pair (same
    /// parameter meaning and `tstp + 1` time convention; requires
    /// `norb = 3`). The strings preserve the `(N_up, N_dn)` sectors,
    /// so the `SpinResolved` layout is unchanged.
    ThreeBandKanamori {
        /// Chemical potential.
        mu: f64,
        /// `U(tstp + 1)`.
        u: Vec<f64>,
        /// `J(tstp + 1)` (Hund's coupling).
        j: Vec<f64>,
        /// Level splitting `delta(tstp + 1)`.
        delta: Vec<f64>,
        /// Magnetic field `Bz(tstp + 1)`.
        bz: Vec<f64>,
    },
    /// General local Hamiltonian `H(t) = sum_k coeff_k(t) O_k` as a
    /// list of operator-string terms ([`Term`]), for any `norb`, read
    /// by every solver through [`Self::sector_block`]. A term whose
    /// operator chain leaves a sector is an error there (the
    /// Hamiltonian must conserve the sector quantum numbers); a term
    /// that merely vanishes on a sector contributes nothing.
    Terms(Vec<Term>),
}

impl LocalHamiltonian {
    /// The general operator-string form of the local Hamiltonian
    /// ([`Self::Terms`]), checked against `hs`: all coefficient arrays
    /// must have one length, every mode must exist, every term must
    /// keep every sector, and the compiled Hamiltonian must be
    /// Hermitian on every sector at every time index (within the
    /// tolerance of the Hermitian eigensolvers, `1e-12`).
    pub fn from_terms(hs: &HilbertSpace, terms: Vec<Term>) -> Result<LocalHamiltonian, String> {
        let nmode = hs.nflavor();
        let len = terms.first().map_or(0, |term| term.coeff.len());
        for (k, term) in terms.iter().enumerate() {
            if term.coeff.len() != len {
                return Err(format!(
                    "LocalHamiltonian::from_terms: term {k} has {} coefficients, term 0 has {len}",
                    term.coeff.len()
                ));
            }
            if let Some(mode) = term.ops.iter().map(|&(mode, _)| mode).find(|&m| m >= nmode) {
                return Err(format!(
                    "LocalHamiltonian::from_terms: term {k} uses mode {mode}, the Hilbert space has {nmode} modes"
                ));
            }
        }
        for s in 0..hs.ns() {
            let dim = hs.sectors[s].dim;
            // every term is compiled once with a unit coefficient
            let mut compiled = Vec::with_capacity(terms.len());
            for (k, term) in terms.iter().enumerate() {
                let mut m = DenseMat::zeros(dim);
                if !add_term_via_cop(&mut m, hs, s, Complex::new(1.0, 0.0), &term.ops) {
                    return Err(format!(
                        "LocalHamiltonian::from_terms: term {k} leaves sector {s} (the Hamiltonian must conserve the sector quantum numbers)"
                    ));
                }
                compiled.push(m);
            }
            for i in 0..len {
                let mut h = DenseMat::zeros(dim);
                for (term, m) in terms.iter().zip(&compiled) {
                    for p in 0..dim {
                        for q in 0..dim {
                            let v = h.get(p, q) + term.coeff[i] * m.get(p, q);
                            h.set(p, q, v);
                        }
                    }
                }
                if !is_hermitian(&h, 1e-12) {
                    return Err(format!(
                        "LocalHamiltonian::from_terms: the Hamiltonian is not Hermitian on sector {s} at time index {i}"
                    ));
                }
            }
        }
        Ok(LocalHamiltonian::Terms(terms))
    }

    /// The general operator-string form of a local Hamiltonian given
    /// as a Hermitian Fock-basis matrix (`hs.nh() x hs.nh()`,
    /// row-major, rows and columns indexed by the Fock states, i.e.
    /// the occupation bit masks `bit = spin * norb + orb` of
    /// [`crate::hilbert`]), constant in time with coefficient arrays
    /// of length `nt + 2`. The matrix must conserve the sectors of
    /// `hs`. Every non-zero entry `z` at `(row, col)` becomes the
    /// terms of `z |row><col|`; the result is checked by
    /// [`Self::from_terms`].
    pub fn from_fock_matrix(
        hs: &HilbertSpace,
        h: &[Complex],
        nt: usize,
    ) -> Result<LocalHamiltonian, String> {
        let dim = hs.nh();
        if h.len() != dim * dim {
            return Err(format!(
                "LocalHamiltonian::from_fock_matrix: {} entries for a {dim} x {dim} matrix",
                h.len()
            ));
        }
        let nmode = hs.nflavor();
        let occupied = |state: usize, b: usize| (state >> b) & 1 == 1;
        let mut terms = Vec::new();
        for col in 0..dim {
            // |row><col| = (creators of row) (annihilators of col)
            //   prod_{b not in col} (1 - n_b): the last factor makes the
            // string vanish on every state other than col
            let spectators: Vec<usize> = (0..nmode).filter(|&b| !occupied(col, b)).collect();
            for row in 0..dim {
                let z = h[row * dim + col];
                if z == Complex::ZERO {
                    continue;
                }
                // the creators are listed from the lowest bit up and the
                // annihilators from the highest bit down: applied
                // right-to-left, no Jordan-Wigner sign appears
                let mut ops: Vec<(usize, bool)> = (0..nmode)
                    .filter(|&b| occupied(row, b))
                    .map(|b| (b, true))
                    .collect();
                ops.extend(
                    (0..nmode)
                        .rev()
                        .filter(|&b| occupied(col, b))
                        .map(|b| (b, false)),
                );
                for mask in 0..(1usize << spectators.len()) {
                    let mut term_ops = ops.clone();
                    for (u, &b) in spectators.iter().enumerate() {
                        if (mask >> u) & 1 == 1 {
                            term_ops.extend([(b, true), (b, false)]);
                        }
                    }
                    let coeff = if mask.count_ones() % 2 == 0 {
                        z
                    } else {
                        Complex::new(-z.re, -z.im)
                    };
                    terms.push(Term {
                        coeff: vec![coeff; nt + 2],
                        ops: term_ops,
                    });
                }
            }
        }
        Self::from_terms(hs, terms)
    }

    /// The operator-string terms of the Hamiltonian at `tstp` as
    /// `(coefficient, operator string)` pairs in the mode convention of
    /// [`OpTerm`]. The five fixed models give one term per monomial of
    /// their documented energy expressions, in the order of those
    /// expressions; [`LocalHamiltonian::Terms`] gives its own terms. The
    /// parameter arrays are indexed and checked as the time convention
    /// requires (`tstp + 1`).
    fn terms_at(&self, tstp: i64) -> Vec<(Complex, Vec<(usize, bool)>)> {
        fn numbers(bits: &[usize]) -> Vec<(usize, bool)> {
            bits.iter().flat_map(|&b| [(b, true), (b, false)]).collect()
        }
        let c = |z: f64| Complex::new(z, 0.0);
        let one_body = |entries: &[(f64, usize)]| -> Vec<(Complex, Vec<(usize, bool)>)> {
            entries
                .iter()
                .map(|&(z, b)| (c(z), numbers(&[b])))
                .collect()
        };
        let pair = |z: f64, a: usize, b: usize| (c(z), numbers(&[a, b]));
        let kanamori = |norb: usize, jt: f64| -> Vec<(Complex, Vec<(usize, bool)>)> {
            kanamori_offdiag_terms_norb(norb, jt)
                .into_iter()
                .map(|term| (term.coeff, term.ops))
                .collect()
        };
        match self {
            LocalHamiltonian::SingleBand {
                mu,
                u,
                eps_up,
                eps_do,
            } => {
                let i = time_index(tstp, u.len(), "U");
                let iu = time_index(tstp, eps_up.len(), "eps_up");
                let id = time_index(tstp, eps_do.len(), "eps_do");
                vec![
                    (c(u[i]), numbers(&[0, 1])),
                    (c(eps_up[iu] - mu - u[i] * 0.5), numbers(&[0])),
                    (c(eps_do[id] - mu - u[i] * 0.5), numbers(&[1])),
                ]
            }
            LocalHamiltonian::TwoBand {
                mu,
                u,
                j,
                delta,
                bz,
            }
            | LocalHamiltonian::TwoBandKanamori {
                mu,
                u,
                j,
                delta,
                bz,
            } => {
                let iu = time_index(tstp, u.len(), "U");
                let ij = time_index(tstp, j.len(), "J");
                let idl = time_index(tstp, delta.len(), "delta");
                let ib = time_index(tstp, bz.len(), "Bz");
                let (ut, jt, del, bzt) = (u[iu], j[ij], delta[idl], bz[ib]);
                let half = 0.5 * (3.0 * ut - 5.0 * jt);
                // bits: A = 0, B = 1 per spin, up block low, dn block high
                let mut terms = one_body(&[
                    (bzt, 0),
                    (-bzt, 2),
                    (bzt, 1),
                    (-bzt, 3),
                    (0.5 * del, 0),
                    (-0.5 * del, 1),
                    (0.5 * del, 2),
                    (-0.5 * del, 3),
                    (-mu, 0),
                    (-mu, 1),
                    (-mu, 2),
                    (-mu, 3),
                    (-half, 0),
                    (-half, 1),
                    (-half, 2),
                    (-half, 3),
                ]);
                let inter = ut - 2.0 * jt;
                terms.extend([
                    pair(ut, 0, 2),
                    pair(ut, 1, 3),
                    pair(inter, 0, 1),
                    pair(inter, 0, 3),
                    pair(inter, 2, 1),
                    pair(inter, 2, 3),
                    pair(-jt, 0, 1),
                    pair(-jt, 2, 3),
                ]);
                if matches!(self, LocalHamiltonian::TwoBandKanamori { .. }) {
                    terms.extend(kanamori(2, jt));
                }
                terms
            }
            LocalHamiltonian::ThreeBand {
                mu,
                u,
                j,
                delta,
                bz,
            }
            | LocalHamiltonian::ThreeBandKanamori {
                mu,
                u,
                j,
                delta,
                bz,
            } => {
                let iu = time_index(tstp, u.len(), "U");
                let ij = time_index(tstp, j.len(), "J");
                let idl = time_index(tstp, delta.len(), "delta");
                let ib = time_index(tstp, bz.len(), "Bz");
                let (ut, jt, del, bzt) = (u[iu], j[ij], delta[idl], bz[ib]);
                let half = 0.5 * (5.0 * ut - 10.0 * jt);
                // bits: up block 0..2, dn block 3..5
                let mut terms = one_body(&[
                    (bzt, 0),
                    (bzt, 1),
                    (bzt, 2),
                    (-bzt, 3),
                    (-bzt, 4),
                    (-bzt, 5),
                    (0.5 * del, 0),
                    (0.5 * del, 3),
                    (-0.5 * del, 1),
                    (-0.5 * del, 4),
                    (-0.5 * del, 2),
                    (-0.5 * del, 5),
                    (-mu, 0),
                    (-mu, 1),
                    (-mu, 2),
                    (-mu, 3),
                    (-mu, 4),
                    (-mu, 5),
                    (-half, 0),
                    (-half, 1),
                    (-half, 2),
                    (-half, 3),
                    (-half, 4),
                    (-half, 5),
                ]);
                terms.extend([pair(ut, 0, 3), pair(ut, 1, 4), pair(ut, 2, 5)]);
                let inter = ut - 2.0 * jt;
                for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                    terms.extend([
                        pair(inter, a, b),
                        pair(inter, a, b + 3),
                        pair(inter, a + 3, b),
                        pair(inter, a + 3, b + 3),
                    ]);
                }
                terms.extend([
                    pair(-jt, 0, 1),
                    pair(-jt, 3, 4),
                    pair(-jt, 0, 2),
                    pair(-jt, 3, 5),
                    pair(-jt, 1, 2),
                    pair(-jt, 4, 5),
                ]);
                if matches!(self, LocalHamiltonian::ThreeBandKanamori { .. }) {
                    terms.extend(kanamori(3, jt));
                }
                terms
            }
            LocalHamiltonian::Terms(terms) => terms
                .iter()
                .map(|term| {
                    let i = time_index(tstp, term.coeff.len(), "Terms");
                    (term.coeff[i], term.ops.clone())
                })
                .collect(),
        }
    }

    /// [`Self::sector_block`] through the operator-string terms
    /// ([`Self::terms_at`]): the one evaluation path of every variant.
    fn sector_block_via_terms(&self, hs: &HilbertSpace, s: usize, tstp: i64) -> DenseMat {
        let dim = hs.sectors[s].dim;
        let mut h = DenseMat::zeros(dim);
        for (k, (coeff, ops)) in self.terms_at(tstp).into_iter().enumerate() {
            assert!(
                add_term_via_cop(&mut h, hs, s, coeff, &ops),
                "sector_block: term {k} leaves sector {s} (the Hamiltonian must conserve the sector quantum numbers)"
            );
        }
        h
    }

    /// Dense block `H_s(tstp)` of the Hamiltonian in the Fock basis of
    /// sector `s`. Every variant is evaluated through its
    /// operator-string terms ([`Self::terms_at`]): the one path of
    /// [`LocalHamiltonian`].
    pub fn sector_block(&self, hs: &HilbertSpace, s: usize, tstp: i64) -> DenseMat {
        assert!(s < hs.ns(), "sector_block: sector out of range");
        let (norb, name) = match self {
            LocalHamiltonian::SingleBand { .. } => (1, "SingleBand"),
            LocalHamiltonian::TwoBand { .. } => (2, "TwoBand"),
            LocalHamiltonian::TwoBandKanamori { .. } => (2, "TwoBandKanamori"),
            LocalHamiltonian::ThreeBand { .. } => (3, "ThreeBand"),
            LocalHamiltonian::ThreeBandKanamori { .. } => (3, "ThreeBandKanamori"),
            LocalHamiltonian::Terms(_) => (hs.norb, "Terms"),
        };
        assert_eq!(hs.norb, norb, "{name} Hamiltonian needs norb = {norb}");
        self.sector_block_via_terms(hs, s, tstp)
    }
}

/// Map `tstp` (with -1 = Matsubara) to the time-array index and
/// check the length.
fn time_index(tstp: i64, len: usize, name: &str) -> usize {
    let i = (tstp + 1) as usize;
    assert!(tstp >= -1, "{name}: tstp must be >= -1");
    assert!(i < len, "{name}: index {i} out of range (len {len})");
    i
}

/// Compile one operator-string term, `coeff` times the ordered
/// operator product `ops` (applied right-to-left), into the
/// sector-`s` block as a chain product of the sector c/cdag operator
/// blocks (`HilbertSpace::ops`) - the solver-side compiler,
/// mechanically independent of the ED-side per-state string
/// application in `ed.rs` (Tier 0a gates the two against each
/// other). Returns whether the operator chain stays inside the
/// sector: an operator that vanishes on the sector contributes
/// nothing (and violates nothing); a chain that ends in another
/// sector contributes nothing either, but is reported.
fn add_term_via_cop(
    h: &mut DenseMat,
    hs: &HilbertSpace,
    s: usize,
    coeff: Complex,
    ops: &[(usize, bool)],
) -> bool {
    let dim = hs.sectors[s].dim;
    let mut m = DenseMat::zeros(dim);
    for i in 0..dim {
        m.set(i, i, Complex::new(1.0, 0.0));
    }
    let mut cur = s;
    for &(mode, cre) in ops.iter().rev() {
        let orb = mode % hs.norb;
        let spin = mode / hs.norb;
        let Some((tsec, blk)) = hs.ops[hs.flavor(orb, spin, cre)].block(cur) else {
            return true;
        };
        m = blk.mat_mul(&m);
        cur = *tsec;
    }
    if cur != s {
        return false;
    }
    for i in 0..dim {
        for j in 0..dim {
            let v = h.get(i, j) + coeff * m.get(i, j);
            h.set(i, j, v);
        }
    }
    true
}

/// Whether `h` equals its Hermitian conjugate entry by entry within
/// `tol`: every pair of off-diagonal entries must differ by at most
/// `tol` (the criterion of the Hermitian eigensolvers).
fn is_hermitian(h: &DenseMat, tol: f64) -> bool {
    let n = h.size();
    for p in 0..n {
        for q in 0..p {
            if (h.get(p, q) - h.get(q, p).conj()).abs() > tol {
                return false;
            }
        }
    }
    true
}

/// Off-diagonal terms of the rotationally-invariant two-band
/// Kanamori interaction (wrapper of
/// [`kanamori_offdiag_terms_norb`] at `norb = 2`).
pub fn kanamori_offdiag_terms(j: f64) -> Vec<OpTerm> {
    kanamori_offdiag_terms_norb(2, j)
}

/// Off-diagonal terms of the rotationally-invariant `norb`-orbital
/// Kanamori interaction for every orbital pair `(a, b)`, `a < b`:
/// the spin-flip and pair-hopping strings with their Hermitian
/// conjugates (coefficients `-J` / `+J`; the fermionic signs are
/// fixed entirely by the operator construction and gated by the
/// N = 2 closed forms). Mode convention `spin * norb + orb`.
/// Together with the density-diagonal fill this completes the full
/// rotationally-invariant Kanamori interaction; no diagonal
/// re-derivation is needed (the diagonal already realizes
/// U / U - 2J / U - 3J).
pub fn kanamori_offdiag_terms_norb(norb: usize, j: f64) -> Vec<OpTerm> {
    assert!(norb >= 2, "kanamori_offdiag_terms_norb: norb must be >= 2");
    let mj = Complex::new(-j, 0.0);
    let pj = Complex::new(j, 0.0);
    let mut out = Vec::new();
    for a in 0..norb {
        for b in (a + 1)..norb {
            // spin-flip: -J (c^dag_{a,u} c_{a,d}) (c^dag_{b,d} c_{b,u}) + h.c.
            out.push(OpTerm {
                coeff: mj,
                ops: vec![(a, true), (norb + a, false), (norb + b, true), (b, false)],
            });
            out.push(OpTerm {
                coeff: mj,
                ops: vec![(b, true), (norb + b, false), (norb + a, true), (a, false)],
            });
            // pair-hopping: +J c^dag_{a,u} c^dag_{a,d} c_{b,d} c_{b,u} + h.c.
            out.push(OpTerm {
                coeff: pj,
                ops: vec![(a, true), (norb + a, true), (norb + b, false), (b, false)],
            });
            out.push(OpTerm {
                coeff: pj,
                ops: vec![(b, true), (norb + b, true), (norb + a, false), (a, false)],
            });
        }
    }
    out
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/units/hamilton/tests.rs"]
mod tests;
