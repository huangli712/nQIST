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
        let nmode = 2 * hs.norb;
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
        let nmode = 2 * hs.norb;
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
                ops: vec![
                    (a, true),
                    (norb + a, false),
                    (norb + b, true),
                    (b, false),
                ],
            });
            out.push(OpTerm {
                coeff: mj,
                ops: vec![
                    (b, true),
                    (norb + b, false),
                    (norb + a, true),
                    (a, false),
                ],
            });
            // pair-hopping: +J c^dag_{a,u} c^dag_{a,d} c_{b,d} c_{b,u} + h.c.
            out.push(OpTerm {
                coeff: pj,
                ops: vec![
                    (a, true),
                    (norb + a, true),
                    (norb + b, false),
                    (b, false),
                ],
            });
            out.push(OpTerm {
                coeff: pj,
                ops: vec![
                    (b, true),
                    (norb + b, true),
                    (norb + a, false),
                    (a, false),
                ],
            });
        }
    }
    out
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hilbert::{SectorClass, build};
    use kadanoffbaym::linalg::eigh;

    /// Constant time series of length `nt + 2` (index `tstp + 1`).
    fn series(v: f64, nt: usize) -> Vec<f64> {
        vec![v; nt + 2]
    }

    fn diag(h: &DenseMat) -> Vec<f64> {
        (0..h.size()).map(|i| h.get(i, i).re).collect()
    }

    /// Element-wise comparison within a tolerance (floating-point
    /// accumulation order differs between the check and the builder).
    fn assert_close(left: &[f64], right: &[f64], msg: &str) {
        assert_eq!(left.len(), right.len(), "{msg}: length");
        for (a, b) in left.iter().zip(right) {
            assert!((a - b).abs() < 1e-12, "{msg}: {a} vs {b}");
        }
    }

    #[test]
    fn single_band_benchmark_diagonal() {
        // benchmark equilibrium parameters: U0 = 3, mu = 0, eps = 0,
        // beta = 5. Sector energies (particle-hole symmetric form):
        // E(0) = 0, E(1) = -U/2, E(2) = 0 — the values printed by the
        // C++ reference run.log.
        let hs = build(1, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: series(3.0, 3),
            eps_up: series(0.0, 3),
            eps_do: series(0.0, 3),
        };
        let e0 = diag(&ham.sector_block(&hs, 0, -1));
        let e1 = diag(&ham.sector_block(&hs, 1, -1));
        let e2 = diag(&ham.sector_block(&hs, 2, -1));
        let e3 = diag(&ham.sector_block(&hs, 3, -1));
        assert_eq!(e0, vec![0.0]);
        assert_eq!(e1, vec![-1.5]);
        assert_eq!(e2, vec![-1.5]);
        assert_eq!(e3, vec![0.0]);
    }

    #[test]
    fn single_band_time_dependent_hand_check() {
        // U quench 3.0 -> 3.5 at tstp = 0, asymmetric level and mu:
        // E(1, up) = eps_up - mu - U/2, E(1, dn) = eps_do - mu - U/2,
        // E(2) = U + (eps_up - mu - U/2) + (eps_do - mu - U/2)
        let hs = build(1, SectorClass::SpinResolved);
        let mut u = series(3.0, 3);
        u[1] = 3.5; // tstp = 0
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.1,
            u,
            eps_up: series(0.25, 3),
            eps_do: series(-0.15, 3),
        };
        // equilibrium (tstp = -1, U = 3.0)
        assert_eq!(diag(&ham.sector_block(&hs, 2, -1)), vec![0.25 - 0.1 - 1.5]);
        assert_eq!(diag(&ham.sector_block(&hs, 1, -1)), vec![-0.15 - 0.1 - 1.5]);
        assert_eq!(
            diag(&ham.sector_block(&hs, 3, -1)),
            vec![3.0 + (0.25 - 0.1 - 1.5) + (-0.15 - 0.1 - 1.5)]
        );
        // after the quench (tstp = 0, U = 3.5)
        assert_eq!(diag(&ham.sector_block(&hs, 2, 0)), vec![0.25 - 0.1 - 1.75]);
        assert_eq!(
            diag(&ham.sector_block(&hs, 3, 0)),
            vec![3.5 + (0.25 - 0.1 - 1.75) + (-0.15 - 0.1 - 1.75)]
        );
    }

    #[test]
    fn single_band_atomic_pp_mu_matches_cpp() {
        // atomic-limit pseudo-particle chemical potential
        // pp_mu = emin - ln(Z)/beta, Z = sum over ALL atomic
        // eigenvalues of exp(-beta (E - emin))
        // (blueprint zeroth_order, ppsc.cpp). Benchmark: U0 = 3,
        // mu = 0, eps = 0, beta = 5 -> eigenvalues {0, -1.5, -1.5, 0}
        // -> pp_mu = -1.5 - ln(2 + 2 e^{-7.5})/5 = -1.63874...
        // (first printed line of the C++ run.log).
        let beta = 5.0;
        let hs = build(1, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: series(3.0, 3),
            eps_up: series(0.0, 3),
            eps_do: series(0.0, 3),
        };
        let mut evals: Vec<f64> = Vec::new();
        for s in 0..hs.ns() {
            let (w, _v) = eigh(&ham.sector_block(&hs, s, -1));
            evals.extend(w);
        }
        evals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(evals, vec![-1.5, -1.5, 0.0, 0.0]);

        let emin = evals[0];
        let z: f64 = evals.iter().map(|&e| (-beta * (e - emin)).exp()).sum();
        let pp_mu = emin - z.ln() / beta;

        // analytic value of the same sum (two states at 0, two at -1.5)
        let analytic = -1.5 - (2.0 + 2.0 * (-7.5f64).exp()).ln() / 5.0;
        assert!((pp_mu - analytic).abs() < 1e-12);
        // C++ first print "pp_dens, pp_mu = 2.00111, -1.63874"
        // (6 significant digits -> tolerance 5e-6)
        assert!((pp_mu - (-1.63874)).abs() < 5.0e-6);
        assert!((z - 2.00111).abs() < 5.0e-6);
    }

    #[test]
    fn two_band_kanamori_spectrum() {
        // U = 3, J = 0.4, mu = delta = Bz = 0:
        // half-filling shift s = 0.5 (3U - 5J) = 3.5
        // E(0) = 0, E(N=1) = E(N=3) = -s, E(N=4) = 0 (p-h symmetry),
        // pair energies E(2P config) - 2 E(1P):
        //   same-orbital U = 3, inter-orbital opp. spin U - 2J = 2.2,
        //   inter-orbital parallel U - 3J = 1.8  (prb96 Fig.1 pattern)
        let hs = build(2, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: series(3.0, 3),
            j: series(0.4, 3),
            delta: series(0.0, 3),
            bz: series(0.0, 3),
        };
        let s = 0.5 * (3.0 * 3.0 - 5.0 * 0.4);

        // empty and full sectors (particle-hole symmetry puts the
        // fully-filled state at the empty-state energy, up to rounding)
        assert_close(&diag(&ham.sector_block(&hs, 0, -1)), &[0.0], "sector 0");
        assert_close(&diag(&ham.sector_block(&hs, 8, -1)), &[0.0], "sector 8");

        // one-particle sectors 1 (0,1): [A-, B-], 3 (1,0): [A+, B+]
        assert_close(&diag(&ham.sector_block(&hs, 1, -1)), &[-s, -s], "sector 1");
        assert_close(&diag(&ham.sector_block(&hs, 3, -1)), &[-s, -s], "sector 3");

        // three-particle sectors 5 (1,2): [1101, 1110], 7 (2,1): [0111, 1011]
        assert_close(&diag(&ham.sector_block(&hs, 5, -1)), &[-s, -s], "sector 5");
        assert_close(&diag(&ham.sector_block(&hs, 7, -1)), &[-s, -s], "sector 7");

        // two-particle parallel-spin sectors 2 (0,2): [A-B-],
        // 6 (2,0): [A+B+]: pair energy U - 3J
        let e_par = -2.0 * s + (3.0 - 3.0 * 0.4);
        assert_close(&diag(&ham.sector_block(&hs, 2, -1)), &[e_par], "sector 2");
        assert_close(&diag(&ham.sector_block(&hs, 6, -1)), &[e_par], "sector 6");

        // (1,1) sector 4, states [0101, 0110, 1001, 1010] =
        // [A+A-, B+A-, A+B-, B+B-]: same-orbital U, inter-orbital U-2J
        let e_same = -2.0 * s + 3.0;
        let e_opp = -2.0 * s + (3.0 - 2.0 * 0.4);
        assert_close(
            &diag(&ham.sector_block(&hs, 4, -1)),
            &[e_same, e_opp, e_opp, e_same],
            "sector 4",
        );

        // extracted pair energies match the prb96 Fig.1 multiplet
        assert_eq!(e_same - 2.0 * (-s), 3.0); // E_[up dn, 0] = U
        assert_eq!(e_opp - 2.0 * (-s), 3.0 - 2.0 * 0.4); // E_[up, dn] = U - 2J
        assert_eq!(e_par - 2.0 * (-s), 3.0 - 3.0 * 0.4); // E_high = U - 3J
    }

    #[test]
    fn two_band_delta_and_field() {
        // delta = 0.6 splits the orbitals by 0.5*delta*(n1 - n2),
        // Bz = 0.7 couples to the magnetization m
        let hs = build(2, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: series(3.0, 3),
            j: series(0.4, 3),
            delta: series(0.6, 3),
            bz: series(0.7, 3),
        };
        let s = 0.5 * (3.0 * 3.0 - 5.0 * 0.4);
        // sector 3 (1,0): states [A+ (0001), B+ (0010)]
        assert_close(
            &diag(&ham.sector_block(&hs, 3, -1)),
            &[-s + 0.3 + 0.7, -s - 0.3 + 0.7],
            "sector 3",
        );
        // sector 1 (0,1): states [A- (0100), B- (1000)]
        assert_close(
            &diag(&ham.sector_block(&hs, 1, -1)),
            &[-s + 0.3 - 0.7, -s - 0.3 - 0.7],
            "sector 1",
        );
    }

    #[test]
    fn kanamori_tier0a_blocks_match_ed_compiler() {
        // Tier 0a: the solver-side compiler (sector c/cdag chain
        // products inside sector_block) must equal the ED-side
        // full-space string application (ed::hamiltonian_at with the
        // density-density variant plus the explicit terms) element
        // by element, on every sector and both time slices.
        let hs = build(2, SectorClass::SpinResolved);
        let mut u = series(3.0, 3);
        u[1] = 3.4; // tstp = 0 quench exercises the per-slice terms
        let mut j = series(0.4, 3);
        j[1] = 0.5;
        let hamk = LocalHamiltonian::TwoBandKanamori {
            mu: 0.0,
            u: u.clone(),
            j: j.clone(),
            delta: series(0.8, 3),
            bz: series(0.3, 3),
        };
        let hamd = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u,
            j,
            delta: series(0.8, 3),
            bz: series(0.3, 3),
        };
        for tstp in [-1i64, 0] {
            let jt = if tstp < 0 { 0.4 } else { 0.5 };
            let terms = kanamori_offdiag_terms(jt);
            let full = crate::ed::hamiltonian_at(&hamd, &hs, &[], &terms, tstp);
            for s in 0..hs.ns() {
                let blk = hamk.sector_block(&hs, s, tstp);
                let d = hs.sectors[s].dim;
                for i in 0..d {
                    for jj in 0..d {
                        let a = blk.get(i, jj);
                        let b = full.get(
                            hs.sectors[s].states[i] as usize,
                            hs.sectors[s].states[jj] as usize,
                        );
                        let dz = a - b;
                        assert!(
                            (dz * dz.conj()).re < 1e-24,
                            "tstp {tstp} sector {s} ({i},{jj}): {a:?} vs {b:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn kanamori_tier0b_multiplet_closed_forms() {
        // Tier 0b (no hand-derived signs involved): with U = 3,
        // J = 0.4 (shift s = 3.5, delta = Bz = 0) the N = 2 multiplet
        // must be the textbook rotationally-invariant pattern:
        // inter-orbital singlet U - J, triplet U - 3J degenerate with
        // the M_S = +-1 parallel-spin sectors (that degeneracy is
        // the rotational-invariance signature; density-density only
        // would give the diagonal {-4.8, -4.8, -4.4, -4.4} with no
        // triplet), intra-orbital triplet U - J and singlet U + J.
        let hs = build(2, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::TwoBandKanamori {
            mu: 0.0,
            u: series(3.0, 3),
            j: series(0.4, 3),
            delta: series(0.0, 3),
            bz: series(0.0, 3),
        };
        let s = 0.5 * (3.0 * 3.0 - 5.0 * 0.4);
        let e_t = -2.0 * s + (3.0 - 3.0 * 0.4); // S = 1, U - 3J
        let e_uj = -2.0 * s + (3.0 - 0.4); // U - J (S = 0 inter, S = 1 intra)
        let e_s = -2.0 * s + (3.0 + 0.4); // S = 0 intra, U + J
        let mut w4: Vec<f64> = {
            let (w, _) = eigh(&ham.sector_block(&hs, 4, -1));
            w
        };
        w4.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let want4 = [e_t, e_uj, e_uj, e_s];
        for (a, b) in w4.iter().zip(want4) {
            assert!(
                (a - b).abs() < 1e-10,
                "sector 4 spectrum {w4:?} vs {want4:?}"
            );
        }
        // M_S = +-1 sectors degenerate with the S = 1 triplet
        assert_close(&diag(&ham.sector_block(&hs, 2, -1)), &[e_t], "sector 2");
        assert_close(&diag(&ham.sector_block(&hs, 6, -1)), &[e_t], "sector 6");
        // PH consistency of the half-filling shift at delta = Bz = 0
        // (the off-diagonal strings live in the N = 2 sector only)
        assert_close(&diag(&ham.sector_block(&hs, 0, -1)), &[0.0], "sector 0");
        assert_close(&diag(&ham.sector_block(&hs, 8, -1)), &[0.0], "sector 8");
        let mut w1 = diag(&ham.sector_block(&hs, 1, -1));
        let mut w3 = diag(&ham.sector_block(&hs, 5, -1));
        w1.extend(diag(&ham.sector_block(&hs, 3, -1)));
        w3.extend(diag(&ham.sector_block(&hs, 7, -1)));
        w1.sort_by(|a, b| a.partial_cmp(b).unwrap());
        w3.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_close(&w1, &[-s, -s, -s, -s], "N = 1");
        assert_close(&w3, &[-s, -s, -s, -s], "N = 3");
    }

    /// Diagonal energy of the three-band occupation pattern `psi`
    /// (bits `spin * norb + orb`: 1u, 2u, 3u, 1d, 2d, 3d) at `tstp`
    /// through the sector layout `s = N_up * 4 + N_dn`.
    fn three_band_energy(ham: &LocalHamiltonian, hs: &HilbertSpace, psi: u64, tstp: i64) -> f64 {
        let n_up = (psi & 0b111).count_ones() as usize;
        let n_dn = (psi & 0b111000).count_ones() as usize;
        let s = n_up * 4 + n_dn;
        let idx = hs.sectors[s].states.iter().position(|&x| x == psi).unwrap();
        ham.sector_block(hs, s, tstp).get(idx, idx).re
    }

    #[test]
    fn three_band_hand_energies() {
        // U = 3, J = 0.4 (shift 5.5), delta = 0.8, Bz = 0.1, mu = 0.2:
        // diagonal energies of selected occupation patterns by hand
        let hs = build(3, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::ThreeBand {
            mu: 0.2,
            u: series(3.0, 3),
            j: series(0.4, 3),
            delta: series(0.8, 3),
            bz: series(0.1, 3),
        };
        for (psi, want) in [
            (0b000000u64, 0.0),  // empty
            (0b000001, -5.2),    // 1u: 0.4 - 0.2 - 5.5 + 0.1
            (0b000010, -6.0),    // 2u: -0.4 - 0.2 - 5.5 + 0.1
            (0b000100, -6.0),    // 3u
            (0b001001, -7.6),    // 1u 1d: 0.8 - 0.4 - 11 + U
            (0b000011, -9.4),    // 1u 2u: -0.4 - 11 + 0.2 + (U - 3J)
            (0b010001, -9.2),    // 1u 2d: -0.4 - 11 + (U - 2J)
            (0b000111, -11.8),   // 1u 2u 3u: -0.4 - 0.6 - 16.5 + 0.3 + 3(U - 2J) - 3J
            (0b111111, -2.0),    // full: -0.8 - 1.2 - 33 + 15U - 30J
        ] {
            let e = three_band_energy(&ham, &hs, psi, -1);
            assert!((e - want).abs() < 1e-12, "pattern {psi:06b}: {e} vs {want}");
        }
    }

    #[test]
    fn three_band_particle_hole_symmetry() {
        // at mu = delta = Bz = 0 the half-filling shift makes the
        // spectrum exactly particle-hole symmetric: E(psi_bar) = E(psi)
        // for every one of the 64 Fock states (N = 1 <-> 5, 2 <-> 4)
        let hs = build(3, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::ThreeBand {
            mu: 0.0,
            u: series(3.0, 3),
            j: series(0.4, 3),
            delta: series(0.0, 3),
            bz: series(0.0, 3),
        };
        for psi in 0..64u64 {
            let d = three_band_energy(&ham, &hs, psi, -1)
                - three_band_energy(&ham, &hs, !psi & 0b111111, -1);
            assert!(d.abs() < 1e-12, "pattern {psi:06b}: PH mismatch {d}");
        }
    }

    #[test]
    fn three_band_time_dependent_hand_check() {
        // U quench 3.0 -> 3.5 and delta quench 0 -> 0.8 at tstp = 0
        // (shift 5.5 -> 6.75): the doublon and the single occupation
        // move by their analytic increments
        let hs = build(3, SectorClass::SpinResolved);
        let mut u = series(3.0, 3);
        u[1] = 3.5; // tstp = 0
        let mut delta = series(0.0, 3);
        delta[1] = 0.8; // tstp = 0
        let ham = LocalHamiltonian::ThreeBand {
            mu: 0.0,
            u,
            j: series(0.4, 3),
            delta,
            bz: series(0.0, 3),
        };
        for (psi, e_eq, e_q) in [
            (0b000001u64, -5.5, 0.4 - 6.75), // 1u
            (0b001001, -8.0, 0.8 - 13.5 + 3.5), // 1u 1d
        ] {
            let e0 = three_band_energy(&ham, &hs, psi, -1);
            let e1 = three_band_energy(&ham, &hs, psi, 0);
            assert!((e0 - e_eq).abs() < 1e-12, "pattern {psi:06b}: {e0} vs {e_eq}");
            assert!((e1 - e_q).abs() < 1e-12, "pattern {psi:06b}: {e1} vs {e_q}");
        }
    }

    #[test]
    fn three_band_kanamori_j0_equals_density() {
        let hs = build(3, SectorClass::SpinResolved);
        let len = 3;
        let density = LocalHamiltonian::ThreeBand {
            mu: 0.2,
            u: series(3.0, len),
            j: series(0.0, len), // same J as the full variant below
            delta: series(0.8, len),
            bz: series(0.1, len),
        };
        let full_j0 = LocalHamiltonian::ThreeBandKanamori {
            mu: 0.2,
            u: series(3.0, len),
            j: series(0.0, len), // the off-diagonal strings vanish
            delta: series(0.8, len),
            bz: series(0.1, len),
        };
        for tstp in [-1i64, 0] {
            for s in 0..hs.ns() {
                let a = density.sector_block(&hs, s, tstp);
                let b = full_j0.sector_block(&hs, s, tstp);
                for i in 0..a.size() {
                    for j in 0..a.size() {
                        assert!(
                            (a.get(i, j) - b.get(i, j)).abs() < 1e-15,
                            "tstp {tstp} sector {s} ({i},{j})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn three_band_kanamori_multiplet_closed_forms() {
        // U = 3, J = 0.4, hand-checked with the shift s = 0.5 (5U - 10J).
        // (1,1) sector: the three intra-orbital doublons mix through
        // pair hopping (+J) -> {U + 2J, U - J, U - J}; each orbital
        // pair contributes a spin-flip-mixed Sz = 0 pair
        // -> {U - 3J (triplet), U - J (singlet)} per pair. Sorted
        // (relative to -2s): [U - 3J] x3, [U - J] x5, [U + 2J].
        let hs = build(3, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::ThreeBandKanamori {
            mu: 0.0,
            u: series(3.0, 3),
            j: series(0.4, 3),
            delta: series(0.0, 3),
            bz: series(0.0, 3),
        };
        let s = 0.5 * (5.0 * 3.0 - 10.0 * 0.4);
        // sector index = N_up * (norb + 1) + N_dn
        let (w, _) = eigh(&ham.sector_block(&hs, 5, -1));
        let mut got: Vec<f64> = w.iter().map(|x| x + 2.0 * s).collect();
        got.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut want = vec![3.0 - 3.0 * 0.4; 3];
        want.extend(vec![3.0 - 0.4; 5]);
        want.push(3.0 + 2.0 * 0.4);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-10, "(1,1) spectrum {got:?} vs {want:?}");
        }
        // (N_up, N_dn) = (2, 0) and (0, 2): three parallel-spin pairs,
        // no off-diagonal string acts -> U - 3J each
        for sec in [8usize, 2] {
            let (w, _) = eigh(&ham.sector_block(&hs, sec, -1));
            for x in w {
                assert!((x + 2.0 * s - (3.0 - 3.0 * 0.4)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn three_band_kanamori_tier0a_matches_ed_compiler() {
        // solver-side dense sector blocks vs the ED-side full-space
        // string application on the density variant plus the same terms
        let hs = build(3, SectorClass::SpinResolved);
        let mut u = series(3.0, 3);
        u[1] = 3.4; // tstp = 0 quench exercises the per-slice terms
        let mut j = series(0.4, 3);
        j[1] = 0.5;
        let full = LocalHamiltonian::ThreeBandKanamori {
            mu: 0.1,
            u: u.clone(),
            j: j.clone(),
            delta: series(0.8, 3),
            bz: series(0.3, 3),
        };
        let density = LocalHamiltonian::ThreeBand {
            mu: 0.1,
            u,
            j,
            delta: series(0.8, 3),
            bz: series(0.3, 3),
        };
        for tstp in [-1i64, 0] {
            let jt = if tstp < 0 { 0.4 } else { 0.5 };
            let terms = kanamori_offdiag_terms_norb(3, jt);
            let full_ed = crate::ed::hamiltonian_at(&density, &hs, &[], &terms, tstp);
            for s in 0..hs.ns() {
                let blk = full.sector_block(&hs, s, tstp);
                let d = hs.sectors[s].dim;
                for i in 0..d {
                    for jj in 0..d {
                        let a = blk.get(i, jj);
                        let b = full_ed.get(
                            hs.sectors[s].states[i] as usize,
                            hs.sectors[s].states[jj] as usize,
                        );
                        assert!(
                            (a - b).abs() < 1e-14,
                            "tstp {tstp} sector {s} ({i},{jj}): {a:?} vs {b:?}"
                        );
                    }
                }
            }
        }
    }

    /// `c^dag_mode c_mode` as an operator string.
    fn number(mode: usize) -> Vec<(usize, bool)> {
        vec![(mode, true), (mode, false)]
    }

    /// The single-band Hubbard model of the fixed variant, written in
    /// the general operator-string form.
    fn single_band_term_list(mu: f64, u: &[f64], eps_up: &[f64], eps_do: &[f64]) -> Vec<Term> {
        let level = |eps: &[f64]| -> Vec<Complex> {
            (0..u.len())
                .map(|k| Complex::new(eps[k] - mu - 0.5 * u[k], 0.0))
                .collect()
        };
        vec![
            Term {
                coeff: u.iter().map(|&x| Complex::new(x, 0.0)).collect(),
                ops: [number(0), number(1)].concat(),
            },
            Term {
                coeff: level(eps_up),
                ops: number(0),
            },
            Term {
                coeff: level(eps_do),
                ops: number(1),
            },
        ]
    }

    #[test]
    fn terms_match_the_single_band_variant_exactly() {
        // time-dependent parameters with a different value on several
        // time indices: the operator-string form must reproduce the
        // explicit fill entry by entry
        let mut u = series(3.0, 3);
        u[1] = 3.5;
        u[3] = 3.2;
        let mut eps_up = series(0.25, 3);
        eps_up[2] = -0.4;
        let fixed = LocalHamiltonian::SingleBand {
            mu: 0.1,
            u: u.clone(),
            eps_up: eps_up.clone(),
            eps_do: series(-0.15, 3),
        };
        let general =
            LocalHamiltonian::Terms(single_band_term_list(0.1, &u, &eps_up, &series(-0.15, 3)));
        for class in [SectorClass::SpinResolved, SectorClass::ParticleNumber] {
            let hs = build(1, class);
            for s in 0..hs.ns() {
                for tstp in -1..=3i64 {
                    let a = fixed.sector_block(&hs, s, tstp);
                    let b = general.sector_block(&hs, s, tstp);
                    for i in 0..hs.sectors[s].dim {
                        for j in 0..hs.sectors[s].dim {
                            let (x, y) = (a.get(i, j), b.get(i, j));
                            assert_eq!(
                                (x.re, x.im),
                                (y.re, y.im),
                                "class {class:?} sector {s} ({i},{j}) tstp {tstp}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn terms_complex_hopping_hand_check() {
        // H = eps (n_up + n_dn) + t c^dag_up c_dn + t* c^dag_dn c_up in
        // the one-particle sector (states |up> = 1, |dn> = 2):
        // [[eps, t], [t*, eps]]
        let eps = Complex::new(0.7, 0.0);
        let t = Complex::new(0.3, 0.4);
        let c = |z: Complex| vec![z; 4];
        let ham = LocalHamiltonian::Terms(vec![
            Term {
                coeff: c(eps),
                ops: number(0),
            },
            Term {
                coeff: c(eps),
                ops: number(1),
            },
            Term {
                coeff: c(t),
                ops: vec![(0, true), (1, false)],
            },
            Term {
                coeff: c(t.conj()),
                ops: vec![(1, true), (0, false)],
            },
        ]);
        let hs = build(1, SectorClass::ParticleNumber);
        let h = ham.sector_block(&hs, 1, -1);
        assert_eq!(h.size(), 2);
        assert_eq!(h.get(0, 0), eps);
        assert_eq!(h.get(1, 1), eps);
        assert_eq!(h.get(0, 1), t);
        assert_eq!(h.get(1, 0), t.conj());
        // the hopping has no matrix element in the empty and the doubly
        // occupied sectors
        let h0 = ham.sector_block(&hs, 0, -1);
        let h2 = ham.sector_block(&hs, 2, -1);
        assert_eq!((h0.get(0, 0), h2.get(0, 0)), (Complex::ZERO, 2.0 * eps));
    }

    #[test]
    #[should_panic(expected = "leaves sector")]
    fn terms_reject_a_term_that_leaves_a_spin_resolved_sector() {
        // the spin-flip string c^dag_up c_dn changes (N_up, N_dn)
        let hs = build(1, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::Terms(vec![Term {
            coeff: vec![Complex::ONE; 4],
            ops: vec![(0, true), (1, false)],
        }]);
        let _ = ham.sector_block(&hs, 1, -1);
    }

    #[test]
    fn from_terms_accepts_the_single_band_terms() {
        let u = series(3.0, 3);
        for class in [SectorClass::SpinResolved, SectorClass::ParticleNumber] {
            let hs = build(1, class);
            let fixed = LocalHamiltonian::SingleBand {
                mu: 0.0,
                u: u.clone(),
                eps_up: series(0.0, 3),
                eps_do: series(0.0, 3),
            };
            let general = LocalHamiltonian::from_terms(
                &hs,
                single_band_term_list(0.0, &u, &series(0.0, 3), &series(0.0, 3)),
            )
            .expect("the single-band terms are a valid Hamiltonian");
            for s in 0..hs.ns() {
                let (a, b) = (
                    fixed.sector_block(&hs, s, -1),
                    general.sector_block(&hs, s, -1),
                );
                assert_eq!(a.raw(), b.raw(), "class {class:?} sector {s}");
            }
        }
    }

    #[test]
    fn from_terms_rejects_a_non_hermitian_term_list() {
        // a hopping term without its Hermitian conjugate
        let hs = build(1, SectorClass::ParticleNumber);
        let terms = vec![
            Term {
                coeff: vec![Complex::ONE; 4],
                ops: number(0),
            },
            Term {
                coeff: vec![Complex::ONE; 4],
                ops: vec![(0, true), (1, false)],
            },
        ];
        let err = LocalHamiltonian::from_terms(&hs, terms).unwrap_err();
        assert!(err.contains("not Hermitian"), "{err}");
    }

    #[test]
    fn from_terms_rejects_a_term_that_leaves_a_sector() {
        let hs = build(1, SectorClass::SpinResolved);
        let terms = vec![Term {
            coeff: vec![Complex::ONE; 4],
            ops: vec![(0, true), (1, false)],
        }];
        let err = LocalHamiltonian::from_terms(&hs, terms).unwrap_err();
        assert!(err.contains("leaves sector"), "{err}");
    }

    #[test]
    fn from_terms_rejects_malformed_terms() {
        let hs = build(1, SectorClass::SpinResolved);
        // coefficient arrays of different lengths
        let terms = vec![
            Term {
                coeff: vec![Complex::ONE; 4],
                ops: number(0),
            },
            Term {
                coeff: vec![Complex::ONE; 3],
                ops: number(1),
            },
        ];
        let err = LocalHamiltonian::from_terms(&hs, terms).unwrap_err();
        assert!(err.contains("coefficients"), "{err}");
        // a mode beyond the Hilbert space (norb = 1 has modes 0 and 1)
        let terms = vec![Term {
            coeff: vec![Complex::ONE; 4],
            ops: number(2),
        }];
        let err = LocalHamiltonian::from_terms(&hs, terms).unwrap_err();
        assert!(err.contains("mode 2"), "{err}");
    }

    /// A deterministic pseudo-random Hermitian Fock-basis matrix that
    /// vanishes between different sectors (the Hamiltonian must
    /// conserve the sector quantum numbers) and is general inside them.
    fn random_hermitian(hs: &HilbertSpace, seed: usize) -> Vec<Complex> {
        let dim = hs.nh();
        let mut h = vec![Complex::ZERO; dim * dim];
        let mut state = (seed.wrapping_mul(2654435761) | 1) as u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        };
        for col in 0..dim {
            for row in col..dim {
                if hs.sector_of[row] != hs.sector_of[col] {
                    continue;
                }
                let z = if row == col {
                    Complex::new(next(), 0.0)
                } else {
                    Complex::new(next(), next())
                };
                h[row * dim + col] = z;
                h[col * dim + row] = z.conj();
            }
        }
        h
    }

    #[test]
    fn from_fock_matrix_round_trips_through_the_sector_blocks() {
        for (norb, class) in [
            (1, SectorClass::ParticleNumber),
            (1, SectorClass::SpinResolved),
            (2, SectorClass::ParticleNumber),
            (2, SectorClass::SpinResolved),
        ] {
            let hs = build(norb, class);
            let h = random_hermitian(&hs, 7 + norb);
            let ham = LocalHamiltonian::from_fock_matrix(&hs, &h, 3)
                .expect("a Hermitian matrix is a valid Hamiltonian");
            let dim = hs.nh();
            for tstp in [-1i64, 0, 3] {
                // the sector blocks scattered back into the full space
                let full = crate::ed::hamiltonian_at(&ham, &hs, &[], &[], tstp);
                for p in 0..dim {
                    for q in 0..dim {
                        assert_eq!(
                            full.get(p, q),
                            h[p * dim + q],
                            "norb {norb} class {class:?} ({p},{q}) tstp {tstp}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn from_fock_matrix_rejects_a_non_hermitian_matrix() {
        let hs = build(1, SectorClass::ParticleNumber);
        let dim = hs.nh();
        let mut h = vec![Complex::ZERO; dim * dim];
        // |up><dn| without its conjugate
        h[1 * dim + 2] = Complex::ONE;
        let err = LocalHamiltonian::from_fock_matrix(&hs, &h, 3).unwrap_err();
        assert!(err.contains("not Hermitian"), "{err}");
    }

    /// The five fixed models with a different value on every time index.
    fn fixed_models() -> Vec<LocalHamiltonian> {
        let ramp =
            |lo: f64, step: f64| -> Vec<f64> { (0..5).map(|k| lo + step * k as f64).collect() };
        let two = |full: bool| {
            let (u, j, delta, bz) = (
                ramp(2.0, 0.2),
                ramp(0.4, 0.05),
                ramp(0.8, -0.1),
                ramp(0.3, 0.02),
            );
            if full {
                LocalHamiltonian::TwoBandKanamori {
                    mu: 0.2,
                    u,
                    j,
                    delta,
                    bz,
                }
            } else {
                LocalHamiltonian::TwoBand {
                    mu: 0.2,
                    u,
                    j,
                    delta,
                    bz,
                }
            }
        };
        let three = |full: bool| {
            let (u, j, delta, bz) = (
                ramp(4.0, 0.1),
                ramp(0.6, 0.03),
                ramp(1.0, 0.1),
                ramp(-0.2, 0.05),
            );
            if full {
                LocalHamiltonian::ThreeBandKanamori {
                    mu: 0.0,
                    u,
                    j,
                    delta,
                    bz,
                }
            } else {
                LocalHamiltonian::ThreeBand {
                    mu: 0.0,
                    u,
                    j,
                    delta,
                    bz,
                }
            }
        };
        vec![
            LocalHamiltonian::SingleBand {
                mu: 0.1,
                u: ramp(3.0, 0.3),
                eps_up: ramp(0.25, -0.1),
                eps_do: ramp(-0.15, 0.05),
            },
            two(false),
            two(true),
            three(false),
            three(true),
        ]
    }

    #[test]
    fn fixed_models_match_their_operator_string_terms() {
        let mut worst = 0.0f64;
        for (m, ham) in fixed_models().into_iter().enumerate() {
            let norb = match m {
                0 => 1,
                1 | 2 => 2,
                _ => 3,
            };
            for class in [SectorClass::SpinResolved, SectorClass::ParticleNumber] {
                let hs = build(norb, class);
                for s in 0..hs.ns() {
                    for tstp in -1..=3i64 {
                        let a = reference_sector_block(&ham, &hs, s, tstp);
                        let b = ham.sector_block(&hs, s, tstp);
                        let n = a.size();
                        let scale = (0..n)
                            .flat_map(|i| {
                                let a = &a;
                                (0..n).map(move |j| a.get(i, j).abs())
                            })
                            .fold(1.0, f64::max);
                        for i in 0..n {
                            for j in 0..n {
                                let d = (a.get(i, j) - b.get(i, j)).abs();
                                worst = worst.max(d / scale);
                                assert!(
                                    d <= 1e-13 * scale,
                                    "reference vs sector_block: model {m} class {class:?} sector {s} ({i},{j}) tstp {tstp}: {d} (scale {scale})"
                                );
                            }
                        }
                    }
                }
            }
        }
        eprintln!("fixed models: worst |explicit - terms| / scale = {worst:e}");
    }

    /// The former explicit fills of the fixed models, kept verbatim as
    /// the reference of the operator-string evaluation.
    fn reference_occ(psi: u64, b: usize) -> f64 {
        ((psi >> b) & 1) as f64
    }

    /// Density-diagonal block shared by the two-band variants.
    fn reference_twoband_diagonal_block(
        hs: &HilbertSpace,
        s: usize,
        mu: f64,
        ut: f64,
        jt: f64,
        del: f64,
        bzt: f64,
    ) -> DenseMat {
        let half_filling_shift = 0.5 * (3.0 * ut - 5.0 * jt);
        let dim = hs.sectors[s].dim;
        let mut h = DenseMat::zeros(dim);
        for (col, &psi) in hs.sectors[s].states.iter().enumerate() {
            // bits: A=0, B=1 per spin; up block low, dn block high
            let n1u = reference_occ(psi, 0);
            let n2u = reference_occ(psi, 1);
            let n1d = reference_occ(psi, 2);
            let n2d = reference_occ(psi, 3);
            let n1 = n1u + n1d;
            let n2 = n2u + n2d;
            let n = n1 + n2;
            let m = n1u - n1d + n2u - n2d;
            let e = bzt * m + 0.5 * del * (n1 - n2) - mu * n - half_filling_shift * n
                + ut * (n1u * n1d + n2u * n2d)
                + (ut - 2.0 * jt) * (n1 * n2)
                - jt * (n1u * n2u + n1d * n2d);
            h.set(col, col, Complex::new(e, 0.0));
        }
        h
    }

    /// Density-diagonal block shared by the three-band variants.
    fn reference_threeband_diagonal_block(
        hs: &HilbertSpace,
        s: usize,
        mu: f64,
        ut: f64,
        jt: f64,
        del: f64,
        bzt: f64,
    ) -> DenseMat {
        let half_filling_shift = 0.5 * (5.0 * ut - 10.0 * jt);
        let dim = hs.sectors[s].dim;
        let mut h = DenseMat::zeros(dim);
        for (col, &psi) in hs.sectors[s].states.iter().enumerate() {
            let n1u = reference_occ(psi, 0);
            let n2u = reference_occ(psi, 1);
            let n3u = reference_occ(psi, 2);
            let n1d = reference_occ(psi, 3);
            let n2d = reference_occ(psi, 4);
            let n3d = reference_occ(psi, 5);
            let n1 = n1u + n1d;
            let n2 = n2u + n2d;
            let n3 = n3u + n3d;
            let n = n1 + n2 + n3;
            let m = n1u - n1d + n2u - n2d + n3u - n3d;
            let e = bzt * m + 0.5 * del * (n1 - n2 - n3) - mu * n - half_filling_shift * n
                + ut * (n1u * n1d + n2u * n2d + n3u * n3d)
                + (ut - 2.0 * jt) * (n1 * n2 + n1 * n3 + n2 * n3)
                - jt * (n1u * n2u + n1d * n2d + n1u * n3u + n1d * n3d + n2u * n3u + n2d * n3d);
            h.set(col, col, Complex::new(e, 0.0));
        }
        h
    }

    /// The former explicit `sector_block` of the five fixed models.
    fn reference_sector_block(
        ham: &LocalHamiltonian,
        hs: &HilbertSpace,
        s: usize,
        tstp: i64,
    ) -> DenseMat {
        use super::{
            add_term_via_cop, kanamori_offdiag_terms, kanamori_offdiag_terms_norb, time_index,
        };
        match ham {
            LocalHamiltonian::SingleBand {
                mu,
                u,
                eps_up,
                eps_do,
            } => {
                let i = time_index(tstp, u.len(), "U");
                let iu = time_index(tstp, eps_up.len(), "eps_up");
                let id = time_index(tstp, eps_do.len(), "eps_do");
                let dim = hs.sectors[s].dim;
                let mut h = DenseMat::zeros(dim);
                for (col, &psi) in hs.sectors[s].states.iter().enumerate() {
                    let n_up = reference_occ(psi, 0);
                    let n_dn = reference_occ(psi, 1);
                    let e = u[i] * n_up * n_dn
                        + (eps_up[iu] - mu - u[i] * 0.5) * n_up
                        + (eps_do[id] - mu - u[i] * 0.5) * n_dn;
                    h.set(col, col, Complex::new(e, 0.0));
                }
                h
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
                let mut h =
                    reference_twoband_diagonal_block(hs, s, *mu, u[iu], j[ij], delta[idl], bz[ib]);
                if matches!(ham, LocalHamiltonian::TwoBandKanamori { .. }) {
                    for term in kanamori_offdiag_terms(j[ij]) {
                        add_term_via_cop(&mut h, hs, s, term.coeff, &term.ops);
                    }
                }
                h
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
                let mut h = reference_threeband_diagonal_block(
                    hs, s, *mu, u[iu], j[ij], delta[idl], bz[ib],
                );
                if matches!(ham, LocalHamiltonian::ThreeBandKanamori { .. }) {
                    for term in kanamori_offdiag_terms_norb(3, j[ij]) {
                        add_term_via_cop(&mut h, hs, s, term.coeff, &term.ops);
                    }
                }
                h
            }
            LocalHamiltonian::Terms(_) => unreachable!("the reference covers the fixed models"),
        }
    }
}
