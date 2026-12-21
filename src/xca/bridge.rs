// Project : nQIST
// File    : src/xca/bridge.rs
// Purpose : the bridge between the nQIST impurity model and xca

//! The bridge between the nQIST impurity model and [`crate::xca`]:
//! the local Hamiltonian and the fundamental operators of a
//! [`HilbertSpace`](crate::hilbert::HilbertSpace) scattered into the
//! Fock-basis matrices `xca` takes, the correspondence of its
//! blocks with the nQIST sectors, the hybridization channels in the
//! form `xca` takes, the evaluation of `xca` functions on the
//! nQIST imaginary-time grid, and the engine behind
//! [`Solver::Xca`](crate::solver::Solver::Xca) that ties them together.
//!
//! Conventions on both sides: a Fock state is the occupation bit mask
//! `bit = spin * norb + orb`, so the Fock index of `xca` is the
//! nQIST bit mask and its flavour `a` is the mode of bit `a`. The
//! sectors of nQIST are the joint eigenspaces of the particle numbers
//! of the sector class and the blocks of `xca` those of the
//! flavour classes, so the flavour classes are the nQIST sector class
//! (`SpinResolved`: one per spin, `ParticleNumber`: one) and the blocks
//! are the sectors. A hybridization line that creates flavour `a` and
//! annihilates flavour `b` is the entry `(a, b)` of `Delta` in both.
//! The pseudo-particle level of nQIST (`pp_mu`) is `e0 + eta0` in the
//! atomic limit; the shift `eta` of a self-consistent solution of
//! `xca` enters it with a minus sign.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::PseudoGreen;

use crate::ed;
use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use crate::ppsc::nca::{GfVertex, Hybridization};
use crate::xca::boson::{BosonBath as DlrBosonBath, BosonLine, BosonPoleLine};
use crate::xca::compress::{self, SumOfPoles};
use crate::xca::grid;
use crate::xca::imtime::ImTimeOps;
use crate::xca::sectors::{BlockOp, FockSpace, OpBlock, Ppgf, atomic_ppgf};
use crate::xca::solver::{Normalization, SelfConsistent, Solver};

/// An nQIST impurity model in the form [`crate::xca`] takes.
pub struct Model {
    /// `H_loc`, `dim x dim` row-major, rows and columns indexed by the
    /// Fock states.
    pub h_loc: Vec<Complex>,
    /// The Fock space with the fundamental operators `c_a` of the
    /// flavours `a = 0..2 norb`.
    pub fock: FockSpace,
    /// The nQIST sector of every block of [`Self::fock`].
    pub sector_of_block: Vec<usize>,
    /// The block of [`Self::fock`] of every nQIST sector.
    pub block_of_sector: Vec<usize>,
}

impl Model {
    /// Scatters the local Hamiltonian `ham` at `tstp` and the
    /// annihilation operators of `hs` (`tstp = -1` is the Matsubara
    /// slice). The flavour classes are the nQIST sector class, and the
    /// blocks must be the nQIST sectors.
    pub fn new(hs: &HilbertSpace, ham: &LocalHamiltonian, tstp: i64) -> Result<Model, String> {
        let dim = hs.nh();
        let n = hs.nflavor();
        let h_loc = ed::hamiltonian_at(ham, hs, &[], &[], tstp).raw().to_vec();
        // the annihilation operators come first in `hs.ops`
        let mut c_mats = vec![vec![Complex::ZERO; dim * dim]; n];
        for (mat, op) in c_mats.iter_mut().zip(&hs.ops) {
            for (s, blk) in op.blocks.iter().enumerate() {
                if let Some((t, m)) = blk {
                    for (i, &row) in hs.sectors[*t].states.iter().enumerate() {
                        for (j, &col) in hs.sectors[s].states.iter().enumerate() {
                            mat[row as usize * dim + col as usize] = m.get(i, j);
                        }
                    }
                }
            }
        }
        let conserved = hs.sectors.first().map_or(0, |sec| sec.npart.len());
        let classes: Vec<usize> = match conserved {
            1 => vec![0; n],
            c if c == hs.spin_deg => (0..n).map(|a| a / hs.norb).collect(),
            _ => {
                return Err(format!(
                    "{conserved} conserved sector numbers: no flavour classes"
                ));
            }
        };
        let fock = FockSpace::new(&h_loc, &c_mats, &classes)?;
        let mut sector_of_block = vec![0; fock.n_blocks()];
        let mut block_of_sector = vec![usize::MAX; hs.ns()];
        for (b, states) in fock.blocks.iter().enumerate() {
            let s = hs.sector_of[states[0]];
            let same = states.len() == hs.sectors[s].states.len()
                && states
                    .iter()
                    .zip(&hs.sectors[s].states)
                    .all(|(&a, &b)| a == b as usize);
            if !same {
                return Err(format!("block {b} is not the nQIST sector {s}"));
            }
            if block_of_sector[s] != usize::MAX {
                return Err(format!(
                    "blocks {} and {b} both lie in the nQIST sector {s}",
                    block_of_sector[s]
                ));
            }
            sector_of_block[b] = s;
            block_of_sector[s] = b;
        }
        Ok(Model {
            h_loc,
            fock,
            sector_of_block,
            block_of_sector,
        })
    }
}

/// The block-diagonal function `g` (values on the DLR nodes of `itops`)
/// evaluated at the imaginary times `taus`: per block, one `d x d`
/// matrix (row-major) per time, entries `(m, i, j)`.
pub fn evaluate(itops: &ImTimeOps, fock: &FockSpace, g: &Ppgf, taus: &[f64]) -> Vec<Vec<Complex>> {
    fock.blocks
        .iter()
        .enumerate()
        .map(|(b, states)| {
            let d = states.len();
            let k = d * d;
            let mut coefs = vec![Complex::ZERO; g.r * k];
            itops.vals2coefs_columns_into(&g.blocks[b], k, &mut coefs);
            let mut out = vec![Complex::ZERO; taus.len() * k];
            for (m, &tau) in taus.iter().enumerate() {
                itops.coefs2eval_columns_into(&coefs, k, tau, &mut out[m * k..(m + 1) * k]);
            }
            out
        })
        .collect()
}

/// Largest tolerated violation of `Delta_cc(tau) = -Delta(beta - tau)` in
/// a backward channel, relative to the largest magnitude of `Delta`.
const BACKWARD_TOL: f64 = 1e-8;

/// The hybridization function `Delta` of the channels `pp_ints` on the
/// imaginary-time grid `tau_m = m beta / ntau` (`m = 0..=ntau`): `n x n`
/// matrices (row-major) per time, the entry `(a, b)` for a line that
/// creates flavour `a` and annihilates flavour `b`. A backward channel
/// carries `Delta_cc(tau) = -Delta(beta - tau)` of the same bath: it is
/// checked against the forward channels and fills the entry when no
/// forward channel does. Bosonic channels are rejected.
pub fn hybridization_on_grid<'a>(
    pp_ints: &[Hybridization<'a>],
    n: usize,
    ntau: usize,
) -> Result<Vec<Vec<Complex>>, String> {
    let mut delta = vec![vec![Complex::ZERO; n * n]; ntau + 1];
    let mut seen = vec![false; n * n];
    let mut scale = 0.0f64;
    for hyb in pp_ints.iter().filter(|h| !h.backward) {
        if !hyb.fermion {
            return Err("a bosonic hybridization channel".to_string());
        }
        if hyb.delta.ntau != ntau {
            return Err(format!(
                "a hybridization channel on {} imaginary-time points, the solver has {ntau}",
                hyb.delta.ntau
            ));
        }
        // the operators of `hs.ops`: annihilators `0..n`, creators `n..2n`
        match (hyb.op_cre_fl.checked_sub(n), hyb.op_ann_fl) {
            (Some(cre), ann) if cre < n && ann < n => {
                for (m, d) in delta.iter_mut().enumerate() {
                    d[cre * n + ann] += hyb.delta.mat.block(m)[0];
                    scale = scale.max(d[cre * n + ann].abs());
                }
                seen[cre * n + ann] = true;
            }
            _ => return Err("a forward channel without a creator and an annihilator".to_string()),
        }
    }
    for hyb in pp_ints.iter().filter(|h| h.backward) {
        if !hyb.fermion {
            return Err("a bosonic hybridization channel".to_string());
        }
        if hyb.delta.ntau != ntau {
            return Err(format!(
                "a hybridization channel on {} imaginary-time points, the solver has {ntau}",
                hyb.delta.ntau
            ));
        }
        // the roles are exchanged: the annihilator `op_cre_fl` creates
        // the antiparticle, the creator `op_ann_fl` annihilates it
        match (hyb.op_cre_fl, hyb.op_ann_fl.checked_sub(n)) {
            (cre, Some(ann)) if cre < n && ann < n => {
                let ab = cre * n + ann;
                if seen[ab] {
                    let worst = (0..=ntau)
                        .map(|m| (hyb.delta.mat.block(m)[0] + delta[ntau - m][ab]).abs())
                        .fold(0.0f64, f64::max);
                    if worst > BACKWARD_TOL * scale {
                        return Err(format!(
                            "the backward channel ({cre}, {ann}) violates Delta_cc(tau) = -Delta(beta - tau) by {worst:e}"
                        ));
                    }
                } else {
                    for m in 0..=ntau {
                        delta[m][ab] = -hyb.delta.mat.block(ntau - m)[0];
                    }
                    seen[ab] = true;
                }
            }
            _ => return Err("a backward channel without a creator and an annihilator".to_string()),
        }
    }
    Ok(delta)
}

/// [`hybridization_on_grid`] on the DLR basis of `itops`: the physical
/// poles `rf_k / beta` and the least-squares coefficients. The grid must
/// resolve the basis, `ntau >= beta w_max` (one point per `1 / w_max`;
/// [`Engine::solve`] rejects a grid that does not).
pub fn hybridization_on_basis(
    itops: &ImTimeOps,
    delta: &[Vec<Complex>],
) -> Result<(Vec<f64>, Vec<Vec<Complex>>), String> {
    let ntau = delta.len() - 1;
    let n = delta[0].len().isqrt();
    let taus: Vec<f64> = (0..=ntau)
        .map(|m| itops.beta * m as f64 / ntau as f64)
        .collect();
    let mut coeffs = vec![vec![Complex::ZERO; n * n]; itops.r];
    for ab in 0..n * n {
        if delta.iter().all(|d| d[ab] == Complex::ZERO) {
            continue;
        }
        let vals: Vec<Complex> = delta.iter().map(|d| d[ab]).collect();
        for (c, &g) in coeffs.iter_mut().zip(&itops.fit_coefs(&taus, &vals)?) {
            c[ab] = g;
        }
    }
    Ok((itops.rf.iter().map(|&w| w / itops.beta).collect(), coeffs))
}

/// The largest deviation of the fitted hybridization `sum_l c_l K(tau, w_l)`
/// ([`hybridization_on_basis`]) from `delta` on the nQIST grid, relative
/// to the largest magnitude of `delta`: how well the DLR basis represents
/// the bath. A bath with poles beyond the cutoff `w_max` (or a grid too
/// coarse for them) leaves a residual far above the DLR accuracy.
pub fn hybridization_fit_residual(
    itops: &ImTimeOps,
    delta: &[Vec<Complex>],
    coeffs: &[Vec<Complex>],
) -> f64 {
    let ntau = delta.len() - 1;
    let scale = delta
        .iter()
        .flat_map(|d| d.iter())
        .map(|z| z.abs())
        .fold(0.0f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let mut fitted = vec![Complex::ZERO; delta[0].len()];
    let mut worst = 0.0f64;
    for m in 0..=ntau {
        fitted.fill(Complex::ZERO);
        for (k, &phi) in itops
            .basis(itops.beta * m as f64 / ntau as f64)
            .iter()
            .enumerate()
        {
            for (f, &c) in fitted.iter_mut().zip(&coeffs[k]) {
                *f += phi * c;
            }
        }
        for (&f, &d) in fitted.iter().zip(&delta[m]) {
            worst = worst.max((f - d).abs());
        }
    }
    worst / scale
}

/// The bosonic bath of the solver on the DLR basis of `itops`: every
/// stored propagator of the bath (`d0` and `d0_cc`, both coupling-scaled
/// and counted once by [`crate::solver::ImpuritySolver::set_boson_bath`])
/// is a line, fitted as a single Einstein mode (the only supported bath)
/// on the imaginary-time grid, and the vertex blocks (per nQIST sector)
/// become the block-diagonal vertex of the lines on the Fock space of
/// `model`.
pub fn boson_on_basis(
    itops: &ImTimeOps,
    bath: &crate::ppsc::nca::BosonBath,
    model: &Model,
) -> Result<DlrBosonBath, String> {
    let (ntau, beta) = (bath.d0.ntau, itops.beta);
    if bath.d0_cc.ntau != ntau {
        return Err(format!(
            "the bosonic propagators are on {} and {} imaginary-time points",
            ntau, bath.d0_cc.ntau
        ));
    }
    let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
    let w_max = itops.lambda / beta;
    let mut lines = Vec::new();
    for (name, g) in [("d0", &bath.d0), ("d0_cc", &bath.d0_cc)] {
        let vals: Vec<Complex> = (0..=ntau).map(|m| g.mat.block(m)[0]).collect();
        if vals.iter().all(|z| *z == Complex::ZERO) {
            continue;
        }
        let imag = vals.iter().fold(0.0f64, |m, z| m.max(z.im.abs()));
        if imag > 1e-14 {
            return Err(format!(
                "the bosonic propagator {name} is not real (|imag| up to {imag:e})"
            ));
        }
        let reals: Vec<f64> = vals.iter().map(|z| z.re).collect();
        let (omega, a, b) = BosonLine::fit_einstein(&taus, &reals, w_max)
            .map_err(|e| format!("the bosonic propagator {name}: {e}"))?;
        lines.push(BosonLine::new(itops, &[omega, -omega], &[a, b])?);
    }
    if lines.is_empty() {
        return Err("the bosonic bath has no propagator".to_string());
    }
    Ok(DlrBosonBath::new(
        lines,
        BlockOp {
            blocks: boson_vertex_blocks(model, &bath.blocks),
        },
    ))
}

/// The vertex blocks of the nQIST boson bath on the Fock-space blocks of
/// `model`.
fn boson_vertex_blocks(model: &Model, blocks: &[(usize, DenseMat)]) -> Vec<Option<OpBlock>> {
    let mut out = Vec::with_capacity(model.fock.n_blocks());
    for b in 0..model.fock.n_blocks() {
        let sector = model.sector_of_block[b];
        let blk = blocks
            .iter()
            .find(|(s, _)| *s == sector)
            .map(|(_, m)| OpBlock {
                dst: b,
                rows: m.nrows(),
                cols: m.ncols(),
                data: m.raw().to_vec(),
            });
        out.push(blk);
    }
    out
}

/// The bosonic bath of the solver on the DLR basis of `itops` from
/// explicit multi-pole lines: every [`BosonPoleLine`] becomes one
/// [`BosonLine`] ([`BosonLine::new`]), and the vertex blocks are taken
/// from the nQIST boson bath `blocks` (the blocks of [`boson_on_basis`]'s
/// input).
pub fn boson_lines_on_basis(
    itops: &ImTimeOps,
    lines: &[BosonPoleLine],
    blocks: &[(usize, DenseMat)],
    model: &Model,
) -> Result<DlrBosonBath, String> {
    if lines.is_empty() {
        return Err("the bosonic bath has no line".to_string());
    }
    let mut built = Vec::with_capacity(lines.len());
    for (k, line) in lines.iter().enumerate() {
        let made = BosonLine::new(itops, &line.poles, &line.coefs)
            .map_err(|e| format!("the bosonic line {k}: {e}"))?;
        built.push(made);
    }
    Ok(DlrBosonBath::new(
        built,
        BlockOp {
            blocks: boson_vertex_blocks(model, blocks),
        },
    ))
}

/// An operator on the impurity Hilbert space for one-time correlators: a
/// sum of operator strings (the representation of the terms of
/// [`LocalHamiltonian::Terms`](crate::hamilton::LocalHamiltonian)),
/// compiled to its blocks: per nQIST sector, the sector it maps onto and
/// the matrix (`None` where the operator vanishes).
#[derive(Clone, Debug)]
pub struct Operator {
    /// Per source sector: the destination sector and the matrix.
    pub blocks: Vec<Option<(usize, DenseMat)>>,
}

impl Operator {
    /// The sum of the strings `(coefficient, operators)`, the operators of
    /// a string applied from right to left (`(mode, creation)`, the mode
    /// `spin * norb + orb`); all strings must map every sector onto the
    /// same sector.
    pub fn from_terms(
        hs: &HilbertSpace,
        terms: &[(Complex, Vec<(usize, bool)>)],
    ) -> Result<Operator, String> {
        let mut blocks = Vec::with_capacity(hs.ns());
        for s in 0..hs.ns() {
            let mut sum: Option<(usize, DenseMat)> = None;
            for (coeff, ops) in terms {
                if ops.iter().any(|&(mode, _)| mode >= hs.nflavor()) {
                    return Err(format!("operator string {ops:?}: mode out of range"));
                }
                let mut m = DenseMat::zeros(hs.sectors[s].dim);
                for i in 0..hs.sectors[s].dim {
                    m.set(i, i, Complex::ONE);
                }
                let mut cur = s;
                let mut zero = false;
                for &(mode, cre) in ops.iter().rev() {
                    let Some((next, blk)) =
                        hs.ops[hs.flavor(mode % hs.norb, mode / hs.norb, cre)].block(cur)
                    else {
                        zero = true;
                        break;
                    };
                    m = blk.mat_mul(&m);
                    cur = *next;
                }
                if zero {
                    continue;
                }
                for i in 0..m.nrows() {
                    for j in 0..m.ncols() {
                        m.set(i, j, *coeff * m.get(i, j));
                    }
                }
                match &mut sum {
                    None => sum = Some((cur, m)),
                    Some((dst, acc)) => {
                        if *dst != cur {
                            return Err(format!(
                                "the operator strings map sector {s} onto sectors {dst} and {cur}"
                            ));
                        }
                        for i in 0..acc.nrows() {
                            for j in 0..acc.ncols() {
                                acc.set(i, j, acc.get(i, j) + m.get(i, j));
                            }
                        }
                    }
                }
            }
            if let Some((_, m)) = &sum {
                if (0..m.nrows()).all(|i| (0..m.ncols()).all(|j| m.get(i, j) == Complex::ZERO)) {
                    sum = None;
                }
            }
            blocks.push(sum);
        }
        Ok(Operator { blocks })
    }

    /// The density `n_orb,sigma`.
    pub fn number(hs: &HilbertSpace, orb: usize, spin: usize) -> Result<Operator, String> {
        let mode = spin * hs.norb + orb;
        Operator::from_terms(hs, &[(Complex::ONE, vec![(mode, true), (mode, false)])])
    }

    /// The total density of `orb` (both spins).
    pub fn density_of(hs: &HilbertSpace, orb: usize) -> Result<Operator, String> {
        let mut terms = Vec::new();
        for spin in 0..hs.spin_deg {
            let mode = spin * hs.norb + orb;
            terms.push((Complex::ONE, vec![(mode, true), (mode, false)]));
        }
        Operator::from_terms(hs, &terms)
    }

    /// The total density.
    pub fn density(hs: &HilbertSpace) -> Result<Operator, String> {
        let mut terms = Vec::new();
        for spin in 0..hs.spin_deg {
            for orb in 0..hs.norb {
                let mode = spin * hs.norb + orb;
                terms.push((Complex::ONE, vec![(mode, true), (mode, false)]));
            }
        }
        Operator::from_terms(hs, &terms)
    }

    /// The total `S_z = (N_up - N_dn) / 2`.
    pub fn spin_z(hs: &HilbertSpace) -> Result<Operator, String> {
        if hs.spin_deg != 2 {
            return Err(format!(
                "spin_z needs two spin flavours, the space has {}",
                hs.spin_deg
            ));
        }
        let mut terms = Vec::new();
        for orb in 0..hs.norb {
            terms.push((Complex::new(0.5, 0.0), vec![(orb, true), (orb, false)]));
            let dn = hs.norb + orb;
            terms.push((Complex::new(-0.5, 0.0), vec![(dn, true), (dn, false)]));
        }
        Operator::from_terms(hs, &terms)
    }

    /// `S_+ = sum_orb c^dag_orb,up c_orb,dn` (`down`: `S_-`).
    pub fn spin_flip(hs: &HilbertSpace, down: bool) -> Result<Operator, String> {
        if hs.spin_deg != 2 {
            return Err(format!(
                "spin_flip needs two spin flavours, the space has {}",
                hs.spin_deg
            ));
        }
        let mut terms = Vec::new();
        for orb in 0..hs.norb {
            let (up, dn) = (orb, hs.norb + orb);
            terms.push((
                Complex::ONE,
                if down {
                    vec![(dn, true), (up, false)]
                } else {
                    vec![(up, true), (dn, false)]
                },
            ));
        }
        Operator::from_terms(hs, &terms)
    }

    /// The operator as the block-sparse operator of `xca` on the
    /// Fock space of `model`.
    pub(crate) fn block_op(&self, model: &Model) -> BlockOp {
        let fock = &model.fock;
        // the blocks of `xca` are indexed by block, the sectors of
        // nQIST by sector: block `block_of_sector[s]` is sector `s`
        let mut blocks: Vec<Option<OpBlock>> = vec![None; fock.n_blocks()];
        for (s, blk) in self.blocks.iter().enumerate() {
            if let Some((dst, m)) = blk {
                let src = model.block_of_sector[s];
                let d_src = fock.blocks[src].len();
                let d_dst = fock.blocks[model.block_of_sector[*dst]].len();
                if m.nrows() != d_dst || m.ncols() != d_src {
                    panic!(
                        "operator block on sector {s}: {} x {}, expected {d_dst} x {d_src}",
                        m.nrows(),
                        m.ncols()
                    );
                }
                let mut data = vec![Complex::ZERO; d_dst * d_src];
                for i in 0..d_dst {
                    for j in 0..d_src {
                        data[i * d_src + j] = m.get(i, j);
                    }
                }
                blocks[src] = Some(OpBlock {
                    dst: model.block_of_sector[*dst],
                    rows: d_dst,
                    cols: d_src,
                    data,
                });
            }
        }
        BlockOp { blocks }
    }
}

/// The default set of one-time correlators of a model: `S_z S_z`,
/// `S_+ S_-` and `n n`; a multi-band model adds `n_a n_b` (orbitals
/// `a` and `b`). Every entry is `(name, operator at tau, operator at 0)`.
pub fn default_correlators(hs: &HilbertSpace) -> Result<Vec<(String, Operator, Operator)>, String> {
    let n = Operator::density(hs)?;
    if hs.spin_deg == 2 {
        let sz = Operator::spin_z(hs)?;
        let mut out = vec![
            ("Sz-Sz".to_string(), sz.clone(), sz),
            (
                "S+-S-".to_string(),
                Operator::spin_flip(hs, false)?,
                Operator::spin_flip(hs, true)?,
            ),
            ("n-n".to_string(), n.clone(), n),
        ];
        if hs.norb >= 2 {
            out.push((
                "na-nb".to_string(),
                Operator::density_of(hs, 0)?,
                Operator::density_of(hs, 1)?,
            ));
        }
        return Ok(out);
    }
    let mut out = vec![("n-n".to_string(), n.clone(), n)];
    if hs.norb >= 2 {
        out.push((
            "na-nb".to_string(),
            Operator::density_of(hs, 0)?,
            Operator::density_of(hs, 1)?,
        ));
    }
    Ok(out)
}

/// Steps of adapol's bracket phase (TRIQS/xca's default).
const UPWIND_STEPS: usize = 4;

/// The DLR-XCA engine behind `Solver::Xca`.
pub struct Engine {
    /// The DLR basis.
    pub itops: ImTimeOps,
    /// The model.
    pub model: Model,
    /// The number of imaginary-time points of the nQIST grid.
    pub ntau: usize,
    /// Highest order of the expansion.
    pub order: usize,
    /// Convergence criterion and iteration limit of the self-consistency.
    pub tol: f64,
    pub maxiter: usize,
    /// Normalization scheme of every iteration of the self-consistency.
    pub normalization: Normalization,
    /// Compress the hybridization at orders `>= 2` down to this
    /// tolerance (`None`: keep the full DLR basis).
    pub hyb_tol: Option<f64>,
    /// The atomic reference `e0 + eta0`: the pseudo-particle level
    /// `pp_mu` of nQIST before the self-consistency shift.
    pub e0: f64,
    pub eta0: f64,
    /// The largest decay rate of the atomic propagator, `max_k (E_k - e0 -
    /// eta0)` over the eigenvalues `E_k` of `H_loc`: the DLR cutoff `w_max`
    /// must cover it ([`Self::level_hint`]).
    pub largest_rate: f64,
    /// Whether the warnings of [`Self::cutoff_hints`] were printed already.
    hint_shown: bool,
    /// The hybridization of the last step and its solution: the poles
    /// and the `n x n` coefficient matrices per pole, and the solution.
    pub bath: (Vec<f64>, Vec<Vec<Complex>>),
    /// The bosonic bath of the last step, if any.
    pub boson: Option<DlrBosonBath>,
    pub solution: SelfConsistent,
}

impl Engine {
    /// The engine for the model `(hs, ham)` truncated at `order`, on
    /// the DLR basis of cutoff `w_max` and accuracy `eps`, in the
    /// atomic limit. The nQIST grid must resolve the basis for
    /// [`Self::solve`], `ntau >= beta w_max` (one point per `1 / w_max`).
    pub fn new(
        hs: &HilbertSpace,
        ham: &LocalHamiltonian,
        order: usize,
        beta: f64,
        w_max: f64,
        eps: f64,
        ntau: usize,
    ) -> Result<Engine, String> {
        let itops = ImTimeOps::new(beta, beta * w_max, eps);
        let model = Model::new(hs, ham, -1)?;
        let (g0, atom) = atomic_ppgf(&model.fock, &model.h_loc, &itops);
        let (n, r) = (model.fock.n, itops.r);
        let sigma = Ppgf::zeros(&model.fock, r);
        let largest_rate = atom
            .spectra
            .iter()
            .flat_map(|(e, _)| e.iter())
            .fold(f64::NEG_INFINITY, |m, &x| m.max(x))
            - atom.e0
            - atom.eta0;
        Ok(Engine {
            itops,
            model,
            ntau,
            order,
            tol: 1e-10,
            maxiter: 200,
            normalization: Normalization::Classic,
            hyb_tol: None,
            e0: atom.e0,
            eta0: atom.eta0,
            largest_rate,
            hint_shown: false,
            // no hybridization: one pole without coefficients
            bath: (vec![0.0], vec![vec![Complex::ZERO; n * n]]),
            boson: None,
            solution: SelfConsistent {
                ppgf: g0,
                sigma,
                eta: 0.0,
                z: 1.0,
                diff: 0.0,
                iterations: 0,
                history: Vec::new(),
            },
        })
    }

    /// The hybridization `delta` on the nQIST grid ([`hybridization_on_grid`])
    /// as the evaluator takes it: compressed to [`Self::hyb_tol`] at the
    /// orders `>= 2` when the compression succeeds, on the full DLR basis
    /// otherwise (TRIQS/xca's fallback when adapol fails).
    fn bath(
        &self,
        fitted: (Vec<f64>, Vec<Vec<Complex>>),
    ) -> Result<(Vec<f64>, Vec<Vec<Complex>>), String> {
        let (poles, coeffs) = fitted;
        let Some(tol) = self.hyb_tol.filter(|_| self.order > 1) else {
            return Ok((poles, coeffs));
        };
        let z = compress::sample_points(
            &grid::dlr_if(self.itops.lambda, &self.itops.rf),
            self.itops.beta,
        );
        let full = SumOfPoles::new(poles, coeffs, self.model.fock.n);
        match compress::compress(&full, &z, self.itops.beta, tol, UPWIND_STEPS) {
            Ok(compressed) => Ok((compressed.sop.poles, compressed.sop.residues)),
            Err(e) => {
                let count = full.poles.len();
                eprintln!(
                    "xca: the hybridization was not compressed to {tol:e} ({e}); the full DLR basis of {count} poles is used"
                );
                Ok((full.poles, full.residues))
            }
        }
    }

    /// Solves the pseudo-particle self-consistency for the hybridization
    /// of the channels `pp_ints` and the bosonic bath `boson`, and stores
    /// the solution.
    pub fn solve(
        &mut self,
        pp_ints: &[Hybridization],
        boson: Option<&DlrBosonBath>,
    ) -> Result<&SelfConsistent, String> {
        // the hybridization is fitted to the basis on the grid: the grid must resolve it
        let (ntau, lambda) = (self.ntau, self.itops.lambda);
        if (ntau as f64) < lambda {
            return Err(format!(
                "{ntau} imaginary-time points do not resolve the DLR basis of Lambda = beta w_max = {lambda}: raise ntau to at least {} or lower xca_w_max",
                lambda.ceil() as usize
            ));
        }
        let delta = hybridization_on_grid(pp_ints, self.model.fock.n, self.ntau)?;
        let fitted = hybridization_on_basis(&self.itops, &delta)?;
        if !self.hint_shown {
            self.hint_shown = true;
            for hint in self.cutoff_hints(&delta, &fitted.1) {
                eprintln!("xca: {hint}");
            }
        }
        let bath = self.bath(fitted)?;
        let mut solver = Solver::new(
            &self.itops,
            &self.model.fock,
            &self.model.h_loc,
            &bath.0,
            &bath.1,
            self.order,
        )?;
        solver.tol = self.tol;
        solver.maxiter = self.maxiter;
        solver.normalization = self.normalization;
        if let Some(boson) = boson {
            solver.set_boson_bath(Some(boson.clone()))?;
        }
        let solution = solver.solve()?;
        self.bath = bath;
        self.boson = boson.cloned();
        self.solution = solution;
        Ok(&self.solution)
    }

    /// `None` when the DLR cutoff `w_max` covers the largest level
    /// difference `R` of the model ([`Self::largest_rate`]) with the
    /// margin the order needs: a warning when `R > 1.2 w_max` at order 1,
    /// when `R > 0.95 w_max` from order 2 on. The propagator decays like
    /// `exp(-(E - e0 - eta0) tau)`, which the basis represents to
    /// `eps` up to the cutoff. Measured at order 1 (two orbitals with
    /// `U = 15`, `J = 0.6`, `R = 30`, at `beta = 1` and `5`; one orbital
    /// with `U = 15`, `R = 8.2`): for `R <= w_max` the solution is
    /// accurate to a few `eps`, for `R = 1.1..1.4 w_max` it is biased by
    /// 1e-9 to 1e-7 and needs up to 113 iterations, from `R = 1.45 w_max`
    /// on the self-consistency does not converge to the tolerance
    /// (prb96 of `tests/ppsc_ref` stalls with the default `w_max = 10`
    /// and converges in 5 iterations with 30, `R = 1.001 w_max`). Three
    /// orbitals with `U = 3`, `J = 0.4` (`R = 11.25`, the case of
    /// `tests/ppsc_ref`) at the default `w_max = 10`, `R = 1.125 w_max`,
    /// give the grid-converged native limit at order 1, so that threshold
    /// sits at 1.2. At order 2 the same three orbitals on the Bethe bath
    /// (the OCA case of `tests/ppsc_ref`, tolerance `1e-10`) stall at a
    /// `3e-10` plateau from the third or fourth DMFT iteration on for
    /// `R = 1.0`, `1.07` and `1.125 w_max` (independent of `ntau`, worse
    /// at `eps = 1e-12`) and converge in 9 to 11 iterations for
    /// `R = 0.94 w_max` (`w_max = 12`, `ntau = 64`), `0.87` and `0.75`.
    pub fn level_hint(&self) -> Option<String> {
        let w_max = self.itops.lambda / self.itops.beta;
        let rate = self.largest_rate;
        if self.order >= 2 {
            if rate <= 0.95 * w_max {
                return None;
            }
            return Some(format!(
                "the DLR cutoff w_max = {w_max} leaves no margin for the largest level difference of the model, E - e0 - eta0 = {rate} (more than 0.95 w_max): from order 2 on the self-consistency stalls at a 3e-10 plateau from R = w_max on; raise xca_w_max to at least 1.05 times the level difference (and ntau with it, ntau >= beta w_max)"
            ));
        }
        if rate <= 1.2 * w_max {
            return None;
        }
        Some(format!(
            "the DLR cutoff w_max = {w_max} does not cover the largest level difference of the model, E - e0 - eta0 = {rate} (more than 1.2 w_max): the propagator is not represented to the accuracy {}, the solution is biased (1e-8 to 1e-7 for 1.25 to 1.4 w_max in test scans) and the self-consistency stalls from about 1.45 w_max; raise xca_w_max to at least the level difference (and ntau with it, ntau >= beta w_max)",
            self.itops.eps
        ))
    }

    /// The warnings on the DLR cutoff `w_max` for the hybridization
    /// `delta` of the nQIST grid and its DLR coefficients `fitted`
    /// ([`hybridization_on_basis`]): [`Self::level_hint`], and a warning
    /// when the basis does not represent the bath to the accuracy `eps`
    /// (the fit residual on the grid is far above it). [`Self::solve`]
    /// prints them once per engine.
    pub fn cutoff_hints(&self, delta: &[Vec<Complex>], fitted: &[Vec<Complex>]) -> Vec<String> {
        let mut hints: Vec<String> = self.level_hint().into_iter().collect();
        let residual = hybridization_fit_residual(&self.itops, delta, fitted);
        if residual > 100.0 * self.itops.eps {
            let w_max = self.itops.lambda / self.itops.beta;
            hints.push(format!(
                "the hybridization is not represented by the DLR basis of w_max = {w_max} to the accuracy {}: the largest fit residual on the imaginary-time grid is {residual:e} (relative); the bath has poles beyond the cutoff or the grid is too coarse; raise xca_w_max (and ntau with it, ntau >= beta w_max)",
                self.itops.eps
            ));
        }
        hints
    }

    /// The one-time correlators `<T A_i(tau_m) B_j(0)>` of the current
    /// solution on the nQIST grid (`m = 0..=ntau`), one row per `tau_m`
    /// and one column per pair `(i, j)` of the operators, in the
    /// physical convention: `xca`
    /// returns `-<T A B>` (the convention of the Green's function), the
    /// sign is flipped here.
    pub fn correlator_on_grid(
        &self,
        ops_tau: &[&Operator],
        ops_0: &[&Operator],
    ) -> Result<Vec<Vec<Complex>>, String> {
        let fock = &self.model.fock;
        let (r, k) = (self.itops.r, ops_tau.len() * ops_0.len());
        let mut solver = Solver::new(
            &self.itops,
            fock,
            &self.model.h_loc,
            &self.bath.0,
            &self.bath.1,
            self.order,
        )?;
        if let Some(boson) = &self.boson {
            solver.set_boson_bath(Some(boson.clone()))?;
        }
        let ops_tau: Vec<BlockOp> = ops_tau.iter().map(|o| o.block_op(&self.model)).collect();
        let ops_0: Vec<BlockOp> = ops_0.iter().map(|o| o.block_op(&self.model)).collect();
        let (refs_tau, refs_0): (Vec<&BlockOp>, Vec<&BlockOp>) =
            (ops_tau.iter().collect(), ops_0.iter().collect());
        let raw = solver.one_time_correlator(&self.solution, &refs_tau, &refs_0)?;
        let mut coefs = vec![Complex::ZERO; r * k];
        self.itops.vals2coefs_columns_into(&raw, k, &mut coefs);
        let mut out = vec![vec![Complex::ZERO; k]; self.ntau + 1];
        for (m, row) in out.iter_mut().enumerate() {
            let tau = self.itops.beta * m as f64 / self.ntau as f64;
            self.itops.coefs2eval_columns_into(&coefs, k, tau, row);
            for z in row.iter_mut() {
                *z = -*z;
            }
        }
        Ok(out)
    }

    /// nQIST's pseudo-particle level of the current solution: `e0 + eta0 -
    /// eta`; the shift `eta` of `xca` (TRIQS/xca) enters the level
    /// with a minus sign, `eta0` with a plus sign.
    pub fn pp_mu(&self) -> f64 {
        self.e0 + self.eta0 - self.solution.eta
    }

    /// `-Tr G(beta)` summed over the blocks of the current solution: the
    /// trace of nQIST's density matrix (1 at self-consistency).
    pub fn dens(&self) -> f64 {
        let fock = &self.model.fock;
        let at_beta = evaluate(&self.itops, fock, &self.solution.ppgf, &[self.itops.beta]);
        fock.blocks
            .iter()
            .enumerate()
            .map(|(b, states)| {
                let d = states.len();
                (0..d).map(|i| -at_beta[b][i * d + i].re).sum::<f64>()
            })
            .sum()
    }

    /// Writes the propagator and the self-energy of the current solution,
    /// evaluated on the nQIST grid, into `pp_g` and `pp_sigma` (one
    /// [`PseudoGreen`] per nQIST sector).
    pub fn write_back(&self, pp_g: &mut [PseudoGreen], pp_sigma: &mut [PseudoGreen]) {
        let fock = &self.model.fock;
        let taus: Vec<f64> = (0..=self.ntau)
            .map(|m| self.itops.beta * m as f64 / self.ntau as f64)
            .collect();
        let g = evaluate(&self.itops, fock, &self.solution.ppgf, &taus);
        let s = evaluate(&self.itops, fock, &self.solution.sigma, &taus);
        for b in 0..fock.n_blocks() {
            let sec = self.model.sector_of_block[b];
            let d = fock.blocks[b].len();
            for m in 0..=self.ntau {
                pp_g[sec]
                    .mat
                    .block_mut(m)
                    .copy_from_slice(&g[b][m * d * d..(m + 1) * d * d]);
                pp_sigma[sec]
                    .mat
                    .block_mut(m)
                    .copy_from_slice(&s[b][m * d * d..(m + 1) * d * d]);
            }
        }
    }

    /// The single-particle Green's function of the current solution on
    /// the nQIST grid: one row per vertex,
    /// `G[m] = -<T c_mu(tau_m) c^dag_kappa(0)>`.
    pub fn green_on_grid(&self, verts: &[GfVertex]) -> Result<Vec<Vec<Complex>>, String> {
        let fock = &self.model.fock;
        let (n, r, k) = (fock.n, self.itops.r, verts.len());
        let mut solver = Solver::new(
            &self.itops,
            fock,
            &self.model.h_loc,
            &self.bath.0,
            &self.bath.1,
            self.order,
        )?;
        if let Some(boson) = &self.boson {
            solver.set_boson_bath(Some(boson.clone()))?;
        }
        let raw = solver.green_function(&self.solution)?;
        let mut vals = vec![Complex::ZERO; r * k];
        for t in 0..r {
            for (v, vert) in verts.iter().enumerate() {
                let kap = vert
                    .op_cre_fl
                    .checked_sub(n)
                    .ok_or("xca: a Green's function vertex without a creator")?;
                vals[t * k + v] = raw[(t * n + vert.op_ann_fl) * n + kap];
            }
        }
        let mut coefs = vec![Complex::ZERO; r * k];
        self.itops.vals2coefs_columns_into(&vals, k, &mut coefs);
        let mut out = vec![vec![Complex::ZERO; self.ntau + 1]; k];
        let mut row = vec![Complex::ZERO; k];
        for m in 0..=self.ntau {
            let tau = self.itops.beta * m as f64 / self.ntau as f64;
            self.itops.coefs2eval_columns_into(&coefs, k, tau, &mut row);
            for (o, &x) in out.iter_mut().zip(&row) {
                o[m] = x;
            }
        }
        Ok(out)
    }

    /// The single-particle Green's function of the current solution in
    /// pole form, `G(i nu) = sum_k c_k / (i nu - om_k)`: the residues
    /// are the DLR coefficients of `G(tau) = sum_k c_k K(tau, om_k)` on
    /// the nodes, one `n x n` matrix per pole (rows annihilated,
    /// columns created flavours), the poles the DLR frequencies.
    /// [`SumOfPoles::value`] is the analytic continuation of `G`;
    /// [`SumOfPoles::imtime`] reproduces `G(tau)`.
    ///
    /// The poles are the DLR frequencies, not physical ones. The form is
    /// accurate in imaginary time and on the Matsubara axis
    /// ([`Self::green_on_grid`], [`SumOfPoles::value`] at `i nu`); it
    /// does not continue to the real axis as a spectral function: its
    /// residues have both signs, and `-Im G(omega + i eta)` of it carried
    /// negative weight and missed the exact spectrum by order one on the
    /// single-band dimer at `beta = 5` for `eta = 0.1` (measured
    /// 2026-12-13; faithful only for `eta >= 0.75`).
    pub fn green_poles(&self) -> Result<SumOfPoles, String> {
        let fock = &self.model.fock;
        let (n, r) = (fock.n, self.itops.r);
        let mut solver = Solver::new(
            &self.itops,
            fock,
            &self.model.h_loc,
            &self.bath.0,
            &self.bath.1,
            self.order,
        )?;
        if let Some(boson) = &self.boson {
            solver.set_boson_bath(Some(boson.clone()))?;
        }
        let raw = solver.green_function(&self.solution)?;
        let k = n * n;
        let mut coefs = vec![Complex::ZERO; r * k];
        self.itops.vals2coefs_columns_into(&raw, k, &mut coefs);
        let poles: Vec<f64> = self.itops.rf.iter().map(|&w| w / self.itops.beta).collect();
        let residues: Vec<Vec<Complex>> = coefs.chunks(k).map(|c| c.to_vec()).collect();
        Ok(SumOfPoles::new(poles, residues, n))
    }

    /// The hybridization the current solution was computed with, in
    /// pole form: the bath of the last [`Self::solve`], on the DLR basis
    /// or compressed, one `n x n` matrix per pole.
    pub fn hybridization_poles(&self) -> SumOfPoles {
        SumOfPoles::new(self.bath.0.clone(), self.bath.1.clone(), self.model.fock.n)
    }

    /// The one-particle block of the local Hamiltonian,
    /// `h_ab = <1_a|H_loc|1_b>` (`n x n`, row-major): the one-body levels
    /// of the model in the representation the engine was built with (the
    /// two-body terms vanish on the one-particle states; the Hartree
    /// shifts of the nQIST models are part of the levels).
    pub fn one_body_levels(&self) -> Vec<Complex> {
        let (fock, h) = (&self.model.fock, &self.model.h_loc);
        let n = fock.n;
        let mut out = vec![Complex::ZERO; n * n];
        for a in 0..n {
            for b in 0..n {
                out[a * n + b] = h[(1 << a) * fock.dim + (1 << b)];
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "../../tests/units/xca/bridge_tests.rs"]
mod tests;
