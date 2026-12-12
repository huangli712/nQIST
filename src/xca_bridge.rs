// Project : nQIST
// File    : src/xca_bridge.rs
// Purpose : the bridge between the nQIST impurity model and xca_dlr

//! The bridge between the nQIST impurity model and [`crate::xca_dlr`]:
//! the local Hamiltonian and the fundamental operators of a
//! [`HilbertSpace`](crate::hilbert::HilbertSpace) scattered into the
//! Fock-basis matrices `xca_dlr` takes, the correspondence of its
//! blocks with the nQIST sectors, the hybridization channels in the
//! form `xca_dlr` takes, the evaluation of `xca_dlr` functions on the
//! nQIST imaginary-time grid, and the engine behind
//! [`Solver::Xca`](crate::solver::Solver::Xca) that ties them together.
//!
//! Conventions on both sides: a Fock state is the occupation bit mask
//! `bit = spin * norb + orb`, so the Fock index of `xca_dlr` is the
//! nQIST bit mask and its flavour `a` is the mode of bit `a`. The
//! sectors of nQIST are the joint eigenspaces of the particle numbers
//! of the sector class and the blocks of `xca_dlr` those of the
//! flavour classes, so the flavour classes are the nQIST sector class
//! (`SpinResolved`: one per spin, `ParticleNumber`: one) and the blocks
//! are the sectors. A hybridization line that creates flavour `a` and
//! annihilates flavour `b` is the entry `(a, b)` of `Delta` in both.
//! The pseudo-particle level of nQIST (`pp_mu`) is `e0 + eta0` in the
//! atomic limit; the shift `eta` of a self-consistent solution of
//! `xca_dlr` enters it with a minus sign.

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::types::PseudoGreen;

use crate::ed;
use crate::hamilton::LocalHamiltonian;
use crate::hilbert::HilbertSpace;
use crate::nca::{GfVertex, Hybridization};
use crate::xca_dlr::boson::{BosonBath as DlrBosonBath, BosonLine};
use crate::xca_dlr::compress::{self, SumOfPoles};
use crate::xca_dlr::grid;
use crate::xca_dlr::imtime::ImTimeOps;
use crate::xca_dlr::sectors::{BlockOp, FockSpace, OpBlock, Ppgf, atomic_ppgf};
use crate::xca_dlr::solver::{Normalization, SelfConsistent, Solver};

/// An nQIST impurity model in the form [`crate::xca_dlr`] takes.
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
        let n = 2 * hs.norb;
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
            2 => (0..n).map(|a| a / hs.norb).collect(),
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
    bath: &crate::nca::BosonBath,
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
    let mut blocks = Vec::with_capacity(model.fock.n_blocks());
    for b in 0..model.fock.n_blocks() {
        let sector = model.sector_of_block[b];
        let blk = bath
            .blocks
            .iter()
            .find(|(s, _)| *s == sector)
            .map(|(_, m)| OpBlock {
                dst: b,
                rows: m.nrows(),
                cols: m.ncols(),
                data: m.raw().to_vec(),
            });
        blocks.push(blk);
    }
    Ok(DlrBosonBath::new(lines, BlockOp { blocks }))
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
                if ops.iter().any(|&(mode, _)| mode >= 2 * hs.norb) {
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
        for spin in 0..2 {
            let mode = spin * hs.norb + orb;
            terms.push((Complex::ONE, vec![(mode, true), (mode, false)]));
        }
        Operator::from_terms(hs, &terms)
    }

    /// The total density.
    pub fn density(hs: &HilbertSpace) -> Result<Operator, String> {
        let mut terms = Vec::new();
        for spin in 0..2 {
            for orb in 0..hs.norb {
                let mode = spin * hs.norb + orb;
                terms.push((Complex::ONE, vec![(mode, true), (mode, false)]));
            }
        }
        Operator::from_terms(hs, &terms)
    }

    /// The total `S_z = (N_up - N_dn) / 2`.
    pub fn spin_z(hs: &HilbertSpace) -> Result<Operator, String> {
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

    /// The operator as the block-sparse operator of `xca_dlr` on the
    /// Fock space of `model`.
    pub(crate) fn block_op(&self, model: &Model) -> BlockOp {
        let fock = &model.fock;
        // the blocks of `xca_dlr` are indexed by block, the sectors of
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
    let (sz, n) = (Operator::spin_z(hs)?, Operator::density(hs)?);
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
    /// physical convention: `xca_dlr`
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
    /// eta`; the shift `eta` of `xca_dlr` (TRIQS/xca) enters the level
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dmft::{get_gf_verts, get_pp_ints};
    use crate::hilbert::{SectorClass, build};
    use crate::solver::{ImpuritySolver, Solver as Family, XcaSettings};
    use crate::xca_dlr::grid::kernel;
    use crate::xca_dlr::hyb::Hybridization as PoleForm;
    use crate::xca_dlr::sectors::atomic_ppgf;
    use crate::xca_dlr::solver::Solver as DlrSolver;
    use crate::xca_dlr::testdata;
    use kadanoffbaym::types::{Contour, ContourGreen, MATSUBARA, Sign};
    use std::path::PathBuf;

    const W_MAX: f64 = 40.0;

    fn fixed_models() -> Vec<(&'static str, LocalHamiltonian)> {
        // one value per time index `tstp + 1`, `tstp = -1..=4`
        let s = |z: f64| vec![z; 6];
        vec![
            (
                "SingleBand",
                LocalHamiltonian::SingleBand {
                    mu: 0.1,
                    u: s(3.0),
                    eps_up: s(0.25),
                    eps_do: s(-0.15),
                },
            ),
            (
                "TwoBand",
                LocalHamiltonian::TwoBand {
                    mu: 0.2,
                    u: s(2.0),
                    j: s(0.4),
                    delta: s(0.8),
                    bz: s(0.3),
                },
            ),
            (
                "TwoBandKanamori",
                LocalHamiltonian::TwoBandKanamori {
                    mu: 0.2,
                    u: s(2.0),
                    j: s(0.4),
                    delta: s(0.8),
                    bz: s(0.3),
                },
            ),
            (
                "ThreeBand",
                LocalHamiltonian::ThreeBand {
                    mu: 0.0,
                    u: s(4.0),
                    j: s(0.6),
                    delta: s(1.0),
                    bz: s(-0.2),
                },
            ),
            (
                "ThreeBandKanamori",
                LocalHamiltonian::ThreeBandKanamori {
                    mu: 0.0,
                    u: s(4.0),
                    j: s(0.6),
                    delta: s(1.0),
                    bz: s(-0.2),
                },
            ),
        ]
    }

    fn cases() -> Vec<(String, HilbertSpace, LocalHamiltonian)> {
        let mut out = Vec::new();
        for (name, ham) in fixed_models() {
            let norb = match name {
                "SingleBand" => 1,
                "TwoBand" | "TwoBandKanamori" => 2,
                _ => 3,
            };
            for class in [SectorClass::SpinResolved, SectorClass::ParticleNumber] {
                out.push((format!("{name} {class:?}"), build(norb, class), ham.clone()));
            }
        }
        out
    }

    #[test]
    fn blocks_are_the_nqist_sectors() {
        for (name, hs, ham) in cases() {
            let model = Model::new(&hs, &ham, MATSUBARA).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(model.fock.n, 2 * hs.norb, "{name}");
            assert_eq!(model.fock.dim, hs.nh(), "{name}");
            assert_eq!(model.fock.n_blocks(), hs.ns(), "{name}");
            let mut seen = vec![false; hs.ns()];
            for (b, states) in model.fock.blocks.iter().enumerate() {
                let s = model.sector_of_block[b];
                assert!(!seen[s], "{name}: sector {s} twice");
                seen[s] = true;
                assert_eq!(model.block_of_sector[s], b, "{name}");
                assert_eq!(
                    states,
                    &hs.sectors[s]
                        .states
                        .iter()
                        .map(|&x| x as usize)
                        .collect::<Vec<_>>(),
                    "{name}: block {b} vs sector {s}"
                );
            }
            assert!(seen.into_iter().all(|x| x), "{name}: a sector has no block");
            // H_loc keeps the sectors: it is block diagonal in the nQIST sectors
            for (i, &si) in hs.sector_of.iter().enumerate() {
                for (j, &sj) in hs.sector_of.iter().enumerate() {
                    if si != sj {
                        assert_eq!(model.h_loc[i * hs.nh() + j], Complex::ZERO, "{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn scattered_operators_are_jordan_wigner() {
        for (name, hs, ham) in cases() {
            let dim = hs.nh();
            let model = Model::new(&hs, &ham, MATSUBARA).unwrap_or_else(|e| panic!("{name}: {e}"));
            for a in 0..2 * hs.norb {
                let c = model.fock.c[a].assembled(&model.fock);
                let mut want = vec![Complex::ZERO; dim * dim];
                for col in 0..dim {
                    if (col >> a) & 1 == 1 {
                        let sign = if (col & ((1 << a) - 1)).count_ones() % 2 == 1 {
                            -1.0
                        } else {
                            1.0
                        };
                        want[(col ^ (1 << a)) * dim + col] = Complex::new(sign, 0.0);
                    }
                }
                assert_eq!(c, want, "{name}: flavour {a}");
                let cdag = model.fock.cdag[a].assembled(&model.fock);
                let mut want_dag = vec![Complex::ZERO; dim * dim];
                for i in 0..dim {
                    for j in 0..dim {
                        want_dag[i * dim + j] = want[j * dim + i].conj();
                    }
                }
                assert_eq!(cdag, want_dag, "{name}: flavour {a} creation");
            }
        }
    }

    #[test]
    fn atomic_limit_matches_solve_atomic() {
        let (ntau, beta) = (128, 5.0);
        let mut worst_mu = 0.0f64;
        let mut worst_closed = 0.0f64;
        let mut worst_dlr = 0.0f64;
        for (name, hs, ham) in cases() {
            let mut solver = ImpuritySolver::new(4, ntau, beta, 0.1, 1, 1, hs.clone(), ham.clone());
            solver.solve_atomic();
            let model = Model::new(&hs, &ham, MATSUBARA).unwrap();
            let itops = ImTimeOps::new(beta, beta * W_MAX, 1e-10);
            let (g0, atom) = atomic_ppgf(&model.fock, &model.h_loc, &itops);
            let dmu = (atom.e0 + atom.eta0 - solver.pp_mu).abs();
            worst_mu = worst_mu.max(dmu);
            let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
            let on_grid = evaluate(&itops, &model.fock, &g0, &taus);
            for b in 0..model.fock.n_blocks() {
                let s = model.sector_of_block[b];
                let d = hs.sectors[s].dim;
                let (e, u) = &atom.spectra[b];
                for m in 0..=ntau {
                    let tau = taus[m];
                    // the closed form of the atomic propagator, as nQIST fills it
                    let mut closed = vec![Complex::ZERO; d * d];
                    for i in 0..d {
                        for j in 0..d {
                            let mut acc = Complex::ZERO;
                            for k in 0..d {
                                let w = -(-(e[k] - atom.e0 - atom.eta0) * tau).exp();
                                acc += u[i * d + k] * u[j * d + k].conj() * w;
                            }
                            closed[i * d + j] = acc;
                        }
                    }
                    let native = solver.pp_g[s].mat.block(m);
                    let ours = &on_grid[b][m * d * d..(m + 1) * d * d];
                    for q in 0..d * d {
                        worst_closed = worst_closed.max((native[q] - closed[q]).abs());
                        worst_dlr = worst_dlr.max((native[q] - ours[q]).abs());
                    }
                }
            }
            let _ = name;
        }
        eprintln!(
            "atomic limit: |e0 + eta0 - pp_mu| = {worst_mu:e}, max |closed form - nQIST| = {worst_closed:e}, max |DLR interpolation - nQIST| = {worst_dlr:e}"
        );
        assert!(worst_mu <= 1e-12, "{worst_mu:e}");
        assert!(worst_closed <= 1e-13, "{worst_closed:e}");
        assert!(worst_dlr <= 5e-9, "{worst_dlr:e}");
    }

    /// `Delta(tau)` of the half-filled Bethe lattice of half-width 2,
    /// `rho(omega) = sqrt(4 - omega^2) / (2 pi)`: Simpson's rule on

    /// A bath of two levels, `Delta(tau) = 0.16 K(tau, 1.3) + 0.09 K(tau, -0.7)`.
    fn discrete_bath(beta: f64, tau: f64) -> f64 {
        0.16 * kernel(tau / beta, 1.3 * beta) + 0.09 * kernel(tau / beta, -0.7 * beta)
    }

    fn taus_of_grid(beta: f64, ntau: usize) -> Vec<f64> {
        (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect()
    }

    /// `tau_m`.
    fn green(contour: &Contour, values: &[f64]) -> ContourGreen {
        let mut g = ContourGreen::new(contour, Sign::Fermi, Complex::ZERO);
        for (m, &v) in values.iter().enumerate() {
            g.mat.block_mut(m)[0] = Complex::new(v, 0.0);
        }
        g
    }

    #[test]
    fn grid_hybridization_of_channels() {
        let (beta, ntau, n) = (5.0, 128, 2);
        let contour = Contour::new(4, ntau as i64, 1, 1, 0.4, beta);
        let bath = |t: f64| discrete_bath(beta, t);
        let fwd: Vec<f64> = taus_of_grid(beta, ntau).iter().map(|&t| bath(t)).collect();
        let bwd: Vec<f64> = (0..=ntau)
            .map(|m| -bath(beta * (ntau - m) as f64 / ntau as f64))
            .collect();
        let (fwd_g, bwd_g) = (green(&contour, &fwd), green(&contour, &bwd));
        // the operators of flavour 0: annihilator 0, creator n
        fn f_ch(g: &ContourGreen, n: usize) -> Hybridization<'_> {
            Hybridization {
                delta: g,
                op_cre_fl: n,
                op_ann_fl: 0,
                fermion: true,
                backward: false,
            }
        }
        fn b_ch(g: &ContourGreen, n: usize) -> Hybridization<'_> {
            Hybridization {
                delta: g,
                op_cre_fl: 0,
                op_ann_fl: n,
                fermion: true,
                backward: true,
            }
        }
        // a forward channel with a given operator index in the creation position
        fn f_ch_with(g: &ContourGreen, cre: usize) -> Hybridization<'_> {
            Hybridization {
                delta: g,
                op_cre_fl: cre,
                op_ann_fl: 0,
                fermion: true,
                backward: false,
            }
        }
        let good = [f_ch(&fwd_g, n), b_ch(&bwd_g, n)];
        let delta = hybridization_on_grid(&good, n, ntau).unwrap();
        for m in 0..=ntau {
            assert_eq!(delta[m][0], Complex::new(fwd[m], 0.0), "tau index {m}");
            assert_eq!(
                (&delta[m][1], &delta[m][2], &delta[m][3]),
                (&Complex::ZERO, &Complex::ZERO, &Complex::ZERO)
            );
        }
        // a backward channel alone: Delta is its mirror
        let only_bwd = [b_ch(&bwd_g, n)];
        assert_eq!(hybridization_on_grid(&only_bwd, n, ntau).unwrap(), delta);
        // a backward channel that is not the mirror of the forward one
        let bad: Vec<f64> = bwd.iter().map(|v| v + 1e-6).collect();
        let bad_g = green(&contour, &bad);
        let wrong = [f_ch(&fwd_g, n), b_ch(&bad_g, n)];
        let err = hybridization_on_grid(&wrong, n, ntau).unwrap_err();
        assert!(err.contains("violates Delta_cc"), "{err}");
        // a bosonic channel
        let boson_g = ContourGreen::new(&contour, Sign::Bose, Complex::ZERO);
        let mixed = [Hybridization {
            delta: &boson_g,
            op_cre_fl: n,
            op_ann_fl: 0,
            fermion: false,
            backward: false,
        }];
        assert!(hybridization_on_grid(&mixed, n, ntau).is_err());
        // a forward channel whose creation position holds an annihilator
        let malformed = [f_ch_with(&fwd_g, 0)];
        assert!(hybridization_on_grid(&malformed, n, ntau).is_err());
    }

    #[test]
    fn basis_hybridization_reproduces_the_bath() {
        let (beta, ntau) = (16.0, 250);
        let itops = ImTimeOps::new(beta, beta * 10.0, 1e-10);
        let delta: Vec<Vec<Complex>> = taus_of_grid(beta, ntau)
            .iter()
            .map(|&t| vec![Complex::new(discrete_bath(beta, t), 0.0)])
            .collect();
        let (poles, coeffs) = hybridization_on_basis(&itops, &delta).unwrap();
        assert_eq!(poles.len(), itops.r);
        let hyb = PoleForm::new(&itops, &poles, &coeffs).unwrap();
        let mut worst_nodes = 0.0f64;
        for (t, &tau) in itops.tau.iter().enumerate() {
            worst_nodes = worst_nodes.max((hyb.values[t] - discrete_bath(beta, tau)).abs());
        }
        let (worst, _) = {
            let g: Vec<Complex> = coeffs.iter().map(|c| c[0]).collect();
            let mut worst = 0.0f64;
            for i in 0..=2000 {
                let t = beta * i as f64 / 2000.0;
                let fit = itops
                    .basis(t)
                    .iter()
                    .zip(&g)
                    .fold(Complex::ZERO, |s, (&k, &c)| s + k * c);
                worst = worst.max((fit.re - discrete_bath(beta, t)).abs());
            }
            (worst, 0.0)
        };
        eprintln!(
            "basis: r = {}, nodes {worst_nodes:e}, fine grid {worst:e}",
            itops.r
        );
        assert!(worst_nodes <= 1e-9, "{worst_nodes:e}");
        assert!(worst <= 1e-9, "{worst:e}");
    }

    /// repulsive `U`: `(hs, ham, forward bath, backward bath)`.
    fn dimer(
        nt: usize,
        ntau: usize,
        beta: f64,
        h: f64,
    ) -> (HilbertSpace, LocalHamiltonian, ContourGreen, ContourGreen) {
        let (u, eps_d, eps_b, v) = (1.0, -1.0, 0.5, 0.4);
        let hs = build(1, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: vec![u; nt + 2],
            eps_up: vec![eps_d; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let fwd: Vec<f64> = (0..=ntau)
            .map(|m| {
                let t = beta * m as f64 / ntau as f64;
                v * v * kernel(t / beta, eps_b * beta)
            })
            .collect();
        let bwd: Vec<f64> = (0..=ntau)
            .map(|m| {
                let t = beta * (ntau - m) as f64 / ntau as f64;
                -v * v * kernel(t / beta, eps_b * beta)
            })
            .collect();
        (hs, ham, green(&contour, &fwd), green(&contour, &bwd))
    }

    /// The native solver iterated to self-consistency with
    /// [`iterate_native`]: `(G, pp_mu, density matrix, number of
    /// iterations)`.
    fn native(
        order: usize,
        ntau: usize,
        beta: f64,
        h: f64,
        kt: usize,
        hs: &HilbertSpace,
        ham: &LocalHamiltonian,
        delta: &ContourGreen,
        delta_cc: &ContourGreen,
    ) -> (Vec<Complex>, f64, Vec<Vec<Complex>>, usize) {
        let nt = delta.nt;
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Family::Ppsc,
            order,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let pp_ints = get_pp_ints(delta, delta_cc, &solver);
        let verts = get_gf_verts(&solver);
        let (mut g, iterations) = iterate_native(&mut solver, &pp_ints, &verts);
        let rho: Vec<Vec<Complex>> = solver.rho[0].iter().map(|r| r.raw().to_vec()).collect();
        (g.remove(0), solver.pp_mu, rho, iterations)
    }

    /// Iterate `solver` (in its atomic state) with `pp_step` on the
    /// Matsubara step until the Green's functions per vertex stop
    /// changing: `(G, number of iterations)`.
    fn iterate_native(
        solver: &mut ImpuritySolver,
        pp_ints: &[Hybridization],
        verts: &[GfVertex],
    ) -> (Vec<Vec<Complex>>, usize) {
        let mut last: Vec<Vec<Complex>> = Vec::new();
        let mut iterations = 0;
        for it in 0..200 {
            solver.pp_step(MATSUBARA, pp_ints);
            let g = solver.get_spgf_mat(verts, pp_ints);
            iterations = it + 1;
            let diff = last
                .iter()
                .zip(&g)
                .map(|(a, b)| worst(a, b))
                .fold(0.0f64, f64::max);
            last = g;
            if iterations > 1 && diff < 1e-12 {
                break;
            }
        }
        (last, iterations)
    }

    fn worst(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0f64, f64::max)
    }

    /// The low-temperature case hubbard/beta50 of TRIQS/xca through
    /// [`ImpuritySolver`]: the Hubbard atom `U = 4` at half filling, two bath
    /// levels `+-1` with `V = 1`, `beta = 50` (`beta eta = 35`). Returns the
    /// solver in its atomic state, the bath `Delta` and `Delta_cc` on its
    /// grid, and `eta` of the 'classic' solution of order 1 in TRIQS/xca.
    fn low_temperature_hubbard() -> (ImpuritySolver, ContourGreen, ContourGreen, f64) {
        let (nt, ntau, beta, h, kt) = (4usize, 512usize, 50.0, 0.02, 5usize);
        let hs = build(1, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: vec![4.0; nt + 2],
            eps_up: vec![0.0; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let bath = |t: f64| kernel(t / beta, beta) + kernel(t / beta, -beta);
        let fwd: Vec<f64> = (0..=ntau)
            .map(|m| bath(beta * m as f64 / ntau as f64))
            .collect();
        let bwd: Vec<f64> = (0..=ntau)
            .map(|m| -bath(beta * (ntau - m) as f64 / ntau as f64))
            .collect();
        let (delta, delta_cc) = (green(&contour, &fwd), green(&contour, &bwd));
        let mut solver =
            ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Family::Xca, 1, hs, ham);
        solver.solve_atomic();
        let dir: PathBuf = testdata::dir("hubbard", "beta50");
        let eta_ref = testdata::read_real(&dir.join("sc/m1"), "eta.txt")[0][0];
        (solver, delta, delta_cc, eta_ref)
    }

    /// The normalization schemes of [`XcaSettings`] at low temperature: the
    /// adiabatic continuations with a final root finding ('ode+root',
    /// 'odeG+root') reach the 'classic' solution of TRIQS/xca to the accuracy
    /// of the root, the ones without it to the relative error of the
    /// continuation, and 'classic' itself converges (the same bounds as
    /// `xca_dlr::solver`'s own gate). `pp_mu = e0 + eta0 - eta`. The schemes
    /// are told apart by their iteration counts: the continuations need 17
    /// against 13 for 'classic' in TRIQS/xca, so a scheme that silently ran
    /// the 'classic' iteration is caught.
    #[test]
    fn normalization_schemes_at_low_temperature_through_the_solver() {
        let (mut solver, delta, delta_cc, eta_ref) = low_temperature_hubbard();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        let verts = get_gf_verts(&solver);
        let pp_mu_ref = {
            let engine = solver.xca.as_ref().expect("Solver::Xca");
            engine.e0 + engine.eta0 - eta_ref
        };
        let mut classic: Vec<Complex> = Vec::new();
        let (mut scale, mut classic_iterations) = (0.0f64, 0usize);
        for (label, scheme, root_finding) in [
            ("classic", Normalization::Classic, true),
            ("ode+root", Normalization::OdeRoot, true),
            ("odeG+root", Normalization::OdeGRoot, true),
            ("ode+classic", Normalization::OdeClassic, false),
            ("odeG+classic", Normalization::OdeGClassic, false),
        ] {
            solver.set_xca_settings(XcaSettings {
                normalization: scheme,
                ..XcaSettings::DEFAULT
            });
            let line = solver
                .pp_step(MATSUBARA, &pp_ints)
                .expect("the Matsubara step");
            let g = solver.get_spgf_mat(&verts, &pp_ints).remove(0);
            let iterations = solver
                .xca
                .as_ref()
                .expect("Solver::Xca")
                .solution
                .iterations;
            let d_ref = (solver.pp_mu - pp_mu_ref).abs();
            if classic.is_empty() {
                classic = g.clone();
                classic_iterations = iterations;
                scale = classic.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
            }
            let dev = worst(&classic, &g);
            eprintln!(
                "{label:12}: {iterations} iterations; {line}; |pp_mu - pp_mu_classic(TRIQS)| = {d_ref:.3e}, max |G - G_classic| = {dev:.3e} (scale {scale:.3e})"
            );
            if scheme != Normalization::Classic {
                assert!(
                    iterations >= classic_iterations + 2,
                    "{label}: {iterations} iterations against {classic_iterations} for 'classic': the continuation did not run"
                );
            }
            if root_finding {
                assert!(d_ref <= 1e-9, "{label}: pp_mu against TRIQS/xca {d_ref:e}");
                assert!(
                    dev <= 1e-8 * scale,
                    "{label}: G against the classic solution {dev:e}"
                );
            } else {
                // without the final root finding eta carries the relative
                // error of the continuation
                assert!(d_ref <= 1e-3, "{label}: pp_mu against TRIQS/xca {d_ref:e}");
                assert!(
                    dev <= 1e-4 * scale,
                    "{label}: G against the classic solution {dev:e}"
                );
            }
        }
    }

    /// 'root' started at `eta = 0` does not converge at low temperature (the
    /// root lies at `beta eta = 35`, where the trace of the solution of the
    /// Dyson equation is ill-conditioned): Halley's method fails in the
    /// first iteration and the Matsubara step reports the failure instead
    /// of returning a wrong solution. With the default iteration limit
    /// 'classic' converges in 13 iterations here, so the panic is specific
    /// to the root finding.
    #[test]
    #[should_panic(expected = "Halley's method for eta did not converge")]
    fn root_from_scratch_fails_at_low_temperature() {
        let (mut solver, delta, delta_cc, _eta_ref) = low_temperature_hubbard();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver.set_xca_settings(XcaSettings {
            normalization: Normalization::Root,
            ..XcaSettings::DEFAULT
        });
        let _ = solver.pp_step(MATSUBARA, &pp_ints);
    }

    /// The self-check of the DLR cutoff against the model (prb96 of
    /// `tests/ppsc_ref`: two orbitals with `U = 15`, `J = 0.6` at
    /// `beta = 1`, largest level difference 30.03; `Solver::Xca` stalls
    /// with the default `w_max = 10` and converges in 5 iterations with
    /// 30) and of `tests/ppsc_ref`'s three-band case (three orbitals with
    /// `U = 3`, `J = 0.4`, largest level difference 11.25 at the default
    /// `w_max = 10`): [`Engine::level_hint`] warns beyond `1.2 w_max`,
    /// through `ImpuritySolver` too, and not below.
    #[test]
    fn level_differences_beyond_the_cutoff_are_reported() {
        let hs = build(2, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: vec![15.0; 6],
            j: vec![0.6; 6],
            delta: vec![0.0; 6],
            bz: vec![0.0; 6],
        };
        for (w_max, warned) in [
            (10.0, true),
            (20.0, true),
            (25.0, true),
            (27.0, false),
            (30.0, false),
        ] {
            let engine = Engine::new(&hs, &ham, 1, 1.0, w_max, 1e-10, 30).unwrap();
            let hint = engine.level_hint();
            eprintln!(
                "largest level difference {:.3} at w_max = {w_max} (ratio {:.3}): {}",
                engine.largest_rate,
                engine.largest_rate / w_max,
                hint.as_deref().unwrap_or("no warning")
            );
            assert_eq!(hint.is_some(), warned, "w_max = {w_max}");
            if let Some(hint) = hint {
                assert!(
                    hint.contains(&format!("w_max = {w_max}")) && hint.contains("xca_w_max"),
                    "{hint}"
                );
            }
        }
        // the three-band case of `tests/ppsc_ref` at the default cutoff: the
        // grid-converged native limit, so no warning (it sets the threshold)
        let hs3 = build(3, SectorClass::SpinResolved);
        let ham3 = LocalHamiltonian::ThreeBand {
            mu: 0.0,
            u: vec![3.0; 6],
            j: vec![0.4; 6],
            delta: vec![0.0; 6],
            bz: vec![0.0; 6],
        };
        let engine = Engine::new(&hs3, &ham3, 1, 5.0, 10.0, 1e-10, 64).unwrap();
        eprintln!(
            "three-band U = 3: largest level difference {:.3} at w_max = 10 (ratio {:.3}): {}",
            engine.largest_rate,
            engine.largest_rate / 10.0,
            engine.level_hint().as_deref().unwrap_or("no warning")
        );
        assert!(
            engine.largest_rate > 10.0 && engine.largest_rate <= 12.0,
            "{}",
            engine.largest_rate
        );
        assert!(
            engine.level_hint().is_none(),
            "the ppsc_ref three-band case"
        );
        // the same three-band case at order 2 on the Bethe bath stalls at
        // a 3e-10 plateau from R = w_max on (the OCA twin of
        // `tests/ppsc_ref`) and converges at R = 0.94 w_max: the margin
        // is required from order 2 on
        for (order, w_max, warned) in [
            (2, 10.0, true),
            (2, 11.25, true),
            (2, 12.0, false),
            (2, 15.0, false),
            (1, 10.0, false),
        ] {
            let engine = Engine::new(&hs3, &ham3, order, 5.0, w_max, 1e-10, 128).unwrap();
            let hint = engine.level_hint();
            eprintln!(
                "three-band U = 3, order {order}: largest level difference {:.3} at w_max = {w_max} (ratio {:.3}): {}",
                engine.largest_rate,
                engine.largest_rate / w_max,
                hint.as_deref().unwrap_or("no warning")
            );
            assert_eq!(hint.is_some(), warned, "order {order}, w_max = {w_max}");
            if let Some(hint) = hint {
                assert!(
                    hint.contains(&format!("w_max = {w_max}")) && hint.contains("xca_w_max"),
                    "{hint}"
                );
            }
        }
        // through the solver at order 2: the default cutoff warns, 12 does not
        let mut solver = ImpuritySolver::with_solver(
            4,
            64,
            5.0,
            0.02,
            5,
            Family::Xca,
            2,
            build(3, SectorClass::SpinResolved),
            ham3,
        );
        assert!(
            solver
                .xca
                .as_ref()
                .expect("Solver::Xca")
                .level_hint()
                .is_some()
        );
        solver.set_xca_settings(XcaSettings {
            w_max: 12.0,
            ..XcaSettings::DEFAULT
        });
        assert!(
            solver
                .xca
                .as_ref()
                .expect("Solver::Xca")
                .level_hint()
                .is_none()
        );
        // models within the default cutoff: the single-band dimer and the
        // low-temperature Hubbard atom
        let (hs1, ham1, _, _) = dimer(4, 256, 8.0, 0.02);
        let engine = Engine::new(&hs1, &ham1, 1, 8.0, 10.0, 1e-10, 256).unwrap();
        assert!(engine.level_hint().is_none(), "U = 1 is covered");
        let (solver, _, _, _) = low_temperature_hubbard();
        assert!(
            solver
                .xca
                .as_ref()
                .expect("Solver::Xca")
                .level_hint()
                .is_none()
        );
        // through the solver: the default settings warn, w_max = 30 does not
        let mut solver = ImpuritySolver::with_solver(4, 30, 1.0, 0.02, 5, Family::Xca, 1, hs, ham);
        assert!(
            solver
                .xca
                .as_ref()
                .expect("Solver::Xca")
                .level_hint()
                .is_some()
        );
        solver.set_xca_settings(XcaSettings {
            w_max: 30.0,
            ..XcaSettings::DEFAULT
        });
        assert!(
            solver
                .xca
                .as_ref()
                .expect("Solver::Xca")
                .level_hint()
                .is_none()
        );
    }

    /// [`XcaSettings::auto_w_max`]: the cutoff is raised to cover the
    /// largest level difference of the model, `max(w_max, 1.2 R)`, as far
    /// as the imaginary-time grid resolves it and never beyond, and never
    /// below the `w_max` given; off (the default) nothing moves. The
    /// three-band case of `tests/ppsc_ref` (`R = 11.25`, `beta = 5`, order
    /// 2): `ntau = 128` resolves `25.6` and takes `1.2 R = 13.5`; `ntau =
    /// 64` resolves `12.8` and takes that (`R = 0.879 w_max`: no warning,
    /// where the default cutoff warns); `ntau = 50` resolves `10.0` and
    /// keeps the cutoff and the warning: the grid is the limit then.
    #[test]
    fn auto_w_max_raises_the_cutoff_as_far_as_the_grid_resolves() {
        let hs = build(3, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::ThreeBand {
            mu: 0.0,
            u: vec![3.0; 6],
            j: vec![0.4; 6],
            delta: vec![0.0; 6],
            bz: vec![0.0; 6],
        };
        let auto = XcaSettings {
            auto_w_max: true,
            ..XcaSettings::DEFAULT
        };
        // (ntau, the cutoff limited by the grid, whether the level hint warns)
        for (ntau, limited, warned) in [
            (128usize, None, false),
            (64, Some(12.8), false),
            (50, Some(10.0), true),
        ] {
            let mut solver = ImpuritySolver::with_solver(
                4,
                ntau,
                5.0,
                0.02,
                5,
                Family::Xca,
                2,
                hs.clone(),
                ham.clone(),
            );
            assert_eq!(solver.xca_w_max, 10.0, "the default, ntau = {ntau}");
            let engine = solver.xca.as_ref().expect("Solver::Xca");
            assert!(
                engine.level_hint().is_some(),
                "the default warns, ntau = {ntau}"
            );
            let rate = engine.largest_rate;
            solver.set_xca_settings(auto);
            let engine = solver.xca.as_ref().expect("Solver::Xca");
            eprintln!(
                "ntau = {ntau}: largest level difference {rate:.3}, cutoff taken {} (ratio {:.3}): {}",
                solver.xca_w_max,
                rate / solver.xca_w_max,
                engine.level_hint().as_deref().unwrap_or("no warning")
            );
            let taken = limited.unwrap_or(1.2 * rate);
            assert!(
                (solver.xca_w_max - taken).abs() <= 4.0 * f64::EPSILON * taken,
                "ntau = {ntau}: {}",
                solver.xca_w_max
            );
            assert!(
                ntau as f64 >= 5.0 * solver.xca_w_max,
                "the grid resolves it, ntau = {ntau}"
            );
            assert_eq!(engine.level_hint().is_some(), warned, "ntau = {ntau}");
            // off again: the cutoff given is back
            solver.set_xca_settings(XcaSettings::DEFAULT);
            assert_eq!(solver.xca_w_max, 10.0, "ntau = {ntau}");
            assert!(
                solver
                    .xca
                    .as_ref()
                    .expect("Solver::Xca")
                    .level_hint()
                    .is_some()
            );
        }
        // never below the cutoff given: the single-band dimer (U = 1) lies
        // inside the default one
        let (hs, ham, _, _) = dimer(4, 80, 8.0, 0.02);
        let mut solver = ImpuritySolver::with_solver(4, 80, 8.0, 0.02, 5, Family::Xca, 1, hs, ham);
        solver.set_xca_settings(auto);
        assert_eq!(solver.xca_w_max, 10.0, "a model inside the default cutoff");
        assert!(
            solver
                .xca
                .as_ref()
                .expect("Solver::Xca")
                .level_hint()
                .is_none()
        );
    }

    /// [`ImpuritySolver::xca_grid_for`]: the cutoff covers the largest
    /// level difference with the margin `1.2` and the grid resolves it
    /// (the Matsubara step of the engine accepts the pair); a model inside
    /// the cutoff given keeps it.
    #[test]
    fn xca_grid_for_gives_a_grid_that_resolves_the_covering_cutoff() {
        let hs = build(3, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::ThreeBand {
            mu: 0.0,
            u: vec![3.0; 6],
            j: vec![0.4; 6],
            delta: vec![0.0; 6],
            bz: vec![0.0; 6],
        };
        let (w_max, ntau) = ImpuritySolver::xca_grid_for(&hs, &ham, 2, 5.0, 10.0).unwrap();
        let mut engine = Engine::new(&hs, &ham, 2, 5.0, w_max, 1e-10, ntau).unwrap();
        eprintln!(
            "three-band U = 3, order 2: w_max = {w_max:.3} (ratio {:.3}), ntau = {ntau}",
            engine.largest_rate / w_max
        );
        assert!((w_max - 1.2 * engine.largest_rate).abs() < 1e-12, "{w_max}");
        assert_eq!(ntau, (5.0 * w_max).ceil() as usize);
        assert!(engine.level_hint().is_none());
        engine
            .solve(&[], None)
            .expect("the grid resolves the cutoff");
        // a model inside the cutoff given keeps it: the single-band dimer
        let (hs, ham, _, _) = dimer(4, 80, 8.0, 0.02);
        let (w_max, ntau) = ImpuritySolver::xca_grid_for(&hs, &ham, 1, 8.0, 10.0).unwrap();
        assert_eq!((w_max, ntau), (10.0, 80));
        Engine::new(&hs, &ham, 1, 8.0, w_max, 1e-10, ntau)
            .unwrap()
            .solve(&[], None)
            .expect("the grid resolves the cutoff");
    }

    /// [`XcaSettings::auto_w_max`] on the model of prb96
    /// (`tests/ppsc_ref`: two orbitals with `U = 15`, `J = 0.6` at
    /// `beta = 1`, largest level difference `30.03`). With the default
    /// cutoff the equilibrium DMFT loop of the order 1 fails: the
    /// pseudo-particle self-consistency does not converge in 200
    /// iterations (that gate sets `w_max = 30` by hand). With the switch
    /// the loop on the same grid (`ntau = 200`) converges without any
    /// setting: the cutoff is raised to `1.2 R = 36.04`, and the loop
    /// takes the same 32 iterations and ends at the same error as with
    /// `30` (`8.931e-9` for both). About 1 s in release, 18 s in a debug
    /// build.
    #[test]
    fn auto_w_max_converges_where_the_default_cutoff_fails() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let hop: f64 = include_str!("../data/ppsc/prb96_photodoping/tseries.txt")
            .lines()
            .next()
            .expect("t-series")
            .trim()
            .parse()
            .expect("t-series value");
        let (nt, ntau) = (6usize, 200usize);
        let tvec = vec![hop; nt + 2];
        let hs = build(2, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: vec![15.0; nt + 2],
            j: vec![0.6; nt + 2],
            delta: vec![0.0; nt + 2],
            bz: vec![0.0; nt + 2],
        };
        let thirty = XcaSettings {
            w_max: 30.0,
            ..XcaSettings::DEFAULT
        };
        let switch = XcaSettings {
            auto_w_max: true,
            ..XcaSettings::DEFAULT
        };
        // (label, settings, whether the Matsubara step has to fail): the
        // default cutoff, the value that gate sets by hand, the switch
        let mut solved = Vec::new();
        for (label, settings, fails) in [
            ("default", XcaSettings::DEFAULT, true),
            ("w_max = 30", thirty, false),
            ("auto_w_max", switch, false),
        ] {
            let mut solver = ImpuritySolver::with_solver(
                nt,
                ntau,
                1.0,
                0.02,
                5,
                Family::Xca,
                1,
                hs.clone(),
                ham.clone(),
            );
            solver.set_xca_settings(settings);
            let cutoff = solver.xca_w_max;
            let run = catch_unwind(AssertUnwindSafe(|| {
                crate::dmft::run_equilibrium_multi(
                    &mut solver,
                    &tvec,
                    &[0, 1, 2, 3],
                    0.5,
                    1e-8,
                    100,
                )
                .0
            }));
            let log = match run {
                Ok(log) => log,
                Err(payload) => {
                    let msg = payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    eprintln!("{label}: cutoff {cutoff} fails: {msg}");
                    assert!(
                        fails
                            && msg
                                .contains("the pseudo-particle self-consistency did not converge"),
                        "{label}: {msg}"
                    );
                    continue;
                }
            };
            assert!(!fails, "{label}: the Matsubara step must fail here");
            let last = log.iter_lines.last().expect("an iteration");
            eprintln!(
                "{label}: cutoff {cutoff} -> {}, converged = {} after {} DMFT iterations, {last}",
                solver.xca_w_max,
                log.converged,
                log.iter_lines.len()
            );
            assert!(log.converged, "{label}: the DMFT loop did not converge");
            let error = last.rsplit(' ').next().unwrap().parse::<f64>().unwrap();
            let rate = solver.xca.as_ref().expect("Solver::Xca").largest_rate;
            solved.push((log.iter_lines.len(), error, solver.xca_w_max, rate));
        }
        // (DMFT iterations, final error, cutoff, largest level difference)
        let (by_hand, automatic) = (&solved[0], &solved[1]);
        assert!(
            (by_hand.0 as i64 - automatic.0 as i64).abs() <= 2,
            "the same DMFT path: {by_hand:?} against {automatic:?}"
        );
        assert!(
            (automatic.1 - by_hand.1).abs() <= 1e-3 * by_hand.1,
            "the same final error: {by_hand:?} against {automatic:?}"
        );
        assert!(
            (automatic.2 - 1.2 * automatic.3).abs() < 1e-12,
            "the cutoff covers the level difference with the margin: {automatic:?}"
        );
    }

    /// The self-check of the DLR cutoff against the bath
    /// ([`hybridization_fit_residual`] through [`Engine::cutoff_hints`]):
    /// a bath pole beyond `w_max` is not fitted by the basis and is
    /// reported, a pole inside it is not.
    #[test]
    fn bath_structure_beyond_the_cutoff_is_reported() {
        let (nt, beta, h, kt) = (4usize, 5.0, 0.02, 5usize);
        let (hs, ham, _, _) = dimer(nt, 50, beta, h);
        // (w_max, ntau, bath pole, beyond the cutoff)
        for (w_max, ntau, pole, beyond) in [
            (10.0, 50usize, 20.0, true),
            (10.0, 50, 5.0, false),
            (30.0, 150, 20.0, false),
        ] {
            let mut solver = ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Family::Xca,
                1,
                hs.clone(),
                ham.clone(),
            );
            solver.set_xca_settings(XcaSettings {
                w_max,
                ..XcaSettings::DEFAULT
            });
            let engine = solver.xca.as_ref().expect("Solver::Xca");
            // the same bath for both spins: a 2 x 2 hybridization
            let delta: Vec<Vec<Complex>> = (0..=ntau)
                .map(|m| {
                    let v = Complex::new(kernel(m as f64 / ntau as f64, pole * beta), 0.0);
                    vec![v, Complex::ZERO, Complex::ZERO, v]
                })
                .collect();
            let (_, coeffs) = hybridization_on_basis(&engine.itops, &delta).unwrap();
            let residual = hybridization_fit_residual(&engine.itops, &delta, &coeffs);
            let warned = engine
                .cutoff_hints(&delta, &coeffs)
                .iter()
                .any(|h| h.contains("the hybridization is not represented"));
            eprintln!(
                "w_max = {w_max}, ntau = {ntau}, bath pole {pole}: relative fit residual {residual:.3e}, reported {warned}"
            );
            assert_eq!(
                warned, beyond,
                "w_max = {w_max}, pole {pole}: residual {residual:e}"
            );
        }
    }

    #[test]
    fn the_engine_starts_in_the_atomic_limit() {
        let (nt, ntau, beta, h, kt) = (4, 256, 8.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        let mut native = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Family::Ppsc,
            1,
            hs.clone(),
            ham.clone(),
        );
        native.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &native);
        let verts = get_gf_verts(&native);
        // the NCA Green's function on the atomic propagator of nQIST
        let g_native = native.get_spgf_mat(&verts, &pp_ints).remove(0);
        let engine = Engine::new(&hs, &ham, 1, beta, 10.0, 1e-10, ntau).unwrap();
        let g_engine = engine.green_on_grid(&verts).unwrap().remove(0);
        let dev = worst(&g_native, &g_engine);
        eprintln!(
            "atomic limit: pp_mu native {:.12}, engine {:.12}; max |G_native - G_engine| = {dev:e}",
            native.pp_mu,
            engine.pp_mu()
        );
        assert!((native.pp_mu - engine.pp_mu()).abs() <= 1e-12);
        assert!(dev <= 1e-9, "{dev:e}");
    }

    #[test]
    fn engine_matches_the_native_nca_and_oca() {
        let (nt, ntau, beta, h, kt) = (4, 256, 8.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        for order in [1, 2] {
            let (g_native, mu_native, rho_native, native_iterations) =
                native(order, ntau, beta, h, kt, &hs, &ham, &delta, &delta_cc);
            for hyb_tol in [None, Some(1e-10)] {
                let mut engine = Engine::new(&hs, &ham, order, beta, 10.0, 1e-10, ntau).unwrap();
                engine.hyb_tol = hyb_tol;
                let mut solver = ImpuritySolver::with_solver(
                    nt,
                    ntau,
                    beta,
                    h,
                    kt,
                    Family::Ppsc,
                    order,
                    hs.clone(),
                    ham.clone(),
                );
                solver.solve_atomic();
                let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
                let verts = get_gf_verts(&solver);
                engine.solve(&pp_ints, None).unwrap();
                let (iterations, diff) = (engine.solution.iterations, engine.solution.diff);
                engine.write_back(&mut solver.pp_g, &mut solver.pp_sigma);
                solver.pp_mu = engine.pp_mu();
                solver.update_density_matrix(MATSUBARA);
                let g_engine = engine.green_on_grid(&verts).unwrap().remove(0);
                let rho_engine: Vec<Vec<Complex>> =
                    solver.rho[0].iter().map(|r| r.raw().to_vec()).collect();
                let (dev_g, dev_rho) = (
                    worst(&g_native, &g_engine),
                    rho_native
                        .iter()
                        .zip(&rho_engine)
                        .map(|(a, b)| worst(a, b))
                        .fold(0.0f64, f64::max),
                );
                let (dev_mu, dens) = ((mu_native - engine.pp_mu()).abs(), engine.dens());
                eprintln!(
                    "order {order}, hyb_tol {hyb_tol:?}: poles {}, native {native_iterations} iterations, engine {iterations} iterations (diff {diff:e}, dens {dens:.12}); pp_mu {mu_native:.12} vs {:.12} (difference {dev_mu:e}); max |G_native - G_engine| = {dev_g:e}, max |rho_native - rho_engine| = {dev_rho:e}",
                    engine.bath.0.len(),
                    engine.pp_mu()
                );
                assert!(dev_g <= 1e-7, "order {order}: G {dev_g:e}");
                assert!(dev_rho <= 1e-7, "order {order}: rho {dev_rho:e}");
                assert!(dev_mu <= 1e-8, "order {order}: pp_mu {dev_mu:e}");
            }
        }
    }

    /// KB's Matsubara Dyson equation at the written-back level
    /// reproduces the engine's propagator from the engine's
    /// self-energy: the written-back triple is consistent for the
    /// real-time continuation of nQIST, and the level is the one of
    /// the native solver.
    #[test]
    fn kb_dyson_reproduces_the_engine_propagator() {
        use kadanoffbaym::dyson::pseudo_dyson_mat;
        use kadanoffbaym::linalg::DenseMat;
        use kadanoffbaym::weights::Integrator;
        let (nt, ntau, beta, h, kt) = (4, 256, 8.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        let (g_native, mu_native, _, _) =
            native(1, ntau, beta, h, kt, &hs, &ham, &delta, &delta_cc);
        let _ = g_native;
        let mut engine = Engine::new(&hs, &ham, 1, beta, 10.0, 1e-10, ntau).unwrap();
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Family::Ppsc,
            1,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        engine.solve(&pp_ints, None).unwrap();
        engine.write_back(&mut solver.pp_g, &mut solver.pp_sigma);
        let integ = Integrator::new(kt as i64);
        let mut devs = Vec::new();
        for mu in [
            engine.e0 + engine.eta0 + engine.solution.eta,
            engine.pp_mu(),
        ] {
            let mut dev = 0.0f64;
            for s in 0..hs.ns() {
                let mut g = solver.pp_g[s].clone();
                let d = g.size1;
                let h0 = DenseMat::from_slice(d, d, solver.h_func[s].block(MATSUBARA));
                pseudo_dyson_mat(&mut g, mu, &h0, &solver.pp_sigma[s], &integ, beta);
                for m in 0..=ntau {
                    dev = dev.max(worst(g.mat.block(m), solver.pp_g[s].mat.block(m)));
                }
            }
            devs.push(dev);
        }
        let dmu = (mu_native - engine.pp_mu()).abs();
        eprintln!(
            "KB Dyson: at e0 + eta0 + eta {:+.3e}, at e0 + eta0 - eta {:+.3e}; pp_mu native {:.12}, engine {:.12} (difference {dmu:e})",
            devs[0],
            devs[1],
            mu_native,
            engine.pp_mu()
        );
        assert!(devs[0] > 1.0, "{}", devs[0]);
        assert!(devs[1] <= 1e-7, "{}", devs[1]);
        assert!(dmu <= 1e-8, "{dmu:e}");
    }

    #[test]
    fn under_resolved_grid_is_rejected() {
        let hs = build(1, SectorClass::SpinResolved);
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: vec![0.0; 6],
            eps_up: vec![0.0; 6],
            eps_do: vec![0.0; 6],
        };
        // the engine is built on any grid (the atomic state is fine); the
        // step that fits the hybridization is refused
        let mut engine = Engine::new(&hs, &ham, 1, 40.0, 10.0, 1e-10, 250).unwrap();
        let err = engine
            .solve(&[], None)
            .err()
            .expect("the grid does not resolve the basis");
        eprintln!("{err}");
        assert!(err.contains("do not resolve"), "{err}");
    }

    /// The Matsubara step of `ImpuritySolver` with `Solver::Xca`: order 1
    /// against the native NCA and order 2 against the native OCA, each
    /// iterated to self-consistency. The Green's function, the density
    /// matrix, and `pp_mu` agree up to the discretization of the grid.
    #[test]
    fn solver_xca_matches_the_native_nca_and_oca() {
        let (nt, ntau, beta, h, kt) = (4, 256, 8.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        for order in [1, 2] {
            let (g_native, mu_native, rho_native, native_iterations) =
                native(order, ntau, beta, h, kt, &hs, &ham, &delta, &delta_cc);
            let mut solver = ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Family::Xca,
                order,
                hs.clone(),
                ham.clone(),
            );
            solver.solve_atomic();
            let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
            let verts = get_gf_verts(&solver);
            let line = solver.pp_step(MATSUBARA, &pp_ints).unwrap();
            let g_xca = solver.get_spgf_mat(&verts, &pp_ints).remove(0);
            let rho_xca: Vec<Vec<Complex>> =
                solver.rho[0].iter().map(|r| r.raw().to_vec()).collect();
            let dev_rho = rho_native
                .iter()
                .zip(&rho_xca)
                .map(|(a, b)| worst(a, b))
                .fold(0.0f64, f64::max);
            let (dev_g, dev_mu) = (worst(&g_native, &g_xca), (mu_native - solver.pp_mu).abs());
            eprintln!(
                "solver, order {order}: native {native_iterations} iterations; {line}; max |G_native - G_xca| = {dev_g:e}, max |rho_native - rho_xca| = {dev_rho:e}, |pp_mu difference| = {dev_mu:e}"
            );
            assert!(dev_g <= 1e-7, "order {order}: G {dev_g:e}");
            assert!(dev_rho <= 1e-7, "order {order}: rho {dev_rho:e}");
            assert!(dev_mu <= 1e-8, "order {order}: pp_mu {dev_mu:e}");
        }
    }

    /// The channels of two orbitals with independent baths `(forward,
    /// backward)`: both spins of each orbital.
    fn two_band_channels<'a>(
        hs: &HilbertSpace,
        baths: &'a [(ContourGreen, ContourGreen)],
    ) -> Vec<Hybridization<'a>> {
        let mut pp_ints = Vec::new();
        for (orb, (fwd, bwd)) in baths.iter().enumerate() {
            for spin in 0..2 {
                let (cre, ann) = (hs.flavor(orb, spin, true), hs.flavor(orb, spin, false));
                pp_ints.push(Hybridization {
                    delta: fwd,
                    op_cre_fl: cre,
                    op_ann_fl: ann,
                    fermion: true,
                    backward: false,
                });
                pp_ints.push(Hybridization {
                    delta: bwd,
                    op_cre_fl: ann,
                    op_ann_fl: cre,
                    fermion: true,
                    backward: true,
                });
            }
        }
        pp_ints
    }

    /// `Solver::Xca` of `order` against the native solver of that order
    /// on two orbitals with independent baths (a grid of `ntau`
    /// points): `(max |G difference|, max |rho difference|, |pp_mu
    /// difference|, native iterations, log line)` for the Green's
    /// functions of orbital 0 and orbital 1 (spin up).
    fn two_band_case_with(
        order: usize,
        ntau: usize,
        make_ham: &dyn Fn(&HilbertSpace) -> LocalHamiltonian,
    ) -> (f64, f64, f64, usize, String) {
        let (nt, beta, h, kt) = (4, 8.0, 0.02, 5);
        let (v, e) = ([0.4, 0.5], [0.5, -0.7]);
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let baths: Vec<(ContourGreen, ContourGreen)> = (0..2)
            .map(|orb| {
                let delta = |mirror: bool| {
                    let values: Vec<f64> = (0..=ntau)
                        .map(|m| {
                            let t = if mirror {
                                beta * (ntau - m) as f64 / ntau as f64
                            } else {
                                beta * m as f64 / ntau as f64
                            };
                            let sign = if mirror { -1.0 } else { 1.0 };
                            sign * v[orb] * v[orb] * kernel(t / beta, e[orb] * beta)
                        })
                        .collect();
                    green(&contour, &values)
                };
                (delta(false), delta(true))
            })
            .collect();
        let hs = build(2, SectorClass::SpinResolved);
        let ham = make_ham(&hs);
        let verts = [
            GfVertex {
                op_ann_fl: hs.flavor(0, 0, false),
                op_cre_fl: hs.flavor(0, 0, true),
            },
            GfVertex {
                op_ann_fl: hs.flavor(1, 0, false),
                op_cre_fl: hs.flavor(1, 0, true),
            },
        ];
        let pp_ints = two_band_channels(&hs, &baths);
        let mut native_solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Family::Ppsc,
            order,
            hs.clone(),
            ham.clone(),
        );
        native_solver.solve_atomic();
        let (g_native, native_iterations) = iterate_native(&mut native_solver, &pp_ints, &verts);
        let (mu_native, rho_native) = (
            native_solver.pp_mu,
            native_solver.rho[0]
                .iter()
                .map(|r| r.raw().to_vec())
                .collect::<Vec<_>>(),
        );
        let mut solver =
            ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Family::Xca, order, hs, ham);
        solver.solve_atomic();
        let line = solver.pp_step(MATSUBARA, &pp_ints).unwrap();
        let g_xca = solver.get_spgf_mat(&verts, &pp_ints);
        let rho_xca: Vec<Vec<Complex>> = solver.rho[0].iter().map(|r| r.raw().to_vec()).collect();
        let dev = |a: &[Vec<Complex>], b: &[Vec<Complex>]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| worst(x, y))
                .fold(0.0f64, f64::max)
        };
        (
            dev(&g_native, &g_xca),
            dev(&rho_native, &rho_xca),
            (mu_native - solver.pp_mu).abs(),
            native_iterations,
            line,
        )
    }

    /// Two orbitals with independent baths: the density-type two-band
    /// model (`U = 2`, `J = 0.4`, `delta = 0.5`).
    fn two_band_case(order: usize, ntau: usize) -> (f64, f64, f64, usize, String) {
        let s = |z: f64| vec![z; 6];
        two_band_case_with(order, ntau, &|_| LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: s(2.0),
            j: s(0.4),
            delta: s(0.5),
            bz: s(0.0),
        })
    }

    /// The NCA on two orbitals with independent baths.
    #[test]
    fn solver_xca_two_band_matches_the_native_nca() {
        let (dev_g, dev_rho, dev_mu, native_iterations, line) = two_band_case(1, 256);
        eprintln!(
            "two band, solver, order 1: native {native_iterations} iterations; {line}; max |G_native - G_xca| = {dev_g:e}, max |rho_native - rho_xca| = {dev_rho:e}, |pp_mu difference| = {dev_mu:e}"
        );
        assert!(dev_g <= 1e-7, "G {dev_g:e}");
        assert!(dev_rho <= 1e-7, "rho {dev_rho:e}");
        assert!(dev_mu <= 1e-8, "pp_mu {dev_mu:e}");
    }

    /// The OCA on two orbitals with independent baths. The deviations
    /// are the discretization error of the native OCA kernels on the
    /// grid of 128 points (measured: `2.2e-6` for `G`, `1.3e-7` for
    /// the density matrix, `1.9e-7` for `pp_mu`; on 256 points
    /// `6.0e-8`, `2.8e-9`, `3.8e-9`).
    #[test]
    #[ignore = "heavy: the native OCA Matsubara kernels on the grid"]
    fn solver_xca_two_band_matches_the_native_oca() {
        let (dev_g, dev_rho, dev_mu, native_iterations, line) = two_band_case(2, 128);
        eprintln!(
            "two band, solver, order 2: native {native_iterations} iterations; {line}; max |G_native - G_xca| = {dev_g:e}, max |rho_native - rho_xca| = {dev_rho:e}, |pp_mu difference| = {dev_mu:e}"
        );
        assert!(dev_g <= 1e-5, "G {dev_g:e}");
        assert!(dev_rho <= 1e-6, "rho {dev_rho:e}");
        assert!(dev_mu <= 1e-6, "pp_mu {dev_mu:e}");
    }

    /// `Solver::Xca` in its atomic state: before any Matsubara step the
    /// Green's function is that of the native NCA on the atomic
    /// propagator, and `pp_mu` is the atomic level.
    #[test]
    fn solver_xca_starts_in_the_atomic_limit() {
        let (nt, ntau, beta, h, kt) = (4, 256, 8.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        let mut native_solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Family::Ppsc,
            1,
            hs.clone(),
            ham.clone(),
        );
        native_solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &native_solver);
        let verts = get_gf_verts(&native_solver);
        let g_native = native_solver.get_spgf_mat(&verts, &pp_ints).remove(0);
        let mut solver =
            ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Family::Xca, 1, hs, ham);
        solver.solve_atomic();
        let g_xca = solver.get_spgf_mat(&verts, &pp_ints).remove(0);
        let (dev, dev_mu) = (
            worst(&g_native, &g_xca),
            (native_solver.pp_mu - solver.pp_mu).abs(),
        );
        eprintln!(
            "solver, atomic limit: pp_mu native {:.12}, xca {:.12}; max |G_native - G_xca| = {dev:e}",
            native_solver.pp_mu, solver.pp_mu
        );
        assert!(dev_mu <= 1e-12, "{dev_mu:e}");
        assert!(dev <= 1e-9, "{dev:e}");
    }

    #[test]
    #[should_panic(expected = "update_sigma` has no Matsubara step")]
    fn solver_xca_refuses_update_sigma_on_the_matsubara_step() {
        let (nt, ntau, beta, h, kt) = (4, 64, 5.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        let mut solver =
            ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Family::Xca, 1, hs, ham);
        solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver.update_sigma(MATSUBARA, &pp_ints);
    }

    /// Real-time steps need `nt >= kt`: the start window covers the
    /// steps `0..=kt`. The equilibrium-only fixtures of this module
    /// (`nt = 4`, `kt = 5`) take no real-time step; asking for one is
    /// refused with a message, not with an index panic of the library.
    #[test]
    #[should_panic(expected = "real-time steps need nt >= kt")]
    fn solver_refuses_real_time_steps_on_a_contour_shorter_than_the_start_window() {
        let (nt, ntau, beta, h, kt) = (4, 128, 5.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        let mut solver =
            ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Family::Xca, 1, hs, ham);
        solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver.set_t0();
        solver.pp_step(0, &pp_ints);
    }

    /// Real-time steps of `Solver::Xca` at the orders >= 3 take a boson
    /// bath: the chain evaluator reads its two lines as the two-time
    /// kernels of the orders 1 and 2 do, each with the statistics sign
    /// of the line. The first step of the start window runs and the
    /// Green's function it returns is finite and not zero; the numbers
    /// are gated against the exact evolution in `tests/holstein_dimer`.
    #[test]
    fn solver_xca_takes_a_boson_bath_in_real_time_at_orders_ge_3() {
        let (nt, ntau, beta, h, kt) = (8, 128, 5.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        let verts = [GfVertex {
            op_ann_fl: hs.flavor(0, 0, false),
            op_cre_fl: hs.flavor(0, 0, true),
        }];
        let bath = holstein_bath(&hs, nt, ntau, h, beta, 0.7, 0.5);
        let mut solver =
            ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Family::Xca, 3, hs, ham);
        solver.set_boson_bath(Some(bath));
        solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        solver.set_t0();
        solver.pp_step(0, &pp_ints);
        let gf = solver.get_spgf(&verts, 0, &pp_ints);
        let g = &gf[0];
        let mut largest = 0.0f64;
        for z in [g.ret.raw_block_at(0, 0)[0], g.less.raw_block_at(0, 0)[0]]
            .into_iter()
            .chain((0..=ntau as i64).map(|m| g.lmix.raw_block_at(0, m)[0]))
        {
            assert!(z.re.is_finite() && z.im.is_finite(), "G(0) = {z}");
            largest = largest.max(z.abs());
        }
        assert!(
            largest > 1.0e-3,
            "the Green's function of the step is not zero: {largest:e}"
        );
    }

    /// A local Hamiltonian with complex matrix elements through the matrix
    /// entry: the density-type two-band model plus a hopping `t e^{i phi}`
    /// between the two orbitals of each spin, assembled from the
    /// fundamental operators of `hs`.
    fn complex_two_band_hamiltonian(hs: &HilbertSpace, nt: usize) -> LocalHamiltonian {
        let fixed = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: vec![2.0; nt + 2],
            j: vec![0.4; nt + 2],
            delta: vec![0.5; nt + 2],
            bz: vec![0.0; nt + 2],
        };
        let model = Model::new(hs, &fixed, -1).unwrap();
        let fock = &model.fock;
        let dim = fock.dim;
        let product = |a: &[Complex], b: &[Complex]| -> Vec<Complex> {
            (0..dim)
                .flat_map(|i| (0..dim).map(move |j| (i, j)))
                .map(|(i, j)| {
                    (0..dim)
                        .map(|k| a[i * dim + k] * b[k * dim + j])
                        .fold(Complex::ZERO, |x, y| x + y)
                })
                .collect()
        };
        let adjoint = |a: &[Complex]| -> Vec<Complex> {
            (0..dim)
                .flat_map(|i| (0..dim).map(move |j| (i, j)))
                .map(|(i, j)| a[j * dim + i].conj())
                .collect()
        };
        let mut h = ed::hamiltonian_at(&fixed, hs, &[], &[], -1).raw().to_vec();
        let (t, phi): (f64, f64) = (0.3, 0.7);
        for spin in 0..2 {
            let c = |orb: usize| fock.c[hs.flavor(orb, spin, false)].assembled(fock);
            for (from, to, phase) in [(0, 1, phi), (1, 0, -phi)] {
                let hop = product(&adjoint(&c(to)), &c(from));
                let phase = Complex::new(phase.cos(), phase.sin());
                for (x, &v) in h.iter_mut().zip(&hop) {
                    *x += t * phase * v;
                }
            }
        }
        LocalHamiltonian::from_fock_matrix(hs, &h, nt).unwrap()
    }

    /// `Solver::Xca` of order 1 against the native NCA on a model with
    /// complex matrix elements (the hopping with a phase of
    /// [`complex_two_band_hamiltonian`]): both solvers read the same
    /// blocks through `sector_block`, and the XCA side takes the
    /// Hermitian eigensystem of the scattered matrix.
    #[test]
    fn solver_xca_matches_the_native_nca_on_a_complex_hermitian_model() {
        let (dev_g, dev_rho, dev_mu, native_iterations, line) =
            two_band_case_with(1, 256, &|hs| complex_two_band_hamiltonian(hs, 4));
        eprintln!(
            "complex Hermitian model, solver, order 1: native {native_iterations} iterations; {line}; max |G_native - G_xca| = {dev_g:e}, max |rho_native - rho_xca| = {dev_rho:e}, |pp_mu difference| = {dev_mu:e}"
        );
        assert!(dev_g <= 1e-7, "G {dev_g:e}");
        assert!(dev_rho <= 1e-7, "rho {dev_rho:e}");
        assert!(dev_mu <= 1e-8, "pp_mu {dev_mu:e}");
    }

    /// A reference case of `data/triqs_xca` brought into the flavour
    /// order of nQIST: `perm[a]` is the nQIST flavour of the reference
    /// flavour `a`. The local Hamiltonian goes through the matrix entry
    /// and every non-zero entry `(a, b)` of the hybridization becomes a
    /// forward channel on the imaginary-time grid; `fock`, `h_loc`,
    /// `poles` and `coeffs` are the reference inputs themselves (for the
    /// direct solution of `xca_dlr`).
    struct ReferenceCase {
        hs: HilbertSpace,
        ham: LocalHamiltonian,
        baths: Vec<(usize, usize, ContourGreen)>,
        fock: FockSpace,
        h_loc: Vec<Complex>,
        poles: Vec<f64>,
        coeffs: Vec<Vec<Complex>>,
    }

    fn reference_case(
        group: &str,
        case: &str,
        norb: usize,
        class: SectorClass,
        perm: &[usize],
        beta: f64,
        ntau: usize,
        nt: usize,
    ) -> ReferenceCase {
        let dir = testdata::dir(group, case);
        let h_ref: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
            .iter()
            .flatten()
            .copied()
            .collect();
        let dim = h_ref.len().isqrt();
        let n = dim.trailing_zeros() as usize;
        assert_eq!(n, perm.len());
        let c_ref: Vec<Vec<Complex>> = (0..n)
            .map(|a| {
                testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                    .iter()
                    .flatten()
                    .map(|&x| Complex::new(x, 0.0))
                    .collect()
            })
            .collect();
        let (poles, coeffs) = testdata::read_hybridization(&dir, n);
        // the Fock states are occupation bit masks over the flavours
        let state_perm: Vec<usize> = (0..dim)
            .map(|s| {
                (0..n)
                    .filter(|f| (s >> f) & 1 == 1)
                    .map(|f| 1usize << perm[f])
                    .sum()
            })
            .collect();
        // the Jordan-Wigner signs depend on the order of the modes: the
        // reordering is the diagonal sign `(-1)^inversions of occupied pairs`
        let sign: Vec<f64> = (0..dim)
            .map(|s| {
                let inversions = (0..n)
                    .flat_map(|f| (f + 1..n).map(move |g| (f, g)))
                    .filter(|&(f, g)| (s >> f) & 1 == 1 && (s >> g) & 1 == 1 && perm[f] > perm[g])
                    .count();
                if inversions % 2 == 0 { 1.0 } else { -1.0 }
            })
            .collect();
        let mut h_nq = vec![Complex::ZERO; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                h_nq[state_perm[i] * dim + state_perm[j]] =
                    Complex::new(sign[i] * sign[j], 0.0) * h_ref[i * dim + j];
            }
        }
        let hs = build(norb, class);
        let ham = LocalHamiltonian::from_fock_matrix(&hs, &h_nq, nt).unwrap();
        let h_step = 0.02;
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h_step * nt as f64, beta);
        let mut baths = Vec::new();
        for a in 0..n {
            for b in 0..n {
                if coeffs.iter().all(|c| c[a * n + b] == Complex::ZERO) {
                    continue;
                }
                let mut g = ContourGreen::new(&contour, Sign::Fermi, Complex::ZERO);
                for m in 0..=ntau {
                    let tau = beta * m as f64 / ntau as f64;
                    g.mat.block_mut(m)[0] = coeffs
                        .iter()
                        .zip(&poles)
                        .map(|(c, &w)| {
                            c[a * n + b] * Complex::new(kernel(tau / beta, w * beta), 0.0)
                        })
                        .fold(Complex::ZERO, |x, y| x + y);
                }
                baths.push((perm[a], perm[b], g));
            }
        }
        let classes: Vec<usize> = (0..n).map(|a| perm[a] / norb).collect();
        let fock = FockSpace::new(&h_ref, &c_ref, &classes).unwrap();
        ReferenceCase {
            hs,
            ham,
            baths,
            fock,
            h_loc: h_ref,
            poles,
            coeffs,
        }
    }

    /// `Solver::Xca` against the solution `xca_dlr` computes from the
    /// reference inputs themselves (`G` on the grid for every pair of
    /// flavours, and `pp_mu`), at the orders `orders`.
    fn check_reference_cases(
        cases: &[(&'static str, &'static str, Vec<usize>, f64, usize)],
        orders: &[usize],
    ) -> Result<(), String> {
        for (group, case, perm, beta, ntau) in cases {
            let (beta, ntau) = (*beta, *ntau);
            let (n, norb) = (perm.len(), perm.len() / 2);
            let (nt, h, kt) = (4, 0.02, 5);
            let r = reference_case(
                group,
                case,
                norb,
                SectorClass::SpinResolved,
                &perm,
                beta,
                ntau,
                nt,
            );
            let pp_ints: Vec<Hybridization> = r
                .baths
                .iter()
                .map(|(cre, ann, g)| Hybridization {
                    delta: g,
                    op_cre_fl: r.hs.flavor(cre % norb, cre / norb, true),
                    op_ann_fl: r.hs.flavor(ann % norb, ann / norb, false),
                    fermion: true,
                    backward: false,
                })
                .collect();
            // every Green's function `c_mu(tau) c^dag_kappa(0)` in the nQIST order
            let verts: Vec<GfVertex> = (0..n)
                .flat_map(|kap| {
                    (0..n).map(move |mu| GfVertex {
                        op_ann_fl: mu,
                        op_cre_fl: 2 * norb + kap,
                    })
                })
                .collect();
            let inv: Vec<usize> = (0..n)
                .map(|fq| perm.iter().position(|&p| p == fq).unwrap())
                .collect();
            let itops = ImTimeOps::new(beta, beta * 10.0, 1e-10);
            for &order in orders {
                let mut direct =
                    DlrSolver::new(&itops, &r.fock, &r.h_loc, &r.poles, &r.coeffs, order).unwrap();
                let sc = direct.solve().unwrap();
                let (_, atom) = atomic_ppgf(&r.fock, &r.h_loc, &itops);
                let mu_direct = atom.e0 + atom.eta0 - sc.eta;
                let raw = direct.green_function(&sc).unwrap();
                let mut coefs = vec![Complex::ZERO; itops.r * n * n];
                itops.vals2coefs_columns_into(&raw, n * n, &mut coefs);
                let mut row = vec![Complex::ZERO; n * n];
                let mut g_direct = vec![vec![Complex::ZERO; ntau + 1]; n * n];
                for m in 0..=ntau {
                    let tau = beta * m as f64 / ntau as f64;
                    itops.coefs2eval_columns_into(&coefs, n * n, tau, &mut row);
                    for (k, &x) in row.iter().enumerate() {
                        g_direct[k][m] = x;
                    }
                }
                let mut solver = ImpuritySolver::with_solver(
                    nt,
                    ntau,
                    beta,
                    h,
                    kt,
                    Family::Xca,
                    order,
                    r.hs.clone(),
                    r.ham.clone(),
                );
                solver.solve_atomic();
                solver.pp_step(MATSUBARA, &pp_ints).unwrap();
                let g_xca = solver.get_spgf_mat(&verts, &pp_ints);
                let mut dev = 0.0f64;
                for kap in 0..n {
                    for mu in 0..n {
                        dev = dev.max(worst(
                            &g_xca[kap * n + mu],
                            &g_direct[inv[kap] * n + inv[mu]],
                        ));
                    }
                }
                let dev_mu = (solver.pp_mu - mu_direct).abs();
                eprintln!(
                    "{group}/{case}, order {order}: max |G_xca - G_dlr| = {dev:e}, |pp_mu difference| = {dev_mu:e}"
                );
                if dev > 1e-10 {
                    return Err(format!("{group}/{case}, order {order}: G {dev:e}"));
                }
                if dev_mu > 1e-10 {
                    return Err(format!("{group}/{case}, order {order}: pp_mu {dev_mu:e}"));
                }
            }
        }
        Ok(())
    }

    /// `Solver::Xca` reproduces the solution `xca_dlr` computes from the
    /// reference inputs themselves: the Hubbard atom (two flavours, the
    /// nQIST order, orders 1 and 2) and the e_g metal bath (four
    /// flavours, the orbitals coupled by the hybridization, the reference
    /// flavour order `(orbital, spin)` permuted into the nQIST order
    /// `(spin, orbital)`, order 1). Measured: `G` within `2.1e-11`,
    /// `pp_mu` within `1.0e-11`.
    #[test]
    fn solver_xca_reproduces_xca_dlr_on_the_reference_cases() -> Result<(), String> {
        check_reference_cases(
            &[
                ("hubbard", "beta50", vec![0, 1], 50.0, 1000),
                ("eg_metal", "beta8", vec![0, 2, 1, 3], 8.0, 250),
            ],
            &[1],
        )?;
        check_reference_cases(&[("hubbard", "beta50", vec![0, 1], 50.0, 1000)], &[2])
    }

    /// The e_g metal bath at order 2
    /// ([`solver_xca_reproduces_xca_dlr_on_the_reference_cases`]).
    #[test]
    #[ignore = "heavy: four flavours at order 2"]
    fn solver_xca_reproduces_xca_dlr_on_the_eg_metal_bath_at_order_2() -> Result<(), String> {
        check_reference_cases(&[("eg_metal", "beta8", vec![0, 2, 1, 3], 8.0, 250)], &[2])
    }
    /// A Holstein bath as nQIST stores it: the free Einstein mode of
    /// frequency `omega` scaled by the coupling `g`, coupled to `docc`
    /// ([`crate::boson`]). `set_boson_bath` halves the propagators.
    fn holstein_bath(
        hs: &HilbertSpace,
        nt: usize,
        ntau: usize,
        h: f64,
        beta: f64,
        omega: f64,
        g: f64,
    ) -> crate::nca::BosonBath {
        let mut d0 = crate::boson::green_from_eps_phonon(nt, ntau, beta, h, omega);
        crate::boson::scale_phonon(&mut d0, &vec![g; nt + 2]);
        let bcontour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let mut d0_cc = ContourGreen::new(&bcontour, Sign::Bose, Complex::ZERO);
        crate::boson::set_bwd_from_fwd_boson_mat(&mut d0_cc, &d0);
        crate::nca::BosonBath {
            d0,
            d0_cc,
            blocks: crate::boson::docc_blocks(hs),
        }
    }

    /// `Solver::Xca` with a Holstein bath against the native NCA+Holstein
    /// (order 1) and OCA+Holstein (order 2) on the dimer with the phonon
    /// mode `omega = 0.7`, `g = 0.5`: the Green's function, the density
    /// matrix and `pp_mu`.
    #[test]
    fn solver_xca_matches_the_native_holstein_nca_and_oca() {
        let (nt, ntau, beta, h, kt) = (4, 256, 8.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        for order in [1, 2] {
            let bath = holstein_bath(&hs, nt, ntau, h, beta, 0.7, 0.5);
            let mut native_solver = ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Family::Ppsc,
                order,
                hs.clone(),
                ham.clone(),
            );
            native_solver.set_boson_bath(Some(bath));
            native_solver.solve_atomic();
            let pp_ints = get_pp_ints(&delta, &delta_cc, &native_solver);
            let verts = get_gf_verts(&native_solver);
            let (mut g_native, native_iterations) =
                iterate_native(&mut native_solver, &pp_ints, &verts);
            let (mu_native, rho_native) = (
                native_solver.pp_mu,
                native_solver.rho[0]
                    .iter()
                    .map(|r| r.raw().to_vec())
                    .collect::<Vec<_>>(),
            );
            let mut solver = ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Family::Xca,
                order,
                hs.clone(),
                ham.clone(),
            );
            solver.set_boson_bath(Some(holstein_bath(&hs, nt, ntau, h, beta, 0.7, 0.5)));
            solver.solve_atomic();
            let line = solver.pp_step(MATSUBARA, &pp_ints).unwrap();
            let g_xca = solver.get_spgf_mat(&verts, &pp_ints).remove(0);
            let rho_xca: Vec<Vec<Complex>> =
                solver.rho[0].iter().map(|r| r.raw().to_vec()).collect();
            let g_native = g_native.remove(0);
            // the self-energies of the two converged solutions, per sector
            let dev_sigma = native_solver
                .pp_sigma
                .iter()
                .zip(&solver.pp_sigma)
                .map(|(x, y)| {
                    (0..=ntau)
                        .map(|m| worst(x.mat.block(m), y.mat.block(m)))
                        .fold(0.0f64, f64::max)
                })
                .fold(0.0f64, f64::max);
            let dev_rho = rho_native
                .iter()
                .zip(&rho_xca)
                .map(|(a, b)| worst(a, b))
                .fold(0.0f64, f64::max);
            let (dev_g, dev_mu) = (worst(&g_native, &g_xca), (mu_native - solver.pp_mu).abs());
            eprintln!(
                "holstein, solver, order {order}: native {native_iterations} iterations; {line}; max |G_native - G_xca| = {dev_g:e}, max |Sigma_native - Sigma_xca| = {dev_sigma:e}, max |rho_native - rho_xca| = {dev_rho:e}, |pp_mu difference| = {dev_mu:e}"
            );
            assert!(dev_sigma <= 1e-6, "order {order}: Sigma {dev_sigma:e}");
            assert!(dev_g <= 1e-7, "order {order}: G {dev_g:e}");
            assert!(dev_rho <= 1e-7, "order {order}: rho {dev_rho:e}");
            assert!(dev_mu <= 1e-8, "order {order}: pp_mu {dev_mu:e}");
        }
    }

    /// The one-time correlator of the fundamental operators through the
    /// operator strings is minus the single-particle Green's function
    /// (the physical `<T c c^dag>` against nQIST's `G = -<T c c^dag>`),
    /// and the default set is made of the same correlators.
    #[test]
    fn correlator_of_the_fundamental_operators_is_minus_the_greens_function() {
        let (nt, ntau, beta, h, kt) = (4, 128, 8.0, 0.02, 5);
        let (hs, ham, delta, delta_cc) = dimer(nt, ntau, beta, h);
        let mut solver = ImpuritySolver::with_solver(
            nt,
            ntau,
            beta,
            h,
            kt,
            Family::Xca,
            2,
            hs.clone(),
            ham.clone(),
        );
        solver.solve_atomic();
        let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
        let verts = get_gf_verts(&solver);
        let _ = solver.pp_step(MATSUBARA, &pp_ints).unwrap();
        let g = solver.get_spgf_mat(&verts, &pp_ints);
        let mut worst = 0.0f64;
        for (vi, vert) in verts.iter().enumerate() {
            // the vertex indices are the operator indices of `hs.ops`
            // (annihilation operators first), the strings take modes
            let (mode_ann, mode_cre) = (vert.op_ann_fl, vert.op_cre_fl - 2 * hs.norb);
            assert!(mode_ann < 2 * hs.norb && mode_cre < 2 * hs.norb);
            let c = Operator::from_terms(&hs, &[(Complex::ONE, vec![(mode_ann, false)])]).unwrap();
            let cdag =
                Operator::from_terms(&hs, &[(Complex::ONE, vec![(mode_cre, true)])]).unwrap();
            let corr = solver.get_correlator(&[&c], &[&cdag]).unwrap();
            for m in 0..=ntau {
                worst = worst.max((corr[m][0] + g[vi][m]).abs());
            }
        }
        eprintln!("correlator of (c, c^dag) against -G: max deviation {worst:e}");
        assert!(
            worst == 0.0,
            "the correlator of (c, c^dag) is not -G: {worst:e}"
        );
        // the default set: the names, one column per pair, the spin
        // correlator of the set equals the one asked for explicitly
        let set = solver.get_default_correlators().unwrap();
        assert_eq!(
            set.iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            vec!["Sz-Sz", "S+-S-", "n-n"]
        );
        let (sz, sp, sm) = (
            Operator::spin_z(&hs).unwrap(),
            Operator::spin_flip(&hs, false).unwrap(),
            Operator::spin_flip(&hs, true).unwrap(),
        );
        let explicit = solver.get_correlator(&[&sz, &sp], &[&sz, &sm]).unwrap();
        let mut worst = 0.0f64;
        for m in 0..=ntau {
            worst = worst.max((set[0].1[m] - explicit[m][0]).abs());
            worst = worst.max((set[1].1[m] - explicit[m][3]).abs());
        }
        eprintln!("the default set against the explicit correlators: max deviation {worst:e}");
        assert!(
            worst == 0.0,
            "the default set deviates from the explicit correlators: {worst:e}"
        );
    }

    /// The spin correlators `[S_z, S_+] (tau) x [S_z, S_-] (0)` of the
    /// Hubbard atom reference case of TRIQS/xca
    /// (`data/triqs_xca/hubbard/beta50`: `U = 4` at half filling, two bath
    /// levels `+-1` of coupling 1) through `Solver::Xca` and the operator
    /// strings: the physical `<T O O>` against minus the reference node
    /// values (interpolated to the grid with the same basis) and against
    /// the exact solution, where the error falls with the order.
    #[test]
    fn spin_correlator_matches_triqs_xca_and_ed() {
        let dir = crate::xca_dlr::testdata::dir("hubbard", "beta50");
        // the basis of the reference: Lambda = beta w_max = 1000, r = 50
        let (beta, w_max, eps, ntau, nt, h, kt) = (50.0, 20.0, 1e-10, 1024, 4, 0.02, 5);
        let hs = build(1, SectorClass::SpinResolved);
        // H = U n_up n_dn - (U/2) N, the half-filled Hubbard atom
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: vec![4.0; nt + 2],
            eps_up: vec![0.0; nt + 2],
            eps_do: vec![0.0; nt + 2],
        };
        let (poles, coeffs) = crate::xca_dlr::testdata::read_hybridization(&dir, 2);
        let contour = Contour::new(nt as i64, ntau as i64, 1, 1, h * nt as f64, beta);
        let delta_of = |mirror: bool, sign: f64| -> ContourGreen {
            let vals: Vec<f64> = (0..=ntau)
                .map(|m| {
                    let t = beta * if mirror { (ntau - m) as f64 } else { m as f64 } / ntau as f64;
                    sign * coeffs
                        .iter()
                        .zip(&poles)
                        .map(|(c, &w)| c[0].re * kernel(t / beta, w * beta))
                        .sum::<f64>()
                })
                .collect();
            green(&contour, &vals)
        };
        let (delta, delta_cc) = (delta_of(false, 1.0), delta_of(true, -1.0));
        let (sz, sp, sm) = (
            Operator::spin_z(&hs).unwrap(),
            Operator::spin_flip(&hs, false).unwrap(),
            Operator::spin_flip(&hs, true).unwrap(),
        );
        let itops = ImTimeOps::new(beta, beta * w_max, eps);
        let taus_dense: Vec<f64> = crate::xca_dlr::testdata::read_real(&dir, "tau_dense.txt")
            .iter()
            .map(|row| row[0])
            .collect();
        let exact: Vec<f64> =
            crate::xca_dlr::testdata::read_real(&dir.join("corr").join("ed"), "corr_tau_dense.txt")
                .iter()
                .flatten()
                .copied()
                .collect();
        let taus: Vec<f64> = (0..=ntau).map(|m| beta * m as f64 / ntau as f64).collect();
        let mut err_previous = f64::INFINITY;
        for order in [1, 2] {
            let mut solver = ImpuritySolver::with_solver(
                nt,
                ntau,
                beta,
                h,
                kt,
                Family::Xca,
                order,
                hs.clone(),
                ham.clone(),
            );
            solver.xca_w_max = w_max;
            solver.solve_atomic();
            let pp_ints = get_pp_ints(&delta, &delta_cc, &solver);
            let _ = solver.pp_step(MATSUBARA, &pp_ints).unwrap();
            let corr = solver.get_correlator(&[&sz, &sp], &[&sz, &sm]).unwrap();
            // against TRIQS/xca: the reference node values on the grid
            let want: Vec<Complex> = crate::xca_dlr::testdata::read_real(
                &dir.join("corr").join("sc"),
                &format!("corr_cum_m{order}.txt"),
            )
            .iter()
            .flatten()
            .map(|&x| Complex::new(x, 0.0))
            .collect();
            let (r, scale) = (itops.r, want.iter().map(|z| z.abs()).fold(0.0f64, f64::max));
            assert_eq!(want.len(), r * 4);
            let mut coefs = vec![Complex::ZERO; r * 4];
            itops.vals2coefs_columns_into(&want, 4, &mut coefs);
            let mut row = vec![Complex::ZERO; 4];
            let mut dev = 0.0f64;
            for m in 0..=ntau {
                itops.coefs2eval_columns_into(&coefs, 4, taus[m], &mut row);
                for q in 0..4 {
                    dev = dev.max((corr[m][q] + row[q]).abs());
                }
            }
            // against the exact solution on the dense grid
            let mut coefs = vec![Complex::ZERO; r * 4];
            for q in 0..4 {
                let column: Vec<Complex> = corr.iter().map(|row| row[q]).collect();
                coefs[q..r * 4]
                    .iter_mut()
                    .step_by(4)
                    .zip(itops.fit_coefs(&taus, &column).unwrap())
                    .for_each(|(c, x)| *c = x);
            }
            let mut err = 0.0f64;
            for (t, &tau) in taus_dense.iter().enumerate() {
                let basis = itops.basis(tau);
                for q in 0..4 {
                    let value: Complex = (0..r).map(|k| basis[k] * coefs[k * 4 + q]).sum();
                    err = err.max((value - exact[t * 4 + q]).abs());
                }
            }
            eprintln!(
                "spin correlator, order {order}: against TRIQS/xca {dev:.3e} (relative {:.3e}); max |<T O O> - exact| on the dense grid {err:.6e}",
                dev / scale
            );
            assert!(
                dev <= 1e-8 * scale,
                "order {order}: the spin correlator deviates from TRIQS/xca by {dev:.3e}"
            );
            assert!(
                err < err_previous,
                "the error against the exact correlator does not fall at order {order}: {err:e} after {err_previous:e}"
            );
            // measured 9.077e-2 and 3.980e-2 (the values of `xca_dlr` itself)
            assert!(err <= [9.1e-2, 4.0e-2][order - 1], "order {order}: {err:e}");
            err_previous = err;
        }
    }
}
