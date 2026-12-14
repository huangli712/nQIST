// Project : nQIST
// File    : src/xca/sectors.rs
// Purpose : Fock-space blocks, block-sparse fundamental operators, atomic propagator

//! The Fock space of the impurity split into symmetry blocks, the
//! fundamental operators in block-sparse form, and the atomic
//! pseudo-particle propagator.
//!
//! The blocks play the role of the subspaces of TRIQS/xca's `atom_diag`:
//! every fundamental operator maps each block into at most one other
//! block, so the pseudo-particle propagator and its self-energy stay
//! block diagonal. A hybridization line annihilates and creates flavours
//! of one class, so every skeleton diagram conserves the particle numbers
//! `N_S = sum_{a in S} c^dag_a c_a` of the flavour classes `S`, and the
//! blocks are their joint eigenspaces. As in TRIQS/xca every matrix lives
//! in the Fock basis of the blocks, not in the eigenbasis of the
//! Hamiltonian. The local Hamiltonian must be Hermitian.

use kadanoffbaym::complex::Complex;

use super::imtime::ImTimeOps;

/// A dense block of a block-sparse operator: the `rows x cols` matrix
/// (row-major) mapping a source block into the block `dst`.
#[derive(Clone, Debug, PartialEq)]
pub struct OpBlock {
    pub dst: usize,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Complex>,
}

/// A block-sparse operator on the Fock space: for every source block the
/// block acting on it, or `None` where the operator vanishes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockOp {
    pub blocks: Vec<Option<OpBlock>>,
}

impl BlockOp {
    /// The block acting on the source block `b`, if any.
    pub fn block(&self, b: usize) -> Option<&OpBlock> {
        self.blocks[b].as_ref()
    }

    /// The destination block when acting on the source block `b`, or
    /// `None` if the operator vanishes there.
    pub fn dst(&self, b: usize) -> Option<usize> {
        self.blocks[b].as_ref().map(|blk| blk.dst)
    }

    /// The operator assembled into the full Fock space (`dim x dim`,
    /// row-major).
    pub fn assembled(&self, fock: &FockSpace) -> Vec<Complex> {
        let dim = fock.dim;
        let mut out = vec![Complex::ZERO; dim * dim];
        for (src, blk) in self.blocks.iter().enumerate() {
            if let Some(blk) = blk {
                for (i, &row) in fock.blocks[blk.dst].iter().enumerate() {
                    for (j, &col) in fock.blocks[src].iter().enumerate() {
                        out[row * dim + col] = blk.data[i * blk.cols + j];
                    }
                }
            }
        }
        out
    }

    /// The linear combination `sum_k w_k op_k` of operators with the same
    /// block structure. Weights below `tol` times the largest weight are
    /// treated as zero.
    pub fn linear_combination(terms: &[(Complex, &BlockOp)], tol: f64) -> Result<BlockOp, String> {
        let n_blocks = terms
            .first()
            .ok_or_else(|| "empty linear combination of operators".to_string())?
            .1
            .blocks
            .len();
        let wmax = terms.iter().map(|(w, _)| w.abs()).fold(0.0, f64::max);
        let mut out = BlockOp {
            blocks: Vec::with_capacity(n_blocks),
        };
        for b in 0..n_blocks {
            let active: Vec<(Complex, &OpBlock)> = terms
                .iter()
                .filter_map(|(w, op)| op.blocks[b].as_ref().map(|blk| (*w, blk)))
                .filter(|(w, _)| w.abs() > tol * wmax)
                .collect();
            match active.first() {
                None => out.blocks.push(None),
                Some((_, first)) => {
                    if active.iter().any(|(_, blk)| blk.dst != first.dst) {
                        return Err(format!(
                            "the operator maps block {b} into more than one block"
                        ));
                    }
                    let mut data = vec![Complex::ZERO; first.data.len()];
                    for (w, blk) in &active {
                        for (x, y) in data.iter_mut().zip(&blk.data) {
                            *x += *w * *y;
                        }
                    }
                    out.blocks.push(Some(OpBlock {
                        dst: first.dst,
                        rows: first.rows,
                        cols: first.cols,
                        data,
                    }));
                }
            }
        }
        Ok(out)
    }
}

/// The adjoint `O^+`: every block is conjugate-transposed and maps its
/// destination back to its source.
/// The block-sparse form of a Fock-basis operator (`dim x dim`, row-major)
/// for a block structure: every block must be mapped into at most one
/// block.
fn block_sparse(
    mat: &[Complex],
    dim: usize,
    blocks: &[Vec<usize>],
    block_of: &[usize],
) -> Result<BlockOp, String> {
    let mut op = BlockOp {
        blocks: Vec::with_capacity(blocks.len()),
    };
    for states in blocks {
        let cols = states.len();
        // (row state, column index, value) of the non-zero entries
        let mut entries = Vec::new();
        for (jc, &col) in states.iter().enumerate() {
            for row in 0..dim {
                let v = mat[row * dim + col];
                if v != Complex::ZERO {
                    entries.push((row, jc, v));
                }
            }
        }
        match entries.first() {
            None => op.blocks.push(None),
            Some(&(row0, _, _)) => {
                let dst = block_of[row0];
                let rows = blocks[dst].len();
                let mut data = vec![Complex::ZERO; rows * cols];
                for &(row, jc, v) in &entries {
                    if block_of[row] != dst {
                        return Err(format!(
                            "an operator maps the block of state {row0} into several blocks"
                        ));
                    }
                    data[blocks[dst]
                        .iter()
                        .position(|&s| s == row)
                        .expect("row state lies in its block")
                        * cols
                        + jc] = v;
                }
                op.blocks.push(Some(OpBlock {
                    dst,
                    rows,
                    cols,
                    data,
                }));
            }
        }
    }
    Ok(op)
}

fn adjoint(op: &BlockOp) -> BlockOp {
    let mut out = BlockOp {
        blocks: vec![None; op.blocks.len()],
    };
    for (src, blk) in op.blocks.iter().enumerate() {
        if let Some(blk) = blk {
            let mut data = vec![Complex::ZERO; blk.data.len()];
            for i in 0..blk.rows {
                for j in 0..blk.cols {
                    data[j * blk.rows + i] = blk.data[i * blk.cols + j].conj();
                }
            }
            out.blocks[blk.dst] = Some(OpBlock {
                dst: src,
                rows: blk.cols,
                cols: blk.rows,
                data,
            });
        }
    }
    out
}

/// The Fock space of `n` fermionic flavours with its block structure and
/// the fundamental operators.
pub struct FockSpace {
    /// Number of fundamental operators (flavours).
    pub n: usize,
    /// Fock-space dimension `2^n`.
    pub dim: usize,
    /// The class of every flavour: flavours that the hybridization
    /// couples form one class.
    pub classes: Vec<usize>,
    /// The Fock basis states of every block: the joint eigenspaces of the
    /// particle numbers of the flavour classes, ordered by their smallest
    /// state.
    pub blocks: Vec<Vec<usize>>,
    /// The block of every Fock state.
    block_of: Vec<usize>,
    /// The annihilation operators `c_a`, one per flavour.
    pub c: Vec<BlockOp>,
    /// The creation operators `c^dag_a`.
    pub cdag: Vec<BlockOp>,
}

impl FockSpace {
    /// From the Hermitian Fock-basis matrix of the local Hamiltonian
    /// (`dim x dim`, row-major), the Fock-basis matrices of the
    /// annihilation operators `c_a`, one per flavour, and the class label
    /// of every flavour (see [`super::hyb::flavour_classes`]).
    pub fn new(
        h_loc: &[Complex],
        c_mats: &[Vec<Complex>],
        classes: &[usize],
    ) -> Result<FockSpace, String> {
        let n = c_mats.len();
        let dim = 1usize << n;
        if h_loc.len() != dim * dim || c_mats.iter().any(|c| c.len() != dim * dim) {
            return Err(format!(
                "inconsistent dimensions: {} Hamiltonian entries for {} flavours",
                h_loc.len(),
                n
            ));
        }
        if classes.len() != n {
            return Err(format!("{} class labels for {} flavours", classes.len(), n));
        }
        let h_scale = h_loc.iter().map(|z| z.abs()).fold(0.0, f64::max);
        for i in 0..dim {
            for j in 0..i {
                if (h_loc[i * dim + j] - h_loc[j * dim + i].conj()).abs() > 1e-12 * h_scale.max(1.0)
                {
                    return Err("the local Hamiltonian must be Hermitian".to_string());
                }
            }
        }
        // Particle numbers of the classes, `N_S = sum_{a in S} c^dag_a c_a`,
        // diagonal in the Fock basis.
        let n_classes = classes.iter().max().map_or(0, |&q| q + 1);
        let mut numbers = vec![vec![0usize; n_classes]; dim];
        for s in 0..dim {
            for q in 0..n_classes {
                let mut v = 0.0;
                for a in 0..n {
                    if classes[a] == q {
                        for i in 0..dim {
                            v += (c_mats[a][i * dim + s] * c_mats[a][i * dim + s].conj()).re;
                        }
                    }
                }
                if v < -1e-12 || (v - v.round()).abs() > 1e-12 {
                    return Err(format!(
                        "the particle number of flavour class {q} is not a non-negative integer on Fock state {s}"
                    ));
                }
                numbers[s][q] = v.round() as usize;
            }
        }
        let mut blocks: Vec<Vec<usize>> = Vec::new();
        let mut block_of = vec![0; dim];
        for s in 0..dim {
            match blocks
                .iter()
                .position(|states| numbers[states[0]] == numbers[s])
            {
                Some(b) => {
                    blocks[b].push(s);
                    block_of[s] = b;
                }
                None => {
                    block_of[s] = blocks.len();
                    blocks.push(vec![s]);
                }
            }
        }
        // The Hamiltonian must conserve the particle numbers of the classes.
        for i in 0..dim {
            for j in 0..dim {
                if block_of[i] != block_of[j] && h_loc[i * dim + j] != Complex::ZERO {
                    return Err(
                        "the local Hamiltonian does not conserve the particle numbers of the flavour classes"
                            .to_string(),
                    );
                }
            }
        }
        let c: Vec<BlockOp> = c_mats
            .iter()
            .map(|mat| block_sparse(mat, dim, &blocks, &block_of))
            .collect::<Result<_, _>>()?;
        let cdag = c.iter().map(adjoint).collect();
        Ok(FockSpace {
            n,
            dim,
            classes: classes.to_vec(),
            blocks,
            block_of,
            c,
            cdag,
        })
    }

    /// The number of blocks.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The block containing the Fock state `state`.
    pub fn block_index(&self, state: usize) -> usize {
        self.block_of[state]
    }

    /// A real matrix as a complex one.
    pub fn to_complex(real: &[f64]) -> Vec<Complex> {
        real.iter().map(|&x| Complex::new(x, 0.0)).collect()
    }

    /// The block-sparse form of a Fock-basis operator (`dim x dim`,
    /// row-major), the fundamental operators as well as composed ones such
    /// as `n_a` or `c^dag_a c_b`: every block must be mapped into at most
    /// one block.
    pub fn block_sparse_operator(&self, matrix: &[Complex]) -> Result<BlockOp, String> {
        if matrix.len() != self.dim * self.dim {
            return Err(format!(
                "{} entries for a {} x {} operator",
                matrix.len(),
                self.dim,
                self.dim
            ));
        }
        block_sparse(matrix, self.dim, &self.blocks, &self.block_of)
    }

    /// The local Hamiltonian restricted to block `b` (`d x d`, row-major).
    pub fn block_hamiltonian(&self, h_loc: &[Complex], b: usize) -> Vec<Complex> {
        let states = &self.blocks[b];
        let d = states.len();
        let mut h = vec![Complex::ZERO; d * d];
        for (i, &row) in states.iter().enumerate() {
            for (j, &col) in states.iter().enumerate() {
                h[i * d + j] = h_loc[row * self.dim + col];
            }
        }
        h
    }

    /// The occupation numbers `n_a(s) = <s| c^dag_a c_a |s>` of every Fock
    /// state: the squared column norms of the annihilation operator.
    pub fn occupation(&self, a: usize) -> Vec<f64> {
        let mut n = vec![0.0; self.dim];
        for (b, blk) in self.c[a].blocks.iter().enumerate() {
            if let Some(blk) = blk {
                for (j, &s) in self.blocks[b].iter().enumerate() {
                    n[s] = (0..blk.rows)
                        .map(|i| blk.data[i * blk.cols + j].abs_sqr())
                        .sum();
                }
            }
        }
        n
    }

    /// The block-sparse form of a Fock-basis matrix (`dim x dim`,
    /// row-major) that preserves the blocks.
    pub fn block_diagonal_operator(&self, matrix: &[Complex]) -> Result<BlockOp, String> {
        if matrix.len() != self.dim * self.dim {
            return Err(format!(
                "a Fock-basis matrix needs dim x dim = {} entries, got {}",
                self.dim * self.dim,
                matrix.len()
            ));
        }
        for i in 0..self.dim {
            for j in 0..self.dim {
                if self.block_of[i] != self.block_of[j] && matrix[i * self.dim + j] != Complex::ZERO
                {
                    return Err(format!(
                        "the matrix connects the Fock states {i} and {j} of different blocks"
                    ));
                }
            }
        }
        let mut op = BlockOp {
            blocks: Vec::with_capacity(self.blocks.len()),
        };
        for (b, states) in self.blocks.iter().enumerate() {
            let d = states.len();
            let mut data = vec![Complex::ZERO; d * d];
            for (i, &si) in states.iter().enumerate() {
                for (j, &sj) in states.iter().enumerate() {
                    data[i * d + j] = matrix[si * self.dim + sj];
                }
            }
            op.blocks.push(Some(OpBlock {
                dst: b,
                rows: d,
                cols: d,
                data,
            }));
        }
        Ok(op)
    }

    /// The operator that is diagonal in the Fock basis with the entries
    /// `weight(s)`.
    pub fn diagonal(&self, weight: impl Fn(usize) -> f64) -> BlockOp {
        let mut op = BlockOp {
            blocks: Vec::with_capacity(self.blocks.len()),
        };
        for (b, states) in self.blocks.iter().enumerate() {
            let d = states.len();
            let mut data = vec![Complex::ZERO; d * d];
            for (i, &s) in states.iter().enumerate() {
                data[i * d + i] = Complex::new(weight(s), 0.0);
            }
            op.blocks.push(Some(OpBlock {
                dst: b,
                rows: d,
                cols: d,
                data,
            }));
        }
        op
    }
}

/// Root of the union-find tree containing `i`, with path compression.
pub(super) fn find(parent: &mut [usize], i: usize) -> usize {
    let mut i = i;
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Merges the trees of `a` and `b`; reports whether they were distinct.
pub(super) fn union(parent: &mut [usize], a: usize, b: usize) -> bool {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra == rb {
        return false;
    }
    parent[rb] = ra;
    true
}

/// Eigen-decomposition of a real symmetric matrix (`n x n`, row-major):
/// the eigenvalues ascending and the eigenvectors as the columns of an
/// orthogonal matrix, by cyclic Jacobi rotations.
fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v: Vec<f64> = (0..n * n)
        .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
        .collect();
    let scale = a.iter().fold(0.0, |s: f64, &x| s.max(x.abs())).max(1e-300);
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .map(|p| (p + 1..n).map(|q| m[p * n + q] * m[p * n + q]).sum::<f64>())
            .sum();
        if off.sqrt() <= 1e-15 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let (app, aqq, apq) = (m[p * n + p], m[q * n + q], m[p * n + q]);
                if apq == 0.0 {
                    continue;
                }
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    1.0 / (theta - (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    if k != p && k != q {
                        let (mkp, mkq) = (m[k * n + p], m[k * n + q]);
                        m[k * n + p] = c * mkp - s * mkq;
                        m[p * n + k] = m[k * n + p];
                        m[k * n + q] = s * mkp + c * mkq;
                        m[q * n + k] = m[k * n + q];
                    }
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
                m[p * n + p] = app - t * apq;
                m[q * n + q] = aqq + t * apq;
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m[i * n + i].total_cmp(&m[j * n + j]));
    let e: Vec<f64> = order.iter().map(|&i| m[i * n + i]).collect();
    let vs: &[f64] = &v;
    let u: Vec<f64> = (0..n)
        .flat_map(|i| order.iter().map(move |&k| vs[i * n + k]))
        .collect();
    (e, u)
}

/// Eigen-decomposition of a Hermitian matrix (`n x n`, row-major): the
/// eigenvalues ascending and the eigenvectors as the columns of a unitary
/// matrix, by cyclic Jacobi rotations: a phase that makes the pivot real,
/// then the rotation of [`symmetric_eigen`]. A real matrix takes the real
/// path.
fn hermitian_eigen(a: &[Complex], n: usize) -> (Vec<f64>, Vec<Complex>) {
    if a.iter().all(|z| z.im == 0.0) {
        let real: Vec<f64> = a.iter().map(|z| z.re).collect();
        let (e, u) = symmetric_eigen(&real, n);
        return (e, FockSpace::to_complex(&u));
    }
    let mut m = a.to_vec();
    let mut v: Vec<Complex> = (0..n * n)
        .map(|k| {
            if k / n == k % n {
                Complex::ONE
            } else {
                Complex::ZERO
            }
        })
        .collect();
    let scale = a.iter().map(|z| z.abs()).fold(0.0, f64::max).max(1e-300);
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .map(|p| (p + 1..n).map(|q| m[p * n + q].abs_sqr()).sum::<f64>())
            .sum();
        if off.sqrt() <= 1e-15 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let (app, aqq, apq) = (m[p * n + p].re, m[q * n + q].re, m[p * n + q]);
                let rho = apq.abs();
                if rho == 0.0 {
                    continue;
                }
                // e^{i arg(apq)} makes the pivot `rho` (real); then the real rotation
                let phase = Complex::new(apq.re / rho, apq.im / rho);
                let theta = (aqq - app) / (2.0 * rho);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    1.0 / (theta - (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    if k != p && k != q {
                        // columns p and q of row k; the Hermitian counterparts follow
                        let (mkp, mkq) = (m[k * n + p], m[k * n + q]);
                        let cp = phase * mkp * c - mkq * s;
                        let cq = phase * mkp * s + mkq * c;
                        m[k * n + p] = cp;
                        m[p * n + k] = cp.conj();
                        m[k * n + q] = cq;
                        m[q * n + k] = cq.conj();
                    }
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = phase * vkp * c - vkq * s;
                    v[k * n + q] = phase * vkp * s + vkq * c;
                }
                m[p * n + p] = Complex::new(app - t * rho, 0.0);
                m[q * n + q] = Complex::new(aqq + t * rho, 0.0);
                m[p * n + q] = Complex::ZERO;
                m[q * n + p] = Complex::ZERO;
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m[i * n + i].re.total_cmp(&m[j * n + j].re));
    let e: Vec<f64> = order.iter().map(|&i| m[i * n + i].re).collect();
    let vs: &[Complex] = &v;
    let u: Vec<Complex> = (0..n)
        .flat_map(|i| order.iter().map(move |&k| vs[i * n + k]))
        .collect();
    (e, u)
}

/// A block-diagonal matrix-valued function on the DLR nodes, or its DLR
/// coefficients: per block `r x d x d` entries `(t, i, j)`, row-major.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ppgf {
    /// Number of nodes (or coefficients).
    pub r: usize,
    /// The data of every block.
    pub blocks: Vec<Vec<Complex>>,
}

impl Ppgf {
    /// Zero, for the block structure of `fock`.
    pub fn zeros(fock: &FockSpace, r: usize) -> Ppgf {
        Ppgf {
            r,
            blocks: fock
                .blocks
                .iter()
                .map(|states| vec![Complex::ZERO; r * states.len() * states.len()])
                .collect(),
        }
    }

    /// Assembled into the full Fock space: `r * dim * dim` entries
    /// `(t, i, j)`.
    pub fn assembled(&self, fock: &FockSpace) -> Vec<Complex> {
        let (dim, r) = (fock.dim, self.r);
        let mut out = vec![Complex::ZERO; r * dim * dim];
        for (b, states) in fock.blocks.iter().enumerate() {
            let d = states.len();
            for t in 0..r {
                for (i, &row) in states.iter().enumerate() {
                    for (j, &col) in states.iter().enumerate() {
                        out[(t * dim + row) * dim + col] = self.blocks[b][(t * d + i) * d + j];
                    }
                }
            }
        }
        out
    }

    /// `max |entry|`.
    pub fn max_abs(&self) -> f64 {
        self.blocks
            .iter()
            .flatten()
            .map(|z| z.abs())
            .fold(0.0, f64::max)
    }

    /// `max |self - other|`.
    pub fn max_abs_diff(&self, other: &Ppgf) -> f64 {
        self.blocks
            .iter()
            .flatten()
            .zip(other.blocks.iter().flatten())
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0, f64::max)
    }

    /// `self += a x`.
    pub fn axpy(&mut self, a: Complex, x: &Ppgf) {
        for (s, xb) in self.blocks.iter_mut().zip(&x.blocks) {
            for (s, xv) in s.iter_mut().zip(xb) {
                *s += a * *xv;
            }
        }
    }

    /// `a self`.
    pub fn scaled(&self, a: Complex) -> Ppgf {
        Ppgf {
            r: self.r,
            blocks: self
                .blocks
                .iter()
                .map(|blk| blk.iter().map(|z| a * *z).collect())
                .collect(),
        }
    }
}

/// The atomic limit: per block the energies (relative to the ground-state
/// energy `e0`, ascending) and the eigenvectors of the local Hamiltonian
/// in the columns of a unitary matrix (`d x d`, row-major);
/// `eta0 = -log(Z0)/beta` with `Z0 = sum exp(-beta E)`.
pub struct AtomicLimit {
    pub e0: f64,
    pub eta0: f64,
    pub spectra: Vec<(Vec<f64>, Vec<Complex>)>,
}

/// The atomic propagator on the nodes,
/// `G0_b(tau) = -exp(-(H_b - E0 - eta0) tau)` per block (TRIQS/xca
/// `atomic_pseudo_particle_greens_function`).
pub fn atomic_ppgf(fock: &FockSpace, h_loc: &[Complex], itops: &ImTimeOps) -> (Ppgf, AtomicLimit) {
    let spectra: Vec<(Vec<f64>, Vec<Complex>)> = (0..fock.n_blocks())
        .map(|b| hermitian_eigen(&fock.block_hamiltonian(h_loc, b), fock.blocks[b].len()))
        .collect();
    let e0 = spectra
        .iter()
        .map(|(e, _)| e[0])
        .fold(f64::INFINITY, f64::min);
    let beta = itops.beta;
    let z0: f64 = spectra
        .iter()
        .map(|(e, _)| e.iter().map(|&x| (-(x - e0) * beta).exp()).sum::<f64>())
        .sum();
    let eta0 = -z0.ln() / beta;
    let mut g0 = Ppgf::zeros(fock, itops.r);
    for (b, (e, u)) in spectra.iter().enumerate() {
        let d = e.len();
        for (t, &tau) in itops.tau.iter().enumerate() {
            let w: Vec<f64> = e.iter().map(|&x| -(-(x - e0 - eta0) * tau).exp()).collect();
            // G0 = U diag(w) U^+
            let g = &mut g0.blocks[b][t * d * d..(t + 1) * d * d];
            for i in 0..d {
                for j in 0..d {
                    let mut s = Complex::ZERO;
                    for k in 0..d {
                        s += u[i * d + k] * u[j * d + k].conj() * w[k];
                    }
                    g[i * d + j] = s;
                }
            }
        }
    }
    (g0, AtomicLimit { e0, eta0, spectra })
}

#[cfg(test)]
#[path = "../../tests/units/xca/sectors_tests.rs"]
mod tests;
