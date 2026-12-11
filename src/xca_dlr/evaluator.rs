// Project : nQIST
// File    : src/xca_dlr/evaluator.rs
// Purpose : block-sparse evaluation of the skeleton diagrams on the DLR grid

//! Evaluation of the skeleton hybridization diagrams in block-sparse
//! storage (TRIQS/xca `block_sparse_backbone.cpp`): for a topology and a
//! backbone, a chain of vertex multiplications and edge convolutions
//! along the pseudo-particle propagator. Every function lives on the DLR
//! nodes; an edge convolution converts its operands to DLR coefficients
//! and returns node values again.
//!
//! There are no symmetry sets here: every flavour has its own operators,
//! and the barred operators of the interior lines contract the
//! hybridization coefficients over the flavours coupled to them (one
//! class, see [`super::hyb::flavour_classes`]).
//!
//! The raw results of [`Evaluator::self_energy_topology`] and
//! [`Evaluator::green_function_topology`] exclude the pairing sign; the
//! order-`m` increments carry the prefactors of TRIQS/xca,
//! `sum_topologies (-1) sign raw` for the self-energy and
//! `sum_topologies (-1)^m sign raw` for the Green's function.

use kadanoffbaym::complex::Complex;

use super::backbone::Backbone;
use super::boson::{BosonBath, vertex_block};
use super::hyb::{COUPLING_TOL, Hybridization, flavour_classes};
use super::imtime::ImTimeOps;
use super::sectors::{BlockOp, FockSpace, OpBlock, Ppgf};
use super::topology::{Topology, connected_topologies};

/// Marker of a missing block in a block path.
const NONE: usize = usize::MAX;

/// Index of the entry `(t, i, j)` of a buffer with `nmax` rows per node.
fn at(nmax: usize, t: usize, i: usize, j: usize) -> usize {
    (t * nmax + i) * nmax + j
}

/// Scales the region `rows x cols` of a buffer by the node values `k`:
/// `buf[t, i, j] <- k[t] buf[t, i, j]`.
fn scale_rows(buf: &mut [Complex], nmax: usize, r: usize, rows: usize, cols: usize, k: &[f64]) {
    for t in 0..r {
        for i in 0..rows {
            for j in 0..cols {
                let x = at(nmax, t, i, j);
                buf[x] = buf[x] * k[t];
            }
        }
    }
}

/// The region `rows x cols` of a buffer, packed `(t, i, j)` and scaled.
fn pack(
    buf: &[Complex],
    nmax: usize,
    r: usize,
    rows: usize,
    cols: usize,
    factor: Complex,
) -> Vec<Complex> {
    let mut out = Vec::with_capacity(r * rows * cols);
    for t in 0..r {
        for i in 0..rows {
            for j in 0..cols {
                out.push(factor * buf[at(nmax, t, i, j)]);
            }
        }
    }
    out
}

/// Reflects the region `rows x cols` of a buffer on the nodes:
/// `f(tau) <- f(beta - tau)`.
fn reflect_region(itops: &ImTimeOps, buf: &mut [Complex], nmax: usize, rows: usize, cols: usize) {
    let r = itops.r;
    let mut col = vec![Complex::ZERO; r];
    for i in 0..rows {
        for j in 0..cols {
            for t in 0..r {
                col[t] = buf[at(nmax, t, i, j)];
            }
            let reflected = itops.reflect(&col);
            for t in 0..r {
                buf[at(nmax, t, i, j)] = reflected[t];
            }
        }
    }
}

/// The block-sparse diagram evaluator of TRIQS/xca (`DiagramEvaluator`).
pub struct Evaluator<'a> {
    itops: &'a ImTimeOps,
    fock: &'a FockSpace,
    hyb: Hybridization,
    /// The flavours of every class.
    members: Vec<Vec<usize>>,
    /// Barred creation operators
    /// `f_dag_bars[lam][l] = sum_nu c_l[nu][lam] c^dag_nu`.
    f_dag_bars: Vec<Vec<BlockOp>>,
    /// Barred annihilation operators
    /// `f_bars_refl[nu][l] = -sum_lam c_l[nu][lam] c_lam`.
    f_bars_refl: Vec<Vec<BlockOp>>,
    /// The bosonic bath (a Holstein bath): its lines are the flavours
    /// `n..n + lines`, one coupling class each, attached to the vertex
    /// operator; they run forward only (every line is a channel).
    boson: Option<BosonBath>,
    /// Largest block dimension, the row and column stride of the buffers.
    nmax: usize,
    /// Chain buffer of the right half and of the self-energy, entries
    /// `(t, i, j)`.
    buf_t: Vec<Complex>,
    /// Chain buffer of the left half.
    buf_u: Vec<Complex>,
    /// Staging buffer.
    work: Vec<Complex>,
    /// Intermediate products of the join, `d x d`.
    tmp: Vec<Complex>,
    /// Edge propagator `G * kernels`, packed with `d x d` per node.
    gk: Vec<Complex>,
    /// Special-line buffers.
    tkaps: Vec<Complex>,
    tmu: Vec<Complex>,
    /// Packed operands of one matrix convolution, `r x nmax x nmax`.
    mat_f: Vec<Complex>,
    mat_g: Vec<Complex>,
    coef_f: Vec<Complex>,
    coef_g: Vec<Complex>,
    out: Vec<Complex>,
}

impl<'a> Evaluator<'a> {
    /// For the hybridization `sum_l c_l K(tau, om_l)`: the physical poles
    /// `om_l` and one `n x n` coefficient matrix per pole (row-major
    /// `(a, b)`).
    pub fn new(
        itops: &'a ImTimeOps,
        fock: &'a FockSpace,
        poles: &[f64],
        coeffs: &[Vec<Complex>],
    ) -> Result<Evaluator<'a>, String> {
        let n = fock.n;
        let classes = flavour_classes(n, coeffs, COUPLING_TOL);
        for a in 0..n {
            for b in 0..a {
                if classes[a] == classes[b] && fock.classes[a] != fock.classes[b] {
                    return Err(format!(
                        "flavours {a} and {b} are coupled by the hybridization but lie in different classes of the Fock space"
                    ));
                }
            }
        }
        let mut members: Vec<Vec<usize>> =
            vec![Vec::new(); classes.iter().max().map_or(0, |&q| q + 1)];
        for (a, &q) in classes.iter().enumerate() {
            members[q].push(a);
        }
        let mut f_dag_bars = Vec::with_capacity(n);
        let mut f_bars_refl = Vec::with_capacity(n);
        for lam in 0..n {
            let mut bars = Vec::with_capacity(poles.len());
            for c in coeffs {
                let terms: Vec<(Complex, &BlockOp)> =
                    (0..n).map(|nu| (c[nu * n + lam], &fock.cdag[nu])).collect();
                bars.push(BlockOp::linear_combination(&terms, COUPLING_TOL)?);
            }
            f_dag_bars.push(bars);
        }
        for nu in 0..n {
            let mut bars = Vec::with_capacity(poles.len());
            for c in coeffs {
                let terms: Vec<(Complex, &BlockOp)> =
                    (0..n).map(|lam| (-c[nu * n + lam], &fock.c[lam])).collect();
                bars.push(BlockOp::linear_combination(&terms, COUPLING_TOL)?);
            }
            f_bars_refl.push(bars);
        }
        let hyb = Hybridization::new(itops, poles, coeffs)?;
        let nmax = fock.blocks.iter().map(|b| b.len()).max().unwrap_or(0);
        let size = itops.r * nmax * nmax;
        Ok(Evaluator {
            itops,
            fock,
            hyb,
            members,
            f_dag_bars,
            f_bars_refl,
            boson: None,
            nmax,
            buf_t: vec![Complex::ZERO; size],
            buf_u: vec![Complex::ZERO; size],
            work: vec![Complex::ZERO; size],
            tmp: vec![Complex::ZERO; nmax * nmax],
            gk: Vec::new(),
            tkaps: Vec::new(),
            tmu: Vec::new(),
            mat_f: vec![Complex::ZERO; size],
            mat_g: vec![Complex::ZERO; size],
            coef_f: vec![Complex::ZERO; size],
            coef_g: vec![Complex::ZERO; size],
            out: vec![Complex::ZERO; size],
        })
    }

    /// The Fock space.
    pub fn fock(&self) -> &FockSpace {
        self.fock
    }

    /// Attach the bosonic bath: every line becomes a flavour of its own
    /// (a coupling class of its own) attached to the vertex. The vertex
    /// must map every block onto itself.
    pub fn set_boson_bath(&mut self, bath: BosonBath) -> Result<(), String> {
        let nb = self.fock.n_blocks();
        if bath.vertex.blocks.len() != nb
            || bath
                .vertex
                .blocks
                .iter()
                .enumerate()
                .any(|(b, blk)| blk.as_ref().is_some_and(|blk| blk.dst != b))
        {
            return Err("the bosonic vertex must be block-diagonal on the Fock space".to_string());
        }
        let n = self.fock.n;
        for j in 0..bath.lines.len() {
            self.members.push(vec![n + j]);
        }
        self.boson = Some(bath);
        Ok(())
    }

    /// The bosonic bath.
    pub fn boson_bath(&self) -> Option<&BosonBath> {
        self.boson.as_ref()
    }

    /// The bosonic line of the flavour `a`, if it is one.
    fn boson_line(&self, a: usize) -> Option<usize> {
        let bath = self.boson.as_ref()?;
        (a >= self.fock.n && a < self.fock.n + bath.lines.len()).then(|| a - self.fock.n)
    }

    /// The bosonic line of the coupling class `class`, if it is one.
    fn boson_class(&self, class: usize) -> Option<usize> {
        let lines = self.boson.as_ref().map_or(0, |b| b.lines.len());
        let first = self.members.len().checked_sub(lines)?;
        (class >= first).then(|| class - first)
    }

    /// `(line, pole)` of the pole `l` of the concatenated pole list when it
    /// is bosonic.
    fn boson_pole(&self, l: usize) -> Option<(usize, usize)> {
        let nf = self.hyb.poles.len();
        l.checked_sub(nf)
            .and_then(|l| self.boson.as_ref().map(|b| b.pole(l)))
    }

    /// The number of flavours with the bosonic lines.
    fn n_flavours(&self) -> usize {
        self.fock.n + self.boson.as_ref().map_or(0, |b| b.lines.len())
    }

    /// The poles of the hybridization followed by those of the bosonic lines.
    fn all_poles(&self) -> Vec<f64> {
        let mut poles = self.hyb.poles.clone();
        if let Some(bath) = &self.boson {
            poles.extend(bath.poles());
        }
        poles
    }

    /// Whether the interior line `i` of the backbone is consistent: a
    /// fermionic line carries a fermionic pole, a bosonic line a pole of
    /// its own and the forward direction (every bosonic line is a channel
    /// of its own, there is no backward partner).
    fn line_consistent(&self, bb: &Backbone, i: usize) -> bool {
        let Some(orb) = bb.orb[bb.topology[i].0] else {
            return false;
        };
        let l = bb.pole_inds[i - 1];
        match (self.boson_line(orb), self.boson_pole(l)) {
            (None, None) => true,
            (Some(j), Some((jl, _))) => j == jl && bb.fb[i] == 1,
            _ => false,
        }
    }

    /// Whether the backbone has a bosonic line: a bosonic special line
    /// (`special_bosonic`: the coupling class of a self-energy; the
    /// external line of a bosonic correlator, see
    /// `correlator_is_fermionic`) or an interior one.
    fn has_boson(&self, bb: &Backbone, special_bosonic: bool) -> bool {
        special_bosonic
            || (1..bb.m)
                .any(|i| bb.orb[bb.topology[i].0].is_some_and(|orb| self.boson_line(orb).is_some()))
    }

    /// The ratio of the pairing parity of the fermionic lines of the
    /// backbone to the pairing parity of all its lines, `+1.0` or `-1.0`
    /// (TRIQS/xca `get_parity`: only fermionic lines cross). A line is
    /// fermionic when it is not a bosonic one: the special line unless
    /// `special_bosonic`, an interior line unless its flavour is a bosonic
    /// one. Without a bosonic line the ratio is `+1.0`, so the fermionic
    /// diagrams keep their pairing sign; with one bosonic line at the
    /// second order it is `-1.0`. A self-energy passes whether its
    /// coupling class is a bosonic one, a correlator whether it is
    /// bosonic: the line 0 of the fermionic correlators (`c`, `c^dag`)
    /// is a fermionic line and counts, the one of the bosonic
    /// correlators (`n`, `S_z`, ...) does not.
    fn boson_parity_ratio(&self, bb: &Backbone, special_bosonic: bool) -> f64 {
        if !self.has_boson(bb, special_bosonic) {
            return 1.0;
        }
        let mut fermionic = vec![false; 2 * bb.m];
        if !special_bosonic {
            let (lo, hi) = bb.topology[0];
            fermionic[lo] = true;
            fermionic[hi] = true;
        }
        for i in 1..bb.m {
            let (lo, hi) = bb.topology[i];
            if bb.orb[lo].is_some_and(|orb| self.boson_line(orb).is_none()) {
                fermionic[lo] = true;
                fermionic[hi] = true;
            }
        }
        let kept: Vec<(usize, usize)> = bb
            .topology
            .iter()
            .copied()
            .filter(|&(lo, hi)| fermionic[lo] && fermionic[hi])
            .collect();
        let kept_parity = super::topology::pairing_sign(&kept);
        (kept_parity * super::topology::pairing_sign(&bb.topology)) as f64
    }

    /// Whether the operators of a correlator are fermionic, i.e. of odd
    /// fermion parity (TRIQS/xca `correlator_statistics`): a block of the
    /// operator changes the particle number of its source block by an
    /// odd number (`c`, `c^dag`) or by an even one (`n`, `S_z`, `S_+`,
    /// ...). An operator must have one parity, and all the operators of
    /// a correlator the same one; an operator without blocks counts as
    /// bosonic (its correlator vanishes either way).
    fn correlator_is_fermionic(
        &self,
        ops_tau: &[&BlockOp],
        ops_0: &[&BlockOp],
    ) -> Result<bool, String> {
        let odd_number = |b: usize| self.fock.blocks[b][0].count_ones() & 1 == 1;
        let mut common: Option<bool> = None;
        for op in ops_tau.iter().chain(ops_0) {
            let mut parity: Option<bool> = None;
            for (src, blk) in op.blocks.iter().enumerate() {
                if let Some(blk) = blk {
                    let odd = odd_number(src) ^ odd_number(blk.dst);
                    if parity.is_some_and(|p| p != odd) {
                        return Err(format!(
                            "correlator: an operator has blocks of both fermion parities (source block {src})"
                        ));
                    }
                    parity = Some(odd);
                }
            }
            let parity = parity.unwrap_or(false);
            if common.is_some_and(|c| c != parity) {
                return Err("correlator: the operators must share one fermion parity".to_string());
            }
            common = Some(parity);
        }
        Ok(common.unwrap_or(false))
    }

    /// `K(tau_t, sign om_l)` on the nodes of the fermionic or bosonic pole `l`.
    fn kernel_nodes(&self, sign: i32, l: usize) -> &[f64] {
        match self.boson_pole(l) {
            Some((j, jl)) => {
                self.boson.as_ref().expect("bosonic bath").lines[j].kernel_nodes(sign, jl)
            }
            None => self.hyb.kernel_nodes(sign, l),
        }
    }

    /// `K(0, sign om_l)` of the fermionic or bosonic pole `l`.
    fn kernel_zero(&self, sign: i32, l: usize) -> f64 {
        match self.boson_pole(l) {
            Some(_) => 1.0,
            None => self.hyb.kernel_zero(sign, l),
        }
    }

    /// The operator at vertex `v` acting on the source block `src`. The
    /// barred operators on the upper vertices of the interior lines carry
    /// the pole index of their line.
    fn vertex_op(&self, bb: &Backbone, v: usize, src: usize) -> Result<OpBlock, String> {
        let orb = bb.orb[v].ok_or_else(|| format!("vertex {v} carries no flavour index"))?;
        if let Some(j) = self.boson_line(orb) {
            let bath = self.boson.as_ref().expect("bosonic flavour without a bath");
            return if bb.bar[v] {
                if !bb.dag[v] {
                    return Err("a bosonic line runs forward only".to_string());
                }
                // the barred operator carries the pole's coefficient
                let (_, l) = bath.pole(bb.pole_inds[bb.hyb_ind[v]] - self.hyb.poles.len());
                vertex_block(bath, j, l, src)
                    .ok_or_else(|| format!("the bosonic vertex has no block acting on block {src}"))
            } else {
                bath.vertex
                    .block(src)
                    .cloned()
                    .ok_or_else(|| format!("the bosonic vertex has no block acting on block {src}"))
            };
        }
        let block = match (bb.bar[v], bb.dag[v]) {
            (true, true) => self.f_dag_bars[orb][bb.pole_inds[bb.hyb_ind[v]]].block(src),
            (true, false) => self.f_bars_refl[orb][bb.pole_inds[bb.hyb_ind[v]]].block(src),
            (false, true) => self.fock.cdag[orb].block(src),
            (false, false) => self.fock.c[orb].block(src),
        };
        block
            .cloned()
            .ok_or_else(|| format!("the operator at vertex {v} has no block acting on block {src}"))
    }

    /// The destination block of the operator at vertex `v` acting on the
    /// block `src`. The barred operators keep the block structure of the
    /// fundamental ones, except that they vanish where the hybridization
    /// gives them no weight (a flavour that does not hybridize): a path
    /// through such a block contributes nothing and is skipped.
    fn vertex_dst(&self, bb: &Backbone, v: usize, src: usize) -> Option<usize> {
        let orb = bb.orb[v]?;
        if let Some(j) = self.boson_line(orb) {
            let bath = self.boson.as_ref().expect("bosonic flavour without a bath");
            return if bb.bar[v] {
                let (_, l) = bath.pole(bb.pole_inds[bb.hyb_ind[v]] - self.hyb.poles.len());
                vertex_block(bath, j, l, src).map(|blk| blk.dst)
            } else {
                bath.vertex.dst(src)
            };
        }
        if bb.bar[v] {
            let l = bb.pole_inds[bb.hyb_ind[v]];
            return if bb.dag[v] {
                self.f_dag_bars[orb][l].dst(src)
            } else {
                self.f_bars_refl[orb][l].dst(src)
            };
        }
        if bb.dag[v] {
            self.fock.cdag[orb].dst(src)
        } else {
            self.fock.c[orb].dst(src)
        }
    }

    /// The destination block of the `c^dag_a` (`dag`) or `c_a` operator
    /// of flavour `a` acting on the block `src`.
    fn flavour_dst(&self, dag: bool, a: usize, src: usize) -> Option<usize> {
        if self.boson_line(a).is_some() {
            return self
                .boson
                .as_ref()
                .expect("bosonic flavour without a bath")
                .vertex
                .dst(src);
        }
        if dag {
            self.fock.cdag[a].dst(src)
        } else {
            self.fock.c[a].dst(src)
        }
    }

    /// The node kernel `K(tau, sign Ksign om_l)` of vertex `v`, if it
    /// carries one. On the reflected region of the correlators (the nodes
    /// `u = beta - t`, `sign = -1`) a bosonic kernel is a pure exponential
    /// and carries its periodicity factor
    /// `exp(-s om_l (beta - u)) = exp(-s om_l beta) exp(s om_l u)`, `s` the
    /// sign of the table; the fermionic tables carry it in their Fermi
    /// normalisation (`K(beta - u, om) = K(u, -om)`).
    fn vertex_kernel(&self, bb: &Backbone, v: usize, sign: i32) -> Option<Vec<f64>> {
        if bb.ksign[v] == 0 {
            return None;
        }
        let l = bb.pole_inds[bb.hyb_ind[v]];
        let s = sign * bb.ksign[v];
        let mut kernel = self.kernel_nodes(s, l).to_vec();
        if sign < 0 {
            if let Some((j, jl)) = self.boson_pole(l) {
                let w = self
                    .boson
                    .as_ref()
                    .expect("a bosonic pole without a bath")
                    .lines[j]
                    .poles[jl];
                let factor = (s as f64 * w).exp();
                for k in &mut kernel {
                    *k *= factor;
                }
            }
        }
        Some(kernel)
    }

    /// Moves the staging buffer into a chain buffer.
    fn move_work(&mut self, rows: usize, cols: usize, to_t: bool) {
        let (r, nmax) = (self.itops.r, self.nmax);
        let target = if to_t {
            &mut self.buf_t
        } else {
            &mut self.buf_u
        };
        for t in 0..r {
            for i in 0..rows {
                for j in 0..cols {
                    let x = at(nmax, t, i, j);
                    target[x] = self.work[x];
                }
            }
        }
    }

    /// `T <- F T` on the nodes for the operator `F` of vertex `v`, then
    /// the vertex kernel (TRIQS/xca `multiply_left_vertex`). The chain
    /// has `dims[v]` rows before and `dims[v + 1]` after the vertex.
    fn multiply_left_vertex(
        &mut self,
        bb: &Backbone,
        v: usize,
        path: &[usize],
        dims: &[usize],
    ) -> Result<(), String> {
        let (r, nmax) = (self.itops.r, self.nmax);
        let ncols = if v < bb.topology[0].1 {
            dims[1]
        } else {
            dims[0]
        };
        let f = self.vertex_op(bb, v, path[v - 1])?;
        let (rows, cols) = (f.rows, f.cols);
        if rows != dims[v + 1] || cols != dims[v] {
            return Err(format!(
                "vertex {v}: the operator block is {rows} x {cols}, expected {} x {}",
                dims[v + 1],
                dims[v]
            ));
        }
        for t in 0..r {
            for i in 0..rows {
                for j in 0..ncols {
                    let mut s = Complex::ZERO;
                    for k in 0..cols {
                        s += f.data[i * cols + k] * self.buf_t[at(nmax, t, k, j)];
                    }
                    self.work[at(nmax, t, i, j)] = s;
                }
            }
        }
        self.move_work(rows, ncols, true);
        if let Some(k) = self.vertex_kernel(bb, v, 1) {
            scale_rows(&mut self.buf_t, nmax, r, rows, ncols, &k);
        }
        Ok(())
    }

    /// `gk = G[block]` times the kernels of the edge `e` (TRIQS/xca
    /// `multiply_kernels_on_edge`), for a block of dimension `d`.
    fn edge_propagator(
        &mut self,
        g: &Ppgf,
        bb: &Backbone,
        e: usize,
        block: usize,
        d: usize,
    ) -> Result<(), String> {
        let r = self.itops.r;
        let data = &g.blocks[block];
        if data.len() != r * d * d {
            return Err(format!(
                "block {block} of the propagator has {} entries, expected {r} x {d} x {d}",
                data.len()
            ));
        }
        self.gk.clear();
        self.gk.extend_from_slice(data);
        for x in 0..bb.m - 1 {
            let ksign = bb.edges[e * (bb.m - 1) + x];
            if ksign != 0 {
                let k = self.kernel_nodes(ksign, bb.pole_inds[x]).to_vec();
                for t in 0..r {
                    for ij in 0..d * d {
                        self.gk[t * d * d + ij] = self.gk[t * d * d + ij] * k[t];
                    }
                }
            }
        }
        Ok(())
    }

    /// The matrix-valued edge convolution on the nodes: `f * g` for the
    /// packed operands `mat_f` (`r x a x n`) and `mat_g` (`r x n x c`),
    /// through the DLR coefficients; the result `r x a x c` goes to
    /// `out`.
    fn convolve_matrices(&mut self, a: usize, n: usize, c: usize) {
        let r = self.itops.r;
        let itops = self.itops;
        let (nf, ng, no) = (r * a * n, r * n * c, r * a * c);
        itops.vals2coefs_columns_into(&self.mat_f[..nf], a * n, &mut self.coef_f[..nf]);
        itops.vals2coefs_columns_into(&self.mat_g[..ng], n * c, &mut self.coef_g[..ng]);
        itops.convolve_mat_into(
            &self.coef_f[..nf],
            &self.coef_g[..ng],
            a,
            n,
            c,
            &mut self.out[..no],
        );
    }

    /// `T <- (G * kernels) * T` on the nodes for the edge `e` (TRIQS/xca
    /// `integrate_left_edge`), with the matrix product in the
    /// convolution.
    fn integrate_left_edge(
        &mut self,
        g: &Ppgf,
        bb: &Backbone,
        e: usize,
        path: &[usize],
        dims: &[usize],
    ) -> Result<(), String> {
        let (r, nmax) = (self.itops.r, self.nmax);
        let ncols = if e < bb.topology[0].1 {
            dims[1]
        } else {
            dims[0]
        };
        let d = dims[e + 1];
        self.edge_propagator(g, bb, e, path[e], d)?;
        // f = G * kernels (d x d), g = T (d x ncols)
        self.mat_f[..r * d * d].copy_from_slice(&self.gk);
        self.mat_g.resize(r * nmax * nmax, Complex::ZERO);
        for t in 0..r {
            for i in 0..d {
                for j in 0..ncols {
                    self.mat_g[(t * d + i) * ncols + j] = self.buf_t[at(nmax, t, i, j)];
                }
            }
        }
        self.convolve_matrices(d, d, ncols);
        for t in 0..r {
            for i in 0..d {
                for j in 0..ncols {
                    self.work[at(nmax, t, i, j)] = self.out[(t * d + i) * ncols + j];
                }
            }
        }
        self.move_work(d, ncols, true);
        Ok(())
    }

    /// Closes the chain with the special line between vertex 0 and the
    /// vertex connected to it (TRIQS/xca
    /// `multiply_left_vertex_and_right_zero_vertex`), summed over the
    /// flavours of one class: `T <- sum_{mu, kap} F^dag_mu Delta(., mu, kap) T F_kap`
    /// for a forward line and `T <- -sum_{mu, kap} F_mu Delta(beta - ., kap, mu) T F^dag_kap`
    /// for a backward one.
    /// The operator the special line meets at its lower end (`forward`:
    /// the annihilation `c_kap` on the block, else the creation
    /// `c^dag_kap`): the bosonic vertex for a bosonic line.
    fn lower_end_operator(
        &self,
        boson: Option<usize>,
        forward: bool,
        flavour: usize,
        block: usize,
    ) -> Result<OpBlock, String> {
        let missing = || format!("the special line meets an empty operator block");
        if boson.is_some() {
            return self
                .boson
                .as_ref()
                .expect("bosonic class without a bath")
                .vertex
                .block(block)
                .cloned()
                .ok_or_else(|| missing());
        }
        let fock = self.fock;
        let op = if forward {
            fock.c[flavour].block(block)
        } else {
            fock.cdag[flavour].block(block)
        };
        op.cloned().ok_or_else(|| missing())
    }

    fn close_special_line(
        &mut self,
        bb: &Backbone,
        forward: bool,
        b_ix: usize,
        class: usize,
        path: &[usize],
        dims: &[usize],
    ) -> Result<(), String> {
        let (r, nmax) = (self.itops.r, self.nmax);
        let fock = self.fock;
        let n = fock.n;
        let v = bb.topology[0].1;
        let b_mu = path[v - 1];
        let (rows_v, n1, n0, rows_out) = (dims[v], dims[1], dims[0], dims[v + 1]);
        let boson = self.boson_class(class);
        // D(tau_t) for a bosonic line
        let boson_values: Option<Vec<f64>> = boson.map(|j| {
            self.boson.as_ref().expect("bosonic bath").lines[j]
                .values
                .clone()
        });
        let members: Vec<usize> = self.members[class].clone();
        // Tkaps(kap)[t, i, b] = sum_k T[t, i, k] F_kap[k, b]
        self.tkaps.clear();
        self.tkaps
            .resize(members.len() * r * rows_v * n0, Complex::ZERO);
        for (kap_i, &kap) in members.iter().enumerate() {
            let f_kap = self.lower_end_operator(boson, forward, kap, b_ix)?;
            if f_kap.rows != n1 || f_kap.cols != n0 {
                return Err(format!(
                    "the operator of flavour {kap} on block {b_ix} is {} x {}, expected {n1} x {n0}",
                    f_kap.rows, f_kap.cols
                ));
            }
            for t in 0..r {
                for i in 0..rows_v {
                    for b in 0..n0 {
                        let mut s = Complex::ZERO;
                        for k in 0..n1 {
                            s += self.buf_t[at(nmax, t, i, k)] * f_kap.data[k * n0 + b];
                        }
                        self.tkaps[((kap_i * r + t) * rows_v + i) * n0 + b] = s;
                    }
                }
            }
        }
        for t in 0..r {
            for a in 0..rows_out {
                for b in 0..n0 {
                    self.buf_t[at(nmax, t, a, b)] = Complex::ZERO;
                }
            }
        }
        self.tmu.resize(r * rows_v * n0, Complex::ZERO);
        let sign = if forward { 1.0 } else { -1.0 };
        for &mu in &members {
            self.tmu.fill(Complex::ZERO);
            for (kap_i, &kap) in members.iter().enumerate() {
                for t in 0..r {
                    // the bosonic line: its propagator on the nodes; a
                    // fermionic one: the coefficient (transposed for a
                    // backward line) times Delta or Delta(beta - tau)
                    let weight = match &boson_values {
                        Some(values) => Complex::new(values[t], 0.0),
                        None => {
                            let (a, b) = if forward { (mu, kap) } else { (kap, mu) };
                            let hyb_values = if forward {
                                &self.hyb.values
                            } else {
                                &self.hyb.values_reflect
                            };
                            sign * hyb_values[(t * n + a) * n + b]
                        }
                    };
                    let (dst, src) = (t * rows_v * n0, (kap_i * r + t) * rows_v * n0);
                    for x in 0..rows_v * n0 {
                        self.tmu[dst + x] += weight * self.tkaps[src + x];
                    }
                }
            }
            let f_mu = if forward {
                self.lower_end_operator(boson, false, mu, b_mu)?
            } else {
                self.lower_end_operator(boson, true, mu, b_mu)?
            };
            if f_mu.rows != rows_out || f_mu.cols != rows_v {
                return Err(format!(
                    "the operator of flavour {mu} on block {b_mu} is {} x {}, expected {rows_out} x {rows_v}",
                    f_mu.rows, f_mu.cols
                ));
            }
            for t in 0..r {
                for a in 0..rows_out {
                    for b in 0..n0 {
                        let mut s = Complex::ZERO;
                        for i in 0..rows_v {
                            s += f_mu.data[a * rows_v + i] * self.tmu[(t * rows_v + i) * n0 + b];
                        }
                        self.buf_t[at(nmax, t, a, b)] += s;
                    }
                }
            }
        }
        Ok(())
    }

    /// The prefactor `prod_x (K^+/-_{l_x}(0))^(-exp_x)` of the backbone.
    fn prefactor(&self, bb: &Backbone) -> f64 {
        let mut prefactor = 1.0;
        for x in 0..bb.m - 1 {
            let exp = bb.prefactor_kexp[x];
            if exp != 0 {
                prefactor *= self
                    .kernel_zero(bb.prefactor_ksign[x], bb.pole_inds[x])
                    .powi(-(exp as i32));
            }
        }
        prefactor
    }

    /// Evaluates the self-energy backbone for the self-energy block
    /// `b_ix` along the block path `path` (TRIQS/xca
    /// `eval_self_energy_fixed_indices`) and adds it to `sigma`.
    fn eval_self_energy_blocks(
        &mut self,
        g: &Ppgf,
        bb: &Backbone,
        b_ix: usize,
        class: usize,
        path: &[usize],
        dims: &[usize],
        sigma: &mut Ppgf,
    ) -> Result<(), String> {
        let (r, nmax, m) = (self.itops.r, self.nmax, bb.m);
        let vct0 = bb.topology[0].1;
        // T = G on the first edge
        self.buf_t.fill(Complex::ZERO);
        let d1 = dims[1];
        let first = &g.blocks[path[0]];
        if first.len() != r * d1 * d1 {
            return Err(format!(
                "block {} of the propagator has {} entries, expected {r} x {d1} x {d1}",
                path[0],
                first.len()
            ));
        }
        for t in 0..r {
            for i in 0..d1 {
                for j in 0..d1 {
                    self.buf_t[at(nmax, t, i, j)] = first[(t * d1 + i) * d1 + j];
                }
            }
        }
        for v in 1..vct0 {
            self.multiply_left_vertex(bb, v, path, dims)?;
            self.integrate_left_edge(g, bb, v, path, dims)?;
        }
        self.close_special_line(bb, !bb.dag[0], b_ix, class, path, dims)?;
        for v in vct0 + 1..2 * m {
            self.integrate_left_edge(g, bb, v - 1, path, dims)?;
            self.multiply_left_vertex(bb, v, path, dims)?;
        }
        // the order sign, the direction of the special line, the backbone prefactor
        let mut sign = if m % 2 == 0 { -1.0 } else { 1.0 };
        if bb.fb[0] == 0 {
            sign = -sign;
        }
        // only fermionic lines cross: a bosonic line carries no pairing
        // sign (at the second order this is the flip against the native
        // two-line prefactor `i^2 (-1)` of a diagram with a bosonic line,
        // `i^2 (-1) (-1)` for two fermionic lines)
        sign *= self.boson_parity_ratio(bb, self.boson_class(class).is_some());
        let factor = sign * bb.prefactor_sign as f64 * self.prefactor(bb);
        let (rows, cols) = (dims[2 * m], dims[0]);
        let out = &mut sigma.blocks[b_ix];
        if out.len() != r * rows * cols {
            return Err(format!(
                "the self-energy block {b_ix} has {} entries, expected {r} x {rows} x {cols}",
                out.len()
            ));
        }
        for t in 0..r {
            for i in 0..rows {
                for j in 0..cols {
                    out[(t * rows + i) * cols + j] += factor * self.buf_t[at(nmax, t, i, j)];
                }
            }
        }
        Ok(())
    }

    /// Sums the self-energy of all backbones of the topology into
    /// `sigma`.
    fn eval_self_energy(
        &mut self,
        g: &Ppgf,
        bb: &mut Backbone,
        sigma: &mut Ppgf,
    ) -> Result<(), String> {
        let (m, nb) = (bb.m, self.fock.n_blocks());
        let vct0 = bb.topology[0].1;
        let (n_flavours, poles) = (self.n_flavours(), self.all_poles());
        for f_ix in 0..bb.n_backbones(n_flavours, poles.len()) {
            bb.set_flat_index(f_ix, n_flavours, &poles);
            if !(1..m).all(|i| self.line_consistent(bb, i)) {
                continue;
            }
            for b_ix in 0..nb {
                for class in 0..self.members.len() {
                    // a bosonic line is a channel of its own: forward only
                    if self.boson_class(class).is_some() && bb.fb[0] != 1 {
                        continue;
                    }
                    // a representative flavour: all flavours of a class share one block structure
                    let rep = self.members[class][0];
                    let mut path = vec![NONE; 2 * m];
                    // first half: the vertices below the vertex connected to 0
                    let mut ip = match self.flavour_dst(bb.dag[0], rep, b_ix) {
                        Some(ip) => ip,
                        None => continue,
                    };
                    path[0] = ip;
                    let mut broken = false;
                    for w in 1..vct0 {
                        match self.vertex_dst(bb, w, ip) {
                            Some(next) => {
                                ip = next;
                                path[w] = ip;
                            }
                            None => {
                                broken = true;
                                break;
                            }
                        }
                    }
                    if broken {
                        continue;
                    }
                    // second half: from the vertex connected to 0 to the top; the path must return to b_ix
                    let mut ip = path[vct0 - 1];
                    for w in vct0..2 * m {
                        ip = if w == vct0 {
                            self.flavour_dst(bb.dag[w], rep, ip)
                        } else {
                            self.vertex_dst(bb, w, ip)
                        }
                        .unwrap_or(NONE);
                        if ip == NONE {
                            broken = true;
                            break;
                        }
                        if w < 2 * m - 1 {
                            path[w] = ip;
                        }
                    }
                    if broken {
                        continue;
                    }
                    if ip != b_ix {
                        return Err(
                            "the block path of a self-energy diagram does not return to its starting block"
                                .to_string(),
                        );
                    }
                    path[2 * m - 1] = b_ix;
                    // dims[0] is the self-energy block, dims[k] the block after vertex k - 1
                    let mut dims = vec![0; 2 * m + 1];
                    dims[0] = self.fock.blocks[b_ix].len();
                    for k in 1..=2 * m {
                        dims[k] = self.fock.blocks[path[k - 1]].len();
                    }
                    self.eval_self_energy_blocks(g, bb, b_ix, class, &path, &dims, sigma)?;
                }
            }
        }
        Ok(())
    }

    /// The raw self-energy of one topology on the nodes: the sum over
    /// all backbones, without the pairing sign.
    pub fn self_energy_topology(&mut self, g: &Ppgf, topo: &Topology) -> Result<Ppgf, String> {
        let mut bb = Backbone::new(topo, false)?;
        let mut sigma = Ppgf::zeros(self.fock, self.itops.r);
        self.eval_self_energy(g, &mut bb, &mut sigma)?;
        Ok(sigma)
    }

    /// The increment of order `order` of the pseudo-particle self-energy
    /// on the nodes: `sum_topologies (-1) sign raw`.
    pub fn self_energy_order(&mut self, g: &Ppgf, order: usize) -> Result<Ppgf, String> {
        let mut sigma = Ppgf::zeros(self.fock, self.itops.r);
        for topo in connected_topologies(order) {
            let raw = self.self_energy_topology(g, &topo)?;
            sigma.axpy(Complex::new(-(topo.sign as f64), 0.0), &raw);
        }
        Ok(sigma)
    }

    /// The self-energy of the orders `1..=max_order` accumulated.
    pub fn self_energy(&mut self, g: &Ppgf, max_order: usize) -> Result<Ppgf, String> {
        let mut sigma = Ppgf::zeros(self.fock, self.itops.r);
        for order in 1..=max_order {
            let increment = self.self_energy_order(g, order)?;
            sigma.axpy(Complex::ONE, &increment);
        }
        Ok(sigma)
    }

    /// `U <- U F` on the nodes for the operator `F` of vertex `v`, then
    /// the vertex kernel with the opposite sign (TRIQS/xca
    /// `multiply_right_vertex`). The chain has `dims[v]` columns before
    /// and `dims[v + 1]` after the vertex.
    fn multiply_right_vertex(
        &mut self,
        bb: &Backbone,
        v: usize,
        path: &[usize],
        dims: &[usize],
    ) -> Result<(), String> {
        let (r, nmax) = (self.itops.r, self.nmax);
        let rows_l = dims[2 * bb.m];
        let f = self.vertex_op(bb, v, path[v - 1])?;
        let (rows, cols) = (f.rows, f.cols);
        if rows != dims[v + 1] || cols != dims[v] {
            return Err(format!(
                "vertex {v}: the operator block is {rows} x {cols}, expected {} x {}",
                dims[v + 1],
                dims[v]
            ));
        }
        for t in 0..r {
            for i in 0..rows_l {
                for j in 0..cols {
                    let mut s = Complex::ZERO;
                    for k in 0..rows {
                        s += self.buf_u[at(nmax, t, i, k)] * f.data[k * cols + j];
                    }
                    self.work[at(nmax, t, i, j)] = s;
                }
            }
        }
        self.move_work(rows_l, cols, false);
        if let Some(k) = self.vertex_kernel(bb, v, -1) {
            scale_rows(&mut self.buf_u, nmax, r, rows_l, cols, &k);
        }
        Ok(())
    }

    /// `U <- U * (G * kernels)` on the nodes for the edge `e` (TRIQS/xca
    /// `integrate_right_edge`).
    fn integrate_right_edge(
        &mut self,
        g: &Ppgf,
        bb: &Backbone,
        e: usize,
        path: &[usize],
        dims: &[usize],
    ) -> Result<(), String> {
        let (r, nmax) = (self.itops.r, self.nmax);
        let rows_l = dims[2 * bb.m];
        let d = dims[e + 1];
        self.edge_propagator(g, bb, e, path[e], d)?;
        // f = U (rows_l x d), g = G * kernels (d x d)
        self.mat_f.resize(r * nmax * nmax, Complex::ZERO);
        for t in 0..r {
            for i in 0..rows_l {
                for j in 0..d {
                    self.mat_f[(t * rows_l + i) * d + j] = self.buf_u[at(nmax, t, i, j)];
                }
            }
        }
        self.mat_g[..r * d * d].copy_from_slice(&self.gk);
        self.convolve_matrices(rows_l, d, d);
        for t in 0..r {
            for i in 0..rows_l {
                for j in 0..d {
                    self.work[at(nmax, t, i, j)] = self.out[(t * rows_l + i) * d + j];
                }
            }
        }
        self.move_work(rows_l, d, false);
        Ok(())
    }

    /// The raw one-time correlator of one topology on the nodes, entries
    /// `(t, i, j)` = `sum_backbones Tr[left O_i right O_j]` for the
    /// operators `O_i = ops_tau[i]` at `tau` and `O_j = ops_0[j]` at `0`,
    /// without the pairing sign (TRIQS/xca `compute_one_time_correlator`).
    /// With the fundamental operators `c` and `c^dag` this is the raw
    /// single-particle Green's function.
    pub fn correlator_topology(
        &mut self,
        g: &Ppgf,
        topo: &Topology,
        ops_tau: &[&BlockOp],
        ops_0: &[&BlockOp],
    ) -> Result<Vec<Complex>, String> {
        let mut bb = Backbone::new(topo, true)?;
        let (r, nmax) = (self.itops.r, self.nmax);
        let fock = self.fock;
        let nb = fock.n_blocks();
        let m = bb.m;
        let (n_tau, n_0) = (ops_tau.len(), ops_0.len());
        // the external line counts in the pairing sign of the fermionic
        // correlators only (TRIQS/xca `set_orb_inds_of_0_and_vct0`)
        let special_bosonic = !self.correlator_is_fermionic(ops_tau, ops_0)?;
        let mut correlator = vec![Complex::ZERO; r * n_tau * n_0];
        let (n_flavours, poles) = (self.n_flavours(), self.all_poles());
        for f_ix in 0..bb.n_backbones(n_flavours, poles.len()) {
            bb.set_flat_index(f_ix, n_flavours, &poles);
            if !(1..m).all(|i| self.line_consistent(&bb, i)) {
                continue;
            }
            let vct0 = bb.topology[0].1;
            let mut right: Vec<Option<Vec<Complex>>> = vec![None; nb];
            let mut left: Vec<Option<Vec<Complex>>> = vec![None; nb];
            let mut right_inds: Vec<usize> = vec![NONE; nb];
            let mut left_inds: Vec<usize> = vec![NONE; nb];
            // right half: the vertices on [tau, 0]
            for b_ix in 0..nb {
                let mut path = vec![NONE; 2 * m];
                path[0] = b_ix;
                let mut broken = false;
                for w in 1..vct0 {
                    match self.vertex_dst(&bb, w, path[w - 1]) {
                        Some(next) => path[w] = next,
                        None => {
                            broken = true;
                            break;
                        }
                    }
                }
                if broken {
                    continue;
                }
                let mut dims = vec![0; 2 * m + 1];
                for k in 1..=vct0 {
                    dims[k] = fock.blocks[path[k - 1]].len();
                }
                self.buf_t.fill(Complex::ZERO);
                let d1 = dims[1];
                let first = &g.blocks[b_ix];
                if first.len() != r * d1 * d1 {
                    return Err(format!(
                        "block {b_ix} of the propagator has {} entries, expected {r} x {d1} x {d1}",
                        first.len()
                    ));
                }
                for t in 0..r {
                    for i in 0..d1 {
                        for j in 0..d1 {
                            self.buf_t[at(nmax, t, i, j)] = first[(t * d1 + i) * d1 + j];
                        }
                    }
                }
                for v in 1..vct0 {
                    self.multiply_left_vertex(&bb, v, &path, &dims)?;
                    self.integrate_left_edge(g, &bb, v, &path, &dims)?;
                }
                let prefactor = self.prefactor(&bb) * bb.prefactor_sign as f64;
                // only fermionic lines cross (see `boson_parity_ratio`)
                let factor = Complex::new(
                    prefactor * self.boson_parity_ratio(&bb, special_bosonic),
                    0.0,
                );
                right[b_ix] = Some(pack(&self.buf_t, nmax, r, dims[vct0], d1, factor));
                right_inds[b_ix] = path[vct0 - 1];
            }
            // left half: the vertices on [beta, tau]
            for b_ix in 0..nb {
                let mut path = vec![NONE; 2 * m];
                path[vct0] = b_ix;
                let mut broken = false;
                for w in vct0 + 1..2 * m {
                    match self.vertex_dst(&bb, w, path[w - 1]) {
                        Some(next) => path[w] = next,
                        None => {
                            broken = true;
                            break;
                        }
                    }
                }
                if broken {
                    continue;
                }
                let mut dims = vec![0; 2 * m + 1];
                for k in vct0 + 1..=2 * m {
                    dims[k] = fock.blocks[path[k - 1]].len();
                }
                let d_top = dims[2 * m];
                self.buf_u.fill(Complex::ZERO);
                let top = &g.blocks[path[2 * m - 1]];
                if top.len() != r * d_top * d_top {
                    return Err(format!(
                        "block {} of the propagator has {} entries, expected {r} x {d_top} x {d_top}",
                        path[2 * m - 1],
                        top.len()
                    ));
                }
                for t in 0..r {
                    for i in 0..d_top {
                        for j in 0..d_top {
                            self.buf_u[at(nmax, t, i, j)] = top[(t * d_top + i) * d_top + j];
                        }
                    }
                }
                for v in (vct0 + 1..2 * m).rev() {
                    self.multiply_right_vertex(&bb, v, &path, &dims)?;
                    self.integrate_right_edge(g, &bb, v - 1, &path, &dims)?;
                }
                reflect_region(self.itops, &mut self.buf_u, nmax, d_top, dims[vct0 + 1]);
                left[path[vct0]] = Some(pack(
                    &self.buf_u,
                    nmax,
                    r,
                    d_top,
                    dims[vct0 + 1],
                    Complex::ONE,
                ));
                left_inds[b_ix] = path[2 * m - 1];
            }
            // join: correlator(t, i, j) += Tr[left O_i right O_j]
            for (i, o_tau) in ops_tau.iter().enumerate() {
                for b_ix in 0..nb {
                    if right_inds[b_ix] == NONE {
                        continue;
                    }
                    let ip0 = right_inds[b_ix];
                    let Some(ip1) = o_tau.dst(ip0) else {
                        continue;
                    };
                    let (Some(right_b), Some(left_b)) = (&right[b_ix], &left[ip1]) else {
                        continue;
                    };
                    let c_ix = left_inds[ip1];
                    let Some(o_i) = o_tau.block(ip0) else {
                        continue;
                    };
                    let (d0, d1, d2, d3) = (
                        fock.blocks[b_ix].len(),
                        fock.blocks[ip0].len(),
                        fock.blocks[ip1].len(),
                        fock.blocks[c_ix].len(),
                    );
                    for t in 0..r {
                        let rb = &right_b[t * d1 * d0..(t + 1) * d1 * d0];
                        let lb = &left_b[t * d3 * d2..(t + 1) * d3 * d2];
                        for i in 0..d2 {
                            for j in 0..d0 {
                                let mut s = Complex::ZERO;
                                for k in 0..d1 {
                                    s += o_i.data[i * d1 + k] * rb[k * d0 + j];
                                }
                                self.tmp[i * d0 + j] = s;
                            }
                        }
                        self.tmu.resize(d3 * d0, Complex::ZERO);
                        for i in 0..d3 {
                            for j in 0..d0 {
                                let mut s = Complex::ZERO;
                                for k in 0..d2 {
                                    s += lb[i * d2 + k] * self.tmp[k * d0 + j];
                                }
                                self.tmu[i * d0 + j] = s;
                            }
                        }
                        for (j, o_0) in ops_0.iter().enumerate() {
                            if let Some(o_j) = o_0.block(c_ix) {
                                if o_j.dst != b_ix {
                                    continue;
                                }
                                let mut trace = Complex::ZERO;
                                for i in 0..d3 {
                                    for k in 0..d0 {
                                        trace += self.tmu[i * d0 + k] * o_j.data[k * d3 + i];
                                    }
                                }
                                correlator[(t * n_tau + i) * n_0 + j] += trace;
                            }
                        }
                    }
                }
            }
        }
        Ok(correlator)
    }

    /// The raw single-particle Green's function of one topology on the
    /// nodes, entries `(t, mu, kap)` =
    /// `sum_backbones Tr[left c_mu right c^dag_kap]`, without the pairing
    /// sign: the correlator of the fundamental operators.
    pub fn green_function_topology(
        &mut self,
        g: &Ppgf,
        topo: &Topology,
    ) -> Result<Vec<Complex>, String> {
        let fock = self.fock;
        let (c, cdag): (Vec<&BlockOp>, Vec<&BlockOp>) =
            (fock.c.iter().collect(), fock.cdag.iter().collect());
        self.correlator_topology(g, topo, &c, &cdag)
    }

    /// The increment of order `order` of the one-time correlator, entries
    /// `(t, i, j)`: `sum_topologies (-1)^order sign raw`.
    pub fn correlator_order(
        &mut self,
        g: &Ppgf,
        order: usize,
        ops_tau: &[&BlockOp],
        ops_0: &[&BlockOp],
    ) -> Result<Vec<Complex>, String> {
        let mut out = vec![Complex::ZERO; self.itops.r * ops_tau.len() * ops_0.len()];
        for topo in connected_topologies(order) {
            let raw = self.correlator_topology(g, &topo, ops_tau, ops_0)?;
            let factor = if order % 2 == 0 {
                topo.sign as f64
            } else {
                -(topo.sign as f64)
            };
            for (o, x) in out.iter_mut().zip(&raw) {
                *o += factor * *x;
            }
        }
        Ok(out)
    }

    /// The one-time correlator of the orders `1..=max_order` accumulated,
    /// entries `(t, i, j)`.
    pub fn correlator(
        &mut self,
        g: &Ppgf,
        max_order: usize,
        ops_tau: &[&BlockOp],
        ops_0: &[&BlockOp],
    ) -> Result<Vec<Complex>, String> {
        let mut out = vec![Complex::ZERO; self.itops.r * ops_tau.len() * ops_0.len()];
        for order in 1..=max_order {
            let increment = self.correlator_order(g, order, ops_tau, ops_0)?;
            for (o, x) in out.iter_mut().zip(&increment) {
                *o += *x;
            }
        }
        Ok(out)
    }

    /// The increment of order `order` of the single-particle Green's
    /// function on the nodes, entries `(t, mu, kap)`:
    /// `sum_topologies (-1)^order sign raw`.
    pub fn green_function_order(&mut self, g: &Ppgf, order: usize) -> Result<Vec<Complex>, String> {
        let fock = self.fock;
        let (c, cdag): (Vec<&BlockOp>, Vec<&BlockOp>) =
            (fock.c.iter().collect(), fock.cdag.iter().collect());
        self.correlator_order(g, order, &c, &cdag)
    }

    /// The single-particle Green's function of the orders
    /// `1..=max_order` accumulated, entries `(t, mu, kap)`.
    pub fn green_function(&mut self, g: &Ppgf, max_order: usize) -> Result<Vec<Complex>, String> {
        let fock = self.fock;
        let (c, cdag): (Vec<&BlockOp>, Vec<&BlockOp>) =
            (fock.c.iter().collect(), fock.cdag.iter().collect());
        self.correlator(g, max_order, &c, &cdag)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::xca_dlr::sectors::atomic_ppgf;
    use crate::xca_dlr::testdata::{self};
    use std::path::{Path, PathBuf};

    /// Reference cases of `data/triqs_xca`: (group, case, beta, lambda,
    /// eps, class of every flavour, highest order of the bare reference
    /// data).
    const CASES: [(&str, &str, f64, f64, f64, &[usize], usize); 5] = [
        ("dimer", "beta16", 16.0, 320.0, 1e-10, &[0, 0], 4),
        ("eg_disc", "beta16", 16.0, 160.0, 1e-10, &[0, 1, 0, 1], 3),
        ("dimer", "beta2", 2.0, 40.0, 1e-10, &[0, 0], 5),
        ("eg_metal", "beta8", 8.0, 80.0, 1e-6, &[0, 1, 0, 1], 3),
        // a complex Hermitian H_loc and complex hybridization coefficients
        ("triangle", "beta5", 5.0, 100.0, 1e-10, &[0, 0, 0], 3),
    ];

    type Case<'a> = (&'a str, &'a str, f64, f64, f64, &'a [usize], usize);

    fn flat(dir: &Path, name: &str) -> Vec<Complex> {
        testdata::read_complex(dir, name)
            .iter()
            .flatten()
            .copied()
            .collect()
    }

    fn max_abs(v: &[Complex]) -> f64 {
        v.iter().map(|z| z.abs()).fold(0.0, f64::max)
    }

    /// The largest absolute deviation of `got` from `want`, and the scale
    /// of `want`.
    fn deviation(got: &[Complex], want: &[Complex]) -> (f64, f64) {
        assert_eq!(got.len(), want.len(), "number of entries");
        let scale = want.iter().map(|z| z.abs()).fold(0.0, f64::max);
        let dev = got
            .iter()
            .zip(want)
            .fold(0.0, |m: f64, (a, b)| m.max((*a - *b).abs()));
        (dev, scale)
    }

    /// Loads a reference case and runs `check` with an evaluator of its
    /// atomic propagator.
    fn with_setup(case: &Case, check: impl FnOnce(&Path, &FockSpace, &mut Evaluator, &Ppgf)) {
        let dir: PathBuf = testdata::dir(case.0, case.1);
        let h_loc: Vec<Complex> = testdata::read_complex(&dir, "H_loc.txt")
            .iter()
            .flatten()
            .copied()
            .collect();
        let n = h_loc.len().isqrt().trailing_zeros() as usize;
        let c_mats: Vec<Vec<Complex>> = (0..n)
            .map(|a| {
                testdata::read_real(&dir, &format!("fundamental_{a}.txt"))
                    .iter()
                    .flatten()
                    .map(|&x| Complex::new(x, 0.0))
                    .collect()
            })
            .collect();
        let fock = FockSpace::new(&h_loc, &c_mats, case.5).unwrap();
        let itops = ImTimeOps::new(case.2, case.3, case.4);
        let (g0, _) = atomic_ppgf(&fock, &h_loc, &itops);
        let (poles, coeffs) = testdata::read_hybridization(&dir, n);
        let mut ev = Evaluator::new(&itops, &fock, &poles, &coeffs).unwrap();
        check(&dir, &fock, &mut ev, &g0);
    }

    /// Compares every topology and the increments of the orders
    /// `1..=max_order` with the bare reference data of a case. The bounds
    /// are absolute, relative to the scale of the first-order
    /// contribution: on the bare atomic propagator the higher-order
    /// Green's function diagrams of the low-temperature reference cases
    /// are of the order of the DLR noise (the one-line diagram vanishes by
    /// particle-hole symmetry), and a reference of that size cannot bound
    /// its own deviation.
    fn check_orders(case: &Case, max_order: usize, tier: &str) {
        with_setup(case, |dir, fock, ev, g0| {
            let (scale_s, scale_g) = (
                max_abs(&flat(dir, "bare/sig_inc_m1.txt")),
                max_abs(&flat(dir, "bare/g_inc_m1.txt")),
            );
            let origin = format!("{}/{}", case.0, case.1);
            let check = |what: &str, dev: f64, scale: f64, reference: f64, bound: f64| {
                let note = if reference < 1e-6 * scale {
                    " (reference at the DLR noise level)"
                } else {
                    ""
                };
                println!(
                    "[{tier}] {origin} {what}: max deviation from TRIQS/xca = {dev:.3e} (reference scale {reference:.3e}, first-order scale {scale:.3e}){note}"
                );
                assert!(dev <= bound, "{what}: deviates from TRIQS/xca by {dev:e}");
            };
            for order in 1..=max_order {
                for (t, topo) in connected_topologies(order).iter().enumerate() {
                    let (dev_s, ref_s) = deviation(
                        &ev.self_energy_topology(g0, topo).unwrap().assembled(fock),
                        &flat(dir, &format!("bare/sigma_m{order}_topo{t}_raw.txt")),
                    );
                    let (dev_g, ref_g) = deviation(
                        &ev.green_function_topology(g0, topo).unwrap(),
                        &flat(dir, &format!("bare/g_m{order}_topo{t}_raw.txt")),
                    );
                    check(
                        &format!(
                            "order {order} topology {t} (sign {:+}) self-energy",
                            topo.sign
                        ),
                        dev_s,
                        scale_s,
                        ref_s,
                        1e-12 * scale_s,
                    );
                    check(
                        &format!(
                            "order {order} topology {t} (sign {:+}) Green's function",
                            topo.sign
                        ),
                        dev_g,
                        scale_g,
                        ref_g,
                        1e-10 * scale_g,
                    );
                }
                let (dev_s, ref_s) = deviation(
                    &ev.self_energy_order(g0, order).unwrap().assembled(fock),
                    &flat(dir, &format!("bare/sig_inc_m{order}.txt")),
                );
                let (dev_g, ref_g) = deviation(
                    &ev.green_function_order(g0, order).unwrap(),
                    &flat(dir, &format!("bare/g_inc_m{order}.txt")),
                );
                check(
                    &format!("order {order} self-energy increment"),
                    dev_s,
                    scale_s,
                    ref_s,
                    1e-12 * scale_s,
                );
                check(
                    &format!("order {order} Green's function increment"),
                    dev_g,
                    scale_g,
                    ref_g,
                    1e-10 * scale_g,
                );
            }
        });
    }

    #[test]
    fn low_orders_match_the_bare_reference() {
        check_orders(&CASES[0], 3, "default");
        check_orders(&CASES[1], 2, "default");
        check_orders(&CASES[2], 3, "default");
        check_orders(&CASES[3], 2, "default");
        check_orders(&CASES[4], 3, "default");
    }

    /// Heavy: the highest orders of the reference data (minutes, release
    /// mode).
    #[test]
    #[ignore]
    fn highest_orders_match_the_bare_reference() {
        for i in 0..CASES.len() {
            check_orders(&CASES[i], CASES[i].6, "heavy");
        }
    }
}
